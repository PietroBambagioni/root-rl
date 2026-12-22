//! Replay dei log dell'oracolo (T3.3, T3.4). `tools/oracle/oracle_to_replay.py` registra lo stato
//! visibile del gioco (`Projection`) a ogni sua richiesta di decisione; qui il motore cerca le
//! azioni che portano da un punto di controllo al successivo. Se nessuna sequenza ci arriva, il
//! motore e il gioco hanno regole diverse in quel punto.
//!
//! Il caso viene dal log: ordine del mazzo all'inizio e dopo ogni rimescolamento. I dadi si
//! provano tutti: sono pochi e la proiezione distingue quelli che contano.

use std::collections::HashMap;
use std::sync::Arc;

use serde::Deserialize;

use crate::cards::{CardDb, CardId, Item};
use crate::factions::vagabond::{ItemState, Relationship, RUIN_ITEMS};
use crate::factions::{Faction, FactionState};
use crate::map::{Map, Suit};
use crate::state::{
    Action, Button, Chance, ChanceOutcome, Config, GameState, Pending, Player, Question, Step,
    SUIT_MARKERS,
};

/// Indice = `Item as usize`.
const ITEMS: [Item; Item::COUNT] = [
    Item::Boot,
    Item::Sack,
    Item::Crossbow,
    Item::Hammer,
    Item::Sword,
    Item::Teapot,
    Item::Goldstack,
    Item::Torch,
];
/// Stati esplorati al massimo tra due punti di controllo.
const MAX_NODES: usize = 200_000;
/// Budget di ricerca per la sincronizzazione incrementale live (`OracleMirror`, T4.7): tra due
/// richieste consecutive bastano pochi passi; un budget stretto evita stalli su prompt intermedi.
const LIVE_MAX_NODES: usize = 6_000;
/// Passi massimi di backtrack in `OracleMirror` su prompt intermedi.
const LIVE_MAX_BACKTRACK: usize = 2;
/// Indice `node.shuffle` dal primo rimescolamento Law 2.1 in poi: `0` prima del mazzo iniziale,
/// `1` durante il primo passaggio sul mazzo noto, `>= 2` dopo almeno un rimescolamento.
const FIRST_REFILL_SHUFFLE: usize = 2;
/// Azioni al massimo tra due punti di controllo.
const MAX_DEPTH: usize = 12;
/// Di quanto un ramo può allontanarsi dal bersaglio prima di essere scartato.
const SLACK: u32 = 2;
/// Stati candidati tenuti per ogni punto di controllo.
const MAX_CANDIDATES: usize = 32;

#[derive(Clone, Debug, PartialEq, Eq, Hash, Deserialize)]
pub(crate) struct ClearingProjection {
    warriors: Vec<u8>,
    buildings: Vec<(String, usize)>,
    tokens: Vec<(String, usize)>,
    ruin: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Deserialize)]
pub(crate) struct EyrieProjection {
    leader: Option<String>,
    available: Vec<String>,
    decree: Vec<Vec<String>>,
}

/// Law 8.2.3: sostenitori (ordinati) e ufficiali.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Deserialize)]
pub(crate) struct AllianceProjection {
    supporters: Vec<String>,
    officers: u8,
}

/// Law 9.2: personaggio, pedina (radura, o radure + i per la foresta i), oggetti come
/// `tipo[:damaged][:exhausted]`, relazioni per seggio (-1 = Ostile, None per sé), missioni
/// scoperte e completate; liste ordinate.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Deserialize)]
pub(crate) struct VagabondProjection {
    character: Option<String>,
    pawn: Option<usize>,
    items: Vec<String>,
    relationships: Vec<Option<i8>>,
    quests: Vec<String>,
    completed: Vec<String>,
    /// Law 9.2.8: il partner della coalizione.
    coalition: Option<usize>,
}

/// Stato visibile, uguale campo per campo a `project` in `tools/oracle/oracle_to_replay.py`.
/// Le liste senza ordine sono ordinate; il mazzo è nell'ordine di pesca.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Deserialize)]
pub(crate) struct Projection {
    vp: Vec<u32>,
    hands: Vec<Vec<String>>,
    board: Vec<ClearingProjection>,
    deck: Vec<String>,
    discard: Vec<String>,
    items: Vec<String>,
    player_items: Vec<Vec<String>>,
    persistent: Vec<Vec<String>>,
    /// Law 3.3.1: il Dominio attivo di ogni giocatore.
    #[serde(default)]
    dominance: Vec<Option<String>>,
    /// Law 3.3.3: i Domini scartati, disponibili.
    #[serde(default)]
    available_dominance: Vec<String>,
    eyrie: Vec<Option<EyrieProjection>>,
    #[serde(default)]
    alliance: Vec<Option<AllianceProjection>>,
    /// Law M.4.2: sentieri chiusi rimasti, ogni coppia e la lista ordinate.
    #[serde(default)]
    closed_paths: Vec<[usize; 2]>,
    /// Law M.3.5: radura del Traghetto.
    #[serde(default)]
    ferry: Option<usize>,
    #[serde(default)]
    vagabond: Vec<Option<VagabondProjection>>,
    /// Law 4.1.1: pezzi di crafting già usati nel turno, per giocatore e seme
    /// `[volpe, coniglio, topo]` (pagando, tra radure dello stesso seme la scelta non conta).
    #[serde(default)]
    crafters_used: Vec<[u8; 3]>,
    /// Law 4.3.3: tiri di dadi fatti fin qui (None: non si controlla). Senza, una battaglia che
    /// non cambia nulla di visibile si potrebbe saltare e i dadi del log scorrerebbero male.
    #[serde(default)]
    rolls: Option<usize>,
}

#[derive(Clone, Debug, Deserialize)]
pub(crate) struct Checkpoint {
    seq: u64,
    state: Projection,
}

#[derive(Clone, Debug, Deserialize)]
pub(crate) struct Replay {
    game: String,
    #[allow(dead_code)]
    map: String,
    factions: Vec<String>,
    /// Semi delle radure a inizio partita (sull'Inverno li assegna il gioco, Law 5.1.2 / A.1).
    #[serde(default)]
    suits: Vec<Suit>,
    deck: Vec<String>,
    refills: Vec<Vec<String>>,
    checkpoints: Vec<Checkpoint>,
    /// Seggio del vincitore (GameResults); None se la partita non è finita.
    winner: Option<usize>,
    /// Log troncato dove il gioco si allontana dalla Law (vedi `tools/oracle/oracle_to_replay.py`).
    truncated: Option<Truncation>,
    /// Law 9.3.3: le missioni scoperte e poi il mazzo delle missioni, nell'ordine del gioco.
    #[serde(default)]
    quests: Option<Vec<String>>,
    /// Law 9.3.4: l'oggetto sotto ogni rovina, in ordine di radura.
    #[serde(default)]
    ruin_items: Option<Vec<String>>,
    /// Law 4.3.3: i dadi di ogni battaglia, in ordine (None nei replay vecchi: si provano tutti).
    #[serde(default)]
    dice: Option<Vec<[u8; 2]>>,
}

#[derive(Clone, Debug, Deserialize)]
#[allow(dead_code)]
pub(crate) struct Truncation {
    seq: u64,
    reason: String,
}

/// Punto di controllo mancato: lo stato del motore più vicino e, se lungo la ricerca la
/// partita è finita, il vincitore.
/// Punti di controllo consecutivi che si possono saltare (in avanti o tornando indietro).
const MAX_SKIPPED: usize = 2;

struct Miss {
    closest: Projection,
    /// Vincitori (e relativa traccia) delle partite finite incontrate nella ricerca, anche oltre `SLACK`.
    ended: Vec<(usize, Option<Arc<Trace>>)>,
    /// Il nodo di `closest`.
    nearest: Node,
}

fn sorted(mut v: Vec<String>) -> Vec<String> {
    v.sort();
    v
}

/// Law 9.5.5: nomi delle missioni nell'ordine di `data/cards/quests.json` (= `QuestId`).
fn quest_ids() -> Vec<String> {
    #[derive(Deserialize)]
    struct Named {
        id: String,
    }
    let quests: Vec<Named> = serde_json::from_str(&data("cards/quests.json"))
        .unwrap_or_else(|e| panic!("data/cards/quests.json: {e}"));
    quests.into_iter().map(|q| q.id).collect()
}

fn item_name(item: Item) -> String {
    format!("{item:?}").to_lowercase()
}

impl GameState {
    fn kind(&self, id: CardId) -> String {
        self.cards.cards[usize::from(id)].kind.clone()
    }

    fn kinds(&self, ids: &[CardId]) -> Vec<String> {
        sorted(ids.iter().map(|&c| self.kind(c)).collect())
    }

    pub(crate) fn project(&self) -> Projection {
        let n = self.players.len();
        let board = self
            .board
            .iter()
            .map(|c| ClearingProjection {
                warriors: c.warriors[..n].to_vec(),
                buildings: {
                    let mut b: Vec<_> = c
                        .buildings
                        .iter()
                        .map(|b| (format!("{:?}", b.kind), b.owner))
                        .collect();
                    b.sort();
                    b
                },
                tokens: {
                    let mut t: Vec<_> = c
                        .tokens
                        .iter()
                        .map(|t| (format!("{:?}", t.kind), t.owner))
                        .collect();
                    t.sort();
                    t
                },
                ruin: c.ruin,
            })
            .collect();
        let items = ITEMS
            .iter()
            .flat_map(|&i| {
                std::iter::repeat_n(item_name(i), usize::from(self.item_supply[i as usize]))
            })
            .collect();
        let mut closed_paths: Vec<[usize; 2]> = self
            .map
            .closed_paths
            .iter()
            .map(|&[a, b]| [a.min(b), a.max(b)])
            .collect();
        closed_paths.sort_unstable();
        let crafters_used = (0..n)
            .map(|p| {
                let mut used = [0; 3];
                for (c, clearing) in self.board.iter().enumerate() {
                    let suit = [Suit::Fox, Suit::Rabbit, Suit::Mouse]
                        .iter()
                        .position(|&s| self.map.clearings[c].suit == Some(s));
                    if let Some(s) = suit {
                        used[s] += clearing.crafters_used[p].min(self.crafters(p, c));
                    }
                }
                used
            })
            .collect();
        Projection {
            vagabond: (0..n).map(|p| self.project_vagabond(p)).collect(),
            crafters_used,
            closed_paths,
            ferry: self.map.ferry,
            vp: self.players.iter().map(|p| p.vp).collect(),
            hands: self.players.iter().map(|p| self.kinds(&p.hand)).collect(),
            board,
            deck: self.deck.iter().map(|&c| self.kind(c)).collect(),
            discard: self.kinds(&self.discard),
            items: sorted(items),
            player_items: self
                .players
                .iter()
                .map(|p| sorted(p.items.iter().map(|&i| item_name(i)).collect()))
                .collect(),
            persistent: self
                .players
                .iter()
                .map(|p| self.kinds(&p.crafted))
                .collect(),
            dominance: self
                .players
                .iter()
                .map(|p| p.dominance.map(|c| self.kind(c)))
                .collect(),
            available_dominance: self.kinds(&self.available_dominance),
            rolls: None,
            eyrie: self
                .players
                .iter()
                .map(|p| {
                    p.state.eyrie().map(|e| EyrieProjection {
                        leader: e.leader.map(|l| format!("{l:?}")),
                        available: sorted(e.available.iter().map(|l| format!("{l:?}")).collect()),
                        decree: e
                            .decree
                            .iter()
                            .map(|col| {
                                sorted(
                                    col.iter()
                                        .map(|&c| match c {
                                            crate::factions::eyrie::DecreeCard::Vizier => {
                                                "vizier".into()
                                            }
                                            crate::factions::eyrie::DecreeCard::Card(id) => {
                                                self.kind(id)
                                            }
                                        })
                                        .collect(),
                                )
                            })
                            .collect(),
                    })
                })
                .collect(),
            alliance: self
                .players
                .iter()
                .map(|p| {
                    p.state.alliance().map(|a| AllianceProjection {
                        supporters: self.kinds(&a.supporters),
                        officers: a.officers,
                    })
                })
                .collect(),
        }
    }
}

impl GameState {
    fn project_vagabond(&self, player: usize) -> Option<VagabondProjection> {
        let v = self.players[player].state.vagabond()?;
        let names = quest_ids();
        let quest_names = |ids: &[u8]| -> Vec<String> {
            sorted(ids.iter().map(|&q| names[usize::from(q)].clone()).collect())
        };
        let mut items = Vec::new();
        for item in ITEMS {
            let mut copies = Vec::new();
            let mut ruin = 0;
            for state in ItemState::STATES {
                let name = item_name(item)
                    + if state.damaged { ":damaged" } else { "" }
                    + if state.exhausted { ":exhausted" } else { "" };
                let n = usize::from(v.items[item as usize][state.index()]);
                copies.extend(std::iter::repeat_n(name, n));
                ruin += if state.ruin { n } else { 0 };
            }
            // Law 9.7.3: conta solo quanti oggetti "R" ci sono per tipo, non quale copia lo è
            // (si usano allo stesso modo): il flag va alle prime copie in ordine
            copies.sort();
            for copy in copies.iter_mut().take(ruin) {
                copy.push_str(":ruin");
            }
            items.extend(copies);
        }
        Some(VagabondProjection {
            character: v.character.map(|c| format!("{c:?}")),
            // le foreste dopo le radure, come i nodi del gioco
            pawn: v.pawn.map(|node| {
                if node < crate::board::MAX_CLEARINGS {
                    node
                } else {
                    self.map.clearings.len() + node - crate::board::MAX_CLEARINGS
                }
            }),
            items: sorted(items),
            relationships: (0..self.players.len())
                .map(|p| {
                    self.has_relationship(player, p)
                        .then(|| match v.relationships[p] {
                            Relationship::Track(t) => t as i8,
                            Relationship::Hostile => -1,
                        })
                })
                .collect(),
            quests: quest_names(self.face_up_quests()),
            completed: quest_names(&v.completed),
            coalition: v.coalition,
        })
    }
}

/// Elementi di una lista ordinata non presenti nell'altra (in entrambe le direzioni).
fn multiset_distance<T: Ord>(a: &[T], b: &[T]) -> u32 {
    let (mut i, mut j, mut d) = (0, 0, 0);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Equal => {
                i += 1;
                j += 1;
            }
            std::cmp::Ordering::Less => {
                d += 1;
                i += 1;
            }
            std::cmp::Ordering::Greater => {
                d += 1;
                j += 1;
            }
        }
    }
    d + (a.len() - i + b.len() - j) as u32
}

/// Differenza nei pezzi di crafting usati (Law 4.1.1). Fuori da `distance`: crescono durante il
/// turno e tornano a zero alla fine, quindi non dicono se un ramo si avvicina al bersaglio; si
/// controllano solo all'arrivo.
fn crafters_distance(a: &Projection, b: &Projection) -> u32 {
    a.crafters_used
        .iter()
        .zip(&b.crafters_used)
        .flat_map(|(x, y)| x.iter().zip(y).map(|(p, q)| u32::from(p.abs_diff(*q))))
        .sum()
}

/// Punti da confrontare. Law 3.3.1: chi ha un Dominio attivo ha tolto il segnalino dal
/// tracciato, quindi i suoi punti non contano (il gioco tiene un numero e lo cala nel Tumulto).
fn scored_vp(p: &Projection) -> Vec<u32> {
    p.vp.iter()
        .enumerate()
        .map(|(i, &vp)| match p.dominance.get(i) {
            Some(Some(_)) => 0,
            _ => vp,
        })
        .collect()
}

/// Quanto dista una proiezione dall'altra: guida la ricerca (0 = uguali).
fn distance(a: &Projection, b: &Projection) -> u32 {
    let lists = |x: &[Vec<String>], y: &[Vec<String>]| -> u32 {
        x.iter().zip(y).map(|(p, q)| multiset_distance(p, q)).sum()
    };
    let mut d = scored_vp(a)
        .iter()
        .zip(&scored_vp(b))
        .map(|(x, y)| x.abs_diff(*y))
        .sum::<u32>();
    d += lists(&a.hands, &b.hands);
    for (x, y) in a.board.iter().zip(&b.board) {
        d += x
            .warriors
            .iter()
            .zip(&y.warriors)
            .map(|(p, q)| u32::from(p.abs_diff(*q)))
            .sum::<u32>();
        d += multiset_distance(&x.buildings, &y.buildings);
        d += multiset_distance(&x.tokens, &y.tokens);
        d += u32::from(x.ruin != y.ruin);
    }
    // come insieme: dopo un rimescolamento il gioco non manda l'ordine vero (le pescate si
    // controllano già con le mani)
    d += multiset_distance(&sorted(a.deck.clone()), &sorted(b.deck.clone()));
    d += multiset_distance(&a.discard, &b.discard);
    d += multiset_distance(&a.items, &b.items);
    d += lists(&a.player_items, &b.player_items);
    d += lists(&a.persistent, &b.persistent);
    d += a
        .dominance
        .iter()
        .zip(&b.dominance)
        .map(|(x, y)| u32::from(x != y))
        .sum::<u32>();
    d += multiset_distance(&a.available_dominance, &b.available_dominance);
    d += multiset_distance(&a.closed_paths, &b.closed_paths);
    d += u32::from(a.ferry != b.ferry);
    for (x, y) in a.eyrie.iter().zip(&b.eyrie) {
        if let (Some(x), Some(y)) = (x, y) {
            d += u32::from(x.leader != y.leader);
            d += multiset_distance(&x.available, &y.available);
            d += lists(&x.decree, &y.decree);
        }
    }
    for (x, y) in a.alliance.iter().zip(&b.alliance) {
        if let (Some(x), Some(y)) = (x, y) {
            d += multiset_distance(&x.supporters, &y.supporters);
            d += u32::from(x.officers.abs_diff(y.officers));
        }
    }
    for (x, y) in a.vagabond.iter().zip(&b.vagabond) {
        if let (Some(x), Some(y)) = (x, y) {
            d += u32::from(x.character != y.character);
            d += u32::from(x.pawn != y.pawn);
            d += multiset_distance(&x.items, &y.items);
            d += x
                .relationships
                .iter()
                .zip(&y.relationships)
                .map(|(p, q)| u32::from(p.unwrap_or(0).abs_diff(q.unwrap_or(0))))
                .sum::<u32>();
            d += multiset_distance(&x.quests, &y.quests);
            d += multiset_distance(&x.completed, &y.completed);
            d += u32::from(x.coalition != y.coalition);
        }
    }
    d
}

/// I campi diversi, per il messaggio d'errore.
fn describe(engine: &Projection, oracle: &Projection) -> String {
    let mut out = Vec::new();
    macro_rules! field {
        ($f:ident) => {
            if engine.$f != oracle.$f {
                out.push(format!(
                    "{}: motore {:?} / oracolo {:?}",
                    stringify!($f),
                    engine.$f,
                    oracle.$f
                ));
            }
        };
    }
    if scored_vp(engine) != scored_vp(oracle) {
        out.push(format!(
            "vp: motore {:?} / oracolo {:?}",
            engine.vp, oracle.vp
        ));
    }
    field!(hands);
    for (i, (x, y)) in engine.board.iter().zip(&oracle.board).enumerate() {
        if x != y {
            out.push(format!("radura {i}: motore {x:?} / oracolo {y:?}"));
        }
    }
    // come in `distance`: dopo un rimescolamento il gioco non manda l'ordine vero del mazzo
    let engine_deck = sorted(engine.deck.clone());
    let oracle_deck = sorted(oracle.deck.clone());
    if engine_deck != oracle_deck {
        out.push(format!(
            "deck: motore {engine_deck:?} / oracolo {oracle_deck:?}"
        ));
    }
    field!(discard);
    field!(items);
    field!(player_items);
    field!(persistent);
    field!(dominance);
    field!(available_dominance);
    field!(eyrie);
    field!(alliance);
    field!(closed_paths);
    field!(ferry);
    field!(crafters_used);
    field!(vagabond);
    field!(rolls);
    out.join("\n  ")
}

/// Permutazione che mette il mazzo del motore nell'ordine `target` (per tipo di carta).
fn permutation_to(g: &GameState, target: &[String]) -> Option<Vec<usize>> {
    let mut used = vec![false; g.deck.len()];
    target
        .iter()
        .map(|kind| {
            let i = (0..g.deck.len()).find(|&i| !used[i] && g.kind(g.deck[i]) == *kind)?;
            used[i] = true;
            Some(i)
        })
        .collect()
}

#[derive(Clone)]
enum TraceStep {
    Action(Action),
    Chance(ChanceOutcome),
}

/// Lista persistente dei passi del motore lungo il percorso trovato dalla ricerca (T4.8).
#[derive(Clone)]
struct Trace {
    prev: Option<Arc<Trace>>,
    step: TraceStep,
}

impl Trace {
    fn push(prev: &Option<Arc<Trace>>, step: TraceStep) -> Option<Arc<Trace>> {
        Some(Arc::new(Trace {
            prev: prev.clone(),
            step,
        }))
    }

    fn to_vec(mut cur: Option<Arc<Trace>>) -> Vec<TraceStep> {
        let mut steps = Vec::new();
        while let Some(node) = cur {
            steps.push(node.step.clone());
            cur = node.prev.clone();
        }
        steps.reverse();
        steps
    }
}

impl Drop for Trace {
    // distrugge la catena in modo iterativo: la drop automatica ricorre su `prev` e sfora lo
    // stack con tracce lunghe (migliaia di passi)
    fn drop(&mut self) {
        let mut cur = self.prev.take();
        while let Some(node) = cur {
            // si ferma al primo nodo condiviso con un altro ramo della ricerca
            cur = Arc::into_inner(node).and_then(|mut t| t.prev.take());
        }
    }
}

#[derive(Clone)]
struct Node {
    game: GameState,
    /// Prossimo ordine del mazzo da usare (0 = mescolamento iniziale, poi i Refill).
    shuffle: usize,
    /// Prossimo tiro di dadi del log da usare.
    dice: usize,
    trace: Option<Arc<Trace>>,
}

/// Il caso preso dal log: ordini del mazzo, dadi e setup del Vagabondo.
struct Luck {
    shuffles: Vec<Vec<String>>,
    dice: Option<Vec<[u8; 2]>>,
    /// Law 9.3.3: permutazione per `Chance::Quests`.
    quests: Option<Vec<usize>>,
    /// Law 9.3.4: permutazione per `Chance::RuinItems`.
    ruins: Option<Vec<usize>>,
}

impl Luck {
    fn new(r: &Replay) -> Result<Luck, String> {
        let quests = match &r.quests {
            None => None,
            Some(names) => Some(
                names
                    .iter()
                    .map(|n| quest_ids().iter().position(|q| q == n))
                    .collect::<Option<Vec<_>>>()
                    .ok_or(format!("{}: missione sconosciuta", r.game))?,
            ),
        };
        let ruins = match &r.ruin_items {
            None => None,
            Some(names) => Some(
                names
                    .iter()
                    .scan(Vec::new(), |used: &mut Vec<usize>, n| {
                        // Law 9.7.1: con due serie, la seconda copia di un tipo è k + 4
                        let k = (0..2 * RUIN_ITEMS.len()).find(|&k| {
                            item_name(RUIN_ITEMS[k % RUIN_ITEMS.len()]) == *n && !used.contains(&k)
                        });
                        used.extend(k);
                        Some(k)
                    })
                    .collect::<Option<Vec<_>>>()
                    .ok_or(format!("{}: oggetto delle rovine sconosciuto", r.game))?,
            ),
        };
        Ok(Luck {
            shuffles: std::iter::once(r.deck.clone())
                .chain(r.refills.iter().cloned())
                .collect(),
            dice: r.dice.clone(),
            quests,
            ruins,
        })
    }
}

/// Successori di un nodo: ogni azione legale, ogni tiro di dadi, il caso del log.
fn successors(node: &Node, luck: &Luck) -> Vec<Node> {
    let shuffles = &luck.shuffles;
    let g = &node.game;
    match g.pending() {
        Pending::GameOver { .. } => Vec::new(),
        Pending::Decision { .. } => g
            .legal_actions()
            .into_iter()
            .filter_map(|a: Action| {
                let mut next = node.clone();
                next.game.apply(a).ok()?;
                next.trace = Trace::push(&node.trace, TraceStep::Action(a));
                Some(next)
            })
            .collect(),
        // Law 4.3.3: il tiro successivo del log (il più alto va all'attaccante nel motore); senza
        // dadi nel log si provano tutti
        Pending::Chance(Chance::BattleDice) => {
            let rolls: Vec<[u8; 2]> = match &luck.dice {
                Some(dice) => dice
                    .get(node.dice)
                    .map(|&[a, b]| [a.max(b), a.min(b)])
                    .into_iter()
                    .collect(),
                None => (0..=3u8)
                    .flat_map(|hi| (0..=hi).map(move |lo| [hi, lo]))
                    .collect(),
            };
            rolls
                .into_iter()
                .filter_map(|dice| {
                    let mut next = node.clone();
                    let outcome = ChanceOutcome::Dice(dice);
                    next.game.resolve_chance(outcome.clone()).ok()?;
                    next.dice += 1;
                    next.trace = Trace::push(&node.trace, TraceStep::Chance(outcome));
                    Some(next)
                })
                .collect()
        }
        // Law 9.7.1: chi dei due Vagabondi prepara per primo (il log non lo dice)
        Pending::Chance(Chance::FirstVagabond) => (0..2)
            .filter_map(|i| {
                let mut next = node.clone();
                let outcome = ChanceOutcome::Index(i);
                next.game.resolve_chance(outcome.clone()).ok()?;
                next.trace = Trace::push(&node.trace, TraceStep::Chance(outcome));
                Some(next)
            })
            .collect(),
        Pending::Chance(Chance::RandomCard { cards }) => (0..*cards)
            .filter_map(|i| {
                let mut next = node.clone();
                let outcome = ChanceOutcome::Index(i);
                next.game.resolve_chance(outcome.clone()).ok()?;
                next.trace = Trace::push(&node.trace, TraceStep::Chance(outcome));
                Some(next)
            })
            .collect(),
        // le partite con queste fazioni non si leggono ancora dai log (`parse_faction`)
        Pending::Chance(
            Chance::MobDie
            | Chance::Relics { .. }
            | Chance::RelicForests { .. }
            | Chance::RelicValue { .. },
        ) => unreachable!("evento casuale di una fazione di espansione"),
        // i semi vengono dal log, prima di ogni altra cosa (`replay`)
        Pending::Chance(Chance::SuitMarkers { .. }) => unreachable!("semi casuali non dal log"),
        Pending::Chance(chance @ (Chance::Quests { .. } | Chance::RuinItems { .. })) => {
            let perm = match chance {
                Chance::Quests { .. } => luck.quests.clone(),
                _ => luck.ruins.clone(),
            };
            let mut next = node.clone();
            match perm {
                Some(p) => {
                    let outcome = ChanceOutcome::Permutation(p);
                    if next.game.resolve_chance(outcome.clone()).is_ok() {
                        next.trace = Trace::push(&node.trace, TraceStep::Chance(outcome));
                        vec![next]
                    } else {
                        Vec::new()
                    }
                }
                None => Vec::new(),
            }
        }
        Pending::Chance(Chance::Shuffle { cards }) => {
            // un rimescolamento che il gioco non ha ancora fatto (vedi `distance`): l'ordine non
            // si conosce, se ne prende uno qualsiasi
            let perm = match shuffles.get(node.shuffle) {
                Some(t) => permutation_to(g, t),
                None => Some((0..*cards).collect()),
            };
            let Some(perm) = perm else {
                return Vec::new();
            };
            let mut next = node.clone();
            let outcome = ChanceOutcome::Permutation(perm);
            if next.game.resolve_chance(outcome.clone()).is_err() {
                return Vec::new();
            }
            next.shuffle += 1;
            next.trace = Trace::push(&node.trace, TraceStep::Chance(outcome));
            vec![next]
        }
    }
}

/// Ricerca in ampiezza, da tutti i candidati, degli stati in attesa di una decisione (o finiti)
/// con la proiezione dell'oracolo: le sequenze di azioni più corte. Si tengono tutti gli stati
/// trovati a quella profondità, senza doppioni, perché percorsi con la stessa proiezione possono
/// lasciare stati nascosti diversi (es. quale carta del Decreto è già risolta). I rami che si
/// allontanano dal bersaglio più di `SLACK` si scartano. Err: la proiezione più vicina.
fn search(starts: Vec<Node>, target: &Projection, luck: &Luck) -> Result<Vec<Node>, Box<Miss>> {
    search_with_budget(starts, target, luck, MAX_NODES)
}

fn search_with_budget(
    starts: Vec<Node>,
    target: &Projection,
    luck: &Luck,
    max_nodes: usize,
) -> Result<Vec<Node>, Box<Miss>> {
    let at_rest = |n: &Node| !matches!(n.game.pending(), Pending::Chance(_));
    let mut level: Vec<(u32, Node)> = starts.into_iter().map(|n| (gap(&n, target), n)).collect();
    let limit = level.iter().map(|(d, _)| *d).min().unwrap_or(0) + SLACK;
    let mut best = level[0].clone();
    let mut ended = Vec::new();
    let mut explored = 0;
    for _ in 0..=MAX_DEPTH {
        let mut found: Vec<Node> = Vec::new();
        for (d, n) in &level {
            if let Pending::GameOver { winners } = n.game.pending() {
                ended.push((winners[0], n.trace.clone()));
            }
            if *d == 0
                && at_rest(n)
                && crafters_distance(&n.game.project(), target) == 0
                && !found.iter().any(|f| same_state(&f.game, &n.game))
            {
                found.push(n.clone());
            }
        }
        if !found.is_empty() {
            found.truncate(MAX_CANDIDATES);
            return Ok(found);
        }
        // il limite si controlla qui, dopo aver guardato l'ultimo livello generato
        if explored > max_nodes {
            break;
        }
        let mut next_level: Vec<(u32, Node)> = Vec::new();
        // stessi stati raggiunti in ordini diversi (es. sei scarti della Law 9.6.4): se ne tiene
        // uno, sennò le permutazioni esauriscono il budget. Raggruppati per proiezione, poi
        // confrontati per intero a meno dell'ordine delle pile di carte (`same_state`)
        let mut seen: HashMap<Projection, Vec<usize>> = HashMap::new();
        for (_, n) in &level {
            for next in successors(n, luck) {
                let projection = next.game.project();
                let d = gap_of(&projection, &next, target);
                if let Pending::GameOver { winners } = next.game.pending() {
                    ended.push((winners[0], next.trace.clone()));
                }
                if d < best.0 {
                    best = (d, next.clone());
                }
                if d > limit {
                    continue;
                }
                let same = seen.entry(projection).or_default();
                if same.iter().any(|&i| {
                    let m = &next_level[i].1;
                    m.dice == next.dice
                        && m.shuffle == next.shuffle
                        && same_state(&m.game, &next.game)
                }) {
                    continue;
                }
                same.push(next_level.len());
                next_level.push((d, next));
            }
        }
        explored += next_level.len();
        if next_level.is_empty() {
            break;
        }
        level = next_level;
    }
    let nearest = best.1;
    let mut closest = nearest.game.project();
    closest.rolls = target.rolls.map(|_| nearest.dice);
    Err(Box::new(Miss {
        closest,
        ended,
        nearest,
    }))
}

/// Distanza dal bersaglio contando anche i tiri di dadi del log già usati.
fn gap(n: &Node, target: &Projection) -> u32 {
    gap_of(&n.game.project(), n, target)
}

/// Come `gap`, con la proiezione di `n` già calcolata.
fn gap_of(projection: &Projection, n: &Node, target: &Projection) -> u32 {
    let rolls = target.rolls.map_or(0, |r| r.abs_diff(n.dice));
    distance(projection, target).saturating_add(u32::try_from(rolls).unwrap_or(u32::MAX))
}

/// Stesso stato per le regole, a meno dell'ordine delle pile di carte che non ne hanno uno:
/// scarti (Law 1.2.2 e 2.1: pila scoperta, che si rimescola per fare il mazzo), mani con le carte
/// viste dagli altri, Sostenitori, carte fabbricate e Domini disponibili; la proiezione li ordina
/// tutti. Pagare o scartare le stesse carte in ordini diversi, come i sostenitori della Law
/// 8.4.2.II uno alla volta, dà stati diversi solo lì: tenerli tutti moltiplica i candidati
/// (4! = 24 per una Diffusione con la Legge Marziale) e i nodi della ricerca.
fn same_state(a: &GameState, b: &GameState) -> bool {
    a == b || (reordered(a, b) && unordered(a) == unordered(b))
}

/// Le pile di `unordered` hanno le stesse carte e almeno una è in un altro ordine: solo allora
/// serve confrontare le copie ordinate. Con pile uguali `a != b` dipende da altro; con carte
/// diverse, il caso più frequente nella ricerca, gli stati sono diversi.
fn reordered(a: &GameState, b: &GameState) -> bool {
    fn supporters(p: &Player) -> &[CardId] {
        p.state.alliance().map_or(&[], |s| &s.supporters)
    }
    let mut piles = vec![
        permuted(&a.discard, &b.discard),
        permuted(&a.available_dominance, &b.available_dominance),
    ];
    for (p, q) in a.players.iter().zip(&b.players) {
        piles.extend([
            permuted(&p.hand, &q.hand),
            permuted(&p.known, &q.known),
            permuted(&p.crafted, &q.crafted),
            permuted(supporters(p), supporters(q)),
        ]);
    }
    piles.iter().all(Option::is_some) && piles.contains(&Some(true))
}

/// Due pile: `Some(false)` uguali, `Some(true)` stesse carte in un altro ordine, `None` diverse.
fn permuted<T: Ord + Clone>(x: &[T], y: &[T]) -> Option<bool> {
    if x == y {
        return Some(false);
    }
    let (mut x, mut y) = (x.to_vec(), y.to_vec());
    x.sort_unstable();
    y.sort_unstable();
    (x == y).then_some(true)
}

/// Copia di `game` con le pile di carte senza ordine ordinate per id.
fn unordered(game: &GameState) -> GameState {
    let mut g = game.clone();
    g.discard.sort_unstable();
    g.available_dominance.sort_unstable();
    for p in &mut g.players {
        p.hand.sort_unstable();
        p.known.sort_unstable();
        p.crafted.sort_unstable();
        if let FactionState::Alliance(a) = &mut p.state {
            a.supporters.sort_unstable();
        }
    }
    g
}

fn data(path: &str) -> String {
    let full = format!("{}/../../data/{path}", env!("CARGO_MANIFEST_DIR"));
    std::fs::read_to_string(&full).unwrap_or_else(|e| panic!("{full}: {e}"))
}

fn parse_faction(name: &str) -> Result<Faction, String> {
    match name {
        "Marquise" | "marquise" => Ok(Faction::Marquise),
        "Eyrie" | "eyrie" => Ok(Faction::Eyrie),
        "Alliance" | "alliance" => Ok(Faction::Alliance),
        "Vagabond" | "vagabond" => Ok(Faction::Vagabond),
        other => Err(format!("fazione sconosciuta: {other}")),
    }
}

/// Costruisce lo stato iniziale della partita condiviso tra `replay_core` e `OracleMirror::new`,
/// risolvendo gli eventuali segnalini seme casuali (Law A.1).
fn setup_initial_game(
    map: Map,
    cards: CardDb,
    factions: &[String],
    suits: &[Suit],
    label: &str,
) -> Result<GameState, String> {
    // Law A.1: usa i semi del log anche su mappe con semi stampati se RandomSuits li ha cambiati
    let random_suits = !suits.is_empty()
        && map
            .clearings
            .iter()
            .zip(suits)
            .any(|(c, &s)| c.suit != Some(s));
    let parsed_factions = factions
        .iter()
        .map(|f| parse_faction(f))
        .collect::<Result<Vec<_>, _>>()?;
    let config = Config {
        factions: parsed_factions,
        seed: 0,
        random_suits,
    };
    let mut game =
        GameState::new(Arc::new(map), Arc::new(cards), config).map_err(|e| format!("{e:?}"))?;
    if let Pending::Chance(Chance::SuitMarkers { .. }) = game.pending() {
        // a ogni radura un segnalino ancora libero del seme del log
        let mut used = [false; SUIT_MARKERS.len()];
        let perm = suits
            .iter()
            .map(|&suit| {
                let m = (0..used.len()).find(|&m| !used[m] && SUIT_MARKERS[m] == suit)?;
                used[m] = true;
                Some(m)
            })
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| format!("{label}: semi delle radure non validi"))?;
        game.resolve_chance(ChanceOutcome::Permutation(perm))
            .map_err(|e| format!("{label}: {e:?}"))?;
    }
    // il gioco digitale rimescola gli scarti alla pescata successiva, non subito (Law 2.1)
    game.delayed_refill = true;
    // dà alla n-esima Simpatia i punti della casella n-1 (Law 8.4.2.III, T4.10)
    game.digital_sympathy_vp = true;
    // e non aggiunge le S dell'Arbitro arruolato ai colpi del difensore (Law V.5.2)
    game.digital_arbiter = true;
    Ok(game)
}

/// Campioni `(osservazione, maschera, azione, fazione)` esportati lungo il percorso trovato dal
/// replay (T4.8, Behavioral Cloning).
pub struct ReplaySamples {
    pub clearings: Vec<f32>,
    pub global: Vec<f32>,
    pub mask: Vec<u8>,
    pub action: Vec<i64>,
    pub faction: Vec<u8>,
    pub count: usize,
    pub global_features: usize,
    pub action_space_size: usize,
    pub truncated: bool,
}

struct ReplayOutcome {
    initial: GameState,
    trace: Option<Arc<Trace>>,
    #[allow(dead_code)]
    skipped: Vec<u64>,
}

/// Rigioca una partita; Ok con lo stato iniziale dopo SuitMarkers, la traccia e i seq saltati.
fn replay_core(r: &Replay, map: Map, cards: CardDb) -> Result<ReplayOutcome, String> {
    let game = setup_initial_game(map, cards, &r.factions, &r.suits, &r.game)?;
    let initial = game.clone();
    let luck = Luck::new(r)?;
    let mut nodes = vec![Node {
        game,
        shuffle: 0,
        dice: 0,
        trace: None,
    }];
    // nodi da cui è partita la ricerca di ciascun punto di controllo (per tornare indietro)
    let mut starts: Vec<Option<Vec<Node>>> = vec![None; r.checkpoints.len()];
    let mut skipped = Vec::new();
    let mut k = 0;
    while k < r.checkpoints.len() {
        let cp = &r.checkpoints[k];
        starts[k] = Some(nodes.clone());
        match search(nodes.clone(), &cp.state, &luck) {
            Ok(found) => nodes = found,
            Err(miss) => {
                // il gioco a volte chiede in un punto in cui il motore non si ferma (es. una
                // conferma dopo lo scarto, una scelta con una sola opzione): si salta se uno dei
                // punti successivi si raggiunge. Un punto così a volte si raggiunge per una strada
                // sbagliata ma compatibile (es. una battaglia senza colpi): allora si riparte da
                // prima di quel punto, saltandolo.
                let detour = (1..=MAX_SKIPPED)
                    .flat_map(|n| (0..=n).map(move |back| (back, n - back)))
                    .find_map(|(back, ahead)| {
                        let from = starts.get(k.checked_sub(back)?)?.as_ref()?;
                        let target = r.checkpoints.get(k + ahead)?;
                        let found = search(from.clone(), &target.state, &luck).ok()?;
                        Some((back, ahead, found))
                    });
                match detour {
                    Some((back, ahead, found)) => {
                        skipped.extend(r.checkpoints[k - back..k + ahead].iter().map(|c| c.seq));
                        // i punti saltati all'indietro erano sulla strada sbagliata
                        for s in &mut starts[k - back + 1..=k] {
                            *s = None;
                        }
                        nodes = found;
                        k += ahead;
                    }
                    // Law 3.1: il motore chiude appena si arriva a 30, il gioco finisce prima
                    // l'azione in corso; i punti successivi non contano se il vincitore è lo
                    // stesso
                    _ => {
                        if let Some(w) = r.winner {
                            if let Some((_, tr)) = miss.ended.iter().find(|(ew, _)| *ew == w) {
                                return Ok(ReplayOutcome {
                                    initial,
                                    trace: tr.clone(),
                                    skipped,
                                });
                            }
                        }
                        return Err(format!(
                            "{}: punto di controllo {k}/{} (seq {}) irraggiungibile\n  {}",
                            r.game,
                            r.checkpoints.len(),
                            cp.seq,
                            describe(&miss.closest, &cp.state)
                        ));
                    }
                }
            }
        }
        k += 1;
    }
    let chosen = if r.truncated.is_none() {
        let Some(done) = nodes
            .iter()
            .find(|n| matches!(n.game.pending(), Pending::GameOver { .. }))
        else {
            return Err(format!(
                "{}: l'oracolo ha finito la partita, il motore no",
                r.game
            ));
        };
        done
    } else {
        nodes
            .first()
            .ok_or_else(|| format!("{}: nessuno stato finale", r.game))?
    };
    Ok(ReplayOutcome {
        initial,
        trace: chosen.trace.clone(),
        skipped,
    })
}

/// Rigioca una partita; Ok con i `seq` dei punti di controllo saltati, Err con il primo che il
/// motore non raggiunge.
#[cfg(test)]
pub(crate) fn replay(r: &Replay) -> Result<Vec<u64>, String> {
    let map = Map::from_json(&data(&format!("maps/{}.json", r.map))).map_err(|e| e.to_string())?;
    let cards = CardDb::from_json(&data("cards/base.json")).map_err(|e| e.to_string())?;
    replay_core(r, map, cards).map(|o| o.skipped)
}

/// Rigioca un replay e chiama `visit(stato, azione)` prima di ogni decisione del percorso
/// trovato, con l'azione che il gioco ha scelto; restituisce se il replay è troncato e lo stato
/// finale.
pub fn visit_replay_decisions(
    replay_json: &str,
    map_json: &str,
    cards_json: &str,
    mut visit: impl FnMut(&GameState, Action) -> Result<(), String>,
) -> Result<(bool, GameState), String> {
    let r: Replay = serde_json::from_str(replay_json).map_err(|e| e.to_string())?;
    let map = Map::from_json(map_json).map_err(|e| e.to_string())?;
    let cards = CardDb::from_json(cards_json).map_err(|e| e.to_string())?;
    let ReplayOutcome {
        initial: mut game,
        trace,
        ..
    } = replay_core(&r, map, cards)?;
    for step in Trace::to_vec(trace) {
        match step {
            TraceStep::Action(action) => {
                if !matches!(game.pending(), Pending::Decision { .. }) {
                    return Err(format!("{}: traccia incoerente (attesa decisione)", r.game));
                }
                visit(&game, action).map_err(|e| format!("{}: {e}", r.game))?;
                game.apply(action)
                    .map_err(|e| format!("{}: errore replay azione {e:?}", r.game))?;
            }
            TraceStep::Chance(outcome) => {
                game.resolve_chance(outcome)
                    .map_err(|e| format!("{}: errore replay caso {e:?}", r.game))?;
            }
        }
    }
    Ok((r.truncated.is_some(), game))
}

/// Esporta tutte le coppie `(osservazione, maschera, azione, fazione)` del percorso trovato dal
/// replay (T4.8). Con `skip_forced = true` salta le decisioni con una sola azione legale.
pub fn export_replay_samples(
    replay_json: &str,
    map_json: &str,
    cards_json: &str,
    skip_forced: bool,
) -> Result<ReplaySamples, String> {
    let mut clearings = Vec::new();
    let mut global = Vec::new();
    let mut mask_all = Vec::new();
    let mut action_all = Vec::new();
    let mut faction_all = Vec::new();
    let (truncated, game) =
        visit_replay_decisions(replay_json, map_json, cards_json, |game, action| {
            let Pending::Decision { player, .. } = *game.pending() else {
                unreachable!("visit_replay_decisions visita solo decisioni");
            };
            let mask = game.action_mask();
            let legal = mask.iter().filter(|&&b| b != 0).count();
            let idx = game
                .encode_action(action)
                .ok_or_else(|| format!("azione non codificabile {action:?}"))?;
            if !skip_forced || legal > 1 {
                let obs = game.observe(player);
                clearings.extend_from_slice(&obs.clearings);
                global.extend_from_slice(&obs.global);
                mask_all.extend_from_slice(&mask);
                action_all.push(idx as i64);
                faction_all.push(game.players[player].faction as u8);
            }
            Ok(())
        })?;
    let (global_features, action_space_size) = (game.global_features(), game.action_space_size());
    let count = action_all.len();
    Ok(ReplaySamples {
        clearings,
        global,
        mask: mask_all,
        action: action_all,
        faction: faction_all,
        count,
        global_features,
        action_space_size,
        truncated,
    })
}

/// Sposta in cima al mazzo le carte pescate dal gioco dopo un rimescolamento (ordine ancora
/// ignoto finché non escono dal mazzo; non viola Law 1.2.1 perché `observe` nasconde il mazzo).
fn align_deck_front(g: &mut GameState, drawn: &[String]) {
    let mut pos = 0;
    for kind in drawn {
        if let Some(rel) = g.deck[pos..].iter().position(|&c| g.kind(c) == *kind) {
            g.deck.swap(pos, pos + rel);
            pos += 1;
        }
    }
}

fn parse_quests(names: &[String]) -> Result<Vec<usize>, String> {
    names
        .iter()
        .map(|n| quest_ids().iter().position(|q| q == n))
        .collect::<Option<Vec<_>>>()
        .ok_or_else(|| "missione sconosciuta".to_string())
}

fn parse_ruin_items(names: &[String]) -> Result<Vec<usize>, String> {
    // Law 9.7.1: con due serie, la seconda copia di un tipo è k + 4
    names
        .iter()
        .scan(Vec::new(), |used: &mut Vec<usize>, n| {
            let k = (0..2 * RUIN_ITEMS.len())
                .find(|&k| item_name(RUIN_ITEMS[k % RUIN_ITEMS.len()]) == *n && !used.contains(&k));
            used.extend(k);
            Some(k)
        })
        .collect::<Option<Vec<_>>>()
        .ok_or_else(|| "oggetto delle rovine sconosciuto".to_string())
}

/// Specchio incrementale del motore contro una partita live del gioco digitale (T4.7).
/// Mantiene l'insieme dei nodi candidati sincronizzati con le proiezioni dell'oracolo, con una
/// breve storia per saltare richieste intermedie del gioco dove il motore non si ferma.
pub struct OracleMirror {
    nodes: Vec<Node>,
    history: Vec<Vec<Node>>,
    luck: Luck,
}

impl OracleMirror {
    pub fn new(
        map_json: &str,
        cards_json: &str,
        factions: &[String],
        suits: &[String],
        deck: Vec<String>,
        quests: Option<Vec<String>>,
        ruin_items: Option<Vec<String>>,
    ) -> Result<Self, String> {
        let map = Map::from_json(map_json).map_err(|e| e.to_string())?;
        let cards = CardDb::from_json(cards_json).map_err(|e| e.to_string())?;
        let parsed_suits: Vec<Suit> = suits
            .iter()
            .map(|s| match s.as_str() {
                "fox" => Ok(Suit::Fox),
                "mouse" => Ok(Suit::Mouse),
                "rabbit" => Ok(Suit::Rabbit),
                "bird" => Ok(Suit::Bird),
                other => Err(format!("seme sconosciuto: {other}")),
            })
            .collect::<Result<_, _>>()?;
        let game = setup_initial_game(map, cards, factions, &parsed_suits, "oracle_mirror")?;
        let quests = match quests {
            Some(q) => Some(parse_quests(&q)?),
            None => None,
        };
        let ruins = match ruin_items {
            Some(r) => Some(parse_ruin_items(&r)?),
            None => None,
        };
        let node = Node {
            game,
            shuffle: 0,
            dice: 0,
            trace: None,
        };
        Ok(Self {
            nodes: vec![node],
            history: Vec::new(),
            luck: Luck {
                shuffles: vec![deck],
                dice: Some(Vec::new()),
                quests,
                ruins,
            },
        })
    }

    /// Imposta il caso iniziale del Vagabondo (missioni e oggetti sotto le rovine, Law 9.3.3/9.3.4)
    /// appena il gioco lo ha generato.
    pub fn set_vagabond_setup(
        &mut self,
        quests: Option<Vec<String>>,
        ruin_items: Option<Vec<String>>,
    ) -> Result<(), String> {
        if let Some(q) = quests {
            self.luck.quests = Some(parse_quests(&q)?);
        }
        if let Some(r) = ruin_items {
            self.luck.ruins = Some(parse_ruin_items(&r)?);
        }
        Ok(())
    }

    /// Avanza i candidati fino alla proiezione JSON corrente del gioco digitale.
    /// Se non si raggiunge dai nodi correnti, riprova dagli ultimi `MAX_SKIPPED` punti di controllo
    /// salvati in storia (per saltare richieste del gioco dove il motore non si ferma).
    /// Se non si raggiunge neanche da lì, Err e lo specchio passa allo stato più vicino trovato.
    pub fn sync_json(
        &mut self,
        projection_json: &str,
        new_dice: Vec<[u8; 2]>,
        new_refills: Vec<Vec<String>>,
        drawn_after_refill: Vec<String>,
    ) -> Result<usize, String> {
        let target: Projection = serde_json::from_str(projection_json)
            .map_err(|e| format!("proiezione invalida: {e}"))?;
        self.sync(&target, new_dice, new_refills, &drawn_after_refill)
    }

    pub(crate) fn sync(
        &mut self,
        target: &Projection,
        new_dice: Vec<[u8; 2]>,
        new_refills: Vec<Vec<String>>,
        drawn_after_refill: &[String],
    ) -> Result<usize, String> {
        if let Some(dice) = &mut self.luck.dice {
            dice.extend(new_dice);
        }
        self.luck.shuffles.extend(new_refills);
        // Riallinea solo i nodi correnti (non `self.history`, che precede le pescate correnti)
        if !drawn_after_refill.is_empty() {
            for n in &mut self.nodes {
                if n.shuffle >= FIRST_REFILL_SHUFFLE {
                    align_deck_front(&mut n.game, drawn_after_refill);
                }
            }
        }
        match search_with_budget(self.nodes.clone(), target, &self.luck, LIVE_MAX_NODES) {
            Ok(found) => {
                self.push_history(self.nodes.clone());
                self.nodes = found;
                Ok(self.nodes.len())
            }
            Err(first_miss) => {
                let start_back = self.history.len().saturating_sub(LIVE_MAX_BACKTRACK);
                for back in (start_back..self.history.len()).rev() {
                    if let Ok(found) = search_with_budget(
                        self.history[back].clone(),
                        target,
                        &self.luck,
                        LIVE_MAX_NODES,
                    ) {
                        self.history.truncate(back + 1);
                        self.nodes = found;
                        return Ok(self.nodes.len());
                    }
                }
                let Miss {
                    closest, nearest, ..
                } = *first_miss;
                let err = describe(&closest, target);
                // Ponte (T4.7): il gioco è dove il motore non arriva (regola divergente o richiesta
                // dove il motore non si ferma). Lo specchio passa allo stato più vicino, così la
                // policy decide da lì e le ricerche successive ripartono da lì invece di fallire
                // tutte; i nodi di prima restano in storia per riagganciarsi se era solo un punto
                // di controllo saltato. Uno stato finito non si adotta: il ponte smetterebbe di
                // sincronizzare per il resto della partita
                if !matches!(nearest.game.pending(), Pending::GameOver { .. }) {
                    let previous = std::mem::replace(&mut self.nodes, vec![nearest]);
                    self.push_history(previous);
                }
                Err(err)
            }
        }
    }

    /// Restituisce un `GameState` sincronizzato; se `decider` è indicato, preferisce un candidato
    /// in attesa proprio di quel giocatore.
    pub fn state(&self, decider: Option<usize>) -> Option<GameState> {
        if let Some(want) = decider {
            if let Some(n) = self.nodes.iter().find(
                |n| matches!(n.game.pending(), Pending::Decision { player, .. } if *player == want),
            ) {
                return Some(n.game.clone());
            }
        }
        self.nodes.first().map(|n| n.game.clone())
    }

    /// Giocatori in attesa di decisione tra i candidati correnti (diagnostica).
    pub fn candidate_deciders(&self) -> Vec<Option<usize>> {
        self.nodes
            .iter()
            .map(|n| match n.game.pending() {
                Pending::Decision { player, .. } => Some(*player),
                _ => None,
            })
            .collect()
    }

    /// Avanza un clone dei candidati correnti (senza mutare lo specchio) fino a una decisione
    /// pendente per `seat` sul passo `step_prefix` (`"VagabondDamage"`, `"RemovePieces"`,
    /// `"BattleAmbush"`, `"BattleEffects"`, `"FieldHospital"`, `"Outrage"`, o `""` per qualsiasi
    /// passo), usando eventuali dadi reali `extra_dice` non ancora sincronizzati (es. durante
    /// `BattleFight`, Law 4.3.3 / 9.2.7).
    pub fn find_decision(
        &self,
        seat: usize,
        step_prefix: &str,
        extra_dice: Vec<[u8; 2]>,
        clearing_hint: Option<usize>,
        hits_hint: Option<u8>,
    ) -> Option<GameState> {
        use std::collections::VecDeque;
        let dice = match &self.luck.dice {
            Some(existing) => {
                let mut combined = existing.clone();
                combined.extend(extra_dice);
                Some(combined)
            }
            None => Some(extra_dice),
        };
        let luck = Luck {
            shuffles: self.luck.shuffles.clone(),
            dice,
            quests: self.luck.quests.clone(),
            ruins: self.luck.ruins.clone(),
        };
        let matches_target = |g: &GameState| -> Option<u8> {
            let Pending::Decision { player, .. } = g.pending() else {
                return None;
            };
            if *player != seat {
                return None;
            }
            let step = g.current_step()?;
            match step_prefix {
                "" => Some(2),
                "VagabondDamage" => match step {
                    Step::VagabondDamage { left, .. } => {
                        if hits_hint.is_none() || hits_hint == Some(left) {
                            Some(2)
                        } else {
                            Some(1)
                        }
                    }
                    _ => None,
                },
                "BattleAmbush" => match step {
                    Step::BattleAmbush { clearing, .. } => {
                        if clearing_hint.is_none() || clearing_hint == Some(clearing) {
                            Some(2)
                        } else {
                            Some(1)
                        }
                    }
                    _ => None,
                },
                "BattleEffects" => match step {
                    Step::BattleEffects { clearing, .. } => {
                        if clearing_hint.is_none() || clearing_hint == Some(clearing) {
                            Some(2)
                        } else {
                            Some(1)
                        }
                    }
                    _ => None,
                },
                "FieldHospital" => match step {
                    Step::FieldHospital { clearing, .. } => {
                        if clearing_hint.is_none() || clearing_hint == Some(clearing) {
                            Some(2)
                        } else {
                            Some(1)
                        }
                    }
                    _ => None,
                },
                // Law 4.3.6: edifici e segnalini che chi subisce i colpi sceglie di perdere
                "RemovePieces" => match step {
                    Step::RemovePieces { clearing, .. } => {
                        if clearing_hint.is_none() || clearing_hint == Some(clearing) {
                            Some(2)
                        } else {
                            Some(1)
                        }
                    }
                    _ => None,
                },
                "Outrage" => matches!(step, Step::Outrage { .. }).then_some(2),
                _ => None,
            }
        };

        let battle_search = matches!(
            step_prefix,
            "VagabondDamage" | "BattleAmbush" | "BattleEffects" | "RemovePieces"
        );
        let max_depth = 8usize;
        let max_nodes = 8_000usize;
        let mut queue: VecDeque<(Node, usize)> =
            self.nodes.iter().cloned().map(|n| (n, 0)).collect();
        let mut visited = 0usize;
        let mut fallback_match: Option<GameState> = None;

        while let Some((node, depth)) = queue.pop_front() {
            if let Some(prio) = matches_target(&node.game) {
                if prio >= 2 {
                    return Some(node.game);
                }
                if fallback_match.is_none() {
                    fallback_match = Some(node.game.clone());
                }
            }
            if depth >= max_depth || visited >= max_nodes {
                continue;
            }
            let children: Vec<Node> = match node.game.pending() {
                Pending::Chance(_) => successors(&node, &luck),
                Pending::Decision { player, question } => {
                    let decider = *player;
                    let mut actions = node.game.legal_actions();
                    if battle_search {
                        if let Some(ch) = clearing_hint {
                            match node.game.current_step() {
                                Some(Step::BattleClearing { .. }) => {
                                    actions.retain(|a| *a == Action::Clearing(ch));
                                }
                                Some(Step::BattleDefender { clearing, .. })
                                    if clearing == ch
                                        && decider != seat
                                        && actions.contains(&Action::Player(seat)) =>
                                {
                                    actions.retain(|a| *a == Action::Player(seat));
                                }
                                _ => {}
                            }
                        }
                        actions.sort_by_key(|a| match (a, question) {
                            (Action::Button(i), Question::Buttons(btns))
                                if btns.get(*i) == Some(&Button::Battle) =>
                            {
                                0u8
                            }
                            (Action::Pass, _) => 1,
                            (Action::Button(_), _) => 3,
                            _ => 2,
                        });
                    }
                    actions
                        .into_iter()
                        .filter_map(|a| {
                            let mut next = node.clone();
                            next.game.apply(a).ok()?;
                            Some(next)
                        })
                        .collect()
                }
                Pending::GameOver { .. } => Vec::new(),
            };
            for child in children {
                visited += 1;
                if visited > max_nodes {
                    break;
                }
                queue.push_back((child, depth + 1));
            }
        }
        fallback_match
    }

    fn push_history(&mut self, nodes: Vec<Node>) {
        self.history.push(nodes);
        if self.history.len() > MAX_SKIPPED {
            self.history.remove(0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    /// Partita del motore registrata come farebbe il convertitore: proiezione a ogni decisione,
    /// ordine del mazzo dopo ogni mescolamento.
    fn record_random_game(seed: u64) -> Replay {
        record_random_game_on("fall", seed)
    }

    fn record_random_game_on(name: &str, seed: u64) -> Replay {
        record_random_game_with(name, &["Eyrie", "Marquise"], seed)
    }

    fn record_random_game_with(name: &str, factions: &[&str], seed: u64) -> Replay {
        let map = Map::from_json(&data(&format!("maps/{name}.json"))).unwrap();
        let cards = CardDb::from_json(&data("cards/base.json")).unwrap();
        let config = Config {
            factions: factions.iter().map(|f| parse_faction(f).unwrap()).collect(),
            seed,
            random_suits: false,
        };
        let mut g = GameState::new(Arc::new(map), Arc::new(cards), config).unwrap();
        // la partita registrata fa da gioco digitale: rimescola alla pescata (Law 2.1, T4.7),
        // conta i punti Simpatia del gioco (Law 8.4.2.III, T4.10) e l'Arbitro non aggiunge le sue
        // S ai colpi (Law V.5.2, T4.10)
        g.delayed_refill = true;
        g.digital_sympathy_vp = true;
        g.digital_arbiter = true;
        let mut pick = Rng::new(seed);
        let mut shuffles = Vec::new();
        let (mut quests, mut ruin_items) = (None, None);
        let mut dice = Vec::new();
        let mut checkpoints: Vec<Checkpoint> = Vec::new();
        for seq in 0.. {
            match g.pending().clone() {
                Pending::Chance(c) => {
                    let outcome = g.sample_chance().unwrap();
                    // dopo il mescolamento il motore pesca subito: l'ordine si ricava dalla
                    // permutazione, come il convertitore lo legge alla fine del Refill
                    if let (Chance::Shuffle { .. }, ChanceOutcome::Permutation(p)) = (&c, &outcome)
                    {
                        shuffles.push(p.iter().map(|&i| g.kind(g.deck[i])).collect());
                    }
                    if let ChanceOutcome::Dice(d) = outcome {
                        dice.push(d);
                    }
                    if let ChanceOutcome::Permutation(p) = &outcome {
                        let names = quest_ids();
                        match c {
                            Chance::Quests { .. } => {
                                quests = Some(p.iter().map(|&i| names[i].clone()).collect());
                            }
                            Chance::RuinItems { .. } => {
                                ruin_items =
                                    Some(p.iter().map(|&i| item_name(RUIN_ITEMS[i % 4])).collect());
                            }
                            _ => {}
                        }
                    }
                    g.resolve_chance(outcome).unwrap();
                    continue;
                }
                _ => {
                    let mut state = g.project();
                    state.rolls = Some(dice.len());
                    if checkpoints.last().is_none_or(|c| c.state != state) {
                        checkpoints.push(Checkpoint { seq, state });
                    }
                }
            }
            if matches!(g.pending(), Pending::GameOver { .. }) {
                break;
            }
            let actions = g.legal_actions();
            let a = actions[pick.below(actions.len() as u64) as usize];
            g.apply(a).unwrap();
        }
        let mut shuffles = shuffles.into_iter();
        Replay {
            game: format!("casuale {name} {seed}"),
            map: name.into(),
            factions: factions.iter().map(|f| f.to_string()).collect(),
            suits: g.map().clearings.iter().map(|c| c.suit.unwrap()).collect(),
            deck: shuffles.next().unwrap(),
            refills: shuffles.collect(),
            checkpoints,
            truncated: None,
            quests,
            ruin_items,
            dice: Some(dice),
            winner: match g.pending() {
                Pending::GameOver { winners } => Some(winners[0]),
                _ => None,
            },
        }
    }

    #[test]
    fn engine_games_replay_through_their_own_projections() {
        // il replayer ritrova le azioni di partite del motore stesso
        for name in ["fall", "winter", "lake", "mountain"] {
            for seed in 0..5 {
                let r = record_random_game_on(name, seed);
                replay(&r).unwrap();
            }
        }
    }

    #[test]
    fn three_faction_games_with_the_alliance_replay_through_their_own_projections() {
        // T3.7: basi, simpatia, sostenitori e ufficiali nella proiezione
        for seed in 0..5 {
            let r = record_random_game_with("fall", &["Marquise", "Eyrie", "Alliance"], seed);
            let last = &r.checkpoints.last().unwrap().state;
            assert!(last.alliance[2].is_some(), "seme {seed}");
            replay(&r).unwrap();
        }
    }

    #[test]
    fn three_faction_games_with_the_vagabond_replay_through_their_own_projections() {
        // T3.8: personaggio, pedina, oggetti, relazioni e missioni nella proiezione; missioni e
        // rovine dal caso registrato
        for seed in 0..5 {
            let r = record_random_game_with("fall", &["Marquise", "Eyrie", "Vagabond"], seed);
            assert!(r.quests.is_some() && r.ruin_items.is_some());
            let last = &r.checkpoints.last().unwrap().state;
            assert!(
                last.vagabond[2].as_ref().unwrap().character.is_some(),
                "seme {seed}"
            );
            replay(&r).unwrap();
        }
    }

    #[test]
    fn a_changed_checkpoint_is_reported() {
        let mut r = record_random_game(0);
        let k = r.checkpoints.len() / 2;
        // da k in poi: il punto alterato non si può saltare
        for cp in &mut r.checkpoints[k..] {
            cp.state.vp[0] += 7;
        }
        let err = replay(&r).unwrap_err();
        assert!(err.contains(&format!("punto di controllo {k}/")), "{err}");
        assert!(err.contains("vp:"), "{err}");
    }

    #[test]
    fn battle_dice_come_from_the_log_in_order() {
        // Law 4.3.3: con i dadi del log si tira solo il prossimo; senza, tutti i 10 tiri
        let r = record_random_game(0);
        assert!(!r.dice.as_ref().unwrap().is_empty());
        let map = Map::from_json(&data("maps/fall.json")).unwrap();
        let cards = CardDb::from_json(&data("cards/base.json")).unwrap();
        let config = Config {
            factions: vec![Faction::Eyrie, Faction::Marquise],
            seed: 0,
            random_suits: false,
        };
        let mut g = GameState::new(Arc::new(map), Arc::new(cards), config).unwrap();
        let mut pick = Rng::new(0);
        while g.pending() != &Pending::Chance(Chance::BattleDice) {
            if let Pending::Chance(_) = g.pending() {
                let outcome = g.sample_chance().unwrap();
                g.resolve_chance(outcome).unwrap();
            } else {
                let actions = g.legal_actions();
                g.apply(actions[pick.below(actions.len() as u64) as usize])
                    .unwrap();
            }
        }
        let mut luck = Luck::new(&r).unwrap();
        let node = Node {
            game: g,
            shuffle: 0,
            dice: 0,
            trace: None,
        };
        luck.dice = Some(vec![[1, 3]]);
        let next = successors(&node, &luck);
        assert_eq!(next.len(), 1);
        assert_eq!(next[0].dice, 1);
        assert!(successors(&next[0], &luck).iter().all(|n| n.dice == 1));
        let exhausted = Node {
            dice: 1,
            ..node.clone()
        };
        assert!(successors(&exhausted, &luck).is_empty());
        luck.dice = None;
        assert_eq!(successors(&node, &luck).len(), 10);
        replay(&r).unwrap();
    }

    #[test]
    fn the_projection_counts_used_crafting_pieces_by_suit() {
        // Law 4.1.1 (T4.7): il gioco segna i pezzi usati; per pagare conta solo il seme
        use crate::board::BuildingKind;
        use crate::testutil::{game, place_buildings};
        let mut g = game(2);
        place_buildings(&mut g, 0, 1, BuildingKind::Workshop, 2); // volpe
        place_buildings(&mut g, 2, 1, BuildingKind::Workshop, 1); // topo
        g.board[0].crafters_used[1] = 1;
        g.board[2].crafters_used[1] = 1;
        // pezzo usato e poi tolto: il gioco non lo vede più
        g.board[1].crafters_used[1] = 1;
        let p = g.project();
        assert_eq!(p.crafters_used, vec![[0, 0, 0], [1, 0, 1]]);
        let mut other = p.clone();
        other.crafters_used[1] = [0, 0, 2];
        assert_ne!(crafters_distance(&p, &other), 0);
    }

    #[test]
    fn the_points_of_an_active_dominance_are_not_compared() {
        // Law 3.3.1: chi attiva un Dominio toglie il segnalino dal tracciato; il gioco tiene
        // comunque un numero e lo cala nel Tumulto (oracolo b55699f2)
        use crate::testutil::game;
        let mut p = game(2).project();
        let mut other = p.clone();
        other.vp[0] += 4;
        assert_ne!(distance(&p, &other), 0);
        assert!(describe(&p, &other).contains("vp:"));
        p.dominance[0] = Some("bunny_dominance".into());
        other.dominance[0] = Some("bunny_dominance".into());
        assert_eq!(distance(&p, &other), 0);
        assert!(!describe(&p, &other).contains("vp:"));
    }

    #[test]
    fn used_crafting_pieces_do_not_steer_the_search() {
        // 59838bd0 (v8): Pretesa reale si paga con quattro Simpatie una alla volta e a fine
        // turno tornano pronte; contarle nella distanza scartava il ramo giusto oltre `SLACK`.
        // Guidano la ricerca solo i dati stabili, i pezzi usati devono solo coincidere all'arrivo
        use crate::board::BuildingKind;
        use crate::testutil::{game, place_buildings};
        let mut g = game(2);
        place_buildings(&mut g, 0, 1, BuildingKind::Workshop, 3);
        let target = g.project();
        g.board[0].crafters_used[1] = 3;
        let node = Node {
            game: g,
            shuffle: 0,
            dice: 0,
            trace: None,
        };
        assert_eq!(gap(&node, &target), 0);
        let luck = Luck::new(&record_random_game(0)).unwrap();
        if let Ok(found) = search(vec![node], &target, &luck) {
            assert!(found
                .iter()
                .all(|n| crafters_distance(&n.game.project(), &target) == 0));
        }
    }

    #[test]
    fn an_engine_end_past_the_slack_is_still_seen() {
        // 95d425f6: dal punto di partenza la Marquise vince in rami vicini al bersaglio,
        // l'Eyrie (il vincitore dell'oracolo) solo in un ramo oltre `SLACK`, che va registrato
        for seed in 0..20 {
            let r = record_random_game(seed);
            let map = Map::from_json(&data("maps/fall.json")).unwrap();
            let cards = CardDb::from_json(&data("cards/base.json")).unwrap();
            let config = Config {
                factions: vec![Faction::Eyrie, Faction::Marquise],
                seed,
                random_suits: false,
            };
            let mut g = GameState::new(Arc::new(map), Arc::new(cards), config).unwrap();
            let mut pick = Rng::new(seed);
            let mut before = None;
            let winner = loop {
                match g.pending().clone() {
                    Pending::Chance(_) => {
                        let outcome = g.sample_chance().unwrap();
                        g.resolve_chance(outcome).unwrap();
                        continue;
                    }
                    Pending::GameOver { winners } => break winners[0],
                    Pending::Decision { .. } => {}
                }
                before = Some(g.clone());
                let actions = g.legal_actions();
                g.apply(actions[pick.below(actions.len() as u64) as usize])
                    .unwrap();
            };
            let start = before.unwrap();
            // bersaglio: lo stato prima della fine, con i punti del vincitore allontanati
            let mut target = start.project();
            target.vp[winner] -= 1;
            let limit = distance(&start.project(), &target) + SLACK;
            if distance(&g.project(), &target) <= limit {
                continue;
            }
            let luck = Luck::new(&r).unwrap();
            let starts = vec![Node {
                game: start,
                shuffle: luck.shuffles.len(),
                dice: 0,
                trace: None,
            }];
            let Err(miss) = search(starts, &target, &luck) else {
                panic!("seed {seed}: bersaglio raggiunto");
            };
            assert!(
                miss.ended.iter().any(|(w, _)| *w == winner),
                "seed {seed}: {:?}",
                miss.ended.iter().map(|(w, _)| *w).collect::<Vec<_>>()
            );
            return;
        }
        panic!("nessuna partita con la fine oltre SLACK");
    }

    #[test]
    fn an_earlier_engine_end_needs_the_same_winner() {
        // il gioco segna ancora dopo i 30 (fine dell'azione in corso), il motore no
        let mut r = record_random_game(0);
        let mut after = r.checkpoints.last().unwrap().clone();
        after.state.vp = after.state.vp.iter().map(|v| v + 1).collect();
        r.checkpoints.push(after);
        assert!(replay(&r).is_ok());
        r.winner = r.winner.map(|w| 1 - w);
        assert!(replay(&r).is_err());
    }

    #[test]
    fn a_long_trace_is_dropped_without_overflowing_the_stack() {
        let mut trace = None;
        for _ in 0..1_000_000 {
            trace = Trace::push(&trace, TraceStep::Chance(ChanceOutcome::Index(0)));
        }
        drop(trace);
    }

    #[test]
    fn a_shared_trace_prefix_survives_dropping_one_branch() {
        let mut prefix = None;
        for _ in 0..3 {
            prefix = Trace::push(&prefix, TraceStep::Chance(ChanceOutcome::Index(0)));
        }
        let branch = Trace::push(&prefix, TraceStep::Chance(ChanceOutcome::Index(1)));
        drop(branch);
        assert_eq!(Trace::to_vec(prefix).len(), 3);
    }

    #[test]
    fn export_replay_samples_produces_valid_legal_decisions() {
        let r = record_random_game(7);
        let map_json = data(&format!("maps/{}.json", r.map));
        let cards_json = data("cards/base.json");
        let ReplayOutcome {
            initial: mut game,
            trace,
            ..
        } = replay_core(
            &r,
            Map::from_json(&map_json).unwrap(),
            CardDb::from_json(&cards_json).unwrap(),
        )
        .unwrap();
        let steps = Trace::to_vec(trace);
        let mut non_forced = 0;
        for step in steps {
            match step {
                TraceStep::Action(a) => {
                    let mask = game.action_mask();
                    let idx = game.encode_action(a).unwrap();
                    assert_eq!(mask[idx], 1, "azione esportata non legale");
                    if mask.iter().filter(|&&b| b != 0).count() > 1 {
                        non_forced += 1;
                    }
                    game.apply(a).unwrap();
                }
                TraceStep::Chance(o) => game.resolve_chance(o).unwrap(),
            }
        }
        assert!(
            non_forced > 10,
            "troppo poche decisioni esportate: {non_forced}"
        );
    }

    #[test]
    fn oracle_mirror_syncs_step_by_step_through_full_game() {
        let r = record_random_game_with("fall", &["Marquise", "Eyrie", "Alliance", "Vagabond"], 11);
        let map_json = data(&format!("maps/{}.json", r.map));
        let cards_json = data("cards/base.json");
        let suits: Vec<String> = r
            .suits
            .iter()
            .map(|s| match s {
                Suit::Fox => "fox".to_string(),
                Suit::Mouse => "mouse".to_string(),
                Suit::Rabbit => "rabbit".to_string(),
                Suit::Bird => "bird".to_string(),
            })
            .collect();
        let mut mirror = OracleMirror::new(
            &map_json,
            &cards_json,
            &r.factions,
            &suits,
            r.deck.clone(),
            r.quests.clone(),
            r.ruin_items.clone(),
        )
        .unwrap();
        let mut dice_sent = 0usize;
        let all_dice = r.dice.clone().unwrap_or_default();
        let mut refill_idx = 0usize;
        for (i, cp) in r.checkpoints.iter().enumerate() {
            let need_dice = cp.state.rolls.unwrap_or(0);
            let new_dice = if need_dice > dice_sent {
                let d = all_dice[dice_sent..need_dice].to_vec();
                dice_sent = need_dice;
                d
            } else {
                Vec::new()
            };
            // Passa eventuali nuovi refill man mano che arrivano (o tutti al primo giro)
            let new_refills = if i == 0 && refill_idx < r.refills.len() {
                refill_idx = r.refills.len();
                r.refills.clone()
            } else {
                Vec::new()
            };
            let n = mirror
                .sync(&cp.state, new_dice, new_refills, &[])
                .unwrap_or_else(|e| panic!("fallito al checkpoint {i}: {e}"));
            assert!(n >= 1);
            let st = mirror.state(None).unwrap();
            assert_eq!(distance(&st.project(), &cp.state), 0);
        }
    }

    #[test]
    fn oracle_mirror_recovers_after_skipped_intermediate_checkpoint() {
        let r = record_random_game(5);
        let map_json = data(&format!("maps/{}.json", r.map));
        let cards_json = data("cards/base.json");
        let mut mirror = OracleMirror::new(
            &map_json,
            &cards_json,
            &r.factions,
            &[],
            r.deck.clone(),
            None,
            None,
        )
        .unwrap();
        let all_dice = r.dice.clone().unwrap_or_default();
        mirror
            .sync(&r.checkpoints[0].state, Vec::new(), r.refills.clone(), &[])
            .unwrap();
        // Proiezione alterata (irraggiungibile): non deve corrompere la storia dello specchio
        let mut bogus = r.checkpoints[1].state.clone();
        bogus.vp[0] = 29;
        assert!(mirror.sync(&bogus, Vec::new(), Vec::new(), &[]).is_err());
        // Il checkpoint successivo valido deve comunque agganciarsi senza errori
        let need = r.checkpoints[2].state.rolls.unwrap_or(0);
        let d = all_dice[..need].to_vec();
        let n = mirror
            .sync(&r.checkpoints[2].state, d, Vec::new(), &[])
            .unwrap();
        assert!(n >= 1);
    }

    #[test]
    fn oracle_mirror_follows_the_game_through_a_persistent_divergence() {
        // Ponte (T4.7): una divergenza motore/gioco che non si riassorbe (qui un punto in più al
        // giocatore 0 dal checkpoint 6 in poi) fermava lo specchio per il resto della partita
        let r = record_random_game(5);
        let map_json = data(&format!("maps/{}.json", r.map));
        let cards_json = data("cards/base.json");
        let mut mirror = OracleMirror::new(
            &map_json,
            &cards_json,
            &r.factions,
            &[],
            r.deck.clone(),
            None,
            None,
        )
        .unwrap();
        let all_dice = r.dice.clone().unwrap_or_default();
        let mut dice_sent = 0usize;
        for (i, cp) in r.checkpoints.iter().take(10).enumerate() {
            let need = cp.state.rolls.unwrap_or(0).max(dice_sent);
            let dice = all_dice[dice_sent..need].to_vec();
            dice_sent = need;
            let refills = if i == 0 {
                r.refills.clone()
            } else {
                Vec::new()
            };
            let mut target = cp.state.clone();
            if i < 6 {
                mirror.sync(&target, dice, refills, &[]).unwrap();
                continue;
            }
            target.vp[0] += 1;
            assert!(mirror.sync(&target, dice, refills, &[]).is_err());
            // senza aggancio esatto lo specchio passa allo stato più vicino: la partita vera
            let st = mirror.state(None).unwrap();
            assert_eq!(distance(&st.project(), &cp.state), 0, "checkpoint {i}");
        }
    }

    #[test]
    fn oracle_mirror_keeps_one_candidate_for_supporters_paid_in_any_order() {
        // Law 8.4.2.II: i sostenitori si spendono uno alla volta e vanno negli scarti in
        // quell'ordine, che il gioco non mostra (la proiezione ordina gli scarti). Gli stessi tre
        // sostenitori in ordini diversi sono lo stesso stato: un candidato, non 3! = 6. Con la
        // Legge Marziale e quattro sostenitori erano 4! = 24 e la ricerca live finiva il budget
        use crate::factions::alliance::tests::{set_up, support, sympathy};
        let mut g = set_up();
        let drawn = std::mem::take(&mut g.alliance_mut(2).supporters);
        g.deck.extend(drawn);
        for c in [0, 1, 3] {
            sympathy(&mut g, c);
        }
        let paid = ["mouse_sword", "mouse_crossbow", "bird_armorers"].map(|k| support(&mut g, k));
        support(&mut g, "mouse_scoutingparty");
        g.start(Step::AllianceSpread { player: 2 });
        // quarto segnalino (2) più la Legge Marziale dei sei guerrieri dell'Eyrie in 2
        assert_eq!(g.spread_cost(2, 2), 3);
        let mut digital = g.clone();
        digital.apply(Action::Clearing(2)).unwrap();
        for card in paid {
            digital.apply(Action::Card(card)).unwrap();
        }
        let mut mirror = OracleMirror {
            nodes: vec![Node {
                game: g,
                shuffle: 1,
                dice: 0,
                trace: None,
            }],
            history: Vec::new(),
            luck: Luck {
                shuffles: Vec::new(),
                dice: Some(Vec::new()),
                quests: None,
                ruins: None,
            },
        };
        assert_eq!(
            mirror.sync(&digital.project(), Vec::new(), Vec::new(), &[]),
            Ok(1)
        );
    }

    #[test]
    fn only_the_order_of_card_piles_is_ignored() {
        // Law 1.2.2, 2.1: l'ordine degli scarti non conta; tutto il resto sì
        let mut a = crate::testutil::game(2);
        let cards: Vec<CardId> = a.deck.drain(..3).collect();
        a.discard.extend(&cards);
        let mut reordered = a.clone();
        reordered.discard.reverse();
        assert!(a != reordered && same_state(&a, &reordered));
        let mut scored = a.clone();
        scored.players[0].vp += 1;
        assert!(!same_state(&a, &scored));
        scored.discard.reverse();
        assert!(!same_state(&a, &scored));
        let mut moved = a.clone();
        let card = moved.discard.remove(0);
        moved.players[0].hand.push(card);
        assert!(!same_state(&a, &moved));
    }

    #[test]
    fn replay_and_mirror_give_no_arbiter_swords_like_the_digital_game() {
        // Law V.5.2: il gioco digitale non aggiunge le S dell'Arbitro ai colpi del difensore
        let map = Map::from_json(&data("maps/fall.json")).unwrap();
        let cards = CardDb::from_json(&data("cards/base.json")).unwrap();
        let g = setup_initial_game(
            map,
            cards,
            &["Eyrie".into(), "Vagabond".into()],
            &[],
            "test",
        )
        .unwrap();
        assert!(g.digital_arbiter);
    }

    #[test]
    fn align_deck_front_moves_drawn_cards_to_top_preserving_all_cards() {
        let map = Map::from_json(&data("maps/fall.json")).unwrap();
        let cards = CardDb::from_json(&data("cards/base.json")).unwrap();
        let mut g = setup_initial_game(
            map,
            cards,
            &["Eyrie".into(), "Marquise".into()],
            &[],
            "test_align",
        )
        .unwrap();
        g.sample_chance().unwrap();
        let mut before = g.deck.clone();
        before.sort();
        let k1 = g.kind(g.deck[10]);
        let k2 = g.kind(g.deck[25]);
        align_deck_front(&mut g, &[k1.clone(), k2.clone()]);
        assert_eq!(g.kind(g.deck[0]), k1);
        assert_eq!(g.kind(g.deck[1]), k2);
        let mut after = g.deck.clone();
        after.sort();
        assert_eq!(before, after);
    }

    #[test]
    fn find_decision_reaches_the_pieces_the_defender_removes() {
        // Law 4.3.6: il gioco chiede al difensore quale edificio o segnalino perdere mentre lo
        // specchio è ancora alla scelta della radura; i dadi reali arrivano con la richiesta
        use crate::board::{BuildingKind, Token, TokenKind};
        use crate::testutil::{game, place_buildings};
        let mut g = game(2);
        g.board[0].warriors = [1, 0, 0, 0, 0];
        place_buildings(&mut g, 0, 1, BuildingKind::Sawmill, 1);
        place_buildings(&mut g, 0, 1, BuildingKind::Workshop, 1);
        g.board[0].tokens.push(Token {
            owner: 1,
            kind: TokenKind::Wood,
        });
        g.start(Step::BattleClearing { attacker: 0 });
        let mirror = OracleMirror {
            nodes: vec![Node {
                game: g,
                shuffle: 0,
                dice: 0,
                trace: None,
            }],
            history: Vec::new(),
            luck: Luck {
                shuffles: Vec::new(),
                dice: Some(Vec::new()),
                quests: None,
                ruins: None,
            },
        };
        let found = mirror
            .find_decision(1, "RemovePieces", vec![[1, 0]], Some(0), None)
            .expect("RemovePieces raggiungibile");
        assert!(matches!(
            found.current_step(),
            Some(Step::RemovePieces {
                taker: 1,
                clearing: 0,
                left: 2,
                ..
            })
        ));
        assert!(matches!(
            found.pending(),
            Pending::Decision { player: 1, .. }
        ));
    }

    #[test]
    fn oracle_mirror_scores_sympathy_like_the_digital_game() {
        // T4.10: specchio e replay contano i punti Simpatia del gioco digitale, non quelli della
        // Law 8.4.2.III, così il motore chiude a 30 punti insieme al gioco
        let r = record_random_game(3);
        let map_json = data(&format!("maps/{}.json", r.map));
        let cards_json = data("cards/base.json");
        let mirror = OracleMirror::new(
            &map_json,
            &cards_json,
            &r.factions,
            &[],
            r.deck.clone(),
            None,
            None,
        )
        .unwrap();
        assert!(mirror.state(None).unwrap().digital_sympathy_vp());
    }

    #[test]
    fn describe_compares_deck_as_a_multiset() {
        // Come in `distance`: un diverso ordine delle stesse carte nel mazzo (dopo un
        // rimescolamento) non deve oscurare il vero campo divergente in `describe`
        let a = crate::testutil::game(2).project();
        let mut b = a.clone();
        b.deck.reverse();
        assert_ne!(a.deck, b.deck);
        b.vp[0] += 1;
        let msg = describe(&a, &b);
        assert!(
            !msg.contains("deck:"),
            "deck riportato per solo ordine: {msg}"
        );
        assert!(msg.contains("vp:"), "manca la divergenza reale: {msg}");

        // Se invece cambia davvero il multiset del mazzo, `describe` lo segnala
        let mut c = a.clone();
        c.deck.pop();
        let msg_missing = describe(&a, &c);
        assert!(
            msg_missing.contains("deck:"),
            "deck mancante quando il multiset differisce: {msg_missing}"
        );
    }

    /// T3.3/T3.4: 0 differenze contro i log dell'oracolo. I replay sono solo in locale:
    /// `uv run python tools/oracle/oracle_to_replay.py <log>... --out extracted/oracle_replays`,
    /// poi `cargo test --release -- --ignored oracle` (un'altra cartella con `ORACLE_REPLAYS`).
    #[test]
    #[ignore = "richiede extracted/oracle_replays (solo in locale)"]
    fn oracle_replays_have_no_differences() {
        let dir = std::env::var("ORACLE_REPLAYS").unwrap_or(format!(
            "{}/../../extracted/oracle_replays",
            env!("CARGO_MANIFEST_DIR")
        ));
        let mut paths: Vec<_> = std::fs::read_dir(&dir)
            .unwrap_or_else(|e| panic!("{dir}: {e}"))
            .map(|e| e.unwrap().path())
            .collect();
        paths.sort();
        let mut failures = Vec::new();
        for path in &paths {
            let r: Replay = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
            if let Some(t) = &r.truncated {
                eprintln!("{}: troncato a {} ({})", r.game, t.seq, t.reason);
            }
            match replay(&r) {
                Ok(skipped) if !skipped.is_empty() => {
                    eprintln!("{}: punti di controllo saltati (seq) {skipped:?}", r.game);
                }
                Ok(_) => {}
                Err(e) => failures.push(e),
            }
        }
        for f in &failures {
            eprintln!("{f}\n");
        }
        assert!(
            failures.is_empty(),
            "{} partite su {} con differenze",
            failures.len(),
            paths.len()
        );
    }
}
