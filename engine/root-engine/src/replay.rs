//! Replay dei log dell'oracolo (T3.3, T3.4). `tools/oracle_to_replay.py` registra lo stato
//! visibile del gioco (`Projection`) a ogni sua richiesta di decisione; qui il motore cerca le
//! azioni che portano da un punto di controllo al successivo. Se nessuna sequenza ci arriva, il
//! motore e il gioco hanno regole diverse in quel punto.
//!
//! Il caso viene dal log: ordine del mazzo all'inizio e dopo ogni rimescolamento. I dadi si
//! provano tutti: sono pochi e la proiezione distingue quelli che contano.

use std::sync::Arc;

use serde::Deserialize;

use crate::cards::{CardDb, CardId, Item};
use crate::factions::vagabond::{ItemState, Relationship, RUIN_ITEMS};
use crate::factions::Faction;
use crate::map::{Map, Suit};
use crate::state::{Action, Chance, ChanceOutcome, Config, GameState, Pending, SUIT_MARKERS};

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
/// Azioni al massimo tra due punti di controllo.
const MAX_DEPTH: usize = 12;
/// Di quanto un ramo può allontanarsi dal bersaglio prima di essere scartato.
const SLACK: u32 = 2;
/// Stati candidati tenuti per ogni punto di controllo.
const MAX_CANDIDATES: usize = 32;

#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub(crate) struct ClearingProjection {
    warriors: Vec<u8>,
    buildings: Vec<(String, usize)>,
    tokens: Vec<(String, usize)>,
    ruin: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub(crate) struct EyrieProjection {
    leader: Option<String>,
    available: Vec<String>,
    decree: Vec<Vec<String>>,
}

/// Law 8.2.3: sostenitori (ordinati) e ufficiali.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub(crate) struct AllianceProjection {
    supporters: Vec<String>,
    officers: u8,
}

/// Law 9.2: personaggio, pedina (radura, o radure + i per la foresta i), oggetti come
/// `tipo[:damaged][:exhausted]`, relazioni per seggio (-1 = Ostile, None per sé), missioni
/// scoperte e completate; liste ordinate.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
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

/// Stato visibile, uguale campo per campo a `project` in `tools/oracle_to_replay.py`.
/// Le liste senza ordine sono ordinate; il mazzo è nell'ordine di pesca.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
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
    /// Log troncato dove il gioco si allontana dalla Law (vedi `tools/oracle_to_replay.py`).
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
        Projection {
            vagabond: (0..n).map(|p| self.project_vagabond(p)).collect(),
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

/// Quanto dista una proiezione dall'altra: guida la ricerca (0 = uguali).
fn distance(a: &Projection, b: &Projection) -> u32 {
    let lists = |x: &[Vec<String>], y: &[Vec<String>]| -> u32 {
        x.iter().zip(y).map(|(p, q)| multiset_distance(p, q)).sum()
    };
    let mut d =
        a.vp.iter()
            .zip(&b.vp)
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
    if b.deck.is_empty() && !a.deck.is_empty() {
        // Law 2.1: il motore rimescola appena il mazzo è vuoto, il gioco solo alla pesca
        // successiva; finché non si pesca contano le stesse carte
        let pooled = sorted(a.deck.iter().chain(&a.discard).cloned().collect());
        d += multiset_distance(&pooled, &b.discard);
    } else {
        // come insieme: dopo un rimescolamento il gioco non manda l'ordine vero (le pescate si
        // controllano già con le mani)
        d += multiset_distance(&sorted(a.deck.clone()), &sorted(b.deck.clone()));
        d += multiset_distance(&a.discard, &b.discard);
    }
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
    field!(vp);
    field!(hands);
    for (i, (x, y)) in engine.board.iter().zip(&oracle.board).enumerate() {
        if x != y {
            out.push(format!("radura {i}: motore {x:?} / oracolo {y:?}"));
        }
    }
    field!(deck);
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
            if *d == 0 && at_rest(n) && !found.iter().any(|f| f.game == n.game) {
                found.push(n.clone());
            }
        }
        if !found.is_empty() {
            found.truncate(MAX_CANDIDATES);
            return Ok(found);
        }
        // il limite si controlla qui, dopo aver guardato l'ultimo livello generato
        if explored > MAX_NODES {
            break;
        }
        let mut next_level = Vec::new();
        for (_, n) in &level {
            for next in successors(n, luck) {
                let d = gap(&next, target);
                if let Pending::GameOver { winners } = next.game.pending() {
                    ended.push((winners[0], next.trace.clone()));
                }
                if d < best.0 {
                    best = (d, next.clone());
                }
                if d <= limit {
                    next_level.push((d, next));
                }
            }
        }
        explored += next_level.len();
        if next_level.is_empty() {
            break;
        }
        level = next_level;
    }
    let mut closest = best.1.game.project();
    closest.rolls = target.rolls.map(|_| best.1.dice);
    Err(Box::new(Miss { closest, ended }))
}

/// Distanza dal bersaglio contando anche i tiri di dadi del log già usati.
fn gap(n: &Node, target: &Projection) -> u32 {
    let rolls = target.rolls.map_or(0, |r| r.abs_diff(n.dice));
    distance(&n.game.project(), target).saturating_add(u32::try_from(rolls).unwrap_or(u32::MAX))
}

fn data(path: &str) -> String {
    let full = format!("{}/../../data/{path}", env!("CARGO_MANIFEST_DIR"));
    std::fs::read_to_string(&full).unwrap_or_else(|e| panic!("{full}: {e}"))
}

fn faction(name: &str) -> Faction {
    match name {
        "Marquise" => Faction::Marquise,
        "Eyrie" => Faction::Eyrie,
        "Alliance" => Faction::Alliance,
        "Vagabond" => Faction::Vagabond,
        other => panic!("fazione {other} non ancora nel motore"),
    }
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
    // Law A.1: usa i semi del log anche su mappe con semi stampati se RandomSuits li ha cambiati
    let random_suits = !r.suits.is_empty()
        && map
            .clearings
            .iter()
            .zip(&r.suits)
            .any(|(c, &s)| c.suit != Some(s));
    let config = Config {
        factions: r.factions.iter().map(|f| faction(f)).collect(),
        seed: 0,
        random_suits,
    };
    let mut game =
        GameState::new(Arc::new(map), Arc::new(cards), config).map_err(|e| format!("{e:?}"))?;
    if let Pending::Chance(Chance::SuitMarkers { .. }) = game.pending() {
        // a ogni radura un segnalino ancora libero del seme del log
        let mut used = [false; SUIT_MARKERS.len()];
        let perm = r
            .suits
            .iter()
            .map(|&suit| {
                let m = (0..used.len()).find(|&m| !used[m] && SUIT_MARKERS[m] == suit)?;
                used[m] = true;
                Some(m)
            })
            .collect::<Option<Vec<_>>>()
            .ok_or(format!("{}: semi delle radure non validi", r.game))?;
        game.resolve_chance(ChanceOutcome::Permutation(perm))
            .map_err(|e| format!("{}: {e:?}", r.game))?;
    }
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

/// Esporta tutte le coppie `(osservazione, maschera, azione, fazione)` del percorso trovato dal
/// replay (T4.8). Con `skip_forced = true` salta le decisioni con una sola azione legale.
pub fn export_replay_samples(
    replay_json: &str,
    map_json: &str,
    cards_json: &str,
    skip_forced: bool,
) -> Result<ReplaySamples, String> {
    let r: Replay = serde_json::from_str(replay_json).map_err(|e| e.to_string())?;
    let map = Map::from_json(map_json).map_err(|e| e.to_string())?;
    let cards = CardDb::from_json(cards_json).map_err(|e| e.to_string())?;
    let ReplayOutcome {
        initial: mut game,
        trace,
        ..
    } = replay_core(&r, map, cards)?;
    let steps = Trace::to_vec(trace);
    let global_features = game.global_features();
    let action_space_size = game.action_space_size();
    let mut clearings = Vec::new();
    let mut global = Vec::new();
    let mut mask_all = Vec::new();
    let mut action_all = Vec::new();
    let mut faction_all = Vec::new();
    for step in steps {
        match step {
            TraceStep::Action(action) => {
                let Pending::Decision { player, .. } = *game.pending() else {
                    return Err(format!("{}: traccia incoerente (attesa decisione)", r.game));
                };
                let mask = game.action_mask();
                let legal = mask.iter().filter(|&&b| b != 0).count();
                let idx = game
                    .encode_action(action)
                    .ok_or_else(|| format!("{}: azione non codificabile {action:?}", r.game))?;
                if !skip_forced || legal > 1 {
                    let obs = game.observe(player);
                    clearings.extend_from_slice(&obs.clearings);
                    global.extend_from_slice(&obs.global);
                    mask_all.extend_from_slice(&mask);
                    action_all.push(idx as i64);
                    faction_all.push(game.players[player].faction as u8);
                }
                game.apply(action)
                    .map_err(|e| format!("{}: errore replay azione {e:?}", r.game))?;
            }
            TraceStep::Chance(outcome) => {
                game.resolve_chance(outcome)
                    .map_err(|e| format!("{}: errore replay caso {e:?}", r.game))?;
            }
        }
    }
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
        truncated: r.truncated.is_some(),
    })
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
            factions: factions.iter().map(|f| faction(f)).collect(),
            seed,
            random_suits: false,
        };
        let mut g = GameState::new(Arc::new(map), Arc::new(cards), config).unwrap();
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
    fn an_emptied_deck_matches_the_engine_reshuffle() {
        // il gioco lascia il mazzo vuoto fino alla prossima pesca, il motore rimescola subito
        let engine = record_random_game(0).checkpoints.pop().unwrap().state;
        let mut oracle = engine.clone();
        oracle.discard.append(&mut oracle.deck);
        oracle.discard.sort();
        assert_eq!(distance(&engine, &oracle), 0);
        oracle.discard.pop();
        assert_ne!(distance(&engine, &oracle), 0);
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

    /// T3.3/T3.4: 0 differenze contro i log dell'oracolo. I replay sono solo in locale:
    /// `uv run python tools/oracle_to_replay.py <log>... --out extracted/oracle_replays`,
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
