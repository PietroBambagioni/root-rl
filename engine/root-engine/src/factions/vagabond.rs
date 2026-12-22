//! Vagabondo (Law 9, Appendice V). Le domande sono passi della pila in `state.rs`
//! (`Vagabond*`, `ShuffleQuests`, `RuinItems`).

use std::sync::OnceLock;

use serde::{Deserialize, Serialize};

use crate::board::{Piece, MAX_CLEARINGS, MAX_PLAYERS};
use crate::cards::{CardId, Item};
use crate::factions::{Faction, FactionState};
use crate::map::Suit;
use crate::state::{Button, GameState, Step};

/// I nove personaggi del gioco digitale (Appendice V.1–V.9).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum Character {
    Thief,
    Tinker,
    Ranger,
    Vagrant,
    Arbiter,
    Scoundrel,
    Adventurer,
    Harrier,
    Ronin,
}

pub const CHARACTERS: [Character; 9] = [
    Character::Thief,
    Character::Tinker,
    Character::Ranger,
    Character::Vagrant,
    Character::Arbiter,
    Character::Scoundrel,
    Character::Adventurer,
    Character::Harrier,
    Character::Ronin,
];

impl Character {
    /// Law 9.3.5: gli oggetti "S" della carta personaggio (Appendice V.n.1).
    pub(crate) fn starting_items(self) -> &'static [Item] {
        use Item::{Boot, Crossbow, Goldstack, Hammer, Sack, Sword, Teapot, Torch};
        match self {
            Character::Thief => &[Boot, Torch, Teapot, Sword],
            Character::Tinker => &[Boot, Torch, Sack, Hammer],
            Character::Ranger => &[Boot, Torch, Crossbow, Sword],
            Character::Vagrant => &[Goldstack, Torch, Boot],
            Character::Arbiter => &[Boot, Torch, Sword, Sword],
            Character::Scoundrel => &[Boot, Boot, Torch, Crossbow],
            Character::Adventurer => &[Boot, Torch, Hammer],
            Character::Harrier => &[Goldstack, Torch, Sword, Crossbow],
            Character::Ronin => &[Boot, Boot, Torch, Sword],
        }
    }
}

/// Law 9.3.4: gli oggetti "R", uno sotto ogni rovina.
pub(crate) const RUIN_ITEMS: [Item; 4] = [Item::Boot, Item::Sack, Item::Hammer, Item::Sword];
/// Law 9.3.3: missioni scoperte vicino alla mappa.
const FACE_UP_QUESTS: usize = 3;
/// Law 9.2.5.I: ogni tracciato tiene al massimo tre oggetti del suo tipo.
const TRACK_SIZE: u8 = 3;
/// Law 9.4.1: oggetti scoperti dal Refresh oltre ai due per T.
const REFRESH: u8 = 3;
/// Law 9.2.3: oggetti danneggiati da un effetto che toglie tutti i pezzi nemici.
const FULL_REMOVAL_DAMAGE: u8 = 3;
/// Law 9.6.4: limite degli oggetti senza B.
const ITEM_LIMIT: usize = 6;
/// Tipi di oggetto nell'ordine di `Item`.
pub(crate) const ITEMS: [Item; Item::COUNT] = [
    Item::Boot,
    Item::Sack,
    Item::Crossbow,
    Item::Hammer,
    Item::Sword,
    Item::Teapot,
    Item::Goldstack,
    Item::Torch,
];

/// Law 9.2.9.I, plancia del Vagabondo (`docs/Root PNP (Final) Faction Boards (Fronts).pdf`,
/// p. 4): Aiuti nello stesso turno per passare allo spazio successivo del tracciato Alleato...
const AID_COST: [u8; 3] = [1, 2, 3];
/// ...e punti dello spazio raggiunto.
const TRACK_VP: [u32; 3] = [1, 2, 2];
/// Law 9.2.9.II: l'ultimo spazio del tracciato.
pub(crate) const ALLIED: u8 = 3;
/// Law 9.2.9.IIa: punti per ogni Aiuto a un Alleato.
const ALLY_AID_VP: u32 = 2;
/// Law V.3.2: oggetti riparati dal Nascondiglio del Ramingo.
const HIDEOUT_REPAIRS: u8 = 3;

/// Law 9.2.9: relazione con una fazione non Vagabondo, come spazio del tracciato Alleato
/// (quattro spazi: `Track(0)` è Indifferente, `Track(ALLIED)` è Alleato).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum Relationship {
    Track(u8),
    /// Law 9.2.9.III
    Hostile,
}

/// Stato di un oggetto sulla plancia (Law 9.2.5): scoperto o esausto (coperto), danneggiato o no.
/// Law 9.7.2: con due Vagabondi conta anche se è un oggetto "R" preso da una rovina.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
pub struct ItemState {
    pub exhausted: bool,
    pub damaged: bool,
    pub ruin: bool,
}

/// Numero degli stati di un oggetto.
const STATE_COUNT: usize = 8;

impl ItemState {
    pub const READY: ItemState = ItemState {
        exhausted: false,
        damaged: false,
        ruin: false,
    };

    /// Gli stati nell'ordine di `index`.
    pub const STATES: [ItemState; STATE_COUNT] = {
        let mut states = [ItemState::READY; STATE_COUNT];
        let mut i = 0;
        while i < STATE_COUNT {
            states[i] = ItemState {
                exhausted: i & 1 != 0,
                damaged: i & 2 != 0,
                ruin: i & 4 != 0,
            };
            i += 1;
        }
        states
    };

    pub(crate) fn index(self) -> usize {
        usize::from(self.exhausted) + 2 * usize::from(self.damaged) + 4 * usize::from(self.ruin)
    }

    /// Scoperto e integro.
    pub(crate) fn is_ready(self) -> bool {
        !self.exhausted && !self.damaged
    }
}

/// Posizione di un oggetto nell'elenco ordinato per tipo e stato (`slots`).
pub(crate) fn slot_index(item: Item, state: ItemState) -> usize {
    item as usize * STATE_COUNT + state.index()
}

/// Missione (Law 9.5.5): seme e i due oggetti da esaurire (`data/cards/quests.json`).
#[derive(Clone, Debug, Deserialize)]
pub(crate) struct Quest {
    pub(crate) suit: Suit,
    pub(crate) items: [Item; 2],
}

pub type QuestId = u8;

/// Law 9.5.5: carte missione (5 per seme), per lo spazio delle azioni.
pub const QUEST_CARDS: usize = 15;
/// Law 9.5.5: carte pescate al posto dei punti.
const QUEST_DRAW: u8 = 2;

/// Il mazzo delle missioni (le stesse 15 carte in ogni partita).
pub(crate) fn quests() -> &'static [Quest] {
    static QUESTS: OnceLock<Vec<Quest>> = OnceLock::new();
    QUESTS.get_or_init(|| {
        serde_json::from_str(include_str!("../../../../data/cards/quests.json"))
            .unwrap_or_else(|e| unreachable!("data/cards/quests.json non valido: {e}"))
    })
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub(crate) struct VagabondState {
    /// Law 9.3.1: personaggio scelto (None fino al setup).
    pub(crate) character: Option<Character>,
    /// Law 9.3.2: nodo della pedina, radura o foresta (`MAX_CLEARINGS + i`).
    pub(crate) pawn: Option<usize>,
    /// Oggetti per tipo e stato (`ItemState::index`). I tracciati di T, X e B (9.2.5.I) non
    /// servono: un oggetto scoperto e integro di quei tipi ci sta finché ce n'è posto.
    pub(crate) items: [[u8; STATE_COUNT]; Item::COUNT],
    /// Law 9.5.5: missioni completate.
    pub(crate) completed: Vec<QuestId>,
    /// Law 9.2.9: relazione con ogni seggio (quella del proprio non conta).
    pub(crate) relationships: [Relationship; MAX_PLAYERS],
    /// Law 9.2.8: giocatore con cui è in coalizione.
    pub(crate) coalition: Option<usize>,
}

impl Default for VagabondState {
    fn default() -> Self {
        VagabondState {
            character: None,
            pawn: None,
            items: [[0; STATE_COUNT]; Item::COUNT],
            completed: Vec::new(),
            relationships: [Relationship::Track(0); MAX_PLAYERS],
            coalition: None,
        }
    }
}

impl VagabondState {
    pub(crate) fn add_item(&mut self, item: Item, state: ItemState) {
        self.items[item as usize][state.index()] += 1;
    }

    pub(crate) fn item_count(&self, item: Item, state: ItemState) -> u8 {
        self.items[item as usize][state.index()]
    }

    /// Law 9.2.5.I: T, X e B scoperti e integri stanno sul loro tracciato, fino a tre.
    pub(crate) fn on_track(&self, item: Item) -> u8 {
        match item {
            Item::Teapot | Item::Goldstack | Item::Sack => self.ready(item).min(TRACK_SIZE),
            _ => 0,
        }
    }

    /// (tipo, stato, quanti) con `count` > 0, in ordine di tipo e di stato.
    fn slots(&self, count: impl Fn(Item, ItemState) -> u8) -> Vec<(Item, ItemState, u8)> {
        ITEMS
            .iter()
            .flat_map(|&i| ItemState::STATES.iter().map(move |&s| (i, s)))
            .map(|(i, s)| (i, s, count(i, s)))
            .filter(|&(_, _, n)| n > 0)
            .collect()
    }

    /// Law 9.4.1: oggetti esausti, danneggiati o no.
    pub(crate) fn exhausted_slots(&self) -> Vec<(Item, ItemState, u8)> {
        self.slots(|i, s| {
            if s.exhausted {
                self.item_count(i, s)
            } else {
                0
            }
        })
    }

    /// Law 9.4.1: oggetti esausti dalla posizione `from` dell'elenco in poi. Nel Refresh l'ordine
    /// non conta: si sceglie solo in avanti, così ogni insieme ha una sola sequenza.
    pub(crate) fn refresh_slots(&self, from: usize) -> Vec<(Item, ItemState, u8)> {
        self.exhausted_slots()
            .into_iter()
            .filter(|&(i, s, _)| slot_index(i, s) >= from)
            .collect()
    }

    /// Fra `slots`, quelli da cui restano almeno `left` oggetti (compreso il primo scelto): si
    /// scoprono sempre tanti oggetti quanti ne chiede il budget (Law 9.4.1).
    pub(crate) fn refresh_choices(
        slots: &[(Item, ItemState, u8)],
        left: u8,
    ) -> Vec<(Item, ItemState)> {
        let mut after: u8 = slots.iter().map(|&(_, _, n)| n).sum();
        let mut options = Vec::new();
        for &(i, s, n) in slots {
            if after >= left {
                options.push((i, s));
            }
            after -= n;
        }
        options
    }

    /// Law 9.6.4: oggetti nella Satchel e nel Damaged box (non sui tracciati).
    pub(crate) fn carried_slots(&self) -> Vec<(Item, ItemState, u8)> {
        // sul tracciato prima quelli non "R" (quali non conta)
        self.slots(|i, s| {
            let plain = self.item_count(i, ItemState::READY);
            let tracked = match (s.is_ready(), s.ruin) {
                (false, _) => 0,
                (true, false) => self.on_track(i).min(plain),
                (true, true) => self.on_track(i) - self.on_track(i).min(plain),
            };
            self.item_count(i, s) - tracked
        })
    }

    /// Law 9.4.1: due per T scoperto sul tracciato, più tre.
    pub(crate) fn refresh_budget(&self) -> u8 {
        2 * self.on_track(Item::Teapot) + REFRESH
    }

    /// Law 9.6.4: sei più due per B scoperto sul tracciato.
    pub(crate) fn item_limit(&self) -> usize {
        ITEM_LIMIT + 2 * usize::from(self.on_track(Item::Sack))
    }

    /// Law 9.2.5: esaurisce un oggetto scoperto e integro (dal tracciato passa nella Satchel),
    /// prima uno non "R"; ne rende lo stato.
    pub(crate) fn exhaust(&mut self, item: Item) -> ItemState {
        let ruin = self.item_count(item, ItemState::READY) == 0;
        let ready = ItemState {
            ruin,
            ..ItemState::READY
        };
        let exhausted = ItemState {
            exhausted: true,
            ..ready
        };
        self.items[item as usize][ready.index()] -= 1;
        self.items[item as usize][exhausted.index()] += 1;
        exhausted
    }

    /// Scoperti e integri, "R" o no.
    pub(crate) fn ready(&self, item: Item) -> u8 {
        ItemState::STATES
            .iter()
            .filter(|s| s.is_ready())
            .map(|&s| self.item_count(item, s))
            .sum()
    }

    /// Oggetti scoperti e integri (si possono esaurire).
    pub(crate) fn ready_slots(&self) -> Vec<(Item, ItemState, u8)> {
        self.slots(|i, s| {
            if s.is_ready() {
                self.item_count(i, s)
            } else {
                0
            }
        })
    }

    /// Law 9.2.7: oggetti integri, scoperti o no.
    pub(crate) fn undamaged_slots(&self) -> Vec<(Item, ItemState, u8)> {
        self.slots(|i, s| if s.damaged { 0 } else { self.item_count(i, s) })
    }

    /// Law 9.2.7: l'oggetto va nel Damaged box, dallo stesso lato.
    pub(crate) fn damage(&mut self, item: Item, state: ItemState) {
        self.items[item as usize][state.index()] -= 1;
        let damaged = ItemState {
            damaged: true,
            ..state
        };
        self.items[item as usize][damaged.index()] += 1;
    }

    /// Law 9.2.6: S integre, scoperte o no.
    pub(crate) fn undamaged_swords(&self) -> u8 {
        ItemState::STATES
            .iter()
            .filter(|s| !s.damaged)
            .map(|&s| self.item_count(Item::Sword, s))
            .sum()
    }

    /// Law 9.5.7: oggetti nel Damaged box.
    pub(crate) fn damaged_slots(&self) -> Vec<(Item, ItemState, u8)> {
        self.slots(|i, s| if s.damaged { self.item_count(i, s) } else { 0 })
    }

    /// Law 9.5.7: l'oggetto torna nella Satchel dallo stesso lato.
    pub(crate) fn repair(&mut self, item: Item, state: ItemState) {
        self.items[item as usize][state.index()] -= 1;
        let repaired = ItemState {
            damaged: false,
            ..state
        };
        self.items[item as usize][repaired.index()] += 1;
    }

    /// Scopre un oggetto esausto (resta danneggiato se lo era).
    pub(crate) fn flip_up(&mut self, item: Item, state: ItemState) {
        self.items[item as usize][state.index()] -= 1;
        let up = ItemState {
            exhausted: false,
            ..state
        };
        self.items[item as usize][up.index()] += 1;
    }

    /// Law 9.6.4: l'oggetto esce dal gioco.
    pub(crate) fn remove_item(&mut self, item: Item, state: ItemState) {
        self.items[item as usize][state.index()] -= 1;
    }

    /// Law 9.6.1: i danneggiati tornano nella Satchel, scoperti.
    pub(crate) fn rest(&mut self) {
        for counts in &mut self.items {
            for damaged in ItemState::STATES.iter().filter(|s| s.damaged) {
                let up = ItemState {
                    ruin: damaged.ruin,
                    ..ItemState::READY
                };
                counts[up.index()] += counts[damaged.index()];
                counts[damaged.index()] = 0;
            }
        }
    }
}

impl GameState {
    pub(crate) fn vagabond(&self, player: usize) -> &VagabondState {
        let Some(v) = self.players[player].state.vagabond() else {
            unreachable!("stato del Vagabondo chiesto per un'altra fazione");
        };
        v
    }

    pub(crate) fn vagabond_mut(&mut self, player: usize) -> &mut VagabondState {
        let FactionState::Vagabond(v) = &mut self.players[player].state else {
            unreachable!("stato del Vagabondo chiesto per un'altra fazione");
        };
        v
    }

    /// Law 9.2.8 e 3.3.1: chi ha meno punti sul tracciato rispetto a ogni altro giocatore
    /// (Vagabondo escluso) e non è già in una coalizione; chi ha un Dominio attivo ha tolto il
    /// segnalino dal tracciato e quindi è escluso. A parità, tutti i pari.
    pub(crate) fn coalition_partners(&self, player: usize) -> Vec<usize> {
        let on_track = || {
            (0..self.players.len())
                .filter(move |&p| p != player && self.players[p].dominance.is_none())
        };
        let Some(min) = on_track().map(|p| self.players[p].vp).min() else {
            return Vec::new();
        };
        let in_coalition = |p: usize| {
            self.players
                .iter()
                .any(|q| q.state.vagabond().is_some_and(|v| v.coalition == Some(p)))
        };
        on_track()
            .filter(|&p| self.players[p].vp == min && !in_coalition(p))
            .collect()
    }

    /// Glossario "Enemy": ogni altro giocatore con cui non sei in coalizione (Law 9.2.8).
    pub(crate) fn is_enemy(&self, player: usize, other: usize) -> bool {
        let partner = |a: usize, b: usize| {
            self.players[a]
                .state
                .vagabond()
                .is_some_and(|v| v.coalition == Some(b))
        };
        other != player && !partner(player, other) && !partner(other, player)
    }

    /// Law 9.2.8 e 9.2.9.IIId: la coalizione con un'Ostile la rende Indifferente.
    pub(crate) fn form_coalition(&mut self, player: usize, partner: usize) {
        let v = self.vagabond_mut(player);
        v.coalition = Some(partner);
        if v.relationships[partner] == Relationship::Hostile {
            v.relationships[partner] = Relationship::Track(0);
        }
    }

    /// Law 9.3.2: le foreste, come nodi del grafo.
    pub(crate) fn forest_nodes(&self) -> Vec<usize> {
        (0..self.map.forests.len())
            .map(|i| MAX_CLEARINGS + i)
            .collect()
    }

    /// Law 9.3.1, 9.3.5, 9.3.6: personaggio, oggetti iniziali scoperti, relazioni Indifferenti.
    pub(crate) fn choose_character(&mut self, player: usize, character: Character) {
        let v = self.vagabond_mut(player);
        v.character = Some(character);
        for &item in character.starting_items() {
            v.add_item(item, ItemState::READY);
        }
        v.relationships = [Relationship::Track(0); MAX_PLAYERS];
    }

    /// Law 9.3.3: il mazzo delle missioni mescolato (`perm` come per il mazzo), tre scoperte.
    pub(crate) fn deal_quests(&mut self, perm: &[usize]) {
        self.quest_deck = perm.iter().map(|&i| i as QuestId).collect();
        self.quests = self.quest_deck.drain(..FACE_UP_QUESTS).collect();
    }

    /// Law 9.3.4: la rovina j (in ordine di radura) riceve l'oggetto `RUIN_ITEMS[perm[j]]`.
    pub(crate) fn place_ruin_items(&mut self, perm: &[usize]) {
        let ruins: Vec<usize> = (0..self.board.len())
            .filter(|&c| self.board[c].ruin)
            .collect();
        // Law 9.7.1: con due serie, due oggetti per rovina
        let per_ruin = perm.len() / ruins.len().max(1);
        for (k, &i) in perm.iter().enumerate() {
            self.board[ruins[k / per_ruin]]
                .ruin_items
                .push(RUIN_ITEMS[i % RUIN_ITEMS.len()]);
        }
    }

    /// I seggi dei Vagabondi (Law 9.7: al massimo due).
    pub(crate) fn vagabonds(&self) -> Vec<usize> {
        (0..self.players.len())
            .filter(|&p| self.players[p].faction == Faction::Vagabond)
            .collect()
    }

    /// Law 9.3.1: i personaggi non ancora scelti dall'altro Vagabondo (9.7).
    pub(crate) fn free_characters(&self) -> Vec<Character> {
        let taken: Vec<Character> = self
            .vagabonds()
            .into_iter()
            .filter_map(|p| self.vagabond(p).character)
            .collect();
        CHARACTERS
            .into_iter()
            .filter(|c| !taken.contains(c))
            .collect()
    }

    /// Law 9.2.9: un segnalino relazione per ogni fazione che non è un Vagabondo.
    pub(crate) fn has_relationship(&self, player: usize, other: usize) -> bool {
        other != player && self.players[other].faction != Faction::Vagabond
    }

    pub(crate) fn pawn(&self, player: usize) -> usize {
        let Some(node) = self.vagabond(player).pawn else {
            unreachable!("pedina del Vagabondo prima del setup");
        };
        node
    }

    /// Law 13.7.2: la pedina è in una radura con una Trappola dei Corvi e non si può muovere.
    fn trapped(&self, player: usize) -> bool {
        let node = self.pawn(player);
        node < MAX_CLEARINGS && self.snared(player, node)
    }

    /// Law 9.4.2, 2.4.1: radure e foreste adiacenti alla pedina; dalla radura del Traghetto
    /// anche le altre radure costiere (Law M.3.5: lo Slip è un movimento).
    pub(crate) fn slip_options(&self, player: usize) -> Vec<usize> {
        let node = self.pawn(player);
        if self.trapped(player) {
            return Vec::new();
        }
        let forests = &self.map.forests;
        let mut options: Vec<usize> = if node < MAX_CLEARINGS {
            let touching = (0..forests.len()).filter(|&f| forests[f].clearings.contains(&node));
            self.adjacent_to(player, node)
                .chain(self.ferry_destinations(node))
                .chain(touching.map(|f| MAX_CLEARINGS + f))
                .collect()
        } else {
            let forest = &forests[node - MAX_CLEARINGS];
            let near = forest.adjacent.iter().map(|&f| MAX_CLEARINGS + f);
            forest.clearings.iter().copied().chain(near).collect()
        };
        // Law V.6.2: mai nella radura della Terra bruciata
        options.retain(|&n| n >= MAX_CLEARINGS || !self.board[n].scorched);
        options.sort_unstable();
        options.dedup();
        options
    }

    /// Muove la pedina; fra due radure non adiacenti il movimento è col Traghetto (Law M.3.5).
    pub(crate) fn move_pawn(&mut self, player: usize, to: usize) {
        let from = self.pawn(player);
        if self.may_ride_or_swim(player, from, to) {
            self.stack.push(Step::Crossing {
                player,
                from,
                to,
                n: 0,
            });
            return;
        }
        let ferry = from < MAX_CLEARINGS
            && to < MAX_CLEARINGS
            && !self.adjacent_to(player, from).any(|c| c == to);
        self.place_pawn(player, to, ferry);
    }

    /// Fine del movimento della pedina, poi gli Alleati possono seguirla.
    pub(crate) fn place_pawn(&mut self, player: usize, to: usize, ferry: bool) {
        let from = self.pawn(player);
        self.vagabond_mut(player).pawn = Some(to);
        self.turn_state.pawn_ferried = ferry;
        if ferry {
            self.use_ferry(player, to);
        }
        if from < MAX_CLEARINGS && to < MAX_CLEARINGS {
            self.stack.push(Step::VagabondAllyMove { player, from, to });
        }
    }

    /// Law 9.5.1, 9.2.9.IIIb: un M, più uno se ci sono guerrieri di una fazione Ostile.
    pub(crate) fn boots_to_enter(&self, player: usize, clearing: usize) -> u8 {
        let v = self.vagabond(player);
        let hostile = (0..self.players.len()).any(|p| {
            v.relationships[p] == Relationship::Hostile && self.board[clearing].warriors[p] > 0
        });
        1 + u8::from(hostile)
    }

    /// Law 9.5.1, 9.2.4 (Nimble, anche col Traghetto): mai verso una foresta; dalla foresta
    /// verso le radure adiacenti.
    pub(crate) fn vagabond_moves(&self, player: usize) -> Vec<usize> {
        let node = self.pawn(player);
        if self.trapped(player) {
            return Vec::new();
        }
        let boots = self.vagabond(player).ready(Item::Boot);
        let to: Vec<usize> = if node < MAX_CLEARINGS {
            self.adjacent_to(player, node)
                .chain(self.ferry_destinations(node))
                .collect()
        } else {
            self.map.forests[node - MAX_CLEARINGS].clearings.clone()
        };
        let mut to: Vec<usize> = to
            .into_iter()
            .filter(|&c| self.boots_to_enter(player, c) <= boots && !self.board[c].scorched)
            .collect();
        to.sort_unstable();
        to.dedup();
        to
    }

    /// Law 9.5.3: la pedina è in una radura con una rovina e ha una F scoperta.
    fn can_explore(&self, player: usize) -> bool {
        let node = self.pawn(player);
        node < MAX_CLEARINGS
            && !self.board[node].ruin_items.is_empty()
            && self.vagabond(player).ready(Item::Torch) > 0
    }

    /// Law 9.5.3: esaurisce una F, prende l'oggetto della rovina e segna un punto; l'ultimo
    /// oggetto toglie la rovina. Law 9.7.3: con due Vagabondi l'oggetto si sceglie.
    pub(crate) fn explore(&mut self, player: usize) {
        self.vagabond_mut(player).exhaust(Item::Torch);
        if self.vagabonds().len() > 1 {
            self.stack.push(Step::VagabondExplore { player });
            return;
        }
        let c = self.pawn(player);
        let Some(&item) = self.board[c].ruin_items.last() else {
            unreachable!("Esplorazione senza rovina");
        };
        self.take_ruin_item(player, item, ItemState::READY);
    }

    /// Law 9.7.3: gli oggetti della rovina che si possono prendere, cioè di un tipo di cui non
    /// si ha già un oggetto "R" sulla plancia.
    pub(crate) fn explore_options(&self, player: usize) -> Vec<(Item, ItemState)> {
        let v = self.vagabond(player);
        let ruin = ItemState {
            ruin: true,
            ..ItemState::READY
        };
        let mut options: Vec<(Item, ItemState)> = Vec::new();
        for &item in &self.board[self.pawn(player)].ruin_items {
            let owned = ItemState::STATES
                .iter()
                .any(|&s| s.ruin && v.item_count(item, s) > 0);
            if !owned && !options.contains(&(item, ruin)) {
                options.push((item, ruin));
            }
        }
        options
    }

    /// Law 9.5.3: toglie l'oggetto dalla rovina della pedina, lo dà al Vagabondo e segna un
    /// punto; l'ultimo oggetto toglie la rovina.
    pub(crate) fn take_ruin_item(&mut self, player: usize, item: Item, state: ItemState) {
        let c = self.pawn(player);
        let Some(i) = self.board[c].ruin_items.iter().rposition(|&r| r == item) else {
            unreachable!("oggetto non nella rovina");
        };
        self.board[c].ruin_items.remove(i);
        self.vagabond_mut(player).add_item(item, state);
        self.score(player, 1);
        if self.board[c].ruin_items.is_empty() {
            self.board[c].ruin = false;
        }
    }

    /// Fazioni con pezzi nella radura della pedina (Law 9.5.4, V.1.2); per il glossario
    /// ("Faction Piece") conta anche la pedina dell'altro Vagabondo (Law 9.7).
    pub(crate) fn factions_here(&self, player: usize) -> Vec<usize> {
        let c = self.pawn(player);
        if c >= MAX_CLEARINGS {
            return Vec::new();
        }
        self.others(player)
            .into_iter()
            .filter(|&p| {
                self.board[c].warriors[p] > 0
                    || !self.pieces_of(p, c).is_empty()
                    || self.pawn_in(p, c)
            })
            .collect()
    }

    /// Law 9.5.6: si colpisce un nemico con guerrieri o, senza guerrieri, con altri pezzi; la
    /// pedina dell'altro Vagabondo (Law 9.2.2) e il Signore della Guerra (14.2.2) non si rimuovono.
    pub(crate) fn strike_targets(&self, player: usize) -> Vec<usize> {
        let c = self.pawn(player);
        self.factions_here(player)
            .into_iter()
            .filter(|&p| {
                let warriors = self.board[c].warriors[p];
                self.is_enemy(player, p)
                    && (self.common_warriors(p, c) > 0
                        || (warriors == 0 && !self.pieces_of(p, c).is_empty()))
            })
            .collect()
    }

    /// Tipi di pezzo (non guerrieri) della fazione nella radura della pedina, senza doppioni.
    pub(crate) fn strike_pieces(&self, player: usize, target: usize) -> Vec<Piece> {
        let mut kinds: Vec<Piece> = Vec::new();
        for piece in self.pieces_of(target, self.pawn(player)) {
            if !kinds.contains(&piece) {
                kinds.push(piece);
            }
        }
        kinds
    }

    /// Law 9.5.6: esaurisce una C e toglie un guerriero della fazione; se non ne ha, un altro
    /// suo pezzo (scelto se ce n'è più di un tipo).
    pub(crate) fn strike(&mut self, player: usize, target: usize) {
        let c = self.pawn(player);
        self.vagabond_mut(player).exhaust(Item::Crossbow);
        if self.board[c].warriors[target] > 0 {
            self.board[c].warriors[target] -= 1;
            self.warrior_removed_by_vagabond(player, target);
            self.warriors_removed(target, c, 1);
        } else if let [piece] = self.strike_pieces(player, target)[..] {
            self.remove_piece(player, target, c, piece);
        } else {
            self.stack
                .push(Step::VagabondStrikePiece { player, target });
        }
    }

    /// Law 9.5.4: c'è una fazione nella radura, una carta del seme e un oggetto da esaurire.
    fn can_aid(&self, player: usize) -> bool {
        let c = self.pawn(player);
        c < MAX_CLEARINGS
            && !self.factions_here(player).is_empty()
            && !self.matching_cards(player, c).is_empty()
            && !self.vagabond(player).ready_slots().is_empty()
    }

    /// Law 9.5.4: la carta passa alla fazione aiutata, che sa chi gliel'ha data.
    pub(crate) fn give_aid_card(&mut self, player: usize, target: usize, card: CardId) {
        self.players[player].hand.retain(|&c| c != card);
        self.players[target].hand.push(card);
        self.reveal(target, &[card], 1 << player);
    }

    /// Law 9.2.9.I–II: un Aiuto avvicina all'Alleanza (o, da Alleato, vale due punti); con una
    /// fazione Ostile non cambia nulla (9.2.9.IIIc).
    pub(crate) fn count_aid(&mut self, player: usize, target: usize) {
        if !self.has_relationship(player, target) {
            return;
        }
        match self.vagabond(player).relationships[target] {
            Relationship::Hostile => {}
            Relationship::Track(ALLIED) => self.score(player, ALLY_AID_VP),
            Relationship::Track(space) => {
                let aided = &mut self.turn_state.aided[target];
                *aided += 1;
                if *aided >= AID_COST[usize::from(space)] {
                    // ogni Aiuto vale per un solo passo
                    *aided = 0;
                    self.vagabond_mut(player).relationships[target] =
                        Relationship::Track(space + 1);
                    self.score(player, TRACK_VP[usize::from(space)]);
                }
            }
        }
    }

    /// Law 9.5.4: oggetti fabbricati della fazione aiutata, uno per tipo. Law 14.2.4: quelli delle
    /// Centurie sono nel Tesoro, che non è il riquadro degli oggetti fabbricati.
    pub(crate) fn aid_items(&self, target: usize) -> Vec<(Item, ItemState)> {
        if self.players[target].faction == Faction::Hundreds {
            return Vec::new();
        }
        ITEMS
            .iter()
            .filter(|i| self.players[target].items.contains(i))
            .map(|&i| (i, ItemState::READY))
            .collect()
    }

    /// Law 9.5.4: l'oggetto va nella Satchel scoperto (o sul suo tracciato).
    pub(crate) fn take_aid_item(&mut self, player: usize, target: usize, item: Item) {
        let items = &mut self.players[target].items;
        let Some(i) = items.iter().position(|&x| x == item) else {
            unreachable!("oggetto scelto tra quelli fabbricati");
        };
        items.remove(i);
        self.vagabond_mut(player).add_item(item, ItemState::READY);
    }

    /// La pedina del giocatore (se è un Vagabondo) è nella radura.
    pub(crate) fn pawn_in(&self, player: usize, clearing: usize) -> bool {
        self.players[player]
            .state
            .vagabond()
            .is_some_and(|v| v.pawn == Some(clearing))
    }

    /// Law 4.3.3.I, 9.2.6: guerrieri nella radura, o S integre per il Vagabondo.
    pub(crate) fn battle_warriors(&self, player: usize, clearing: usize) -> u8 {
        match self.players[player].state.vagabond() {
            // Law 9.2.9.IIc: più i guerrieri dell'Alleato trattati come propri
            Some(v) => {
                let ally = match self.turn_state.battle_ally {
                    Some(a) if self.current == player => self.board[clearing].warriors[a],
                    _ => 0,
                };
                v.undamaged_swords() + ally
            }
            // Law 11.2.7.III: più i mercenari che combattono per lui
            None => {
                let c = &self.board[clearing];
                let hired = match self.mercenaries() {
                    Some((buyer, company)) if self.turn_state.hired && buyer == player => {
                        c.warriors[company]
                    }
                    _ => 0,
                };
                c.warriors[player] + hired
            }
        }
    }

    /// Law 9.2.9.III–IIIa: guerrieri tolti dal Vagabondo in battaglia. Il primo rende Ostile
    /// la fazione; gli altri, nel turno del Vagabondo, valgono l'Infamia.
    pub(crate) fn vagabond_removed_in_battle(&mut self, dealer: usize, taker: usize, warriors: u8) {
        // Law V.4.2: in una battaglia istigata, l'Infamia del Vagrant senza nuove Ostilità
        if let Some(v) = self.turn_state.instigator.filter(|&v| v != dealer) {
            self.infamy(v, taker, u32::from(warriors));
        }
        if warriors == 0 || self.players[dealer].faction != Faction::Vagabond {
            return;
        }
        let hostile = self.vagabond(dealer).relationships[taker] == Relationship::Hostile;
        self.warrior_removed_by_vagabond(dealer, taker);
        self.infamy(dealer, taker, u32::from(warriors) - u32::from(!hostile));
    }

    /// Law 9.2.9.IIIa: un punto per pezzo di una fazione Ostile tolto in battaglia nel proprio
    /// turno (oltre ai punti per edifici e segnalini).
    pub(crate) fn infamy(&mut self, dealer: usize, taker: usize, pieces: u32) {
        if self.players[dealer].faction == Faction::Vagabond
            && self.current == dealer
            && self.vagabond(dealer).relationships[taker] == Relationship::Hostile
        {
            self.score(dealer, pieces);
        }
    }

    /// Law 9.2.3: un effetto che toglie tutti i pezzi nemici dalla radura del Vagabondo gli fa
    /// danneggiare tre oggetti (la pedina resta, 9.2.2).
    pub(crate) fn full_removal(&mut self, enemy: usize, clearing: usize) {
        if self.pawn_in(enemy, clearing) {
            self.stack.push(Step::VagabondDamage {
                player: enemy,
                left: FULL_REMOVAL_DAMAGE,
            });
        }
    }

    /// Fazioni Alleate (9.2.9.II) con guerrieri nella radura, tranne `except`.
    pub(crate) fn allies_here(&self, player: usize, clearing: usize, except: usize) -> Vec<usize> {
        let v = self.vagabond(player);
        (0..self.players.len())
            .filter(|&p| p != except && v.relationships[p] == Relationship::Track(ALLIED))
            .filter(|&p| self.board[clearing].warriors[p] > 0)
            .collect()
    }

    /// Law 9.2.9.IIb: Alleati che possono seguire la pedina da `from` a `to` (movimento forzato,
    /// come scelto dalla loro fazione: devono governare partenza o arrivo, Law 4.2.1).
    pub(crate) fn allies_to_move(&self, player: usize, from: usize, to: usize) -> Vec<usize> {
        self.allies_here(player, from, player)
            .into_iter()
            .filter(|&a| self.common_warriors(a, from) > 0 && self.may_move_between(a, from, to))
            .collect()
    }

    /// Law 9.2.9.IIb: i guerrieri Alleati seguono la pedina (col Traghetto anche il loro
    /// giocatore pesca, M.3.5).
    pub(crate) fn move_allies(&mut self, ally: usize, from: usize, to: usize, n: u8) {
        self.board[from].warriors[ally] -= n;
        self.board[to].warriors[ally] += n;
        if self.turn_state.pawn_ferried {
            self.stack.push(Step::Draw { player: ally, n: 1 });
        }
        self.check_outrage(ally, to);
    }

    /// Law 9.2.9.IId: a fine battaglia l'Alleato diventa Ostile se ha perso più guerrieri di
    /// quanti oggetti ha danneggiato il Vagabondo.
    pub(crate) fn ally_check(&mut self, player: usize) {
        let t = self.turn_state;
        if let Some(ally) = t.battle_ally {
            if t.ally_hits > t.item_hits {
                self.vagabond_mut(player).relationships[ally] = Relationship::Hostile;
            }
        }
        self.turn_state.battle_ally = None;
    }

    /// Law 9.2.9.III: togliere un guerriero di una fazione la rende Ostile.
    pub(crate) fn warrior_removed_by_vagabond(&mut self, player: usize, target: usize) {
        self.vagabond_mut(player).relationships[target] = Relationship::Hostile;
    }

    /// Law 9.5.5: missioni scoperte del seme della radura con gli oggetti scoperti necessari.
    pub(crate) fn completable_quests(&self, player: usize) -> Vec<QuestId> {
        let c = self.pawn(player);
        if c >= MAX_CLEARINGS {
            return Vec::new();
        }
        let improvise = self.can_improvise(player);
        self.quests
            .iter()
            .copied()
            .filter(|&q| {
                let (missing, spare) = self.quest_shortfall(player, q);
                self.map.clearings[c].suit == Some(quests()[usize::from(q)].suit)
                    && (missing == 0 || (improvise && missing == 1 && !spare.is_empty()))
            })
            .collect()
    }

    /// Law V.7.2: l'Avventuriero improvvisa una volta per turno.
    fn can_improvise(&self, player: usize) -> bool {
        self.vagabond(player).character == Some(Character::Adventurer)
            && !self.turn_state.improvised
    }

    /// Oggetti della missione che mancano fra quelli scoperti e integri, e i tipi scoperti che
    /// la missione non usa (Law V.7.2: possono fare da oggetto mancante).
    pub(crate) fn quest_shortfall(&self, player: usize, quest: QuestId) -> (usize, Vec<Item>) {
        let v = self.vagabond(player);
        let items = quests()[usize::from(quest)].items;
        let need = |i: Item| items.iter().filter(|&&x| x == i).count();
        let missing = ITEMS
            .iter()
            .map(|&i| need(i).saturating_sub(usize::from(v.ready(i))))
            .sum();
        let spare = ITEMS
            .iter()
            .copied()
            .filter(|&i| usize::from(v.ready(i)) > need(i))
            .collect();
        (missing, spare)
    }

    /// Law 9.5.5: esaurisce i due oggetti e mette la missione fra le completate. Law V.7.2: con
    /// `improvised` quell'oggetto fa da quello che manca, e si esaurisce e danneggia.
    pub(crate) fn complete_quest(
        &mut self,
        player: usize,
        quest: QuestId,
        improvised: Option<Item>,
    ) {
        let items = quests()[usize::from(quest)].items;
        let v = self.vagabond_mut(player);
        let mut used = Vec::new();
        for item in items {
            if v.ready(item) > used.iter().filter(|&&u| u == item).count() as u8 {
                used.push(item);
            }
        }
        for &item in &used {
            v.exhaust(item);
        }
        if let Some(item) = improvised {
            self.turn_state.improvised = true;
            let v = self.vagabond_mut(player);
            let exhausted = v.exhaust(item);
            v.damage(item, exhausted);
        }
        let v = self.vagabond_mut(player);
        v.completed.push(quest);
        self.quests.retain(|&q| q != quest);
    }

    /// Law 9.5.5, V.7.2: completa la missione, chiedendo prima con che cosa improvvisare.
    pub(crate) fn start_quest(&mut self, player: usize, quest: QuestId) {
        let (missing, spare) = self.quest_shortfall(player, quest);
        match (missing, &spare[..]) {
            (0, _) => self.complete_quest(player, quest, None),
            (_, [item]) => self.complete_quest(player, quest, Some(*item)),
            _ => {
                self.stack.push(Step::VagabondImprovise { player, quest });
                return;
            }
        }
        self.stack.push(Step::VagabondQuestReward { player, quest });
    }

    /// Law 9.5.5: un punto per missione completata del seme (compresa questa) o due carte,
    /// poi una nuova missione scoperta.
    pub(crate) fn quest_reward(&mut self, player: usize, quest: QuestId, score: bool) {
        if score {
            let suit = quests()[usize::from(quest)].suit;
            let v = self.vagabond(player);
            let n = v
                .completed
                .iter()
                .filter(|&&q| quests()[usize::from(q)].suit == suit)
                .count();
            self.score(player, n as u32);
        } else {
            self.stack.push(Step::Draw {
                player,
                n: QUEST_DRAW,
            });
        }
        if !self.quest_deck.is_empty() {
            let next = self.quest_deck.remove(0);
            self.quests.push(next);
        }
    }

    /// Law 9.5.8, 9.2.1: un H scoperto per icona; la radura della pedina deve avere il seme
    /// di ogni icona precisa (Law 4.1.1: nella foresta la pedina non ha seme).
    pub(crate) fn vagabond_can_pay(&self, player: usize, cost: &[Suit]) -> bool {
        let c = self.pawn(player);
        c < MAX_CLEARINGS
            && usize::from(self.vagabond(player).ready(Item::Hammer)) >= cost.len()
            && cost
                .iter()
                .all(|&s| s == Suit::Bird || self.map.clearings[c].suit == Some(s))
    }

    /// Azioni del Giorno del Vagabondo disponibili (Law 9.5).
    pub(crate) fn vagabond_daylight_buttons(&self, player: usize) -> Vec<Button> {
        let v = self.vagabond(player);
        let mut buttons = Vec::new();
        if !self.vagabond_moves(player).is_empty() {
            buttons.push(Button::Move);
        }
        if self.can_explore(player) {
            buttons.push(Button::Explore);
        }
        if v.ready(Item::Hammer) > 0 && !v.damaged_slots().is_empty() {
            buttons.push(Button::Repair);
        }
        if v.ready(Item::Crossbow) > 0 && !self.strike_targets(player).is_empty() {
            buttons.push(Button::Strike);
        }
        if self.can_aid(player) {
            buttons.push(Button::Aid);
        }
        if !self.completable_quests(player).is_empty() {
            buttons.push(Button::Quest);
        }
        if !self.craftable(player).is_empty() {
            buttons.push(Button::Craft);
        }
        if v.ready(Item::Sword) > 0 && self.can_battle(player) {
            buttons.push(Button::Battle);
        }
        if self.can_special(player) {
            buttons.push(Button::Special);
        }
        buttons
    }

    /// Law 9.5.9 e appendice V: l'azione speciale del personaggio si può usare? Senza effetto
    /// (nessuno da derubare, nessuna carta, niente da riparare) non si offre.
    fn can_special(&self, player: usize) -> bool {
        let v = self.vagabond(player);
        v.ready(Item::Torch) > 0
            && match v.character {
                Some(Character::Thief) => !self.steal_targets(player).is_empty(),
                Some(Character::Tinker) => !self.day_labor_cards(player).is_empty(),
                Some(Character::Ranger) => !v.damaged_slots().is_empty(),
                Some(Character::Harrier) => !self.trapped(player),
                Some(Character::Scoundrel) => self.pawn(player) < MAX_CLEARINGS,
                Some(Character::Vagrant) => !self.instigate_attackers(player).is_empty(),
                _ => false,
            }
    }

    /// Law V.1.2: chi ha pezzi nella radura e almeno una carta.
    pub(crate) fn steal_targets(&self, player: usize) -> Vec<usize> {
        self.factions_here(player)
            .into_iter()
            .filter(|&p| !self.players[p].hand.is_empty())
            .collect()
    }

    /// Law V.2.2: carte degli scarti del seme della radura, o uccelli.
    pub(crate) fn day_labor_cards(&self, player: usize) -> Vec<CardId> {
        let c = self.pawn(player);
        if c >= MAX_CLEARINGS {
            return Vec::new();
        }
        let suit = self.map.clearings[c].suit;
        let mut cards: Vec<CardId> = self
            .discard
            .iter()
            .copied()
            .filter(|&card| {
                let s = self.cards.cards[usize::from(card)].suit;
                s == Suit::Bird || Some(s) == suit
            })
            .collect();
        cards.sort_unstable();
        cards.dedup();
        cards
    }

    /// Law V.4.2: chi può combattere nella radura del Vagrant (anche lui).
    pub(crate) fn instigate_attackers(&self, player: usize) -> Vec<usize> {
        let c = self.pawn(player);
        if c >= MAX_CLEARINGS {
            return Vec::new();
        }
        (0..self.players.len())
            .filter(|&p| self.battle_clearings(p).contains(&c))
            .collect()
    }

    /// Law V.8.2: ogni altra radura, anche Ostile (non quella della Terra bruciata, V.6.2).
    pub(crate) fn glide_targets(&self, player: usize) -> Vec<usize> {
        let here = self.pawn(player);
        if self.trapped(player) {
            return Vec::new();
        }
        (0..self.board.len())
            .filter(|&c| c != here && !self.board[c].scorched)
            .collect()
    }

    /// Law V.5.2: l'Arbitro nella radura della battaglia che il difensore può arruolare (non
    /// contro sé stesso, e solo se porta almeno una S integra).
    pub(crate) fn arbiter_for(
        &self,
        attacker: usize,
        defender: usize,
        clearing: usize,
    ) -> Option<usize> {
        (0..self.players.len()).find(|&p| {
            p != attacker
                && p != defender
                && self.players[p].state.vagabond().is_some_and(|v| {
                    v.character == Some(Character::Arbiter)
                        && v.pawn == Some(clearing)
                        && v.undamaged_swords() > 0
                })
        })
    }

    /// Law V.9.2: il Ronin con una S scoperta e integra.
    pub(crate) fn can_swift_strike(&self, player: usize) -> bool {
        self.players[player]
            .state
            .vagabond()
            .is_some_and(|v| v.character == Some(Character::Ronin) && v.ready(Item::Sword) > 0)
    }

    /// Law V.3.2: il Nascondiglio chiude il Giorno.
    pub(crate) fn ends_daylight(&self, player: usize, button: Button) -> bool {
        button == Button::Special && self.vagabond(player).character == Some(Character::Ranger)
    }

    /// Law 9.5.9: esaurisce la F e prepara l'azione del personaggio.
    pub(crate) fn special_action(&mut self, player: usize) {
        // Law V.8.2: il Falco esaurisce la F quando sceglie la radura (come nel gioco digitale),
        // così a metà azione lo stato non coincide con quello di una Planata già fatta
        if self.vagabond(player).character == Some(Character::Harrier) {
            self.stack.push(Step::VagabondGlide { player });
            return;
        }
        let torch = self.vagabond_mut(player).exhaust(Item::Torch);
        match self.vagabond(player).character {
            Some(Character::Thief) => match self.steal_targets(player)[..] {
                [from] => self.stack.push(Step::StealCard {
                    player,
                    from,
                    scores: false,
                }),
                _ => self.stack.push(Step::VagabondSteal { player }),
            },
            Some(Character::Tinker) => self.stack.push(Step::VagabondDayLabor { player }),
            Some(Character::Vagrant) => self.stack.push(Step::VagabondInstigate { player }),
            Some(Character::Scoundrel) => {
                // Law V.6.2: la F esaurita resta nella radura per sempre
                let c = self.pawn(player);
                self.vagabond_mut(player).remove_item(Item::Torch, torch);
                self.board[c].scorched = true;
                self.remove_enemy_pieces(player, c, true);
            }
            Some(Character::Ranger) => {
                // Law V.3.2: tre oggetti, o quanti sono danneggiati
                let damaged: u8 = self
                    .vagabond(player)
                    .damaged_slots()
                    .iter()
                    .map(|&(_, _, n)| n)
                    .sum();
                for _ in 0..damaged.min(HIDEOUT_REPAIRS) {
                    self.stack.push(Step::VagabondRepair { player });
                }
            }
            _ => unreachable!("azione speciale non disponibile"),
        }
    }

    pub(crate) fn ruins(&self) -> usize {
        self.board.iter().filter(|c| c.ruin).count()
    }

    /// Le tre missioni scoperte (Law 9.3.3).
    pub fn face_up_quests(&self) -> &[QuestId] {
        &self.quests
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::{quests, Character, ItemState, Relationship, ALLIED, CHARACTERS, RUIN_ITEMS};
    use crate::board::MAX_CLEARINGS;
    use crate::board::{BuildingKind, Piece, Token, TokenKind};
    use crate::cards::{CardDb, Item};
    use crate::factions::eyrie::Leader;
    use crate::factions::Faction;
    use crate::map::Map;
    use crate::state::{
        Action, Button, Chance, ChanceOutcome, Config, GameState, Pending, Question, Step,
    };
    use crate::testutil::{clear_hand, give, place_buildings};

    const READY: ItemState = ItemState::READY;
    const EXHAUSTED: ItemState = ItemState::STATES[1];
    const DAMAGED: ItemState = ItemState::STATES[2];
    const DAMAGED_EXHAUSTED: ItemState = ItemState::STATES[3];

    fn set(g: &mut GameState, item: Item, state: ItemState, n: u8) {
        g.vagabond_mut(2).items[item as usize][state.index()] = n;
    }

    /// Il Giorno del Vagabondo, con la pedina nel nodo `pawn`.
    fn daylight(mut g: GameState, pawn: usize) -> GameState {
        g.vagabond_mut(2).pawn = Some(pawn);
        g.current = 2;
        g.start(Step::Daylight);
        g
    }

    fn buttons(g: &GameState) -> Vec<Button> {
        match g.pending() {
            Pending::Decision {
                player: 2,
                question: Question::Buttons(b),
            } => b.clone(),
            other => panic!("non è il menu del Giorno del Vagabondo: {other:?}"),
        }
    }

    fn press(g: &mut GameState, button: Button) {
        let i = buttons(g).iter().position(|&b| b == button).unwrap();
        g.apply(Action::Button(i)).unwrap();
    }

    fn clearing_options(g: &GameState) -> Vec<usize> {
        match g.pending() {
            Pending::Decision {
                question: Question::Clearing(c) | Question::OptionalClearing(c),
                ..
            } => c.clone(),
            other => panic!("non si sceglie una radura: {other:?}"),
        }
    }

    /// Marquise, Eyrie e Vagabondo sull'Autunno, mazzo mescolato: si prepara la Marquise.
    fn three_factions() -> GameState {
        with_factions(vec![Faction::Marquise, Faction::Eyrie, Faction::Vagabond])
    }

    fn with_factions(factions: Vec<Faction>) -> GameState {
        let map = Map::from_json(include_str!("../../../../data/maps/fall.json")).unwrap();
        let cards = CardDb::from_json(include_str!("../../../../data/cards/base.json")).unwrap();
        let config = Config {
            factions,
            seed: 1,
            random_suits: false,
        };
        let mut g = GameState::new(Arc::new(map), Arc::new(cards), config).unwrap();
        let outcome = g.sample_chance().unwrap();
        g.resolve_chance(outcome).unwrap();
        g
    }

    /// Setup di Marquise (Mastio in 11) ed Eyrie (Despota): tocca al Vagabondo.
    fn up_to_the_vagabond() -> GameState {
        let mut g = three_factions();
        for c in [11, 11, 5, 4] {
            g.apply(Action::Clearing(c)).unwrap();
        }
        g.apply(Action::Leader(Leader::Despot)).unwrap();
        g
    }

    fn set_up(character: Character) -> GameState {
        let mut g = up_to_the_vagabond();
        g.apply(Action::Character(character)).unwrap();
        g.apply(Action::Clearing(MAX_CLEARINGS + 3)).unwrap();
        g.resolve_chance(ChanceOutcome::Permutation((0..quests().len()).collect()))
            .unwrap();
        g.resolve_chance(ChanceOutcome::Permutation(vec![3, 2, 1, 0]))
            .unwrap();
        g
    }

    fn two_vagabonds_up_to_the_setup() -> GameState {
        let mut g = with_factions(vec![
            Faction::Marquise,
            Faction::Vagabond,
            Faction::Vagabond,
        ]);
        for c in [11, 11, 5, 4] {
            g.apply(Action::Clearing(c)).unwrap();
        }
        g
    }

    /// Due Vagabondi (Law 9.7): il Ladro (seggio 1) prepara per primo, poi il Ranger.
    fn two_vagabonds() -> GameState {
        let mut g = two_vagabonds_up_to_the_setup();
        g.resolve_chance(ChanceOutcome::Index(0)).unwrap();
        g.apply(Action::Character(Character::Thief)).unwrap();
        g.apply(Action::Clearing(MAX_CLEARINGS + 3)).unwrap();
        g.resolve_chance(ChanceOutcome::Permutation((0..quests().len()).collect()))
            .unwrap();
        g.resolve_chance(ChanceOutcome::Permutation((0..8).collect()))
            .unwrap();
        g.apply(Action::Character(Character::Ranger)).unwrap();
        g.apply(Action::Clearing(MAX_CLEARINGS + 2)).unwrap();
        g
    }

    #[test]
    fn two_vagabonds_set_up_in_random_order_with_different_characters() {
        // Law 9.7.1: chi prepara per primo è casuale; due oggetti "R" per rovina; Law 9.7.2:
        // un solo mazzo di missioni
        let mut g = two_vagabonds_up_to_the_setup();
        assert_eq!(g.pending(), &Pending::Chance(Chance::FirstVagabond));
        g.resolve_chance(ChanceOutcome::Index(1)).unwrap();
        assert_eq!(
            g.pending(),
            &Pending::Decision {
                player: 2,
                question: Question::Character(CHARACTERS.to_vec())
            }
        );
        g.apply(Action::Character(Character::Thief)).unwrap();
        g.apply(Action::Clearing(MAX_CLEARINGS + 3)).unwrap();
        g.resolve_chance(ChanceOutcome::Permutation((0..quests().len()).collect()))
            .unwrap();
        assert_eq!(
            g.pending(),
            &Pending::Chance(Chance::RuinItems { items: 8 })
        );
        g.resolve_chance(ChanceOutcome::Permutation((0..8).collect()))
            .unwrap();
        let others: Vec<Character> = CHARACTERS
            .into_iter()
            .filter(|&c| c != Character::Thief)
            .collect();
        assert_eq!(
            g.pending(),
            &Pending::Decision {
                player: 1,
                question: Question::Character(others)
            }
        );
        g.apply(Action::Character(Character::Ranger)).unwrap();
        g.apply(Action::Clearing(MAX_CLEARINGS + 2)).unwrap();
        assert!(!matches!(g.pending(), Pending::Chance(_)));
        assert_eq!(g.face_up_quests().len(), 3);
        let ruins: Vec<usize> = (0..g.board().len())
            .filter(|&c| g.board()[c].ruin)
            .collect();
        assert_eq!(ruins.len(), 4);
        for c in ruins {
            assert_eq!(g.board()[c].ruin_items.len(), 2);
        }
    }

    /// Oggetto "R" scoperto e integro preso da una rovina (Law 9.7.3).
    const RUIN: ItemState = ItemState::STATES[4];

    fn item_options(g: &GameState) -> Vec<(Item, ItemState)> {
        match g.pending() {
            Pending::Decision {
                question: Question::OptionalItem(items),
                ..
            } => items.clone(),
            other => panic!("non si sceglie un oggetto: {other:?}"),
        }
    }

    #[test]
    fn with_two_vagabonds_explore_chooses_one_of_the_ruin_items() {
        // Law 9.7.3: chi esplora una rovina con due oggetti li guarda e ne prende uno a scelta;
        // con due Esplorazioni li prende entrambi. Sotto la rovina in 3: stivali e sacca
        let mut g = daylight(two_vagabonds(), 3);
        set(&mut g, Item::Torch, READY, 2);
        assert_eq!(g.board()[3].ruin_items, vec![Item::Boot, Item::Sack]);
        let vp = g.vp(2);
        press(&mut g, Button::Explore);
        assert_eq!(
            item_options(&g),
            vec![(Item::Boot, RUIN), (Item::Sack, RUIN)]
        );
        g.apply(Action::Item(Item::Sack, RUIN)).unwrap();
        assert_eq!(g.vagabond(2).item_count(Item::Sack, RUIN), 1);
        assert_eq!(g.vagabond(2).item_count(Item::Torch, EXHAUSTED), 1);
        assert_eq!(g.vp(2), vp + 1);
        assert_eq!(g.board()[3].ruin_items, vec![Item::Boot]);
        assert!(g.board()[3].ruin);
        // gli stivali del Ranger non sono "R": si possono prendere quelli della rovina
        press(&mut g, Button::Explore);
        assert_eq!(item_options(&g), vec![(Item::Boot, RUIN)]);
        g.apply(Action::Item(Item::Boot, RUIN)).unwrap();
        assert_eq!(g.vp(2), vp + 2);
        assert!(!g.board()[3].ruin);
        assert!(g.board()[3].ruin_items.is_empty());
    }

    #[test]
    fn a_vagabond_cannot_take_an_r_item_of_a_type_it_already_has() {
        // Law 9.7.3: niente oggetto "R" dello stesso tipo di uno "R" sulla plancia (in ogni
        // stato); chi esplora e non prende nulla non segna, ma la F resta esaurita
        let mut g = daylight(two_vagabonds(), 3);
        set(&mut g, Item::Sack, ItemState::STATES[7], 1);
        let vp = g.vp(2);
        press(&mut g, Button::Explore);
        assert_eq!(item_options(&g), vec![(Item::Boot, RUIN)]);
        g.apply(Action::Pass).unwrap();
        assert_eq!(g.vp(2), vp);
        assert_eq!(g.vagabond(2).item_count(Item::Torch, EXHAUSTED), 1);
        assert_eq!(g.board()[3].ruin_items, vec![Item::Boot, Item::Sack]);
        // con entrambi i tipi già presi non c'è nulla da scegliere
        let mut g = two_vagabonds();
        set(&mut g, Item::Sack, RUIN, 1);
        set(&mut g, Item::Boot, RUIN, 1);
        let mut g = daylight(g, 3);
        press(&mut g, Button::Explore);
        buttons(&g);
        assert_eq!(g.vp(2), vp);
        assert_eq!(g.vagabond(2).item_count(Item::Torch, EXHAUSTED), 1);
        assert_eq!(g.board()[3].ruin_items, vec![Item::Boot, Item::Sack]);
    }

    #[test]
    fn aid_to_the_other_vagabond_has_no_relationship() {
        // Law 9.2.9: un segnalino relazione per ogni fazione che non è un Vagabondo
        let mut g = two_vagabonds();
        g.board[5].warriors[0] = 0;
        g.vagabond_mut(1).pawn = Some(5);
        g.count_aid(2, 1);
        g.count_aid(2, 1);
        assert_eq!(g.vagabond(2).relationships[1], Relationship::Track(0));
        assert!(!g.has_relationship(2, 1));
        assert!(g.has_relationship(2, 0));
    }

    #[test]
    fn the_other_vagabond_pawn_can_be_aided_and_robbed_but_not_struck() {
        // Glossario "Faction Piece": anche la pedina è un pezzo di fazione, quindi chi ha solo
        // la pedina nella radura si aiuta (Law 9.5.4) e si deruba (Law V.1.2); il Colpo invece
        // rimuove un pezzo e la pedina non si rimuove (Law 9.2.2, 9.5.6)
        let mut g = two_vagabonds();
        g.board[5].warriors[0] = 0;
        g.board[5].buildings.clear();
        assert!(g.pieces_of(0, 5).is_empty());
        g.vagabond_mut(1).pawn = Some(5);
        give(&mut g, 2, "fox_anvil");
        set(&mut g, Item::Crossbow, READY, 1);
        let g = daylight(g, 5);
        assert_eq!(g.factions_here(2), vec![1]);
        assert_eq!(g.steal_targets(1), vec![2]);
        let b = buttons(&g);
        assert!(b.contains(&Button::Aid));
        assert!(!b.contains(&Button::Strike));
    }

    #[test]
    fn setup_chooses_character_then_a_forest() {
        // Law 9.3.1: un personaggio; 9.3.2: la pedina in una foresta qualsiasi
        let mut g = up_to_the_vagabond();
        assert_eq!(
            g.pending(),
            &Pending::Decision {
                player: 2,
                question: Question::Character(CHARACTERS.to_vec())
            }
        );
        g.apply(Action::Character(Character::Thief)).unwrap();
        let forests: Vec<usize> = (0..7).map(|i| MAX_CLEARINGS + i).collect();
        assert_eq!(
            g.pending(),
            &Pending::Decision {
                player: 2,
                question: Question::Clearing(forests)
            }
        );
        assert_eq!(
            g.apply(Action::Clearing(0)),
            Err(crate::state::EngineError::IllegalAction)
        );
        g.apply(Action::Clearing(MAX_CLEARINGS + 3)).unwrap();
        // Law 9.3.3, 9.3.4: missioni e oggetti delle rovine sono mescolati
        assert_eq!(g.pending(), &Pending::Chance(Chance::Quests { cards: 15 }));
        let perm: Vec<usize> = (0..15).rev().collect();
        g.resolve_chance(ChanceOutcome::Permutation(perm)).unwrap();
        assert_eq!(g.face_up_quests(), &[14, 13, 12]);
        assert_eq!(g.quest_deck.len(), 12);
        assert_eq!(
            g.pending(),
            &Pending::Chance(Chance::RuinItems { items: 4 })
        );
    }

    #[test]
    fn setup_places_ruin_items_starting_items_and_relationships() {
        let g = set_up(Character::Thief);
        // si gioca: tocca alla Marquise
        assert!(matches!(g.pending(), Pending::Decision { player: 0, .. }));
        let v = g.vagabond(2);
        assert_eq!(v.pawn, Some(MAX_CLEARINGS + 3));
        // Law 9.2.2: la pedina non è un guerriero
        assert!(g.board().iter().all(|c| c.warriors[2] == 0));
        // Law 9.3.4: un oggetto "R" sotto ogni rovina, nell'ordine estratto
        let ruins: Vec<usize> = (0..12).filter(|&c| g.board()[c].ruin).collect();
        for (j, &c) in ruins.iter().enumerate() {
            assert_eq!(g.board()[c].ruin_items, vec![RUIN_ITEMS[3 - j]]);
        }
        // Appendice V.1.1: Ladro con stivale, torcia, tè e spada, scoperti e integri
        for item in [Item::Boot, Item::Torch, Item::Teapot, Item::Sword] {
            assert_eq!(v.item_count(item, ItemState::READY), 1);
        }
        assert_eq!(
            v.items.iter().flatten().map(|&n| u32::from(n)).sum::<u32>(),
            4
        );
        // Law 9.3.6: Indifferente con tutte le fazioni
        assert_eq!(v.relationships[0], Relationship::Track(0));
        assert_eq!(v.relationships[1], Relationship::Track(0));
        // gli oggetti del Vagabondo non vengono dalla riserva comune (Law 5.1.5)
        assert_eq!(g.item_supply(), &crate::cards::ITEM_SUPPLY);
    }

    #[test]
    fn starting_items_follow_the_character() {
        // Appendice V.5.1: Arbitro con due spade; V.8.1: Harrier con monete e balestra
        let g = set_up(Character::Arbiter);
        assert_eq!(g.vagabond(2).item_count(Item::Sword, ItemState::READY), 2);
        let g = set_up(Character::Harrier);
        let v = g.vagabond(2);
        for item in [Item::Goldstack, Item::Torch, Item::Sword, Item::Crossbow] {
            assert_eq!(v.item_count(item, ItemState::READY), 1);
        }
        assert_eq!(v.item_count(Item::Boot, ItemState::READY), 0);
    }

    #[test]
    fn quests_are_the_fifteen_of_the_deck() {
        // Law 9.5.5: cinque missioni per seme, due oggetti ciascuna
        let q = quests();
        assert_eq!(q.len(), 15);
        for suit in [
            crate::map::Suit::Fox,
            crate::map::Suit::Rabbit,
            crate::map::Suit::Mouse,
        ] {
            assert_eq!(q.iter().filter(|x| x.suit == suit).count(), 5);
        }
        assert!(q.iter().any(|x| x.items.contains(&Item::Torch)));
    }

    #[test]
    fn refresh_flips_two_per_teapot_on_the_track_plus_three() {
        // Law 9.4.1: un T scoperto sul tracciato, quindi 2 + 3 = 5 oggetti
        let mut g = set_up(Character::Thief);
        for item in [Item::Boot, Item::Torch, Item::Sword] {
            set(&mut g, item, READY, 0);
            set(&mut g, item, EXHAUSTED, 1);
        }
        set(&mut g, Item::Hammer, EXHAUSTED, 2);
        set(&mut g, Item::Crossbow, EXHAUSTED, 1);
        // anche un oggetto danneggiato ed esausto si può scoprire (resta danneggiato)
        set(&mut g, Item::Sword, DAMAGED_EXHAUSTED, 1);
        g.current = 2;
        g.start(Step::Birdsong);
        assert_eq!(
            g.pending(),
            &Pending::Decision {
                player: 2,
                // Law 9.4.1: 5 da scoprire su 7, si parte da dove ne restano almeno 5
                question: Question::Item(vec![
                    (Item::Boot, EXHAUSTED),
                    (Item::Crossbow, EXHAUSTED),
                    (Item::Hammer, EXHAUSTED),
                ])
            }
        );
        assert_eq!(
            g.apply(Action::Item(Item::Teapot, EXHAUSTED)),
            Err(crate::state::EngineError::IllegalAction)
        );
        for (item, state) in [
            (Item::Boot, EXHAUSTED),
            (Item::Crossbow, EXHAUSTED),
            (Item::Hammer, EXHAUSTED),
            (Item::Hammer, EXHAUSTED),
            (Item::Sword, DAMAGED_EXHAUSTED),
        ] {
            g.apply(Action::Item(item, state)).unwrap();
        }
        let v = g.vagabond(2);
        assert_eq!(v.item_count(Item::Sword, DAMAGED), 1);
        assert_eq!(v.item_count(Item::Hammer, READY), 2);
        assert_eq!(v.item_count(Item::Boot, READY), 1);
        assert_eq!(v.item_count(Item::Sword, EXHAUSTED), 1);
        assert_eq!(v.item_count(Item::Torch, EXHAUSTED), 1);
        // Law 9.4.2: poi lo Slip
        assert!(matches!(
            g.pending(),
            Pending::Decision {
                player: 2,
                question: Question::OptionalClearing(_)
            }
        ));
    }

    #[test]
    fn refresh_asks_items_in_a_fixed_order() {
        // Law 9.4.1: conta solo quali oggetti si scoprono; si chiedono nell'ordine dell'elenco
        // (dopo la balestra non si torna allo stivale), così ogni scelta ha una sola sequenza.
        // Un T scoperto: budget 5 su 6 esausti; dal martello ne resterebbero solo 4
        let mut g = set_up(Character::Thief);
        for item in [Item::Boot, Item::Torch, Item::Sword] {
            set(&mut g, item, READY, 0);
            set(&mut g, item, EXHAUSTED, 1);
        }
        set(&mut g, Item::Hammer, EXHAUSTED, 2);
        set(&mut g, Item::Crossbow, EXHAUSTED, 1);
        g.current = 2;
        g.start(Step::Birdsong);
        assert_eq!(
            g.pending(),
            &Pending::Decision {
                player: 2,
                question: Question::Item(vec![
                    (Item::Boot, EXHAUSTED),
                    (Item::Crossbow, EXHAUSTED)
                ])
            }
        );
        assert_eq!(
            g.apply(Action::Item(Item::Hammer, EXHAUSTED)),
            Err(crate::state::EngineError::IllegalAction)
        );
        // saltato lo stivale, restano esattamente 4 oggetti per il budget: si scoprono tutti
        g.apply(Action::Item(Item::Crossbow, EXHAUSTED)).unwrap();
        let v = g.vagabond(2);
        assert_eq!(v.item_count(Item::Boot, EXHAUSTED), 1);
        for item in [Item::Crossbow, Item::Sword, Item::Torch] {
            assert_eq!(v.item_count(item, EXHAUSTED), 0);
        }
        assert_eq!(v.item_count(Item::Hammer, READY), 2);
    }

    #[test]
    fn teapots_flipped_while_refreshing_do_not_count() {
        // Law 9.4.1: nessun T scoperto all'inizio, quindi solo 3 oggetti anche se il primo è un T
        let mut g = set_up(Character::Thief);
        for item in [Item::Boot, Item::Torch, Item::Teapot, Item::Sword] {
            set(&mut g, item, READY, 0);
        }
        set(&mut g, Item::Teapot, EXHAUSTED, 1);
        set(&mut g, Item::Torch, EXHAUSTED, 3);
        g.current = 2;
        g.start(Step::Birdsong);
        g.apply(Action::Item(Item::Teapot, EXHAUSTED)).unwrap();
        // poi due sole torce (budget 3), senza chiedere
        assert_eq!(g.vagabond(2).item_count(Item::Torch, EXHAUSTED), 1);
        assert!(matches!(
            g.pending(),
            Pending::Decision {
                question: Question::OptionalClearing(_),
                ..
            }
        ));
    }

    #[test]
    fn refresh_does_not_ask_without_a_choice() {
        // Law 9.4.1: con al più 5 oggetti esausti si scoprono tutti
        let mut g = set_up(Character::Thief);
        for item in [Item::Boot, Item::Sword] {
            set(&mut g, item, READY, 0);
            set(&mut g, item, EXHAUSTED, 1);
        }
        g.current = 2;
        g.start(Step::Birdsong);
        let v = g.vagabond(2);
        assert_eq!(v.item_count(Item::Boot, READY), 1);
        assert_eq!(v.item_count(Item::Sword, READY), 1);
        // con un solo tipo di oggetto esausto se ne scoprono fino al limite, senza chiedere
        let mut g = set_up(Character::Thief);
        set(&mut g, Item::Teapot, READY, 0);
        set(&mut g, Item::Sword, READY, 0);
        set(&mut g, Item::Sword, EXHAUSTED, 6);
        g.current = 2;
        g.start(Step::Birdsong);
        let v = g.vagabond(2);
        assert_eq!(v.item_count(Item::Sword, READY), 3);
        assert_eq!(v.item_count(Item::Sword, EXHAUSTED), 3);
        assert!(matches!(
            g.pending(),
            Pending::Decision {
                question: Question::OptionalClearing(_),
                ..
            }
        ));
    }

    #[test]
    fn slip_moves_to_an_adjacent_clearing_or_forest() {
        // Law 9.4.2, 2.4.1 (Autunno): la foresta 3 tocca le radure 4, 5, 11 e le foreste 1 e 4
        let mut g = set_up(Character::Thief);
        g.current = 2;
        g.start(Step::Birdsong);
        let node = |f: usize| MAX_CLEARINGS + f;
        assert_eq!(
            g.pending(),
            &Pending::Decision {
                player: 2,
                question: Question::OptionalClearing(vec![4, 5, 11, node(1), node(4)])
            }
        );
        g.apply(Action::Clearing(5)).unwrap();
        assert_eq!(g.vagabond(2).pawn, Some(5));
        // dalla radura 5: le radure lungo i sentieri e le foreste che la toccano
        g.start(Step::VagabondSlip { player: 2 });
        assert_eq!(
            g.pending(),
            &Pending::Decision {
                player: 2,
                question: Question::OptionalClearing(vec![
                    3,
                    4,
                    6,
                    9,
                    11,
                    node(1),
                    node(2),
                    node(3),
                    node(4),
                    node(5)
                ])
            }
        );
        // lo Slip è facoltativo
        g.apply(Action::Pass).unwrap();
        assert_eq!(g.vagabond(2).pawn, Some(5));
    }

    #[test]
    fn evening_rests_in_a_forest_draws_and_discards() {
        let mut g = set_up(Character::Thief);
        // Law 9.6.1: nella foresta tutti i danneggiati tornano nella Satchel, scoperti
        set(&mut g, Item::Sword, READY, 0);
        set(&mut g, Item::Sword, DAMAGED_EXHAUSTED, 1);
        set(&mut g, Item::Boot, READY, 0);
        set(&mut g, Item::Boot, DAMAGED, 1);
        // Law 9.6.2: una carta più una per X scoperto sul tracciato
        set(&mut g, Item::Goldstack, READY, 2);
        assert_eq!(g.hand(2).len(), 3);
        g.current = 2;
        g.start(Step::Evening);
        let v = g.vagabond(2);
        assert_eq!(v.item_count(Item::Sword, READY), 1);
        assert_eq!(v.item_count(Item::Boot, READY), 1);
        assert_eq!(v.item_count(Item::Sword, DAMAGED_EXHAUSTED), 0);
        assert_eq!(v.item_count(Item::Boot, DAMAGED), 0);
        // Law 9.6.3: sei carte, se ne scarta una
        assert_eq!(g.hand(2).len(), 6);
        let card = g.hand(2)[0];
        assert_eq!(
            g.pending(),
            &Pending::Decision {
                player: 2,
                question: Question::Card {
                    cards: g.hand(2).to_vec(),
                    optional: false
                }
            }
        );
        g.apply(Action::Card(card)).unwrap();
        assert_eq!(g.hand(2).len(), 5);
        // Law 9.6.4: tre oggetti nella Satchel, sotto il limite: niente da togliere
        assert!(!matches!(
            g.pending(),
            Pending::Decision {
                question: Question::Item(_),
                ..
            }
        ));
    }

    #[test]
    fn evening_in_a_clearing_does_not_rest() {
        // Law 9.6.1: il Riposo vale solo nella foresta
        let mut g = set_up(Character::Thief);
        g.vagabond_mut(2).pawn = Some(5);
        set(&mut g, Item::Sword, READY, 0);
        set(&mut g, Item::Sword, DAMAGED, 1);
        g.current = 2;
        g.start(Step::Evening);
        assert_eq!(g.vagabond(2).item_count(Item::Sword, DAMAGED), 1);
        // Law 9.6.2: nessun X, una carta
        assert_eq!(g.hand(2).len(), 4);
    }

    #[test]
    fn item_capacity_removes_from_satchel_and_damaged_box() {
        // Law 9.6.4: limite 6 + 2 per B scoperto sul tracciato; gli oggetti sui tracciati non
        // contano (Calderaio: un B, limite 8)
        let mut g = set_up(Character::Tinker);
        g.vagabond_mut(2).pawn = Some(5);
        set(&mut g, Item::Boot, READY, 2);
        set(&mut g, Item::Sword, READY, 3);
        set(&mut g, Item::Crossbow, DAMAGED_EXHAUSTED, 1);
        // Law 9.2.5.I: tre T sul tracciato, il quarto nella Satchel
        set(&mut g, Item::Teapot, READY, 4);
        g.current = 2;
        g.start(Step::Evening);
        // 2 M, F, H, 3 S, C, un T: nove oggetti, uno di troppo (il B sul tracciato non si toglie)
        assert_eq!(
            g.pending(),
            &Pending::Decision {
                player: 2,
                question: Question::Item(vec![
                    (Item::Boot, READY),
                    (Item::Crossbow, DAMAGED_EXHAUSTED),
                    (Item::Hammer, READY),
                    (Item::Sword, READY),
                    (Item::Teapot, READY),
                    (Item::Torch, READY),
                ])
            }
        );
        g.apply(Action::Item(Item::Teapot, READY)).unwrap();
        assert_eq!(g.vagabond(2).item_count(Item::Teapot, READY), 3);
        assert!(!matches!(
            g.pending(),
            Pending::Decision {
                question: Question::Item(_),
                ..
            }
        ));
        // tolto dal gioco, non torna nella riserva
        assert_eq!(g.item_supply(), &crate::cards::ITEM_SUPPLY);
    }

    #[test]
    fn move_exhausts_a_boot_and_never_enters_a_forest() {
        // Law 9.5.1: dalla foresta 3 solo verso le radure adiacenti (4, 5, 11)
        let mut g = daylight(set_up(Character::Thief), MAX_CLEARINGS + 3);
        assert_eq!(buttons(&g), vec![Button::EndDaylight, Button::Move]);
        press(&mut g, Button::Move);
        assert_eq!(clearing_options(&g), vec![4, 5, 11]);
        g.apply(Action::Clearing(5)).unwrap();
        let v = g.vagabond(2);
        assert_eq!(v.pawn, Some(5));
        assert_eq!(v.item_count(Item::Boot, EXHAUSTED), 1);
        // senza stivali scoperti non si muove più
        assert!(!buttons(&g).contains(&Button::Move));
        // Law 9.2.4 Nimble: si muove anche se nessuno dei due governa; mai verso le foreste
        set(&mut g, Item::Boot, READY, 1);
        g.board[4].warriors[0] = 3;
        g.refresh();
        press(&mut g, Button::Move);
        assert_eq!(clearing_options(&g), vec![3, 4, 6, 9, 11]);
    }

    #[test]
    fn moving_into_hostile_warriors_costs_an_extra_boot() {
        // Law 9.2.9.IIIb: un M in più verso guerrieri di una fazione Ostile (l'Eyrie, che ha
        // guerrieri solo nel suo angolo 0; la Marquise ne ha quasi ovunque)
        let mut g = set_up(Character::Thief);
        g.vagabond_mut(2).relationships[1] = Relationship::Hostile;
        g.board[4].warriors[1] = 1;
        let mut g = daylight(g, MAX_CLEARINGS + 3);
        press(&mut g, Button::Move);
        assert_eq!(clearing_options(&g), vec![5, 11]);
        let mut g = set_up(Character::Ronin);
        g.vagabond_mut(2).relationships[1] = Relationship::Hostile;
        g.board[4].warriors[1] = 1;
        let mut g = daylight(g, MAX_CLEARINGS + 3);
        press(&mut g, Button::Move);
        assert_eq!(clearing_options(&g), vec![4, 5, 11]);
        g.apply(Action::Clearing(4)).unwrap();
        assert_eq!(g.vagabond(2).item_count(Item::Boot, EXHAUSTED), 2);
    }

    #[test]
    fn the_ferry_carries_the_vagabond_in_move_and_slip() {
        // Law M.3.5 con Nimble (9.2.4): anche senza governare; il Vagabondo pesca una carta.
        // Traghetto finto sull'Autunno: in 5, radure costiere 0, 5, 10
        let mut g = set_up(Character::Ronin);
        let map = std::sync::Arc::make_mut(&mut g.map);
        map.ferry = Some(5);
        map.coastal = vec![0, 5, 10];
        g.board[5].warriors[0] = 3;
        let mut g = daylight(g, 5);
        let hand = g.hand(2).len();
        press(&mut g, Button::Move);
        assert_eq!(clearing_options(&g), vec![0, 3, 4, 6, 9, 10, 11]);
        g.apply(Action::Clearing(10)).unwrap();
        assert_eq!(g.vagabond(2).pawn, Some(10));
        assert_eq!(g.map().ferry, Some(10));
        assert_eq!(g.hand(2).len(), hand + 1);
        // una volta per turno
        press(&mut g, Button::Move);
        assert!(!clearing_options(&g).contains(&0));
        // lo Slip è un movimento: anche lui può prendere il Traghetto (turno nuovo)
        let mut g = set_up(Character::Thief);
        let map = std::sync::Arc::make_mut(&mut g.map);
        map.ferry = Some(5);
        map.coastal = vec![0, 5, 10];
        g.vagabond_mut(2).pawn = Some(5);
        g.current = 2;
        g.start(Step::VagabondSlip { player: 2 });
        assert!(clearing_options(&g).contains(&0));
        g.apply(Action::Clearing(0)).unwrap();
        assert_eq!(g.map().ferry, Some(0));
        assert_eq!(g.hand(2).len(), hand + 1);
    }

    #[test]
    fn explore_takes_the_ruin_item_and_scores() {
        // Law 9.5.3 (Autunno, rovine in 3, 5, 6, 7): sotto la rovina in 3 c'è la spada
        let mut g = daylight(set_up(Character::Thief), 3);
        assert_eq!(g.board()[3].ruin_items, vec![Item::Sword]);
        let vp = g.vp(2);
        press(&mut g, Button::Explore);
        let v = g.vagabond(2);
        assert_eq!(v.item_count(Item::Torch, EXHAUSTED), 1);
        assert_eq!(v.item_count(Item::Sword, READY), 2);
        assert_eq!(g.vp(2), vp + 1);
        // l'ultimo oggetto toglie la rovina
        assert!(!g.board()[3].ruin);
        assert!(g.board()[3].ruin_items.is_empty());
        assert!(!buttons(&g).contains(&Button::Explore));
    }

    #[test]
    fn repair_moves_a_damaged_item_back_keeping_its_side() {
        // Law 9.5.7: un H esaurito, l'oggetto torna nella Satchel dallo stesso lato
        let mut g = set_up(Character::Tinker);
        set(&mut g, Item::Sword, DAMAGED_EXHAUSTED, 1);
        set(&mut g, Item::Boot, READY, 0);
        set(&mut g, Item::Boot, DAMAGED, 1);
        let mut g = daylight(g, MAX_CLEARINGS + 3);
        press(&mut g, Button::Repair);
        assert_eq!(
            g.pending(),
            &Pending::Decision {
                player: 2,
                question: Question::Item(vec![
                    (Item::Boot, DAMAGED),
                    (Item::Sword, DAMAGED_EXHAUSTED)
                ])
            }
        );
        g.apply(Action::Item(Item::Sword, DAMAGED_EXHAUSTED))
            .unwrap();
        let v = g.vagabond(2);
        assert_eq!(v.item_count(Item::Sword, EXHAUSTED), 1);
        assert_eq!(v.item_count(Item::Hammer, EXHAUSTED), 1);
        assert_eq!(v.item_count(Item::Boot, DAMAGED), 1);
        // senza H scoperti non si ripara più
        assert!(!buttons(&g).contains(&Button::Repair));
    }

    #[test]
    fn the_vagabond_cannot_activate_dominance() {
        // Law 9.2.8: niente vittoria per Dominio (la coalizione è solo con 4 o più giocatori)
        let mut g = set_up(Character::Thief);
        g.players[2].vp = 12;
        give(&mut g, 2, "fox_dominance");
        let g = daylight(g, MAX_CLEARINGS + 3);
        assert!(!buttons(&g).contains(&Button::ActivateDominance));
    }

    #[test]
    fn strike_removes_a_warrior_and_makes_the_faction_hostile() {
        // Law 9.5.6, 9.2.9.III (Autunno: in 5 c'è un guerriero della Marquise dal setup)
        let mut g = daylight(set_up(Character::Ranger), 5);
        let vp = g.vp(2);
        press(&mut g, Button::Strike);
        assert_eq!(g.board()[5].warriors[0], 0);
        let v = g.vagabond(2);
        assert_eq!(v.item_count(Item::Crossbow, EXHAUSTED), 1);
        assert_eq!(v.relationships[0], Relationship::Hostile);
        assert_eq!(v.relationships[1], Relationship::Track(0));
        // Law 9.2.9.IIIa: l'Infamia vale solo in battaglia
        assert_eq!(g.vp(2), vp);
    }

    #[test]
    fn strike_takes_another_piece_only_without_warriors() {
        // Law 9.5.6: in 3 un posatoio dell'Eyrie senza guerrieri, un guerriero della Marquise (dal setup)
        let mut g = set_up(Character::Ranger);
        place_buildings(&mut g, 3, 1, BuildingKind::Roost, 1);
        let mut g = daylight(g, 3);
        let vp = g.vp(2);
        press(&mut g, Button::Strike);
        assert_eq!(
            g.pending(),
            &Pending::Decision {
                player: 2,
                question: Question::Player(vec![0, 1])
            }
        );
        g.apply(Action::Player(1)).unwrap();
        // Law 3.2.1: un punto per l'edificio; nessun guerriero tolto, nessuna Ostilità
        assert!(g.board()[3].buildings.is_empty());
        assert_eq!(g.vp(2), vp + 1);
        assert_eq!(g.vagabond(2).relationships[1], Relationship::Track(0));
        assert_eq!(g.board()[3].warriors[0], 1);
    }

    #[test]
    fn strike_asks_which_piece_when_there_are_several_kinds() {
        // senza guerrieri della Marquise in 3: segheria o legno
        let mut g = set_up(Character::Ranger);
        g.board[3].warriors[0] = 0;
        place_buildings(&mut g, 3, 0, BuildingKind::Sawmill, 1);
        g.board[3].tokens.push(Token {
            owner: 0,
            kind: TokenKind::Wood,
        });
        let mut g = daylight(g, 3);
        press(&mut g, Button::Strike);
        assert_eq!(
            g.pending(),
            &Pending::Decision {
                player: 2,
                question: Question::Piece(vec![
                    Piece::Building(BuildingKind::Sawmill),
                    Piece::Token(TokenKind::Wood)
                ])
            }
        );
        g.apply(Action::Piece(Piece::Token(TokenKind::Wood)))
            .unwrap();
        assert!(g.board()[3].tokens.is_empty());
        assert_eq!(g.board()[3].buildings.len(), 1);
        // nella foresta non si colpisce
        let g = daylight(set_up(Character::Ranger), MAX_CLEARINGS + 3);
        assert!(!buttons(&g).contains(&Button::Strike));
    }

    /// Un Aiuto alla Marquise in 5 (volpe) con la carta `kind`: esaurisce il primo oggetto
    /// offerto e non prende oggetti.
    fn aid(g: &mut GameState, kind: &str) {
        let id = give(g, 2, kind);
        press(g, Button::Aid);
        loop {
            match g.pending() {
                Pending::Decision {
                    player: 2,
                    question: Question::Card { .. },
                } => g.apply(Action::Card(id)).unwrap(),
                Pending::Decision {
                    player: 2,
                    question: Question::Item(items),
                } => g.apply(Action::Item(items[0].0, items[0].1)).unwrap(),
                Pending::Decision {
                    player: 2,
                    question: Question::OptionalItem(_),
                } => g.apply(Action::Pass).unwrap(),
                _ => break,
            }
            if matches!(
                g.pending(),
                Pending::Decision {
                    question: Question::Buttons(_),
                    ..
                }
            ) {
                break;
            }
        }
    }

    #[test]
    fn aid_gives_a_card_takes_an_item_and_improves_the_relationship() {
        // Law 9.5.4 (Autunno: 5 è volpe, c'è un guerriero della Marquise)
        let mut g = set_up(Character::Thief);
        clear_hand(&mut g, 2);
        let fox = give(&mut g, 2, "fox_anvil");
        give(&mut g, 2, "bunny_cobbler");
        g.players[0].items = vec![Item::Hammer, Item::Sword];
        let mut g = daylight(g, 5);
        let vp = g.vp(2);
        press(&mut g, Button::Aid);
        // una sola fazione e una sola carta del seme: si sceglie l'oggetto da esaurire
        assert_eq!(
            g.pending(),
            &Pending::Decision {
                player: 2,
                question: Question::Item(vec![
                    (Item::Boot, READY),
                    (Item::Sword, READY),
                    (Item::Teapot, READY),
                    (Item::Torch, READY),
                ])
            }
        );
        g.apply(Action::Item(Item::Torch, READY)).unwrap();
        assert_eq!(g.hand(0).last(), Some(&fox));
        assert!(!g.hand(2).contains(&fox));
        // Law 9.2.9.I: dall'Indifferente al primo spazio con un Aiuto, +1
        assert_eq!(g.vagabond(2).relationships[0], Relationship::Track(1));
        assert_eq!(g.vp(2), vp + 1);
        // poi, se vuole, un oggetto fabbricato della Marquise
        assert_eq!(
            g.pending(),
            &Pending::Decision {
                player: 2,
                question: Question::OptionalItem(vec![(Item::Hammer, READY), (Item::Sword, READY)])
            }
        );
        g.apply(Action::Item(Item::Hammer, READY)).unwrap();
        assert_eq!(g.vagabond(2).item_count(Item::Hammer, READY), 1);
        assert_eq!(g.items(0), &[Item::Sword]);
        assert_eq!(g.vagabond(2).item_count(Item::Torch, EXHAUSTED), 1);
        // senza carte del seme non si aiuta più
        assert!(!buttons(&g).contains(&Button::Aid));
    }

    #[test]
    fn aids_needed_grow_along_the_track_and_allies_score_two() {
        // plancia del Vagabondo: 1, 2, 3 Aiuti nello stesso turno per +1, +2, +2
        let mut g = set_up(Character::Thief);
        g.vagabond_mut(2).relationships[0] = Relationship::Track(1);
        let mut g = daylight(g, 5);
        let vp = g.vp(2);
        aid(&mut g, "fox_anvil");
        assert_eq!(g.vagabond(2).relationships[0], Relationship::Track(1));
        // il conto riparte a ogni turno
        g.turn_state = crate::state::TurnState::default();
        aid(&mut g, "fox_travelgear");
        assert_eq!(g.vagabond(2).relationships[0], Relationship::Track(1));
        aid(&mut g, "fox_foxfolksteel");
        assert_eq!(g.vagabond(2).relationships[0], Relationship::Track(2));
        assert_eq!(g.vp(2), vp + 2);
        // Law 9.2.9.IIa: con un Alleato, due punti per ogni Aiuto
        g.vagabond_mut(2).relationships[0] = Relationship::Track(ALLIED);
        aid(&mut g, "fox_roottea");
        assert_eq!(g.vp(2), vp + 4);
    }

    #[test]
    fn a_hostile_faction_can_be_aided_but_not_befriended() {
        // Law 9.2.9.IIIc: l'Aiuto a una fazione Ostile serve solo a prendere oggetti
        let mut g = set_up(Character::Thief);
        g.vagabond_mut(2).relationships[0] = Relationship::Hostile;
        let mut g = daylight(g, 5);
        let vp = g.vp(2);
        aid(&mut g, "fox_anvil");
        assert_eq!(g.vagabond(2).relationships[0], Relationship::Hostile);
        assert_eq!(g.vp(2), vp);
    }

    #[test]
    fn quest_exhausts_its_items_and_scores_per_completed_quest_of_the_suit() {
        // Law 9.5.5 (Autunno: 5 è volpe). Scoperte 0 (T, M), 1 (T, X), 2 (F, T): il Ladro non ha X
        let mut g = set_up(Character::Thief);
        g.vagabond_mut(2).completed = vec![3, 10];
        let mut g = daylight(g, 5);
        let vp = g.vp(2);
        press(&mut g, Button::Quest);
        assert_eq!(
            g.pending(),
            &Pending::Decision {
                player: 2,
                question: Question::Quest(vec![0, 2])
            }
        );
        g.apply(Action::Quest(0)).unwrap();
        let v = g.vagabond(2);
        assert_eq!(v.item_count(Item::Teapot, EXHAUSTED), 1);
        assert_eq!(v.item_count(Item::Boot, EXHAUSTED), 1);
        assert_eq!(v.completed, vec![3, 10, 0]);
        // un punto per missione volpe completata (3 e questa), non per quella coniglio (10)
        assert_eq!(
            g.pending(),
            &Pending::Decision {
                player: 2,
                question: Question::Buttons(vec![Button::QuestScore, Button::QuestDraw])
            }
        );
        g.apply(Action::Button(0)).unwrap();
        assert_eq!(g.vp(2), vp + 2);
        // la prima del mazzo prende il posto di quella completata
        assert_eq!(g.face_up_quests(), &[1, 2, 3]);
        assert_eq!(g.quest_deck.len(), 11);
        // il tè è esaurito: nessuna missione possibile
        assert!(!buttons(&g).contains(&Button::Quest));
    }

    #[test]
    fn quest_can_draw_two_cards_instead() {
        let mut g = daylight(set_up(Character::Thief), 5);
        let hand = g.hand(2).len();
        let vp = g.vp(2);
        press(&mut g, Button::Quest);
        g.apply(Action::Quest(2)).unwrap();
        g.apply(Action::Button(1)).unwrap();
        assert_eq!(g.hand(2).len(), hand + 2);
        assert_eq!(g.vp(2), vp);
        // in una radura coniglio le missioni volpe non si fanno
        let g = daylight(set_up(Character::Thief), 3);
        assert!(!buttons(&g).contains(&Button::Quest));
    }

    #[test]
    fn a_quest_may_need_two_items_of_the_same_kind() {
        // missione 5 (topo, due M): il Ladro ne ha una, il Ronin due (4 è topo)
        let mut g = set_up(Character::Thief);
        g.quests = vec![5, 6, 7];
        let g = daylight(g, 4);
        assert!(!buttons(&g).contains(&Button::Quest));
        let mut g = set_up(Character::Ronin);
        g.quests = vec![5, 6, 7];
        let mut g = daylight(g, 4);
        press(&mut g, Button::Quest);
        assert_eq!(g.vagabond(2).item_count(Item::Boot, EXHAUSTED), 2);
    }

    #[test]
    fn crafting_exhausts_one_hammer_per_icon_of_the_clearing_suit() {
        // Law 9.5.8, 9.2.1 (Autunno: 5 è volpe). Incudine: una volpe, un martello, 2 punti
        let mut g = set_up(Character::Tinker);
        clear_hand(&mut g, 2);
        let anvil = give(&mut g, 2, "fox_anvil");
        give(&mut g, 2, "fox_foxfolksteel");
        give(&mut g, 2, "fox_travelgear");
        let mut g = daylight(g, 5);
        let vp = g.vp(2);
        press(&mut g, Button::Craft);
        // Acciaio volpino vuole due martelli, Equipaggiamento una radura coniglio
        assert_eq!(
            g.pending(),
            &Pending::Decision {
                player: 2,
                question: Question::Card {
                    cards: vec![anvil],
                    optional: false
                }
            }
        );
        g.apply(Action::Card(anvil)).unwrap();
        let v = g.vagabond(2);
        assert_eq!(v.item_count(Item::Hammer, EXHAUSTED), 1);
        // l'oggetto fabbricato va subito nella Satchel, scoperto (niente Crafted Items box)
        assert_eq!(v.item_count(Item::Hammer, READY), 1);
        assert!(g.items(2).is_empty());
        assert_eq!(g.item_supply()[Item::Hammer as usize], 0);
        assert_eq!(g.vp(2), vp + 2);
        // senza il limite di una volta per turno (4.1.1): con due martelli scoperti si fabbrica
        // ancora
        set(&mut g, Item::Hammer, READY, 2);
        g.refresh();
        assert!(buttons(&g).contains(&Button::Craft));
        press(&mut g, Button::Craft);
        g.apply(Action::Card(crate::testutil::card(&g, "fox_foxfolksteel")))
            .unwrap();
        assert_eq!(g.vagabond(2).item_count(Item::Sword, READY), 1);
    }

    #[test]
    fn crafting_needs_a_clearing() {
        // Law 4.1.1: il seme del pezzo di crafting è quello della sua radura; nella foresta
        // la pedina non ne ha, nemmeno per i costi di seme qualsiasi
        let mut g = set_up(Character::Tinker);
        clear_hand(&mut g, 2);
        give(&mut g, 2, "bird_royalclaim");
        set(&mut g, Item::Hammer, READY, 4);
        let g = daylight(g, MAX_CLEARINGS + 3);
        assert!(!buttons(&g).contains(&Button::Craft));
        let mut g = set_up(Character::Tinker);
        clear_hand(&mut g, 2);
        let claim = give(&mut g, 2, "bird_royalclaim");
        set(&mut g, Item::Hammer, READY, 4);
        let mut g = daylight(g, 3);
        press(&mut g, Button::Craft);
        g.apply(Action::Card(claim)).unwrap();
        assert_eq!(g.vagabond(2).item_count(Item::Hammer, EXHAUSTED), 4);
    }

    /// Battaglia del Vagabondo contro la Marquise in 3 (coniglio), fino ai dadi.
    fn vagabond_attacks_in_3(g: &mut GameState) {
        press(g, Button::Battle);
        g.apply(Action::Clearing(3)).unwrap();
        g.apply(Action::Player(0)).unwrap();
    }

    #[test]
    fn the_vagabond_attacks_with_undamaged_swords_and_turns_the_defender_hostile() {
        // Law 9.5.2, 9.2.6: colpi tirati al massimo le S integre, scoperte o no
        let mut g = set_up(Character::Arbiter);
        clear_hand(&mut g, 0);
        g.board[3].warriors[0] = 3;
        set(&mut g, Item::Sword, DAMAGED, 1);
        let mut g = daylight(g, 3);
        let vp = g.vp(2);
        vagabond_attacks_in_3(&mut g);
        assert_eq!(g.vagabond(2).item_count(Item::Sword, EXHAUSTED), 1);
        assert_eq!(g.pending(), &Pending::Chance(Chance::BattleDice));
        g.resolve_chance(ChanceOutcome::Dice([3, 1])).unwrap();
        assert_eq!(g.board()[3].warriors[0], 1);
        // Law 9.2.7: ogni colpo danneggia un oggetto integro, a scelta del Vagabondo
        assert_eq!(
            g.pending(),
            &Pending::Decision {
                player: 2,
                question: Question::Item(vec![
                    (Item::Boot, READY),
                    (Item::Sword, READY),
                    (Item::Sword, EXHAUSTED),
                    (Item::Torch, READY),
                ])
            }
        );
        g.apply(Action::Item(Item::Torch, READY)).unwrap();
        assert_eq!(g.vagabond(2).item_count(Item::Torch, DAMAGED), 1);
        // Law 9.2.9.III–IIIa: la Marquise diventa Ostile; il secondo guerriero vale l'Infamia
        assert_eq!(g.vagabond(2).relationships[0], Relationship::Hostile);
        assert_eq!(g.vp(2), vp + 1);
    }

    #[test]
    fn infamy_adds_a_point_for_each_hostile_building() {
        // Law 9.2.9.IIIa: segheria di una Marquise già Ostile, senza guerrieri (Indifesa, 4.3.5.II)
        let mut g = set_up(Character::Arbiter);
        clear_hand(&mut g, 0);
        g.vagabond_mut(2).relationships[0] = Relationship::Hostile;
        g.board[3].warriors[0] = 0;
        place_buildings(&mut g, 3, 0, BuildingKind::Sawmill, 1);
        let mut g = daylight(g, 3);
        let vp = g.vp(2);
        vagabond_attacks_in_3(&mut g);
        g.resolve_chance(ChanceOutcome::Dice([1, 0])).unwrap();
        assert!(g.board()[3].buildings.is_empty());
        // un punto per l'edificio (3.2.1) e uno di Infamia
        assert_eq!(g.vp(2), vp + 2);
    }

    #[test]
    fn an_ambushed_vagabond_keeps_battling() {
        // Law 4.3.1.II: la battaglia finisce solo se non restano guerrieri né pedine
        let mut g = set_up(Character::Arbiter);
        clear_hand(&mut g, 0);
        clear_hand(&mut g, 2);
        let ambush = give(&mut g, 0, "bunny_ambush");
        let mut g = daylight(g, 3);
        vagabond_attacks_in_3(&mut g);
        g.apply(Action::Card(ambush)).unwrap();
        // due colpi: due oggetti danneggiati
        g.apply(Action::Item(Item::Boot, READY)).unwrap();
        g.apply(Action::Item(Item::Torch, READY)).unwrap();
        assert_eq!(g.pending(), &Pending::Chance(Chance::BattleDice));
    }

    #[test]
    fn the_vagabond_defends_with_his_swords() {
        // Law 4.3: la pedina è un pezzo nemico nella radura; colpi tirati al massimo le S integre
        let mut g = set_up(Character::Thief);
        clear_hand(&mut g, 0);
        clear_hand(&mut g, 2);
        g.vagabond_mut(2).pawn = Some(3);
        g.board[3].warriors[0] = 2;
        g.current = 0;
        let vp = g.vp(2);
        g.start(Step::BattleClearing { attacker: 0 });
        g.apply(Action::Clearing(3)).unwrap();
        assert_eq!(
            g.pending(),
            &Pending::Decision {
                player: 0,
                question: Question::Player(vec![2])
            }
        );
        g.apply(Action::Player(2)).unwrap();
        g.resolve_chance(ChanceOutcome::Dice([2, 2])).unwrap();
        assert_eq!(g.board()[3].warriors[0], 1);
        g.apply(Action::Item(Item::Boot, READY)).unwrap();
        g.apply(Action::Item(Item::Sword, READY)).unwrap();
        let v = g.vagabond(2);
        assert_eq!(v.item_count(Item::Boot, DAMAGED), 1);
        assert_eq!(v.item_count(Item::Sword, DAMAGED), 1);
        // Ostile anche in difesa, ma l'Infamia vale solo nel proprio turno
        assert_eq!(v.relationships[0], Relationship::Hostile);
        assert_eq!(g.vp(2), vp);
    }

    #[test]
    fn a_vagabond_without_undamaged_swords_is_defenseless() {
        // Law 9.2.5: colpo in più all'attaccante; 9.2.7: oltre gli oggetti integri i colpi si
        // ignorano (qui solo il tè)
        let mut g = set_up(Character::Thief);
        clear_hand(&mut g, 0);
        clear_hand(&mut g, 2);
        for item in [Item::Boot, Item::Torch, Item::Sword] {
            set(&mut g, item, READY, 0);
            set(&mut g, item, DAMAGED, 1);
        }
        g.vagabond_mut(2).pawn = Some(3);
        g.board[3].warriors[0] = 1;
        g.current = 0;
        g.start(Step::BattleClearing { attacker: 0 });
        g.apply(Action::Clearing(3)).unwrap();
        g.apply(Action::Player(2)).unwrap();
        g.resolve_chance(ChanceOutcome::Dice([1, 1])).unwrap();
        let v = g.vagabond(2);
        assert_eq!(v.item_count(Item::Teapot, DAMAGED), 1);
        assert_eq!(g.board()[3].warriors[0], 1);
        assert_eq!(v.relationships[0], Relationship::Track(0));
        assert!(!matches!(
            g.pending(),
            Pending::Decision {
                question: Question::Item(_),
                ..
            }
        ));
    }

    /// Marquise, Eyrie, Alleanza (setup senza domande) e Ladro (giocatore 3) nella foresta 3.
    fn with_the_alliance() -> GameState {
        let mut g = with_factions(vec![
            Faction::Marquise,
            Faction::Eyrie,
            Faction::Alliance,
            Faction::Vagabond,
        ]);
        for c in [11, 11, 5, 4] {
            g.apply(Action::Clearing(c)).unwrap();
        }
        g.apply(Action::Leader(Leader::Despot)).unwrap();
        g.apply(Action::Character(Character::Thief)).unwrap();
        g.apply(Action::Clearing(MAX_CLEARINGS + 3)).unwrap();
        g.resolve_chance(ChanceOutcome::Permutation((0..quests().len()).collect()))
            .unwrap();
        g.resolve_chance(ChanceOutcome::Permutation(vec![3, 2, 1, 0]))
            .unwrap();
        g
    }

    /// Il Ladro (giocatore 3) danneggia tre dei suoi quattro oggetti.
    fn damages_three_items(g: &mut GameState) {
        assert_eq!(
            g.pending(),
            &Pending::Decision {
                player: 3,
                question: Question::Item(vec![
                    (Item::Boot, READY),
                    (Item::Sword, READY),
                    (Item::Teapot, READY),
                    (Item::Torch, READY),
                ])
            }
        );
        for item in [Item::Boot, Item::Sword, Item::Torch] {
            g.apply(Action::Item(item, READY)).unwrap();
        }
        assert_eq!(g.vagabond(3).item_count(Item::Teapot, READY), 1);
    }

    #[test]
    fn a_favor_in_the_vagabond_clearing_damages_three_items() {
        // Law 9.2.3 con 4.1.2 (Autunno: 3 è coniglio)
        let mut g = with_the_alliance();
        g.vagabond_mut(3).pawn = Some(3);
        let favor = crate::testutil::card(&g, "bunny_favoroftherabbits");
        assert!(g.favor(0, favor));
        g.refresh();
        damages_three_items(&mut g);
    }

    #[test]
    fn a_favor_spares_the_coalition_partner() {
        // Law G.8 e 9.2.8: il partner di coalizione non è un nemico, il Favore dell'Alleanza
        // non danneggia il Vagabondo nella sua radura (Autunno, coniglio: 1, 3, 8, 11)
        let mut g = with_the_alliance();
        g.vagabond_mut(3).coalition = Some(2);
        g.vagabond_mut(3).pawn = Some(3);
        for c in [1, 3, 8, 11] {
            g.board[c].warriors = [0; 5];
            g.board[c].buildings.clear();
            g.board[c].tokens.clear();
        }
        let favor = crate::testutil::card(&g, "bunny_favoroftherabbits");
        assert!(g.favor(2, favor));
        g.refresh();
        assert!(!matches!(
            g.pending(),
            Pending::Decision {
                player: 3,
                question: Question::Item(_)
            }
        ));
        assert_eq!(g.vagabond(3).item_count(Item::Boot, READY), 1);
    }

    #[test]
    fn a_favor_damages_the_vagabond_after_emptying_every_clearing() {
        // Law 1.5.4: prima si tolgono i pezzi, poi gli effetti; come nel gioco, il danno al
        // Vagabondo (9.2.3) arriva a fine Favore anche se la sua radura si svuota per prima
        // (Autunno, coniglio: 1, 3, 8, 11)
        let mut g = with_the_alliance();
        g.vagabond_mut(3).pawn = Some(3);
        g.board[1].warriors[1] = 2;
        g.board[8].warriors[1] = 2;
        let favor = crate::testutil::card(&g, "bunny_favoroftherabbits");
        assert!(g.favor(0, favor));
        g.refresh();
        g.apply(Action::Clearing(3)).unwrap();
        assert!(matches!(
            g.pending(),
            Pending::Decision {
                player: 0,
                question: Question::Clearing(_)
            }
        ));
        assert_eq!(g.vagabond(3).item_count(Item::Boot, READY), 1);
        while let Pending::Decision {
            player: 0,
            question: Question::Clearing(options),
        } = g.pending()
        {
            let first = options[0];
            g.apply(Action::Clearing(first)).unwrap();
        }
        assert_eq!(g.board()[1].warriors[1], 0);
        assert_eq!(g.board()[8].warriors[1], 0);
        damages_three_items(&mut g);
    }

    #[test]
    fn a_revolt_in_the_vagabond_clearing_damages_three_items() {
        // Law 9.2.3 con 8.4.1.III (Autunno: 4 è topo)
        let mut g = with_the_alliance();
        g.vagabond_mut(3).pawn = Some(4);
        // senza guerrieri della Marquise niente Ospedali da campo prima del danno
        g.board[4].warriors[0] = 0;
        g.revolt(2, 4);
        g.refresh();
        damages_three_items(&mut g);
        // la pedina resta (9.2.2)
        assert_eq!(g.vagabond(3).pawn, Some(4));
    }

    #[test]
    fn a_revolt_asks_field_hospitals_before_damaging_the_vagabond() {
        // Law 1.1.3 e 1.5.4: effetti dopo la rimozione, nell'ordine del gioco: prima gli Ospedali
        // da campo (6.2.3), poi il danno al Vagabondo (9.2.3), qualunque sia il seggio
        let mut g = with_the_alliance();
        g.vagabond_mut(3).pawn = Some(4);
        g.board[4].warriors[0] = 2;
        clear_hand(&mut g, 0);
        let mouse = give(&mut g, 0, "mouse_sword");
        g.revolt(2, 4);
        g.refresh();
        assert_eq!(
            g.pending(),
            &Pending::Decision {
                player: 0,
                question: Question::Card {
                    cards: vec![mouse],
                    optional: true,
                },
            }
        );
        g.apply(Action::Pass).unwrap();
        damages_three_items(&mut g);
    }

    #[test]
    fn a_revolt_spares_the_coalition_partner() {
        // Law 8.4.1.III toglie i pezzi *nemici*; glossario "Enemy": non il partner di coalizione
        // (9.2.8), quindi niente danno da Full Removal (9.2.2.I)
        let mut g = with_the_alliance();
        g.vagabond_mut(3).coalition = Some(2);
        g.vagabond_mut(3).pawn = Some(4);
        g.board[4].warriors[0] = 0;
        g.revolt(2, 4);
        assert!(!g
            .stack
            .iter()
            .any(|s| matches!(s, Step::VagabondDamage { player: 3, .. })));
    }

    #[test]
    fn the_partner_alliance_cannot_revolt_in_the_scorched_clearing() {
        // Law V.6.2: la Terra bruciata lascia la Simpatia del partner, ma la Base non si piazza
        // (Autunno: 4 è topo)
        let mut g = with_the_alliance();
        g.vagabond_mut(3).coalition = Some(2);
        g.board[4].tokens.push(Token {
            owner: 2,
            kind: TokenKind::Sympathy,
        });
        for kind in ["mouse_sword", "mouse_crossbow"] {
            let card = give(&mut g, 2, kind);
            g.players[2].hand.retain(|&c| c != card);
            g.alliance_mut(2).supporters.push(card);
        }
        assert!(g.revolt_options(2).contains(&4));
        g.board[4].scorched = true;
        assert!(!g.revolt_options(2).contains(&4));
    }

    #[test]
    fn the_partner_marquise_places_nothing_in_the_scorched_clearing() {
        // Law V.6.2: la Terra bruciata lascia i pezzi del partner (9.2.8), ma nella radura non si
        // piazza più nulla: né legno, né guerrieri, né edifici (Autunno: 1 è coniglio, 2 spazi)
        use crate::factions::marquise::Placement;
        let mut g = with_the_alliance();
        g.vagabond_mut(3).coalition = Some(0);
        g.board[1] = Default::default();
        g.board[1].warriors[0] = 2;
        g.board[1].tokens.push(Token {
            owner: 0,
            kind: TokenKind::Wood,
        });
        place_buildings(&mut g, 1, 0, BuildingKind::Sawmill, 1);
        let rabbit = give(&mut g, 0, "bunny_roottea");
        assert!(g.build_clearings(0).contains(&1));
        assert!(g.overwork_clearings(0, rabbit).contains(&1));
        place_buildings(&mut g, 1, 0, BuildingKind::Recruiter, 1);
        g.board[1].scorched = true;
        assert!(!g.build_clearings(0).contains(&1));
        assert!(!g.overwork_clearings(0, rabbit).contains(&1));
        for what in [Placement::Wood, Placement::Warrior] {
            assert!(!g
                .placement_options(0, what, &[0; MAX_CLEARINGS])
                .contains(&1));
            g.start_placement(0, what);
        }
        let c = &g.board()[1];
        assert_eq!((c.tokens.len(), c.warriors[0]), (1, 2));
    }

    #[test]
    fn no_field_hospitals_to_a_scorched_keep() {
        // Law 6.2.3 e V.6.2: i guerrieri non si piazzano nel Mastio bruciato del partner
        // (Autunno: Mastio in 11, 0 è volpe)
        let mut g = with_the_alliance();
        g.vagabond_mut(3).coalition = Some(0);
        clear_hand(&mut g, 0);
        let fox = give(&mut g, 0, "fox_anvil");
        let hospital = Step::FieldHospital {
            player: 0,
            clearing: 0,
            warriors: 1,
        };
        let asked = Pending::Decision {
            player: 0,
            question: Question::Card {
                cards: vec![fox],
                optional: true,
            },
        };
        let mut open = g.clone();
        open.start(hospital);
        assert_eq!(open.pending(), &asked);
        g.board[11].scorched = true;
        g.start(hospital);
        assert_ne!(g.pending(), &asked);
    }

    #[test]
    fn allied_warriors_may_follow_a_move_if_their_faction_could_move() {
        // Law 9.2.9.IIb (Autunno: in 5 e 4 edificio e guerriero della Marquise, che governa)
        let mut g = set_up(Character::Thief);
        g.vagabond_mut(2).relationships[0] = Relationship::Track(ALLIED);
        g.board[5].warriors[0] = 3;
        let mut g = daylight(g, 5);
        press(&mut g, Button::Move);
        g.apply(Action::Clearing(4)).unwrap();
        // un'unica fazione Alleata: quanti guerrieri (anche nessuno)
        assert_eq!(
            g.pending(),
            &Pending::Decision {
                player: 2,
                question: Question::Number { min: 0, max: 3 }
            }
        );
        g.apply(Action::Number(2)).unwrap();
        assert_eq!(g.board()[5].warriors[0], 1);
        assert_eq!(g.board()[4].warriors[0], 3);
        // l'Eyrie Alleata non governa né 4 né 5 (la Marquise sì): i suoi guerrieri non seguono
        // (4.2.1, il movimento forzato è come scelto dalla fazione)
        g.vagabond_mut(2).relationships[0] = Relationship::Track(0);
        g.vagabond_mut(2).relationships[1] = Relationship::Track(ALLIED);
        g.board[4].warriors[1] = 1;
        set(&mut g, Item::Boot, READY, 1);
        g.refresh();
        press(&mut g, Button::Move);
        g.apply(Action::Clearing(5)).unwrap();
        assert!(buttons(&g).contains(&Button::EndDaylight));
        assert_eq!(g.board()[4].warriors[1], 1);
    }

    #[test]
    fn allied_warriors_may_follow_a_slip_into_a_clearing_only() {
        let mut g = set_up(Character::Thief);
        g.vagabond_mut(2).relationships[0] = Relationship::Track(ALLIED);
        g.vagabond_mut(2).pawn = Some(5);
        g.current = 2;
        g.start(Step::VagabondSlip { player: 2 });
        g.apply(Action::Clearing(4)).unwrap();
        assert_eq!(
            g.pending(),
            &Pending::Decision {
                player: 2,
                question: Question::Number { min: 0, max: 1 }
            }
        );
        g.apply(Action::Number(1)).unwrap();
        assert_eq!(g.board()[4].warriors[0], 2);
        // verso una foresta no
        g.start(Step::VagabondSlip { player: 2 });
        g.apply(Action::Clearing(MAX_CLEARINGS + 1)).unwrap();
        assert!(!matches!(
            g.pending(),
            Pending::Decision {
                question: Question::Number { .. },
                ..
            }
        ));
    }

    /// Il Ladro attacca l'Eyrie in 3 con la Marquise Alleata (3 guerrieri dell'Eyrie, 2 suoi).
    fn attack_with_the_marquise() -> GameState {
        let mut g = set_up(Character::Thief);
        clear_hand(&mut g, 0);
        clear_hand(&mut g, 1);
        g.vagabond_mut(2).relationships[0] = Relationship::Track(ALLIED);
        g.board[3].warriors[0] = 2;
        g.board[3].warriors[1] = 3;
        let mut g = daylight(g, 3);
        press(&mut g, Button::Battle);
        g.apply(Action::Clearing(3)).unwrap();
        g.apply(Action::Player(1)).unwrap();
        // Law 9.2.9.IIc: all'inizio della battaglia, i guerrieri di un Alleato come propri
        assert_eq!(
            g.pending(),
            &Pending::Decision {
                player: 2,
                question: Question::OptionalPlayer(vec![0])
            }
        );
        g.apply(Action::Player(0)).unwrap();
        g
    }

    #[test]
    fn allied_warriors_add_hits_and_may_take_them() {
        let mut g = attack_with_the_marquise();
        let vp = g.vp(2);
        g.resolve_chance(ChanceOutcome::Dice([3, 2])).unwrap();
        // colpi massimi: 2 guerrieri Alleati + 1 S integra
        assert_eq!(g.board()[3].warriors[1], 0);
        // Law 9.2.9.IId: i colpi subiti possono togliere guerrieri Alleati
        assert_eq!(
            g.pending(),
            &Pending::Decision {
                player: 2,
                question: Question::Number { min: 0, max: 2 }
            }
        );
        g.apply(Action::Number(1)).unwrap();
        g.apply(Action::Item(Item::Torch, READY)).unwrap();
        assert_eq!(g.board()[3].warriors[0], 1);
        assert_eq!(g.vagabond(2).item_count(Item::Torch, DAMAGED), 1);
        // tanti guerrieri Alleati quanti oggetti: l'Alleanza resta
        assert_eq!(g.vagabond(2).relationships[0], Relationship::Track(ALLIED));
        // Ostilità con l'Eyrie e Infamia per i due guerrieri dopo il primo
        assert_eq!(g.vagabond(2).relationships[1], Relationship::Hostile);
        assert_eq!(g.vp(2), vp + 2);
    }

    #[test]
    fn an_ally_losing_more_warriors_than_items_becomes_hostile() {
        let mut g = attack_with_the_marquise();
        g.resolve_chance(ChanceOutcome::Dice([3, 2])).unwrap();
        g.apply(Action::Number(2)).unwrap();
        assert_eq!(g.board()[3].warriors[0], 0);
        // a fine battaglia (9.2.9.IId)
        assert_eq!(g.vagabond(2).relationships[0], Relationship::Hostile);
    }

    #[test]
    fn an_ally_cannot_fight_against_itself() {
        // Law 9.2.9.IIc: attaccando la Marquise Alleata, niente guerrieri Alleati
        let mut g = set_up(Character::Thief);
        clear_hand(&mut g, 0);
        g.vagabond_mut(2).relationships[0] = Relationship::Track(ALLIED);
        let mut g = daylight(g, 3);
        press(&mut g, Button::Battle);
        g.apply(Action::Clearing(3)).unwrap();
        g.apply(Action::Player(0)).unwrap();
        assert_eq!(g.pending(), &Pending::Chance(Chance::BattleDice));
    }

    #[test]
    fn a_coalition_with_the_lowest_player_shares_its_victory() {
        // Law 9.2.8 (con 3.3.1: almeno 10 punti), 9.2.9.IIId
        let mut g = with_the_alliance();
        for (p, vp) in [(0, 5), (1, 2), (2, 2), (3, 10)] {
            g.players[p].vp = vp;
        }
        g.vagabond_mut(3).relationships[1] = Relationship::Hostile;
        let dom = give(&mut g, 3, "fox_dominance");
        g.vagabond_mut(3).pawn = Some(MAX_CLEARINGS + 3);
        g.current = 3;
        g.start(Step::Daylight);
        let Pending::Decision {
            player: 3,
            question: Question::Buttons(b),
        } = g.pending()
        else {
            panic!("non è il menu del Giorno del Vagabondo");
        };
        let i = b
            .iter()
            .position(|&b| b == Button::ActivateDominance)
            .unwrap();
        g.apply(Action::Button(i)).unwrap();
        g.apply(Action::Card(dom)).unwrap();
        // parità per il minimo: sceglie il Vagabondo
        assert_eq!(
            g.pending(),
            &Pending::Decision {
                player: 3,
                question: Question::Player(vec![1, 2])
            }
        );
        g.apply(Action::Player(1)).unwrap();
        assert_eq!(g.vagabond(3).coalition, Some(1));
        assert_eq!(g.vagabond(3).relationships[1], Relationship::Track(0));
        // il Vagabondo non segna più punti
        g.score(3, 1);
        assert_eq!(g.vp(3), 10);
        g.players[1].vp = 30;
        g.refresh();
        assert_eq!(
            g.pending(),
            &Pending::GameOver {
                winners: vec![1, 3]
            }
        );
    }

    #[test]
    fn coalition_excludes_players_with_active_dominance() {
        // Law 3.3.1 + Law 9.2.8: chi ha un Dominio attivo ha tolto il segnalino dal tracciato dei
        // punti e non conta come giocatore con meno punti né può essere scelto per una coalizione
        let mut g = with_the_alliance();
        // 0=Marquise (Dominio attivo, vp congelati più bassi), 1=Eyrie (26), 2=Alliance (23), 3=Vagabond (23)
        let bunny_dom = give(&mut g, 0, "bunny_dominance");
        g.players[0].hand.retain(|&c| c != bunny_dom);
        g.players[0].dominance = Some(bunny_dom);
        for (p, vp) in [(0, 21), (1, 26), (2, 23), (3, 23)] {
            g.players[p].vp = vp;
        }
        g.vagabond_mut(3).relationships[2] = Relationship::Hostile;
        assert_eq!(g.coalition_partners(3), vec![2]);

        let fox_dom = give(&mut g, 3, "fox_dominance");
        g.vagabond_mut(3).pawn = Some(MAX_CLEARINGS + 3);
        g.current = 3;
        g.start(Step::Daylight);
        let Pending::Decision {
            player: 3,
            question: Question::Buttons(b),
        } = g.pending()
        else {
            panic!("non è il menu del Giorno del Vagabondo");
        };
        let i = b
            .iter()
            .position(|&b| b == Button::ActivateDominance)
            .expect("ActivateDominance deve essere disponibile");
        g.apply(Action::Button(i)).unwrap();
        g.apply(Action::Card(fox_dom)).unwrap();
        // Un solo partner valido (Alliance, posto 2): Marquise con Dominio attivo è esclusa
        assert_eq!(
            g.pending(),
            &Pending::Decision {
                player: 3,
                question: Question::Player(vec![2])
            }
        );
        g.apply(Action::Player(2)).unwrap();
        assert_eq!(g.vagabond(3).coalition, Some(2));
        assert_eq!(g.vagabond(3).relationships[2], Relationship::Track(0));

        // Se tutti gli altri giocatori hanno attivato un Dominio, nessuno è sul tracciato
        let mut g2 = with_the_alliance();
        for (p, kind) in [
            (0, "bunny_dominance"),
            (1, "fox_dominance"),
            (2, "mouse_dominance"),
        ] {
            let d = give(&mut g2, p, kind);
            g2.players[p].hand.retain(|&c| c != d);
            g2.players[p].dominance = Some(d);
        }
        g2.players[3].vp = 15;
        give(&mut g2, 3, "bird_dominance");
        assert!(g2.coalition_partners(3).is_empty());
        assert!(!g2.dominance_buttons(3).contains(&Button::ActivateDominance));
    }

    #[test]
    fn coalition_partners_are_not_enemies_in_battle_or_strike() {
        // Glossario "Enemy": ogni altro giocatore con cui non sei in coalizione (Law 9.2.8);
        // si combatte solo un nemico (Law 4.3) e si colpisce solo un nemico (Law 9.5.6)
        let mut g = with_the_alliance();
        let c = 5;
        g.board[c].warriors.iter_mut().for_each(|w| *w = 0);
        g.board[c].buildings.clear();
        g.board[c].tokens.clear();
        g.board[c].warriors[1] = 2;
        g.vagabond_mut(3).pawn = Some(c);
        assert_eq!(g.battle_defenders(1, c), vec![3]);
        assert_eq!(g.battle_defenders(3, c), vec![1]);
        assert_eq!(g.strike_targets(3), vec![1]);
        g.form_coalition(3, 1);
        assert!(g.battle_defenders(1, c).is_empty());
        assert!(g.battle_defenders(3, c).is_empty());
        assert!(g.strike_targets(3).is_empty());
    }

    #[test]
    fn the_vagabond_pawn_lets_him_remove_a_closed_path() {
        // Law M.4.3: servono pezzi di fazione in una delle due radure; la pedina è un pezzo di
        // fazione (glossario G.10). Sentiero chiuso [5, 6] aggiunto a mano (l'Autunno non ne ha)
        let mut g = with_the_alliance();
        Arc::make_mut(&mut g.map).closed_paths.push([5, 6]);
        for c in [5, 6] {
            g.board[c].warriors[3] = 0;
        }
        give(&mut g, 3, "fox_anvil");
        g.vagabond_mut(3).pawn = Some(5);
        assert_eq!(g.closed_path_ends(3, None), vec![5, 6]);
        g.current = 3;
        g.start(Step::Daylight);
        let Pending::Decision {
            player: 3,
            question: Question::Buttons(b),
        } = g.pending()
        else {
            panic!("non è il menu del Giorno del Vagabondo");
        };
        assert!(b.contains(&Button::OpenPath));
    }

    /// Una carta del mazzo del seme dato (non Dominio), spostata negli scarti.
    fn discard_one(g: &mut GameState, suit: crate::map::Suit) -> crate::cards::CardId {
        let i = g
            .deck
            .iter()
            .position(|&c| {
                let info = &g.cards.cards[usize::from(c)];
                info.suit == suit && !info.dominance
            })
            .unwrap();
        let card = g.deck.remove(i);
        g.discard.push(card);
        card
    }

    #[test]
    fn the_thief_steals_a_random_card_without_giving_points() {
        // Law V.1.2 (Autunno: in 5 guerriero ed edificio della Marquise)
        let mut g = daylight(set_up(Character::Thief), 5);
        let cards = g.players[0].hand.len();
        let vp = g.vp(0);
        press(&mut g, Button::Special);
        assert_eq!(g.pending(), &Pending::Chance(Chance::RandomCard { cards }));
        let stolen = g.players[0].hand[0];
        g.resolve_chance(ChanceOutcome::Index(0)).unwrap();
        assert!(g.players[2].hand.contains(&stolen));
        assert_eq!(g.players[0].hand.len(), cards - 1);
        assert_eq!(g.vp(0), vp);
        assert_eq!(g.vagabond(2).item_count(Item::Torch, EXHAUSTED), 1);
    }

    #[test]
    fn the_tinker_takes_a_matching_card_from_the_discard() {
        // Law V.2.2 (Autunno: 5 è volpe; l'uccello si prende sempre)
        use crate::map::Suit;
        let mut g = set_up(Character::Tinker);
        assert_eq!(g.map().clearings[5].suit, Some(Suit::Fox));
        discard_one(&mut g, Suit::Rabbit);
        let fox = discard_one(&mut g, Suit::Fox);
        let bird = discard_one(&mut g, Suit::Bird);
        let mut g = daylight(g, 5);
        press(&mut g, Button::Special);
        assert_eq!(
            g.pending(),
            &Pending::Decision {
                player: 2,
                question: Question::Card {
                    cards: vec![fox, bird],
                    optional: false
                }
            }
        );
        g.apply(Action::Card(fox)).unwrap();
        assert!(g.players[2].hand.contains(&fox));
        assert!(!g.discard.contains(&fox));
        assert_eq!(g.vagabond(2).item_count(Item::Torch, EXHAUSTED), 1);
    }

    #[test]
    fn the_ranger_hideout_repairs_three_items_and_ends_daylight() {
        // Law V.3.2
        let mut g = set_up(Character::Ranger);
        let v = g.vagabond_mut(2);
        for item in [Item::Boot, Item::Crossbow, Item::Sword] {
            v.damage(item, READY);
        }
        let mut g = daylight(g, 5);
        let days = |g: &GameState| g.stack.iter().filter(|s| **s == Step::Daylight).count();
        let before = days(&g);
        press(&mut g, Button::Special);
        for _ in 0..2 {
            g.apply(g.legal_actions()[0]).unwrap();
        }
        let v = g.vagabond(2);
        assert!(v.damaged_slots().is_empty());
        assert_eq!(v.item_count(Item::Torch, EXHAUSTED), 1);
        // il Giorno è finito: non si torna al suo menu
        assert_eq!(days(&g), before - 1);
    }

    #[test]
    fn the_hideout_needs_a_damaged_item() {
        let mut g = daylight(set_up(Character::Ranger), 5);
        assert!(!buttons(&g).contains(&Button::Special));
        g.vagabond_mut(2).damage(Item::Boot, READY);
        g.refresh();
        assert!(buttons(&g).contains(&Button::Special));
    }

    #[test]
    fn the_vagabond_is_in_the_observation() {
        // pedina nella riga del nodo; oggetti, relazioni, missioni e personaggio nel vettore globale
        use crate::encoding::{clearing_feature_names, CLEARING_FEATURES};
        let g = set_up(Character::Thief);
        let names = clearing_feature_names();
        let pawn = |rel: usize| {
            names
                .iter()
                .position(|n| *n == format!("p{rel}:pawn"))
                .unwrap()
        };
        let forest = (MAX_CLEARINGS + 3) * CLEARING_FEATURES;
        assert_eq!(g.observe(2).clearings[forest + pawn(0)], 1.0);
        // per la Marquise il Vagabondo è il giocatore relativo 2
        assert_eq!(g.observe(0).clearings[forest + pawn(2)], 1.0);
        assert_eq!(g.observe(0).clearings[forest + pawn(0)], 0.0);
        let changes = |edit: &dyn Fn(&mut GameState)| {
            let mut h = g.clone();
            edit(&mut h);
            h.observe(0).global != g.observe(0).global
        };
        assert!(changes(&|h| {
            h.vagabond_mut(2).exhaust(Item::Torch);
        }));
        assert!(changes(&|h| h.vagabond_mut(2).damage(Item::Boot, READY)));
        assert!(changes(
            &|h| h.vagabond_mut(2).relationships[0] = Relationship::Hostile
        ));
        assert!(changes(&|h| h.vagabond_mut(2).completed.push(0)));
        assert!(changes(
            &|h| h.vagabond_mut(2).character = Some(Character::Ranger)
        ));
        assert!(changes(&|h| std::mem::swap(
            &mut h.quests[0],
            &mut h.quest_deck[0]
        )));
        assert!(changes(&|h| h.turn_state.aided[0] = 1));
    }

    #[test]
    fn the_harrier_glides_to_any_clearing() {
        // Law V.8.2: solo la pedina, senza adiacenza e senza M
        let mut g = daylight(set_up(Character::Harrier), 3);
        press(&mut g, Button::Special);
        let others: Vec<usize> = (0..g.board().len()).filter(|&c| c != 3).collect();
        assert_eq!(
            g.pending(),
            &Pending::Decision {
                player: 2,
                question: Question::Clearing(others)
            }
        );
        // come nel gioco la F si esaurisce con la scelta della radura (T4.7): a metà azione lo
        // stato non sembra già planato
        assert_eq!(g.vagabond(2).item_count(Item::Torch, EXHAUSTED), 0);
        g.apply(Action::Clearing(10)).unwrap();
        let v = g.vagabond(2);
        assert_eq!(v.pawn, Some(10));
        assert_eq!(v.item_count(Item::Torch, EXHAUSTED), 1);
    }

    #[test]
    fn the_vagrant_instigates_and_scores_the_removed_pieces() {
        // Law V.4.2: i punti per edifici e segnalini vanno al Vagrant, con l'Infamia; li ha tolti
        // lui, quindi il Despota dell'attaccante non segna il punto in più (7.8.4, deciso il
        // 05/12/2026, come il gioco digitale in 80904c14); nessuna nuova Ostilità
        let mut g = set_up(Character::Vagrant);
        clear_hand(&mut g, 0);
        clear_hand(&mut g, 1);
        g.board[3] = Default::default();
        g.board[3].warriors[0] = 1;
        g.board[3].warriors[1] = 2;
        place_buildings(&mut g, 3, 0, BuildingKind::Sawmill, 1);
        g.vagabond_mut(2).relationships[0] = Relationship::Hostile;
        let vp = [g.players[0].vp, g.players[1].vp, g.players[2].vp];
        let mut g = daylight(g, 3);
        press(&mut g, Button::Special);
        assert_eq!(
            g.pending(),
            &Pending::Decision {
                player: 2,
                question: Question::Player(vec![0, 1, 2])
            }
        );
        g.apply(Action::Player(1)).unwrap();
        // il difensore lo sceglie il Vagrant, anche sé stesso
        assert_eq!(
            g.pending(),
            &Pending::Decision {
                player: 2,
                question: Question::Player(vec![0, 2])
            }
        );
        g.apply(Action::Player(0)).unwrap();
        g.resolve_chance(ChanceOutcome::Dice([2, 0])).unwrap();
        assert_eq!(g.board()[3].warriors[0], 0);
        assert!(g.board()[3].buildings.is_empty());
        // segheria + Infamia per segheria e guerriero
        assert_eq!(g.players[2].vp, vp[2] + 3);
        assert_eq!(g.players[1].vp, vp[1]);
        assert_eq!(g.players[0].vp, vp[0]);
        assert_eq!(g.vagabond(2).relationships[1], Relationship::Track(0));
        assert_eq!(g.vagabond(2).item_count(Item::Torch, EXHAUSTED), 1);
    }

    #[test]
    fn instigate_needs_a_battle_in_the_clearing() {
        let mut g = set_up(Character::Vagrant);
        g.board[3] = Default::default();
        let g = daylight(g, 3);
        assert!(!buttons(&g).contains(&Button::Special));
    }

    #[test]
    fn the_scoundrel_scorched_earth_removes_every_enemy_piece() {
        // Law V.6.2: la F resta nella radura; un punto per edificio (3.2.1), Ostili per i
        // guerrieri tolti (9.2.9.III)
        let mut g = set_up(Character::Scoundrel);
        clear_hand(&mut g, 0);
        g.board[3] = Default::default();
        g.board[3].warriors[0] = 2;
        g.board[3].warriors[1] = 1;
        place_buildings(&mut g, 3, 0, BuildingKind::Sawmill, 1);
        let vp = g.players[2].vp;
        let mut g = daylight(g, 3);
        press(&mut g, Button::Special);
        let c = &g.board()[3];
        assert_eq!((c.warriors[0], c.warriors[1]), (0, 0));
        assert!(c.buildings.is_empty() && c.scorched);
        assert_eq!(g.players[2].vp, vp + 1);
        let v = g.vagabond(2);
        assert_eq!(v.relationships[0], Relationship::Hostile);
        assert_eq!(v.relationships[1], Relationship::Hostile);
        assert_eq!(
            v.ready(Item::Torch) + v.item_count(Item::Torch, EXHAUSTED),
            0
        );
        assert_eq!(v.pawn, Some(3));
    }

    #[test]
    fn nothing_enters_the_scorched_clearing() {
        // Law V.6.2: niente si piazza o si muove nella radura; il Vagabondo può uscirne ma non
        // tornarci
        let mut g = set_up(Character::Scoundrel);
        g.board[3].scorched = true;
        g.board[0].warriors[0] = 3;
        assert!(!g.move_destinations(0, 0).contains(&3));
        assert!(!g.can_place(1, 3));
        g.vagabond_mut(2).pawn = Some(3);
        assert!(g.vagabond_moves(2).contains(&0));
        g.vagabond_mut(2).pawn = Some(0);
        assert!(!g.vagabond_moves(2).contains(&3));
        assert!(!g.slip_options(2).contains(&3));
        assert!(!g.glide_targets(2).contains(&3));
    }

    #[test]
    fn scorched_earth_needs_a_clearing() {
        let g = daylight(set_up(Character::Scoundrel), MAX_CLEARINGS + 3);
        assert!(!buttons(&g).contains(&Button::Special));
    }

    #[test]
    fn the_ronin_swift_strike_deals_an_extra_hit_after_the_roll() {
        // Law V.9.2 (in difesa: 2 guerrieri della Marquise, una sola S)
        let mut g = set_up(Character::Ronin);
        clear_hand(&mut g, 0);
        clear_hand(&mut g, 2);
        g.vagabond_mut(2).pawn = Some(3);
        g.board[3].warriors[0] = 2;
        g.current = 0;
        g.start(Step::BattleClearing { attacker: 0 });
        g.apply(Action::Clearing(3)).unwrap();
        g.apply(Action::Player(2)).unwrap();
        g.resolve_chance(ChanceOutcome::Dice([2, 2])).unwrap();
        assert_eq!(
            g.pending(),
            &Pending::Decision {
                player: 2,
                question: Question::OptionalItem(vec![(Item::Sword, READY)])
            }
        );
        g.apply(Action::Item(Item::Sword, READY)).unwrap();
        // un colpo tirato più quello rapido
        assert_eq!(g.board()[3].warriors[0], 0);
    }

    #[test]
    fn the_swift_strike_can_be_declined() {
        let mut g = set_up(Character::Ronin);
        clear_hand(&mut g, 0);
        clear_hand(&mut g, 2);
        g.vagabond_mut(2).pawn = Some(3);
        g.board[3].warriors[0] = 2;
        g.current = 0;
        g.start(Step::BattleClearing { attacker: 0 });
        g.apply(Action::Clearing(3)).unwrap();
        g.apply(Action::Player(2)).unwrap();
        g.resolve_chance(ChanceOutcome::Dice([2, 2])).unwrap();
        g.apply(Action::Pass).unwrap();
        assert_eq!(g.board()[3].warriors[0], 1);
        assert_eq!(g.vagabond(2).ready(Item::Sword), 1);
    }

    #[test]
    fn the_adventurer_improvises_one_missing_item_once_per_turn() {
        // Law V.7.2 (Autunno: 5 è volpe; scoperte "commissione" T+M e "discorso" F+T)
        let mut g = daylight(set_up(Character::Adventurer), 5);
        press(&mut g, Button::Quest);
        assert_eq!(
            g.pending(),
            &Pending::Decision {
                player: 2,
                question: Question::Quest(vec![0, 2])
            }
        );
        g.apply(Action::Quest(0)).unwrap();
        // la T manca: la fa un oggetto scoperto che la missione non usa
        assert_eq!(
            g.pending(),
            &Pending::Decision {
                player: 2,
                question: Question::Item(vec![(Item::Hammer, READY), (Item::Torch, READY)])
            }
        );
        g.apply(Action::Item(Item::Hammer, READY)).unwrap();
        let v = g.vagabond(2);
        assert_eq!(v.item_count(Item::Boot, EXHAUSTED), 1);
        assert_eq!(v.item_count(Item::Hammer, DAMAGED_EXHAUSTED), 1);
        assert_eq!(v.completed, vec![0]);
        g.apply(Action::Button(0)).unwrap();
        // una volta per turno: il "discorso" ora richiederebbe un'altra improvvisazione
        assert!(!buttons(&g).contains(&Button::Quest));
    }

    #[test]
    fn the_arbiter_can_be_enlisted_by_the_defender() {
        // Law V.5.2: un punto all'Arbitro, le sue S integre nei colpi massimi del difensore
        let mut g = set_up(Character::Arbiter);
        for p in 0..3 {
            clear_hand(&mut g, p);
        }
        g.vagabond_mut(2).pawn = Some(3);
        g.board[3].warriors[0] = 1;
        g.board[3].warriors[1] = 3;
        let vp = g.vp(2);
        g.current = 1;
        g.start(Step::BattleClearing { attacker: 1 });
        g.apply(Action::Clearing(3)).unwrap();
        g.apply(Action::Player(0)).unwrap();
        assert_eq!(
            g.pending(),
            &Pending::Decision {
                player: 0,
                question: Question::OptionalPlayer(vec![2])
            }
        );
        g.apply(Action::Player(2)).unwrap();
        assert_eq!(g.vp(2), vp + 1);
        g.resolve_chance(ChanceOutcome::Dice([3, 3])).unwrap();
        // un guerriero della Marquise più due S: tre colpi all'Eyrie
        assert_eq!(g.board()[3].warriors[1], 0);
    }

    /// L'Eyrie (3 guerrieri) attacca la Marquise (1 guerriero) nella radura dell'Arbitro, la
    /// Marquise lo arruola e i dadi fanno 3-3; rende i punti dell'Arbitro prima dell'arruolamento.
    fn battle_with_the_arbiter_enlisted(g: &mut GameState) -> u32 {
        for p in 0..3 {
            clear_hand(g, p);
        }
        g.vagabond_mut(2).pawn = Some(3);
        g.board[3].warriors[0] = 1;
        g.board[3].warriors[1] = 3;
        let vp = g.vp(2);
        g.current = 1;
        g.start(Step::BattleClearing { attacker: 1 });
        g.apply(Action::Clearing(3)).unwrap();
        g.apply(Action::Player(0)).unwrap();
        g.apply(Action::Player(2)).unwrap();
        g.resolve_chance(ChanceOutcome::Dice([3, 3])).unwrap();
        vp
    }

    #[test]
    fn exhausted_swords_of_the_arbiter_still_count() {
        // Law V.5.2: contano tutte le S integre dell'Arbitro, anche quelle esauste
        let mut g = set_up(Character::Arbiter);
        g.vagabond_mut(2).exhaust(Item::Sword);
        g.vagabond_mut(2).exhaust(Item::Sword);
        battle_with_the_arbiter_enlisted(&mut g);
        assert_eq!(g.board()[3].warriors[1], 0);
    }

    #[test]
    fn the_digital_game_adds_no_arbiter_swords_to_the_defender_hits() {
        // Law V.5.2 come nel gioco digitale (solo replay e specchio, T4.10): l'Arbitro prende il
        // punto ma le sue S non entrano nei colpi massimi del difensore
        let mut g = set_up(Character::Arbiter);
        g.digital_arbiter = true;
        let vp = battle_with_the_arbiter_enlisted(&mut g);
        assert_eq!(g.vp(2), vp + 1);
        // solo il guerriero della Marquise: un colpo all'Eyrie
        assert_eq!(g.board()[3].warriors[1], 2);
    }

    #[test]
    fn the_arbiter_is_not_offered_against_himself() {
        let mut g = set_up(Character::Arbiter);
        for p in 0..3 {
            clear_hand(&mut g, p);
        }
        g.vagabond_mut(2).pawn = Some(3);
        g.board[3].warriors[0] = 1;
        g.current = 2;
        g.start(Step::BattleClearing { attacker: 2 });
        g.apply(Action::Clearing(3)).unwrap();
        g.apply(Action::Player(0)).unwrap();
        assert_eq!(g.pending(), &Pending::Chance(Chance::BattleDice));
    }
}
