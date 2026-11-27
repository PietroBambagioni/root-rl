//! Vagabondo (Law 9, Appendice V). Le domande sono passi della pila in `state.rs`
//! (`Vagabond*`, `ShuffleQuests`, `RuinItems`).

use std::sync::OnceLock;

use serde::Deserialize;

use crate::board::{MAX_CLEARINGS, MAX_PLAYERS};
use crate::cards::Item;
use crate::factions::FactionState;
use crate::map::Suit;
use crate::state::GameState;

/// I nove personaggi del gioco digitale (Appendice V.1–V.9).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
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

/// Law 9.2.9: relazione con una fazione non Vagabondo, come spazio del tracciato Alleato
/// (quattro spazi: `Track(0)` è Indifferente, l'ultimo è Alleato).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Relationship {
    Track(u8),
}

/// Stato di un oggetto sulla plancia (Law 9.2.5): scoperto o esausto (coperto), danneggiato o no.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ItemState {
    pub exhausted: bool,
    pub damaged: bool,
}

impl ItemState {
    pub const READY: ItemState = ItemState {
        exhausted: false,
        damaged: false,
    };

    /// Gli stati nell'ordine di `index`.
    pub const STATES: [ItemState; 4] = [
        ItemState::READY,
        ItemState {
            exhausted: true,
            damaged: false,
        },
        ItemState {
            exhausted: false,
            damaged: true,
        },
        ItemState {
            exhausted: true,
            damaged: true,
        },
    ];

    pub(crate) fn index(self) -> usize {
        usize::from(self.exhausted) + 2 * usize::from(self.damaged)
    }
}

/// Missione (Law 9.5.5): seme e i due oggetti da esaurire (`data/cards/quests.json`). I campi
/// servono all'azione Missione.
#[derive(Clone, Debug, Deserialize)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) struct Quest {
    pub(crate) suit: Suit,
    pub(crate) items: [Item; 2],
}

pub type QuestId = u8;

/// Il mazzo delle missioni (le stesse 15 carte in ogni partita).
pub(crate) fn quests() -> &'static [Quest] {
    static QUESTS: OnceLock<Vec<Quest>> = OnceLock::new();
    QUESTS.get_or_init(|| {
        serde_json::from_str(include_str!("../../../../data/cards/quests.json"))
            .unwrap_or_else(|e| unreachable!("data/cards/quests.json non valido: {e}"))
    })
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct VagabondState {
    /// Law 9.3.1: personaggio scelto (None fino al setup).
    pub(crate) character: Option<Character>,
    /// Law 9.3.2: nodo della pedina, radura o foresta (`MAX_CLEARINGS + i`).
    pub(crate) pawn: Option<usize>,
    /// Oggetti per tipo e stato (`ItemState::index`). I tracciati di T, X e B (9.2.5.I) non
    /// servono: un oggetto scoperto e integro di quei tipi ci sta finché ce n'è posto.
    pub(crate) items: [[u8; 4]; Item::COUNT],
    /// Law 9.5.5: missioni completate.
    pub(crate) completed: Vec<QuestId>,
    /// Law 9.2.9: relazione con ogni seggio (quella del proprio non conta).
    pub(crate) relationships: [Relationship; MAX_PLAYERS],
}

impl Default for VagabondState {
    fn default() -> Self {
        VagabondState {
            character: None,
            pawn: None,
            items: [[0; 4]; Item::COUNT],
            completed: Vec::new(),
            relationships: [Relationship::Track(0); MAX_PLAYERS],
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
            Item::Teapot | Item::Goldstack | Item::Sack => {
                self.item_count(item, ItemState::READY).min(TRACK_SIZE)
            }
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

    /// Law 9.6.4: oggetti nella Satchel e nel Damaged box (non sui tracciati).
    pub(crate) fn carried_slots(&self) -> Vec<(Item, ItemState, u8)> {
        self.slots(|i, s| {
            let tracked = if s == ItemState::READY {
                self.on_track(i)
            } else {
                0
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
            for damaged in &ItemState::STATES[2..] {
                counts[ItemState::READY.index()] += counts[damaged.index()];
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
        let ruins = (0..self.board.len()).filter(|&c| self.board[c].ruin);
        for (c, &i) in ruins.collect::<Vec<_>>().into_iter().zip(perm) {
            self.board[c].ruin_items.push(RUIN_ITEMS[i]);
        }
    }

    /// Law 9.4.2, 2.4.1: radure e foreste adiacenti alla pedina.
    pub(crate) fn slip_options(&self, player: usize) -> Vec<usize> {
        let Some(node) = self.vagabond(player).pawn else {
            unreachable!("Slip prima del setup del Vagabondo");
        };
        let forests = &self.map.forests;
        let mut options: Vec<usize> = if node < MAX_CLEARINGS {
            let touching = (0..forests.len()).filter(|&f| forests[f].clearings.contains(&node));
            self.map.adjacent[node]
                .iter()
                .copied()
                .chain(touching.map(|f| MAX_CLEARINGS + f))
                .collect()
        } else {
            let forest = &forests[node - MAX_CLEARINGS];
            let near = forest.adjacent.iter().map(|&f| MAX_CLEARINGS + f);
            forest.clearings.iter().copied().chain(near).collect()
        };
        options.sort_unstable();
        options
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

    use super::{quests, Character, ItemState, Relationship, CHARACTERS, RUIN_ITEMS};
    use crate::board::MAX_CLEARINGS;
    use crate::cards::{CardDb, Item};
    use crate::factions::eyrie::Leader;
    use crate::factions::Faction;
    use crate::map::Map;
    use crate::state::{Action, Chance, ChanceOutcome, Config, GameState, Pending, Question, Step};

    const READY: ItemState = ItemState::READY;
    const EXHAUSTED: ItemState = ItemState {
        exhausted: true,
        damaged: false,
    };
    const DAMAGED: ItemState = ItemState {
        exhausted: false,
        damaged: true,
    };
    const DAMAGED_EXHAUSTED: ItemState = ItemState {
        exhausted: true,
        damaged: true,
    };

    fn set(g: &mut GameState, item: Item, state: ItemState, n: u8) {
        g.vagabond_mut(2).items[item as usize][state.index()] = n;
    }

    /// Marquise, Eyrie e Vagabondo sull'Autunno, mazzo mescolato: si prepara la Marquise.
    fn three_factions() -> GameState {
        let map = Map::from_json(include_str!("../../../../data/maps/fall.json")).unwrap();
        let cards = CardDb::from_json(include_str!("../../../../data/cards/base.json")).unwrap();
        let config = Config {
            factions: vec![Faction::Marquise, Faction::Eyrie, Faction::Vagabond],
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
            &Pending::Chance(Chance::RuinItems { ruins: 4 })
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
                question: Question::Item(vec![
                    (Item::Boot, EXHAUSTED),
                    (Item::Crossbow, EXHAUSTED),
                    (Item::Hammer, EXHAUSTED),
                    (Item::Sword, EXHAUSTED),
                    (Item::Sword, DAMAGED_EXHAUSTED),
                    (Item::Torch, EXHAUSTED),
                ])
            }
        );
        assert_eq!(
            g.apply(Action::Item(Item::Teapot, EXHAUSTED)),
            Err(crate::state::EngineError::IllegalAction)
        );
        for (item, state) in [
            (Item::Sword, DAMAGED_EXHAUSTED),
            (Item::Hammer, EXHAUSTED),
            (Item::Hammer, EXHAUSTED),
            (Item::Boot, EXHAUSTED),
            (Item::Crossbow, EXHAUSTED),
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
    fn teapots_flipped_while_refreshing_do_not_count() {
        // Law 9.4.1: nessun T scoperto all'inizio, quindi solo 3 oggetti anche se il primo è un T
        let mut g = set_up(Character::Thief);
        for item in [Item::Boot, Item::Torch, Item::Teapot, Item::Sword] {
            set(&mut g, item, READY, 0);
            set(&mut g, item, EXHAUSTED, 1);
        }
        g.current = 2;
        g.start(Step::Birdsong);
        for item in [Item::Teapot, Item::Boot, Item::Sword] {
            g.apply(Action::Item(item, EXHAUSTED)).unwrap();
        }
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
}
