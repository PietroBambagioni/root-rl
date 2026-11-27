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

    fn index(self) -> usize {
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

    #[cfg(test)]
    pub(crate) fn item_count(&self, item: Item, state: ItemState) -> u8 {
        self.items[item as usize][state.index()]
    }
}

impl GameState {
    #[cfg(test)]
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
    use crate::state::{Action, Chance, ChanceOutcome, Config, GameState, Pending, Question};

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
}
