//! Dinastie dell'Eyrie (Law 7). Le domande sono passi della pila in `state.rs` (`Eyrie*`).

use crate::board::{BuildingKind, TokenKind};
use crate::cards::CardId;
use crate::faction::Faction;
use crate::map::Suit;
use crate::state::GameState;

/// Law 7.3.2: guerrieri sulla radura iniziale.
const STARTING_WARRIORS: u8 = 6;
/// Law 7.3.1: guerrieri dell'Eyrie.
const WARRIORS: usize = 20;
/// Law 7.4.3: guerrieri con il nuovo posatoio.
const NEW_ROOST_WARRIORS: u8 = 3;

/// Leader (Law 7.8), nell'ordine dei bottoni del gioco.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Leader {
    Builder,
    Charismatic,
    Commander,
    Despot,
}

pub const LEADERS: [Leader; 4] = [
    Leader::Builder,
    Leader::Charismatic,
    Leader::Commander,
    Leader::Despot,
];

/// Colonne del Decreto (Law 7.5.2), da sinistra a destra.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecreeAction {
    Recruit,
    Move,
    Battle,
    Build,
}

pub const DECREE_COLUMNS: [DecreeAction; 4] = [
    DecreeAction::Recruit,
    DecreeAction::Move,
    DecreeAction::Battle,
    DecreeAction::Build,
];

impl Leader {
    /// Law 7.8: dove vanno i due Visir Leali.
    pub(crate) fn viziers(self) -> [DecreeAction; 2] {
        match self {
            Leader::Builder => [DecreeAction::Recruit, DecreeAction::Move],
            Leader::Charismatic => [DecreeAction::Recruit, DecreeAction::Battle],
            Leader::Commander => [DecreeAction::Move, DecreeAction::Battle],
            Leader::Despot => [DecreeAction::Move, DecreeAction::Build],
        }
    }
}

/// Carta nel Decreto: un Visir Leale (uccello, non fa parte del mazzo) o una carta del mazzo.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecreeCard {
    Vizier,
    Card(CardId),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct EyrieState {
    pub(crate) leader: Option<Leader>,
    /// Law 7.3.3: leader a faccia in su, tra cui scegliere il prossimo.
    pub(crate) available: Vec<Leader>,
    /// Law 7.7.3: leader deposti, a faccia in giù.
    pub(crate) deposed: Vec<Leader>,
    /// Il Decreto, una lista per colonna (indice = `DecreeAction as usize`).
    pub(crate) decree: [Vec<DecreeCard>; 4],
}

impl EyrieState {
    pub(crate) fn new() -> Self {
        Self {
            leader: None,
            available: LEADERS.to_vec(),
            deposed: Vec::new(),
            decree: Default::default(),
        }
    }
}

impl GameState {
    pub(crate) fn eyrie(&self, player: usize) -> &EyrieState {
        let Some(e) = &self.players[player].eyrie else {
            unreachable!("stato dell'Eyrie chiesto per un'altra fazione");
        };
        e
    }

    pub(crate) fn eyrie_mut(&mut self, player: usize) -> &mut EyrieState {
        let Some(e) = &mut self.players[player].eyrie else {
            unreachable!("stato dell'Eyrie chiesto per un'altra fazione");
        };
        e
    }

    pub fn leader(&self, player: usize) -> Option<Leader> {
        self.players[player].eyrie.as_ref().and_then(|e| e.leader)
    }

    pub fn decree(&self, player: usize) -> &[Vec<DecreeCard>; 4] {
        &self.eyrie(player).decree
    }

    /// Law 7.2.2: seggio che governa anche a parità (Signori della Foresta).
    pub(crate) fn lords_of_the_forest(&self) -> Option<usize> {
        (0..self.players.len()).find(|&p| self.players[p].faction == Faction::Eyrie)
    }

    /// Law 6.2.2: nella radura del Mastio può piazzare pezzi solo la Marquise che lo possiede.
    pub(crate) fn can_place(&self, player: usize, clearing: usize) -> bool {
        !self.board[clearing]
            .tokens
            .iter()
            .any(|t| t.kind == TokenKind::Keep && t.owner != player)
    }

    /// Radure d'angolo iniziali degli altri giocatori (per ora il Mastio della Marquise).
    fn starting_corners(&self, player: usize) -> Vec<usize> {
        (0..self.players.len())
            .filter(|&p| p != player && self.players[p].faction == Faction::Marquise)
            .filter_map(|p| self.keep_clearing(p))
            .collect()
    }

    /// Law 7.3.2: un angolo che non sia iniziale di un altro e, se possibile, diagonalmente
    /// opposto a un angolo iniziale.
    pub(crate) fn eyrie_corner_options(&self, player: usize) -> Vec<usize> {
        let taken = self.starting_corners(player);
        let free: Vec<usize> = (0..self.board.len())
            .filter(|&c| self.map.clearings[c].corner && !taken.contains(&c))
            .filter(|&c| self.can_place(player, c))
            .collect();
        let opposite: Vec<usize> = free
            .iter()
            .copied()
            .filter(|&c| {
                taken
                    .iter()
                    .any(|&t| self.map.opposite_corner(t) == Some(c))
            })
            .collect();
        if opposite.is_empty() {
            free
        } else {
            opposite
        }
    }

    /// Law 7.3.2: un posatoio e sei guerrieri.
    pub(crate) fn place_eyrie_start(&mut self, player: usize, clearing: usize) {
        self.place_building(player, BuildingKind::Roost, clearing);
        self.board[clearing].warriors[player] += STARTING_WARRIORS;
    }

    /// Law 7.3.3–7.3.4 e 7.7.3: nuovo leader, Visir nelle colonne indicate.
    pub(crate) fn eyrie_warrior_supply(&self, player: usize) -> usize {
        let on_map: usize = self
            .board
            .iter()
            .map(|c| usize::from(c.warriors[player]))
            .sum();
        WARRIORS.saturating_sub(on_map)
    }

    pub(crate) fn roosts_on_map(&self, player: usize) -> usize {
        self.buildings_on_map(player, BuildingKind::Roost)
    }

    /// Law 7.4.2: carte della mano aggiungibili; dopo un uccello, solo non uccelli.
    pub(crate) fn decree_add_options(&self, player: usize, bird_added: bool) -> Vec<CardId> {
        self.players[player]
            .hand
            .iter()
            .copied()
            .filter(|&c| !bird_added || self.cards.cards[usize::from(c)].suit != Suit::Bird)
            .collect()
    }

    /// Law 7.4.3: senza posatoi sulla mappa, le radure con meno guerrieri (di tutti) dove
    /// posatoio e tre guerrieri si possono piazzare.
    pub(crate) fn new_roost_options(&self, player: usize) -> Vec<usize> {
        if self.roosts_on_map(player) > 0
            || self.eyrie_warrior_supply(player) < usize::from(NEW_ROOST_WARRIORS)
        {
            return Vec::new();
        }
        let valid: Vec<usize> = (0..self.board.len())
            .filter(|&c| self.free_slots(c) > 0 && self.can_place(player, c))
            .collect();
        let warriors = |c: usize| {
            self.board[c]
                .warriors
                .iter()
                .map(|&w| u32::from(w))
                .sum::<u32>()
        };
        let Some(fewest) = valid.iter().map(|&c| warriors(c)).min() else {
            return Vec::new();
        };
        valid
            .into_iter()
            .filter(|&c| warriors(c) == fewest)
            .collect()
    }

    pub(crate) fn place_new_roost(&mut self, player: usize, clearing: usize) {
        self.place_building(player, BuildingKind::Roost, clearing);
        self.board[clearing].warriors[player] += NEW_ROOST_WARRIORS;
    }

    pub(crate) fn choose_leader(&mut self, player: usize, leader: Leader) {
        let e = self.eyrie_mut(player);
        e.available.retain(|&l| l != leader);
        e.leader = Some(leader);
        for action in leader.viziers() {
            e.decree[action as usize].push(DecreeCard::Vizier);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::{DecreeAction, DecreeCard, Leader, LEADERS};
    use crate::board::BuildingKind;
    use crate::cards::CardDb;
    use crate::faction::Faction;
    use crate::map::Map;
    use crate::state::{Action, Config, GameState, Pending, Question};
    use crate::testutil::{clear_hand, give, place_buildings};

    pub(crate) fn marquise_vs_eyrie() -> GameState {
        let map = Map::from_json(include_str!("../../../data/maps/fall.json")).unwrap();
        let cards = CardDb::from_json(include_str!("../../../data/cards/base.json")).unwrap();
        let config = Config {
            factions: vec![Faction::Marquise, Faction::Eyrie],
            seed: 1,
        };
        let mut g = GameState::new(Arc::new(map), Arc::new(cards), config).unwrap();
        let outcome = g.sample_chance().unwrap();
        g.resolve_chance(outcome).unwrap();
        g
    }

    #[test]
    fn setup_as_in_oracle_game_a3fedc4c() {
        // Law 7.3: Marquise (A) prima, poi l'Eyrie (B) nell'angolo opposto al Mastio
        let mut g = marquise_vs_eyrie();
        for c in [11, 11, 5, 4] {
            g.apply(Action::Clearing(c)).unwrap();
        }
        // un solo angolo possibile (2, opposto a 11): il gioco non chiede, si sceglie il leader
        assert_eq!(g.board()[2].warriors[1], 6);
        assert_eq!(g.board()[2].buildings[0].kind, BuildingKind::Roost);
        assert_eq!(
            g.pending(),
            &Pending::Decision {
                player: 1,
                question: Question::Leader(LEADERS.to_vec())
            }
        );
        g.apply(Action::Leader(Leader::Charismatic)).unwrap();
        // Law 7.8.2: Visir su Recluta e Combatti
        let d = g.decree(1);
        assert_eq!(d[DecreeAction::Recruit as usize], vec![DecreeCard::Vizier]);
        assert_eq!(d[DecreeAction::Battle as usize], vec![DecreeCard::Vizier]);
        assert!(d[DecreeAction::Move as usize].is_empty());
        assert_eq!(g.leader(1), Some(Leader::Charismatic));
        // il gioco comincia dalla Marquise
        assert!(matches!(g.pending(), Pending::Decision { player: 0, .. }));
    }

    /// Setup di a3fedc4c con il leader dato; la Marquise chiude il Giorno e tocca all'Eyrie,
    /// che deve aggiungere carte al Decreto.
    fn eyrie_birdsong(leader: Leader) -> GameState {
        let mut g = marquise_vs_eyrie();
        for c in [11, 11, 5, 4] {
            g.apply(Action::Clearing(c)).unwrap();
        }
        g.apply(Action::Leader(leader)).unwrap();
        g.apply(Action::Button(0)).unwrap(); // fine del Giorno della Marquise
        g
    }

    #[test]
    fn birdsong_adds_one_or_two_cards_with_at_most_one_bird() {
        // Law 7.4.2
        let mut g = eyrie_birdsong(Leader::Charismatic);
        clear_hand(&mut g, 1);
        let bird = give(&mut g, 1, "bird_armorers");
        let bird2 = give(&mut g, 1, "bird_sappers");
        let fox = give(&mut g, 1, "fox_anvil");
        g.refresh();
        assert_eq!(
            g.pending(),
            &Pending::Decision {
                player: 1,
                question: Question::Card {
                    cards: vec![bird, bird2, fox],
                    optional: false
                }
            }
        );
        g.apply(Action::Card(bird)).unwrap();
        assert_eq!(g.legal_actions().len(), 4); // le quattro colonne
        g.apply(Action::Column(DecreeAction::Build)).unwrap();
        // seconda carta facoltativa e non uccello
        assert_eq!(g.legal_actions(), vec![Action::Card(fox), Action::Pass]);
        g.apply(Action::Card(fox)).unwrap();
        g.apply(Action::Column(DecreeAction::Build)).unwrap();
        assert_eq!(
            g.decree(1)[DecreeAction::Build as usize],
            vec![DecreeCard::Card(bird), DecreeCard::Card(fox)]
        );
        assert_eq!(g.hand(1), &[bird2]);
    }

    #[test]
    fn emergency_orders_draw_with_an_empty_hand() {
        // Law 7.4.1
        let mut g = marquise_vs_eyrie();
        for c in [11, 11, 5, 4] {
            g.apply(Action::Clearing(c)).unwrap();
        }
        g.apply(Action::Leader(Leader::Despot)).unwrap();
        clear_hand(&mut g, 1);
        let top = g.deck()[0];
        g.apply(Action::Button(0)).unwrap();
        // la Marquise pesca in Sera, poi l'Eyrie pesca la carta successiva
        let drawn = g.deck().len();
        assert!(drawn > 0);
        assert!(matches!(
            g.pending(),
            Pending::Decision { player: 1, question: Question::Card { cards, optional: false } }
                if cards.len() == 1 && cards[0] != top
        ));
    }

    #[test]
    fn new_roost_in_a_clearing_with_fewest_warriors() {
        // Law 7.4.3: senza posatoi, un posatoio e tre guerrieri
        let mut g = eyrie_birdsong(Leader::Builder);
        g.board[2].buildings.clear();
        let card = g.hand(1)[0];
        g.apply(Action::Card(card)).unwrap();
        g.apply(Action::Column(DecreeAction::Move)).unwrap();
        g.apply(Action::Pass).unwrap();
        // la Marquise ha un guerriero ovunque tranne la 2 (dove ci sono i 6 dell'Eyrie):
        // le radure con un solo guerriero e uno spazio libero, Mastio escluso (Law 6.2.2)
        let expected: Vec<usize> = (0..12)
            .filter(|&c| c != 11 && g.free_slots(c) > 0)
            .filter(|&c| g.board()[c].warriors.iter().sum::<u8>() == 1)
            .collect();
        assert!(!expected.is_empty());
        assert_eq!(
            g.pending(),
            &Pending::Decision {
                player: 1,
                question: Question::Clearing(expected.clone())
            }
        );
        let c = expected[0];
        g.apply(Action::Clearing(c)).unwrap();
        assert_eq!(g.board()[c].warriors[1], 3);
        assert_eq!(g.roosts_on_map(1), 1);
    }

    #[test]
    fn lords_of_the_forest_rule_ties() {
        // Law 7.2.2: a parità governa l'Eyrie, se ha almeno un pezzo
        let mut g = marquise_vs_eyrie();
        g.board[1].warriors = [1, 1, 0, 0, 0];
        assert_eq!(g.ruler(1), Some(1));
        g.board[1].warriors = [1, 0, 0, 0, 0];
        place_buildings(&mut g, 1, 1, BuildingKind::Roost, 1);
        assert_eq!(g.ruler(1), Some(1));
        g.board[1].warriors = [2, 0, 0, 0, 0];
        assert_eq!(g.ruler(1), Some(0));
    }

    #[test]
    fn nobody_else_places_in_the_keep_clearing() {
        // Law 6.2.2
        let mut g = marquise_vs_eyrie();
        g.apply(Action::Clearing(11)).unwrap();
        assert!(g.can_place(0, 11));
        assert!(!g.can_place(1, 11));
        assert!(g.can_place(1, 10));
    }
}
