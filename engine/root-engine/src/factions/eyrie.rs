//! Dinastie dell'Eyrie (Law 7). Le domande sono passi della pila in `state.rs` (`Eyrie*`).

use crate::board::{BuildingKind, TokenKind};
use crate::cards::CardId;
use crate::factions::{Faction, FactionState};
use crate::map::Suit;
use crate::state::{GameState, Step};

/// Law 7.3.2: guerrieri sulla radura iniziale.
const STARTING_WARRIORS: u8 = 6;
/// Law 7.3.1: guerrieri e posatoi dell'Eyrie.
const WARRIORS: usize = 20;
pub(crate) const ROOSTS: usize = 7;
/// Law 7.6: tracciato dei posatoi, punti e carte bonus per spazio scoperto.
const ROOST_VP: [u32; ROOSTS] = [0, 1, 2, 3, 4, 4, 5];
const ROOST_DRAW: [u8; ROOSTS] = [0, 0, 1, 0, 0, 1, 0];
/// Law 7.8.2: il Carismatico recluta due guerrieri.
const CHARISMATIC_RECRUITS: usize = 2;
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

impl DecreeAction {
    pub(crate) fn next(self) -> Option<DecreeAction> {
        DECREE_COLUMNS.get(self as usize + 1).copied()
    }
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
        let Some(e) = self.players[player].state.eyrie() else {
            unreachable!("stato dell'Eyrie chiesto per un'altra fazione");
        };
        e
    }

    pub(crate) fn eyrie_mut(&mut self, player: usize) -> &mut EyrieState {
        let FactionState::Eyrie(e) = &mut self.players[player].state else {
            unreachable!("stato dell'Eyrie chiesto per un'altra fazione");
        };
        e
    }

    pub fn leader(&self, player: usize) -> Option<Leader> {
        self.players[player].state.eyrie().and_then(|e| e.leader)
    }

    pub fn decree(&self, player: usize) -> &[Vec<DecreeCard>; 4] {
        &self.eyrie(player).decree
    }

    /// Law 7.2.2: seggio che governa anche a parità (Signori della Foresta).
    pub(crate) fn lords_of_the_forest(&self) -> Option<usize> {
        (0..self.players.len()).find(|&p| self.players[p].faction == Faction::Eyrie)
    }

    /// Law 6.2.2: nella radura del Mastio può piazzare pezzi solo la Marquise che lo possiede.
    /// Law V.6.2: nella radura della Terra bruciata nessuno.
    pub(crate) fn can_place(&self, player: usize, clearing: usize) -> bool {
        !self.board[clearing].scorched
            && !self.board[clearing]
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

    pub(crate) fn decree_card_suit(&self, card: DecreeCard) -> Suit {
        match card {
            DecreeCard::Vizier => Suit::Bird,
            DecreeCard::Card(id) => self.cards.cards[usize::from(id)].suit,
        }
    }

    /// Carte della colonna ancora da risolvere, per seme.
    pub(crate) fn decree_remaining(
        &self,
        player: usize,
        column: DecreeAction,
        used: [u8; 4],
    ) -> [u8; 4] {
        let mut left = [0u8; 4];
        for &card in &self.eyrie(player).decree[column as usize] {
            left[self.decree_card_suit(card) as usize] += 1;
        }
        for (l, u) in left.iter_mut().zip(used) {
            *l -= u;
        }
        left
    }

    /// Semi tra le carte rimaste che si possono risolvere ora. La carta precisa non conta:
    /// due carte dello stesso seme nella stessa colonna sono equivalenti.
    pub(crate) fn decree_suits(
        &self,
        player: usize,
        column: DecreeAction,
        remaining: [u8; 4],
    ) -> Vec<Suit> {
        [Suit::Fox, Suit::Rabbit, Suit::Mouse, Suit::Bird]
            .into_iter()
            .filter(|&s| remaining[s as usize] > 0)
            .filter(|&s| !self.decree_targets(player, column, s).is_empty())
            .collect()
    }

    /// Law 7.5.2: radure del seme della carta (uccello: qualsiasi) in cui l'azione è possibile.
    pub(crate) fn decree_targets(
        &self,
        player: usize,
        action: DecreeAction,
        suit: Suit,
    ) -> Vec<usize> {
        let matching = |c: usize| suit == Suit::Bird || self.map.clearings[c].suit == Some(suit);
        let roost_in = |c: usize| {
            self.board[c]
                .buildings
                .iter()
                .any(|b| b.owner == player && b.kind == BuildingKind::Roost)
        };
        let candidates: Vec<usize> = match action {
            // Law 7.5.2.I: un guerriero in una radura con un posatoio
            DecreeAction::Recruit => {
                if self.eyrie_warrior_supply(player) == 0 {
                    return Vec::new();
                }
                (0..self.board.len())
                    .filter(|&c| roost_in(c) && self.can_place(player, c))
                    .collect()
            }
            // Law 7.5.2.II: muovere almeno un guerriero da una radura del seme
            DecreeAction::Move => self.move_origins(player),
            // Law 7.5.2.III
            DecreeAction::Battle => self.battle_clearings(player),
            // Law 7.5.2.IV: radura governata senza posatoio, con uno spazio libero
            DecreeAction::Build => {
                if self.roosts_on_map(player) >= ROOSTS {
                    return Vec::new();
                }
                (0..self.board.len())
                    .filter(|&c| {
                        self.ruler(c) == Some(player)
                            && !roost_in(c)
                            && self.free_slots(c) > 0
                            && self.can_place(player, c)
                    })
                    .collect()
            }
        };
        candidates.into_iter().filter(|&c| matching(c)).collect()
    }

    pub(crate) fn decree_action(&mut self, player: usize, action: DecreeAction, clearing: usize) {
        match action {
            DecreeAction::Recruit => {
                let n = if self.leader(player) == Some(Leader::Charismatic) {
                    CHARISMATIC_RECRUITS
                } else {
                    1
                };
                let placed = n.min(self.eyrie_warrior_supply(player));
                self.board[clearing].warriors[player] += placed as u8;
                // Law 7.7: il Carismatico con un solo guerriero nella riserva ne piazza uno e la
                // carta non è risolta del tutto: Tumulto (come nel gioco)
                if placed < n {
                    let resolving = self.stack.pop();
                    debug_assert!(matches!(resolving, Some(Step::DecreeResolve { .. })));
                    self.turmoil(player);
                }
            }
            DecreeAction::Move => self.stack.push(Step::MoveDestination {
                player,
                from: clearing,
            }),
            DecreeAction::Battle => self.stack.push(Step::BattleDefender {
                attacker: player,
                clearing,
            }),
            DecreeAction::Build => self.place_building(player, BuildingKind::Roost, clearing),
        }
    }

    /// Law 7.7: Tumulto. Umiliazione, epurazione, deposizione; poi il Giorno finisce (7.7.4).
    pub(crate) fn turmoil(&mut self, player: usize) {
        // Law 7.7.1: un punto in meno per ogni uccello nel Decreto, Visir compresi
        let birds = self
            .eyrie(player)
            .decree
            .iter()
            .flatten()
            .filter(|&&c| self.decree_card_suit(c) == Suit::Bird)
            .count() as u32;
        self.lose_vp(player, birds);
        // Law 7.7.2: si scartano tutte le carte del Decreto tranne i Visir
        let decree = std::mem::take(&mut self.eyrie_mut(player).decree);
        for card in decree.into_iter().flatten() {
            if let DecreeCard::Card(id) = card {
                self.discard_card(id);
            }
        }
        // Law 7.7.3: il leader va a faccia in giù; senza leader a faccia in su si girano tutti
        // (Nuova covata). I Visir tornano con il nuovo leader (`choose_leader`).
        let e = self.eyrie_mut(player);
        if let Some(leader) = e.leader.take() {
            e.deposed.push(leader);
        }
        if e.available.is_empty() {
            e.available = LEADERS.to_vec();
            e.deposed.clear();
        }
        self.stack.push(Step::EyrieLeader { player });
    }

    /// Law 7.6.1: punti dello spazio scoperto più a destra del tracciato dei posatoi.
    pub(crate) fn roost_vp(&self, player: usize) -> u32 {
        match self.roosts_on_map(player) {
            0 => 0,
            n => ROOST_VP[n.min(ROOSTS) - 1],
        }
    }

    /// Law 7.6.2: una carta più una per ogni bonus scoperto.
    pub(crate) fn eyrie_evening_draw(&self, player: usize) -> u8 {
        let n = self.roosts_on_map(player).min(ROOSTS);
        1 + ROOST_DRAW.iter().take(n).sum::<u8>()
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

    use super::{DecreeAction, DecreeCard, Leader, LEADERS, WARRIORS};
    use crate::board::BuildingKind;
    use crate::cards::CardDb;
    use crate::factions::Faction;
    use crate::map::Map;
    use crate::map::Suit;
    use crate::state::{Action, Button, ChanceOutcome, Config, GameState, Pending, Question, Step};
    use crate::testutil::{clear_hand, give, place_buildings};

    pub(crate) fn marquise_vs_eyrie() -> GameState {
        let map = Map::from_json(include_str!("../../../../data/maps/fall.json")).unwrap();
        let cards = CardDb::from_json(include_str!("../../../../data/cards/base.json")).unwrap();
        let config = Config {
            factions: vec![Faction::Marquise, Faction::Eyrie],
            seed: 1,
            random_suits: false,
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
    fn birdsong_cards_come_before_adding_to_the_decree() {
        // Stand and Deliver vale "in Alba"; l'ordine lo sceglie chi è di turno (Law 1.1.3) e il
        // gioco la offre prima del Decreto (oracolo 99bea7e8): la carta rubata si può aggiungere
        let mut g = eyrie_birdsong(Leader::Charismatic);
        clear_hand(&mut g, 0);
        clear_hand(&mut g, 1);
        give(&mut g, 1, "fox_anvil");
        let deliver = give(&mut g, 1, "fox_standanddeliver");
        g.players[1].hand.retain(|&c| c != deliver);
        g.players[1].crafted.push(deliver);
        let sword = give(&mut g, 0, "mouse_sword");
        g.stack.clear();
        g.start(Step::Birdsong);
        assert_eq!(
            g.pending(),
            &Pending::Decision {
                player: 1,
                question: Question::Buttons(vec![Button::EndBirdsong, Button::StandAndDeliver])
            }
        );
        g.apply(Action::Button(1)).unwrap();
        g.resolve_chance(ChanceOutcome::Index(0)).unwrap();
        assert!(matches!(
            g.pending(),
            Pending::Decision { player: 1, question: Question::Card { cards, .. } }
                if cards.contains(&sword)
        ));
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

    /// Setup di a3fedc4c fino al Giorno dell'Eyrie, con `decree_card` nella colonna `column`.
    fn eyrie_daylight(leader: Leader, decree_card: &str, column: DecreeAction) -> GameState {
        let mut g = eyrie_birdsong(leader);
        clear_hand(&mut g, 0);
        clear_hand(&mut g, 1);
        let card = give(&mut g, 1, decree_card);
        g.refresh();
        g.apply(Action::Card(card)).unwrap();
        g.apply(Action::Column(column)).unwrap();
        g
    }

    #[test]
    fn decree_resolves_left_to_right_by_suit() {
        // Law 7.5.2: Carismatico (Visir su Recluta e Combatti), un topo su Muovi
        let mut g = eyrie_daylight(
            Leader::Charismatic,
            "mouse_favorofthemice",
            DecreeAction::Move,
        );
        assert!(matches!(
            g.pending(),
            Pending::Decision { player: 1, question: Question::Buttons(b) } if b[0] == Button::ResolveDecree
        ));
        g.apply(Action::Button(0)).unwrap();
        // Recluta: il Visir (uccello), nell'unica radura con posatoio; il Carismatico ne mette due
        assert_eq!(g.legal_actions(), vec![Action::Suit(Suit::Bird)]);
        g.apply(Action::Suit(Suit::Bird)).unwrap();
        assert_eq!(g.legal_actions(), vec![Action::Clearing(2)]);
        g.apply(Action::Clearing(2)).unwrap();
        assert_eq!(g.board()[2].warriors[1], 8);
        // Muovi: dalla radura topo 2 verso 1
        assert_eq!(g.legal_actions(), vec![Action::Suit(Suit::Mouse)]);
        g.apply(Action::Suit(Suit::Mouse)).unwrap();
        g.apply(Action::Clearing(2)).unwrap();
        g.apply(Action::Clearing(1)).unwrap();
        g.apply(Action::Number(3)).unwrap();
        // Combatti: il Visir, nella radura 1 contro il guerriero della Marquise
        g.apply(Action::Suit(Suit::Bird)).unwrap();
        assert_eq!(g.legal_actions(), vec![Action::Clearing(1)]);
        g.apply(Action::Clearing(1)).unwrap();
        g.apply(Action::Player(0)).unwrap();
        g.resolve_chance(ChanceOutcome::Dice([2, 1])).unwrap();
        assert_eq!(g.board()[1].warriors[..2], [0, 2]);
        // Costruisci vuota: finisce il Giorno; Sera con un posatoio: 0 punti, una carta
        assert_eq!(g.vp(1), 0);
        assert_eq!(g.hand(1).len(), 1);
        assert_eq!(g.decree(1)[DecreeAction::Move as usize].len(), 1);
        assert!(matches!(g.pending(), Pending::Decision { player: 0, .. }));
    }

    #[test]
    fn eyrie_can_go_back_to_crafting_before_the_decree() {
        // Law 7.5.1; come nel gioco si torna al crafting dopo un'altra abilità
        let mut g = eyrie_daylight(
            Leader::Charismatic,
            "mouse_favorofthemice",
            DecreeAction::Move,
        );
        give(&mut g, 1, "mouse_codebreakers");
        g.refresh();
        let craft = |g: &GameState| match g.pending() {
            Pending::Decision {
                question: Question::Buttons(b),
                ..
            } => b.iter().position(|&b| b == Button::Craft),
            _ => None,
        };
        let i = craft(&g).expect("crafting offerto");
        g.apply(Action::Button(i)).unwrap();
        // la prima carta non si rifiuta (niente ciclo bottone → Pass)
        let cards = g.legal_actions();
        assert!(!cards.contains(&Action::Pass));
        g.apply(cards[0]).unwrap();
        // senza altre carte da fabbricare si torna subito al menu, altrimenti si passa
        if g.legal_actions().contains(&Action::Pass) {
            g.apply(Action::Pass).unwrap();
        }
        // di nuovo al menu del Giorno, prima del Decreto
        assert!(matches!(
            g.pending(),
            Pending::Decision { question: Question::Buttons(b), .. } if b[0] == Button::ResolveDecree
        ));
    }

    #[test]
    fn tax_collector_is_offered_between_decree_cards() {
        // come nel gioco: le abilità del Giorno prima di ogni carta del Decreto
        let mut g = eyrie_daylight(
            Leader::Charismatic,
            "mouse_favorofthemice",
            DecreeAction::Move,
        );
        crate::rules::effects::tests::craft_for(&mut g, 1, crate::rules::effects::TAX_COLLECTOR);
        g.refresh();
        // dal menu del crafting si passa al Decreto senza richiedere le abilità
        g.apply(Action::Button(0)).unwrap();
        g.apply(Action::Suit(Suit::Bird)).unwrap();
        g.apply(Action::Clearing(2)).unwrap();
        assert_eq!(
            g.pending(),
            &Pending::Decision {
                player: 1,
                question: Question::Buttons(vec![Button::ResolveDecree, Button::TaxCollector])
            }
        );
        let hand = g.hand(1).len();
        g.apply(Action::Button(1)).unwrap();
        g.apply(Action::Clearing(2)).unwrap();
        assert_eq!(g.board()[2].warriors[1], 7);
        assert_eq!(g.hand(1).len(), hand + 1);
        // usato una volta: si torna al seme della prossima carta
        assert_eq!(g.legal_actions(), vec![Action::Suit(Suit::Mouse)]);
    }

    #[test]
    fn dominance_is_offered_between_decree_cards() {
        // Law 3.3.1 e 3.3.4: durante il Giorno, quindi anche mentre si risolve il Decreto
        let mut g = eyrie_daylight(
            Leader::Charismatic,
            "mouse_favorofthemice",
            DecreeAction::Move,
        );
        // a due giocatori il Dominio è fuori dal mazzo (Law 5.1.3): lo si mette a mano
        let fox = crate::testutil::card(&g, "fox_dominance");
        let mouse = crate::testutil::card(&g, "mouse_dominance");
        g.players[1].hand.push(fox);
        g.available_dominance.push(mouse);
        let crossbow = give(&mut g, 1, "mouse_crossbow");
        g.players[1].vp = 10;
        g.refresh();
        g.apply(Action::Button(0)).unwrap();
        g.apply(Action::Suit(Suit::Bird)).unwrap();
        g.apply(Action::Clearing(2)).unwrap();
        assert_eq!(
            g.pending(),
            &Pending::Decision {
                player: 1,
                question: Question::Buttons(vec![
                    Button::ResolveDecree,
                    Button::ActivateDominance,
                    Button::TakeDominance
                ])
            }
        );
        g.apply(Action::Button(1)).unwrap();
        g.apply(Action::Card(fox)).unwrap();
        assert_eq!(g.active_dominance(1), Some(fox));
        g.apply(Action::Button(1)).unwrap();
        g.apply(Action::Card(mouse)).unwrap();
        g.apply(Action::Card(crossbow)).unwrap();
        assert_eq!(g.hand(1), &[mouse]);
        // usate: si torna al seme della prossima carta
        assert_eq!(g.legal_actions(), vec![Action::Suit(Suit::Mouse)]);
    }

    #[test]
    fn charismatic_short_of_warriors_places_one_and_falls_into_turmoil() {
        let mut g = eyrie_daylight(
            Leader::Charismatic,
            "mouse_favorofthemice",
            DecreeAction::Move,
        );
        // un solo guerriero nella riserva
        let extra = g.eyrie_warrior_supply(1) as u8 - 1;
        g.board[5].warriors[1] += extra;
        let on_map = |g: &GameState| {
            g.board()
                .iter()
                .map(|c| u32::from(c.warriors[1]))
                .sum::<u32>()
        };
        assert_eq!(on_map(&g), WARRIORS as u32 - 1);
        g.apply(Action::Button(0)).unwrap();
        g.apply(Action::Suit(Suit::Bird)).unwrap();
        g.apply(Action::Clearing(2)).unwrap();
        assert_eq!(on_map(&g), WARRIORS as u32);
        assert_eq!(g.leader(1), None);
        assert!(matches!(
            g.pending(),
            Pending::Decision {
                question: Question::Leader(_),
                ..
            }
        ));
    }

    #[test]
    fn unresolvable_card_causes_turmoil() {
        // Law 7.7: senza posatoi non si recluta
        let mut g = eyrie_daylight(Leader::Builder, "fox_anvil", DecreeAction::Build);
        let fox = g.decree(1)[DecreeAction::Build as usize][0];
        let bird = give(&mut g, 1, "bird_armorers");
        g.players[1].hand.retain(|&c| c != bird);
        g.eyrie_mut(1).decree[DecreeAction::Recruit as usize].push(DecreeCard::Card(bird));
        g.board[2].buildings.clear();
        g.players[1].vp = 1;
        g.apply(Action::Button(0)).unwrap();
        // Law 7.7.1: tre uccelli (due Visir e una carta), ma non sotto zero
        assert_eq!(g.vp(1), 0);
        // Law 7.7.2: scartate le carte, non i Visir
        let DecreeCard::Card(fox) = fox else {
            panic!("carta del mazzo attesa");
        };
        assert!(g.discard().contains(&bird) && g.discard().contains(&fox));
        // Law 7.7.3: il Costruttore è deposto
        assert_eq!(
            g.pending(),
            &Pending::Decision {
                player: 1,
                question: Question::Leader(vec![
                    Leader::Charismatic,
                    Leader::Commander,
                    Leader::Despot
                ])
            }
        );
        g.apply(Action::Leader(Leader::Despot)).unwrap();
        let d = g.decree(1);
        assert_eq!(d[DecreeAction::Move as usize], vec![DecreeCard::Vizier]);
        assert_eq!(d[DecreeAction::Build as usize], vec![DecreeCard::Vizier]);
        assert!(d[DecreeAction::Recruit as usize].is_empty());
        // Law 7.7.4: poi la Sera, e tocca alla Marquise
        assert!(matches!(g.pending(), Pending::Decision { player: 0, .. }));
    }

    #[test]
    fn new_clutch_when_every_leader_is_deposed() {
        // Law 7.7.3
        let mut g = eyrie_birdsong(Leader::Despot);
        g.eyrie_mut(1).available.clear();
        g.turmoil(1);
        assert_eq!(g.eyrie(1).available, LEADERS.to_vec());
        assert!(g.eyrie(1).deposed.is_empty());
    }

    #[test]
    fn commander_deals_an_extra_hit_when_attacking() {
        // Law 7.8.3
        let mut g = eyrie_birdsong(Leader::Commander);
        g.board[1].warriors = [2, 2, 0, 0, 0];
        g.resolve_roll(1, 0, 1, [1, 0]);
        g.refresh();
        assert_eq!(g.board[1].warriors[0], 0);
    }

    #[test]
    fn despot_scores_once_per_battle_for_buildings_and_tokens() {
        // Law 7.8.4: due edifici tolti, due punti più uno solo del Despota
        let mut g = eyrie_birdsong(Leader::Despot);
        clear_hand(&mut g, 0);
        g.board[6].warriors = [0, 3, 0, 0, 0];
        place_buildings(&mut g, 6, 0, BuildingKind::Sawmill, 2);
        g.start(Step::BattleClearing { attacker: 1 });
        g.apply(Action::Clearing(6)).unwrap();
        g.apply(Action::Player(0)).unwrap();
        g.resolve_chance(ChanceOutcome::Dice([3, 3])).unwrap();
        assert!(g.board()[6].buildings.is_empty());
        assert_eq!(g.vp(1), 3);
    }

    #[test]
    fn evening_scores_roost_track_and_draws_bonus() {
        // Law 7.6: tre posatoi, 2 punti e una carta in più
        let mut g = eyrie_birdsong(Leader::Builder);
        place_buildings(&mut g, 6, 1, BuildingKind::Roost, 1);
        place_buildings(&mut g, 9, 1, BuildingKind::Roost, 1);
        g.current = 1;
        clear_hand(&mut g, 1);
        g.start(Step::Evening);
        assert_eq!(g.vp(1), 2);
        assert_eq!(g.hand(1).len(), 2);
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
