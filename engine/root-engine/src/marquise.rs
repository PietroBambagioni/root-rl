//! Marquise de Cat (Law 6). Le domande sono passi della pila in `state.rs` (`Marquise*`).

use crate::board::{Building, BuildingKind, Token, TokenKind, MAX_CLEARINGS};
use crate::cards::CardId;
use crate::map::Suit;
use crate::state::{Button, GameState, Step};

/// Law 6.3.1: guerrieri e legno della Marquise.
const WARRIORS: usize = 25;
const WOOD: usize = 8;
/// Bonus di pesca del tracciato dei reclutatori (scheda della fazione, dati del gioco):
/// lo spazio i si scopre quando ci sono più di i reclutatori sulla mappa.
const RECRUITER_DRAW: [u8; 6] = [0, 0, 1, 0, 1, 0];

/// Cosa piazza `Step::MarquisePlace`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Placement {
    /// Law 6.4: un legno per segheria.
    Wood,
    /// Law 6.5.3: un guerriero per reclutatore.
    Warrior,
}

/// Law 6.3.4: edifici iniziali, nell'ordine in cui il gioco chiede dove metterli.
pub(crate) const STARTING_BUILDINGS: [BuildingKind; 3] = [
    BuildingKind::Sawmill,
    BuildingKind::Workshop,
    BuildingKind::Recruiter,
];

impl GameState {
    /// Law 2.2.3–2.2.4: spazi liberi; le rovine occupano uno spazio.
    pub(crate) fn free_slots(&self, clearing: usize) -> usize {
        let c = &self.board[clearing];
        let used = c.buildings.len() + usize::from(c.ruin);
        usize::from(self.map.clearings[clearing].slots).saturating_sub(used)
    }

    /// Law 6.3.2: il Mastio va in un angolo qualsiasi.
    pub(crate) fn keep_options(&self) -> Vec<usize> {
        (0..self.board.len())
            .filter(|&c| self.map.clearings[c].corner)
            .collect()
    }

    /// Law 6.3.2–6.3.3: Mastio, poi un guerriero in ogni radura tranne l'angolo opposto.
    pub(crate) fn place_keep(&mut self, player: usize, keep: usize) {
        self.board[keep].tokens.push(Token {
            owner: player,
            kind: TokenKind::Keep,
        });
        let opposite = self.map.opposite_corner(keep);
        for c in (0..self.board.len()).filter(|&c| Some(c) != opposite) {
            self.board[c].warriors[player] += 1;
        }
    }

    /// Law 6.3.4: radura del Mastio e adiacenti, con uno spazio libero.
    pub(crate) fn starting_building_options(&self, keep: usize) -> Vec<usize> {
        let mut options: Vec<usize> = std::iter::once(keep)
            .chain(self.map.adjacent[keep].iter().copied())
            .filter(|&c| self.free_slots(c) > 0)
            .collect();
        options.sort_unstable();
        options
    }

    fn buildings_in(&self, player: usize, kind: BuildingKind, clearing: usize) -> u8 {
        self.board[clearing]
            .buildings
            .iter()
            .filter(|b| b.owner == player && b.kind == kind)
            .count() as u8
    }

    pub(crate) fn buildings_on_map(&self, player: usize, kind: BuildingKind) -> usize {
        (0..self.board.len())
            .map(|c| usize::from(self.buildings_in(player, kind, c)))
            .sum()
    }

    /// Law 1.5.3: i pezzi sono limitati; la riserva è quello che non è sulla mappa.
    fn supply(&self, player: usize, what: Placement) -> usize {
        let on_map: usize = match what {
            Placement::Wood => self
                .board
                .iter()
                .flat_map(|c| &c.tokens)
                .filter(|t| t.owner == player && t.kind == TokenKind::Wood)
                .count(),
            Placement::Warrior => self
                .board
                .iter()
                .map(|c| usize::from(c.warriors[player]))
                .sum(),
        };
        let total = match what {
            Placement::Wood => WOOD,
            Placement::Warrior => WARRIORS,
        };
        total.saturating_sub(on_map)
    }

    fn source_kind(what: Placement) -> BuildingKind {
        match what {
            Placement::Wood => BuildingKind::Sawmill,
            Placement::Warrior => BuildingKind::Recruiter,
        }
    }

    pub(crate) fn place_one(&mut self, player: usize, what: Placement, clearing: usize) {
        match what {
            Placement::Wood => self.board[clearing].tokens.push(Token {
                owner: player,
                kind: TokenKind::Wood,
            }),
            Placement::Warrior => self.board[clearing].warriors[player] += 1,
        }
    }

    /// Un pezzo per segheria o reclutatore. Se la riserva basta si piazzano tutti; altrimenti
    /// il giocatore sceglie dove mettere quelli che ci sono.
    pub(crate) fn start_placement(&mut self, player: usize, what: Placement) {
        let kind = Self::source_kind(what);
        let needed = self.buildings_on_map(player, kind);
        let supply = self.supply(player, what);
        if supply >= needed {
            for c in 0..self.board.len() {
                for _ in 0..self.buildings_in(player, kind, c) {
                    self.place_one(player, what, c);
                }
            }
        } else if supply > 0 {
            self.stack.push(Step::MarquisePlace {
                player,
                what,
                left: supply as u8,
                placed: [0; MAX_CLEARINGS],
            });
        }
    }

    /// Radure con segherie/reclutatori non ancora usati in questo piazzamento.
    pub(crate) fn placement_options(
        &self,
        player: usize,
        what: Placement,
        placed: &[u8; MAX_CLEARINGS],
    ) -> Vec<usize> {
        let kind = Self::source_kind(what);
        (0..self.board.len())
            .filter(|&c| self.buildings_in(player, kind, c) > placed[c])
            .collect()
    }

    pub(crate) fn bird_cards(&self, player: usize) -> Vec<CardId> {
        self.players[player]
            .hand
            .iter()
            .copied()
            .filter(|&c| self.cards.cards[usize::from(c)].suit == Suit::Bird)
            .collect()
    }

    /// Law 6.5: prima il crafting, poi fino a tre azioni più una per uccello speso.
    pub(crate) fn marquise_daylight_buttons(&self, player: usize) -> Vec<Button> {
        let t = &self.turn_state;
        let mut buttons = Vec::new();
        if !t.acted && !t.crafted && !self.craftable(player).is_empty() {
            buttons.push(Button::Craft);
        }
        if t.actions > 0 {
            if self.can_battle(player) {
                buttons.push(Button::Battle);
            }
            if self.can_move(player) {
                buttons.push(Button::March);
            }
            // Law 6.5.3: una volta per turno; serve almeno un reclutatore e un guerriero
            if !t.recruited
                && self.buildings_on_map(player, BuildingKind::Recruiter) > 0
                && self.supply(player, Placement::Warrior) > 0
            {
                buttons.push(Button::Recruit);
            }
        }
        if !self.bird_cards(player).is_empty() {
            buttons.push(Button::SpendBird);
        }
        buttons
    }

    /// Law 6.6: una carta più i bonus scoperti sul tracciato dei reclutatori.
    pub(crate) fn marquise_evening_draw(&self) -> u8 {
        let recruiters = self.buildings_on_map(self.current, BuildingKind::Recruiter);
        1 + RECRUITER_DRAW.iter().take(recruiters).sum::<u8>()
    }

    pub(crate) fn place_building(&mut self, player: usize, kind: BuildingKind, clearing: usize) {
        self.board[clearing].buildings.push(Building {
            owner: player,
            kind,
        });
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use crate::board::Token;
    use crate::board::{BuildingKind, TokenKind};
    use crate::cards::CardDb;
    use crate::faction::Faction;
    use crate::map::Map;
    use crate::state::{Action, Button, Config, GameState, Pending, Question, Step};
    use crate::testutil::{clear_hand, give, place_buildings};

    fn marquise_vs_generic() -> GameState {
        let map = Map::from_json(include_str!("../../../data/maps/fall.json")).unwrap();
        let cards = CardDb::from_json(include_str!("../../../data/cards/base.json")).unwrap();
        let config = Config {
            factions: vec![Faction::Marquise, Faction::Generic],
            seed: 1,
        };
        let mut g = GameState::new(Arc::new(map), Arc::new(cards), config).unwrap();
        let outcome = g.sample_chance().unwrap();
        g.resolve_chance(outcome).unwrap();
        g
    }

    fn asks(g: &GameState, clearings: &[usize]) -> bool {
        g.pending()
            == &Pending::Decision {
                player: 0,
                question: Question::Clearing(clearings.to_vec()),
            }
    }

    /// Setup della partita a3fedc4c: Mastio in 11, segheria 11, officina 5, reclutatore 4.
    /// Restituisce la partita al Giorno della Marquise, con la mano vuota.
    fn set_up() -> GameState {
        let mut g = marquise_vs_generic();
        for c in [11, 11, 5, 4] {
            g.apply(Action::Clearing(c)).unwrap();
        }
        clear_hand(&mut g, 0);
        g.refresh();
        g
    }

    fn buttons(g: &GameState) -> Vec<Button> {
        match g.pending() {
            Pending::Decision {
                question: Question::Buttons(b),
                ..
            } => b.clone(),
            other => panic!("attesi bottoni, c'è {other:?}"),
        }
    }

    fn wood(g: &GameState, c: usize) -> usize {
        g.board()[c]
            .tokens
            .iter()
            .filter(|t| t.kind == TokenKind::Wood)
            .count()
    }

    fn press(g: &mut GameState, b: Button) {
        let i = buttons(g).iter().position(|&x| x == b).unwrap();
        g.apply(Action::Button(i)).unwrap();
    }

    #[test]
    fn birdsong_places_wood_at_each_sawmill() {
        // Law 6.4: la prima Alba arriva subito dopo il setup
        let g = set_up();
        assert_eq!(wood(&g, 11), 1);
        assert_eq!((0..12).map(|c| wood(&g, c)).sum::<usize>(), 1);
    }

    #[test]
    fn not_enough_wood_lets_the_marquise_choose() {
        // Law 1.5.3: 8 legni in tutto; 7 già sulla mappa, due segherie
        let mut g = set_up();
        place_buildings(&mut g, 7, 0, BuildingKind::Sawmill, 1);
        for _ in 0..6 {
            g.board[0].tokens.push(Token {
                owner: 0,
                kind: TokenKind::Wood,
            });
        }
        g.start(Step::Birdsong);
        assert!(asks(&g, &[7, 11]));
        g.apply(Action::Clearing(7)).unwrap();
        assert_eq!((wood(&g, 7), wood(&g, 11)), (1, 1));
    }

    #[test]
    fn three_actions_then_one_more_per_bird() {
        // Law 6.5
        let mut g = set_up();
        assert_eq!(
            buttons(&g),
            vec![Button::EndDaylight, Button::March, Button::Recruit]
        );
        press(&mut g, Button::Recruit);
        assert_eq!(g.board()[4].warriors[0], 2);
        // Law 6.5.3: una volta per turno
        assert_eq!(buttons(&g), vec![Button::EndDaylight, Button::March]);
        for _ in 0..2 {
            press(&mut g, Button::March);
            g.apply(Action::Clearing(4)).unwrap();
            g.apply(Action::Clearing(0)).unwrap(); // 4 è adiacente a 0, 5, 11
            g.apply(Action::Number(1)).unwrap();
            // secondo movimento facoltativo
            assert!(g.legal_actions().contains(&Action::Pass));
            g.apply(Action::Pass).unwrap();
        }
        assert_eq!(buttons(&g), vec![Button::EndDaylight]);
        let bird = give(&mut g, 0, "bird_armorers");
        g.refresh();
        assert_eq!(buttons(&g), vec![Button::EndDaylight, Button::SpendBird]);
        press(&mut g, Button::SpendBird);
        g.apply(Action::Card(bird)).unwrap();
        assert!(g.discard().contains(&bird));
        assert_eq!(buttons(&g), vec![Button::EndDaylight, Button::March]);
    }

    #[test]
    fn crafting_comes_before_actions() {
        // Law 6.5: officina in 5 (volpe); Anvil costa una volpe
        let mut g = set_up();
        give(&mut g, 0, "fox_anvil");
        g.refresh();
        assert_eq!(buttons(&g)[1], Button::Craft);
        press(&mut g, Button::Recruit);
        assert!(!buttons(&g).contains(&Button::Craft));
    }

    #[test]
    fn recruit_with_short_supply_lets_the_marquise_choose() {
        // Law 1.5.3: 25 guerrieri; 24 già sulla mappa, due reclutatori
        let mut g = set_up();
        place_buildings(&mut g, 10, 0, BuildingKind::Recruiter, 1);
        g.board[0].warriors[0] += 24 - 11;
        press(&mut g, Button::Recruit);
        assert!(asks(&g, &[4, 10]));
        g.apply(Action::Clearing(10)).unwrap();
        assert_eq!(
            (g.board()[4].warriors[0], g.board()[10].warriors[0]),
            (1, 2)
        );
    }

    #[test]
    fn evening_draws_one_plus_recruiter_bonus() {
        // Law 6.6: con tre reclutatori si scopre il primo bonus (dati del gioco)
        let mut g = set_up();
        place_buildings(&mut g, 9, 0, BuildingKind::Recruiter, 2);
        press(&mut g, Button::EndDaylight);
        assert_eq!(g.hand(0).len(), 2);
        assert_eq!(g.current_player(), 1);
    }

    #[test]
    fn setup_as_in_oracle_game_a3fedc4c() {
        // Law 6.3; scelte e opzioni della partita dell'oracolo a3fedc4c (Autunno)
        let mut g = marquise_vs_generic();
        assert_eq!(g.hand(0).len(), 3); // Law 5.1.3: le mani prima del setup delle fazioni
        assert!(asks(&g, &[0, 2, 8, 11]));
        g.apply(Action::Clearing(11)).unwrap();
        // Law 6.3.3: guarnigione ovunque tranne l'angolo opposto (2)
        let garrison: Vec<u8> = g.board().iter().map(|c| c.warriors[0]).collect();
        assert_eq!(garrison, [1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1]);
        assert_eq!(g.board()[11].tokens[0].kind, TokenKind::Keep);
        // Law 6.3.4: segheria, officina, reclutatore tra il Mastio e le adiacenti
        assert!(asks(&g, &[4, 5, 10, 11]));
        g.apply(Action::Clearing(11)).unwrap();
        assert!(asks(&g, &[4, 5, 10])); // 11 ha un solo spazio
        g.apply(Action::Clearing(5)).unwrap();
        assert!(asks(&g, &[4, 10])); // 5: due spazi, uno con la rovina (Law 2.2.4)
        g.apply(Action::Clearing(4)).unwrap();
        let kind = |c: usize| g.board()[c].buildings[0].kind;
        assert_eq!(
            [kind(11), kind(5), kind(4)],
            [
                BuildingKind::Sawmill,
                BuildingKind::Workshop,
                BuildingKind::Recruiter
            ]
        );
        // setup finito: comincia il turno della Marquise
        assert_eq!(g.current_player(), 0);
        assert!(matches!(
            g.pending(),
            Pending::Decision {
                player: 0,
                question: Question::Buttons(_)
            }
        ));
    }
}
