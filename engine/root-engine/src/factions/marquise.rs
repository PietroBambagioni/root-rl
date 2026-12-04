//! Marquise de Cat (Law 6). Le domande sono passi della pila in `state.rs` (`Marquise*`).

use crate::board::{Building, BuildingKind, Token, TokenKind, MAX_CLEARINGS};
use crate::cards::CardId;
use crate::factions::Faction;
use crate::map::Suit;
use crate::state::{Button, GameState, Step};

/// Law 6.3.1: guerrieri e legno della Marquise.
const WARRIORS: usize = 25;
const WOOD: usize = 8;
/// Bonus di pesca del tracciato dei reclutatori (scheda della fazione, dati del gioco):
/// lo spazio i si scopre quando ci sono più di i reclutatori sulla mappa.
pub(crate) const RECRUITER_DRAW: [u8; 6] = [0, 0, 1, 0, 1, 0];
/// Tracciati degli edifici (Law 6.5.4.II–III, scheda della fazione; valori dai dati del gioco).
/// L'indice è il numero di edifici di quel tipo già sulla mappa.
pub(crate) const BUILD_COST: [u8; 6] = [0, 1, 2, 3, 3, 4];
pub(crate) const SAWMILL_VP: [u8; 6] = [0, 1, 2, 3, 4, 5];
pub(crate) const WORKSHOP_VP: [u8; 6] = [0, 2, 2, 3, 4, 5];
pub(crate) const RECRUITER_VP: [u8; 6] = [0, 1, 2, 3, 3, 4];
/// Edifici iniziali, nell'ordine dei bottoni del gioco.
const BUILDING_KINDS: [BuildingKind; 3] = STARTING_BUILDINGS;

/// Cosa piazza `Step::MarquisePlace`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Placement {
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
    pub(crate) fn supply(&self, player: usize, what: Placement) -> usize {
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
    /// il giocatore sceglie dove mettere quelli che ci sono. Law V.6.2: niente nella Terra
    /// bruciata, dove possono restare gli edifici del partner di coalizione.
    pub(crate) fn start_placement(&mut self, player: usize, what: Placement) {
        let kind = Self::source_kind(what);
        let placeable: Vec<usize> = (0..self.board.len())
            .filter(|&c| self.can_place(player, c))
            .collect();
        let needed: usize = placeable
            .iter()
            .map(|&c| usize::from(self.buildings_in(player, kind, c)))
            .sum();
        let supply = self.supply(player, what);
        if supply >= needed {
            for c in placeable {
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
            .filter(|&c| self.can_place(player, c))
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
        // Law 6.5: anche in più volte, finché non si prende la prima azione
        if !t.acted && !self.craftable(player).is_empty() {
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
            if !self.build_clearings(player).is_empty() {
                buttons.push(Button::Build);
            }
            if !self.overwork_cards(player).is_empty() {
                buttons.push(Button::Overwork);
            }
        }
        if !self.bird_cards(player).is_empty() {
            buttons.push(Button::SpendBird);
        }
        buttons
    }

    pub(crate) fn wood_in(&self, player: usize, clearing: usize) -> u8 {
        self.board[clearing]
            .tokens
            .iter()
            .filter(|t| t.owner == player && t.kind == TokenKind::Wood)
            .count() as u8
    }

    /// Law 6.5.4.II: la radura scelta e quelle collegate attraverso radure governate.
    pub(crate) fn ruled_component(&self, player: usize, start: usize) -> Vec<usize> {
        let mut seen = vec![false; self.board.len()];
        let mut todo = vec![start];
        seen[start] = true;
        while let Some(c) = todo.pop() {
            for &n in &self.map.adjacent[c] {
                if !seen[n] && self.ruler(n) == Some(player) {
                    seen[n] = true;
                    todo.push(n);
                }
            }
        }
        (0..self.board.len()).filter(|&c| seen[c]).collect()
    }

    fn reachable_wood(&self, player: usize, clearing: usize) -> usize {
        self.ruled_component(player, clearing)
            .into_iter()
            .map(|c| usize::from(self.wood_in(player, c)))
            .sum()
    }

    /// Prossimo spazio del tracciato: None se il tracciato è vuoto (6 edifici sulla mappa).
    fn next_track_space(&self, player: usize, kind: BuildingKind) -> Option<usize> {
        let on_map = self.buildings_on_map(player, kind);
        (on_map < BUILD_COST.len()).then_some(on_map)
    }

    /// Law 6.5.4.I: tipi che si possono costruire nella radura (tracciato e legno).
    pub(crate) fn buildable_kinds(&self, player: usize, clearing: usize) -> Vec<BuildingKind> {
        let wood = self.reachable_wood(player, clearing);
        BUILDING_KINDS
            .into_iter()
            .filter(|&k| {
                self.next_track_space(player, k)
                    .is_some_and(|i| usize::from(BUILD_COST[i]) <= wood)
            })
            .collect()
    }

    /// Law 6.5.4.I: radure governate con uno spazio libero e qualcosa di costruibile.
    pub(crate) fn build_clearings(&self, player: usize) -> Vec<usize> {
        (0..self.board.len())
            .filter(|&c| self.ruler(c) == Some(player) && self.free_slots(c) > 0)
            // Law V.6.2: niente edifici nella Terra bruciata
            .filter(|&c| self.can_place(player, c))
            .filter(|&c| !self.buildable_kinds(player, c).is_empty())
            .collect()
    }

    /// Law 6.5.4.II–III: piazza l'edificio, segna i punti dello spazio scoperto e avvia il
    /// pagamento del legno.
    pub(crate) fn build(&mut self, player: usize, clearing: usize, kind: BuildingKind) {
        let Some(space) = self.next_track_space(player, kind) else {
            unreachable!("tipo offerto con il tracciato vuoto");
        };
        let vp = match kind {
            BuildingKind::Sawmill => SAWMILL_VP[space],
            BuildingKind::Workshop => WORKSHOP_VP[space],
            BuildingKind::Recruiter => RECRUITER_VP[space],
            BuildingKind::Roost | BuildingKind::Base(_) => {
                unreachable!("la Marquise costruisce solo i suoi edifici")
            }
        };
        // piazzare prima di pagare non cambia le radure governate: l'edificio rafforza solo
        // il governo della radura scelta
        let cost = BUILD_COST[space];
        self.place_building(player, kind, clearing);
        self.score(player, u32::from(vp));
        if cost > 0 {
            self.stack.push(Step::MarquisePayWood {
                player,
                clearing,
                left: cost,
            });
        }
    }

    /// Radure da cui togliere il prossimo legno; vuoto se la scelta non conta (si tolgono
    /// tutti i legni raggiungibili, o sono tutti in una radura).
    pub(crate) fn wood_payment_choices(
        &self,
        player: usize,
        clearing: usize,
        left: u8,
    ) -> Vec<usize> {
        let sources: Vec<usize> = self
            .ruled_component(player, clearing)
            .into_iter()
            .filter(|&c| self.wood_in(player, c) > 0)
            .collect();
        let total: usize = sources
            .iter()
            .map(|&c| usize::from(self.wood_in(player, c)))
            .sum();
        if total <= usize::from(left) || sources.len() == 1 {
            Vec::new()
        } else {
            sources
        }
    }

    pub(crate) fn remove_wood(&mut self, player: usize, clearing: usize) {
        let tokens = &mut self.board[clearing].tokens;
        let Some(i) = tokens
            .iter()
            .position(|t| t.owner == player && t.kind == TokenKind::Wood)
        else {
            unreachable!("legno tolto da una radura che non ne ha");
        };
        tokens.remove(i);
    }

    /// Paga senza chiedere: tutto il legno raggiungibile o `left` legni dall'unica radura.
    pub(crate) fn pay_wood_auto(&mut self, player: usize, clearing: usize, left: u8) {
        let mut left = left;
        for c in self.ruled_component(player, clearing) {
            while left > 0 && self.wood_in(player, c) > 0 {
                self.remove_wood(player, c);
                left -= 1;
            }
        }
    }

    /// Law 6.5.5: carte che corrispondono a una radura con segheria (uccelli jolly, 2.1.1).
    pub(crate) fn overwork_cards(&self, player: usize) -> Vec<CardId> {
        if self.supply(player, Placement::Wood) == 0 {
            return Vec::new();
        }
        self.players[player]
            .hand
            .iter()
            .copied()
            .filter(|&card| !self.overwork_clearings(player, card).is_empty())
            .collect()
    }

    pub(crate) fn overwork_clearings(&self, player: usize, card: CardId) -> Vec<usize> {
        let suit = self.cards.cards[usize::from(card)].suit;
        (0..self.board.len())
            .filter(|&c| self.buildings_in(player, BuildingKind::Sawmill, c) > 0)
            .filter(|&c| suit == Suit::Bird || self.map.clearings[c].suit == Some(suit))
            // Law V.6.2: niente legno nella Terra bruciata
            .filter(|&c| self.can_place(player, c))
            .collect()
    }

    pub(crate) fn keep_clearing(&self, player: usize) -> Option<usize> {
        (0..self.board.len()).find(|&c| {
            self.board[c]
                .tokens
                .iter()
                .any(|t| t.owner == player && t.kind == TokenKind::Keep)
        })
    }

    /// Reazioni alla rimozione di guerrieri. Law 6.2.3: Ospedali da campo della Marquise,
    /// se il Mastio è sulla mappa.
    pub(crate) fn warriors_removed(&mut self, player: usize, clearing: usize, n: u8) {
        if self.players[player].faction == Faction::Marquise && self.keep_clearing(player).is_some()
        {
            self.stack.push(Step::FieldHospital {
                player,
                clearing,
                warriors: n,
            });
        }
    }

    /// Carte che corrispondono alla radura (uccelli jolly, Law 2.1.1).
    pub(crate) fn matching_cards(&self, player: usize, clearing: usize) -> Vec<CardId> {
        let suit = self.map.clearings[clearing].suit;
        self.players[player]
            .hand
            .iter()
            .copied()
            .filter(|&id| {
                let s = self.cards.cards[usize::from(id)].suit;
                s == Suit::Bird || Some(s) == suit
            })
            .collect()
    }

    /// Law 6.2.3: i guerrieri tolti tornano nella radura del Mastio invece che nella riserva.
    pub(crate) fn field_hospital(&mut self, player: usize, card: CardId, warriors: u8) {
        let Some(keep) = self.keep_clearing(player) else {
            unreachable!("Ospedali da campo offerti senza Mastio");
        };
        self.play_card(player, card);
        self.board[keep].warriors[player] += warriors;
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

    use super::BUILDING_KINDS;
    use crate::board::{BuildingKind, TokenKind};
    use crate::board::{Piece, Token};
    use crate::cards::CardDb;
    use crate::factions::Faction;
    use crate::map::Map;
    use crate::state::{
        Action, Button, Chance, ChanceOutcome, Config, GameState, Pending, Question, Step,
    };
    use crate::testutil::{clear_hand, give, place_buildings};

    fn marquise_vs_generic() -> GameState {
        let map = Map::from_json(include_str!("../../../../data/maps/fall.json")).unwrap();
        let cards = CardDb::from_json(include_str!("../../../../data/cards/base.json")).unwrap();
        let config = Config {
            factions: vec![Faction::Marquise, Faction::Generic],
            seed: 1,
            random_suits: false,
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
            vec![
                Button::EndDaylight,
                Button::March,
                Button::Recruit,
                Button::Build
            ]
        );
        press(&mut g, Button::Recruit);
        assert_eq!(g.board()[4].warriors[0], 2);
        // Law 6.5.3: una volta per turno
        assert_eq!(
            buttons(&g),
            vec![Button::EndDaylight, Button::March, Button::Build]
        );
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
        assert_eq!(
            buttons(&g),
            vec![Button::EndDaylight, Button::March, Button::Build]
        );
    }

    #[test]
    fn build_in_a_ruled_clearing_scores_the_track_and_pays_wood() {
        // Law 6.5.4: un legno in 11 (Alba); le radure governate con spazio libero
        let mut g = set_up();
        press(&mut g, Button::Build);
        assert!(asks(&g, &[0, 1, 3, 4, 6, 7, 8, 9, 10]));
        g.apply(Action::Clearing(10)).unwrap();
        // tutti e tre costano 1 (secondo spazio dei tracciati)
        assert_eq!(
            g.legal_actions(),
            BUILDING_KINDS
                .iter()
                .map(|&k| Action::Piece(Piece::Building(k)))
                .collect::<Vec<_>>()
        );
        g.apply(Action::Piece(Piece::Building(BuildingKind::Workshop)))
            .unwrap();
        assert_eq!(g.vp(0), 2); // officina: 2 punti al secondo spazio
        assert_eq!(wood(&g, 11), 0);
        assert_eq!(g.board()[10].buildings_of(0), 1);
    }

    #[test]
    fn wood_must_be_connected_through_ruled_clearings() {
        // Law 6.5.4.II: 11 è isolata se il nemico governa 4, 5 e 10
        let mut g = set_up();
        for c in [4, 5, 10] {
            g.board[c].warriors[1] = 3;
        }
        g.refresh();
        assert!(!buttons(&g).contains(&Button::Build));
        g.board[0].tokens.push(Token {
            owner: 0,
            kind: TokenKind::Wood,
        });
        g.refresh();
        press(&mut g, Button::Build);
        // il legno in 0 raggiunge solo 0, 1, 3: 2 e 5 non sono governate
        assert!(asks(&g, &[0, 1, 3]));
    }

    #[test]
    fn marquise_chooses_which_wood_to_pay_when_it_matters() {
        let mut g = set_up();
        g.board[10].tokens.push(Token {
            owner: 0,
            kind: TokenKind::Wood,
        });
        g.refresh();
        press(&mut g, Button::Build);
        g.apply(Action::Clearing(9)).unwrap();
        g.apply(Action::Piece(Piece::Building(BuildingKind::Sawmill)))
            .unwrap();
        assert!(asks(&g, &[10, 11]));
        g.apply(Action::Clearing(10)).unwrap();
        assert_eq!((wood(&g, 10), wood(&g, 11)), (0, 1));
        assert_eq!(g.vp(0), 1);
    }

    #[test]
    fn full_track_or_too_little_wood_hides_the_building() {
        // Law 6.5.4.I: sei segherie sulla mappa; il terzo reclutatore costa 2
        let mut g = set_up();
        place_buildings(&mut g, 6, 0, BuildingKind::Sawmill, 3);
        place_buildings(&mut g, 7, 0, BuildingKind::Sawmill, 2);
        place_buildings(&mut g, 9, 0, BuildingKind::Recruiter, 1);
        assert_eq!(g.buildable_kinds(0, 10), vec![BuildingKind::Workshop]);
    }

    #[test]
    fn overwork_spends_a_matching_card_for_wood_at_a_sawmill() {
        // Law 6.5.5: segheria in 11 (coniglio); uccelli jolly
        let mut g = set_up();
        give(&mut g, 0, "fox_anvil");
        let rabbit = give(&mut g, 0, "bunny_roottea");
        g.refresh();
        press(&mut g, Button::Overwork);
        assert_eq!(g.legal_actions(), vec![Action::Card(rabbit)]);
        g.apply(Action::Card(rabbit)).unwrap();
        // come nel gioco: scartata prima della radura
        assert!(g.discard().contains(&rabbit));
        assert!(asks(&g, &[11]));
        g.apply(Action::Clearing(11)).unwrap();
        assert_eq!(wood(&g, 11), 2);
        assert_eq!(g.turn_state.actions, 2);
    }

    /// Il giocatore 1 attacca la Marquise in 0 (volpe) con due guerrieri; tira 2 e 0.
    fn lose_one_warrior_in_0(g: &mut GameState) {
        g.board[0].warriors[1] = 2;
        g.start(Step::BattleClearing { attacker: 1 });
        g.apply(Action::Clearing(0)).unwrap();
        g.apply(Action::Player(0)).unwrap();
        g.resolve_chance(ChanceOutcome::Dice([2, 0])).unwrap();
    }

    #[test]
    fn field_hospitals_return_removed_warriors_to_the_keep() {
        // Law 6.2.3: Mastio in 11; carta del seme della radura (volpe) o uccello
        let mut g = set_up();
        let fox = give(&mut g, 0, "fox_anvil");
        give(&mut g, 0, "mouse_crossbow");
        lose_one_warrior_in_0(&mut g);
        assert_eq!(g.board()[0].warriors[0], 0);
        assert_eq!(
            g.pending(),
            &Pending::Decision {
                player: 0,
                question: Question::Card {
                    cards: vec![fox],
                    optional: true
                }
            }
        );
        g.apply(Action::Card(fox)).unwrap();
        assert_eq!(g.board()[11].warriors[0], 2);
        assert!(g.discard().contains(&fox));
    }

    #[test]
    fn a_favor_asks_field_hospitals_clearing_by_clearing() {
        // Favore delle volpi (Autunno: volpe 0, 5, 7, 10). Come nel gioco, si toglie una radura
        // alla volta e gli Ospedali da campo (Law 6.2.3) si chiedono prima della radura dopo
        let mut g = set_up();
        let fox = give(&mut g, 0, "fox_anvil");
        let favor = give(&mut g, 1, "fox_favorofthefoxes");
        for (c, w) in [(0, 1), (5, 2), (7, 0), (10, 1)] {
            g.board[c].warriors[0] = w;
        }
        let pieces_in_5 = g.board[5].buildings.len() + g.board[5].tokens.len();
        assert!(pieces_in_5 > 0);
        assert!(g.favor(1, favor));
        g.refresh();
        // Law 1.1.3: l'ordine delle radure lo sceglie chi gioca il Favore
        let order = |options: Vec<usize>| Pending::Decision {
            player: 1,
            question: Question::Clearing(options),
        };
        assert_eq!(g.pending(), &order(vec![0, 5, 10]));
        g.apply(Action::Clearing(0)).unwrap();
        let hospital = Pending::Decision {
            player: 0,
            question: Question::Card {
                cards: vec![fox],
                optional: true,
            },
        };
        assert_eq!(g.pending(), &hospital);
        assert_eq!(g.board()[0].warriors[0], 0);
        assert_eq!(g.board()[5].warriors[0], 2);
        assert_eq!(g.vp(1), 0);
        g.apply(Action::Pass).unwrap();
        assert_eq!(g.pending(), &order(vec![5, 10]));
        g.apply(Action::Clearing(5)).unwrap();
        assert_eq!(g.pending(), &hospital);
        assert_eq!(g.board()[5].warriors[0], 0);
        assert!(g.board()[5].buildings.is_empty() && g.board()[5].tokens.is_empty());
        assert_eq!(g.vp(1), pieces_in_5 as u32);
        assert_eq!(g.board()[10].warriors[0], 1);
        g.apply(Action::Card(fox)).unwrap();
        assert_eq!(g.board()[11].warriors[0], 3);
        // senza carte non si chiede più nulla: il Favore finisce
        assert_eq!(g.board()[10].warriors[0], 0);
        assert_ne!(g.pending(), &hospital);
    }

    #[test]
    fn an_ambush_removing_the_keep_leaves_no_field_hospitals() {
        // Law 4.3.1.II e 4.3.6: due colpi d'imboscata, il guerriero e poi il Mastio (Autunno 11,
        // coniglio); Law 1.5.4: tolti tutti i pezzi, gli Ospedali (6.2.3) non hanno più Mastio
        let mut g = set_up();
        g.board[11].buildings.retain(|b| b.owner != 0);
        g.board[11].tokens.retain(|t| t.kind == TokenKind::Keep);
        g.board[11].warriors[..2].copy_from_slice(&[1, 1]);
        let cobbler = give(&mut g, 0, "bunny_cobbler");
        let ambush = give(&mut g, 1, "bunny_ambush");
        g.start(Step::BattleClearing { attacker: 0 });
        g.apply(Action::Clearing(11)).unwrap();
        g.apply(Action::Player(1)).unwrap();
        g.apply(Action::Card(ambush)).unwrap();
        assert_eq!(g.keep_clearing(0), None);
        assert_eq!(g.board()[11].warriors[0], 0);
        assert!(!matches!(
            g.pending(),
            Pending::Decision {
                player: 0,
                question: Question::Card { .. }
            }
        ));
        assert_eq!(g.hand(0), &[cobbler]);
    }

    #[test]
    fn field_hospitals_are_optional_and_need_the_keep() {
        let mut g = set_up();
        give(&mut g, 0, "fox_anvil");
        lose_one_warrior_in_0(&mut g);
        g.apply(Action::Pass).unwrap();
        assert_eq!(g.board()[11].warriors[0], 1);
        // senza Mastio non si chiede nulla
        let mut g = set_up();
        give(&mut g, 0, "fox_anvil");
        g.board[11].tokens.retain(|t| t.kind != TokenKind::Keep);
        lose_one_warrior_in_0(&mut g);
        assert!(matches!(
            g.pending(),
            Pending::Decision {
                question: Question::Buttons(_),
                ..
            }
        ));
    }

    #[test]
    fn tax_collector_draws_before_field_hospitals() {
        // come nel gioco: la carta pescata con l'Esattore serve già per gli Ospedali da campo
        let mut g = set_up();
        crate::rules::effects::tests::craft_for(&mut g, 0, crate::rules::effects::TAX_COLLECTOR);
        let i = g
            .deck
            .iter()
            .position(|&c| g.cards.cards[usize::from(c)].suit == crate::map::Suit::Bird)
            .unwrap();
        g.deck.swap(0, i);
        let bird = g.deck[0];
        g.refresh();
        press(&mut g, Button::TaxCollector);
        g.apply(Action::Clearing(11)).unwrap();
        assert_eq!(g.legal_actions(), vec![Action::Card(bird), Action::Pass]);
        g.apply(Action::Card(bird)).unwrap();
        assert_eq!(g.board()[11].warriors[0], 1);
    }

    #[test]
    fn field_hospitals_come_after_the_battle_and_need_the_keep() {
        // Law 6.2.3 e 4.3.6: le reazioni alla rimozione si risolvono a battaglia finita; se il
        // Mastio cade nella stessa battaglia non c'è più dove tornare
        let mut g = set_up();
        give(&mut g, 0, "bird_crossbow");
        g.board[11].warriors = [1, 3, 0, 0, 0];
        g.start(Step::BattleClearing { attacker: 1 });
        g.apply(Action::Clearing(11)).unwrap();
        g.apply(Action::Player(0)).unwrap();
        g.resolve_chance(ChanceOutcome::Dice([2, 0])).unwrap();
        let keep = Action::Piece(Piece::Token(TokenKind::Keep));
        assert!(g.legal_actions().contains(&keep), "{:?}", g.legal_actions());
        g.apply(keep).unwrap();
        assert!(g.keep_clearing(0).is_none());
        assert!(
            !matches!(
                g.pending(),
                Pending::Decision {
                    player: 0,
                    question: Question::Card { .. }
                }
            ),
            "{:?}",
            g.pending()
        );
    }

    #[test]
    fn field_hospitals_after_an_ambush_come_before_the_roll() {
        // Law 6.2.3 e 4.3.1.II: la Marquise attacca in 1 (coniglio) con 3 guerrieri
        let mut g = set_up();
        g.board[1].warriors = [3, 1, 0, 0, 0];
        let rabbit = give(&mut g, 0, "bunny_roottea");
        give(&mut g, 1, "bunny_ambush");
        g.refresh();
        press(&mut g, Button::Battle);
        g.apply(Action::Clearing(1)).unwrap();
        g.apply(Action::Player(1)).unwrap();
        let ambush = g.hand(1)[g.hand(1).len() - 1];
        g.apply(Action::Card(ambush)).unwrap();
        // niente da sventare: due guerrieri tolti, Ospedali da campo prima dei dadi
        assert_eq!(g.board()[1].warriors[0], 1);
        assert_eq!(g.legal_actions(), vec![Action::Card(rabbit), Action::Pass]);
        g.apply(Action::Card(rabbit)).unwrap();
        assert_eq!(g.board()[11].warriors[0], 3);
        assert_eq!(g.pending(), &Pending::Chance(Chance::BattleDice));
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
    fn crafting_can_resume_until_the_first_action() {
        // Law 6.5: il crafting viene prima delle azioni, anche in più volte (es. dopo una carta
        // pescata con l'Esattore); officine volpe in 5 e 0
        let mut g = set_up();
        place_buildings(&mut g, 0, 0, BuildingKind::Workshop, 1);
        let anvil = give(&mut g, 0, "fox_anvil");
        g.refresh();
        press(&mut g, Button::Craft);
        g.apply(Action::Card(anvil)).unwrap();
        // Law 4.1.1: due radure volpe, l'officina la sceglie la Marquise
        g.apply(Action::Clearing(0)).unwrap();
        assert!(!buttons(&g).contains(&Button::Craft));
        give(&mut g, 0, "mouse_crossbow");
        g.refresh();
        assert!(buttons(&g).contains(&Button::Craft));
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
