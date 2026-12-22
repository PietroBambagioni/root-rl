//! Punti, vittoria (Law 3.1) e carte Dominio (Law 3.3).

use crate::cards::CardId;
use crate::factions::Faction;
use crate::map::Suit;
use crate::state::{Button, GameState};

/// Law 3.1: punti per vincere.
const WIN_VP: u32 = 30;
/// Law 3.3.1: punti minimi per attivare una carta Dominio.
const DOMINANCE_MIN_VP: u32 = 10;
/// Law 3.3.1.I: radure del seme da governare.
const DOMINANCE_CLEARINGS: usize = 3;
/// Law 9.2.8: giocatori minimi per una coalizione.
const COALITION_MIN_PLAYERS: usize = 4;

impl GameState {
    /// Assegna punti. Law 3.3.1: con un Dominio attivo non si segnano più punti.
    pub(crate) fn score(&mut self, player: usize, vp: u32) {
        let p = &mut self.players[player];
        if p.dominance.is_none() {
            p.vp += vp;
        }
    }

    /// Toglie punti, senza scendere sotto zero. Law 3.3.1: con un Dominio attivo il segnalino
    /// non è sul tracciato, quindi non se ne perdono.
    pub(crate) fn lose_vp(&mut self, player: usize, vp: u32) {
        let p = &mut self.players[player];
        if p.dominance.is_none() {
            p.vp = p.vp.saturating_sub(vp);
        }
    }

    /// Law 3.1 e 3.1.1: chi ha almeno 30 punti; a parità vince il più vicino in senso orario
    /// al giocatore di turno, lui compreso.
    pub(crate) fn points_winner(&self) -> Option<usize> {
        let n = self.players.len();
        (0..n).map(|k| (self.current + k) % n).find(|&p| {
            let p = &self.players[p];
            p.dominance.is_none() && p.vp >= WIN_VP
        })
    }

    /// Il vincitore e i Vagabondi in coalizione con lui (Law 9.2.8).
    pub(crate) fn winners(&self, winner: usize) -> Vec<usize> {
        let mut winners = vec![winner];
        winners.extend((0..self.players.len()).filter(|&p| {
            self.players[p]
                .state
                .vagabond()
                .is_some_and(|v| v.coalition == Some(winner))
        }));
        winners
    }

    /// Law 3.3.1.I–II: condizione di vittoria del Dominio attivo, all'inizio dell'Alba.
    pub(crate) fn dominance_win(&self, player: usize) -> bool {
        let Some(card) = self.players[player].dominance else {
            return false;
        };
        // Law 9.2.8: il Dominio del Vagabondo è una coalizione
        if self.players[player].faction == Faction::Vagabond {
            return false;
        }
        let rules = |c: usize| self.ruler(c) == Some(player);
        match self.cards.cards[usize::from(card)].suit {
            Suit::Bird => self
                .map
                .opposite_corners
                .iter()
                .any(|&[a, b]| rules(a) && rules(b)),
            suit => {
                (0..self.board.len())
                    .filter(|&c| self.map.clearings[c].suit == Some(suit) && rules(c))
                    .count()
                    >= DOMINANCE_CLEARINGS
            }
        }
    }

    pub(crate) fn dominance_in_hand(&self, player: usize) -> Vec<CardId> {
        let p = &self.players[player];
        p.hand
            .iter()
            .copied()
            .filter(|&c| self.cards.cards[usize::from(c)].dominance)
            .collect()
    }

    /// Law 3.3.4: carte della mano spendibili per prendere `target`. Gli uccelli sono jolly
    /// (Law 2.1.1), ma il Dominio uccello si prende solo con un uccello.
    pub(crate) fn spendable_for(&self, player: usize, target: CardId) -> Vec<CardId> {
        let want = self.cards.cards[usize::from(target)].suit;
        self.players[player]
            .hand
            .iter()
            .copied()
            .filter(|&c| {
                let suit = self.cards.cards[usize::from(c)].suit;
                suit == want || suit == Suit::Bird
            })
            .collect()
    }

    pub(crate) fn takeable_dominance(&self, player: usize) -> Vec<CardId> {
        self.available_dominance
            .iter()
            .copied()
            .filter(|&t| !self.spendable_for(player, t).is_empty())
            .collect()
    }

    /// Opzioni del Dominio nel Giorno (anche fra le carte del Decreto dell'Eyrie).
    pub(crate) fn dominance_buttons(&self, player: usize) -> Vec<Button> {
        let p = &self.players[player];
        let mut buttons = Vec::new();
        // Law 3.3.1: almeno 10 punti, e il Dominio attivato non si sostituisce (3.3.2)
        // Law 9.2.8: il Vagabondo lo attiva solo per una coalizione, con 4 o più giocatori
        if p.dominance.is_none()
            && (p.faction != Faction::Vagabond
                || (self.players.len() >= COALITION_MIN_PLAYERS
                    && !self.coalition_partners(player).is_empty()))
            && p.vp >= DOMINANCE_MIN_VP
            && !self.dominance_in_hand(player).is_empty()
        {
            buttons.push(Button::ActivateDominance);
        }
        // Law 3.3.4
        if !self.takeable_dominance(player).is_empty() {
            buttons.push(Button::TakeDominance);
        }
        buttons
    }

    /// Opzioni comuni del Giorno e azioni di fazione. La prima chiude il Giorno (per l'Eyrie
    /// passa al Decreto, Law 7.5.2).
    pub(crate) fn daylight_buttons(&self, player: usize) -> Vec<Button> {
        let p = &self.players[player];
        let mut buttons = vec![if p.faction == Faction::Eyrie {
            Button::ResolveDecree
        } else {
            Button::EndDaylight
        }];
        buttons.extend(self.dominance_buttons(player));
        if p.faction == Faction::Marquise {
            buttons.extend(self.marquise_daylight_buttons(player));
        }
        if p.faction == Faction::Alliance {
            buttons.extend(self.alliance_daylight_buttons(player));
        }
        if p.faction == Faction::Vagabond {
            buttons.extend(self.vagabond_daylight_buttons(player));
        }
        buttons.extend(self.expansion_daylight_buttons(player));
        if self.tax_collector_usable(player) {
            buttons.push(Button::TaxCollector);
        }
        if self.open_path_usable(player) {
            buttons.push(Button::OpenPath);
        }
        if self.codebreakers_usable(player) {
            buttons.push(Button::Codebreakers);
        }
        if self.can_expose(player) {
            buttons.push(Button::Expose);
        }
        // Law 7.5.1: l'Eyrie fabbrica prima di risolvere il Decreto, anche in più volte (come
        // nel gioco, fra un'abilità e l'altra); ogni posatoio una volta sola (4.1.1)
        if p.faction == Faction::Eyrie && !self.craftable(player).is_empty() {
            buttons.push(Button::Craft);
        }
        buttons
    }
}

#[cfg(test)]
mod tests {
    use crate::board::BuildingKind;
    use crate::rules::effects::tests::craft_for;
    use crate::rules::effects::BETTER_BURROW_BANK;
    use crate::state::{Action, Button, ChanceOutcome, GameState, Pending, Question, Step};
    use crate::testutil::{card, clear_hand, game, give, place_buildings};

    // Mappa Autunno: volpe 0, 5, 7, 10; angoli opposti (0, 8) e (2, 11)

    /// Termina il Giorno di ogni giocatore finché non torna a `player`.
    fn pass_until(g: &mut GameState, player: usize) {
        g.apply(Action::Button(0)).unwrap();
        while !matches!(g.pending(), Pending::Decision { player: p, .. } if *p == player) {
            if matches!(g.pending(), Pending::GameOver { .. }) {
                return;
            }
            g.apply(Action::Button(0)).unwrap();
        }
    }

    #[test]
    fn thirty_points_win_immediately() {
        // Law 3.1: il punto per l'edificio arriva a metà battaglia
        let mut g = game(2);
        g.players[0].vp = 29;
        g.board[0].warriors = [1, 0, 0, 0, 0];
        place_buildings(&mut g, 0, 1, BuildingKind::Sawmill, 1);
        g.start(Step::BattleClearing { attacker: 0 });
        g.apply(Action::Clearing(0)).unwrap();
        g.apply(Action::Player(1)).unwrap();
        g.resolve_chance(ChanceOutcome::Dice([0, 0])).unwrap();
        assert_eq!(g.pending(), &Pending::GameOver { winners: vec![0] });
        assert!(g.legal_actions().is_empty());
        assert!(g.apply(Action::Button(0)).is_err());
        assert!(g.sample_chance().is_err());
    }

    #[test]
    fn simultaneous_thirty_goes_clockwise_from_current_player() {
        // Law 3.1.1
        let mut g = game(3);
        g.players[1].vp = 30;
        g.players[2].vp = 30;
        assert_eq!(g.points_winner(), Some(1));
        g.current = 2;
        assert_eq!(g.points_winner(), Some(2));
    }

    #[test]
    fn activated_dominance_stops_scoring_and_point_wins() {
        // Law 3.3.1
        let mut g = game(3);
        g.players[0].dominance = Some(card(&g, "fox_dominance"));
        g.players[0].vp = 31;
        g.score(0, 2);
        assert_eq!(g.vp(0), 31);
        assert_eq!(g.points_winner(), None);
    }

    #[test]
    fn an_active_dominance_neither_scores_nor_loses_points() {
        // Law 3.3.1: il segnalino lascia il tracciato (es. niente punti persi nel Tumulto, 7.7.1)
        let mut g = game(3);
        g.players[0].vp = 12;
        g.players[0].dominance = Some(card(&g, "fox_dominance"));
        g.score(0, 2);
        g.lose_vp(0, 3);
        assert_eq!(g.vp(0), 12);
    }

    #[test]
    fn activate_dominance_from_daylight_with_ten_points() {
        // Law 3.3.1
        let mut g = game(3);
        clear_hand(&mut g, 0);
        let dom = give(&mut g, 0, "fox_dominance");
        g.players[0].vp = 9;
        g.start(Step::Daylight);
        assert_eq!(g.legal_actions(), vec![Action::Button(0)]);
        g.players[0].vp = 10;
        g.start(Step::Daylight);
        assert_eq!(
            g.pending(),
            &Pending::Decision {
                player: 0,
                question: Question::Buttons(vec![Button::EndDaylight, Button::ActivateDominance])
            }
        );
        g.apply(Action::Button(1)).unwrap();
        assert_eq!(g.legal_actions(), vec![Action::Card(dom)]);
        g.apply(Action::Card(dom)).unwrap();
        assert_eq!(g.active_dominance(0), Some(dom));
        assert!(g.hand(0).is_empty());
        // di nuovo al menu del Giorno, senza l'opzione
        assert_eq!(g.legal_actions(), vec![Action::Button(0)]);
    }

    #[test]
    fn suit_dominance_wins_at_start_of_birdsong() {
        // Law 3.3.1.I: tre radure volpe governate
        let mut g = game(3);
        g.players[0].dominance = Some(card(&g, "fox_dominance"));
        for c in [0, 5] {
            g.board[c].warriors[0] = 1;
        }
        pass_until(&mut g, 0);
        assert!(matches!(g.pending(), Pending::Decision { player: 0, .. }));
        g.board[7].warriors[0] = 1;
        pass_until(&mut g, 0);
        assert_eq!(g.pending(), &Pending::GameOver { winners: vec![0] });
    }

    #[test]
    fn dominance_wins_before_the_better_burrow_bank_choice() {
        // Law 3.3.1.I e 1.1.3: Dominio e Banca della tana scattano entrambi a inizio Alba;
        // l'ordine lo sceglie chi è di turno, e il gioco digitale fa vincere subito
        let mut g = game(3);
        craft_for(&mut g, 0, BETTER_BURROW_BANK);
        g.players[0].dominance = Some(card(&g, "fox_dominance"));
        for c in [0, 5, 7] {
            g.board[c].warriors[0] = 1;
        }
        g.start(Step::BirdsongStart);
        assert_eq!(g.pending(), &Pending::GameOver { winners: vec![0] });
    }

    #[test]
    fn bird_dominance_needs_opposite_corners() {
        // Law 3.3.1.II
        let mut g = game(3);
        g.players[0].dominance = Some(card(&g, "bird_dominance"));
        g.board[0].warriors[0] = 1;
        g.board[2].warriors[0] = 1;
        assert!(!g.dominance_win(0));
        g.board[8].warriors[0] = 1;
        assert!(g.dominance_win(0));
    }

    #[test]
    fn discarded_dominance_becomes_available_and_can_be_taken() {
        // Law 3.3.3 e 3.3.4
        let mut g = game(3);
        clear_hand(&mut g, 0);
        let dom = give(&mut g, 0, "fox_dominance");
        g.play_card(0, dom);
        assert_eq!(g.available_dominance(), &[dom]);
        assert!(!g.discard().contains(&dom));
        let anvil = give(&mut g, 0, "fox_anvil");
        give(&mut g, 0, "mouse_crossbow");
        let bird = give(&mut g, 0, "bird_armorers");
        g.start(Step::Daylight);
        assert_eq!(
            g.legal_actions(),
            vec![Action::Button(0), Action::Button(1)]
        );
        g.apply(Action::Button(1)).unwrap();
        assert_eq!(g.legal_actions(), vec![Action::Card(dom)]);
        g.apply(Action::Card(dom)).unwrap();
        // si spende una volpe o un uccello (jolly)
        assert_eq!(
            g.legal_actions(),
            vec![Action::Card(anvil), Action::Card(bird)]
        );
        g.apply(Action::Card(anvil)).unwrap();
        assert!(g.hand(0).contains(&dom));
        assert!(g.available_dominance().is_empty());
        assert!(g.discard().contains(&anvil));
    }

    #[test]
    fn bird_dominance_is_taken_only_with_a_bird() {
        // Law 3.3.4
        let mut g = game(3);
        clear_hand(&mut g, 0);
        let dom = give(&mut g, 0, "bird_dominance");
        g.play_card(0, dom);
        give(&mut g, 0, "fox_anvil");
        assert!(g.takeable_dominance(0).is_empty());
        give(&mut g, 0, "bird_armorers");
        assert_eq!(g.takeable_dominance(0), vec![dom]);
    }
}
