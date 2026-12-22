//! Regole delle mappe (Law, Appendice M): sentieri chiusi e Torre della Montagna, Traghetto del
//! Lago.

use crate::cards::CardId;
use crate::state::{GameState, Step};

impl GameState {
    /// Pezzi di fazione nella radura, pedina del Vagabondo compresa (glossario G.10).
    pub(crate) fn has_pieces(&self, player: usize, clearing: usize) -> bool {
        let c = &self.board[clearing];
        c.warriors[player] > 0
            || c.buildings_of(player) > 0
            || c.tokens_of(player) > 0
            || self.pawn_in(player, clearing)
    }

    /// Law M.4.3: sentieri chiusi con pezzi della fazione in una delle due radure.
    fn removable_paths(&self, player: usize) -> impl Iterator<Item = [usize; 2]> + '_ {
        self.map
            .closed_paths
            .iter()
            .copied()
            .filter(move |&[a, b]| self.has_pieces(player, a) || self.has_pieces(player, b))
    }

    /// Law M.4.3: una volta per turno nel proprio Giorno, con una carta da spendere.
    pub(crate) fn open_path_usable(&self, player: usize) -> bool {
        !self.turn_state.opened_path
            && self.current == player
            && !self.players[player].hand.is_empty()
            && self.removable_paths(player).next().is_some()
    }

    /// Radure dei sentieri che si possono togliere (con `from`: le radure all'altro capo), ordinate.
    pub(crate) fn closed_path_ends(&self, player: usize, from: Option<usize>) -> Vec<usize> {
        let mut ends: Vec<usize> = self
            .removable_paths(player)
            .flat_map(|[a, b]| match from {
                None => vec![a, b],
                Some(f) if f == a => vec![b],
                Some(f) if f == b => vec![a],
                Some(_) => vec![],
            })
            .collect();
        ends.sort_unstable();
        ends.dedup();
        ends
    }

    /// Law M.4.3: spende la carta, toglie il segnalino per sempre e segna un punto.
    pub(crate) fn open_path(&mut self, player: usize, from: usize, to: usize, card: CardId) {
        self.turn_state.opened_path = true;
        self.play_card(player, card);
        let map = std::sync::Arc::make_mut(&mut self.map);
        if let Some(i) = map
            .closed_paths
            .iter()
            .position(|&p| p == [from, to] || p == [to, from])
        {
            map.open_path(i);
        }
        self.score(player, 1);
    }

    /// Law M.3.5: radure costiere raggiungibili col Traghetto da `from`, se è lì e non è già
    /// stato usato in questo turno.
    pub(crate) fn ferry_destinations(&self, from: usize) -> Vec<usize> {
        if self.turn_state.ferry_used || self.map.ferry != Some(from) {
            return Vec::new();
        }
        self.map
            .coastal
            .iter()
            .copied()
            .filter(|&c| c != from)
            .collect()
    }

    /// Law M.3.5: il Traghetto si muove con i guerrieri e chi muove pesca una carta.
    pub(crate) fn use_ferry(&mut self, player: usize, to: usize) {
        self.turn_state.ferry_used = true;
        std::sync::Arc::make_mut(&mut self.map).ferry = Some(to);
        self.stack.push(Step::Draw { player, n: 1 });
    }

    /// Law M.4.4: a fine Sera chi governa il Passo (la radura della Torre) segna un punto.
    pub(crate) fn pass_point(&mut self, player: usize) {
        if self
            .map
            .tower
            .is_some_and(|t| self.ruler(t) == Some(player))
        {
            self.score(player, 1);
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::factions::eyrie::DecreeAction;
    use crate::state::{Action, Button, Pending, Question, Step};
    use crate::testutil::{clear_hand, game, game_on, give};

    // Montagna: sentieri chiusi [1,2] [1,4] [4,5] [6,7] [7,8] [9,10]; Torre nella radura 3

    fn buttons(g: &crate::state::GameState) -> Vec<Button> {
        match g.pending() {
            Pending::Decision {
                question: Question::Buttons(b),
                ..
            } => b.clone(),
            other => panic!("attesi bottoni, trovato {other:?}"),
        }
    }

    fn press(g: &mut crate::state::GameState, button: Button) {
        let i = buttons(g).iter().position(|&b| b == button).unwrap();
        g.apply(Action::Button(i)).unwrap();
    }

    #[test]
    fn a_closed_path_is_removed_with_a_card_once_per_daylight() {
        // Law M.4.3: una volta per turno nel Giorno, spendi una carta, togli il segnalino, 1 punto;
        // servono pezzi della propria fazione in una delle due radure
        let mut g = game_on("mountain", 2);
        clear_hand(&mut g, 0);
        let card = give(&mut g, 0, "fox_anvil");
        give(&mut g, 0, "mouse_sword");
        g.board[1].warriors[0] = 1;
        g.refresh();
        press(&mut g, Button::OpenPath);
        // sentieri chiusi che toccano la radura 1: [1,2] e [1,4]
        assert_eq!(
            g.legal_actions(),
            vec![
                Action::Clearing(1),
                Action::Clearing(2),
                Action::Clearing(4)
            ]
        );
        g.apply(Action::Clearing(1)).unwrap();
        assert_eq!(
            g.legal_actions(),
            vec![Action::Clearing(2), Action::Clearing(4)]
        );
        g.apply(Action::Clearing(4)).unwrap();
        assert_eq!(g.legal_actions().len(), 2);
        g.apply(Action::Card(card)).unwrap();
        assert_eq!(g.players[0].vp, 1);
        assert_eq!(g.hand(0).len(), 1);
        assert!(g.discard.contains(&card));
        assert!(g.map().adjacent[1].contains(&4));
        assert_eq!(g.map().closed_paths.len(), 5);
        // una volta per turno
        assert!(!buttons(&g).contains(&Button::OpenPath));
    }

    #[test]
    fn removing_a_closed_path_needs_a_card_and_pieces_next_to_it() {
        let mut g = game_on("mountain", 2);
        g.board[3].warriors[0] = 1; // la radura 3 non tocca sentieri chiusi
        g.refresh();
        assert!(!buttons(&g).contains(&Button::OpenPath));
        g.board[5].warriors[0] = 1;
        clear_hand(&mut g, 0);
        g.refresh();
        assert!(!buttons(&g).contains(&Button::OpenPath));
        give(&mut g, 0, "fox_anvil");
        g.refresh();
        assert!(buttons(&g).contains(&Button::OpenPath));
        // l'Autunno non ha sentieri chiusi
        let mut fall = game(2);
        fall.board[1].warriors[0] = 1;
        fall.refresh();
        assert!(!buttons(&fall).contains(&Button::OpenPath));
    }

    #[test]
    fn the_eyrie_can_remove_a_closed_path_between_decree_cards() {
        // Law M.4.3 "nel Giorno": anche durante la risoluzione del Decreto (Law 7.5.2)
        let mut g = game_on("mountain", 2);
        g.board[1].warriors[0] = 1;
        assert!(g
            .decree_menu(0, DecreeAction::Move, [0; 4])
            .contains(&Button::OpenPath));
    }

    #[test]
    fn ruling_the_pass_at_the_end_of_evening_scores_one_point() {
        // Law M.4.4: a fine Sera chi governa la radura della Torre segna un punto
        let mut g = game_on("mountain", 2);
        g.board[3].warriors[0] = 1;
        g.board[3].warriors[1] = 1;
        g.refresh();
        press(&mut g, Button::EndDaylight);
        assert_eq!(g.players[0].vp, 0, "pari: nessuno governa");
        g.board[3].warriors[1] = 0;
        press(&mut g, Button::EndDaylight);
        assert_eq!(g.players[1].vp, 0);
        press(&mut g, Button::EndDaylight);
        assert_eq!(g.players[0].vp, 1);
    }

    // Lago: Traghetto nella radura 11 (adiacente a 7 e 10); radure costiere 4, 5, 8, 11, mai
    // adiacenti fra loro tramite sentiero

    #[test]
    fn the_ferry_carries_warriors_to_another_coastal_clearing_and_draws_a_card() {
        // Law M.3.5: una volta per turno, da una radura col Traghetto a un'altra costiera
        let mut g = game_on("lake", 2);
        g.board[11].warriors[0] = 3;
        let hand = g.hand(0).len();
        g.start(Step::MoveOrigin {
            player: 0,
            optional: false,
        });
        g.apply(Action::Clearing(11)).unwrap();
        assert_eq!(
            g.legal_actions(),
            [4, 5, 7, 8, 10].map(Action::Clearing).to_vec()
        );
        g.apply(Action::Clearing(5)).unwrap();
        g.apply(Action::Number(2)).unwrap();
        assert_eq!((g.board[5].warriors[0], g.board[11].warriors[0]), (2, 1));
        // il Traghetto si muove coi pezzi e chi muove pesca una carta
        assert_eq!(g.map().ferry, Some(5));
        assert_eq!(g.hand(0).len(), hand + 1);
        // una volta per turno: da 5 solo i sentieri
        g.start(Step::MoveOrigin {
            player: 0,
            optional: false,
        });
        g.apply(Action::Clearing(5)).unwrap();
        assert_eq!(g.legal_actions(), [0, 1, 6].map(Action::Clearing).to_vec());
    }

    #[test]
    fn the_ferry_still_needs_rule_of_origin_or_destination() {
        // Law M.3.5: bisogna comunque governare la partenza o l'arrivo (Law 4.2.1)
        let mut g = game_on("lake", 2);
        g.board[11].warriors = [1, 2, 0, 0, 0];
        g.board[4].warriors[1] = 1;
        for c in [5, 7, 8] {
            g.board[c].warriors[0] = 1;
        }
        // 4 è dell'avversario, 10 non è di nessuno
        assert_eq!(g.move_destinations(0, 11), vec![5, 7, 8]);
    }
}
