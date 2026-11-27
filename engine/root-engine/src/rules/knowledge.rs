//! Carte note (PLAN.md T3.6): quali carte in mano a un giocatore sono state viste da altri.
//! Law 1.2.1: le mani sono nascoste, salvo quando una regola o una carta le rivela (Decifratori,
//! Imboscata ai viandanti, un Dominio preso scoperto).

use crate::cards::CardId;
use crate::state::GameState;

impl GameState {
    /// Le carte `cards` in mano a `owner` diventano note ai seggi della maschera `observers`.
    pub(crate) fn reveal(&mut self, owner: usize, cards: &[CardId], observers: u8) {
        let observers = observers & !(1 << owner);
        let known = &mut self.players[owner].known;
        for &card in cards {
            match known.iter_mut().find(|(c, _)| *c == card) {
                Some((_, mask)) => *mask |= observers,
                None => known.push((card, observers)),
            }
        }
    }

    /// Carte in mano a `owner` che `observer` conosce.
    #[cfg(test)]
    pub(crate) fn known_by(&self, owner: usize, observer: usize) -> Vec<CardId> {
        let known = self.players[owner].known.iter();
        known
            .filter(|(_, mask)| mask & (1 << observer) != 0)
            .map(|&(c, _)| c)
            .collect()
    }

    /// Una carta uscita dalla mano (giocata, scartata, rubata...) non è più nota lì. Le carte
    /// sono fisiche (`CardId` unici): se torna in mano, nessuno sa più dov'è finita.
    pub(crate) fn forget_lost_cards(&mut self) {
        for p in &mut self.players {
            let hand = &p.hand;
            p.known.retain(|(c, _)| hand.contains(c));
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::rules::effects::tests::craft_for;
    use crate::rules::effects::CODEBREAKERS;
    use crate::state::{Action, Button, ChanceOutcome, Pending, Question, Step};
    use crate::testutil::{clear_hand, game, give};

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
    fn codebreakers_shows_another_hand_once_per_daylight() {
        // Decifratori: una volta nel Giorno guardi la mano di un altro giocatore
        let mut g = game(2);
        craft_for(&mut g, 0, CODEBREAKERS);
        clear_hand(&mut g, 1);
        let anvil = give(&mut g, 1, "fox_anvil");
        let sword = give(&mut g, 1, "mouse_sword");
        g.refresh();
        let (mine, theirs) = (g.observe(0), g.observe(1));
        press(&mut g, Button::Codebreakers);
        assert_eq!(g.legal_actions(), vec![Action::Player(1)]);
        g.apply(Action::Player(1)).unwrap();
        let mut seen = g.known_by(1, 0);
        seen.sort_unstable();
        assert_eq!(seen, {
            let mut v = vec![anvil, sword];
            v.sort_unstable();
            v
        });
        assert!(g.known_by(0, 1).is_empty());
        // chi guarda vede le carte, chi è guardato sa che le ha viste
        assert_ne!(g.observe(0).global, mine.global);
        assert_ne!(g.observe(1).global, theirs.global);
        assert!(!buttons(&g).contains(&Button::Codebreakers));
    }

    #[test]
    fn a_card_is_forgotten_when_it_leaves_the_hand() {
        let mut g = game(2);
        clear_hand(&mut g, 1);
        let anvil = give(&mut g, 1, "fox_anvil");
        let sword = give(&mut g, 1, "mouse_sword");
        g.reveal(1, &[anvil, sword], 0b01);
        g.play_card(1, anvil);
        g.forget_lost_cards();
        assert_eq!(g.known_by(1, 0), vec![sword]);
    }

    #[test]
    fn the_victim_of_stand_and_deliver_knows_the_stolen_card() {
        let mut g = game(2);
        craft_for(&mut g, 0, crate::rules::effects::STAND_AND_DELIVER);
        clear_hand(&mut g, 1);
        give(&mut g, 1, "fox_anvil");
        let sword = give(&mut g, 1, "mouse_sword");
        g.start(Step::Birdsong);
        g.apply(Action::Button(1)).unwrap();
        g.resolve_chance(ChanceOutcome::Index(1)).unwrap();
        assert_eq!(g.known_by(0, 1), vec![sword]);
    }

    #[test]
    fn a_dominance_card_taken_from_the_table_is_known_by_everyone() {
        // Law 3.3.4: le carte Dominio disponibili sono scoperte
        let mut g = game(3);
        clear_hand(&mut g, 0);
        let dom = give(&mut g, 0, "fox_dominance");
        g.play_card(0, dom);
        give(&mut g, 0, "fox_anvil");
        g.refresh();
        press(&mut g, Button::TakeDominance);
        g.apply(Action::Card(dom)).unwrap();
        let anvil = g.hand(0).iter().copied().find(|&c| c != dom).unwrap();
        g.apply(Action::Card(anvil)).unwrap();
        assert_eq!((g.known_by(0, 1), g.known_by(0, 2)), (vec![dom], vec![dom]));
    }
}
