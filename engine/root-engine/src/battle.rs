//! Battaglia (Law 4.3). La sequenza di domande è in `state.rs` (passi `Battle*`):
//! radura → difensore → imboscata del difensore → imboscata dell'attaccante (sventa) → dadi.
//! Effetti "prima/dopo il tiro" delle carte e regole di fazione arrivano con crafting e T3.3+.

use crate::cards::CardId;
use crate::map::Suit;
use crate::state::GameState;

/// Colpi inflitti da un'imboscata non sventata (Law 4.3.1.II).
const AMBUSH_HITS: u32 = 2;

impl GameState {
    /// Radure con guerrieri del giocatore e pezzi di almeno un nemico (Law 4.3).
    pub(crate) fn battle_clearings(&self, attacker: usize) -> Vec<usize> {
        (0..self.board.len())
            .filter(|&c| self.board[c].warriors[attacker] > 0)
            .filter(|&c| !self.battle_defenders(attacker, c).is_empty())
            .collect()
    }

    /// Nemici con pezzi nella radura (Law 4.3: il difensore è un nemico nella radura).
    pub(crate) fn battle_defenders(&self, attacker: usize, clearing: usize) -> Vec<usize> {
        let c = &self.board[clearing];
        (0..self.players.len())
            .filter(|&p| {
                p != attacker && (c.warriors[p] > 0 || c.buildings_of(p) + c.tokens_of(p) > 0)
            })
            .collect()
    }

    /// Il giocatore può combattere? Le azioni di fazione che combattono vanno offerte solo così.
    pub fn can_battle(&self, attacker: usize) -> bool {
        !self.battle_clearings(attacker).is_empty()
    }

    /// Carte imboscata in mano che corrispondono alla radura (Law 4.3.1; uccelli jolly, 2.1.1).
    pub(crate) fn matching_ambushes(&self, player: usize, clearing: usize) -> Vec<CardId> {
        let suit = self.map.clearings[clearing].suit;
        self.players[player]
            .hand
            .iter()
            .copied()
            .filter(|&id| {
                let card = &self.cards.cards[usize::from(id)];
                card.ambush && (card.suit == Suit::Bird || Some(card.suit) == suit)
            })
            .collect()
    }

    /// Law 4.3.1.II: il difensore infligge due colpi subito. Restituisce true se all'attaccante
    /// restano guerrieri, cioè se la battaglia continua.
    pub(crate) fn resolve_ambush(
        &mut self,
        attacker: usize,
        defender: usize,
        clearing: usize,
    ) -> bool {
        self.deal_hits(defender, attacker, clearing, AMBUSH_HITS);
        self.board[clearing].warriors[attacker] > 0
    }

    /// Law 4.3.3–4.3.6: tiro, conteggio e assegnazione dei colpi.
    pub(crate) fn resolve_roll(
        &mut self,
        attacker: usize,
        defender: usize,
        clearing: usize,
        dice: [u8; 2],
    ) {
        let c = &self.board[clearing];
        let (high, low) = (dice[0].max(dice[1]), dice[0].min(dice[1]));
        // Law 4.3.3.I: i colpi dal tiro sono al massimo i propri guerrieri nella radura
        let mut attacker_hits = u32::from(high.min(c.warriors[attacker]));
        let defender_hits = u32::from(low.min(c.warriors[defender]));
        // Law 4.3.5.II: difensore senza guerrieri, un colpo in più
        if c.warriors[defender] == 0 {
            attacker_hits += 1;
        }
        // Law 4.3.5: i colpi si contano prima e si assegnano dopo, quindi l'ordine non conta
        self.deal_hits(attacker, defender, clearing, attacker_hits);
        self.deal_hits(defender, attacker, clearing, defender_hits);
    }

    /// Law 4.3.6: ogni colpo rimuove un pezzo; prima tutti i guerrieri, poi edifici e segnalini.
    /// Law 3.2.1: un punto per ogni edificio o segnalino nemico rimosso.
    /// Per ora edifici e segnalini si tolgono in ordine di lista: la scelta di chi subisce i
    /// colpi arriva nel prossimo passo.
    fn deal_hits(&mut self, dealer: usize, taker: usize, clearing: usize, hits: u32) {
        let c = &mut self.board[clearing];
        let warriors = hits.min(u32::from(c.warriors[taker])) as u8;
        c.warriors[taker] -= warriors;
        let mut left = hits - u32::from(warriors);
        let mut removed = 0;
        while left > 0 {
            if let Some(i) = c.buildings.iter().position(|b| b.owner == taker) {
                c.buildings.remove(i);
            } else if let Some(i) = c.tokens.iter().position(|t| t.owner == taker) {
                c.tokens.remove(i);
            } else {
                break;
            }
            left -= 1;
            removed += 1;
        }
        self.score(dealer, removed);
    }
}

#[cfg(test)]
mod tests {
    use crate::board::BuildingKind;
    use crate::state::{Action, Chance, ChanceOutcome, Pending, Question, Step};
    use crate::testutil::{game, give, place_buildings};

    // Mappa Autunno: la radura 0 è volpe (data/maps/fall.json)

    fn start_battle(g: &mut crate::state::GameState) {
        g.start(Step::BattleClearing { attacker: 0 });
        g.apply(Action::Clearing(0)).unwrap();
        g.apply(Action::Player(1)).unwrap();
    }

    #[test]
    fn asks_clearing_and_defender_then_rolls() {
        let mut g = game(3);
        g.board[0].warriors = [2, 1, 1, 0, 0];
        g.board[1].warriors = [1, 0, 0, 0, 0];
        g.start(Step::BattleClearing { attacker: 0 });
        // in 1 non ci sono nemici
        assert_eq!(g.legal_actions(), vec![Action::Clearing(0)]);
        g.apply(Action::Clearing(0)).unwrap();
        assert_eq!(
            g.legal_actions(),
            vec![Action::Player(1), Action::Player(2)]
        );
        g.apply(Action::Player(1)).unwrap();
        // nessuna imboscata in mano: si tirano i dadi
        assert_eq!(g.pending(), &Pending::Chance(Chance::BattleDice));
    }

    #[test]
    fn higher_die_to_attacker_lower_to_defender_capped_by_warriors() {
        // Law 4.3.3 e 4.3.3.I
        let mut g = game(2);
        g.board[0].warriors = [2, 3, 0, 0, 0];
        start_battle(&mut g);
        g.resolve_chance(ChanceOutcome::Dice([1, 3])).unwrap();
        // l'attaccante tira 3 ma ha 2 guerrieri: 2 colpi; il difensore 1 colpo
        assert_eq!(g.board[0].warriors, [1, 1, 0, 0, 0]);
        assert_eq!(g.legal_actions(), vec![Action::Button(0)]);
    }

    #[test]
    fn defenseless_extra_hit_and_points_for_buildings() {
        // Law 4.3.5.II e 3.2.1
        let mut g = game(2);
        g.board[0].warriors = [1, 0, 0, 0, 0];
        place_buildings(&mut g, 0, 1, BuildingKind::Sawmill, 2);
        start_battle(&mut g);
        g.resolve_chance(ChanceOutcome::Dice([1, 0])).unwrap();
        assert_eq!(g.board[0].buildings_of(1), 0);
        assert_eq!(g.vp(0), 2);
    }

    #[test]
    fn warriors_are_removed_before_buildings() {
        // Law 4.3.6
        let mut g = game(2);
        g.board[0].warriors = [3, 1, 0, 0, 0];
        place_buildings(&mut g, 0, 1, BuildingKind::Sawmill, 1);
        start_battle(&mut g);
        g.resolve_chance(ChanceOutcome::Dice([1, 0])).unwrap();
        assert_eq!((g.board[0].warriors[1], g.board[0].buildings_of(1)), (0, 1));
        assert_eq!(g.vp(0), 0);
    }

    #[test]
    fn ambush_deals_two_hits_and_can_end_the_battle() {
        // Law 4.3.1.II
        let mut g = game(2);
        g.board[0].warriors = [2, 1, 0, 0, 0];
        let ambush = give(&mut g, 1, "fox_ambush");
        start_battle(&mut g);
        assert_eq!(
            g.pending(),
            &Pending::Decision {
                player: 1,
                question: Question::Card {
                    cards: vec![ambush],
                    optional: true
                }
            }
        );
        g.apply(Action::Card(ambush)).unwrap();
        // l'attaccante non ha imboscate: due colpi, nessun guerriero rimasto, niente dadi
        assert_eq!(g.board[0].warriors[0], 0);
        assert!(!g.hand(1).contains(&ambush));
        assert!(g.discard().contains(&ambush));
        assert_eq!(g.legal_actions(), vec![Action::Button(0)]);
    }

    #[test]
    fn attacker_can_foil_the_ambush() {
        // Law 4.3.1.I
        let mut g = game(2);
        g.board[0].warriors = [2, 1, 0, 0, 0];
        let ambush = give(&mut g, 1, "fox_ambush");
        let foil = give(&mut g, 0, "bird_ambush");
        start_battle(&mut g);
        g.apply(Action::Card(ambush)).unwrap();
        assert_eq!(g.legal_actions(), vec![Action::Card(foil), Action::Pass]);
        g.apply(Action::Card(foil)).unwrap();
        assert_eq!(g.board[0].warriors[0], 2);
        assert_eq!(g.pending(), &Pending::Chance(Chance::BattleDice));
        assert!(g.discard().contains(&ambush) && g.discard().contains(&foil));
    }

    #[test]
    fn defender_may_decline_and_only_matching_ambushes_count() {
        let mut g = game(2);
        g.board[0].warriors = [2, 1, 0, 0, 0];
        give(&mut g, 1, "mouse_ambush"); // radura volpe: non corrisponde
        let bird = give(&mut g, 1, "bird_ambush"); // uccello: jolly (Law 2.1.1)
        start_battle(&mut g);
        assert_eq!(g.legal_actions(), vec![Action::Card(bird), Action::Pass]);
        g.apply(Action::Pass).unwrap();
        assert_eq!(g.pending(), &Pending::Chance(Chance::BattleDice));
        assert!(g.hand(1).contains(&bird));
    }

    #[test]
    fn dice_outcome_must_be_valid() {
        let mut g = game(2);
        g.board[0].warriors = [1, 1, 0, 0, 0];
        start_battle(&mut g);
        assert!(g.resolve_chance(ChanceOutcome::Dice([4, 0])).is_err());
        assert!(g
            .resolve_chance(ChanceOutcome::Permutation(vec![]))
            .is_err());
        let outcome = g.sample_chance().unwrap();
        assert!(matches!(outcome, ChanceOutcome::Dice([a, b]) if a <= 3 && b <= 3));
    }
}
