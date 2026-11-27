//! Alleanza dei Boschi (Law 8). Le domande sono passi della pila in `state.rs` (`Alliance*`,
//! `Supporter*`).

use crate::board::BuildingKind;
use crate::cards::CardId;
use crate::factions::FactionState;
use crate::state::GameState;

/// Law 8.3.4: sostenitori iniziali.
pub(crate) const STARTING_SUPPORTERS: u8 = 3;
/// Law 8.2.3.I: sostenitori al massimo senza Basi sulla mappa.
const SUPPORTER_LIMIT: usize = 5;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct AllianceState {
    /// Law 8.2.3: pila dei Sostenitori, coperta (la vede solo l'Alleanza).
    pub(crate) supporters: Vec<CardId>,
    /// Law 8.4.1.III, 8.5.3: guerrieri nel riquadro degli Ufficiali.
    pub(crate) officers: u8,
}

impl GameState {
    pub(crate) fn alliance_mut(&mut self, player: usize) -> &mut AllianceState {
        let FactionState::Alliance(a) = &mut self.players[player].state else {
            unreachable!("stato dell'Alleanza chiesto per un'altra fazione");
        };
        a
    }

    /// Law 8.2.3: i Sostenitori dell'Alleanza (vuoto per le altre fazioni).
    pub fn supporters(&self, player: usize) -> &[CardId] {
        self.players[player]
            .state
            .alliance()
            .map_or(&[], |a| &a.supporters)
    }

    /// Law 8.4.1.III, 8.5.3: ufficiali dell'Alleanza (0 per le altre fazioni).
    pub fn officers(&self, player: usize) -> u8 {
        self.players[player]
            .state
            .alliance()
            .map_or(0, |a| a.officers)
    }

    pub(crate) fn bases_on_map(&self, player: usize) -> usize {
        self.board
            .iter()
            .flat_map(|c| &c.buildings)
            .filter(|b| b.owner == player && matches!(b.kind, BuildingKind::Base(_)))
            .count()
    }

    /// Law 8.2.3.I: senza Basi sulla mappa la pila tiene al massimo cinque carte; una carta in
    /// più va negli scarti.
    pub(crate) fn gain_supporter(&mut self, player: usize, card: CardId) {
        if self.bases_on_map(player) == 0 && self.supporters(player).len() >= SUPPORTER_LIMIT {
            self.discard_card(card);
        } else {
            self.alliance_mut(player).supporters.push(card);
        }
    }

    /// Law 8.6.2: una carta più una per ogni bonus scoperto (uno per Base sulla mappa).
    pub(crate) fn alliance_evening_draw(&self, player: usize) -> u8 {
        1 + self.bases_on_map(player) as u8
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::sync::Arc;

    use crate::cards::CardDb;
    use crate::factions::Faction;
    use crate::map::Map;
    use crate::state::{Action, Config, GameState, Pending};

    /// Marquise, Eyrie e Alleanza su Autunno, mazzo mescolato, in attesa del setup.
    pub(crate) fn three_factions() -> GameState {
        let map = Map::from_json(include_str!("../../../../data/maps/fall.json")).unwrap();
        let cards = CardDb::from_json(include_str!("../../../../data/cards/base.json")).unwrap();
        let config = Config {
            factions: vec![Faction::Marquise, Faction::Eyrie, Faction::Alliance],
            seed: 1,
            random_suits: false,
        };
        let mut g = GameState::new(Arc::new(map), Arc::new(cards), config).unwrap();
        let outcome = g.sample_chance().unwrap();
        g.resolve_chance(outcome).unwrap();
        g
    }

    /// Setup completo (Mastio in 11, Eyrie in 2 con il Despota): tocca alla Marquise.
    pub(crate) fn set_up() -> GameState {
        let mut g = three_factions();
        for c in [11, 11, 5, 4] {
            g.apply(Action::Clearing(c)).unwrap();
        }
        g.apply(Action::Leader(crate::factions::eyrie::Leader::Despot))
            .unwrap();
        g
    }

    #[test]
    fn setup_draws_three_supporters() {
        // Law 8.3: tre carte nei Sostenitori, niente sulla mappa
        let g = set_up();
        assert!(matches!(g.pending(), Pending::Decision { player: 0, .. }));
        assert_eq!(g.supporters(2).len(), 3);
        assert_eq!(g.hand(2).len(), 3);
        assert_eq!(g.officers(2), 0);
        assert!(g.board().iter().all(|c| c.warriors[2] == 0));
        // le carte dei Sostenitori non sono né nel mazzo né in una mano
        let s = g.supporters(2)[0];
        assert!(!g.deck().contains(&s) && (0..3).all(|p| !g.hand(p).contains(&s)));
    }

    #[test]
    fn supporters_are_capped_at_five_without_bases() {
        // Law 8.2.3.I
        let mut g = set_up();
        let extra: Vec<_> = g.deck()[..3].to_vec();
        g.deck.drain(..3);
        for &c in &extra {
            g.gain_supporter(2, c);
        }
        assert_eq!(g.supporters(2).len(), 5);
        assert_eq!(g.discard(), &extra[2..]);
        // con una Base la pila non ha limite
        crate::testutil::place_buildings(
            &mut g,
            0,
            2,
            crate::board::BuildingKind::Base(crate::map::Suit::Fox),
            1,
        );
        let more = g.deck.remove(0);
        g.gain_supporter(2, more);
        assert_eq!(g.supporters(2).len(), 6);
    }

    #[test]
    fn evening_draws_one_plus_one_per_base() {
        // Law 8.6.2
        let mut g = set_up();
        assert_eq!(g.alliance_evening_draw(2), 1);
        crate::testutil::place_buildings(
            &mut g,
            0,
            2,
            crate::board::BuildingKind::Base(crate::map::Suit::Fox),
            1,
        );
        assert_eq!(g.alliance_evening_draw(2), 2);
    }
}
