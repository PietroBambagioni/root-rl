//! Marquise de Cat (Law 6). Le domande sono passi della pila in `state.rs` (`Marquise*`).

use crate::board::{Building, BuildingKind, Token, TokenKind};
use crate::state::GameState;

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

    use crate::board::{BuildingKind, TokenKind};
    use crate::cards::CardDb;
    use crate::faction::Faction;
    use crate::map::Map;
    use crate::state::{Action, Config, GameState, Pending, Question};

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
