//! La partita in JSON per la pagina del tavolo (PLAN.md T6.2): quello che vede chi viene assistito,
//! senza le carte che il motore ipotizza.

use serde_json::{json, Value};

use crate::factions::FactionState;
use crate::rules::knowledge::{bit, CardSet, Zone};
use crate::state::GameState;
use crate::table::{Point, Table};

impl GameState {
    /// Quello che vede `viewer`. Le carte sono i loro `CardId`; di quelle nascoste, e di quelle di
    /// `unknown` che nessuno ha ancora riconosciuto, c'è solo il numero.
    fn view(&self, viewer: usize, unknown: CardSet) -> serde_json::Result<Value> {
        let hidden = self.hidden_cards(viewer) | unknown;
        let mut g = self.clone();
        g.map_cards(&mut |_, c| (hidden & bit(c) == 0).then_some(c));
        for clearing in &mut g.board {
            clearing.ruin_items.clear();
        }
        let mut players = Vec::new();
        for (p, player) in g.players.iter_mut().enumerate() {
            // Law 13.2.2: il tipo dei complotti coperti lo sanno solo i Corvi
            if let (FactionState::Corvid(corvid), true) = (&mut player.state, p != viewer) {
                corvid.hidden = Default::default();
            }
            let mut value = serde_json::to_value(&*player)?;
            value["hand_size"] = json!(self.hand(p).len());
            value["supporters_size"] = json!(self.supporters(p).len());
            value["warrior_supply"] = json!(self.warrior_supply(p));
            players.push(value);
        }
        Ok(json!({
            "turn": self.turn(),
            "current": self.current,
            "actions": self.turn_state.actions,
            "map": serde_json::to_value(&*self.map)?,
            "board": serde_json::to_value(&g.board)?,
            "players": players,
            "deck_size": self.deck.len(),
            "discard": g.discard,
            "available_dominance": g.available_dominance,
            "item_supply": self.item_supply,
            "quests": self.quests,
        }))
    }
}

impl Point {
    fn view(&self, viewer: usize) -> serde_json::Result<Value> {
        let unknown = self.unknown.iter().fold(0, |set, &(_, c)| set | bit(c));
        let zones: Vec<Zone> = self.unknown.iter().map(|&(zone, _)| zone).collect();
        Ok(json!({
            "pending": serde_json::to_value(self.state.pending())?,
            "steps": serde_json::to_value(&self.state.stack)?,
            "answers": self.answers(),
            "unknown": serde_json::to_value(zones)?,
            "last": self.last,
            "game": self.state.view(viewer, unknown)?,
        }))
    }
}

impl Table {
    /// I punti del tavolo in JSON.
    pub fn view(&self) -> serde_json::Result<String> {
        let points = self.points().iter().map(|p| p.view(self.viewer()));
        serde_json::to_string(&points.collect::<serde_json::Result<Vec<Value>>>()?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::factions::Faction;
    use crate::rng::Rng;
    use crate::state::Pending;
    use crate::testutil::new_game_on;

    const TABLES: [[Faction; 5]; 2] = [
        [
            Faction::Marquise,
            Faction::Eyrie,
            Faction::Alliance,
            Faction::Vagabond,
            Faction::Riverfolk,
        ],
        [
            Faction::Lizard,
            Faction::Duchy,
            Faction::Corvid,
            Faction::Hundreds,
            Faction::Keepers,
        ],
    ];

    #[test]
    fn the_view_does_not_depend_on_what_the_viewer_cannot_see() {
        for (seed, factions) in (0..).zip(TABLES.iter().cycle().take(6)) {
            let Ok(mut g) = new_game_on("fall", &factions[..4], seed) else {
                panic!("configurazione non valida");
            };
            let mut rng = Rng::new(seed);
            for _ in 0..400 {
                match g.pending() {
                    Pending::GameOver { .. } => break,
                    Pending::Chance(_) => {
                        let outcome = g.sample_chance().unwrap();
                        g.resolve_chance(outcome).unwrap();
                    }
                    Pending::Decision { player, .. } => {
                        let viewer = *player;
                        let other = g.determinize(viewer, rng.next_u64());
                        assert_eq!(g.view(viewer, 0).unwrap(), other.view(viewer, 0).unwrap());
                        let legal = g.legal_actions();
                        let action = legal[rng.below(legal.len() as u64) as usize];
                        g.apply(action).unwrap();
                    }
                }
            }
        }
    }

    #[test]
    fn a_card_to_identify_has_no_kind_yet() {
        let game = new_game_on("fall", &TABLES[0][..4], 2).unwrap();
        let table = Table::new(game, 1).unwrap();
        // Law 5.1.3: le tre carte della mano iniziale
        let view: Value = serde_json::from_str(&table.view().unwrap()).unwrap();
        let point = &view[0];
        assert_eq!(
            point["unknown"],
            json!([{"Hand": 1}, {"Hand": 1}, {"Hand": 1}])
        );
        assert_eq!(point["game"]["players"][1]["hand"], json!([]));
        assert_eq!(point["game"]["players"][1]["hand_size"], json!(3));
        assert_eq!(point["answers"], json!([]));
    }
}
