//! Partite a mosse casuali: nessun panic, nessuna domanda senza risposte legali.

use std::sync::Arc;

use root_engine::{CardDb, Config, Faction, GameState, Map, Pending, Rng};

fn data(path: &str) -> String {
    let full = format!("{}/../../data/{}", env!("CARGO_MANIFEST_DIR"), path);
    std::fs::read_to_string(&full).unwrap_or_else(|e| panic!("{full}: {e}"))
}

#[test]
fn marquise_vs_eyrie_random_games_finish_cleanly() {
    let map = Arc::new(Map::from_json(&data("maps/fall.json")).unwrap());
    let cards = Arc::new(CardDb::from_json(&data("cards/base.json")).unwrap());
    let mut finished = 0;
    for seed in 0..200 {
        let config = Config {
            factions: vec![Faction::Marquise, Faction::Eyrie],
            seed,
        };
        let mut g = GameState::new(map.clone(), cards.clone(), config).unwrap();
        let mut pick = Rng::new(seed ^ 0x9e37);
        for _ in 0..20_000 {
            match g.pending() {
                Pending::GameOver { .. } => {
                    finished += 1;
                    break;
                }
                Pending::Chance(_) => {
                    let outcome = g.sample_chance().unwrap();
                    g.resolve_chance(outcome).unwrap();
                }
                Pending::Decision { .. } => {
                    let actions = g.legal_actions();
                    assert!(!actions.is_empty(), "seed {seed}: {:?}", g.pending());
                    let a = actions[pick.below(actions.len() as u64) as usize];
                    g.apply(a).unwrap();
                }
            }
        }
    }
    // con mosse casuali la maggior parte delle partite arriva comunque a 30 punti
    assert!(finished > 100, "finite solo {finished} partite su 200");
}
