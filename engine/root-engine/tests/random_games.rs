//! Partite a mosse casuali: nessun panic, nessuna domanda senza risposte legali.

use std::sync::Arc;

use root_engine::{Action, CardDb, Config, Faction, GameState, Map, Pending, Question, Rng};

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
            // metà delle partite con i semi casuali (Law A.1)
            random_suits: seed % 2 == 1,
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

/// Bottone del menu e poi subito Pass: due giri devono portare in stati diversi, se no l'agente
/// può ripetere la coppia all'infinito senza far avanzare la partita.
#[test]
fn no_menu_button_can_be_undone_with_pass() {
    let map = Arc::new(Map::from_json(&data("maps/fall.json")).unwrap());
    let cards = Arc::new(CardDb::from_json(&data("cards/base.json")).unwrap());
    let cycle = |g: &GameState, button: usize| -> Option<GameState> {
        let mut h = g.clone();
        h.apply(Action::Button(button)).ok()?;
        h.apply(Action::Pass).ok()?;
        Some(h)
    };
    let mut loops = std::collections::BTreeSet::new();
    for seed in 0..100 {
        let config = Config {
            factions: vec![Faction::Marquise, Faction::Eyrie],
            seed,
            random_suits: false,
        };
        let mut g = GameState::new(map.clone(), cards.clone(), config).unwrap();
        let mut pick = Rng::new(seed ^ 0x51);
        for _ in 0..3_000 {
            match g.pending() {
                Pending::GameOver { .. } => break,
                Pending::Chance(_) => {
                    let outcome = g.sample_chance().unwrap();
                    g.resolve_chance(outcome).unwrap();
                    continue;
                }
                Pending::Decision {
                    question: Question::Buttons(buttons),
                    ..
                } => {
                    for (i, &b) in buttons.iter().enumerate() {
                        let Some(once) = cycle(&g, i) else { continue };
                        let Pending::Decision {
                            question: Question::Buttons(again),
                            ..
                        } = once.pending()
                        else {
                            continue;
                        };
                        let Some(j) = again.iter().position(|&x| x == b) else {
                            continue;
                        };
                        if cycle(&once, j).as_ref() == Some(&once) {
                            loops.insert(format!("{b:?}"));
                        }
                    }
                }
                Pending::Decision { .. } => {}
            }
            let actions = g.legal_actions();
            let a = actions[pick.below(actions.len() as u64) as usize];
            g.apply(a).unwrap();
        }
    }
    assert!(loops.is_empty(), "bottoni annullabili con Pass: {loops:?}");
}
