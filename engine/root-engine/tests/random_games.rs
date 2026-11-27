//! Partite a mosse casuali: nessun panic, nessuna domanda senza risposte legali.

use std::sync::Arc;

use root_engine::{Action, CardDb, Config, Faction, GameState, Map, Pending, Question, Rng};

fn data(path: &str) -> String {
    let full = format!("{}/../../data/{}", env!("CARGO_MANIFEST_DIR"), path);
    std::fs::read_to_string(&full).unwrap_or_else(|e| panic!("{full}: {e}"))
}

#[test]
fn marquise_vs_eyrie_random_games_finish_cleanly() {
    let cards = Arc::new(CardDb::from_json(&data("cards/base.json")).unwrap());
    for (name, games) in [
        ("fall", 200),
        ("winter", 50),
        ("lake", 50),
        ("mountain", 50),
    ] {
        let map = Arc::new(Map::from_json(&data(&format!("maps/{name}.json"))).unwrap());
        let (mut finished, mut opened, mut ferried) = (0, 0, 0);
        for seed in 0..games {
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
                        assert!(!actions.is_empty(), "{name} seed {seed}: {:?}", g.pending());
                        let a = actions[pick.below(actions.len() as u64) as usize];
                        g.apply(a).unwrap();
                    }
                }
            }
            opened += map.closed_paths.len() - g.map().closed_paths.len();
            ferried += usize::from(g.map().ferry != map.ferry);
        }
        // con mosse casuali la maggior parte delle partite arriva comunque a 30 punti
        assert!(
            finished > games / 2,
            "{name}: finite solo {finished} partite su {games}"
        );
        // Law M.4.3: sulla Montagna i sentieri chiusi si aprono
        assert_eq!(
            opened > 0,
            name == "mountain",
            "{name}: {opened} sentieri aperti"
        );
        // Law M.3.5: sul Lago il Traghetto si sposta
        assert_eq!(
            ferried > 0,
            name == "lake",
            "{name}: Traghetto mosso {ferried} volte"
        );
    }
}

#[test]
fn three_factions_with_the_alliance_finish_cleanly() {
    // Marquise, Eyrie e Alleanza (Law 8) in ordine di turno casuale, sulle 4 mappe
    let cards = Arc::new(CardDb::from_json(&data("cards/base.json")).unwrap());
    let (mut finished, mut bases, mut sympathy, mut games) = (0, 0, 0, 0);
    for name in ["fall", "winter", "lake", "mountain"] {
        let map = Arc::new(Map::from_json(&data(&format!("maps/{name}.json"))).unwrap());
        for seed in 0..50 {
            let mut factions = vec![Faction::Marquise, Faction::Eyrie, Faction::Alliance];
            factions.rotate_left(seed as usize % 3);
            let alliance = factions
                .iter()
                .position(|&f| f == Faction::Alliance)
                .unwrap();
            let config = Config {
                factions,
                seed,
                random_suits: seed % 2 == 1,
            };
            let mut g = GameState::new(map.clone(), cards.clone(), config).unwrap();
            let mut pick = Rng::new(seed ^ 0x51ed);
            games += 1;
            for _ in 0..30_000 {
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
                        assert!(!actions.is_empty(), "{name} seed {seed}: {:?}", g.pending());
                        let a = actions[pick.below(actions.len() as u64) as usize];
                        g.apply(a).unwrap();
                    }
                }
                let on_map = |kind: fn(&root_engine::ClearingState, usize) -> usize| {
                    g.board().iter().map(|c| kind(c, alliance)).sum::<usize>()
                };
                bases = bases.max(on_map(|c, p| c.buildings_of(p)));
                sympathy = sympathy.max(on_map(|c, p| c.tokens_of(p)));
            }
        }
    }
    assert!(
        finished > games / 2,
        "finite solo {finished} partite su {games}"
    );
    // anche a caso l'Alleanza fa Rivolte e diffonde la Simpatia
    assert!(
        bases > 0 && sympathy > 0,
        "Basi {bases}, Simpatia {sympathy}"
    );
}

#[test]
fn three_factions_with_the_vagabond_finish_cleanly() {
    // Marquise, Eyrie e Vagabondo (Law 9) in ordine di turno casuale, sulle 4 mappe
    let cards = Arc::new(CardDb::from_json(&data("cards/base.json")).unwrap());
    let (mut finished, mut explored, mut games) = (0, 0, 0);
    for name in ["fall", "winter", "lake", "mountain"] {
        let map = Arc::new(Map::from_json(&data(&format!("maps/{name}.json"))).unwrap());
        for seed in 0..50 {
            let mut factions = vec![Faction::Marquise, Faction::Eyrie, Faction::Vagabond];
            factions.rotate_left(seed as usize % 3);
            let config = Config {
                factions,
                seed,
                random_suits: seed % 2 == 1,
            };
            let mut g = GameState::new(map.clone(), cards.clone(), config).unwrap();
            let mut pick = Rng::new(seed ^ 0x7a6a);
            games += 1;
            for _ in 0..30_000 {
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
                        assert!(!actions.is_empty(), "{name} seed {seed}: {:?}", g.pending());
                        let a = actions[pick.below(actions.len() as u64) as usize];
                        g.apply(a).unwrap();
                    }
                }
            }
            // Law 9.5.3: le rovine esplorate fino in fondo spariscono
            explored += g.board().iter().filter(|c| !c.ruin).count()
                - map.clearings.iter().filter(|c| !c.ruin).count();
        }
    }
    assert!(
        finished > games / 2,
        "finite solo {finished} partite su {games}"
    );
    assert!(explored > 0, "nessuna rovina esplorata");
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
