//! Rollout determinizzati della ricerca al tavolo (PLAN T4.5).

use std::sync::Arc;

use root_ai::search::{rollout_values, RolloutConfig};
use root_ai::{AiDifficulty, TuberAi};
use root_engine::{CardDb, Config, Faction, GameState, Map, Pending};

/// Partita a 4 fazioni giocata da TuberAi per `decisions` decisioni, poi fino alla prima
/// decisione con almeno tre scelte.
fn midgame(decisions: usize) -> GameState {
    let root = format!("{}/../../data", env!("CARGO_MANIFEST_DIR"));
    let map = Map::from_json(&std::fs::read_to_string(format!("{root}/maps/fall.json")).unwrap());
    let cards =
        CardDb::from_json(&std::fs::read_to_string(format!("{root}/cards/base.json")).unwrap());
    let config = Config {
        factions: vec![
            Faction::Marquise,
            Faction::Eyrie,
            Faction::Alliance,
            Faction::Vagabond,
        ],
        seed: 11,
        random_suits: true,
    };
    let mut g = GameState::new(Arc::new(map.unwrap()), Arc::new(cards.unwrap()), config).unwrap();
    let mut ais: Vec<TuberAi> = (0..4)
        .map(|p| TuberAi::new(AiDifficulty::Hard, p))
        .collect();
    let mut done = 0;
    loop {
        match g.pending() {
            Pending::Chance(_) => {
                let outcome = g.sample_chance().unwrap();
                g.resolve_chance(outcome).unwrap();
            }
            Pending::Decision { player, .. } => {
                if done >= decisions && g.legal_actions().len() >= 3 {
                    return g;
                }
                let action = ais[*player].choose_action(&g).unwrap();
                g.apply(action).unwrap();
                done += 1;
            }
            Pending::GameOver { .. } => panic!("partita finita prima della decisione cercata"),
        }
    }
}

fn candidates(g: &GameState) -> Vec<usize> {
    let legal = g.legal_actions();
    legal.iter().map(|&a| g.encode_action(a).unwrap()).collect()
}

fn cfg(threads: usize) -> RolloutConfig {
    RolloutConfig {
        rollouts: 8,
        difficulty: AiDifficulty::Hard,
        viewer_difficulty: None,
        seed: 5,
        max_steps: 5000,
        threads,
    }
}

#[test]
fn rollout_values_are_win_shares_independent_of_the_threads() {
    let g = midgame(120);
    let cands = candidates(&g);
    let one = rollout_values(&g, &cands, cfg(1)).unwrap();
    assert_eq!(one.len(), cands.len());
    assert!(one.iter().all(|v| (0.0..=1.0).contains(v)));
    assert_eq!(rollout_values(&g, &cands, cfg(3)).unwrap(), one);
}

#[test]
fn rollout_values_do_not_depend_on_the_hidden_cards() {
    // Law 1.2.1: chi decide non vede mani altrui e mazzo; un altro mondo compatibile con quello
    // che sa dà gli stessi valori
    let g = midgame(200);
    let Pending::Decision { player, .. } = g.pending() else {
        unreachable!()
    };
    let other_world = g.determinize(*player, 1234);
    assert_ne!(other_world, g);
    let cands = candidates(&g);
    assert_eq!(
        rollout_values(&other_world, &cands, cfg(2)).unwrap(),
        rollout_values(&g, &cands, cfg(2)).unwrap()
    );
}

#[test]
fn an_unfinished_rollout_counts_as_a_draw() {
    let g = midgame(60);
    let cands = candidates(&g);
    let short = RolloutConfig {
        max_steps: 0,
        ..cfg(1)
    };
    assert_eq!(
        rollout_values(&g, &cands, short).unwrap(),
        vec![0.25; cands.len()]
    );
}

#[test]
fn a_viewer_at_the_opponents_level_gives_the_same_values() {
    // `viewer_difficulty` uguale a `difficulty` equivale a non indicarlo
    let g = midgame(120);
    let cands = candidates(&g);
    let same = RolloutConfig {
        viewer_difficulty: Some(AiDifficulty::Hard),
        ..cfg(2)
    };
    assert_eq!(
        rollout_values(&g, &cands, same).unwrap(),
        rollout_values(&g, &cands, cfg(2)).unwrap()
    );
}

#[test]
fn opponents_at_another_level_change_the_rollouts() {
    // gli avversari giocano al livello delle IA del tavolo, chi decide resta al suo
    let g = midgame(120);
    let cands = candidates(&g);
    let easy = RolloutConfig {
        difficulty: AiDifficulty::Easy,
        viewer_difficulty: Some(AiDifficulty::Hard),
        ..cfg(2)
    };
    let values = rollout_values(&g, &cands, easy).unwrap();
    assert!(values.iter().all(|v| (0.0..=1.0).contains(v)));
    assert_ne!(values, rollout_values(&g, &cands, cfg(2)).unwrap());
}
