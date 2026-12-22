//! Rollout determinizzati della ricerca al tavolo (PLAN T4.5).

use std::sync::Arc;

use root_ai::search::{
    rollout_ai_seed, rollout_matrix, rollout_values, BatchConfig, RolloutBatch, RolloutConfig,
    SlotStatus,
};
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

// --- Rollout guidati dall'esterno (T4.5, opzioni A/B) ---

fn batch_cfg(threads: usize, depth: Option<u32>) -> BatchConfig {
    BatchConfig {
        rollouts: 8,
        difficulty: AiDifficulty::Hard,
        viewer_difficulty: None,
        seed: 5,
        max_steps: 5000,
        threads,
        depth,
        caller_opponents: false,
        first_world: 0,
    }
}

/// Una TuberAi per slot per il seggio di chi decide, seminata come in `rollout_matrix`.
fn viewer_ais(batch: &RolloutBatch, seed: u64, candidates: usize) -> Vec<TuberAi> {
    (0..batch.len())
        .map(|slot| {
            TuberAi::new(
                AiDifficulty::Hard,
                rollout_ai_seed(seed, slot / candidates, batch.viewer()),
            )
        })
        .collect()
}

/// Fa giocare il seggio di chi decide alle `viewer_ais` finché nessuno slot aspetta più.
fn drive_with_tuber(batch: &mut RolloutBatch, candidates: usize) {
    let mut ais = viewer_ais(batch, 5, candidates);
    loop {
        batch.advance().unwrap();
        let waiting = batch.waiting();
        if waiting.is_empty() {
            return;
        }
        for slot in waiting {
            let index = ais[slot].choose_action_index(batch.state(slot)).unwrap();
            batch.apply(slot, index).unwrap();
        }
    }
}

fn finished(batch: &RolloutBatch) -> Vec<Vec<f64>> {
    batch
        .values()
        .into_iter()
        .map(|row| {
            row.into_iter()
                .map(|v| v.expect("slot non finito"))
                .collect()
        })
        .collect()
}

#[test]
fn a_batch_driven_by_the_same_tuber_ai_matches_rollout_matrix() {
    // stessi mondi, stessi seed e la stessa IA nel nostro seggio: stessi rollout di `rollout_matrix`
    let g = midgame(120);
    let cands = candidates(&g);
    let mut batch = RolloutBatch::new(&g, &cands, batch_cfg(2, None)).unwrap();
    drive_with_tuber(&mut batch, cands.len());
    assert_eq!(
        finished(&batch),
        rollout_matrix(&g, &cands, cfg(2)).unwrap()
    );
}

#[test]
fn batch_values_do_not_depend_on_the_threads() {
    let g = midgame(120);
    let cands = candidates(&g);
    let run = |threads| {
        let mut batch = RolloutBatch::new(&g, &cands, batch_cfg(threads, Some(1))).unwrap();
        drive_with_tuber(&mut batch, cands.len());
        (batch.values(), batch.leaves())
    };
    assert_eq!(run(1), run(3));
}

#[test]
fn batch_values_do_not_depend_on_the_hidden_cards() {
    // Law 1.2.1: ogni rollout parte da un mondo campionato da quello che sa chi decide
    let g = midgame(200);
    let Pending::Decision { player, .. } = g.pending() else {
        unreachable!()
    };
    let other_world = g.determinize(*player, 1234);
    let cands = candidates(&g);
    let run = |state: &GameState| {
        let mut batch = RolloutBatch::new(state, &cands, batch_cfg(2, None)).unwrap();
        drive_with_tuber(&mut batch, cands.len());
        finished(&batch)
    };
    assert_eq!(run(&other_world), run(&g));
}

#[test]
fn with_depth_the_rollout_stops_at_the_first_viewer_decision_of_its_next_turn() {
    let g = midgame(120);
    let cands = candidates(&g);
    let Pending::Decision { player, .. } = g.pending() else {
        unreachable!()
    };
    let viewer = *player as u64;
    let n = g.num_players() as u64;
    // indice assoluto del turno: giro di tavolo e giocatore di turno
    let abs = |s: &GameState| (u64::from(s.turn()) - 1) * n + s.current_player() as u64;
    let root = abs(&g);
    let next_start = root + (viewer + n - root % n - 1) % n + 1;

    // riferimento: rollout completi, annotando lo stato alla prima decisione di chi decide
    // dall'inizio del suo turno successivo
    let mut full = RolloutBatch::new(&g, &cands, batch_cfg(2, None)).unwrap();
    let mut first: Vec<Option<GameState>> = vec![None; full.len()];
    let mut ais = viewer_ais(&full, 5, cands.len());
    loop {
        full.advance().unwrap();
        let waiting = full.waiting();
        if waiting.is_empty() {
            break;
        }
        for slot in waiting {
            let s = full.state(slot);
            if first[slot].is_none() && abs(s) >= next_start {
                first[slot] = Some(s.clone());
            }
            let index = ais[slot].choose_action_index(s).unwrap();
            full.apply(slot, index).unwrap();
        }
    }
    let full_values = full.values();

    let mut cut = RolloutBatch::new(&g, &cands, batch_cfg(2, Some(1))).unwrap();
    drive_with_tuber(&mut cut, cands.len());
    assert!(!cut.leaves().is_empty());
    for slot in 0..cut.len() {
        match cut.status(slot) {
            SlotStatus::Leaf => assert_eq!(Some(cut.state(slot)), first[slot].as_ref()),
            SlotStatus::Done(v) => {
                // partita finita prima del turno successivo: stesso esito del rollout completo
                assert!(first[slot].is_none());
                assert_eq!(Some(v), full_values[slot / cands.len()][slot % cands.len()]);
            }
            other => panic!("slot {slot} in stato {other:?}"),
        }
    }
}

#[test]
fn leaves_can_be_played_out_by_tuber_ai() {
    // per la valutazione mista λ·V + (1−λ)·rollout
    let g = midgame(120);
    let cands = candidates(&g);
    let mut batch = RolloutBatch::new(&g, &cands, batch_cfg(2, Some(1))).unwrap();
    drive_with_tuber(&mut batch, cands.len());
    assert!(!batch.leaves().is_empty());
    batch.playout_leaves().unwrap();
    assert!(batch.leaves().is_empty() && batch.waiting().is_empty());
    assert!(finished(&batch)
        .iter()
        .flatten()
        .all(|v| (0.0..=1.0).contains(v)));
}

#[test]
fn only_a_waiting_slot_accepts_a_legal_action() {
    let g = midgame(120);
    let cands = candidates(&g);
    let mut batch = RolloutBatch::new(&g, &cands, batch_cfg(1, None)).unwrap();
    assert!(
        batch.apply(0, cands[0]).is_err(),
        "prima di advance non aspetta nessuno"
    );
    batch.advance().unwrap();
    let slot = batch.waiting()[0];
    let illegal = (0..batch.state(slot).action_space_size())
        .find(|&i| batch.state(slot).decode_action(i).is_none())
        .unwrap();
    assert!(batch.apply(slot, illegal).is_err());
    assert_eq!(batch.status(slot), SlotStatus::Waiting);
}

#[test]
fn an_unfinished_batch_rollout_counts_as_a_draw() {
    let g = midgame(60);
    let cands = candidates(&g);
    let short = BatchConfig {
        max_steps: 0,
        ..batch_cfg(1, None)
    };
    let mut batch = RolloutBatch::new(&g, &cands, short).unwrap();
    batch.advance().unwrap();
    assert!(finished(&batch).iter().flatten().all(|&v| v == 0.25));
}

fn decider(g: &GameState) -> usize {
    match g.pending() {
        Pending::Decision { player, .. } => *player,
        other => panic!("nessuna decisione in attesa: {other:?}"),
    }
}

/// Gioca ogni seggio che aspetta con una TuberAi per slot e seggio, seminata come in
/// `rollout_matrix`; restituisce se almeno una decisione era di un avversario.
fn drive_every_seat_with_tuber(
    batch: &mut RolloutBatch,
    candidates: usize,
    players: usize,
) -> bool {
    drive_every_seat_from_world(batch, candidates, players, 0).0
}

/// Come `drive_every_seat_with_tuber` per un lotto che parte dal mondo `first_world`; restituisce
/// anche quante decisioni aspettavano con una sola azione legale.
fn drive_every_seat_from_world(
    batch: &mut RolloutBatch,
    candidates: usize,
    players: usize,
    first_world: usize,
) -> (bool, usize) {
    let mut ais: Vec<Vec<TuberAi>> = (0..batch.len())
        .map(|slot| {
            (0..players)
                .map(|p| {
                    let world = first_world + slot / candidates;
                    TuberAi::new(AiDifficulty::Hard, rollout_ai_seed(5, world, p))
                })
                .collect()
        })
        .collect();
    let (mut opponent, mut forced) = (false, 0);
    loop {
        batch.advance().unwrap();
        let waiting = batch.waiting();
        if waiting.is_empty() {
            return (opponent, forced);
        }
        for slot in waiting {
            let p = decider(batch.state(slot));
            opponent |= p != batch.viewer();
            forced += usize::from(batch.state(slot).legal_actions().len() == 1);
            let index = ais[slot][p].choose_action_index(batch.state(slot)).unwrap();
            batch.apply(slot, index).unwrap();
        }
    }
}

#[test]
fn forced_decisions_are_applied_without_asking_the_caller() {
    // con una sola azione legale il chiamante non ha scelta: il lotto la applica da sé e i rollout
    // restano quelli di `rollout_matrix` (D11 in docs/decisioni.md)
    let g = midgame(120);
    let cands = candidates(&g);
    let bc = BatchConfig {
        caller_opponents: true,
        ..batch_cfg(2, None)
    };
    let mut batch = RolloutBatch::new(&g, &cands, bc).unwrap();
    let (_, forced) = drive_every_seat_from_world(&mut batch, cands.len(), g.num_players(), 0);
    assert_eq!(forced, 0);
    assert_eq!(
        finished(&batch),
        rollout_matrix(&g, &cands, cfg(2)).unwrap()
    );
}

#[test]
fn a_batch_from_a_later_world_repeats_those_rows_of_the_full_batch() {
    // mondi a stadi (D11): un lotto che parte dal mondo 5, anche con meno candidate, rifà i mondi
    // 5.. del lotto intero
    let g = midgame(120);
    let cands = candidates(&g);
    let full_cfg = BatchConfig {
        caller_opponents: true,
        ..batch_cfg(2, None)
    };
    let mut full = RolloutBatch::new(&g, &cands, full_cfg).unwrap();
    drive_every_seat_with_tuber(&mut full, cands.len(), g.num_players());
    let part_cfg = BatchConfig {
        rollouts: 3,
        first_world: 5,
        ..full_cfg
    };
    let mut part = RolloutBatch::new(&g, &cands[1..], part_cfg).unwrap();
    drive_every_seat_from_world(&mut part, cands.len() - 1, g.num_players(), 5);
    let expected: Vec<Vec<f64>> = finished(&full)[5..]
        .iter()
        .map(|row| row[1..].to_vec())
        .collect();
    assert_eq!(finished(&part), expected);
}

#[test]
fn with_caller_opponents_every_seat_is_driven_from_outside() {
    // il chiamante come modello degli avversari: con le stesse TuberAi, gli stessi rollout
    let g = midgame(120);
    let cands = candidates(&g);
    let bc = BatchConfig {
        caller_opponents: true,
        ..batch_cfg(2, None)
    };
    let mut batch = RolloutBatch::new(&g, &cands, bc).unwrap();
    assert!(drive_every_seat_with_tuber(
        &mut batch,
        cands.len(),
        g.num_players()
    ));
    assert_eq!(
        finished(&batch),
        rollout_matrix(&g, &cands, cfg(2)).unwrap()
    );
}

#[test]
fn with_caller_opponents_the_rollout_still_stops_at_our_next_turn() {
    let g = midgame(120);
    let cands = candidates(&g);
    let run = |caller_opponents| {
        let bc = BatchConfig {
            caller_opponents,
            ..batch_cfg(2, Some(1))
        };
        let mut batch = RolloutBatch::new(&g, &cands, bc).unwrap();
        if caller_opponents {
            drive_every_seat_with_tuber(&mut batch, cands.len(), g.num_players());
        } else {
            drive_with_tuber(&mut batch, cands.len());
        }
        let leaves: Vec<GameState> = batch
            .leaves()
            .iter()
            .map(|&s| batch.state(s).clone())
            .collect();
        (batch.values(), leaves)
    };
    let (values, leaves) = run(true);
    assert!(!leaves.is_empty() && leaves.iter().all(|s| decider(s) == decider(&g)));
    assert_eq!((values, leaves), run(false));
}
