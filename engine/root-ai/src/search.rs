//! Ricerca al tavolo (PLAN T4.5, opzione A): rollout determinizzati giocati da [`TuberAi`].
//!
//! Per ogni rollout si campiona un mondo compatibile con quello che sa chi decide
//! ([`GameState::determinize`]); lo stesso mondo serve a tutte le azioni candidate (numeri casuali
//! comuni, meno varianza nel confronto). Dopo l'azione la partita la giocano fino in fondo le
//! IA `tuber-canis` in tutti i seggi.

use std::thread;

use root_engine::{GameState, Pending};

use crate::{AiDifficulty, TuberAi};

/// Parametri dei rollout.
#[derive(Clone, Copy, Debug)]
pub struct RolloutConfig {
    /// Mondi campionati per candidata.
    pub rollouts: usize,
    /// Livello di `TuberAi` per gli avversari nei rollout.
    pub difficulty: AiDifficulty,
    /// Livello di `TuberAi` per il seggio di chi decide (`None` = uguale a `difficulty`).
    pub viewer_difficulty: Option<AiDifficulty>,
    pub seed: u64,
    /// Passi (decisioni ed esiti casuali) oltre i quali la partita simulata è considerata patta.
    pub max_steps: usize,
    pub threads: usize,
}

/// Seed del rollout `i` (SplitMix64 su `seed + i`): mondi indipendenti fra loro.
fn mix(seed: u64, i: u64) -> u64 {
    let mut z = seed.wrapping_add(i.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Gioca `g` fino alla fine con una `TuberAi` per seggio. Quota di vittoria di `viewer`:
/// 1/k se è fra i k vincitori (Coalizione), 0 altrimenti, 1/N se la partita non finisce.
fn play_out(
    mut g: GameState,
    viewer: usize,
    cfg: &RolloutConfig,
    seed: u64,
) -> Result<f64, String> {
    let n = g.num_players();
    let viewer_diff = cfg.viewer_difficulty.unwrap_or(cfg.difficulty);
    let mut ais: Vec<TuberAi> = (0..n)
        .map(|p| {
            let d = if p == viewer {
                viewer_diff
            } else {
                cfg.difficulty
            };
            TuberAi::new(d, mix(seed, p as u64 + 1))
        })
        .collect();
    for _ in 0..cfg.max_steps {
        match g.pending() {
            Pending::GameOver { winners } => {
                return Ok(if winners.contains(&viewer) {
                    1.0 / winners.len() as f64
                } else {
                    0.0
                });
            }
            Pending::Chance(_) => {
                let outcome = g.sample_chance().map_err(|e| format!("{e:?}"))?;
                g.resolve_chance(outcome).map_err(|e| format!("{e:?}"))?;
            }
            Pending::Decision { player, .. } => {
                let player = *player;
                let action = ais[player]
                    .choose_action(&g)
                    .ok_or_else(|| format!("nessuna azione per il seggio {player}"))?;
                g.apply(action).map_err(|e| format!("{e:?}"))?;
            }
        }
    }
    Ok(1.0 / n as f64)
}

/// Il rollout `i`: un mondo, tutte le candidate.
fn rollout(
    state: &GameState,
    viewer: usize,
    candidates: &[usize],
    cfg: &RolloutConfig,
    i: usize,
) -> Result<Vec<f64>, String> {
    let seed = mix(cfg.seed, i as u64);
    let world = state.determinize(viewer, seed);
    candidates
        .iter()
        .map(|&index| {
            let mut g = world.clone();
            let action = g
                .decode_action(index)
                .ok_or_else(|| format!("azione {index} non legale"))?;
            g.apply(action).map_err(|e| format!("{e:?}"))?;
            play_out(g, viewer, cfg, seed)
        })
        .collect()
}

/// Matrice `(rollouts × candidates)` con la quota di vittoria di chi decide in ogni mondo
/// campionato (numeri casuali comuni fra candidate). Deterministica per `cfg.seed`.
pub fn rollout_matrix(
    state: &GameState,
    candidates: &[usize],
    cfg: RolloutConfig,
) -> Result<Vec<Vec<f64>>, String> {
    let Pending::Decision { player: viewer, .. } = state.pending() else {
        return Err("nessuna decisione in attesa".into());
    };
    let viewer = *viewer;
    if cfg.rollouts == 0 {
        return Err("servono almeno un rollout".into());
    }
    let threads = cfg.threads.clamp(1, cfg.rollouts);
    thread::scope(|s| {
        let handles: Vec<_> = (0..threads)
            .map(|t| {
                let cfg = &cfg;
                s.spawn(move || {
                    (t..cfg.rollouts)
                        .step_by(threads)
                        .map(|i| rollout(state, viewer, candidates, cfg, i).map(|v| (i, v)))
                        .collect::<Result<Vec<_>, String>>()
                })
            })
            .collect();
        let mut all = Vec::with_capacity(cfg.rollouts);
        for h in handles {
            let part = h
                .join()
                .map_err(|_| "thread dei rollout interrotto".to_string())??;
            all.extend(part);
        }
        all.sort_unstable_by_key(|(i, _)| *i);
        Ok::<_, String>(all.into_iter().map(|(_, v)| v).collect())
    })
}

/// Quota di vittoria media di chi decide in `state` per ogni azione candidata (indici dello
/// spazio piatto, `GameState::encode_action`). Deterministica per `cfg.seed`, qualunque sia il
/// numero di thread.
pub fn rollout_values(
    state: &GameState,
    candidates: &[usize],
    cfg: RolloutConfig,
) -> Result<Vec<f64>, String> {
    let per_rollout = rollout_matrix(state, candidates, cfg)?;
    // somma nell'ordine dei rollout: stesso risultato con qualunque numero di thread
    let mut values = vec![0.0; candidates.len()];
    for v in &per_rollout {
        for (acc, x) in values.iter_mut().zip(v) {
            *acc += x;
        }
    }
    Ok(values
        .into_iter()
        .map(|x| x / cfg.rollouts as f64)
        .collect())
}
