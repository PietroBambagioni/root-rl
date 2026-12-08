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

/// Seed della `TuberAi` di `player` nel rollout `rollout`, come in [`rollout_matrix`]: serve a
/// riprodurre un rollout guidando dall'esterno lo stesso seggio con la stessa IA.
pub fn rollout_ai_seed(seed: u64, rollout: usize, player: usize) -> u64 {
    mix(mix(seed, rollout as u64), player as u64 + 1)
}

/// Parametri di [`RolloutBatch`].
#[derive(Clone, Copy, Debug)]
pub struct BatchConfig {
    /// Mondi campionati per candidata.
    pub rollouts: usize,
    /// Livello di `TuberAi` per gli avversari.
    pub difficulty: AiDifficulty,
    /// Livello di `TuberAi` per il seggio di chi decide quando una foglia si gioca fino in fondo
    /// ([`RolloutBatch::playout_leaves`]; `None` = uguale a `difficulty`).
    pub viewer_difficulty: Option<AiDifficulty>,
    pub seed: u64,
    /// Passi (decisioni ed esiti casuali) oltre i quali la partita simulata è considerata patta.
    pub max_steps: usize,
    pub threads: usize,
    /// `None`: rollout fino alla fine (opzione A). `Some(d)`: il rollout si ferma (foglia) alla
    /// prima decisione di chi decide dall'inizio del suo `d`-esimo turno successivo (opzione B).
    pub depth: Option<u32>,
    /// Anche le decisioni degli avversari le prende il chiamante (es. la rete come modello degli
    /// avversari) invece delle loro `TuberAi`, che giocano solo in `playout_leaves`.
    pub caller_opponents: bool,
}

/// Stato di uno slot (un mondo × una candidata) di [`RolloutBatch`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SlotStatus {
    /// Da far avanzare con [`RolloutBatch::advance`].
    Running,
    /// Tocca a un seggio guidato dal chiamante: serve [`RolloutBatch::apply`].
    Waiting,
    /// Raggiunta la profondità: lo stato va valutato da fuori o finito con `playout_leaves`.
    Leaf,
    /// Partita finita (o oltre `max_steps`): quota di vittoria di chi decide, come in `play_out`.
    Done(f64),
}

struct Slot {
    g: GameState,
    /// Una IA per seggio; quella di chi decide gioca solo in `playout_leaves`.
    ais: Vec<TuberAi>,
    steps: usize,
    /// Indice assoluto del turno (`(giro − 1) · N + giocatore di turno`) all'ultimo passo.
    turn_index: u64,
    /// Turni di chi decide cominciati dopo lo stato di partenza.
    viewer_turns: u32,
    status: SlotStatus,
}

fn turn_index(g: &GameState) -> u64 {
    u64::from(g.turn().saturating_sub(1)) * g.num_players() as u64 + g.current_player() as u64
}

/// Numero di `k` in `(prev, new]` con `k ≡ viewer (mod n)`: inizi di turno di chi decide.
fn viewer_turn_starts(prev: u64, new: u64, viewer: u64, n: u64) -> u32 {
    let upto = |x: u64| if x < viewer { 0 } else { (x - viewer) / n + 1 };
    (upto(new) - upto(prev)) as u32
}

impl Slot {
    fn after_transition(&mut self, viewer: usize) {
        self.steps += 1;
        let n = self.g.num_players() as u64;
        let new = turn_index(&self.g);
        self.viewer_turns += viewer_turn_starts(self.turn_index, new, viewer as u64, n);
        self.turn_index = new;
    }

    /// Avanza fino alla prossima decisione di un seggio guidato dal chiamante (o alla fine). Con
    /// `viewer_by_ai` tutti i seggi li giocano le loro `TuberAi` e si arriva sempre alla fine.
    fn run(&mut self, viewer: usize, cfg: &BatchConfig, viewer_by_ai: bool) -> Result<(), String> {
        let n = self.g.num_players();
        while self.status == SlotStatus::Running {
            // stesso ordine di controlli di `play_out`: prima il limite di passi, poi la fine
            if self.steps >= cfg.max_steps {
                self.status = SlotStatus::Done(1.0 / n as f64);
                break;
            }
            match self.g.pending() {
                Pending::GameOver { winners } => {
                    self.status = SlotStatus::Done(if winners.contains(&viewer) {
                        1.0 / winners.len() as f64
                    } else {
                        0.0
                    });
                }
                Pending::Chance(_) => {
                    let outcome = self.g.sample_chance().map_err(|e| format!("{e:?}"))?;
                    self.g
                        .resolve_chance(outcome)
                        .map_err(|e| format!("{e:?}"))?;
                    self.after_transition(viewer);
                }
                Pending::Decision { player, .. } if *player == viewer && !viewer_by_ai => {
                    self.status = if cfg.depth.is_some_and(|d| self.viewer_turns >= d) {
                        SlotStatus::Leaf
                    } else {
                        SlotStatus::Waiting
                    };
                }
                Pending::Decision { .. } if cfg.caller_opponents && !viewer_by_ai => {
                    self.status = SlotStatus::Waiting;
                }
                Pending::Decision { player, .. } => {
                    let player = *player;
                    let action = self.ais[player]
                        .choose_action(&self.g)
                        .ok_or_else(|| format!("nessuna azione per il seggio {player}"))?;
                    self.g.apply(action).map_err(|e| format!("{e:?}"))?;
                    self.after_transition(viewer);
                }
            }
        }
        Ok(())
    }
}

/// Le `TuberAi` di uno slot, seminate come quelle del rollout `rollout` di [`rollout_matrix`].
fn slot_ais(cfg: &BatchConfig, viewer: usize, n: usize, rollout: usize) -> Vec<TuberAi> {
    (0..n)
        .map(|p| {
            let d = if p == viewer {
                cfg.viewer_difficulty.unwrap_or(cfg.difficulty)
            } else {
                cfg.difficulty
            };
            TuberAi::new(d, rollout_ai_seed(cfg.seed, rollout, p))
        })
        .collect()
}

/// Rollout determinizzati in cui le decisioni di chi decide (e, con `caller_opponents`, anche
/// quelle degli avversari) le prende il chiamante (la rete, in Python), PLAN T4.5. Gli slot sono `rollouts × candidates` (indice `rollout · candidates +
/// candidata`), con gli stessi mondi, seed e IA avversarie di [`rollout_matrix`]: guidando il
/// nostro seggio con la `TuberAi` di [`rollout_ai_seed`] si ottengono gli stessi valori.
pub struct RolloutBatch {
    viewer: usize,
    candidates: usize,
    cfg: BatchConfig,
    slots: Vec<Slot>,
}

impl RolloutBatch {
    pub fn new(state: &GameState, candidates: &[usize], cfg: BatchConfig) -> Result<Self, String> {
        let Pending::Decision { player: viewer, .. } = state.pending() else {
            return Err("nessuna decisione in attesa".into());
        };
        let viewer = *viewer;
        if cfg.rollouts == 0 || candidates.is_empty() {
            return Err("servono almeno un rollout e una candidata".into());
        }
        let n = state.num_players();
        let root_turn = turn_index(state);
        let mut slots = Vec::with_capacity(cfg.rollouts * candidates.len());
        for i in 0..cfg.rollouts {
            let world = state.determinize(viewer, mix(cfg.seed, i as u64));
            for &index in candidates {
                let mut g = world.clone();
                let action = g
                    .decode_action(index)
                    .ok_or_else(|| format!("azione {index} non legale"))?;
                g.apply(action).map_err(|e| format!("{e:?}"))?;
                let ais = slot_ais(&cfg, viewer, n, i);
                let turn = turn_index(&g);
                slots.push(Slot {
                    viewer_turns: viewer_turn_starts(root_turn, turn, viewer as u64, n as u64),
                    g,
                    ais,
                    steps: 0,
                    turn_index: turn,
                    status: SlotStatus::Running,
                });
            }
        }
        Ok(Self {
            viewer,
            candidates: candidates.len(),
            cfg,
            slots,
        })
    }

    /// Slot da stati già pronti (T4.5, opzione C: le foglie di fine turno dell'albero di ricerca),
    /// discendenti di `root`: uno slot per stato, profondità contata dal turno di `root`, `TuberAi`
    /// dello slot `k` seminate come il rollout `k` di [`rollout_matrix`]. `cfg.rollouts` non conta.
    pub fn from_states(
        root: &GameState,
        states: Vec<GameState>,
        cfg: BatchConfig,
    ) -> Result<Self, String> {
        let Pending::Decision { player: viewer, .. } = root.pending() else {
            return Err("nessuna decisione in attesa".into());
        };
        let viewer = *viewer;
        if states.is_empty() {
            return Err("serve almeno uno stato".into());
        }
        let n = root.num_players();
        let root_turn = turn_index(root);
        let slots = states
            .into_iter()
            .enumerate()
            .map(|(k, g)| {
                let turn = turn_index(&g);
                if turn < root_turn {
                    return Err(format!("lo stato {k} viene prima della radice"));
                }
                Ok(Slot {
                    viewer_turns: viewer_turn_starts(root_turn, turn, viewer as u64, n as u64),
                    ais: slot_ais(&cfg, viewer, n, k),
                    g,
                    steps: 0,
                    turn_index: turn,
                    status: SlotStatus::Running,
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        Ok(Self {
            viewer,
            candidates: 1,
            cfg,
            slots,
        })
    }

    pub fn viewer(&self) -> usize {
        self.viewer
    }

    pub fn len(&self) -> usize {
        self.slots.len()
    }

    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    pub fn status(&self, slot: usize) -> SlotStatus {
        self.slots[slot].status
    }

    pub fn state(&self, slot: usize) -> &GameState {
        &self.slots[slot].g
    }

    fn with_status(&self, status: SlotStatus) -> Vec<usize> {
        (0..self.slots.len())
            .filter(|&s| self.slots[s].status == status)
            .collect()
    }

    /// Slot in cui tocca a un seggio guidato dal chiamante.
    pub fn waiting(&self) -> Vec<usize> {
        self.with_status(SlotStatus::Waiting)
    }

    /// Slot fermi alla profondità `depth`.
    pub fn leaves(&self) -> Vec<usize> {
        self.with_status(SlotStatus::Leaf)
    }

    fn run_all(&mut self, viewer_by_ai: bool) -> Result<(), String> {
        let threads = self.cfg.threads.clamp(1, self.slots.len().max(1));
        let chunk = self.slots.len().div_ceil(threads).max(1);
        let (viewer, cfg) = (self.viewer, self.cfg);
        thread::scope(|s| {
            let handles: Vec<_> = self
                .slots
                .chunks_mut(chunk)
                .map(|part| {
                    s.spawn(move || {
                        part.iter_mut()
                            .try_for_each(|slot| slot.run(viewer, &cfg, viewer_by_ai))
                    })
                })
                .collect();
            for h in handles {
                h.join()
                    .map_err(|_| "thread dei rollout interrotto".to_string())??;
            }
            Ok(())
        })
    }

    /// Fa avanzare in parallelo gli slot in corso (caso e seggi delle `TuberAi`) finché ognuno
    /// aspetta il chiamante, è una foglia o è finito. Deterministico con qualunque numero di thread.
    pub fn advance(&mut self) -> Result<(), String> {
        self.run_all(false)
    }

    /// Applica la decisione del seggio di turno (indice dello spazio piatto) in uno slot che aspetta.
    pub fn apply(&mut self, slot: usize, index: usize) -> Result<(), String> {
        let viewer = self.viewer;
        let s = &mut self.slots[slot];
        if s.status != SlotStatus::Waiting {
            return Err(format!("lo slot {slot} non aspetta una decisione"));
        }
        let action =
            s.g.decode_action(index)
                .ok_or_else(|| format!("azione {index} non legale"))?;
        s.g.apply(action).map_err(|e| format!("{e:?}"))?;
        s.after_transition(viewer);
        s.status = SlotStatus::Running;
        Ok(())
    }

    /// Gioca fino in fondo le foglie con le `TuberAi` dello slot in tutti i seggi.
    pub fn playout_leaves(&mut self) -> Result<(), String> {
        for s in &mut self.slots {
            if s.status == SlotStatus::Leaf {
                s.status = SlotStatus::Running;
            }
        }
        self.run_all(true)
    }

    /// Matrice `rollouts × candidates`: la quota di vittoria degli slot finiti, `None` per gli altri.
    pub fn values(&self) -> Vec<Vec<Option<f64>>> {
        self.slots
            .chunks(self.candidates)
            .map(|row| {
                row.iter()
                    .map(|s| match s.status {
                        SlotStatus::Done(v) => Some(v),
                        _ => None,
                    })
                    .collect()
            })
            .collect()
    }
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
