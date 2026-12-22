//! Binding Python del motore (T3.5): una partita come oggetto `Game`, con azioni come indici in
//! uno spazio fisso, maschera e osservazioni come array numpy (vedi `root-engine/src/encoding.rs`).

use std::sync::Arc;

use numpy::{IntoPyArray, PyArray1, PyArray2, PyArray3, PyArrayMethods};
use pyo3::exceptions::{PyIndexError, PyValueError};
use pyo3::prelude::*;
use root_ai::search::{
    rollout_ai_seed as core_rollout_ai_seed, rollout_matrix, rollout_values, BatchConfig,
    RolloutBatch as CoreRolloutBatch, RolloutConfig,
};
use root_ai::{
    agreement::{replay_agreement, replay_agreement_details},
    AiDifficulty, TuberAi as RustTuberAi,
};
use root_engine::{
    clearing_feature_names, export_replay_samples, CardDb, CardId, ChanceOutcome, Config, Faction,
    GameState, Map, OracleMirror as CoreOracleMirror, Pending, Table as CoreTable,
    CLEARING_ACTIONS, CLEARING_FEATURES, EDGE_CHANNELS, MAX_CLEARINGS, MAX_NODES,
};

fn value_error(e: impl std::fmt::Debug) -> PyErr {
    PyValueError::new_err(format!("{e:?}"))
}

fn parse_difficulty(level: &str) -> PyResult<AiDifficulty> {
    AiDifficulty::parse(level).ok_or_else(|| {
        PyValueError::new_err(format!(
            "livello IA sconosciuto: {level} (attesi: easy, medium, hard)"
        ))
    })
}

#[pyclass(module = "root_rs")]
#[derive(Clone)]
struct Game {
    g: GameState,
}

#[pymethods]
impl Game {
    /// `map_json` e `cards_json` sono il contenuto di `data/maps/<mappa>.json` e
    /// `data/cards/base.json`; `factions` in ordine di turno ("marquise", "eyrie", "alliance",
    /// "vagabond", "lizard", "riverfolk", "duchy", "corvid", "hundreds", "keepers");
    /// `random_suits`: semi delle radure dai segnalini mescolati (Law A.1);
    /// `digital_sympathy_vp`: punti Simpatia come nel gioco digitale invece che dalla plancia
    /// (Law 8.4.2.III, T4.10), per i checkpoint da confrontare con le IA del gioco.
    #[new]
    #[pyo3(signature = (map_json, cards_json, factions, seed, random_suits = false, digital_sympathy_vp = false))]
    fn new(
        map_json: &str,
        cards_json: &str,
        factions: Vec<String>,
        seed: u64,
        random_suits: bool,
        digital_sympathy_vp: bool,
    ) -> PyResult<Self> {
        let map = Map::from_json(map_json).map_err(value_error)?;
        let cards = CardDb::from_json(cards_json).map_err(value_error)?;
        let factions = factions
            .iter()
            .map(|f| match f.as_str() {
                "marquise" => Ok(Faction::Marquise),
                "eyrie" => Ok(Faction::Eyrie),
                "alliance" => Ok(Faction::Alliance),
                "vagabond" => Ok(Faction::Vagabond),
                "lizard" => Ok(Faction::Lizard),
                "riverfolk" => Ok(Faction::Riverfolk),
                "duchy" => Ok(Faction::Duchy),
                "corvid" => Ok(Faction::Corvid),
                "hundreds" => Ok(Faction::Hundreds),
                "keepers" => Ok(Faction::Keepers),
                other => Err(PyValueError::new_err(format!(
                    "fazione sconosciuta: {other}"
                ))),
            })
            .collect::<PyResult<Vec<_>>>()?;
        let config = Config {
            factions,
            seed,
            random_suits,
        };
        let mut g = GameState::new(Arc::new(map), Arc::new(cards), config).map_err(value_error)?;
        g.set_digital_sympathy_vp(digital_sympathy_vp);
        Ok(Self { g })
    }

    #[classattr]
    const CLEARING_FEATURES: usize = CLEARING_FEATURES;
    #[classattr]
    const MAX_CLEARINGS: usize = MAX_CLEARINGS;
    /// Nodi del grafo: radure, poi foreste (righe dell'osservazione, azioni `clearing`/`forest`).
    #[classattr]
    const MAX_NODES: usize = MAX_NODES;
    #[classattr]
    const CLEARING_ACTIONS: usize = CLEARING_ACTIONS;
    /// Canali dell'adiacenza restituita da `Game.adjacency()` (sentieri, foreste, chiusi, lago/fiumi).
    #[classattr]
    const EDGE_CHANNELS: usize = EDGE_CHANNELS;

    /// Nome di ogni colonna delle radure in `observe` (es. `p1:warriors`, `p2:token:Sympathy`).
    #[classattr]
    #[allow(non_snake_case)]
    fn CLEARING_FEATURE_NAMES() -> Vec<String> {
        clearing_feature_names()
    }

    #[getter]
    fn num_players(&self) -> usize {
        self.g.num_players()
    }

    #[getter]
    fn action_space_size(&self) -> usize {
        self.g.action_space_size()
    }

    /// Nome di ogni indice delle azioni (es. `button:Craft`, `clearing:3`, `card:fox_anvil`).
    #[getter]
    fn action_names(&self) -> Vec<String> {
        self.g.action_names()
    }

    #[getter]
    fn global_features(&self) -> usize {
        self.g.global_features()
    }

    /// Nome di ogni elemento del vettore globale di `observe` (es. `p1:vp`, `hand:fox_anvil`).
    #[getter]
    fn global_feature_names(&self) -> Vec<String> {
        self.g.global_feature_names()
    }

    #[getter]
    fn digital_sympathy_vp(&self) -> bool {
        self.g.digital_sympathy_vp()
    }

    /// Chi deve decidere; None se si aspetta un evento casuale o la partita è finita.
    #[getter]
    fn decider(&self) -> Option<usize> {
        match self.g.pending() {
            Pending::Decision { player, .. } => Some(*player),
            _ => None,
        }
    }

    #[getter]
    fn is_chance(&self) -> bool {
        matches!(self.g.pending(), Pending::Chance(_))
    }

    #[getter]
    fn winner(&self) -> Option<usize> {
        match self.g.pending() {
            Pending::GameOver { winners } => Some(winners[0]),
            _ => None,
        }
    }

    /// Vincitori, compreso il Vagabondo in coalizione (Law 9.2.8); vuoto se la partita continua.
    #[getter]
    fn winners(&self) -> Vec<usize> {
        match self.g.pending() {
            Pending::GameOver { winners } => winners.clone(),
            _ => Vec::new(),
        }
    }

    #[getter]
    fn turn(&self) -> u32 {
        self.g.turn()
    }

    fn vp(&self, player: usize) -> PyResult<u32> {
        self.check_player(player)?;
        Ok(self.g.vp(player))
    }

    /// True se `player` ha attivato una carta Dominio (Law 3.3.1: fuori dal tracciato VP).
    fn has_dominance(&self, player: usize) -> PyResult<bool> {
        self.check_player(player)?;
        Ok(self.g.active_dominance(player).is_some())
    }

    /// Seggio del partner di Coalizione del Vagabondo `player` (Law 9.2.8), o None.
    fn coalition_partner(&self, player: usize) -> PyResult<Option<usize>> {
        self.check_player(player)?;
        Ok(self.g.vagabond_coalition(player))
    }

    fn action_mask<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u8>> {
        self.g.action_mask().into_pyarray(py)
    }

    /// Applica l'azione con questo indice (ValueError se non è legale).
    fn step(&mut self, index: usize) -> PyResult<()> {
        let action = self
            .g
            .decode_action(index)
            .ok_or_else(|| PyValueError::new_err(format!("azione {index} non legale")))?;
        self.g.apply(action).map_err(value_error)
    }

    /// Risolve gli eventi casuali in attesa con il generatore della partita (deterministico).
    fn resolve_chances(&mut self) -> PyResult<()> {
        while matches!(self.g.pending(), Pending::Chance(_)) {
            let outcome = self.g.sample_chance().map_err(value_error)?;
            self.g.resolve_chance(outcome).map_err(value_error)?;
        }
        Ok(())
    }

    /// (nodi `MAX_NODES × CLEARING_FEATURES`, vettore globale), visti da `viewer`.
    #[allow(clippy::type_complexity)]
    fn observe<'py>(
        &self,
        py: Python<'py>,
        viewer: usize,
    ) -> PyResult<(Bound<'py, PyArray2<f32>>, Bound<'py, PyArray1<f32>>)> {
        self.check_player(viewer)?;
        let o = self.g.observe(viewer);
        let clearings = o
            .clearings
            .into_pyarray(py)
            .reshape([MAX_NODES, CLEARING_FEATURES])?;
        Ok((clearings, o.global.into_pyarray(py)))
    }

    /// Adiacenza fra i nodi (`EDGE_CHANNELS × MAX_NODES × MAX_NODES`): canale 0 sentieri aperti,
    /// canale 1 foreste, canale 2 sentieri chiusi, canale 3 lago/fiumi (`GameState::node_adjacency`).
    fn adjacency<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray3<f32>>> {
        self.g
            .node_adjacency()
            .into_pyarray(py)
            .reshape([EDGE_CHANNELS, MAX_NODES, MAX_NODES])
    }

    /// Le azioni legali in chiaro (per il debug).
    fn describe_legal(&self) -> Vec<(usize, String)> {
        self.g
            .legal_actions()
            .into_iter()
            .filter_map(|a| Some((self.g.encode_action(a)?, format!("{a:?}"))))
            .collect()
    }

    fn describe_pending(&self) -> String {
        format!("{:?}", self.g.pending())
    }

    fn clone(&self) -> Self {
        Clone::clone(self)
    }

    fn __copy__(&self) -> Self {
        Clone::clone(self)
    }

    /// Indice d'azione scelto dall'euristica `tuber-canis` (stateless; per mantenere il piano di
    /// turno usa `root_rs.TuberAi`).
    #[pyo3(signature = (level = "hard", seed = 0))]
    fn ai_action(&self, level: &str, seed: u64) -> PyResult<Option<usize>> {
        let diff = parse_difficulty(level)?;
        let mut ai = RustTuberAi::new(diff, seed);
        Ok(ai.choose_action_index(&self.g))
    }

    /// Ricerca al tavolo (T4.5): quota di vittoria media di chi decide per ogni indice in
    /// `candidates`, su `rollouts` mondi compatibili con quello che sa, giocati fino in fondo da
    /// `tuber-canis` (avversari a livello `level`, nostro seggio a `viewer_level` se indicato).
    #[pyo3(signature = (candidates, rollouts, level = "hard", seed = 0, threads = 1, max_steps = 5000, viewer_level = None))]
    #[allow(clippy::too_many_arguments)]
    fn rollout_values(
        &self,
        py: Python<'_>,
        candidates: Vec<usize>,
        rollouts: usize,
        level: &str,
        seed: u64,
        threads: usize,
        max_steps: usize,
        viewer_level: Option<&str>,
    ) -> PyResult<Vec<f64>> {
        let cfg = RolloutConfig {
            rollouts,
            difficulty: parse_difficulty(level)?,
            viewer_difficulty: viewer_level.map(parse_difficulty).transpose()?,
            seed,
            max_steps,
            threads,
        };
        py.allow_threads(|| rollout_values(&self.g, &candidates, cfg))
            .map_err(PyValueError::new_err)
    }

    /// Matrice `(rollouts × candidates)` dei singoli rollout CRN (per test statistici appaiati).
    #[pyo3(signature = (candidates, rollouts, level = "hard", seed = 0, threads = 1, max_steps = 5000, viewer_level = None))]
    #[allow(clippy::too_many_arguments)]
    fn rollout_matrix(
        &self,
        py: Python<'_>,
        candidates: Vec<usize>,
        rollouts: usize,
        level: &str,
        seed: u64,
        threads: usize,
        max_steps: usize,
        viewer_level: Option<&str>,
    ) -> PyResult<Vec<Vec<f64>>> {
        let cfg = RolloutConfig {
            rollouts,
            difficulty: parse_difficulty(level)?,
            viewer_difficulty: viewer_level.map(parse_difficulty).transpose()?,
            seed,
            max_steps,
            threads,
        };
        py.allow_threads(|| rollout_matrix(&self.g, &candidates, cfg))
            .map_err(PyValueError::new_err)
    }

    /// Rollout guidati dall'esterno (T4.5, opzioni A/B): gli stessi mondi e avversari di
    /// `rollout_matrix`, ma le decisioni del nostro seggio le prende il chiamante (`advance`,
    /// `waiting`, `apply`). Con `depth` ogni rollout si ferma alla nostra prima decisione dal
    /// `depth`-esimo turno successivo (`leaves`), da valutare con la rete o con `playout_leaves`.
    /// Con `caller_opponents` anche le decisioni degli avversari aspettano il chiamante. Le
    /// decisioni con una sola azione legale le applica il lotto. `first_world` fa partire i mondi
    /// da quell'indice, gli stessi del lotto intero (mondi a stadi).
    #[pyo3(signature = (candidates, rollouts, level = "hard", seed = 0, threads = 1, max_steps = 5000, viewer_level = None, depth = None, caller_opponents = false, first_world = 0))]
    #[allow(clippy::too_many_arguments)]
    fn rollout_batch(
        &self,
        candidates: Vec<usize>,
        rollouts: usize,
        level: &str,
        seed: u64,
        threads: usize,
        max_steps: usize,
        viewer_level: Option<&str>,
        depth: Option<u32>,
        caller_opponents: bool,
        first_world: usize,
    ) -> PyResult<RolloutBatch> {
        let cfg = BatchConfig {
            rollouts,
            difficulty: parse_difficulty(level)?,
            viewer_difficulty: viewer_level.map(parse_difficulty).transpose()?,
            seed,
            max_steps,
            threads,
            depth,
            caller_opponents,
            first_world,
        };
        Ok(RolloutBatch {
            inner: CoreRolloutBatch::new(&self.g, &candidates, cfg)
                .map_err(PyValueError::new_err)?,
        })
    }
}

/// Rollout guidati dall'esterno (T4.5): slot `rollouts × candidates`, indice
/// `rollout · len(candidates) + candidata`.
#[pyclass(module = "root_rs")]
struct RolloutBatch {
    inner: CoreRolloutBatch,
}

impl RolloutBatch {
    fn check(&self, slot: usize) -> PyResult<()> {
        if slot < self.inner.len() {
            Ok(())
        } else {
            Err(PyIndexError::new_err(format!(
                "slot {slot} fuori dai {} del batch",
                self.inner.len()
            )))
        }
    }
}

#[pymethods]
impl RolloutBatch {
    /// Il seggio di chi decide.
    #[getter]
    fn viewer(&self) -> usize {
        self.inner.viewer()
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    /// Fa avanzare caso e avversari finché ogni slot aspetta noi, è una foglia o è finito.
    fn advance(&mut self, py: Python<'_>) -> PyResult<()> {
        let inner = &mut self.inner;
        py.allow_threads(|| inner.advance())
            .map_err(PyValueError::new_err)
    }

    /// Slot in cui tocca a un seggio guidato dal chiamante (il nostro, e gli avversari con
    /// `caller_opponents`).
    fn waiting(&self) -> Vec<usize> {
        self.inner.waiting()
    }

    /// Slot fermi alla profondità `depth`.
    fn leaves(&self) -> Vec<usize> {
        self.inner.leaves()
    }

    /// Copia della partita di uno slot (per osservazione, maschera, adiacenza e VP).
    fn game(&self, slot: usize) -> PyResult<Game> {
        self.check(slot)?;
        Ok(Game {
            g: self.inner.state(slot).clone(),
        })
    }

    /// Le decisioni del seggio di turno (indici dello spazio piatto) negli slot indicati, che
    /// devono aspettarle.
    fn apply(&mut self, slots: Vec<usize>, actions: Vec<usize>) -> PyResult<()> {
        if slots.len() != actions.len() {
            return Err(PyValueError::new_err(format!(
                "{} slot ma {} azioni",
                slots.len(),
                actions.len()
            )));
        }
        for (&slot, &action) in slots.iter().zip(&actions) {
            self.check(slot)?;
            self.inner
                .apply(slot, action)
                .map_err(PyValueError::new_err)?;
        }
        Ok(())
    }

    /// Gioca fino in fondo le foglie con `TuberAi` in tutti i seggi (il nostro a `viewer_level`).
    fn playout_leaves(&mut self, py: Python<'_>) -> PyResult<()> {
        let inner = &mut self.inner;
        py.allow_threads(|| inner.playout_leaves())
            .map_err(PyValueError::new_err)
    }

    /// Matrice `rollouts × candidates` con la nostra quota di vittoria negli slot finiti, `None`
    /// negli altri.
    fn values(&self) -> Vec<Vec<Option<f64>>> {
        self.inner.values()
    }
}

/// Seed della `TuberAi` di `player` nel rollout `rollout` (come in `rollout_matrix`): serve a
/// riprodurre i rollout guidando il nostro seggio con la stessa IA.
#[pyfunction]
fn rollout_ai_seed(seed: u64, rollout: usize, player: usize) -> u64 {
    core_rollout_ai_seed(seed, rollout, player)
}

/// Agente euristico `tuber-canis` (Easy / Medium / Hard) con stato per-turno e RNG deterministico.
/// Chiamabile anche come `bot(game, rng) -> int`, compatibile con `rl/arena.py` e `rl/ppo.py`.
#[pyclass(module = "root_rs")]
#[derive(Clone)]
struct TuberAi {
    inner: RustTuberAi,
}

#[pymethods]
impl TuberAi {
    #[new]
    #[pyo3(signature = (level = "hard", seed = 0))]
    fn new(level: &str, seed: u64) -> PyResult<Self> {
        let diff = parse_difficulty(level)?;
        Ok(Self {
            inner: RustTuberAi::new(diff, seed),
        })
    }

    #[getter]
    fn level(&self) -> &'static str {
        match self.inner.difficulty() {
            AiDifficulty::Easy => "easy",
            AiDifficulty::Medium => "medium",
            AiDifficulty::Hard => "hard",
        }
    }

    /// Azzera la cache di turno (da chiamare se si riusa la stessa istanza su una nuova partita).
    fn reset(&mut self) {
        self.inner.reset();
    }

    /// Restituisce l'indice d'azione legale per la decisione pendente, o None se chance/fine partita.
    fn choose_action(&mut self, game: &Game) -> Option<usize> {
        self.inner.choose_action_index(&game.g)
    }

    /// Interfaccia `Bot = (game, rng?) -> int` per `rl/arena.py` e `rl/ppo.py`.
    #[pyo3(signature = (game, _rng = None))]
    fn __call__(&mut self, game: &Game, _rng: Option<&Bound<'_, PyAny>>) -> PyResult<usize> {
        self.inner
            .choose_action_index(&game.g)
            .ok_or_else(|| PyValueError::new_err("nessuna decisione pendente per TuberAi"))
    }
}

impl Game {
    fn check_player(&self, player: usize) -> PyResult<()> {
        if player < self.g.num_players() {
            Ok(())
        } else {
            Err(PyValueError::new_err(format!(
                "giocatore {player} inesistente"
            )))
        }
    }
}

/// Rigioca un JSON prodotto da `tools/oracle/oracle_to_replay.py` ed esporta i campioni
/// `(clearings, global, mask, action, faction, truncated)` del percorso trovato (T4.8).
#[pyfunction]
#[pyo3(signature = (replay_json, map_json, cards_json, skip_forced = true))]
#[allow(clippy::type_complexity)]
fn replay_samples<'py>(
    py: Python<'py>,
    replay_json: &str,
    map_json: &str,
    cards_json: &str,
    skip_forced: bool,
) -> PyResult<(
    Bound<'py, PyArray3<f32>>,
    Bound<'py, PyArray2<f32>>,
    Bound<'py, PyArray2<u8>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<u8>>,
    bool,
)> {
    let s = py
        .allow_threads(|| export_replay_samples(replay_json, map_json, cards_json, skip_forced))
        .map_err(PyValueError::new_err)?;
    let n = s.count;
    let clearings = s
        .clearings
        .into_pyarray(py)
        .reshape([n, MAX_NODES, CLEARING_FEATURES])?;
    let global = s.global.into_pyarray(py).reshape([n, s.global_features])?;
    let mask = s.mask.into_pyarray(py).reshape([n, s.action_space_size])?;
    Ok((
        clearings,
        global,
        mask,
        s.action.into_pyarray(py),
        s.faction.into_pyarray(py),
        s.truncated,
    ))
}

/// Concordanza di `TuberAi` con le mosse del gioco lungo un replay (T4.8): una riga
/// `(giocatore, fazione, passo, scelte legali, stessa mossa)` per decisione non forzata.
#[pyfunction]
#[pyo3(signature = (replay_json, map_json, cards_json, level = "hard", seed = 0))]
#[allow(clippy::type_complexity)]
fn replay_ai_agreement(
    py: Python<'_>,
    replay_json: &str,
    map_json: &str,
    cards_json: &str,
    level: &str,
    seed: u64,
) -> PyResult<Vec<(usize, String, String, usize, bool)>> {
    let diff = parse_difficulty(level)?;
    let rows = py
        .allow_threads(|| replay_agreement(replay_json, map_json, cards_json, diff, seed))
        .map_err(PyValueError::new_err)?;
    Ok(rows
        .into_iter()
        .map(|r| (r.player, r.faction, r.step, r.legal, r.agree))
        .collect())
}

#[pyfunction]
#[pyo3(signature = (replay_json, map_json, cards_json, level = "hard", seed = 0))]
#[allow(clippy::type_complexity)]
fn replay_ai_agreement_details(
    py: Python<'_>,
    replay_json: &str,
    map_json: &str,
    cards_json: &str,
    level: &str,
    seed: u64,
) -> PyResult<Vec<(usize, String, String, String, String, bool)>> {
    let diff = parse_difficulty(level)?;
    py.allow_threads(|| replay_agreement_details(replay_json, map_json, cards_json, diff, seed))
        .map_err(PyValueError::new_err)
}

/// Specchio incrementale del motore contro una partita live del gioco digitale (T4.7).
#[pyclass(module = "root_rs")]
struct OracleMirror {
    inner: CoreOracleMirror,
}

#[pymethods]
impl OracleMirror {
    #[new]
    #[pyo3(signature = (map_json, cards_json, factions, suits, deck, quests = None, ruin_items = None))]
    fn new(
        map_json: &str,
        cards_json: &str,
        factions: Vec<String>,
        suits: Vec<String>,
        deck: Vec<String>,
        quests: Option<Vec<String>>,
        ruin_items: Option<Vec<String>>,
    ) -> PyResult<Self> {
        let inner = CoreOracleMirror::new(
            map_json, cards_json, &factions, &suits, deck, quests, ruin_items,
        )
        .map_err(PyValueError::new_err)?;
        Ok(Self { inner })
    }

    #[pyo3(signature = (quests = None, ruin_items = None))]
    fn set_vagabond_setup(
        &mut self,
        quests: Option<Vec<String>>,
        ruin_items: Option<Vec<String>>,
    ) -> PyResult<()> {
        self.inner
            .set_vagabond_setup(quests, ruin_items)
            .map_err(PyValueError::new_err)
    }

    #[pyo3(signature = (projection_json, new_dice = Vec::new(), new_refills = Vec::new(), drawn_after_refill = Vec::new()))]
    fn sync(
        &mut self,
        py: Python<'_>,
        projection_json: &str,
        new_dice: Vec<[u8; 2]>,
        new_refills: Vec<Vec<String>>,
        drawn_after_refill: Vec<String>,
    ) -> PyResult<usize> {
        py.allow_threads(|| {
            self.inner
                .sync_json(projection_json, new_dice, new_refills, drawn_after_refill)
        })
        .map_err(PyValueError::new_err)
    }

    #[pyo3(signature = (decider = None))]
    fn state(&self, decider: Option<usize>) -> Option<Game> {
        self.inner.state(decider).map(|g| Game { g })
    }

    fn candidate_deciders(&self) -> Vec<Option<usize>> {
        self.inner.candidate_deciders()
    }

    #[pyo3(signature = (seat, step_prefix = "", extra_dice = Vec::new(), clearing_hint = None, hits_hint = None))]
    fn find_decision(
        &self,
        py: Python<'_>,
        seat: usize,
        step_prefix: &str,
        extra_dice: Vec<[u8; 2]>,
        clearing_hint: Option<usize>,
        hits_hint: Option<u8>,
    ) -> Option<Game> {
        let prefix = step_prefix.to_string();
        py.allow_threads(|| {
            self.inner
                .find_decision(seat, &prefix, extra_dice, clearing_hint, hits_hint)
        })
        .map(|g| Game { g })
    }
}

/// Una partita vera seguita dal posto di chi viene assistito (T6.2, `root-engine/src/table.rs`).
/// `point` è la posizione fra i punti di `view`; le carte sono i loro id.
#[pyclass(module = "root_rs")]
#[derive(Clone)]
struct Table {
    inner: CoreTable,
}

#[pymethods]
impl Table {
    /// `game`: partita appena creata come quella vera (mappa, fazioni, ordine), con un mazzo
    /// qualsiasi.
    #[new]
    fn new(game: &Game, viewer: usize) -> PyResult<Self> {
        let inner = CoreTable::new(game.g.clone(), viewer).map_err(value_error)?;
        Ok(Self { inner })
    }

    #[getter]
    fn viewer(&self) -> usize {
        self.inner.viewer()
    }

    /// I punti in cui può essere la partita, in JSON (`root-engine/src/view.rs`).
    fn view(&self) -> PyResult<String> {
        self.inner.view().map_err(value_error)
    }

    /// La partita plausibile del punto, per reti e ricerca.
    fn game(&self, point: usize) -> PyResult<Game> {
        let points = self.inner.points();
        let point = points
            .get(point)
            .ok_or_else(|| PyIndexError::new_err(format!("i punti sono {}", points.len())))?;
        Ok(Game { g: point.game() })
    }

    /// Una risposta fra le `answers` del punto.
    fn act(&mut self, point: usize, action: usize) -> PyResult<()> {
        self.inner.act(point, action).map_err(value_error)
    }

    /// L'esito dell'evento casuale del punto, come `ChanceOutcome`: i dadi, un indice o un ordine.
    #[pyo3(signature = (point, *, dice = None, index = None, order = None))]
    fn chance(
        &mut self,
        point: usize,
        dice: Option<[u8; 2]>,
        index: Option<usize>,
        order: Option<Vec<usize>>,
    ) -> PyResult<()> {
        let outcome = match (dice, index, order) {
            (Some(dice), None, None) => ChanceOutcome::Dice(dice),
            (None, Some(index), None) => ChanceOutcome::Index(index),
            (None, None, Some(order)) => ChanceOutcome::Permutation(order),
            _ => {
                return Err(PyValueError::new_err(
                    "serve uno solo fra dice, index e order",
                ))
            }
        };
        self.inner.chance(point, outcome).map_err(value_error)
    }

    /// Il mazzo si rimescola.
    fn shuffle(&mut self, point: usize) -> PyResult<()> {
        self.inner.shuffle(point).map_err(value_error)
    }

    /// Le carte che può essere la carta `i` fra le `unknown` del punto, una per tipo.
    fn candidates(&self, point: usize, i: usize) -> PyResult<Vec<CardId>> {
        self.inner.candidates(point, i).map_err(value_error)
    }

    /// Fra le `unknown` del punto, nella zona della `i`, c'è una carta del tipo di `card`.
    fn identify(&mut self, point: usize, i: usize, card: CardId) -> PyResult<()> {
        self.inner.identify(point, i, card).map_err(value_error)
    }

    /// Se adesso si può correggere, cioè se non c'è una mossa a metà.
    fn can_correct(&self) -> bool {
        self.inner.can_correct()
    }

    /// Al tavolo c'è qualcosa di diverso, in qualunque punto si sia: `correction` è una
    /// `Correction` in JSON (`root-engine/src/correct.rs`), `player` di chi è.
    fn correct(&mut self, player: usize, correction: &str) -> PyResult<()> {
        let correction = correction.parse().map_err(value_error)?;
        self.inner.correct(player, correction).map_err(value_error)
    }

    /// È successo qualcosa che non è fra i punti: si cerca più a fondo.
    fn explore_more(&mut self) -> PyResult<()> {
        self.inner.explore_more().map_err(value_error)
    }

    fn clone(&self) -> Self {
        Clone::clone(self)
    }
}

#[pymodule]
fn root_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Game>()?;
    m.add_class::<OracleMirror>()?;
    m.add_class::<TuberAi>()?;
    m.add_class::<RolloutBatch>()?;
    m.add_class::<Table>()?;
    m.add_function(wrap_pyfunction!(rollout_ai_seed, m)?)?;
    m.add_function(wrap_pyfunction!(replay_samples, m)?)?;
    m.add_function(wrap_pyfunction!(replay_ai_agreement, m)?)?;
    m.add_function(wrap_pyfunction!(replay_ai_agreement_details, m)?)?;
    Ok(())
}
