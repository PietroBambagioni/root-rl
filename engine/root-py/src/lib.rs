//! Binding Python del motore (T3.5): una partita come oggetto `Game`, con azioni come indici in
//! uno spazio fisso, maschera e osservazioni come array numpy (vedi `root-engine/src/encoding.rs`).

use std::sync::Arc;

use numpy::{IntoPyArray, PyArray1, PyArray2, PyArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use root_engine::{
    clearing_feature_names, CardDb, Config, Faction, GameState, Map, Pending, CLEARING_ACTIONS,
    CLEARING_FEATURES, MAX_CLEARINGS,
};

fn value_error(e: impl std::fmt::Debug) -> PyErr {
    PyValueError::new_err(format!("{e:?}"))
}

#[pyclass(module = "root_rs")]
#[derive(Clone)]
struct Game {
    g: GameState,
}

#[pymethods]
impl Game {
    /// `map_json` e `cards_json` sono il contenuto di `data/maps/<mappa>.json` e
    /// `data/cards/base.json`; `factions` in ordine di turno ("marquise", "eyrie", "alliance");
    /// `random_suits`: semi delle radure dai segnalini mescolati (Law A.1).
    #[new]
    #[pyo3(signature = (map_json, cards_json, factions, seed, random_suits = false))]
    fn new(
        map_json: &str,
        cards_json: &str,
        factions: Vec<String>,
        seed: u64,
        random_suits: bool,
    ) -> PyResult<Self> {
        let map = Map::from_json(map_json).map_err(value_error)?;
        let cards = CardDb::from_json(cards_json).map_err(value_error)?;
        let factions = factions
            .iter()
            .map(|f| match f.as_str() {
                "marquise" => Ok(Faction::Marquise),
                "eyrie" => Ok(Faction::Eyrie),
                "alliance" => Ok(Faction::Alliance),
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
        let g = GameState::new(Arc::new(map), Arc::new(cards), config).map_err(value_error)?;
        Ok(Self { g })
    }

    #[classattr]
    const CLEARING_FEATURES: usize = CLEARING_FEATURES;
    #[classattr]
    const MAX_CLEARINGS: usize = MAX_CLEARINGS;
    #[classattr]
    const CLEARING_ACTIONS: usize = CLEARING_ACTIONS;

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
            Pending::GameOver { winner } => Some(*winner),
            _ => None,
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

    /// (radure `MAX_CLEARINGS × CLEARING_FEATURES`, vettore globale), visti da `viewer`.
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
            .reshape([MAX_CLEARINGS, CLEARING_FEATURES])?;
        Ok((clearings, o.global.into_pyarray(py)))
    }

    /// Matrice di adiacenza della mappa (`MAX_CLEARINGS × MAX_CLEARINGS`).
    fn adjacency<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let mut a = vec![0.0; MAX_CLEARINGS * MAX_CLEARINGS];
        for (c, near) in self.g.map().adjacent.iter().enumerate() {
            for &d in near {
                a[c * MAX_CLEARINGS + d] = 1.0;
            }
        }
        a.into_pyarray(py).reshape([MAX_CLEARINGS, MAX_CLEARINGS])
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

#[pymodule]
fn root_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Game>()
}
