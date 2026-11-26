//! Motore delle regole di Root, scritto a partire dalla Law of Root (PLAN.md, M3).
//! Deterministico (RNG con seed nello stato), clonabile, a micro-decisioni (PLAN.md §3.1).

mod cards;
mod map;
mod rng;
mod state;

pub use cards::{Card, CardDb, CardId};
pub use map::{Clearing, Map, Suit};
pub use rng::Rng;
pub use state::{
    Action, Button, Chance, ChanceOutcome, Config, EngineError, GameState, Pending, Question,
};
