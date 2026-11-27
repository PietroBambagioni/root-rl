//! Motore delle regole di Root, scritto a partire dalla Law of Root (PLAN.md, M3).
//! Deterministico (RNG con seed nello stato), clonabile, a micro-decisioni (PLAN.md §3.1).

mod battle;
mod board;
mod cards;
mod craft;
mod effects;
mod encoding;
mod eyrie;
mod faction;
mod knowledge;
mod map;
mod map_rules;
mod marquise;
mod movement;
#[cfg(test)]
mod replay;
mod rng;
mod state;
#[cfg(test)]
mod testutil;
mod victory;

pub use board::{
    Building, BuildingKind, ClearingState, Piece, Token, TokenKind, MAX_CLEARINGS, MAX_PLAYERS,
};
pub use cards::{Card, CardDb, CardId, Craft, CraftEffect, Item, ITEM_SUPPLY};
pub use encoding::{Observation, CLEARING_ACTIONS, CLEARING_FEATURES, MAX_NUMBER};
pub use eyrie::{DecreeAction, DecreeCard, Leader, LEADERS};
pub use faction::Faction;
pub use map::{Clearing, Forest, Map, Suit};
pub use rng::Rng;
pub use state::{
    Action, Button, Chance, ChanceOutcome, Config, EngineError, GameState, Pending, Question,
};
