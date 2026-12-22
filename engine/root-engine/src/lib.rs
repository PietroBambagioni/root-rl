//! Motore delle regole di Root, scritto a partire dalla Law of Root (PLAN.md, M3).
//! Deterministico (RNG con seed nello stato), clonabile, a micro-decisioni (PLAN.md §3.1).

mod board;
mod cards;
mod correct;
mod encoding;
mod factions;
mod inspect;
mod map;
pub mod replay;
mod rng;
mod rules;
mod state;
mod table;
#[cfg(test)]
mod testutil;
mod view;

pub use board::{
    Building, BuildingKind, ClearingState, Piece, Token, TokenKind, MAX_CLEARINGS, MAX_FORESTS,
    MAX_NODES, MAX_PLAYERS,
};
pub use cards::{Card, CardDb, CardId, Craft, CraftEffect, Item, ITEM_SUPPLY};
pub use correct::Correction;
pub use encoding::{
    clearing_feature_names, Observation, CLEARING_ACTIONS, CLEARING_FEATURES, EDGE_CHANNELS,
    MAX_NUMBER,
};
pub use factions::eyrie::{DecreeAction, DecreeCard, Leader, DECREE_COLUMNS, LEADERS};
pub use factions::marquise::Placement;
pub use factions::vagabond::{Character, ItemState, QuestId, Relationship, CHARACTERS};
pub use factions::Faction;
pub use map::{Clearing, Forest, Map, Suit};
pub use replay::{export_replay_samples, visit_replay_decisions, OracleMirror, ReplaySamples};
pub use rng::Rng;
pub use rules::effects::BattleMods;
pub use rules::knowledge::Zone;
pub use state::{
    Action, Button, Chance, ChanceOutcome, Config, EngineError, GameState, Pending, Question, Step,
};
pub use table::{Point, Table};
