//! Fazioni ai seggi. Le regole di ciascuna sono nei passi della pila (`state.rs`) e nei moduli
//! della fazione; qui solo le proprietà che servono alle regole comuni.

use crate::board::{BuildingKind, Piece, TokenKind};
use alliance::AllianceState;
use eyrie::EyrieState;
use vagabond::VagabondState;

pub(crate) mod alliance;
pub(crate) mod eyrie;
pub(crate) mod marquise;
pub mod vagabond;

/// Stato proprio di una fazione oltre ai pezzi sulla mappa, alla mano e ai punti.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum FactionState {
    /// Tutto lo stato è sulla mappa (Marquise, Generic).
    Board,
    Eyrie(EyrieState),
    Alliance(AllianceState),
    Vagabond(VagabondState),
}

impl FactionState {
    pub(crate) fn new(faction: Faction) -> Self {
        match faction {
            Faction::Eyrie => FactionState::Eyrie(EyrieState::new()),
            Faction::Alliance => FactionState::Alliance(AllianceState::default()),
            Faction::Vagabond => FactionState::Vagabond(VagabondState::default()),
            Faction::Marquise | Faction::Generic => FactionState::Board,
        }
    }

    pub(crate) fn eyrie(&self) -> Option<&EyrieState> {
        match self {
            FactionState::Eyrie(e) => Some(e),
            _ => None,
        }
    }

    pub(crate) fn alliance(&self) -> Option<&AllianceState> {
        match self {
            FactionState::Alliance(a) => Some(a),
            _ => None,
        }
    }

    #[cfg(test)]
    pub(crate) fn vagabond(&self) -> Option<&VagabondState> {
        match self {
            FactionState::Vagabond(v) => Some(v),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Faction {
    Marquise,
    Eyrie,
    Alliance,
    Vagabond,
    /// Solo per i test delle regole comuni: nessun setup né azioni di fazione; le officine
    /// fanno da pezzi di crafting. Non usarla in partite vere.
    Generic,
}

impl Faction {
    /// Law 4.1.1: il pezzo di crafting della fazione (sezione Crafting della sua scheda).
    pub(crate) fn crafting_piece(self) -> Piece {
        match self {
            Faction::Marquise | Faction::Generic => Piece::Building(BuildingKind::Workshop),
            // Law 7.2.1
            Faction::Eyrie => Piece::Building(BuildingKind::Roost),
            // Law 8.2.1
            Faction::Alliance => Piece::Token(TokenKind::Sympathy),
            // Law 9.2.1: il Vagabondo fabbrica esaurendo martelli, senza pezzi sulla mappa
            Faction::Vagabond => unreachable!("il Vagabondo non ha pezzi di crafting"),
        }
    }

    /// Azioni del Giorno a inizio turno (Marquise: 3, Law 6.5).
    pub(crate) fn daylight_actions(self) -> u8 {
        match self {
            Faction::Marquise => 3,
            Faction::Eyrie | Faction::Alliance | Faction::Vagabond | Faction::Generic => 0,
        }
    }

    /// Law 5.1.7: le fazioni si preparano in ordine di lettera di setup (A, B, ...).
    /// None: nessun setup di fazione.
    pub(crate) fn setup_letter(self) -> Option<char> {
        match self {
            Faction::Marquise => Some('A'),
            Faction::Eyrie => Some('B'),
            Faction::Alliance => Some('C'),
            Faction::Vagabond => Some('D'),
            Faction::Generic => None,
        }
    }
}
