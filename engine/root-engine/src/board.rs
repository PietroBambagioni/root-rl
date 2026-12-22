//! Pezzi in una radura e governo (Law 2.5).

use serde::{Deserialize, Serialize};

use crate::cards::Item;
use crate::map::Suit;

/// Massimo numero di giocatori (Law 5.1.1, gioco base).
pub const MAX_PLAYERS: usize = 5;
/// Radure per mappa (tutte le mappe ne hanno 12).
pub const MAX_CLEARINGS: usize = 12;
/// Foreste per mappa (Law 2.4; la Montagna ne ha 10).
pub const MAX_FORESTS: usize = 10;
/// Nodi del grafo della mappa: le radure, poi le foreste (la foresta i è il nodo
/// `MAX_CLEARINGS + i`).
pub const MAX_NODES: usize = MAX_CLEARINGS + MAX_FORESTS;
/// Law 12.2.2: la Tana del Ducato, nelle domande e nelle risposte dei movimenti. Non è sulla mappa,
/// quindi non è un nodo del grafo.
pub const BURROW: usize = MAX_NODES;

/// Law 15.2.1: tipi di reliquia dei Custodi.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
pub enum RelicKind {
    Figure,
    Tablet,
    Jewelry,
}

/// Tipi di edificio. Si aggiungono con le fazioni.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
pub enum BuildingKind {
    Sawmill,
    Workshop,
    Recruiter,
    Roost,
    /// Law 8.2: Base dell'Alleanza, una per seme (volpe, coniglio, topo).
    Base(Suit),
    /// Law 10: giardino del Culto; il seme stampato è sempre quello della sua radura (10.5.1).
    Garden,
    /// Law 12: cittadelle e mercati del Ducato.
    Citadel,
    Market,
    /// Law 14: roccaforte delle Centurie.
    Stronghold,
    /// Law 15.2.2: stazione di posta dei Custodi, col tipo sul lato scoperto e su quello coperto.
    Waystation(RelicKind, RelicKind),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct Building {
    pub owner: usize,
    pub kind: BuildingKind,
}

/// Tipi di segnalino. Si aggiungono con le fazioni.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
pub enum TokenKind {
    Keep,
    Wood,
    /// Law 8.2.5: segnalino Simpatia dell'Alleanza.
    Sympathy,
    /// Law 11.2.5: stazione commerciale; il seme stampato è quello della sua radura (11.5.6.III).
    TradePost,
    /// Law 12.2.4: tunnel del Ducato.
    Tunnel,
    /// Law 13.2.2: complotto coperto dei Corvi, uguale per tutti i tipi (`factions/corvid.rs`)...
    Plot,
    /// ...e i quattro tipi scoperti (13.7).
    Bomb,
    Snare,
    Extortion,
    Raid,
    /// Law 14: folla delle Centurie.
    Mob,
    /// Law 15.2.1: reliquia dei Custodi col suo valore, 0 se è coperto (solo nelle foreste).
    Relic(RelicKind, u8),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct Token {
    pub owner: usize,
    pub kind: TokenKind,
}

/// Tipo di un edificio o segnalino, quando un giocatore deve sceglierne uno.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
pub enum Piece {
    Building(BuildingKind),
    Token(TokenKind),
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct ClearingState {
    /// Guerrieri per giocatore.
    pub warriors: [u8; MAX_PLAYERS],
    pub buildings: Vec<Building>,
    pub tokens: Vec<Token>,
    /// Law 2.2.4: rovina, occupa uno spazio.
    pub ruin: bool,
    /// Law 9.3.4: oggetti sotto la rovina, coperti.
    pub ruin_items: Vec<Item>,
    /// Pezzi di crafting già attivati in questo turno (Law 4.1.1: una volta per turno).
    pub crafters_used: [u8; MAX_PLAYERS],
    /// Law V.6.2: la F della Terra bruciata; nessun pezzo vi si piazza o vi entra.
    pub scorched: bool,
}

impl ClearingState {
    pub fn buildings_of(&self, player: usize) -> usize {
        self.buildings.iter().filter(|b| b.owner == player).count()
    }

    pub fn tokens_of(&self, player: usize) -> usize {
        self.tokens.iter().filter(|t| t.owner == player).count()
    }

    /// Quanti pezzi di questo tipo ci sono, di chiunque siano.
    pub(crate) fn count_of(&self, piece: Piece) -> usize {
        match piece {
            Piece::Building(kind) => self.buildings.iter().filter(|b| b.kind == kind).count(),
            Piece::Token(kind) => self.tokens.iter().filter(|t| t.kind == kind).count(),
        }
    }

    /// Law 2.5: governa chi ha più guerrieri ed edifici, sommati, di ciascun altro giocatore.
    /// Segnalini e pedine non contano; in caso di parità non governa nessuno, salvo `lords`
    /// (Law 7.2.2, Signori della Foresta) se è tra i primi.
    pub fn ruler(&self, lords: Option<usize>) -> Option<usize> {
        let strength = |p: usize| usize::from(self.warriors[p]) + self.buildings_of(p);
        let top = (0..MAX_PLAYERS).map(strength).max().unwrap_or(0);
        if top == 0 {
            return None;
        }
        let tied: Vec<usize> = (0..MAX_PLAYERS).filter(|&p| strength(p) == top).collect();
        match tied.as_slice() {
            [only] => Some(*only),
            _ => lords.filter(|l| tied.contains(l)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn clearing(warriors: [u8; 5], buildings: &[usize]) -> ClearingState {
        ClearingState {
            warriors,
            buildings: buildings
                .iter()
                .map(|&owner| Building {
                    owner,
                    kind: BuildingKind::Workshop,
                })
                .collect(),
            ..Default::default()
        }
    }

    #[test]
    fn most_pieces_rules() {
        assert_eq!(clearing([2, 1, 0, 0, 0], &[]).ruler(None), Some(0));
        // Law 2.5: contano guerrieri ed edifici insieme
        assert_eq!(clearing([1, 2, 0, 0, 0], &[0, 0]).ruler(None), Some(0));
    }

    #[test]
    fn tie_or_empty_means_nobody_rules() {
        assert_eq!(clearing([2, 2, 0, 0, 0], &[]).ruler(None), None);
        assert_eq!(clearing([1, 0, 2, 0, 0], &[0]).ruler(None), None);
        assert_eq!(clearing([0; 5], &[]).ruler(None), None);
    }

    #[test]
    fn tokens_do_not_rule() {
        // Law 2.5
        let mut c = clearing([0, 1, 0, 0, 0], &[]);
        c.tokens = vec![
            Token {
                owner: 0,
                kind: TokenKind::Wood,
            };
            3
        ];
        assert_eq!(c.ruler(None), Some(1));
    }
}
