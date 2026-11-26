//! Pezzi in una radura e governo (Law 2.5).

/// Massimo numero di giocatori (Law 5.1.1, gioco base).
pub const MAX_PLAYERS: usize = 5;
/// Radure per mappa (tutte le mappe ne hanno 12).
pub const MAX_CLEARINGS: usize = 12;

/// Tipi di edificio. Si aggiungono con le fazioni.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BuildingKind {
    Sawmill,
    Workshop,
    Recruiter,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Building {
    pub owner: usize,
    pub kind: BuildingKind,
}

/// Tipi di segnalino. Si aggiungono con le fazioni.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TokenKind {
    Keep,
    Wood,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Token {
    pub owner: usize,
    pub kind: TokenKind,
}

/// Tipo di un edificio o segnalino, quando un giocatore deve sceglierne uno.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Piece {
    Building(BuildingKind),
    Token(TokenKind),
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ClearingState {
    /// Guerrieri per giocatore.
    pub warriors: [u8; MAX_PLAYERS],
    pub buildings: Vec<Building>,
    pub tokens: Vec<Token>,
    /// Law 2.2.4: rovina, occupa uno spazio.
    pub ruin: bool,
    /// Pezzi di crafting già attivati in questo turno (Law 4.1.1: una volta per turno).
    pub crafters_used: [u8; MAX_PLAYERS],
}

impl ClearingState {
    pub fn buildings_of(&self, player: usize) -> usize {
        self.buildings.iter().filter(|b| b.owner == player).count()
    }

    pub fn tokens_of(&self, player: usize) -> usize {
        self.tokens.iter().filter(|t| t.owner == player).count()
    }

    /// Law 2.5: governa chi ha più guerrieri ed edifici, sommati, di ciascun altro giocatore.
    /// Segnalini e pedine non contano; in caso di parità non governa nessuno.
    pub fn ruler(&self) -> Option<usize> {
        let strength = |p: usize| usize::from(self.warriors[p]) + self.buildings_of(p);
        let best = (0..MAX_PLAYERS).max_by_key(|&p| strength(p))?;
        let top = strength(best);
        let unique = (0..MAX_PLAYERS).all(|p| p == best || strength(p) < top);
        (top > 0 && unique).then_some(best)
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
        assert_eq!(clearing([2, 1, 0, 0, 0], &[]).ruler(), Some(0));
        // Law 2.5: contano guerrieri ed edifici insieme
        assert_eq!(clearing([1, 2, 0, 0, 0], &[0, 0]).ruler(), Some(0));
    }

    #[test]
    fn tie_or_empty_means_nobody_rules() {
        assert_eq!(clearing([2, 2, 0, 0, 0], &[]).ruler(), None);
        assert_eq!(clearing([1, 0, 2, 0, 0], &[0]).ruler(), None);
        assert_eq!(clearing([0; 5], &[]).ruler(), None);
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
        assert_eq!(c.ruler(), Some(1));
    }
}
