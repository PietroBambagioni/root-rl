//! Pezzi in una radura e governo (Law 2.5).

/// Massimo numero di giocatori (Law 5.1.1, gioco base).
pub const MAX_PLAYERS: usize = 5;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ClearingState {
    /// Guerrieri per giocatore.
    pub warriors: [u8; MAX_PLAYERS],
    /// Edifici per giocatore. I tipi di edificio arrivano con le fazioni (T3.3+).
    pub buildings: [u8; MAX_PLAYERS],
    /// Pezzi di crafting per giocatore (Law 4.1.1: officine, posatoi, simpatia...). Li
    /// collegheranno ai pezzi veri le fazioni (T3.3+); fino ad allora si piazzano nei test.
    pub crafters: [u8; MAX_PLAYERS],
    /// Pezzi di crafting già attivati in questo turno (Law 4.1.1: una volta per turno).
    pub crafters_used: [u8; MAX_PLAYERS],
}

impl ClearingState {
    /// Law 2.5: governa chi ha più guerrieri ed edifici, sommati, di ciascun altro giocatore.
    /// Segnalini e pedine non contano; in caso di parità non governa nessuno.
    pub fn ruler(&self) -> Option<usize> {
        let strength = |p: usize| u32::from(self.warriors[p]) + u32::from(self.buildings[p]);
        let best = (0..MAX_PLAYERS).max_by_key(|&p| strength(p))?;
        let top = strength(best);
        let unique = (0..MAX_PLAYERS).all(|p| p == best || strength(p) < top);
        (top > 0 && unique).then_some(best)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn clearing(warriors: [u8; 5], buildings: [u8; 5]) -> ClearingState {
        ClearingState {
            warriors,
            buildings,
            ..Default::default()
        }
    }

    #[test]
    fn most_pieces_rules() {
        assert_eq!(clearing([2, 1, 0, 0, 0], [0; 5]).ruler(), Some(0));
        // Law 2.5: contano guerrieri ed edifici insieme
        assert_eq!(clearing([1, 2, 0, 0, 0], [2, 0, 0, 0, 0]).ruler(), Some(0));
    }

    #[test]
    fn tie_or_empty_means_nobody_rules() {
        assert_eq!(clearing([2, 2, 0, 0, 0], [0; 5]).ruler(), None);
        assert_eq!(clearing([1, 0, 2, 0, 0], [1, 0, 0, 0, 0]).ruler(), None);
        assert_eq!(clearing([0; 5], [0; 5]).ruler(), None);
    }
}
