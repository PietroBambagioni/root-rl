//! Strumenti per i test interni: partite pronte e passi avviati a mano.

use std::sync::Arc;

use crate::cards::{CardDb, CardId};
use crate::map::Map;
use crate::state::{Config, GameState, Step};

/// Partita sulla mappa Autunno, mazzo mescolato, in attesa della fine del Giorno del giocatore 0.
pub(crate) fn game(players: usize) -> GameState {
    let map = Map::from_json(include_str!("../../../data/maps/fall.json")).unwrap();
    let cards = CardDb::from_json(include_str!("../../../data/cards/base.json")).unwrap();
    let mut g =
        GameState::new(Arc::new(map), Arc::new(cards), Config { players, seed: 1 }).unwrap();
    let outcome = g.sample_chance().unwrap();
    g.resolve_chance(outcome).unwrap();
    g
}

impl GameState {
    /// Avvia un passo sopra la domanda in attesa, come farebbe un'azione di fazione.
    pub(crate) fn start(&mut self, step: Step) {
        self.stack.push(step);
        self.pending = self.advance();
    }
}

/// Mette in mano al giocatore una copia della carta `kind` presa dal mazzo.
pub(crate) fn give(g: &mut GameState, player: usize, kind: &str) -> CardId {
    let pos = g
        .deck
        .iter()
        .position(|&id| g.cards.cards[usize::from(id)].kind == kind)
        .unwrap_or_else(|| panic!("{kind} non è nel mazzo"));
    let id = g.deck.remove(pos);
    g.players[player].hand.push(id);
    id
}
