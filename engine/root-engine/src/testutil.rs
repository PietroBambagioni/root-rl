//! Strumenti per i test interni: partite pronte e passi avviati a mano.

use std::sync::Arc;

use crate::board::{Building, BuildingKind};
use crate::cards::{CardDb, CardId};
use crate::factions::Faction;
use crate::map::Map;
use crate::state::{Config, EngineError, GameState, Step};

/// Partita sulla mappa Autunno, mazzo mescolato, in attesa della fine del Giorno del giocatore 0.
pub(crate) fn game(players: usize) -> GameState {
    game_on("fall", players)
}

/// Come `game`, sulla mappa `data/maps/<name>.json`.
pub(crate) fn game_on(name: &str, players: usize) -> GameState {
    let path = format!("{}/../../data/maps/{name}.json", env!("CARGO_MANIFEST_DIR"));
    let map = Map::from_json(&std::fs::read_to_string(path).unwrap()).unwrap();
    let cards = CardDb::from_json(include_str!("../../../data/cards/base.json")).unwrap();
    let mut g = GameState::new(
        Arc::new(map),
        Arc::new(cards),
        Config {
            factions: vec![Faction::Generic; players],
            seed: 1,
            random_suits: false,
        },
    )
    .unwrap();
    let outcome = g.sample_chance().unwrap();
    g.resolve_chance(outcome).unwrap();
    g
}

/// Partita vera sulla mappa `data/maps/<name>.json`, dal setup; semi casuali con i seed dispari.
pub(crate) fn new_game_on(
    name: &str,
    factions: &[Faction],
    seed: u64,
) -> Result<GameState, EngineError> {
    let path = format!("{}/../../data/maps/{name}.json", env!("CARGO_MANIFEST_DIR"));
    let map = Map::from_json(&std::fs::read_to_string(path).unwrap()).unwrap();
    let cards = CardDb::from_json(include_str!("../../../data/cards/base.json")).unwrap();
    let config = Config {
        factions: factions.to_vec(),
        seed,
        random_suits: seed % 2 == 1,
    };
    GameState::new(Arc::new(map), Arc::new(cards), config)
}

/// Tavolo sulla mappa Autunno senza setup di fazione: nessun pezzo, mani vuote, è il turno di
/// `current` e in pila resta solo `Step::Turn`.
pub(crate) fn bare_table(factions: &[Faction], current: usize) -> GameState {
    let mut g = new_game_on("fall", factions, 2).unwrap();
    let outcome = g.sample_chance().unwrap();
    g.resolve_chance(outcome).unwrap();
    g.stack = vec![Step::Turn];
    for c in &mut g.board {
        c.warriors = Default::default();
        c.buildings.clear();
    }
    for p in 0..factions.len() {
        clear_hand(&mut g, p);
    }
    g.current = current;
    g
}

impl GameState {
    /// Avvia un passo sopra la domanda in attesa, come farebbe un'azione di fazione.
    pub(crate) fn start(&mut self, step: Step) {
        self.stack.push(step);
        self.pending = self.advance();
    }

    /// Ricalcola la domanda in attesa dopo aver cambiato lo stato a mano.
    pub(crate) fn refresh(&mut self) {
        self.pending = self.advance();
    }
}

/// Mette in mano al giocatore una copia della carta `kind`, presa dal mazzo o, se non c'è,
/// dalla mano di un altro giocatore.
pub(crate) fn give(g: &mut GameState, player: usize, kind: &str) -> CardId {
    let is_kind = |g: &GameState, id: CardId| g.cards.cards[usize::from(id)].kind == kind;
    let id = if let Some(pos) = g.deck.iter().position(|&id| is_kind(g, id)) {
        g.deck.remove(pos)
    } else {
        let (owner, pos) = (0..g.players.len())
            .filter(|&p| p != player)
            .find_map(|p| Some((p, g.players[p].hand.iter().position(|&id| is_kind(g, id))?)))
            .unwrap_or_else(|| panic!("{kind} non è né nel mazzo né in un'altra mano"));
        g.players[owner].hand.remove(pos)
    };
    g.players[player].hand.push(id);
    id
}

/// Rimette nel mazzo la mano del giocatore, per controllare le carte offerte.
pub(crate) fn clear_hand(g: &mut GameState, player: usize) {
    let hand = std::mem::take(&mut g.players[player].hand);
    g.deck.extend(hand);
}

/// Id della prima copia della carta `kind`, ovunque sia.
pub(crate) fn card(g: &GameState, kind: &str) -> CardId {
    (0..g.cards.cards.len())
        .find(|&i| g.cards.cards[i].kind == kind)
        .map(|i| i as CardId)
        .unwrap_or_else(|| panic!("{kind} non esiste"))
}

/// Mette `n` edifici `kind` del giocatore `owner` nella radura.
pub(crate) fn place_buildings(
    g: &mut GameState,
    clearing: usize,
    owner: usize,
    kind: BuildingKind,
    n: usize,
) {
    let b = Building { owner, kind };
    g.board[clearing]
        .buildings
        .extend(std::iter::repeat_n(b, n));
}
