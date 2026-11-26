//! Stato della partita come macchina a stati esplicita (PLAN.md §3, §3.1).
//!
//! `stack` contiene i passi ancora da eseguire (la cima è l'ultimo elemento). `advance` esegue
//! i passi automatici finché un passo ha bisogno di un input: una decisione di un giocatore
//! (`Pending::Decision`) o un evento casuale (`Pending::Chance`). Quel passo resta in cima alla
//! pila e viene completato da `apply` o `resolve_chance`.

use std::sync::Arc;

use crate::board::ClearingState;
use crate::cards::{CardDb, CardId};
use crate::map::Map;
use crate::rng::Rng;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config {
    /// Law 5.1.1: da 2 a 5 giocatori (base).
    pub players: usize,
    pub seed: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EngineError {
    InvalidConfig,
    NoPendingDecision,
    NoPendingChance,
    IllegalAction,
    InvalidOutcome,
}

/// Cosa aspetta il motore.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Pending {
    Decision { player: usize, question: Question },
    Chance(Chance),
}

/// Domanda a un giocatore (micro-decisione, PLAN.md §3.1).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Question {
    Buttons(Vec<Button>),
    /// Scegli una radura tra queste (indici, in ordine crescente).
    Clearing(Vec<usize>),
    /// Scegli un numero tra min e max compresi.
    Number {
        min: u32,
        max: u32,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Button {
    EndDaylight,
}

/// Risposta alla domanda in attesa.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    /// Indice del bottone scelto.
    Button(usize),
    /// Radura scelta.
    Clearing(usize),
    Number(u32),
}

/// Evento casuale (PLAN.md §3): l'esito si estrae col RNG o si inietta da un log dell'oracolo.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Chance {
    Shuffle { cards: usize },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ChanceOutcome {
    /// Nuovo mazzo: posizione i ← carta che era in posizione perm[i].
    Permutation(Vec<usize>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Step {
    // Law 4.2: un movimento = radura di partenza, radura di arrivo, numero di guerrieri.
    // Lo avviano le azioni di fazione (T3.3+); fino ad allora solo i test.
    #[cfg_attr(not(test), allow(dead_code))]
    MoveOrigin {
        player: usize,
    },
    MoveDestination {
        player: usize,
        from: usize,
    },
    MoveCount {
        player: usize,
        from: usize,
        to: usize,
    },
    ShuffleDeck,
    DealStartingHands,
    Turn,
    Birdsong,
    Daylight,
    Evening,
    EndTurn,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Player {
    hand: Vec<CardId>,
}

#[derive(Clone, Debug)]
pub struct GameState {
    pub(crate) map: Arc<Map>,
    cards: Arc<CardDb>,
    rng: Rng,
    players: Vec<Player>,
    /// Pezzi sulla mappa, uno per radura (stesso indice di `map.clearings`).
    pub(crate) board: Vec<ClearingState>,
    /// La cima del mazzo è l'indice 0.
    deck: Vec<CardId>,
    current: usize,
    turn: u32,
    pub(crate) stack: Vec<Step>,
    /// Sempre valorizzato: ogni pila produce prima o poi un input richiesto.
    pub(crate) pending: Pending,
}

/// Law 5.1.3: carte della mano iniziale.
const STARTING_HAND: usize = 3;

impl GameState {
    pub fn new(map: Arc<Map>, cards: Arc<CardDb>, config: Config) -> Result<Self, EngineError> {
        if !(2..=5).contains(&config.players) {
            return Err(EngineError::InvalidConfig);
        }
        // Law 5.1.3: con due giocatori si tolgono le carte Dominio
        let deck = (0..cards.cards.len())
            .filter(|&i| config.players > 2 || !cards.cards[i].dominance)
            .map(|i| i as CardId)
            .collect();
        let board = vec![ClearingState::default(); map.clearings.len()];
        let mut state = Self {
            map,
            cards,
            rng: Rng::new(config.seed),
            players: vec![Player::default(); config.players],
            board,
            deck,
            current: 0,
            turn: 1,
            // in ordine inverso: la cima della pila è l'ultimo elemento
            stack: vec![Step::Turn, Step::DealStartingHands, Step::ShuffleDeck],
            // segnaposto, sostituito subito da advance()
            pending: Pending::Chance(Chance::Shuffle { cards: 0 }),
        };
        state.pending = state.advance();
        Ok(state)
    }

    pub fn pending(&self) -> &Pending {
        &self.pending
    }

    pub fn map(&self) -> &Map {
        &self.map
    }

    pub fn card_db(&self) -> &CardDb {
        &self.cards
    }

    pub fn board(&self) -> &[ClearingState] {
        &self.board
    }

    pub fn deck(&self) -> &[CardId] {
        &self.deck
    }

    pub fn hand(&self, player: usize) -> &[CardId] {
        &self.players[player].hand
    }

    pub fn current_player(&self) -> usize {
        self.current
    }

    /// Giro di tavolo corrente, da 1.
    pub fn turn(&self) -> u32 {
        self.turn
    }

    /// Opzioni legali della decisione in attesa (vuote se si aspetta un evento casuale).
    pub fn legal_actions(&self) -> Vec<Action> {
        match self.pending() {
            Pending::Decision {
                question: Question::Buttons(b),
                ..
            } => (0..b.len()).map(Action::Button).collect(),
            Pending::Decision {
                question: Question::Clearing(c),
                ..
            } => c.iter().copied().map(Action::Clearing).collect(),
            Pending::Decision {
                question: Question::Number { min, max },
                ..
            } => (*min..=*max).map(Action::Number).collect(),
            Pending::Chance(_) => Vec::new(),
        }
    }

    pub fn apply(&mut self, action: Action) -> Result<(), EngineError> {
        if !matches!(self.pending(), Pending::Decision { .. }) {
            return Err(EngineError::NoPendingDecision);
        }
        if !self.legal_actions().contains(&action) {
            return Err(EngineError::IllegalAction);
        }
        let step = self.stack.pop();
        match (step, action) {
            // Law 1.4.1: finito il Giorno si passa alla Sera (passo successivo nella pila)
            (Some(Step::Daylight), Action::Button(_)) => {}
            (Some(Step::MoveOrigin { player }), Action::Clearing(from)) => {
                self.stack.push(Step::MoveDestination { player, from });
            }
            (Some(Step::MoveDestination { player, from }), Action::Clearing(to)) => {
                self.stack.push(Step::MoveCount { player, from, to });
            }
            (Some(Step::MoveCount { player, from, to }), Action::Number(n)) => {
                self.move_warriors(player, from, to, n as u8);
            }
            _ => unreachable!("decisione in attesa senza il passo che l'ha chiesta"),
        }
        self.pending = self.advance();
        Ok(())
    }

    /// Estrae l'esito dell'evento casuale in attesa con il RNG della partita.
    pub fn sample_chance(&mut self) -> Result<ChanceOutcome, EngineError> {
        match self.pending() {
            Pending::Chance(Chance::Shuffle { cards }) => {
                let n = *cards;
                Ok(ChanceOutcome::Permutation(self.rng.permutation(n)))
            }
            Pending::Decision { .. } => Err(EngineError::NoPendingChance),
        }
    }

    /// Applica l'esito dell'evento casuale in attesa (estratto o iniettato da un log).
    pub fn resolve_chance(&mut self, outcome: ChanceOutcome) -> Result<(), EngineError> {
        let Pending::Chance(Chance::Shuffle { cards }) = self.pending() else {
            return Err(EngineError::NoPendingChance);
        };
        let ChanceOutcome::Permutation(perm) = outcome;
        if !is_permutation(&perm, *cards) {
            return Err(EngineError::InvalidOutcome);
        }
        self.deck = perm.iter().map(|&i| self.deck[i]).collect();
        self.stack.pop();
        self.pending = self.advance();
        Ok(())
    }

    /// Esegue i passi automatici e restituisce il prossimo input richiesto. Il passo che lo
    /// chiede resta in cima alla pila.
    pub(crate) fn advance(&mut self) -> Pending {
        loop {
            let Some(&step) = self.stack.last() else {
                unreachable!("pila vuota: ogni turno ne prepara un altro");
            };
            match step {
                Step::MoveOrigin { player } => {
                    return Pending::Decision {
                        player,
                        question: Question::Clearing(self.move_origins(player)),
                    };
                }
                Step::MoveDestination { player, from } => {
                    return Pending::Decision {
                        player,
                        question: Question::Clearing(self.move_destinations(player, from)),
                    };
                }
                Step::MoveCount { player, from, .. } => {
                    // Law 4.2: qualsiasi numero, più di zero, dei propri guerrieri
                    let max = u32::from(self.board[from].warriors[player]);
                    return Pending::Decision {
                        player,
                        question: Question::Number { min: 1, max },
                    };
                }
                Step::ShuffleDeck => {
                    return Pending::Chance(Chance::Shuffle {
                        cards: self.deck.len(),
                    });
                }
                Step::DealStartingHands => {
                    self.stack.pop();
                    // Law 5.1.3: ogni giocatore pesca tre carte
                    for p in 0..self.players.len() {
                        self.draw(p, STARTING_HAND);
                    }
                }
                Step::Turn => {
                    self.stack.pop();
                    // Law 1.4.1: Alba, Giorno, Sera (in pila in ordine inverso)
                    self.stack.extend([
                        Step::EndTurn,
                        Step::Evening,
                        Step::Daylight,
                        Step::Birdsong,
                    ]);
                }
                Step::Birdsong | Step::Evening => {
                    // Le azioni di fazione arrivano con T3.3+
                    self.stack.pop();
                }
                Step::Daylight => {
                    return Pending::Decision {
                        player: self.current,
                        question: Question::Buttons(vec![Button::EndDaylight]),
                    };
                }
                Step::EndTurn => {
                    self.stack.pop();
                    self.current = (self.current + 1) % self.players.len();
                    if self.current == 0 {
                        self.turn += 1;
                    }
                    self.stack.push(Step::Turn);
                }
            }
        }
    }

    /// Pesca dalla cima del mazzo. Il rimescolamento a mazzo vuoto arriva con T3.2.
    fn draw(&mut self, player: usize, n: usize) {
        let n = n.min(self.deck.len());
        let drawn: Vec<CardId> = self.deck.drain(..n).collect();
        self.players[player].hand.extend(drawn);
    }
}

fn is_permutation(perm: &[usize], n: usize) -> bool {
    let mut seen = vec![false; n];
    perm.len() == n
        && perm
            .iter()
            .all(|&i| i < n && !std::mem::replace(&mut seen[i], true))
}
