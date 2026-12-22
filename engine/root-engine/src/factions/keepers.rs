//! Custodi di Ferro (Law 15). Passi, domande e risposte stanno qui; `state.rs` li esegue come
//! `Step::Keepers`.
//!
//! Le reliquie nelle radure sono segnalini scoperti (`TokenKind::Relic`), quelle nelle foreste
//! stanno in `KeepersState::forests`. Il valore di una reliquia coperta non lo conosce nessuno,
//! quindi non è nello stato: si estrae fra quelli non ancora visti quando la si scopre.

use serde::Serialize;

use crate::board::{BuildingKind, Piece, RelicKind, TokenKind, MAX_CLEARINGS};
use crate::cards::CardId;
use crate::encoding::Features;
use crate::factions::{Faction, FactionState};
use crate::map::Suit;
use crate::state::{Action, Button, Chance, GameState, Question, Step, StepInfo};

/// Law 15.3.2, 15.3.3.
pub(crate) const WARRIORS: usize = 15;
const STARTING_WARRIORS: u8 = 4;
/// Law 15.2.1: quattro reliquie per tipo, di valore 1, 2, 3 e 3.
const RELIC_KINDS: [RelicKind; 3] = [RelicKind::Figure, RelicKind::Tablet, RelicKind::Jewelry];
const RELICS_OF_A_KIND: usize = 4;
const VALUES: [u8; 3] = [1, 1, 2];
/// Law 15.2.2: i due lati delle tre stazioni di posta (dai segnalini).
const WAYSTATIONS: [[RelicKind; 2]; 3] = [
    [RelicKind::Figure, RelicKind::Jewelry],
    [RelicKind::Jewelry, RelicKind::Tablet],
    [RelicKind::Tablet, RelicKind::Figure],
];
/// Law 15.4.3.
const RECRUITS: usize = 2;
/// Law 15.5.2.IIIb: punti per una colonna di reliquie completa.
const SET_VP: u32 = 2;
/// Law 15.6.1, 15.6.2.
const CROWDED: u8 = 4;
const RETINUE: usize = 10;
const COLUMNS: usize = 3;
/// Come si chiamano le colonne del Seguito quando se ne sceglie una.
const COLUMN_BUTTONS: [Button; COLUMNS] = [Button::Move, Button::Delve, Button::Recover];
const SUITS: [Suit; 4] = [Suit::Fox, Suit::Rabbit, Suit::Mouse, Suit::Bird];

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub(crate) enum RetinueCard {
    Card(CardId),
    /// Law 15.3.5: Servitore fedele, un uccello che si toglie dal gioco quando si scarta.
    Faithful,
}

/// Le azioni del Seguito (Law 15.5.2), una per bottone.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum Act {
    Move,
    /// Combattere, poi scavare.
    Delve,
    /// Il movimento della terza colonna.
    LateMove,
    Recover,
}

const ACTS: [Act; 4] = [Act::Move, Act::Delve, Act::LateMove, Act::Recover];

impl Act {
    fn button(self) -> Button {
        match self {
            Act::Move => Button::Move,
            Act::Delve => Button::Delve,
            Act::LateMove => Button::LateMove,
            Act::Recover => Button::Recover,
        }
    }

    fn column(self) -> usize {
        match self {
            Act::Move => 0,
            Act::Delve => 1,
            Act::LateMove | Act::Recover => 2,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub(crate) struct KeepersState {
    /// Law 15.5.2: muovere, combattere e scavare, muovere o recuperare.
    pub(crate) retinue: [Vec<RetinueCard>; COLUMNS],
    /// La colonna in corso in questo Giorno, e le sue carte già usate, per seme.
    pub(crate) column: usize,
    pub(crate) used: [u8; SUITS.len()],
    /// Reliquie in ogni foresta, col valore (0 se coperte).
    pub(crate) forests: Vec<Vec<(RelicKind, u8)>>,
    /// Quante reliquie di ogni tipo e valore (1, 2, 3) non sono ancora state scoperte.
    pub(crate) unseen: [[u8; VALUES.len()]; RELIC_KINDS.len()],
    /// Law 15.5.2.III: reliquie recuperate, per tipo.
    pub(crate) recovered: [u8; RELIC_KINDS.len()],
    /// Law 15.3.4: reliquie ancora da piazzare nel setup.
    pub(crate) pile: Vec<RelicKind>,
}

impl Default for KeepersState {
    fn default() -> Self {
        KeepersState {
            retinue: std::array::from_fn(|_| vec![RetinueCard::Faithful]),
            column: 0,
            used: Default::default(),
            forests: Vec::new(),
            unseen: [VALUES; RELIC_KINDS.len()],
            recovered: Default::default(),
            pile: Vec::new(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum KeepersStep {
    /// Law 15.3.1: una reliquia a caso in ogni foresta (evento casuale).
    ScatterRelics,
    /// Law 15.3.3: angolo, poi una radura adiacente sul bordo della mappa.
    Corner,
    Outpost {
        corner: usize,
    },
    /// Law 15.3.4: le altre nelle foreste lontane (evento casuale).
    ScatterRest,
    /// Law 15.4.1: radura in cui accamparsi (`done`: quelle già fatte), poi stazione e lato.
    /// `rescue`: non c'era più niente sulla mappa.
    Encamp {
        done: u32,
    },
    EncampKind {
        clearing: usize,
        rescue: bool,
    },
    /// Law 15.4.2.
    Decamp {
        done: u32,
    },
    DecampKind {
        clearing: usize,
    },
    /// Law 15.4.3.
    Recruit,
    RecruitCard {
        clearing: usize,
    },
    /// Law 15.5.2: radura e, se vanno bene sia il suo seme sia un uccello, quale carta.
    ActClearing {
        act: Act,
    },
    ActSuit {
        act: Act,
        clearing: usize,
    },
    /// Law 15.5.2.II: foresta e reliquia da scavare. `fought`: c'è stata battaglia, si può
    /// rinunciare.
    DelveForest {
        clearing: usize,
        suit: Suit,
        fought: bool,
    },
    DelveRelic {
        clearing: usize,
        suit: Suit,
        forest: usize,
    },
    /// ...e il suo valore, se era coperta (evento casuale).
    Unearth {
        clearing: usize,
        suit: Suit,
        forest: usize,
        relic: RelicKind,
    },
    /// Law 15.5.2.III: una reliquia alla volta; dopo la prima si può smettere.
    Recover {
        clearing: usize,
        suit: Suit,
        first: bool,
    },
    /// Law 15.2.4: reliquie portate dai guerrieri appena mossi, ancora `left` al massimo.
    Carry {
        from: usize,
        to: usize,
        left: u8,
    },
    /// Law 15.2.5: la foresta in cui chi ha tolto la reliquia (`player`) la rimette.
    Trophy {
        relic: RelicKind,
        value: u8,
    },
    /// Law 15.6.1 (automatico).
    LiveOffTheLand,
    /// Law 15.6.2: aggiungere carte al Seguito, o spostarne una.
    Gather,
    GatherCard {
        first: bool,
    },
    GatherColumn {
        card: CardId,
    },
    ShiftFrom,
    ShiftSuit {
        from: usize,
    },
    ShiftTo {
        from: usize,
        suit: Suit,
    },
    /// Law 15.6.3 (automatico).
    Draw,
}

impl KeepersStep {
    pub(crate) const KINDS: usize = 28;

    pub(crate) fn info(self) -> StepInfo {
        let mut info = StepInfo::default();
        let (kind, focus) = match self {
            KeepersStep::ScatterRelics => (0, [None, None]),
            KeepersStep::Corner => (1, [None, None]),
            KeepersStep::Outpost { corner } => (2, [Some(corner), None]),
            KeepersStep::ScatterRest => (3, [None, None]),
            KeepersStep::Encamp { .. } => (4, [None, None]),
            KeepersStep::EncampKind { clearing, .. } => (5, [Some(clearing), None]),
            KeepersStep::Decamp { .. } => (6, [None, None]),
            KeepersStep::DecampKind { clearing } => (7, [Some(clearing), None]),
            KeepersStep::Recruit => (8, [None, None]),
            KeepersStep::RecruitCard { clearing } => (9, [Some(clearing), None]),
            KeepersStep::ActClearing { act } => (10 + act as usize, [None, None]),
            KeepersStep::ActSuit { act, clearing } => {
                info.left = act as u8;
                (14, [Some(clearing), None])
            }
            KeepersStep::DelveForest { clearing, suit, .. } => {
                info.suit = Some(suit);
                (15, [Some(clearing), None])
            }
            KeepersStep::DelveRelic {
                clearing,
                suit,
                forest,
            }
            | KeepersStep::Unearth {
                clearing,
                suit,
                forest,
                ..
            } => {
                info.suit = Some(suit);
                (16, [Some(clearing), Some(MAX_CLEARINGS + forest)])
            }
            KeepersStep::Recover {
                clearing,
                suit,
                first,
            } => {
                info.suit = Some(suit);
                info.left = u8::from(!first);
                (17, [Some(clearing), None])
            }
            KeepersStep::Carry { from, to, left } => {
                info.left = left;
                (18, [Some(from), Some(to)])
            }
            KeepersStep::Trophy { relic, value } => {
                info.left = value;
                (19 + relic as usize, [None, None])
            }
            KeepersStep::Gather => (22, [None, None]),
            KeepersStep::GatherCard { .. } => (23, [None, None]),
            KeepersStep::GatherColumn { card } => {
                info.card = Some(card);
                (24, [None, None])
            }
            KeepersStep::ShiftFrom => (25, [None, None]),
            KeepersStep::ShiftSuit { from } => {
                info.left = from as u8;
                (26, [None, None])
            }
            KeepersStep::ShiftTo { from, suit } => {
                info.left = from as u8;
                info.suit = Some(suit);
                (26, [None, None])
            }
            KeepersStep::LiveOffTheLand | KeepersStep::Draw => (27, [None, None]),
        };
        info.kind = kind;
        info.focus = focus;
        info
    }
}

/// Senza doppioni, nell'ordine in cui compaiono.
fn distinct(pieces: impl IntoIterator<Item = Piece>) -> Vec<Piece> {
    let mut kinds = Vec::new();
    for piece in pieces {
        if !kinds.contains(&piece) {
            kinds.push(piece);
        }
    }
    kinds
}

impl GameState {
    pub(crate) fn keepers(&self, player: usize) -> &KeepersState {
        let FactionState::Keepers(k) = &self.players[player].state else {
            unreachable!("stato dei Custodi chiesto per un'altra fazione");
        };
        k
    }

    pub(crate) fn keepers_mut(&mut self, player: usize) -> &mut KeepersState {
        let FactionState::Keepers(k) = &mut self.players[player].state else {
            unreachable!("stato dei Custodi chiesto per un'altra fazione");
        };
        k
    }

    fn push_keepers(&mut self, player: usize, step: KeepersStep) {
        self.stack.push(Step::Keepers { player, step });
    }

    fn retinue_suit(&self, card: RetinueCard) -> Suit {
        match card {
            RetinueCard::Card(id) => self.suit_of(id),
            RetinueCard::Faithful => Suit::Bird,
        }
    }

    /// Reliquie nella radura, un elemento per segnalino.
    fn relics_in(&self, clearing: usize) -> impl Iterator<Item = Piece> + '_ {
        let tokens = self.board[clearing].tokens.iter();
        tokens
            .filter(|t| matches!(t.kind, TokenKind::Relic(..)))
            .map(|t| Piece::Token(t.kind))
    }

    /// Stazioni nella radura: (lato scoperto, lato coperto).
    fn waystations_in(&self, clearing: usize) -> impl Iterator<Item = (RelicKind, RelicKind)> + '_ {
        let buildings = self.board[clearing].buildings.iter();
        buildings.filter_map(|b| match b.kind {
            BuildingKind::Waystation(up, down) => Some((up, down)),
            _ => None,
        })
    }

    /// Law 15.4.1: stazioni nella riserva, su un lato o sull'altro.
    fn spare_waystations(&self) -> Vec<Piece> {
        WAYSTATIONS
            .into_iter()
            .filter(|&[a, b]| {
                (0..self.board.len())
                    .flat_map(|c| self.waystations_in(c))
                    .all(|sides| sides != (a, b) && sides != (b, a))
            })
            .flat_map(|[a, b]| [(a, b), (b, a)])
            .map(|(up, down)| Piece::Building(BuildingKind::Waystation(up, down)))
            .collect()
    }

    /// Law 15.3.4: foreste non adiacenti a radure con guerrieri dei Custodi.
    fn far_forests(&self, player: usize) -> Vec<usize> {
        let forests = &self.map.forests;
        (0..forests.len())
            .filter(|&f| {
                let clearings = &forests[f].clearings;
                clearings
                    .iter()
                    .all(|&c| self.board[c].warriors[player] == 0)
            })
            .collect()
    }

    /// Gli eventi casuali dei Custodi.
    pub(crate) fn keepers_chance(&self, player: usize, step: KeepersStep) -> Option<Chance> {
        match step {
            KeepersStep::ScatterRelics => Some(Chance::Relics {
                relics: RELIC_KINDS.len() * RELICS_OF_A_KIND,
            }),
            KeepersStep::ScatterRest => Some(Chance::RelicForests {
                forests: self.far_forests(player).len(),
            }),
            KeepersStep::Unearth { relic, .. } => {
                let unseen = &self.keepers(player).unseen[relic as usize];
                Some(Chance::RelicValue {
                    relics: unseen.iter().map(|&n| usize::from(n)).sum(),
                })
            }
            _ => None,
        }
    }

    /// Law 15.3.1, 15.3.4: reliquie, o foreste lontane, mescolate.
    pub(crate) fn relics_scattered(&mut self, player: usize, step: KeepersStep, order: &[usize]) {
        if step == KeepersStep::ScatterRelics {
            let forests = self.map.forests.len();
            let mut relics = order.iter().map(|i| RELIC_KINDS[i / RELICS_OF_A_KIND]);
            let k = self.keepers_mut(player);
            k.forests = relics
                .by_ref()
                .take(forests)
                .map(|relic| vec![(relic, 0)])
                .collect();
            k.pile = relics.collect();
            // in pila in ordine inverso; il Seguito iniziale (15.3.5) è in `Default`
            self.push_keepers(player, KeepersStep::ScatterRest);
            self.push_keepers(player, KeepersStep::Corner);
        } else {
            // il più possibile alla pari: un giro dopo l'altro sulle foreste mescolate
            let far = self.far_forests(player);
            let k = self.keepers_mut(player);
            for (relic, &i) in std::mem::take(&mut k.pile)
                .into_iter()
                .zip(order.iter().cycle())
            {
                k.forests[far[i]].push((relic, 0));
            }
        }
    }

    /// Law 15.5.2.IIa: la reliquia `i` fra quelle del tipo non ancora viste.
    pub(crate) fn relic_unearthed(&mut self, player: usize, step: KeepersStep, i: usize) {
        let KeepersStep::Unearth {
            clearing,
            suit,
            forest,
            relic,
        } = step
        else {
            unreachable!("valore di una reliquia fuori dallo scavo");
        };
        let unseen = &mut self.keepers_mut(player).unseen[relic as usize];
        let mut left = i;
        let Some(value) = unseen.iter().position(|&n| {
            let here = left < usize::from(n);
            left = left.saturating_sub(usize::from(n));
            here
        }) else {
            unreachable!("reliquia fuori da quelle non ancora viste");
        };
        unseen[value] -= 1;
        self.delve(player, clearing, suit, forest, (relic, value as u8 + 1));
    }

    /// La domanda del passo in cima alla pila, o None se il passo è automatico (e già eseguito) o
    /// non c'è niente da scegliere.
    pub(crate) fn keepers_question(
        &mut self,
        player: usize,
        step: KeepersStep,
    ) -> Option<Question> {
        let question = match step {
            KeepersStep::ScatterRelics | KeepersStep::ScatterRest | KeepersStep::Unearth { .. } => {
                unreachable!("evento casuale, non una domanda")
            }
            KeepersStep::Corner => Question::Clearing(self.corner_options(player)),
            KeepersStep::Outpost { corner } => {
                let mut near = self.map.adjacent[corner].clone();
                near.retain(|&c| self.map.on_edge(c) && self.can_place(player, c));
                Question::Clearing(near)
            }
            KeepersStep::Encamp { done } => {
                Question::OptionalClearing(self.encamp_clearings(player, done))
            }
            KeepersStep::EncampKind { .. } => Question::Piece(self.spare_waystations()),
            KeepersStep::Decamp { done } => {
                Question::OptionalClearing(self.decamp_clearings(player, done))
            }
            KeepersStep::DecampKind { clearing } => Question::Piece(distinct(
                self.waystations_in(clearing)
                    .map(|(up, down)| Piece::Building(BuildingKind::Waystation(up, down))),
            )),
            KeepersStep::Recruit => Question::OptionalClearing(self.waystations_to_man(player)),
            KeepersStep::RecruitCard { clearing } => Question::Card {
                cards: self.matching_cards(player, clearing),
                optional: false,
            },
            KeepersStep::ActClearing { act } => Question::Clearing(self.act_clearings(player, act)),
            KeepersStep::ActSuit { act, clearing } => {
                Question::Suit(self.act_suits(player, act, clearing))
            }
            KeepersStep::DelveForest {
                clearing, fought, ..
            } => {
                let forests = self.delve_forests(player, clearing);
                if fought {
                    Question::OptionalClearing(forests)
                } else {
                    Question::Clearing(forests)
                }
            }
            KeepersStep::DelveRelic { forest, .. } => {
                let relics = self.keepers(player).forests[forest].iter();
                Question::Piece(distinct(
                    relics.map(|&(kind, value)| Piece::Token(TokenKind::Relic(kind, value))),
                ))
            }
            KeepersStep::Recover {
                clearing, first, ..
            } => {
                let relics = self.recoverable(clearing);
                if first {
                    Question::Piece(relics)
                } else {
                    Question::OptionalPiece(relics)
                }
            }
            KeepersStep::Carry { from, .. } => {
                Question::OptionalPiece(distinct(self.relics_in(from)))
            }
            KeepersStep::Trophy { .. } => {
                let forests = 0..self.map.forests.len();
                Question::Clearing(forests.map(|f| MAX_CLEARINGS + f).collect())
            }
            KeepersStep::LiveOffTheLand => {
                self.stack.pop();
                for c in &mut self.board {
                    let warriors = &mut c.warriors[player];
                    *warriors -= u8::from(*warriors >= CROWDED);
                }
                return None;
            }
            KeepersStep::Gather => Question::Buttons(self.gather_menu(player)),
            KeepersStep::GatherCard { first } => {
                let hand = &self.players[player].hand;
                Question::Card {
                    cards: if self.retinue_size(player) < RETINUE {
                        hand.clone()
                    } else {
                        Vec::new()
                    },
                    optional: !first,
                }
            }
            KeepersStep::GatherColumn { .. } => Question::Buttons(COLUMN_BUTTONS.to_vec()),
            KeepersStep::ShiftFrom => {
                let retinue = &self.keepers(player).retinue;
                let columns = (0..COLUMNS).filter(|&i| !retinue[i].is_empty());
                Question::Buttons(columns.map(|i| COLUMN_BUTTONS[i]).collect())
            }
            KeepersStep::ShiftSuit { from } => {
                let column = &self.keepers(player).retinue[from];
                let mut suits = SUITS.to_vec();
                suits.retain(|&s| column.iter().any(|&card| self.retinue_suit(card) == s));
                Question::Suit(suits)
            }
            KeepersStep::ShiftTo { from, .. } => {
                let mut columns = COLUMN_BUTTONS.to_vec();
                columns.remove(from);
                Question::Buttons(columns)
            }
            KeepersStep::Draw => {
                self.stack.pop();
                let waystations: usize = self.board.iter().map(|c| c.buildings_of(player)).sum();
                let n = 1 + waystations as u8;
                self.stack.push(Step::Draw { player, n });
                return None;
            }
        };
        if question.answers().is_empty() {
            self.stack.pop();
            return None;
        }
        Some(question)
    }

    pub(crate) fn keepers_apply(&mut self, player: usize, step: KeepersStep, action: Action) {
        match (step, action) {
            (KeepersStep::Corner, Action::Clearing(corner)) => {
                self.players[player].corner = Some(corner);
                self.board[corner].warriors[player] += STARTING_WARRIORS;
                self.push_keepers(player, KeepersStep::Outpost { corner });
            }
            (KeepersStep::Outpost { .. }, Action::Clearing(c)) => {
                self.board[c].warriors[player] += STARTING_WARRIORS;
            }
            (KeepersStep::Encamp { done }, Action::Clearing(clearing)) => {
                // Law 15.4.1: senza un guerriero lì, è perché sulla mappa non c'è più niente
                let rescue = self.board[clearing].warriors[player] == 0;
                if !rescue {
                    let done = done | 1 << clearing;
                    self.push_keepers(player, KeepersStep::Encamp { done });
                }
                self.push_keepers(player, KeepersStep::EncampKind { clearing, rescue });
            }
            (KeepersStep::EncampKind { clearing, rescue }, Action::Piece(piece)) => {
                if rescue {
                    // la riserva può essere vuota: guerrieri in pagamento alla Compagnia (11.2.6)
                    let n = self.warrior_supply(player).min(1);
                    self.board[clearing].warriors[player] = n as u8;
                } else {
                    self.board[clearing].warriors[player] -= 1;
                }
                if let Piece::Building(kind) = piece {
                    self.place_building(player, kind, clearing);
                }
            }
            (KeepersStep::Decamp { done }, Action::Clearing(clearing)) => {
                let done = done | 1 << clearing;
                self.push_keepers(player, KeepersStep::Decamp { done });
                self.push_keepers(player, KeepersStep::DecampKind { clearing });
            }
            (KeepersStep::DecampKind { clearing }, Action::Piece(piece)) => {
                let c = &mut self.board[clearing];
                c.warriors[player] += 1;
                let gone = c.buildings.iter();
                if let Some(i) = gone
                    .map(|b| Piece::Building(b.kind))
                    .position(|p| p == piece)
                {
                    c.buildings.remove(i);
                }
            }
            (KeepersStep::Recruit, Action::Clearing(clearing)) => {
                self.push_keepers(player, KeepersStep::RecruitCard { clearing });
            }
            (KeepersStep::RecruitCard { clearing }, Action::Card(card)) => {
                self.play_card(player, card);
                let n = RECRUITS.min(self.warrior_supply(player));
                self.board[clearing].warriors[player] += n as u8;
                self.push_keepers(player, KeepersStep::Recruit);
            }
            (KeepersStep::ActClearing { act }, Action::Clearing(clearing)) => {
                self.push_keepers(player, KeepersStep::ActSuit { act, clearing });
            }
            (KeepersStep::ActSuit { act, clearing }, Action::Suit(suit)) => {
                self.act(player, act, clearing, suit);
            }
            (KeepersStep::DelveForest { clearing, suit, .. }, Action::Clearing(node)) => {
                let forest = node - MAX_CLEARINGS;
                let step = KeepersStep::DelveRelic {
                    clearing,
                    suit,
                    forest,
                };
                self.push_keepers(player, step);
            }
            (
                KeepersStep::DelveRelic {
                    clearing,
                    suit,
                    forest,
                },
                Action::Piece(Piece::Token(TokenKind::Relic(relic, value))),
            ) => {
                let relics = &mut self.keepers_mut(player).forests[forest];
                if let Some(i) = relics.iter().position(|&r| r == (relic, value)) {
                    relics.remove(i);
                }
                if value > 0 {
                    self.delve(player, clearing, suit, forest, (relic, value));
                } else {
                    let step = KeepersStep::Unearth {
                        clearing,
                        suit,
                        forest,
                        relic,
                    };
                    self.push_keepers(player, step);
                }
            }
            (
                KeepersStep::Recover { clearing, suit, .. },
                Action::Piece(Piece::Token(TokenKind::Relic(relic, value))),
            ) => self.recover(player, clearing, suit, (relic, value)),
            (KeepersStep::Carry { from, to, left }, Action::Piece(piece)) => {
                let tokens = &mut self.board[from].tokens;
                if let Some(i) = tokens.iter().position(|t| Piece::Token(t.kind) == piece) {
                    let relic = tokens.remove(i);
                    self.board[to].tokens.push(relic);
                }
                if left > 1 {
                    let left = left - 1;
                    self.push_keepers(player, KeepersStep::Carry { from, to, left });
                }
            }
            (KeepersStep::Trophy { relic, value }, Action::Clearing(node)) => {
                if let Some(keepers) = self.seat_of(Faction::Keepers) {
                    let forests = &mut self.keepers_mut(keepers).forests;
                    forests[node - MAX_CLEARINGS].push((relic, value));
                }
            }
            (KeepersStep::Gather, Action::Button(i)) => match self.gather_menu(player)[i] {
                Button::Gather => {
                    self.push_keepers(player, KeepersStep::GatherCard { first: true })
                }
                Button::Shift => self.push_keepers(player, KeepersStep::ShiftFrom),
                _ => {}
            },
            (KeepersStep::GatherCard { .. }, Action::Card(card)) => {
                self.push_keepers(player, KeepersStep::GatherColumn { card });
            }
            (KeepersStep::GatherColumn { card }, Action::Button(column)) => {
                self.players[player].hand.retain(|&c| c != card);
                self.keepers_mut(player).retinue[column].push(RetinueCard::Card(card));
                self.push_keepers(player, KeepersStep::GatherCard { first: false });
            }
            (KeepersStep::ShiftFrom, Action::Button(i)) => {
                let retinue = &self.keepers(player).retinue;
                let mut columns = (0..COLUMNS).filter(|&c| !retinue[c].is_empty());
                if let Some(from) = columns.nth(i) {
                    self.push_keepers(player, KeepersStep::ShiftSuit { from });
                }
            }
            (KeepersStep::ShiftSuit { from }, Action::Suit(suit)) => {
                self.push_keepers(player, KeepersStep::ShiftTo { from, suit });
            }
            (KeepersStep::ShiftTo { from, suit }, Action::Button(i)) => {
                let to = i + usize::from(i >= from);
                if let Some(card) = self.take_retinue_card(player, from, suit) {
                    self.keepers_mut(player).retinue[to].push(card);
                }
            }
            (
                KeepersStep::Encamp { .. }
                | KeepersStep::Decamp { .. }
                | KeepersStep::Recruit
                | KeepersStep::DelveForest { .. }
                | KeepersStep::Recover { .. }
                | KeepersStep::Carry { .. }
                | KeepersStep::GatherCard { .. },
                Action::Pass,
            ) => {}
            _ => unreachable!("risposta {action:?} al passo {step:?} dei Custodi"),
        }
    }

    /// Law 15.4 (in pila in ordine inverso).
    pub(crate) fn keepers_birdsong(&mut self, player: usize) {
        let k = self.keepers_mut(player);
        k.column = 0;
        k.used = Default::default();
        self.push_keepers(player, KeepersStep::Recruit);
        self.stack.push(Step::BirdsongCards { player });
        self.push_keepers(player, KeepersStep::Decamp { done: 0 });
        self.stack.push(Step::BirdsongCards { player });
        self.push_keepers(player, KeepersStep::Encamp { done: 0 });
    }

    /// Law 15.4.1: un guerriero e uno spazio, una volta per radura; con niente sulla mappa, una
    /// radura del bordo.
    fn encamp_clearings(&self, player: usize, done: u32) -> Vec<usize> {
        if self.spare_waystations().is_empty() {
            return Vec::new();
        }
        let gone = (0..self.board.len()).all(|c| {
            self.board[c].warriors[player] == 0 && self.board[c].buildings_of(player) == 0
        });
        (0..self.board.len())
            .filter(|&c| done & 1 << c == 0)
            .filter(|&c| self.free_slots(c) > 0 && self.can_place(player, c))
            .filter(|&c| {
                if gone {
                    self.map.on_edge(c)
                } else {
                    self.board[c].warriors[player] > 0
                }
            })
            .collect()
    }

    /// Law 15.4.2: una volta per radura.
    fn decamp_clearings(&self, player: usize, done: u32) -> Vec<usize> {
        if self.warrior_supply(player) == 0 {
            return Vec::new();
        }
        (0..self.board.len())
            .filter(|&c| done & 1 << c == 0 && self.can_place(player, c))
            .filter(|&c| self.waystations_in(c).next().is_some())
            .collect()
    }

    /// Law 15.4.3: radure con una stazione e una carta del loro seme.
    fn waystations_to_man(&self, player: usize) -> Vec<usize> {
        if self.warrior_supply(player) == 0 {
            return Vec::new();
        }
        (0..self.board.len())
            .filter(|&c| self.waystations_in(c).next().is_some() && self.can_place(player, c))
            .filter(|&c| !self.matching_cards(player, c).is_empty())
            .collect()
    }

    /// Carte di una colonna non ancora usate in questo Giorno, per seme.
    fn unused_retinue(&self, player: usize, column: usize) -> [u8; SUITS.len()] {
        let k = self.keepers(player);
        let mut left = [0; SUITS.len()];
        for &card in &k.retinue[column] {
            left[self.retinue_suit(card) as usize] += 1;
        }
        if column == k.column {
            for (left, used) in left.iter_mut().zip(k.used) {
                *left -= used;
            }
        }
        left
    }

    /// Law 15.5.2: semi delle carte che permettono l'azione nella radura: il suo o un uccello.
    fn act_suits(&self, player: usize, act: Act, clearing: usize) -> Vec<Suit> {
        let unused = self.unused_retinue(player, act.column());
        let mut suits = SUITS.to_vec();
        suits.retain(|&s| {
            unused[s as usize] > 0
                && (s == Suit::Bird || self.map.clearings[clearing].suit == Some(s))
        });
        suits
    }

    /// Radure in cui si può fare l'azione, con una carta della colonna che lo permetta.
    fn act_clearings(&self, player: usize, act: Act) -> Vec<usize> {
        let battles = match act {
            Act::Delve => self.battle_clearings(player),
            _ => Vec::new(),
        };
        (0..self.board.len())
            .filter(|&c| !self.act_suits(player, act, c).is_empty())
            .filter(|&c| match act {
                Act::Move | Act::LateMove => {
                    self.board[c].warriors[player] > 0
                        && !self.move_destinations(player, c).is_empty()
                }
                Act::Delve => battles.contains(&c) || !self.delve_forests(player, c).is_empty(),
                Act::Recover => !self.recoverable(c).is_empty(),
            })
            .collect()
    }

    /// Law 15.5: Crafting, poi le colonne del Seguito da sinistra a destra.
    pub(crate) fn keepers_daylight_buttons(&self, player: usize) -> Vec<Button> {
        let k = self.keepers(player);
        let mut buttons = Vec::new();
        if k.column == 0 && k.used == [0; SUITS.len()] && !self.craftable(player).is_empty() {
            buttons.push(Button::Craft);
        }
        buttons.extend(
            ACTS.into_iter()
                .filter(|act| act.column() >= k.column)
                .filter(|&act| !self.act_clearings(player, act).is_empty())
                .map(Act::button),
        );
        buttons
    }

    pub(crate) fn keepers_daylight(&mut self, player: usize, button: Button) -> bool {
        let Some(act) = ACTS.into_iter().find(|act| act.button() == button) else {
            return false;
        };
        let k = self.keepers_mut(player);
        if act.column() != k.column {
            k.column = act.column();
            k.used = Default::default();
        }
        self.push_keepers(player, KeepersStep::ActClearing { act });
        true
    }

    /// Law 15.5.2: l'azione della carta di seme `suit` nella radura.
    fn act(&mut self, player: usize, act: Act, clearing: usize, suit: Suit) {
        self.keepers_mut(player).used[suit as usize] += 1;
        match act {
            Act::Move | Act::LateMove => self.stack.push(Step::MoveDestination {
                player,
                from: clearing,
            }),
            Act::Delve => {
                // Law 15.5.2.II: se si può combattere lì, si deve
                let fought = self.battle_clearings(player).contains(&clearing);
                let step = KeepersStep::DelveForest {
                    clearing,
                    suit,
                    fought,
                };
                self.push_keepers(player, step);
                if fought {
                    self.stack.push(Step::BattleDefender {
                        attacker: player,
                        clearing,
                    });
                }
            }
            Act::Recover => {
                let step = KeepersStep::Recover {
                    clearing,
                    suit,
                    first: true,
                };
                self.push_keepers(player, step);
            }
        }
    }

    /// Law 15.5.2.II: foreste adiacenti con una reliquia, governando la radura con almeno un
    /// guerriero. Law V.6.2: niente entra nella Terra bruciata.
    fn delve_forests(&self, player: usize, clearing: usize) -> Vec<usize> {
        let c = &self.board[clearing];
        if c.warriors[player] == 0 || c.scorched || self.ruler(clearing) != Some(player) {
            return Vec::new();
        }
        let k = self.keepers(player);
        (0..self.map.forests.len())
            .filter(|&f| self.map.forests[f].clearings.contains(&clearing))
            .filter(|&f| !k.forests[f].is_empty())
            .map(|f| MAX_CLEARINGS + f)
            .collect()
    }

    /// Law 15.5.2.IIa–b: la reliquia scoperta entra nella radura; se si governano meno radure
    /// intorno alla foresta del suo valore, la carta si scarta.
    fn delve(
        &mut self,
        player: usize,
        clearing: usize,
        suit: Suit,
        forest: usize,
        (relic, value): (RelicKind, u8),
    ) {
        self.board[clearing].tokens.push(crate::board::Token {
            owner: player,
            kind: TokenKind::Relic(relic, value),
        });
        let around = self.map.forests[forest].clearings.iter();
        let ruled = around.filter(|&&c| self.ruler(c) == Some(player)).count();
        if ruled < usize::from(value) {
            self.lose_retinue_card(player, suit);
        }
    }

    /// Law 15.5.2.IIIa: reliquie nella radura del tipo di una stazione che è lì.
    fn recoverable(&self, clearing: usize) -> Vec<Piece> {
        distinct(self.relics_in(clearing).filter(|p| {
            self.waystations_in(clearing)
                .any(|(up, _)| matches!(p, Piece::Token(TokenKind::Relic(kind, _)) if *kind == up))
        }))
    }

    /// Law 15.5.2.IIIa–c.
    fn recover(
        &mut self,
        player: usize,
        clearing: usize,
        suit: Suit,
        (relic, value): (RelicKind, u8),
    ) {
        let tokens = &mut self.board[clearing].tokens;
        if let Some(i) = tokens
            .iter()
            .position(|t| t.kind == TokenKind::Relic(relic, value))
        {
            tokens.remove(i);
        }
        let recovered = &mut self.keepers_mut(player).recovered;
        // le caselle si riempiono da sinistra: una colonna è completa quando c'è ogni tipo
        let sets = |r: &[u8; 3]| r.iter().copied().min();
        let before = sets(recovered);
        recovered[relic as usize] += 1;
        let filled = sets(recovered) > before;
        self.score(player, u32::from(value) + if filled { SET_VP } else { 0 });
        let ruled = (0..self.board.len())
            .filter(|&c| self.map.clearings[c].suit == self.map.clearings[clearing].suit)
            .filter(|&c| self.ruler(c) == Some(player))
            .count();
        if ruled < usize::from(value) {
            self.lose_retinue_card(player, suit);
        } else {
            let step = KeepersStep::Recover {
                clearing,
                suit,
                first: false,
            };
            self.push_keepers(player, step);
        }
    }

    /// La prima carta del seme nella colonna.
    fn take_retinue_card(
        &mut self,
        player: usize,
        column: usize,
        suit: Suit,
    ) -> Option<RetinueCard> {
        let cards = &self.keepers(player).retinue[column];
        let i = cards
            .iter()
            .position(|&card| self.retinue_suit(card) == suit)?;
        Some(self.keepers_mut(player).retinue[column].remove(i))
    }

    /// Law 15.5.2.IIb, 15.5.2.IIIc: scarta la carta usata per l'azione in corso; il Servitore
    /// fedele esce dal gioco.
    fn lose_retinue_card(&mut self, player: usize, suit: Suit) {
        let column = self.keepers(player).column;
        let card = self.take_retinue_card(player, column, suit);
        self.keepers_mut(player).used[suit as usize] -= 1;
        if let Some(RetinueCard::Card(id)) = card {
            self.discard_card(id);
        }
    }

    /// Law 15.2.4: ogni guerriero mosso può portare una reliquia.
    pub(crate) fn offer_relics(&mut self, player: usize, from: usize, to: usize, n: u8) {
        if self.players[player].faction == Faction::Keepers && self.relics_in(from).next().is_some()
        {
            self.push_keepers(player, KeepersStep::Carry { from, to, left: n });
        }
    }

    /// Law 15.2.4: con una reliquia e un guerriero nella radura si ignora il primo colpo.
    pub(crate) fn devout_knights(&self, player: usize, clearing: usize) -> bool {
        self.players[player].faction == Faction::Keepers
            && self.board[clearing].warriors[player] > 0
            && self.relics_in(clearing).next().is_some()
    }

    /// Law 15.2.5: chi toglie una reliquia segna un punto in più e la rimette in una foresta.
    pub(crate) fn relic_removed(&mut self, dealer: usize, piece: Piece) {
        if let Piece::Token(TokenKind::Relic(relic, value)) = piece {
            self.score(dealer, 1);
            self.push_keepers(dealer, KeepersStep::Trophy { relic, value });
        }
    }

    /// Law 15.6 (in pila in ordine inverso).
    pub(crate) fn keepers_evening(&mut self, player: usize) {
        self.stack.push(Step::DiscardDown { player });
        for step in [
            KeepersStep::Draw,
            KeepersStep::Gather,
            KeepersStep::LiveOffTheLand,
        ] {
            self.push_keepers(player, step);
        }
    }

    fn retinue_size(&self, player: usize) -> usize {
        self.keepers(player).retinue.iter().map(Vec::len).sum()
    }

    /// Law 15.6.2: aggiungere carte o, in alternativa, spostarne una.
    fn gather_menu(&self, player: usize) -> Vec<Button> {
        let size = self.retinue_size(player);
        let mut menu = Vec::new();
        if size < RETINUE && !self.players[player].hand.is_empty() {
            menu.push(Button::Gather);
        }
        if size > 0 {
            menu.push(Button::Shift);
        }
        menu.push(Button::Decline);
        menu
    }

    /// Reliquie di questo tipo nella foresta, per le righe delle foreste nell'osservazione.
    pub(crate) fn relics_in_forest(&self, forest: usize, piece: Piece) -> usize {
        let (Some(keepers), Piece::Token(TokenKind::Relic(kind, value))) =
            (self.seat_of(Faction::Keepers), piece)
        else {
            return 0;
        };
        // vuote finché il setup non le ha riempite
        let relics = self.keepers(keepers).forests.get(forest);
        let relics = relics.into_iter().flatten();
        relics.filter(|&&relic| relic == (kind, value)).count()
    }

    pub(crate) fn keepers_feature_names() -> Vec<String> {
        let mut names = Vec::new();
        for column in COLUMN_BUTTONS {
            names.extend(SUITS.map(|s| format!("keepers:retinue:{column:?}:{s:?}")));
            names.push(format!("keepers:retinue:{column:?}:Faithful"));
        }
        names.extend(COLUMN_BUTTONS.map(|c| format!("keepers:column:{c:?}")));
        names.extend(SUITS.map(|s| format!("keepers:used:{s:?}")));
        for kind in RELIC_KINDS {
            names.push(format!("keepers:recovered:{kind:?}"));
            names.extend((1..=VALUES.len()).map(|v| format!("keepers:unseen:{kind:?}{v}")));
        }
        names
    }

    pub(crate) const KEEPERS_FEATURES: usize = COLUMNS * (SUITS.len() + 1)
        + COLUMNS
        + SUITS.len()
        + RELIC_KINDS.len() * (1 + VALUES.len());

    pub(crate) fn encode_keepers(&self, f: &mut Features) {
        let Some(player) = self.seat_of(Faction::Keepers) else {
            f.skip(Self::KEEPERS_FEATURES);
            return;
        };
        let k = self.keepers(player);
        for column in &k.retinue {
            let suits = column.iter().map(|&card| self.retinue_suit(card) as usize);
            f.counts(SUITS.len(), suits);
            let faithful = column.iter().filter(|&&c| c == RetinueCard::Faithful);
            f.push(faithful.count() as f32);
        }
        f.one_hot(COLUMNS, Some(k.column));
        for used in k.used {
            f.push(f32::from(used));
        }
        for (recovered, unseen) in k.recovered.into_iter().zip(k.unseen) {
            f.push(f32::from(recovered) / RELICS_OF_A_KIND as f32);
            for n in unseen {
                f.push(f32::from(n));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{KeepersStep, RetinueCard};
    use crate::board::{BuildingKind, Piece, RelicKind, Token, TokenKind, MAX_CLEARINGS};
    use crate::factions::Faction;
    use crate::map::Suit;
    use crate::state::{Action, Button, Chance, ChanceOutcome, GameState, Pending, Question, Step};
    use crate::testutil::{bare_table, clear_hand, give, new_game_on, place_buildings};
    use RelicKind::{Figure, Jewelry, Tablet};

    // Mappa Autunno: volpe 0, 5, 7, 10; coniglio 1, 3, 8, 11; topo 2, 4, 6, 9; 0 tocca 1, 3, 4.
    // Foreste: 0 fra 0, 1, 2, 3; 1 fra 0, 3, 4, 5; 2 fra 2, 3, 5, 6, 7; 3 fra 4, 5, 11
    const ENEMY: usize = 0;
    const KEEPERS: usize = 1;

    /// Generic, Custodi, Generic; tocca ai Custodi.
    fn keepers() -> GameState {
        let factions = [Faction::Generic, Faction::Keepers, Faction::Generic];
        let mut g = bare_table(&factions, KEEPERS);
        g.keepers_mut(KEEPERS).forests = vec![Vec::new(); 7];
        g
    }

    fn relic(kind: RelicKind, value: u8) -> Action {
        Action::Piece(Piece::Token(TokenKind::Relic(kind, value)))
    }

    fn waystation(up: RelicKind, down: RelicKind) -> Action {
        Action::Piece(Piece::Building(BuildingKind::Waystation(up, down)))
    }

    fn put_relic(g: &mut GameState, clearing: usize, kind: RelicKind, value: u8) {
        g.board[clearing].tokens.push(Token {
            owner: KEEPERS,
            kind: TokenKind::Relic(kind, value),
        });
    }

    fn put_waystation(g: &mut GameState, clearing: usize, up: RelicKind, down: RelicKind) {
        let kind = BuildingKind::Waystation(up, down);
        place_buildings(g, clearing, KEEPERS, kind, 1);
    }

    fn step(g: &mut GameState, step: KeepersStep) {
        g.stack = vec![Step::Turn, Step::Daylight];
        g.start(Step::Keepers {
            player: KEEPERS,
            step,
        });
    }

    fn at_daylight(g: &GameState) -> bool {
        matches!(g.stack.last(), Some(Step::Daylight))
    }

    fn daylight(g: &mut GameState) {
        g.stack = vec![Step::Turn];
        g.turn_state.daylight = true;
        g.start(Step::Daylight);
    }

    fn buttons(g: &GameState) -> Vec<Button> {
        match g.pending() {
            Pending::Decision {
                question: Question::Buttons(b),
                ..
            } => b.clone(),
            other => panic!("attesi bottoni, trovato {other:?}"),
        }
    }

    fn press(g: &mut GameState, button: Button) {
        let i = buttons(g).iter().position(|&b| b == button).unwrap();
        g.apply(Action::Button(i)).unwrap();
    }

    fn clearings(list: &[usize]) -> Vec<Action> {
        list.iter().map(|&c| Action::Clearing(c)).collect()
    }

    /// Le stesse, con la rinuncia.
    fn or_pass(list: &[usize]) -> Vec<Action> {
        [clearings(list), vec![Action::Pass]].concat()
    }

    fn forest(f: usize) -> Action {
        Action::Clearing(MAX_CLEARINGS + f)
    }

    fn roll(g: &mut GameState, dice: [u8; 2]) {
        g.resolve_chance(ChanceOutcome::Dice(dice)).unwrap();
    }

    #[test]
    fn setup_scatters_relics_and_garrisons_the_edge() {
        // Law 15.3
        let mut g = new_game_on("fall", &[Faction::Keepers, Faction::Alliance], 2).unwrap();
        let mut chances = Vec::new();
        while let Pending::Chance(chance) = g.pending() {
            chances.push(chance.clone());
            let outcome = g.sample_chance().unwrap();
            g.resolve_chance(outcome).unwrap();
        }
        assert_eq!(chances.last(), Some(&Chance::Relics { relics: 12 }));
        assert_eq!(g.keepers(0).forests.len(), 7);
        assert!(g.keepers(0).forests.iter().all(|f| f.len() == 1));
        assert_eq!(g.keepers(0).pile.len(), 5);
        assert_eq!(g.legal_actions(), clearings(&[0, 2, 8, 11]));
        g.apply(Action::Clearing(8)).unwrap();
        // accanto alla 8, sul bordo: 7 e 9, non 6
        assert_eq!(g.legal_actions(), clearings(&[7, 9]));
        g.apply(Action::Clearing(9)).unwrap();
        assert_eq!((g.board[8].warriors[0], g.board[9].warriors[0]), (4, 4));
        assert_eq!(g.warrior_supply(0), 7);
        // lontane dalle radure 8 e 9: le foreste 0, 1, 2 e 3
        assert_eq!(
            g.pending(),
            &Pending::Chance(Chance::RelicForests { forests: 4 })
        );
        g.resolve_chance(ChanceOutcome::Permutation(vec![2, 0, 3, 1]))
            .unwrap();
        let k = g.keepers(0);
        let sizes: Vec<usize> = k.forests.iter().map(Vec::len).collect();
        assert_eq!(sizes, [2, 2, 3, 2, 1, 1, 1]);
        assert!(k.forests.iter().flatten().all(|&(_, value)| value == 0));
        for kind in [Figure, Tablet, Jewelry] {
            let relics = k.forests.iter().flatten();
            assert_eq!(relics.filter(|&&(found, _)| found == kind).count(), 4);
        }
        let retinue = k.retinue.clone();
        assert_eq!(
            retinue,
            [const { [RetinueCard::Faithful] }; 3].map(Vec::from)
        );
    }

    #[test]
    fn encamping_replaces_a_warrior_once_per_clearing() {
        // Law 15.4.1 (Autunno: la 0 ha uno spazio, la 1 due)
        let mut g = keepers();
        g.board[0].warriors[KEEPERS] = 2;
        g.board[1].warriors[KEEPERS] = 2;
        step(&mut g, KeepersStep::Encamp { done: 0 });
        assert_eq!(g.legal_actions(), or_pass(&[0, 1]));
        g.apply(Action::Clearing(1)).unwrap();
        // tre stazioni, ognuna su un lato o sull'altro
        assert_eq!(g.legal_actions().len(), 6);
        g.apply(waystation(Tablet, Figure)).unwrap();
        assert_eq!(g.board[1].warriors[KEEPERS], 1);
        assert_eq!(g.board[1].buildings_of(KEEPERS), 1);
        assert_eq!(g.legal_actions(), or_pass(&[0]));
        g.apply(Action::Clearing(0)).unwrap();
        assert_eq!(g.legal_actions().len(), 4);
        assert!(!g.legal_actions().contains(&waystation(Figure, Tablet)));
        g.apply(waystation(Figure, Jewelry)).unwrap();
        assert!(at_daylight(&g));
    }

    #[test]
    fn keepers_without_pieces_come_back_from_the_edge() {
        // Law 15.4.1
        let mut g = keepers();
        step(&mut g, KeepersStep::Encamp { done: 0 });
        // il bordo: tutte tranne 3, 5 e 6
        let edge = or_pass(&[0, 1, 2, 4, 7, 8, 9, 10, 11]);
        assert_eq!(g.legal_actions(), edge);
        g.apply(Action::Clearing(10)).unwrap();
        g.apply(waystation(Jewelry, Tablet)).unwrap();
        assert_eq!(g.board[10].warriors[KEEPERS], 1);
        assert_eq!(g.board[10].buildings_of(KEEPERS), 1);
        assert!(at_daylight(&g));
        // con anche solo una stazione sulla mappa, niente
        g.board[10].warriors[KEEPERS] = 0;
        assert!(g.encamp_clearings(KEEPERS, 0).is_empty());
        // Law 11.2.6: con tutti i guerrieri in pagamento alla Compagnia torna solo la stazione
        let mut g = bare_table(
            &[Faction::Generic, Faction::Keepers, Faction::Riverfolk],
            KEEPERS,
        );
        g.riverfolk_mut(2).funds[KEEPERS] = 15;
        step(&mut g, KeepersStep::Encamp { done: 0 });
        g.apply(Action::Clearing(10)).unwrap();
        g.apply(waystation(Jewelry, Tablet)).unwrap();
        assert_eq!(g.board[10].warriors[KEEPERS], 0);
        assert_eq!(g.board[10].buildings_of(KEEPERS), 1);
    }

    #[test]
    fn decamping_turns_a_waystation_into_a_warrior() {
        // Law 15.4.2
        let mut g = keepers();
        put_waystation(&mut g, 1, Tablet, Figure);
        put_waystation(&mut g, 1, Figure, Jewelry);
        step(&mut g, KeepersStep::Decamp { done: 0 });
        g.apply(Action::Clearing(1)).unwrap();
        assert_eq!(
            g.legal_actions(),
            vec![waystation(Tablet, Figure), waystation(Figure, Jewelry)]
        );
        g.apply(waystation(Figure, Jewelry)).unwrap();
        assert_eq!(g.board[1].warriors[KEEPERS], 1);
        assert_eq!(g.board[1].buildings_of(KEEPERS), 1);
        // una volta per radura
        assert!(at_daylight(&g));
        assert_eq!(g.spare_waystations().len(), 4);
    }

    #[test]
    fn recruiting_spends_matching_cards_at_waystations() {
        // Law 15.4.3
        let mut g = keepers();
        put_waystation(&mut g, 1, Tablet, Figure);
        g.board[4].warriors[KEEPERS] = 12;
        let rabbit = give(&mut g, KEEPERS, "bunny_cobbler");
        let bird = give(&mut g, KEEPERS, "bird_armorers");
        give(&mut g, KEEPERS, "mouse_sword");
        step(&mut g, KeepersStep::Recruit);
        assert_eq!(g.legal_actions(), or_pass(&[1]));
        g.apply(Action::Clearing(1)).unwrap();
        assert_eq!(
            g.legal_actions(),
            vec![Action::Card(rabbit), Action::Card(bird)]
        );
        g.apply(Action::Card(rabbit)).unwrap();
        assert_eq!(g.board[1].warriors[KEEPERS], 2);
        // nella riserva ne resta uno
        g.apply(Action::Clearing(1)).unwrap();
        assert_eq!(g.board[1].warriors[KEEPERS], 3);
        assert!(at_daylight(&g));
    }

    #[test]
    fn the_retinue_acts_from_left_to_right() {
        // Law 15.5.2.I: una carta, un movimento, da una radura del suo seme
        let mut g = keepers();
        g.board[0].warriors[KEEPERS] = 2;
        g.board[1].warriors[KEEPERS] = 1;
        let rabbit = give(&mut g, KEEPERS, "bunny_cobbler");
        clear_hand(&mut g, KEEPERS);
        g.keepers_mut(KEEPERS).retinue[0].push(RetinueCard::Card(rabbit));
        daylight(&mut g);
        // niente da scavare o recuperare; il terzo movimento viene dalla terza colonna
        assert_eq!(buttons(&g)[1..], [Button::Move, Button::LateMove]);
        press(&mut g, Button::Move);
        assert_eq!(g.legal_actions(), clearings(&[0, 1]));
        g.apply(Action::Clearing(1)).unwrap();
        // per la 1 vanno bene sia il coniglio sia il Servitore
        assert_eq!(
            g.legal_actions(),
            vec![Action::Suit(Suit::Rabbit), Action::Suit(Suit::Bird)]
        );
        g.apply(Action::Suit(Suit::Rabbit)).unwrap();
        g.apply(Action::Clearing(2)).unwrap();
        g.apply(Action::Number(1)).unwrap();
        assert_eq!(g.board[2].warriors[KEEPERS], 1);
        assert_eq!(g.keepers(KEEPERS).used, [0, 1, 0, 0]);
        // le carte restano nel Seguito; passare alla terza colonna chiude le altre
        assert_eq!(g.retinue_size(KEEPERS), 4);
        press(&mut g, Button::LateMove);
        g.apply(Action::Clearing(0)).unwrap();
        g.apply(Action::Clearing(3)).unwrap();
        g.apply(Action::Number(2)).unwrap();
        assert_eq!(buttons(&g), vec![Button::EndDaylight]);
    }

    #[test]
    fn delving_flips_a_relic_and_may_cost_the_card() {
        // Law 15.5.2.II
        let start = || {
            let mut g = keepers();
            g.board[0].warriors[KEEPERS] = 1;
            g.board[1].warriors[KEEPERS] = 1;
            let k = g.keepers_mut(KEEPERS);
            k.forests[0] = vec![(Tablet, 0), (Figure, 2)];
            k.forests[2] = vec![(Jewelry, 0)];
            daylight(&mut g);
            assert_eq!(
                buttons(&g)[1..],
                [Button::Move, Button::Delve, Button::LateMove]
            );
            press(&mut g, Button::Delve);
            // dalla 1 e dalla 0 si arriva alla foresta 0
            g.apply(Action::Clearing(1)).unwrap();
            assert_eq!(g.legal_actions(), vec![relic(Tablet, 0), relic(Figure, 2)]);
            g
        };
        // già scoperta, di valore 2: intorno alla foresta 0 se ne governano due
        let mut g = start();
        g.apply(relic(Figure, 2)).unwrap();
        assert_eq!(g.board[1].tokens[0].kind, TokenKind::Relic(Figure, 2));
        assert_eq!(g.retinue_size(KEEPERS), 3);
        assert_eq!(g.keepers(KEEPERS).used, [0, 0, 0, 1]);
        assert!(at_daylight(&g));
        // coperta: il valore è uno dei quattro del suo tipo
        let mut g = start();
        g.apply(relic(Tablet, 0)).unwrap();
        assert_eq!(
            g.pending(),
            &Pending::Chance(Chance::RelicValue { relics: 4 })
        );
        g.resolve_chance(ChanceOutcome::Index(2)).unwrap();
        assert_eq!(g.board[1].tokens[0].kind, TokenKind::Relic(Tablet, 3));
        let k = g.keepers(KEEPERS);
        assert_eq!(k.unseen, [[1, 1, 2], [1, 1, 1], [1, 1, 2]]);
        assert_eq!(k.forests[0], vec![(Figure, 2)]);
        // tre è più di due: il Servitore fedele esce dal gioco
        assert!(k.retinue[1].is_empty());
        assert_eq!(k.used, [0; 4]);
        assert!(g.discard.is_empty());
    }

    #[test]
    fn the_second_column_must_battle_before_delving() {
        // Law 15.5.2.II: se si può combattere si deve; poi serve governare con un guerriero
        let start = |enemies: u8| {
            let mut g = keepers();
            g.board[0].warriors = [enemies, 3, 0, 0, 0];
            g.keepers_mut(KEEPERS).forests[0] = vec![(Tablet, 1)];
            daylight(&mut g);
            // una sola radura e una sola carta: si chiede subito chi attaccare
            press(&mut g, Button::Delve);
            assert_eq!(g.legal_actions(), vec![Action::Player(ENEMY)]);
            g.apply(Action::Player(ENEMY)).unwrap();
            g
        };
        let mut g = start(3);
        roll(&mut g, [1, 0]);
        // dopo la battaglia scavare è facoltativo
        assert_eq!(g.legal_actions(), vec![forest(0), Action::Pass]);
        g.apply(forest(0)).unwrap();
        assert_eq!(g.board[0].tokens.len(), 1);
        // senza governare la radura, niente scavo
        let mut g = start(4);
        roll(&mut g, [0, 0]);
        assert!(at_daylight(&g) && g.board[0].tokens.is_empty());
    }

    #[test]
    fn recovering_scores_values_and_complete_sets() {
        // Law 15.5.2.III (l'esempio del regolamento per imparare: 1 e 2 di un tipo, 3 dell'altro)
        let mut g = keepers();
        let mouse = 4;
        for (kind, value) in [(Tablet, 1), (Tablet, 2), (Jewelry, 3), (Figure, 1)] {
            put_relic(&mut g, mouse, kind, value);
        }
        put_waystation(&mut g, mouse, Tablet, Figure);
        put_waystation(&mut g, mouse, Jewelry, Tablet);
        g.board[mouse].warriors[KEEPERS] = 1;
        g.board[2].warriors[KEEPERS] = 1;
        g.keepers_mut(KEEPERS).recovered = [1, 0, 0];
        daylight(&mut g);
        press(&mut g, Button::Recover);
        // solo i tipi delle stazioni; la prima è obbligatoria
        assert_eq!(
            g.legal_actions(),
            vec![relic(Tablet, 1), relic(Tablet, 2), relic(Jewelry, 3)]
        );
        g.apply(relic(Tablet, 1)).unwrap();
        g.apply(relic(Tablet, 2)).unwrap();
        assert_eq!(g.vp(KEEPERS), 3);
        assert_eq!(g.legal_actions(), vec![relic(Jewelry, 3), Action::Pass]);
        g.apply(relic(Jewelry, 3)).unwrap();
        // tre punti e due per la prima colonna completa; si governano solo due topi
        assert_eq!(g.vp(KEEPERS), 8);
        let k = g.keepers(KEEPERS);
        assert_eq!(k.recovered, [1, 2, 1]);
        assert!(k.retinue[2].is_empty());
        assert_eq!(g.board[mouse].tokens.len(), 1);
        assert_eq!(buttons(&g), vec![Button::EndDaylight]);
    }

    #[test]
    fn a_discarded_retinue_card_goes_to_the_discard_pile() {
        // Law 15.5.2.IIIc; solo il Servitore fedele esce dal gioco (15.3.5)
        let mut g = keepers();
        put_relic(&mut g, 0, Figure, 2);
        put_waystation(&mut g, 0, Figure, Jewelry);
        let fox = give(&mut g, KEEPERS, "fox_anvil");
        clear_hand(&mut g, KEEPERS);
        g.deck.retain(|&c| c != fox);
        g.keepers_mut(KEEPERS).retinue[2].push(RetinueCard::Card(fox));
        daylight(&mut g);
        press(&mut g, Button::Recover);
        g.apply(Action::Suit(Suit::Fox)).unwrap();
        // si governa solo la 0, che è volpe
        assert_eq!(g.vp(KEEPERS), 2);
        assert_eq!(g.discard, vec![fox]);
        assert_eq!(g.keepers(KEEPERS).retinue[2], vec![RetinueCard::Faithful]);
    }

    #[test]
    fn devout_knights_ignore_the_first_hit() {
        // Law 15.2.4: con una reliquia e un guerriero nella radura, anche per un'imboscata
        let battle = |relics: bool, ambushed: bool| {
            let mut g = keepers();
            g.board[0].warriors = [4, 4, 0, 0, 0];
            if relics {
                put_relic(&mut g, 0, Figure, 1);
            }
            let ambush = give(&mut g, ENEMY, "fox_ambush");
            if !ambushed {
                clear_hand(&mut g, ENEMY);
            }
            g.stack = vec![Step::Turn, Step::Daylight];
            g.begin_battle(KEEPERS, ENEMY, 0, None);
            g.refresh();
            if ambushed {
                g.apply(Action::Card(ambush)).unwrap();
            }
            roll(&mut g, [2, 2]);
            g.board[0].warriors[KEEPERS]
        };
        assert_eq!(battle(false, false), 2);
        assert_eq!(battle(true, false), 3);
        assert_eq!(battle(false, true), 0);
        // uno dell'imboscata, poi più niente
        assert_eq!(battle(true, true), 1);
    }

    #[test]
    fn warriors_carry_a_relic_each() {
        // Law 15.2.4
        let mut g = keepers();
        g.board[0].warriors[KEEPERS] = 3;
        for value in [1, 2, 2] {
            put_relic(&mut g, 0, Figure, value);
        }
        put_relic(&mut g, 0, Tablet, 3);
        g.stack = vec![Step::Turn, Step::Daylight];
        g.start(Step::MoveOrigin {
            player: KEEPERS,
            optional: false,
        });
        g.apply(Action::Clearing(0)).unwrap();
        g.apply(Action::Clearing(4)).unwrap();
        g.apply(Action::Number(2)).unwrap();
        assert_eq!(
            g.legal_actions(),
            vec![
                relic(Figure, 1),
                relic(Figure, 2),
                relic(Tablet, 3),
                Action::Pass
            ]
        );
        g.apply(relic(Figure, 2)).unwrap();
        g.apply(relic(Tablet, 3)).unwrap();
        // due guerrieri, due reliquie
        assert!(at_daylight(&g));
        assert_eq!((g.board[0].tokens.len(), g.board[4].tokens.len()), (2, 2));
    }

    #[test]
    fn a_removed_relic_goes_back_to_a_forest() {
        // Law 15.2.5: due punti a chi la toglie, che sceglie la foresta
        let mut g = keepers();
        g.board[0].warriors = [2, 0, 0, 0, 0];
        put_relic(&mut g, 0, Jewelry, 3);
        g.current = ENEMY;
        g.stack = vec![Step::Turn, Step::Daylight];
        g.begin_battle(ENEMY, KEEPERS, 0, None);
        g.refresh();
        roll(&mut g, [0, 0]);
        assert_eq!(g.vp(ENEMY), 2);
        assert_eq!(
            g.pending(),
            &Pending::Decision {
                player: ENEMY,
                question: Question::Clearing((12..19).collect())
            }
        );
        g.apply(forest(6)).unwrap();
        // resta scoperta
        assert_eq!(g.keepers(KEEPERS).forests[6], vec![(Jewelry, 3)]);
        assert!(g.board[0].tokens.is_empty() && at_daylight(&g));
    }

    #[test]
    fn crowded_warriors_starve_in_the_evening() {
        // Law 15.6.1
        let mut g = keepers();
        for (c, n) in [(0, 3), (1, 4), (2, 6)] {
            g.board[c].warriors[KEEPERS] = n;
        }
        step(&mut g, KeepersStep::LiveOffTheLand);
        let left = [0, 1, 2].map(|c| g.board[c].warriors[KEEPERS]);
        assert_eq!(left, [3, 3, 5]);
    }

    #[test]
    fn gathering_adds_cards_or_shifts_one() {
        // Law 15.6.2
        let mut g = keepers();
        let fox = give(&mut g, KEEPERS, "fox_anvil");
        let mouse = give(&mut g, KEEPERS, "mouse_sword");
        step(&mut g, KeepersStep::Gather);
        assert_eq!(
            buttons(&g),
            vec![Button::Gather, Button::Shift, Button::Decline]
        );
        let mut shifted = g.clone();
        press(&mut g, Button::Gather);
        assert_eq!(
            g.legal_actions(),
            vec![Action::Card(fox), Action::Card(mouse)]
        );
        g.apply(Action::Card(fox)).unwrap();
        assert_eq!(
            buttons(&g),
            vec![Button::Move, Button::Delve, Button::Recover]
        );
        press(&mut g, Button::Delve);
        assert_eq!(g.legal_actions(), vec![Action::Card(mouse), Action::Pass]);
        g.apply(Action::Pass).unwrap();
        assert_eq!(
            g.keepers(KEEPERS).retinue[1],
            vec![RetinueCard::Faithful, RetinueCard::Card(fox)]
        );
        assert_eq!(g.hand(KEEPERS), &[mouse]);
        assert!(at_daylight(&g));
        // in alternativa: una carta da una colonna a un'altra
        press(&mut shifted, Button::Shift);
        press(&mut shifted, Button::Move);
        assert_eq!(buttons(&shifted), vec![Button::Delve, Button::Recover]);
        press(&mut shifted, Button::Recover);
        let sizes = shifted.keepers(KEEPERS).retinue.clone().map(|c| c.len());
        assert_eq!(sizes, [0, 1, 2]);
        assert!(at_daylight(&shifted));
        // Law 15.6.2: dieci carte al massimo
        g.keepers_mut(KEEPERS).retinue[0] = vec![RetinueCard::Faithful; 6];
        step(&mut g, KeepersStep::Gather);
        press(&mut g, Button::Gather);
        press(&mut g, Button::Move);
        assert_eq!(g.retinue_size(KEEPERS), 10);
        assert!(at_daylight(&g));
        give(&mut g, KEEPERS, "bird_armorers");
        assert!(!g.gather_menu(KEEPERS).contains(&Button::Gather));
    }

    #[test]
    fn each_waystation_draws_a_card() {
        // Law 15.6.3
        let mut g = keepers();
        put_waystation(&mut g, 0, Figure, Jewelry);
        put_waystation(&mut g, 1, Tablet, Figure);
        step(&mut g, KeepersStep::Draw);
        assert_eq!(g.hand(KEEPERS).len(), 3);
    }

    #[test]
    fn waystations_of_any_type_craft() {
        // Law 15.2.3
        let mut g = keepers();
        put_waystation(&mut g, 0, Jewelry, Figure);
        let anvil = give(&mut g, KEEPERS, "fox_anvil");
        daylight(&mut g);
        press(&mut g, Button::Craft);
        g.apply(Action::Card(anvil)).unwrap();
        assert_eq!(g.vp(KEEPERS), 2);
        assert_eq!(g.items(KEEPERS).len(), 1);
        // dopo la prima azione del Seguito non si fabbrica più (15.5.1)
        give(&mut g, KEEPERS, "fox_foxfolksteel");
        g.board[0].crafters_used = Default::default();
        put_waystation(&mut g, 5, Tablet, Figure);
        g.refresh();
        assert!(buttons(&g).contains(&Button::Craft));
        g.keepers_mut(KEEPERS).column = 1;
        g.refresh();
        assert!(!buttons(&g).contains(&Button::Craft));
    }
}
