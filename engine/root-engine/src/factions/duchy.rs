//! Ducato Sotterraneo (Law 12). Passi, domande e risposte stanno qui; `state.rs` li esegue come
//! `Step::Duchy`.
//!
//! La Tana (12.2.2) è una radura fuori dalla mappa: ci stanno solo guerrieri del Ducato, quindi
//! basta un contatore. Nei movimenti è il nodo `BURROW`.

use serde::Serialize;

use crate::board::{BuildingKind, Piece, Token, TokenKind, BURROW};
use crate::cards::CardId;
use crate::encoding::Features;
use crate::factions::hundreds::HundredsStep;
use crate::factions::{Faction, FactionState};
use crate::map::Suit;
use crate::state::{Action, Button, GameState, Question, Step, StepInfo};

/// Law 12.3.1.
pub(crate) const WARRIORS: usize = 20;
const TUNNELS: usize = 3;
/// Law 12.3.3: guerrieri nell'angolo e in ogni radura adiacente.
const STARTING_WARRIORS: u8 = 2;
/// Law 12.3.4: cittadelle e mercati.
const BUILDINGS: usize = 3;
/// Law 12.4: guerrieri in più per ogni cittadella sulla mappa, nell'ordine (plancia della fazione).
const CITADEL_WARRIORS: [u8; BUILDINGS] = [1, 2, 2];
/// Law 12.5.1.V.
const DIG_MOVE: u8 = 4;
/// Law 12.3.6: corone per grado.
const CROWNS: u8 = 3;
/// Law 12.5.3.II–III: carte da mostrare e punti, per grado (carte dei ministri e plancia).
const SWAY_CARDS: [u8; 3] = [2, 3, 4];
const SWAY_VP: [u32; 3] = [1, 2, 3];
/// Law 12.5.2.VII.
const DUCHESS_VP: u32 = 2;
const SUITS: [Suit; 3] = [Suit::Fox, Suit::Rabbit, Suit::Mouse];

/// Law 12.5.2: i ministri, tre per grado (scudieri, nobili, signori).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum Minister {
    Foremole,
    Captain,
    Marshal,
    Brigadier,
    Banker,
    Mayor,
    DuchessOfMud,
    BaronOfDirt,
    EarlOfStone,
}

const MINISTERS: [Minister; 9] = [
    Minister::Foremole,
    Minister::Captain,
    Minister::Marshal,
    Minister::Brigadier,
    Minister::Banker,
    Minister::Mayor,
    Minister::DuchessOfMud,
    Minister::BaronOfDirt,
    Minister::EarlOfStone,
];

impl Minister {
    fn rank(self) -> usize {
        self as usize / 3
    }

    fn button(self) -> Button {
        match self {
            Minister::Foremole => Button::Foremole,
            Minister::Captain => Button::Captain,
            Minister::Marshal => Button::Marshal,
            Minister::Brigadier => Button::Brigadier,
            Minister::Banker => Button::Banker,
            Minister::Mayor => Button::Mayor,
            Minister::DuchessOfMud => Button::DuchessOfMud,
            Minister::BaronOfDirt => Button::BaronOfDirt,
            Minister::EarlOfStone => Button::EarlOfStone,
        }
    }

    fn from_button(button: Button) -> Option<Self> {
        MINISTERS.into_iter().find(|m| m.button() == button)
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub(crate) struct DuchyState {
    /// Law 12.2.2: guerrieri nella Tana.
    pub(crate) burrow: u8,
    /// Law 12.5.3: ministri convinti, e quali hanno già agito in questo turno (12.5.2).
    pub(crate) swayed: [bool; MINISTERS.len()],
    pub(crate) acted: [bool; MINISTERS.len()],
    /// Law 12.2.3: corone tolte dalla partita, per grado.
    pub(crate) lost_crowns: [u8; 3],
    /// Carte mostrate in questo turno, fuori dalla mano fino alla Sera (12.6.1).
    pub(crate) revealed: Vec<CardId>,
    /// Law 12.5.3: ministro di questo turno già convinto: Assemblea e Parlamento sono chiusi.
    pub(crate) sway_done: bool,
}

/// Carte mostrate per convincere un ministro, per seme (gli uccelli per ultimi).
type Shown = [u8; 4];

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum DuchyStep {
    /// Law 12.3.3.
    Corner,
    /// Law 12.4 (automatico).
    Muster,
    /// Law 12.5.1.I e 12.5.2.I: carta da mostrare, radura ed edificio. Il Capomastro usa una carta
    /// qualsiasi per una radura qualsiasi (`any`).
    BuildCard {
        any: bool,
    },
    BuildClearing {
        suit: Suit,
    },
    BuildKind {
        clearing: usize,
    },
    /// Law 12.5.1.V: carta da spendere, tunnel da togliere se sono tutti sulla mappa, radura e
    /// guerrieri che escono dalla Tana.
    DigCard,
    DigRemove {
        suit: Suit,
    },
    DigClearing {
        suit: Suit,
    },
    DigMove {
        clearing: usize,
    },
    /// Law 12.5.2.IV: movimenti o battaglie, poi la seconda battaglia facoltativa.
    Brigadier,
    SecondBattle,
    /// Law 12.5.2.V: carte dello stesso seme, una alla volta; `suit` None finché sono solo uccelli.
    Banker {
        suit: Option<Suit>,
        spent: u8,
    },
    /// Law 12.5.2.VI.
    Mayor,
    /// Law 12.5.3: ministro, poi le carte da mostrare.
    SwayMinister,
    SwayCard {
        minister: Minister,
        left: u8,
        shown: Shown,
    },
    /// Law 12.2.3: quale ministro del grado più alto perdere.
    PriceOfFailure,
}

impl DuchyStep {
    pub(crate) const KINDS: usize = 16;

    pub(crate) fn info(self) -> StepInfo {
        let mut info = StepInfo::default();
        info.kind = match self {
            DuchyStep::Corner => 0,
            DuchyStep::Muster => 1,
            DuchyStep::BuildCard { .. } => 2,
            DuchyStep::BuildClearing { suit } => {
                info.suit = Some(suit);
                3
            }
            DuchyStep::BuildKind { clearing } => {
                info.focus[0] = Some(clearing);
                4
            }
            DuchyStep::DigCard => 5,
            DuchyStep::DigRemove { suit } => {
                info.suit = Some(suit);
                6
            }
            DuchyStep::DigClearing { suit } => {
                info.suit = Some(suit);
                7
            }
            DuchyStep::DigMove { clearing } => {
                info.focus[0] = Some(clearing);
                8
            }
            DuchyStep::Brigadier => 9,
            DuchyStep::SecondBattle => 10,
            DuchyStep::Banker { suit, spent } => {
                info.suit = suit;
                info.left = spent;
                11
            }
            DuchyStep::Mayor => 12,
            DuchyStep::SwayMinister => 13,
            DuchyStep::SwayCard { left, .. } => {
                info.left = left;
                14
            }
            DuchyStep::PriceOfFailure => 15,
        };
        info
    }
}

impl GameState {
    pub(crate) fn duchy(&self, player: usize) -> &DuchyState {
        let FactionState::Duchy(d) = &self.players[player].state else {
            unreachable!("stato del Ducato chiesto per un'altra fazione");
        };
        d
    }

    pub(crate) fn duchy_mut(&mut self, player: usize) -> &mut DuchyState {
        let FactionState::Duchy(d) = &mut self.players[player].state else {
            unreachable!("stato del Ducato chiesto per un'altra fazione");
        };
        d
    }

    fn push_duchy(&mut self, player: usize, step: DuchyStep) {
        self.stack.push(Step::Duchy { player, step });
    }

    pub(crate) fn has_tunnel(&self, clearing: usize) -> bool {
        self.board[clearing]
            .tokens
            .iter()
            .any(|t| t.kind == TokenKind::Tunnel)
    }

    /// Law 12.2.2: radure adiacenti alla Tana.
    pub(crate) fn tunnel_clearings(&self) -> Vec<usize> {
        (0..self.board.len())
            .filter(|&c| self.has_tunnel(c))
            .collect()
    }

    /// Law 12.4: uno, più uno per ogni icona scoperta.
    fn muster_size(&self, player: usize) -> usize {
        let citadels = self.buildings_on_map(player, BuildingKind::Citadel);
        1 + CITADEL_WARRIORS
            .iter()
            .take(citadels)
            .map(|&w| usize::from(w))
            .sum::<usize>()
    }

    /// La domanda del passo in cima alla pila, o None se il passo è automatico (e già eseguito).
    pub(crate) fn duchy_question(&mut self, player: usize, step: DuchyStep) -> Option<Question> {
        Some(match step {
            DuchyStep::Corner => Question::Clearing(self.corner_options(player)),
            DuchyStep::Muster => {
                self.stack.pop();
                let n = self.muster_size(player).min(self.warrior_supply(player));
                self.duchy_mut(player).burrow += n as u8;
                return None;
            }
            DuchyStep::BuildCard { any } => Question::Card {
                cards: self.reveal_to_build(player, any),
                optional: false,
            },
            DuchyStep::BuildClearing { suit } => {
                Question::Clearing(self.duchy_build_clearings(player, suit))
            }
            DuchyStep::BuildKind { .. } => Question::Piece(self.spare_buildings(player)),
            DuchyStep::DigCard => Question::Card {
                cards: self.dig_cards(player),
                optional: false,
            },
            DuchyStep::DigRemove { suit } => {
                let clearings = self.tunnel_clearings();
                Question::Clearing(
                    clearings
                        .into_iter()
                        .filter(|&t| {
                            // tolto quel tunnel resta una radura in cui scavare
                            self.dig_sites(player, suit)
                                .into_iter()
                                .any(|c| c == t || !self.has_tunnel(c))
                        })
                        .collect(),
                )
            }
            DuchyStep::DigClearing { suit } => {
                let mut clearings = self.dig_sites(player, suit);
                clearings.retain(|&c| !self.has_tunnel(c));
                Question::Clearing(clearings)
            }
            DuchyStep::DigMove { .. } => {
                let burrow = self.duchy(player).burrow;
                if burrow == 0 {
                    // Law 1.5.4: si muove quel che si può
                    self.stack.pop();
                    return None;
                }
                Question::Number {
                    min: 1,
                    max: u32::from(burrow.min(DIG_MOVE)),
                }
            }
            DuchyStep::Brigadier => {
                let mut buttons = Vec::new();
                if self.can_move(player) {
                    buttons.push(Button::Move);
                }
                if self.can_battle(player) {
                    buttons.push(Button::Battle);
                }
                Question::Buttons(buttons)
            }
            DuchyStep::SecondBattle => Question::OptionalClearing(self.battle_clearings(player)),
            DuchyStep::Banker { suit, spent } => Question::Card {
                cards: self.deposits(player, suit),
                optional: spent > 0,
            },
            DuchyStep::Mayor => Question::Buttons(self.mayor_options(player)),
            DuchyStep::SwayMinister => {
                let options = self.swayable(player);
                Question::Buttons(options.into_iter().map(Minister::button).collect())
            }
            DuchyStep::SwayCard { left, shown, .. } => Question::Card {
                cards: self.sway_cards(player, shown, left),
                optional: false,
            },
            DuchyStep::PriceOfFailure => {
                let ministers = self.highest_ministers(player);
                if ministers.is_empty() {
                    self.stack.pop();
                    self.stack.push(Step::DiscardRandom { player });
                    return None;
                }
                Question::Buttons(ministers.into_iter().map(Minister::button).collect())
            }
        })
    }

    pub(crate) fn duchy_apply(&mut self, player: usize, step: DuchyStep, action: Action) {
        match (step, action) {
            (DuchyStep::Corner, Action::Clearing(c)) => self.surface(player, c),
            (DuchyStep::BuildCard { any }, Action::Card(card)) => {
                self.show_card(player, card);
                let suit = if any { Suit::Bird } else { self.suit_of(card) };
                self.push_duchy(player, DuchyStep::BuildClearing { suit });
            }
            (DuchyStep::BuildClearing { .. }, Action::Clearing(clearing)) => {
                self.push_duchy(player, DuchyStep::BuildKind { clearing });
            }
            (DuchyStep::BuildKind { clearing }, Action::Piece(Piece::Building(kind))) => {
                self.place_building(player, kind, clearing);
            }
            (DuchyStep::DigCard, Action::Card(card)) => {
                let suit = self.suit_of(card);
                self.play_card(player, card);
                self.push_duchy(player, DuchyStep::DigClearing { suit });
                if self.tunnel_clearings().len() == TUNNELS {
                    self.push_duchy(player, DuchyStep::DigRemove { suit });
                }
            }
            (DuchyStep::DigRemove { .. }, Action::Clearing(c)) => {
                // Law 12.2.4: toglie un proprio segnalino, senza punti né reazioni
                self.board[c].tokens.retain(|t| t.kind != TokenKind::Tunnel);
            }
            (DuchyStep::DigClearing { .. }, Action::Clearing(clearing)) => {
                self.place_tunnel(player, clearing);
                self.push_duchy(player, DuchyStep::DigMove { clearing });
            }
            (DuchyStep::DigMove { clearing }, Action::Number(n)) => {
                self.move_warriors(player, BURROW, clearing, n as u8);
            }
            (DuchyStep::Brigadier, Action::Button(i)) => {
                let battle = i == 1 || !self.can_move(player);
                if battle {
                    self.push_duchy(player, DuchyStep::SecondBattle);
                    self.stack.push(Step::BattleClearing { attacker: player });
                } else {
                    self.stack.extend([
                        Step::MoveOrigin {
                            player,
                            optional: true,
                        },
                        Step::MoveOrigin {
                            player,
                            optional: false,
                        },
                    ]);
                }
            }
            (DuchyStep::SecondBattle, Action::Clearing(clearing)) => {
                self.stack.push(Step::BattleDefender {
                    attacker: player,
                    clearing,
                });
            }
            (DuchyStep::SecondBattle | DuchyStep::Banker { .. }, Action::Pass) => {}
            (DuchyStep::Banker { suit, spent }, Action::Card(card)) => {
                let suit = match self.suit_of(card) {
                    Suit::Bird => suit,
                    suit => Some(suit),
                };
                self.play_card(player, card);
                self.score(player, 1);
                let spent = spent + 1;
                self.push_duchy(player, DuchyStep::Banker { suit, spent });
            }
            (DuchyStep::Mayor, Action::Button(i)) => {
                if let Some(minister) = Minister::from_button(self.mayor_options(player)[i]) {
                    self.minister_acts(player, minister);
                }
            }
            (DuchyStep::SwayMinister, Action::Button(i)) => {
                let minister = self.swayable(player)[i];
                let left = SWAY_CARDS[minister.rank()];
                self.push_duchy(
                    player,
                    DuchyStep::SwayCard {
                        minister,
                        left,
                        shown: [0; 4],
                    },
                );
            }
            (
                DuchyStep::SwayCard {
                    minister,
                    left,
                    mut shown,
                },
                Action::Card(card),
            ) => {
                shown[self.suit_of(card) as usize] += 1;
                self.show_card(player, card);
                let left = left - 1;
                if left > 0 {
                    self.push_duchy(
                        player,
                        DuchyStep::SwayCard {
                            minister,
                            left,
                            shown,
                        },
                    );
                } else {
                    // Law 12.5.3.III
                    self.duchy_mut(player).swayed[minister as usize] = true;
                    self.score(player, SWAY_VP[minister.rank()]);
                }
            }
            (DuchyStep::PriceOfFailure, Action::Button(i)) => {
                let minister = self.highest_ministers(player)[i];
                let d = self.duchy_mut(player);
                d.swayed[minister as usize] = false;
                d.lost_crowns[minister.rank()] += 1;
                self.stack.push(Step::DiscardRandom { player });
            }
            _ => unreachable!("risposta {action:?} al passo {step:?} del Ducato"),
        }
    }

    /// Law 12.3.3: due guerrieri e un tunnel nell'angolo, due guerrieri in ogni adiacente.
    fn surface(&mut self, player: usize, corner: usize) {
        self.players[player].corner = Some(corner);
        self.place_tunnel(player, corner);
        self.board[corner].warriors[player] += STARTING_WARRIORS;
        for c in self.map.adjacent[corner].clone() {
            if self.can_place(player, c) {
                self.board[c].warriors[player] += STARTING_WARRIORS;
            }
        }
    }

    fn place_tunnel(&mut self, player: usize, clearing: usize) {
        self.board[clearing].tokens.push(Token {
            owner: player,
            kind: TokenKind::Tunnel,
        });
    }

    /// Mostra una carta della mano: resta nell'area di gioco fino alla Sera.
    fn show_card(&mut self, player: usize, card: CardId) {
        self.players[player].hand.retain(|&c| c != card);
        self.duchy_mut(player).revealed.push(card);
    }

    /// Edifici ancora sulla plancia.
    fn spare_buildings(&self, player: usize) -> Vec<Piece> {
        [BuildingKind::Citadel, BuildingKind::Market]
            .into_iter()
            .filter(|&k| self.buildings_on_map(player, k) < BUILDINGS)
            .map(Piece::Building)
            .collect()
    }

    /// Law 12.5.1.I: radure governate del seme (uccello: qualsiasi) con uno spazio libero.
    fn duchy_build_clearings(&self, player: usize, suit: Suit) -> Vec<usize> {
        if self.spare_buildings(player).is_empty() {
            return Vec::new();
        }
        (0..self.board.len())
            .filter(|&c| suit == Suit::Bird || self.map.clearings[c].suit == Some(suit))
            .filter(|&c| self.ruler(c) == Some(player))
            .filter(|&c| self.free_slots(c) > 0 && self.can_place(player, c))
            .collect()
    }

    /// Carte da mostrare per costruire; `any`: Law 12.5.2.I.
    fn reveal_to_build(&self, player: usize, any: bool) -> Vec<CardId> {
        let possible = |suit: Suit| !self.duchy_build_clearings(player, suit).is_empty();
        self.hand_cards(player, |s| possible(if any { Suit::Bird } else { s }))
    }

    /// Carte della mano di un seme accettato.
    fn hand_cards(&self, player: usize, accepted: impl Fn(Suit) -> bool) -> Vec<CardId> {
        self.players[player]
            .hand
            .iter()
            .copied()
            .filter(|&c| accepted(self.suit_of(c)))
            .collect()
    }

    /// Law 12.5.1.V: radure del seme in cui si può piazzare un tunnel, contando quelle che un
    /// tunnel ce l'hanno già.
    fn dig_sites(&self, player: usize, suit: Suit) -> Vec<usize> {
        (0..self.board.len())
            .filter(|&c| suit == Suit::Bird || self.map.clearings[c].suit == Some(suit))
            .filter(|&c| self.can_place(player, c))
            .collect()
    }

    /// Law 12.2.4: con tutti e tre i tunnel sulla mappa se ne toglie prima uno, anche quello
    /// della radura in cui si scava.
    fn dig_cards(&self, player: usize) -> Vec<CardId> {
        let spare = self.tunnel_clearings().len() < TUNNELS;
        self.hand_cards(player, |suit| {
            self.dig_sites(player, suit)
                .into_iter()
                .any(|c| !spare || !self.has_tunnel(c))
        })
    }

    /// Law 12.5.2.V: carte da spendere, dello stesso seme (uccelli jolly, 2.1.1).
    fn deposits(&self, player: usize, suit: Option<Suit>) -> Vec<CardId> {
        self.hand_cards(player, |s| {
            suit.is_none() || s == Suit::Bird || Some(s) == suit
        })
    }

    /// Law 12.5.2: il ministro può fare qualcosa adesso?
    fn minister_can_act(&self, player: usize, minister: Minister) -> bool {
        match minister {
            Minister::Foremole => !self.reveal_to_build(player, true).is_empty(),
            Minister::Captain => self.can_battle(player),
            Minister::Marshal => self.can_move(player),
            Minister::Brigadier => self.can_move(player) || self.can_battle(player),
            Minister::Banker => !self.players[player].hand.is_empty(),
            Minister::Mayor => !self.mayor_options(player).is_empty(),
            Minister::DuchessOfMud => self.tunnel_clearings().len() == TUNNELS,
            Minister::BaronOfDirt => self.buildings_on_map(player, BuildingKind::Market) > 0,
            Minister::EarlOfStone => self.buildings_on_map(player, BuildingKind::Citadel) > 0,
        }
    }

    /// Law 12.5.2.VI: scudieri e nobili convinti, anche se hanno già agito. Il Sindaco che copia
    /// sé stesso non fa nulla.
    fn mayor_options(&self, player: usize) -> Vec<Button> {
        MINISTERS[..5]
            .iter()
            .filter(|&&m| self.duchy(player).swayed[m as usize])
            .filter(|&&m| self.minister_can_act(player, m))
            .map(|m| m.button())
            .collect()
    }

    fn minister_acts(&mut self, player: usize, minister: Minister) {
        let step = match minister {
            Minister::Foremole => DuchyStep::BuildCard { any: true },
            Minister::Captain => {
                self.stack.push(Step::BattleClearing { attacker: player });
                return;
            }
            Minister::Marshal => {
                self.stack.push(Step::MoveOrigin {
                    player,
                    optional: false,
                });
                return;
            }
            Minister::Brigadier => DuchyStep::Brigadier,
            Minister::Banker => DuchyStep::Banker {
                suit: None,
                spent: 0,
            },
            Minister::Mayor => DuchyStep::Mayor,
            Minister::DuchessOfMud => {
                self.score(player, DUCHESS_VP);
                return;
            }
            Minister::BaronOfDirt | Minister::EarlOfStone => {
                let kind = match minister {
                    Minister::BaronOfDirt => BuildingKind::Market,
                    _ => BuildingKind::Citadel,
                };
                let vp = self.buildings_on_map(player, kind) as u32;
                self.score(player, vp);
                return;
            }
        };
        self.push_duchy(player, step);
    }

    /// Law 12.5.3.II: radure con pezzi del Ducato, per seme.
    fn footholds(&self, player: usize) -> [u8; 3] {
        SUITS.map(|s| {
            (0..self.board.len())
                .filter(|&c| self.map.clearings[c].suit == Some(s) && self.has_pieces(player, c))
                .count() as u8
        })
    }

    /// Quante altre carte si possono mostrare dalle carte `hand` (per seme) dopo `shown`: ognuna
    /// ha bisogno di una radura diversa del suo seme, gli uccelli di una qualsiasi.
    fn more_to_show(footholds: [u8; 3], shown: Shown, hand: Shown) -> u8 {
        let free: u8 = footholds.iter().sum::<u8>() - shown.iter().sum::<u8>();
        let matching: u8 = (0..3).map(|s| hand[s].min(footholds[s] - shown[s])).sum();
        free.min(matching + hand[3])
    }

    fn hand_suits(&self, player: usize) -> Shown {
        let mut suits = [0; 4];
        for &c in &self.players[player].hand {
            suits[self.suit_of(c) as usize] += 1;
        }
        suits
    }

    /// Law 12.5.3.I–II: ministri non convinti con una corona e abbastanza carte da mostrare.
    fn swayable(&self, player: usize) -> Vec<Minister> {
        let d = self.duchy(player);
        let show = Self::more_to_show(self.footholds(player), [0; 4], self.hand_suits(player));
        MINISTERS
            .into_iter()
            .filter(|&m| !d.swayed[m as usize])
            .filter(|&m| self.crowns(player, m.rank()) > 0 && show >= SWAY_CARDS[m.rank()])
            .collect()
    }

    /// Corone di quel grado ancora sulla plancia.
    fn crowns(&self, player: usize, rank: usize) -> u8 {
        let d = self.duchy(player);
        let on_ministers = MINISTERS
            .iter()
            .filter(|m| m.rank() == rank && d.swayed[**m as usize])
            .count() as u8;
        CROWNS - on_ministers - d.lost_crowns[rank]
    }

    /// Carte che si possono mostrare adesso senza restare poi senza le `left - 1` che mancano.
    fn sway_cards(&self, player: usize, shown: Shown, left: u8) -> Vec<CardId> {
        let footholds = self.footholds(player);
        let hand = self.hand_suits(player);
        self.hand_cards(player, |suit| {
            let s = suit as usize;
            let (mut shown, mut hand) = (shown, hand);
            shown[s] += 1;
            hand[s] -= 1;
            (s == 3 || shown[s] <= footholds[s])
                && Self::more_to_show(footholds, shown, hand) >= left - 1
        })
    }

    /// Law 12.5: Assemblea (le azioni del turno), Parlamento, poi un ministro da convincere. Chi
    /// passa alla fase dopo chiude quella prima.
    pub(crate) fn duchy_daylight_buttons(&self, player: usize) -> Vec<Button> {
        let mut buttons = Vec::new();
        if self.turn_state.actions > 0 {
            for (button, possible) in [
                (
                    Button::Build,
                    !self.reveal_to_build(player, false).is_empty(),
                ),
                (Button::Recruit, self.warrior_supply(player) > 0),
                (Button::Move, self.can_move(player)),
                (Button::Battle, self.can_battle(player)),
                (Button::Dig, !self.dig_cards(player).is_empty()),
            ] {
                if possible {
                    buttons.push(button);
                }
            }
        }
        let d = self.duchy(player);
        if !d.sway_done {
            buttons.extend(
                MINISTERS
                    .into_iter()
                    .filter(|&m| d.swayed[m as usize] && !d.acted[m as usize])
                    .filter(|&m| self.minister_can_act(player, m))
                    .map(Minister::button),
            );
            if !self.swayable(player).is_empty() {
                buttons.push(Button::Sway);
            }
        }
        buttons
    }

    pub(crate) fn duchy_daylight(&mut self, player: usize, button: Button) -> bool {
        if let Some(minister) = Minister::from_button(button) {
            self.turn_state.actions = 0;
            self.duchy_mut(player).acted[minister as usize] = true;
            self.minister_acts(player, minister);
            return true;
        }
        if button == Button::Sway {
            self.turn_state.actions = 0;
            self.duchy_mut(player).sway_done = true;
            self.push_duchy(player, DuchyStep::SwayMinister);
            return true;
        }
        let step = match button {
            Button::Build => Step::Duchy {
                player,
                step: DuchyStep::BuildCard { any: false },
            },
            Button::Recruit => {
                self.turn_state.actions -= 1;
                self.duchy_mut(player).burrow += 1;
                return true;
            }
            Button::Move => Step::MoveOrigin {
                player,
                optional: false,
            },
            Button::Battle => Step::BattleClearing { attacker: player },
            Button::Dig => Step::Duchy {
                player,
                step: DuchyStep::DigCard,
            },
            _ => return false,
        };
        self.turn_state.actions -= 1;
        self.stack.push(step);
        true
    }

    /// Law 12.6: scarta gli uccelli mostrati e riprende le altre carte (le hanno viste tutti), poi
    /// crafting, pesca e scarto fino a cinque.
    pub(crate) fn duchy_evening(&mut self, player: usize) {
        let d = self.duchy_mut(player);
        d.acted = Default::default();
        d.sway_done = false;
        let revealed = std::mem::take(&mut d.revealed);
        let (birds, kept): (Vec<CardId>, Vec<CardId>) = revealed
            .into_iter()
            .partition(|&c| self.suit_of(c) == Suit::Bird);
        for bird in birds {
            self.discard_card(bird);
        }
        self.players[player].hand.extend(&kept);
        self.reveal(player, &kept, u8::MAX);
        // Law 12.6.3: una carta in più per ogni mercato sulla mappa
        let n = 1 + self.buildings_on_map(player, BuildingKind::Market) as u8;
        self.stack.extend([
            Step::DiscardDown { player },
            Step::Draw { player, n },
            Step::Craft {
                player,
                first: false,
            },
        ]);
    }

    /// Law 12.2.3: "whenever any number of Duchy buildings are removed": una volta per rimozione,
    /// quando tutti i pezzi sono stati tolti (1.5.4), cioè alla fine del Favore, della folla delle
    /// Centurie (14.4.1) o della battaglia.
    pub(crate) fn duchy_piece_removed(&mut self, player: usize, piece: Piece) {
        let pending = |s: &Step| {
            matches!(
                s,
                Step::Duchy {
                    step: DuchyStep::PriceOfFailure,
                    ..
                }
            )
        };
        if matches!(piece, Piece::Token(_)) || self.stack.iter().any(pending) {
            return;
        }
        let removing = |s: &Step| {
            matches!(
                s,
                Step::Favor { .. }
                    | Step::Hundreds {
                        step: HundredsStep::Raze { .. },
                        ..
                    }
            )
        };
        let under = self
            .stack
            .iter()
            .position(removing)
            .unwrap_or(self.stack.len());
        self.stack.insert(
            under,
            Step::Duchy {
                player,
                step: DuchyStep::PriceOfFailure,
            },
        );
    }

    /// Law 12.2.3: ministri convinti del grado più alto.
    fn highest_ministers(&self, player: usize) -> Vec<Minister> {
        let d = self.duchy(player);
        let swayed = |m: &Minister| d.swayed[*m as usize];
        let top = MINISTERS
            .into_iter()
            .filter(swayed)
            .map(Minister::rank)
            .max();
        MINISTERS
            .into_iter()
            .filter(|m| swayed(m) && Some(m.rank()) == top)
            .collect()
    }

    /// Voci globali del Ducato: tutto pubblico.
    pub(crate) fn duchy_feature_names(cards: &[String]) -> Vec<String> {
        let mut names = vec!["duchy:burrow".to_string()];
        for prefix in ["swayed", "acted"] {
            names.extend(MINISTERS.map(|m| format!("duchy:{prefix}:{m:?}")));
        }
        names.extend(["squire", "noble", "lord"].map(|r| format!("duchy:crowns:{r}")));
        names.push("duchy:sway_done".to_string());
        names.extend(cards.iter().map(|c| format!("duchy:revealed:{c}")));
        names
    }

    pub(crate) fn duchy_features(kinds: usize) -> usize {
        1 + 2 * MINISTERS.len() + 3 + 1 + kinds
    }

    pub(crate) fn encode_duchy(&self, f: &mut Features) {
        let kinds = self.cards.kinds;
        let Some(player) = self.seat_of(Faction::Duchy) else {
            f.skip(Self::duchy_features(kinds));
            return;
        };
        let d = self.duchy(player);
        f.push(f32::from(d.burrow) / 10.0);
        for flag in d.swayed.into_iter().chain(d.acted) {
            f.flag(flag);
        }
        for rank in 0..3 {
            f.push(f32::from(self.crowns(player, rank)) / 3.0);
        }
        f.flag(d.sway_done);
        f.counts(kinds, d.revealed.iter().map(|&c| self.kind_of(c)));
    }
}

#[cfg(test)]
mod tests {
    use super::{DuchyStep, Minister, MINISTERS};
    use crate::board::{BuildingKind, Piece, Token, TokenKind, BURROW};
    use crate::cards::CardId;
    use crate::factions::Faction;
    use crate::map::Suit;
    use crate::state::{Action, Button, Chance, ChanceOutcome, GameState, Pending, Question, Step};
    use crate::testutil::{bare_table, give, new_game_on, place_buildings};

    // Mappa Autunno: volpe 0, 5, 7, 10; coniglio 1, 3, 8, 11; topo 2, 4, 6, 9; 0 tocca 1, 3, 4
    const DUCHY: usize = 1;

    /// Generic, Ducato, Generic; tocca al Ducato.
    fn duchy() -> GameState {
        bare_table(&[Faction::Generic, Faction::Duchy, Faction::Generic], DUCHY)
    }

    /// Il Giorno del Ducato, con due azioni di Assemblea.
    fn daylight(g: &mut GameState) {
        g.stack = vec![Step::Turn];
        g.turn_state.actions = 2;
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

    fn sway(g: &mut GameState, ministers: &[Minister]) {
        for &m in ministers {
            g.duchy_mut(DUCHY).swayed[m as usize] = true;
        }
    }

    fn cards(g: &mut GameState, kinds: &[&str]) -> Vec<CardId> {
        kinds.iter().map(|k| give(g, DUCHY, k)).collect()
    }

    #[test]
    fn setup_surfaces_in_a_corner() {
        // Law 12.3.3: due guerrieri e un tunnel nell'angolo, due in ogni adiacente
        let mut g = new_game_on("fall", &[Faction::Duchy, Faction::Riverfolk], 2).unwrap();
        let outcome = g.sample_chance().unwrap();
        g.resolve_chance(outcome).unwrap();
        // la Compagnia (G) si prepara prima del Ducato (H)
        for _ in 0..4 {
            g.apply(Action::Clearing(6)).unwrap();
        }
        for _ in 0..3 {
            g.apply(Action::Number(1)).unwrap();
        }
        g.apply(Action::Clearing(0)).unwrap();
        for c in 0..12 {
            let expected = if [0, 1, 3, 4].contains(&c) { 2 } else { 0 };
            assert_eq!(g.board[c].warriors[0], expected, "radura {c}");
        }
        assert_eq!(g.tunnel_clearings(), vec![0]);
        assert_eq!(g.players[0].corner, Some(0));
        // Law 12.3.1 e 12.4: venti guerrieri, uno entra nella Tana all'Alba, dopo i servizi
        press(&mut g, Button::EndServices);
        assert_eq!(g.duchy(0).burrow, 1);
        assert_eq!(g.warrior_supply(0), 20 - 8 - 1);
    }

    #[test]
    fn the_burrow_touches_every_tunnel_and_only_moles_enter() {
        // Law 12.2.2
        let mut g = duchy();
        g.duchy_mut(DUCHY).burrow = 3;
        g.place_tunnel(DUCHY, 0);
        g.place_tunnel(DUCHY, 7);
        // il Ducato governa sempre la Tana, quindi ne esce anche verso radure altrui
        g.board[0].warriors = [5, 1, 0, 0, 0];
        assert_eq!(g.move_destinations(DUCHY, BURROW), vec![0, 7]);
        assert_eq!(g.move_destinations(DUCHY, 0), vec![BURROW]);
        assert_eq!(g.move_destinations(0, 0), vec![1, 3, 4]);
        assert_eq!(g.move_origins(DUCHY), vec![0, BURROW]);
        g.stack = vec![Step::Turn, Step::Daylight];
        g.start(Step::MoveOrigin {
            player: DUCHY,
            optional: false,
        });
        g.apply(Action::Clearing(BURROW)).unwrap();
        g.apply(Action::Clearing(7)).unwrap();
        assert_eq!(g.legal_actions().len(), 3);
        g.apply(Action::Number(2)).unwrap();
        assert_eq!((g.duchy(DUCHY).burrow, g.board[7].warriors[DUCHY]), (1, 2));
        // e ci rientra
        g.start(Step::MoveDestination {
            player: DUCHY,
            from: 7,
        });
        g.apply(Action::Clearing(BURROW)).unwrap();
        g.apply(Action::Number(1)).unwrap();
        assert_eq!((g.duchy(DUCHY).burrow, g.board[7].warriors[DUCHY]), (2, 1));
    }

    #[test]
    fn citadels_add_warriors_and_markets_add_cards() {
        // Law 12.4, 12.6.3: icone scoperte sulla plancia
        for (built, warriors) in [(0, 1), (1, 2), (2, 4), (3, 6)] {
            let mut g = duchy();
            place_buildings(&mut g, 5, DUCHY, BuildingKind::Citadel, built);
            g.stack = vec![Step::Turn];
            g.refresh();
            assert_eq!(g.duchy(DUCHY).burrow, warriors, "{built} cittadelle");
            let mut g = duchy();
            place_buildings(&mut g, 5, DUCHY, BuildingKind::Market, built);
            g.stack.push(Step::Daylight);
            g.start(Step::Evening);
            let drawn = g.hand(DUCHY).len();
            assert_eq!(drawn, 1 + built, "{built} mercati");
        }
        // riserva quasi vuota: solo quel che c'è
        let mut g = duchy();
        g.board[5].warriors[DUCHY] = 20;
        g.stack = vec![Step::Turn];
        g.refresh();
        assert_eq!(g.duchy(DUCHY).burrow, 0);
    }

    #[test]
    fn assembly_builds_by_revealing_a_matching_card() {
        // Law 12.5.1.I; 2.1.1: gli uccelli valgono per ogni seme
        let mut g = duchy();
        g.board[0].warriors[DUCHY] = 1; // volpe, uno spazio
        g.board[1].warriors[DUCHY] = 1; // coniglio, due spazi
        let hand = cards(&mut g, &["fox_anvil", "mouse_sword", "bird_armorers"]);
        daylight(&mut g);
        assert_eq!(
            buttons(&g),
            vec![
                Button::EndDaylight,
                Button::Build,
                Button::Recruit,
                Button::Move,
                Button::Dig,
                Button::Sway
            ]
        );
        press(&mut g, Button::Build);
        assert_eq!(
            g.legal_actions(),
            vec![Action::Card(hand[0]), Action::Card(hand[2])]
        );
        g.apply(Action::Card(hand[2])).unwrap();
        assert_eq!(
            g.legal_actions(),
            vec![Action::Clearing(0), Action::Clearing(1)]
        );
        g.apply(Action::Clearing(1)).unwrap();
        g.apply(Action::Piece(Piece::Building(BuildingKind::Market)))
            .unwrap();
        assert_eq!(g.board[1].buildings[0].kind, BuildingKind::Market);
        assert_eq!(g.duchy(DUCHY).revealed, vec![hand[2]]);
        // Law 12.5.1.II: Reclutamento nella Tana; poi le due azioni sono finite
        press(&mut g, Button::Recruit);
        assert_eq!(g.duchy(DUCHY).burrow, 1);
        assert!(!buttons(&g).contains(&Button::Recruit));
    }

    #[test]
    fn dig_spends_a_card_and_brings_warriors_up() {
        // Law 12.5.1.V
        let mut g = duchy();
        g.duchy_mut(DUCHY).burrow = 6;
        g.place_tunnel(DUCHY, 0);
        let anvil = cards(&mut g, &["fox_anvil"])[0];
        daylight(&mut g);
        press(&mut g, Button::Dig);
        // radure volpe senza tunnel
        assert_eq!(g.legal_actions(), [5, 7, 10].map(Action::Clearing).to_vec());
        g.apply(Action::Clearing(5)).unwrap();
        assert_eq!(
            g.legal_actions(),
            (1..=4).map(Action::Number).collect::<Vec<_>>()
        );
        g.apply(Action::Number(4)).unwrap();
        assert_eq!((g.duchy(DUCHY).burrow, g.board[5].warriors[DUCHY]), (2, 4));
        assert_eq!(g.tunnel_clearings(), vec![0, 5]);
        assert_eq!(g.discard(), &[anvil]);
    }

    #[test]
    fn digging_with_three_tunnels_removes_one_first() {
        // Law 12.2.4: "may first remove any tunnel"; con la Tana vuota si scava lo stesso (1.5.4)
        let mut g = duchy();
        for c in [0, 1, 5] {
            g.place_tunnel(DUCHY, c);
        }
        cards(&mut g, &["fox_anvil"]);
        daylight(&mut g);
        press(&mut g, Button::Dig);
        g.apply(Action::Clearing(5)).unwrap();
        // si può scavare di nuovo dove si è appena tolto
        assert_eq!(g.legal_actions(), [5, 7, 10].map(Action::Clearing).to_vec());
        g.apply(Action::Clearing(10)).unwrap();
        assert_eq!(g.tunnel_clearings(), vec![0, 1, 10]);
        assert_eq!(buttons(&g)[0], Button::EndDaylight);
        // tunnel in tutte le radure del seme disponibili: va tolto uno di quelli
        let mut g = duchy();
        for c in [0, 5, 7, 10] {
            g.board[c].scorched = c == 10;
        }
        for c in [0, 5, 7] {
            g.place_tunnel(DUCHY, c);
        }
        cards(&mut g, &["fox_anvil"]);
        assert_eq!(g.dig_cards(DUCHY).len(), 1);
        daylight(&mut g);
        press(&mut g, Button::Dig);
        g.apply(Action::Clearing(7)).unwrap();
        // resta solo la 7: non si chiede
        assert_eq!(g.tunnel_clearings(), vec![0, 5, 7]);
    }

    #[test]
    fn parliament_lets_each_minister_act_once() {
        // Law 12.5.2: finita l'Assemblea, un'azione per ministro convinto
        let mut g = duchy();
        g.board[0].warriors = [1, 3, 0, 0, 0];
        sway(&mut g, &[Minister::Captain, Minister::Marshal]);
        daylight(&mut g);
        assert_eq!(
            buttons(&g),
            vec![
                Button::EndDaylight,
                Button::Recruit,
                Button::Move,
                Button::Battle,
                Button::Captain,
                Button::Marshal
            ]
        );
        press(&mut g, Button::Captain);
        g.apply(Action::Clearing(0)).unwrap();
        g.apply(Action::Player(0)).unwrap();
        g.resolve_chance(ChanceOutcome::Dice([0, 0])).unwrap();
        assert_eq!(buttons(&g), vec![Button::EndDaylight, Button::Marshal]);
        press(&mut g, Button::Marshal);
        g.apply(Action::Clearing(0)).unwrap();
        g.apply(Action::Clearing(1)).unwrap();
        g.apply(Action::Number(1)).unwrap();
        assert_eq!(buttons(&g), vec![Button::EndDaylight]);
    }

    #[test]
    fn the_foremole_builds_anywhere_with_any_card() {
        // Law 12.5.2.I
        let mut g = duchy();
        g.board[1].warriors[DUCHY] = 1; // coniglio
        sway(&mut g, &[Minister::Foremole]);
        cards(&mut g, &["fox_anvil"]);
        daylight(&mut g);
        assert!(!buttons(&g).contains(&Button::Build));
        press(&mut g, Button::Foremole);
        // una carta e una radura sola: si sceglie solo l'edificio
        g.apply(Action::Piece(Piece::Building(BuildingKind::Citadel)))
            .unwrap();
        assert_eq!(g.board[1].buildings[0].kind, BuildingKind::Citadel);
    }

    #[test]
    fn the_brigadier_moves_twice_or_battles_twice() {
        // Law 12.5.2.IV
        let start = || {
            let mut g = duchy();
            g.board[0].warriors = [2, 5, 0, 0, 0];
            sway(&mut g, &[Minister::Brigadier]);
            daylight(&mut g);
            press(&mut g, Button::Brigadier);
            assert_eq!(buttons(&g), vec![Button::Move, Button::Battle]);
            g
        };
        let mut g = start();
        press(&mut g, Button::Move);
        for to in [1, 2] {
            g.apply(Action::Clearing(to - 1)).unwrap();
            g.apply(Action::Clearing(to)).unwrap();
            g.apply(Action::Number(1)).unwrap();
        }
        assert_eq!(g.board[2].warriors[DUCHY], 1);
        let mut g = start();
        press(&mut g, Button::Battle);
        g.apply(Action::Clearing(0)).unwrap();
        g.apply(Action::Player(0)).unwrap();
        g.resolve_chance(ChanceOutcome::Dice([1, 0])).unwrap();
        assert_eq!(g.legal_actions(), vec![Action::Clearing(0), Action::Pass]);
        g.apply(Action::Clearing(0)).unwrap();
        g.apply(Action::Player(0)).unwrap();
        assert_eq!(g.pending(), &Pending::Chance(Chance::BattleDice));
    }

    #[test]
    fn the_banker_scores_cards_of_one_suit() {
        // Law 12.5.2.V: uccelli jolly
        let mut g = duchy();
        sway(&mut g, &[Minister::Banker]);
        let hand = cards(
            &mut g,
            &[
                "bird_armorers",
                "fox_anvil",
                "mouse_sword",
                "fox_foxfolksteel",
            ],
        );
        daylight(&mut g);
        press(&mut g, Button::Banker);
        // almeno una carta
        assert!(!g.legal_actions().contains(&Action::Pass));
        g.apply(Action::Card(hand[0])).unwrap();
        g.apply(Action::Card(hand[1])).unwrap();
        // scelta la volpe, il topo non vale più
        assert_eq!(g.legal_actions(), vec![Action::Card(hand[3]), Action::Pass]);
        g.apply(Action::Card(hand[3])).unwrap();
        assert_eq!((g.vp(DUCHY), g.hand(DUCHY)), (3, &hand[2..3]));
        assert_eq!(buttons(&g), vec![Button::EndDaylight]);
    }

    #[test]
    fn the_mayor_copies_squires_and_nobles() {
        // Law 12.5.2.VI: anche chi ha già agito, mai un signore
        let mut g = duchy();
        g.place_tunnel(DUCHY, 0);
        g.place_tunnel(DUCHY, 1);
        g.place_tunnel(DUCHY, 2);
        sway(&mut g, &[Minister::Mayor, Minister::DuchessOfMud]);
        daylight(&mut g);
        // solo una duchessa da copiare: il Sindaco non può fare nulla
        assert!(!buttons(&g).contains(&Button::Mayor));
        press(&mut g, Button::DuchessOfMud);
        assert_eq!(g.vp(DUCHY), 2);
        sway(&mut g, &[Minister::Banker, Minister::Foremole]);
        g.duchy_mut(DUCHY).acted[Minister::Banker as usize] = true;
        cards(&mut g, &["fox_anvil"]);
        g.refresh();
        press(&mut g, Button::Mayor);
        // il Capomastro non ha radure: resta il Banchiere, senza chiedere
        assert_eq!(g.vp(DUCHY), 3);
    }

    #[test]
    fn lords_score_what_is_on_the_map() {
        // Law 12.5.2.VII–IX
        let mut g = duchy();
        place_buildings(&mut g, 0, DUCHY, BuildingKind::Citadel, 2);
        place_buildings(&mut g, 1, DUCHY, BuildingKind::Market, 3);
        g.place_tunnel(DUCHY, 0);
        g.place_tunnel(DUCHY, 1);
        sway(
            &mut g,
            &[
                Minister::DuchessOfMud,
                Minister::BaronOfDirt,
                Minister::EarlOfStone,
            ],
        );
        daylight(&mut g);
        // con due tunnel la Duchessa non segna
        assert!(!buttons(&g).contains(&Button::DuchessOfMud));
        press(&mut g, Button::BaronOfDirt);
        assert_eq!(g.vp(DUCHY), 3);
        press(&mut g, Button::EarlOfStone);
        assert_eq!(g.vp(DUCHY), 5);
    }

    #[test]
    fn swaying_reveals_one_card_per_foothold() {
        // Law 12.5.3: pezzi in due radure volpe e una topo; la Tana non ha seme
        let mut g = duchy();
        g.duchy_mut(DUCHY).burrow = 2;
        g.board[0].warriors[DUCHY] = 1;
        g.place_tunnel(DUCHY, 5);
        g.board[2].warriors[DUCHY] = 1;
        let hand = cards(
            &mut g,
            &[
                "mouse_sword",
                "mouse_crossbow",
                "fox_anvil",
                "bunny_cobbler",
                "bird_armorers",
            ],
        );
        // un topo solo, una volpe, un uccello: tre carte, quindi scudieri e nobili
        assert_eq!(g.swayable(DUCHY), MINISTERS[..6]);
        daylight(&mut g);
        press(&mut g, Button::Sway);
        press(&mut g, Button::Banker);
        // il coniglio non ha radure
        assert_eq!(
            g.legal_actions(),
            [hand[0], hand[1], hand[2], hand[4]]
                .map(Action::Card)
                .to_vec()
        );
        g.apply(Action::Card(hand[1])).unwrap();
        // un secondo topo non si può più mostrare: restano la volpe e l'uccello, tutti e due
        assert_eq!(
            g.legal_actions(),
            [hand[2], hand[4]].map(Action::Card).to_vec()
        );
        g.apply(Action::Card(hand[4])).unwrap();
        assert!(g.duchy(DUCHY).swayed[Minister::Banker as usize]);
        assert_eq!(g.vp(DUCHY), 2);
        assert_eq!(g.crowns(DUCHY, 1), 2);
        // Law 12.5.3: uno solo per turno, e il Parlamento è finito
        assert_eq!(buttons(&g), vec![Button::EndDaylight]);
        assert_eq!(g.hand(DUCHY), &[hand[0], hand[3]]);
    }

    #[test]
    fn swaying_needs_a_crown_of_the_rank() {
        // Law 12.5.3.I
        let mut g = duchy();
        for c in [0, 5] {
            g.board[c].warriors[DUCHY] = 1;
        }
        cards(&mut g, &["fox_anvil", "fox_foxfolksteel"]);
        sway(&mut g, &[Minister::Captain]);
        assert_eq!(
            g.swayable(DUCHY),
            vec![Minister::Foremole, Minister::Marshal]
        );
        g.duchy_mut(DUCHY).lost_crowns[0] = 2;
        assert!(g.swayable(DUCHY).is_empty());
    }

    #[test]
    fn the_price_of_failure_is_paid_once_per_battle() {
        // Law 12.2.3: due edifici tolti insieme, un solo ministro del grado più alto
        let mut g = duchy();
        g.stack.push(Step::Daylight);
        place_buildings(&mut g, 5, DUCHY, BuildingKind::Citadel, 1);
        place_buildings(&mut g, 5, DUCHY, BuildingKind::Market, 1);
        g.board[5].warriors[0] = 3;
        sway(
            &mut g,
            &[Minister::Captain, Minister::Banker, Minister::Mayor],
        );
        let card = cards(&mut g, &["fox_anvil", "mouse_sword"])[1];
        g.current = 0;
        g.begin_battle(0, DUCHY, 5, None);
        g.refresh();
        g.resolve_chance(ChanceOutcome::Dice([2, 0])).unwrap();
        // due nobili: sceglie il Ducato
        assert_eq!(buttons(&g), vec![Button::Banker, Button::Mayor]);
        press(&mut g, Button::Mayor);
        assert_eq!(
            g.pending(),
            &Pending::Chance(Chance::RandomCard { cards: 2 })
        );
        g.resolve_chance(ChanceOutcome::Index(1)).unwrap();
        assert_eq!(g.discard(), &[card]);
        assert_eq!(g.duchy(DUCHY).lost_crowns, [0, 1, 0]);
        assert_eq!(g.crowns(DUCHY, 1), 1);
        assert!(!g.duchy(DUCHY).swayed[Minister::Mayor as usize]);
        assert!(matches!(g.stack.last(), Some(Step::Daylight)));
    }

    #[test]
    fn a_favor_costs_one_minister_even_across_clearings() {
        // Law 12.2.3, 1.5.4: il Favore toglie tutto insieme
        let mut g = duchy();
        g.stack.push(Step::Daylight);
        for c in [0, 5, 7] {
            place_buildings(&mut g, c, DUCHY, BuildingKind::Citadel, 1);
        }
        sway(&mut g, &[Minister::Captain, Minister::EarlOfStone]);
        g.current = 0;
        let favor = give(&mut g, 0, "fox_favorofthefoxes");
        g.favor(0, favor);
        g.refresh();
        for c in [5, 0] {
            g.apply(Action::Clearing(c)).unwrap();
        }
        assert_eq!(g.vp(0), 3);
        assert_eq!(g.duchy(DUCHY).lost_crowns, [0, 0, 1]);
        assert!(g.duchy(DUCHY).swayed[Minister::Captain as usize]);
        // un tunnel tolto non costa nulla
        g.place_tunnel(DUCHY, 0);
        g.remove_piece(0, DUCHY, 0, Piece::Token(TokenKind::Tunnel));
        g.refresh();
        assert_eq!(g.duchy(DUCHY).lost_crowns, [0, 0, 1]);
    }

    #[test]
    fn a_raze_costs_one_minister_even_across_clearings() {
        // Law 12.2.3, 14.4.1: anche la folla delle Centurie toglie tutto in un passo solo
        let mut g = bare_table(&[Faction::Hundreds, Faction::Duchy], 0);
        for c in [1, 4] {
            place_buildings(&mut g, c, DUCHY, BuildingKind::Citadel, 1);
            g.board[c].tokens.push(Token {
                owner: 0,
                kind: TokenKind::Mob,
            });
        }
        sway(&mut g, &[Minister::Captain, Minister::EarlOfStone]);
        g.stack = vec![Step::Turn, Step::Daylight];
        g.hundreds_birdsong(0);
        g.refresh();
        assert_eq!(g.vp(0), 2);
        assert_eq!(g.duchy(DUCHY).lost_crowns, [0, 0, 1]);
        assert!(g.duchy(DUCHY).swayed[Minister::Captain as usize]);
    }

    #[test]
    fn evening_discards_revealed_birds_and_crafts_with_buildings() {
        // Law 12.6
        let mut g = duchy();
        let shown = cards(&mut g, &["fox_anvil", "bird_armorers"]);
        g.players[DUCHY].hand.clear();
        g.duchy_mut(DUCHY).revealed = shown.clone();
        place_buildings(&mut g, 0, DUCHY, BuildingKind::Citadel, 1);
        g.stack.push(Step::Daylight);
        g.start(Step::Evening);
        assert_eq!(g.discard(), &[shown[1]]);
        assert_eq!(g.known_by(DUCHY, 0), vec![shown[0]]);
        // Law 12.2.1: una cittadella in una radura volpe
        assert_eq!(
            g.legal_actions(),
            vec![Action::Card(shown[0]), Action::Pass]
        );
        g.apply(Action::Card(shown[0])).unwrap();
        assert_eq!(g.items(DUCHY).len(), 1);
    }

    #[test]
    fn royal_claim_counts_the_burrow() {
        // La Tana è una radura che il Ducato governa sempre (12.2.2)
        let mut g = duchy();
        g.board[0].warriors[DUCHY] = 1;
        let claim = cards(&mut g, &["bird_royalclaim"])[0];
        g.players[DUCHY].hand.clear();
        g.players[DUCHY].crafted.push(claim);
        g.stack = vec![Step::Turn];
        g.refresh();
        press(&mut g, Button::RoyalClaim);
        assert_eq!(g.vp(DUCHY), 2);
    }

    #[test]
    fn everything_on_the_board_of_the_duchy_is_observed() {
        let g = duchy();
        let observed = |change: &dyn Fn(&mut GameState)| {
            let mut h = g.clone();
            change(&mut h);
            for viewer in 0..3 {
                assert_ne!(g.observe(viewer), h.observe(viewer));
            }
        };
        observed(&|h| h.duchy_mut(DUCHY).burrow = 1);
        observed(&|h| h.duchy_mut(DUCHY).swayed[8] = true);
        observed(&|h| h.duchy_mut(DUCHY).acted[0] = true);
        observed(&|h| h.duchy_mut(DUCHY).lost_crowns[2] = 1);
        observed(&|h| h.duchy_mut(DUCHY).sway_done = true);
        observed(&|h| h.duchy_mut(DUCHY).revealed.push(3));
        observed(&|h| h.place_tunnel(DUCHY, 4));
        // chi sceglie il ministro o la carta sa che cosa sta facendo
        let step = |s: DuchyStep| {
            move |h: &mut GameState| {
                h.stack.push(Step::Duchy {
                    player: DUCHY,
                    step: s,
                });
            }
        };
        observed(&step(DuchyStep::Mayor));
        observed(&step(DuchyStep::DigClearing { suit: Suit::Fox }));
    }
}
