//! Congiura dei Corvi (Law 13). Passi, domande e risposte stanno qui; `state.rs` li esegue come
//! `Step::Corvid`.
//!
//! Il tipo dei complotti coperti lo sanno solo i Corvi (13.2.2): sulla mappa c'è un segnalino
//! `TokenKind::Plot` uguale per tutti, il tipo sta in `CorvidState::hidden`.

use serde::Serialize;

use crate::board::{Piece, Token, TokenKind, MAX_CLEARINGS};
use crate::cards::CardId;
use crate::encoding::Features;
use crate::factions::{Faction, FactionState};
use crate::map::Suit;
use crate::rng::Rng;
use crate::state::{Action, Button, GameState, Question, Step, StepInfo};

/// Law 13.3.1.
pub(crate) const WARRIORS: usize = 15;
/// Law 13.2.2: segnalini di ogni tipo.
const COPIES: usize = 2;
const SUITS: [Suit; 3] = [Suit::Fox, Suit::Rabbit, Suit::Mouse];

/// Law 13.7: i quattro tipi di complotto.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub(crate) enum Plot {
    Bomb,
    Snare,
    Extortion,
    Raid,
}

pub(crate) const PLOTS: [Plot; 4] = [Plot::Bomb, Plot::Snare, Plot::Extortion, Plot::Raid];

impl Plot {
    /// Il segnalino scoperto; come risposta indica il tipo.
    pub(crate) fn token(self) -> TokenKind {
        match self {
            Plot::Bomb => TokenKind::Bomb,
            Plot::Snare => TokenKind::Snare,
            Plot::Extortion => TokenKind::Extortion,
            Plot::Raid => TokenKind::Raid,
        }
    }

    fn of(piece: Piece) -> Option<Self> {
        PLOTS.into_iter().find(|p| Piece::Token(p.token()) == piece)
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub(crate) struct CorvidState {
    /// Tipo del complotto coperto in ogni radura.
    pub(crate) hidden: [Option<Plot>; MAX_CLEARINGS],
    /// Law 13.2.4: tipi esclusi da un'ipotesi sbagliata sul segnalino coperto della radura
    /// (maschera), noti a tutti.
    pub(crate) ruled_out: [u8; MAX_CLEARINGS],
    /// Law 13.5.2: complotti piazzati in questo turno.
    pub(crate) placed: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum CorvidStep {
    /// Law 13.3.2: un guerriero in una radura di ogni seme.
    Scatter {
        suit: Suit,
    },
    /// Law 13.4.2: scopre un complotto, finché si vuole.
    Flip,
    /// Law 13.4.3: carta da spendere e, per un uccello, il seme.
    RecruitCard,
    RecruitSuit,
    /// Un guerriero in ognuna di queste radure (maschera), quelle che si vuole se la riserva non
    /// basta (1.5.4). Law 13.4.3 e 13.7.4.
    Muster {
        left: u32,
    },
    /// Law 13.5.2: radura e tipo del complotto da piazzare.
    PlotClearing,
    PlotKind {
        clearing: usize,
    },
    /// Law 13.5.4: i due segnalini da scambiare.
    TrickFrom,
    TrickTo {
        from: usize,
    },
    /// Law 13.6.1: un'azione del Giorno invece della pesca.
    Exert,
    /// Law 13.2.4: l'Esposizione di un nemico, che qui è `player`: radura, carta mostrata, tipo.
    ExposeClearing,
    ExposeCard {
        clearing: usize,
    },
    ExposeGuess {
        clearing: usize,
        card: CardId,
    },
    /// Law 1.4.3: ultima occasione, prima dell'ultimo passo del turno.
    LastExposure,
}

impl CorvidStep {
    pub(crate) const KINDS: usize = 14;

    pub(crate) fn info(self) -> StepInfo {
        let mut info = StepInfo::default();
        info.kind = match self {
            CorvidStep::Scatter { suit } => {
                info.suit = Some(suit);
                0
            }
            CorvidStep::Flip => 1,
            CorvidStep::RecruitCard => 2,
            CorvidStep::RecruitSuit => 3,
            CorvidStep::Muster { left } => {
                info.left = left.count_ones() as u8;
                4
            }
            CorvidStep::PlotClearing => 5,
            CorvidStep::PlotKind { clearing } => {
                info.focus[0] = Some(clearing);
                6
            }
            CorvidStep::TrickFrom => 7,
            CorvidStep::TrickTo { from } => {
                info.focus[0] = Some(from);
                8
            }
            CorvidStep::Exert => 9,
            CorvidStep::ExposeClearing => 10,
            CorvidStep::ExposeCard { clearing } => {
                info.focus[0] = Some(clearing);
                11
            }
            CorvidStep::ExposeGuess { clearing, card } => {
                info.focus[0] = Some(clearing);
                info.card = Some(card);
                12
            }
            CorvidStep::LastExposure => 13,
        };
        info
    }
}

fn mask(clearings: impl IntoIterator<Item = usize>) -> u32 {
    clearings.into_iter().fold(0, |m, c| m | 1 << c)
}

impl GameState {
    pub(crate) fn corvid(&self, player: usize) -> &CorvidState {
        let FactionState::Corvid(c) = &self.players[player].state else {
            unreachable!("stato dei Corvi chiesto per un'altra fazione");
        };
        c
    }

    pub(crate) fn corvid_mut(&mut self, player: usize) -> &mut CorvidState {
        let FactionState::Corvid(c) = &mut self.players[player].state else {
            unreachable!("stato dei Corvi chiesto per un'altra fazione");
        };
        c
    }

    fn push_corvid(&mut self, player: usize, step: CorvidStep) {
        self.stack.push(Step::Corvid { player, step });
    }

    /// Law 13.7.2: con una Trappola scoperta i nemici dei Corvi non piazzano pezzi nella radura e
    /// non li muovono via.
    pub(crate) fn snared(&self, player: usize, clearing: usize) -> bool {
        self.board[clearing]
            .tokens
            .iter()
            .any(|t| t.kind == TokenKind::Snare && self.is_enemy(t.owner, player))
    }

    fn has_facedown_plot(&self, clearing: usize) -> bool {
        self.board[clearing]
            .tokens
            .iter()
            .any(|t| t.kind == TokenKind::Plot)
    }

    /// Complotti scoperti sulla mappa.
    fn faceup_plots(&self, clearing: usize) -> impl Iterator<Item = Plot> + '_ {
        self.board[clearing]
            .tokens
            .iter()
            .filter_map(|t| Plot::of(Piece::Token(t.kind)))
    }

    pub(crate) fn has_plot(&self, clearing: usize) -> bool {
        self.has_facedown_plot(clearing) || self.faceup_plots(clearing).next().is_some()
    }

    fn all_faceup(&self) -> impl Iterator<Item = Plot> + '_ {
        (0..self.board.len()).flat_map(|c| self.faceup_plots(c))
    }

    /// Law 13.2.5: Agenti Infiltrati, un colpo in più in difesa con un complotto coperto.
    pub(crate) fn embedded_agents(&self, defender: usize, clearing: usize) -> bool {
        self.players[defender].faction == Faction::Corvid && self.has_facedown_plot(clearing)
    }

    /// La domanda del passo in cima alla pila, o None se il passo è automatico (e già eseguito).
    pub(crate) fn corvid_question(&mut self, player: usize, step: CorvidStep) -> Option<Question> {
        Some(match step {
            CorvidStep::Scatter { suit } => Question::Clearing(self.placeable(player, suit)),
            CorvidStep::Flip => Question::OptionalClearing(self.flippable(player)),
            CorvidStep::RecruitCard => Question::Card {
                cards: self.recruit_cards(player),
                optional: true,
            },
            CorvidStep::RecruitSuit => {
                let mut suits = SUITS.to_vec();
                suits.retain(|&s| !self.placeable(player, s).is_empty());
                Question::Suit(suits)
            }
            CorvidStep::Muster { left } => {
                let clearings: Vec<usize> = (0..self.board.len())
                    .filter(|&c| left & 1 << c != 0)
                    .collect();
                let supply = self.warrior_supply(player);
                if supply == 0 || clearings.len() <= supply {
                    self.stack.pop();
                    if supply > 0 {
                        for c in clearings {
                            self.board[c].warriors[player] += 1;
                        }
                    }
                    return None;
                }
                Question::Clearing(clearings)
            }
            CorvidStep::PlotClearing => Question::Clearing(self.plot_clearings(player)),
            CorvidStep::PlotKind { .. } => Question::Piece(
                self.spare_plots(player)
                    .into_iter()
                    .map(|p| Piece::Token(p.token()))
                    .collect(),
            ),
            CorvidStep::TrickFrom => Question::Clearing(self.trick_clearings()),
            CorvidStep::TrickTo { from } => Question::Clearing(self.trick_partners(from)),
            CorvidStep::Exert => Question::Buttons(self.exert_menu(player)),
            CorvidStep::ExposeClearing => Question::Clearing(self.exposable(player)),
            CorvidStep::ExposeCard { clearing } => Question::Card {
                cards: self.matching_cards(player, clearing),
                optional: false,
            },
            CorvidStep::ExposeGuess { .. } => {
                Question::Piece(PLOTS.map(|p| Piece::Token(p.token())).to_vec())
            }
            CorvidStep::LastExposure => Question::OptionalClearing(self.exposable(player)),
        })
    }

    pub(crate) fn corvid_apply(&mut self, player: usize, step: CorvidStep, action: Action) {
        match (step, action) {
            (CorvidStep::Scatter { suit }, Action::Clearing(c)) => {
                self.board[c].warriors[player] += 1;
                if let Some(&suit) = SUITS.get(suit as usize + 1) {
                    self.push_corvid(player, CorvidStep::Scatter { suit });
                }
            }
            (CorvidStep::Flip, Action::Clearing(c)) => {
                self.push_corvid(player, CorvidStep::Flip);
                self.flip_plot(player, c);
            }
            (
                CorvidStep::Flip | CorvidStep::RecruitCard | CorvidStep::LastExposure,
                Action::Pass,
            ) => {}
            (CorvidStep::RecruitCard, Action::Card(card)) => {
                self.play_card(player, card);
                match self.suit_of(card) {
                    Suit::Bird => self.push_corvid(player, CorvidStep::RecruitSuit),
                    suit => self.muster_suit(player, suit),
                }
            }
            (CorvidStep::RecruitSuit, Action::Suit(suit)) => self.muster_suit(player, suit),
            (CorvidStep::Muster { left }, Action::Clearing(c)) => {
                self.board[c].warriors[player] += 1;
                let left = left & !(1 << c);
                self.push_corvid(player, CorvidStep::Muster { left });
            }
            (CorvidStep::PlotClearing, Action::Clearing(clearing)) => {
                self.push_corvid(player, CorvidStep::PlotKind { clearing });
            }
            (CorvidStep::PlotKind { clearing }, Action::Piece(piece)) => {
                self.board[clearing].warriors[player] -= self.plot_cost(player);
                self.board[clearing].tokens.push(Token {
                    owner: player,
                    kind: TokenKind::Plot,
                });
                let c = self.corvid_mut(player);
                c.placed += 1;
                c.hidden[clearing] = Plot::of(piece);
                c.ruled_out[clearing] = 0;
            }
            (CorvidStep::TrickFrom, Action::Clearing(from)) => {
                self.push_corvid(player, CorvidStep::TrickTo { from });
            }
            (CorvidStep::TrickTo { from }, Action::Clearing(to)) => self.trick(player, from, to),
            (CorvidStep::Exert, Action::Button(i)) => {
                let button = self.exert_menu(player)[i];
                if button == Button::DrawCard {
                    // Law 13.6.2: una carta in più per ogni Estorsione scoperta
                    let extortions = self.all_faceup().filter(|&p| p == Plot::Extortion);
                    let n = 1 + extortions.count() as u8;
                    self.stack.push(Step::Draw { player, n });
                } else {
                    self.corvid_action(player, button);
                }
            }
            (CorvidStep::ExposeClearing, Action::Clearing(clearing)) => {
                self.push_corvid(player, CorvidStep::ExposeCard { clearing });
            }
            (CorvidStep::LastExposure, Action::Clearing(clearing)) => {
                self.push_corvid(player, CorvidStep::LastExposure);
                self.incite_again(player);
                self.push_corvid(player, CorvidStep::ExposeCard { clearing });
            }
            (CorvidStep::ExposeCard { clearing }, Action::Card(card)) => {
                self.push_corvid(player, CorvidStep::ExposeGuess { clearing, card });
            }
            (CorvidStep::ExposeGuess { clearing, card }, Action::Piece(piece)) => {
                self.expose(player, clearing, card, piece);
            }
            _ => unreachable!("risposta {action:?} al passo {step:?} dei Corvi"),
        }
    }

    /// Radure del seme in cui i Corvi possono piazzare.
    fn placeable(&self, player: usize, suit: Suit) -> Vec<usize> {
        (0..self.board.len())
            .filter(|&c| self.map.clearings[c].suit == Some(suit))
            .filter(|&c| self.can_place(player, c))
            .collect()
    }

    /// Law 13.4: crafting, complotti da scoprire, Reclutamento (in pila in ordine inverso).
    pub(crate) fn corvid_birdsong(&mut self, player: usize) {
        self.corvid_mut(player).placed = 0;
        self.push_corvid(player, CorvidStep::RecruitCard);
        self.stack.push(Step::BirdsongCards { player });
        self.push_corvid(player, CorvidStep::Flip);
        self.stack.push(Step::BirdsongCards { player });
        self.stack.push(Step::Craft {
            player,
            first: false,
        });
    }

    /// Law 13.4.2: complotti coperti in radure con guerrieri dei Corvi.
    fn flippable(&self, player: usize) -> Vec<usize> {
        (0..self.board.len())
            .filter(|&c| self.has_facedown_plot(c) && self.board[c].warriors[player] > 0)
            .collect()
    }

    /// Law 13.4.2: un punto per complotto scoperto sulla mappa, poi l'effetto di Bomba o
    /// Estorsione (13.7.1, 13.7.3).
    fn flip_plot(&mut self, player: usize, clearing: usize) {
        let state = self.corvid_mut(player);
        state.ruled_out[clearing] = 0;
        let Some(plot) = state.hidden[clearing].take() else {
            unreachable!("complotto coperto senza tipo");
        };
        for t in &mut self.board[clearing].tokens {
            if t.kind == TokenKind::Plot {
                t.kind = plot.token();
            }
        }
        let faceup = self.all_faceup().count() as u32;
        self.score(player, faceup);
        match plot {
            Plot::Bomb => {
                self.remove_enemy_pieces(player, clearing, true);
                self.board[clearing]
                    .tokens
                    .retain(|t| t.kind != TokenKind::Bomb);
            }
            Plot::Extortion => {
                for from in self.enemies(player) {
                    if self.has_pieces(from, clearing) && !self.players[from].hand.is_empty() {
                        self.stack.push(Step::StealCard {
                            player,
                            from,
                            scores: false,
                        });
                    }
                }
            }
            Plot::Snare | Plot::Raid => {}
        }
    }

    /// Law 13.4.3: carte con almeno una radura in cui reclutare.
    fn recruit_cards(&self, player: usize) -> Vec<CardId> {
        if self.warrior_supply(player) == 0 {
            return Vec::new();
        }
        let open = SUITS.map(|s| !self.placeable(player, s).is_empty());
        self.players[player]
            .hand
            .iter()
            .copied()
            .filter(|&c| match self.suit_of(c) {
                Suit::Bird => open.contains(&true),
                suit => open[suit as usize],
            })
            .collect()
    }

    fn muster_suit(&mut self, player: usize, suit: Suit) {
        let left = mask(self.placeable(player, suit));
        self.push_corvid(player, CorvidStep::Muster { left });
    }

    /// Law 13.5.2: un guerriero, più uno per complotto già piazzato in questo turno.
    fn plot_cost(&self, player: usize) -> u8 {
        1 + self.corvid(player).placed
    }

    /// Tipi con un segnalino ancora nella riserva.
    pub(crate) fn spare_plots(&self, player: usize) -> Vec<Plot> {
        let on_map = |p: Plot| {
            let hidden = self.corvid(player).hidden.iter().flatten();
            hidden.filter(|&&h| h == p).count() + self.all_faceup().filter(|&f| f == p).count()
        };
        PLOTS.into_iter().filter(|&p| on_map(p) < COPIES).collect()
    }

    fn plot_clearings(&self, player: usize) -> Vec<usize> {
        if self.spare_plots(player).is_empty() {
            return Vec::new();
        }
        let cost = self.plot_cost(player);
        (0..self.board.len())
            .filter(|&c| self.board[c].warriors[player] >= cost)
            .filter(|&c| !self.has_plot(c) && self.can_place(player, c))
            .collect()
    }

    /// Law 13.5.4: radure con un complotto che ha un altro con cui scambiarsi.
    fn trick_clearings(&self) -> Vec<usize> {
        (0..self.board.len())
            .filter(|&c| self.has_plot(c) && !self.trick_partners(c).is_empty())
            .collect()
    }

    /// Complotti dello stesso verso (coperti o scoperti).
    fn trick_partners(&self, from: usize) -> Vec<usize> {
        let facedown = self.has_facedown_plot(from);
        (0..self.board.len())
            .filter(|&c| c != from && self.has_plot(c) && self.has_facedown_plot(c) == facedown)
            .collect()
    }

    /// Law 13.5.4, G.32: lo scambio ignora i divieti di piazzare e muovere.
    fn trick(&mut self, player: usize, a: usize, b: usize) {
        let c = self.corvid_mut(player);
        c.hidden.swap(a, b);
        c.ruled_out.swap(a, b);
        let plot_at = |g: &GameState, c: usize| {
            let tokens = &g.board[c].tokens;
            tokens
                .iter()
                .position(|t| t.kind == TokenKind::Plot || Plot::of(Piece::Token(t.kind)).is_some())
        };
        if let (Some(i), Some(j)) = (plot_at(self, a), plot_at(self, b)) {
            let first = self.board[a].tokens[i];
            self.board[a].tokens[i] = self.board[b].tokens[j];
            self.board[b].tokens[j] = first;
        }
    }

    /// Law 13.5: azioni possibili, per il Giorno e per lo Sforzo della Sera.
    fn corvid_actions(&self, player: usize) -> Vec<Button> {
        [
            (Button::Move, self.can_move(player)),
            (Button::Plot, !self.plot_clearings(player).is_empty()),
            (Button::Battle, self.can_battle(player)),
            (Button::Trick, !self.trick_clearings().is_empty()),
        ]
        .into_iter()
        .filter(|&(_, possible)| possible)
        .map(|(button, _)| button)
        .collect()
    }

    fn corvid_action(&mut self, player: usize, button: Button) -> bool {
        let step = match button {
            Button::Move => Step::MoveOrigin {
                player,
                optional: false,
            },
            Button::Battle => Step::BattleClearing { attacker: player },
            Button::Plot => Step::Corvid {
                player,
                step: CorvidStep::PlotClearing,
            },
            Button::Trick => Step::Corvid {
                player,
                step: CorvidStep::TrickFrom,
            },
            _ => return false,
        };
        self.stack.push(step);
        true
    }

    /// Law 13.5: fino a tre azioni.
    pub(crate) fn corvid_daylight_buttons(&self, player: usize) -> Vec<Button> {
        if self.turn_state.actions == 0 {
            return Vec::new();
        }
        self.corvid_actions(player)
    }

    pub(crate) fn corvid_daylight(&mut self, player: usize, button: Button) -> bool {
        let done = self.corvid_action(player, button);
        if done {
            self.turn_state.actions -= 1;
        }
        done
    }

    /// Law 13.6.1: pescare, o un'azione del Giorno al posto della pesca.
    fn exert_menu(&self, player: usize) -> Vec<Button> {
        let mut menu = vec![Button::DrawCard];
        menu.extend(self.corvid_actions(player));
        menu
    }

    /// Law 13.6: Sforzo o pesca, poi scarto fino a cinque.
    pub(crate) fn corvid_evening(&mut self, player: usize) {
        self.stack.push(Step::DiscardDown { player });
        self.push_corvid(player, CorvidStep::Exert);
    }

    /// Law 13.7.4: l'Incursione tolta, coperta o scoperta, porta un guerriero in ogni radura
    /// adiacente.
    pub(crate) fn plot_removed(&mut self, player: usize, clearing: usize, piece: Piece) {
        let state = self.corvid_mut(player);
        state.ruled_out[clearing] = 0;
        let plot = state.hidden[clearing].take().or(Plot::of(piece));
        if plot == Some(Plot::Raid) {
            let near: Vec<usize> = self
                .adjacent_to(player, clearing)
                .filter(|&c| self.can_place(player, c))
                .collect();
            self.push_corvid(player, CorvidStep::Muster { left: mask(near) });
        }
    }

    /// Law 13.2.4: radure con un complotto coperto, pezzi di `player` e una carta da mostrare.
    fn exposable(&self, player: usize) -> Vec<usize> {
        (0..self.board.len())
            .filter(|&c| self.has_facedown_plot(c) && self.has_pieces(player, c))
            .filter(|&c| !self.matching_cards(player, c).is_empty())
            .collect()
    }

    /// Law 13.2.4: solo un nemico dei Corvi, nel suo turno.
    pub(crate) fn can_expose(&self, player: usize) -> bool {
        self.seat_of(Faction::Corvid)
            .is_some_and(|corvid| self.is_enemy(corvid, player))
            && self.current == player
            && !self.exposable(player).is_empty()
    }

    pub(crate) fn start_exposure(&mut self, player: usize) {
        self.push_corvid(player, CorvidStep::ExposeClearing);
    }

    /// Law 1.4.3: l'Esposizione vale fino all'ultimo passo del turno, escluso. I passi della Sera
    /// sono in pila da `base` in su, l'ultimo del turno in fondo: `last` è quanti ne occupa.
    pub(crate) fn offer_last_exposure(&mut self, player: usize, base: usize) {
        let enemy = self
            .seat_of(Faction::Corvid)
            .is_some_and(|corvid| self.is_enemy(corvid, player));
        if !enemy {
            return;
        }
        let last = match self.players[player].faction {
            // Law 9.6.4: il limite degli oggetti
            Faction::Vagabond => 1,
            // Law 11.6.2: i tre prezzi
            Faction::Riverfolk => 3,
            // Law 14.6: prima di Opprimere, che conta i pezzi nemici
            Faction::Hundreds => 3,
            Faction::Generic => 0,
            // pesca e scarto
            _ => 2,
        };
        let at = (base + last).min(self.stack.len());
        self.stack.insert(
            at,
            Step::Corvid {
                player,
                step: CorvidStep::LastExposure,
            },
        );
    }

    /// Law 13.2.4: indovinato, il segnalino è tolto (un punto, 3.2.1) e l'Incursione non fa
    /// effetto; sbagliato, la carta va ai Corvi.
    fn expose(&mut self, player: usize, clearing: usize, card: CardId, guess: Piece) {
        let Some(corvid) = self.seat_of(Faction::Corvid) else {
            unreachable!("Esposizione senza i Corvi");
        };
        let guess = Plot::of(guess);
        let state = self.corvid_mut(corvid);
        if state.hidden[clearing] == guess {
            state.hidden[clearing] = None;
            state.ruled_out[clearing] = 0;
            self.board[clearing]
                .tokens
                .retain(|t| t.kind != TokenKind::Plot);
            self.reveal(player, &[card], 1 << corvid);
            self.score(player, 1);
        } else {
            state.ruled_out[clearing] |= guess.map_or(0, |p| 1 << p as u8);
            self.players[player].hand.retain(|&c| c != card);
            self.players[corvid].hand.push(card);
            self.reveal(corvid, &[card], 1 << player);
        }
    }

    /// Un'assegnazione possibile dei tipi coperti per chi non è i Corvi: due segnalini per tipo,
    /// meno quelli scoperti, senza i tipi esclusi. Si parte dalle radure con più esclusioni; se
    /// una scelta non lascia tipi per un'altra radura si ricomincia.
    pub(crate) fn shuffle_plots(&mut self, corvid: usize, rng: &mut Rng) {
        let state = self.corvid(corvid);
        let mut places: Vec<usize> = (0..MAX_CLEARINGS)
            .filter(|&c| state.hidden[c].is_some())
            .collect();
        places.sort_by_key(|&c| std::cmp::Reverse(state.ruled_out[c].count_ones()));
        let spare = PLOTS.map(|p| COPIES - self.all_faceup().filter(|&f| f == p).count());
        for _ in 0..100 {
            let (mut spare, mut hidden) = (spare, state.hidden);
            let complete = places.iter().all(|&c| {
                let copies: Vec<Plot> = PLOTS
                    .into_iter()
                    .filter(|&p| state.ruled_out[c] & 1 << p as u8 == 0)
                    .flat_map(|p| std::iter::repeat_n(p, spare[p as usize]))
                    .collect();
                if copies.is_empty() {
                    return false;
                }
                let plot = copies[rng.below(copies.len() as u64) as usize];
                spare[plot as usize] -= 1;
                hidden[c] = Some(plot);
                true
            });
            if complete {
                self.corvid_mut(corvid).hidden = hidden;
                return;
            }
        }
    }

    /// Colonne dei nodi: i tipi coperti, visti solo dai Corvi, e quelli esclusi, visti da tutti.
    pub(crate) fn plot_feature_names() -> Vec<String> {
        ["plot", "ruled_out"]
            .into_iter()
            .flat_map(|prefix| PLOTS.map(|p| format!("{prefix}:{p:?}")))
            .collect()
    }

    pub(crate) const PLOT_FEATURES: usize = 2 * PLOTS.len();

    pub(crate) fn encode_plots(&self, f: &mut Features, viewer: usize, clearing: usize) {
        let Some(player) = self.seat_of(Faction::Corvid) else {
            f.skip(Self::PLOT_FEATURES);
            return;
        };
        let c = self.corvid(player);
        let seen = c.hidden[clearing].filter(|_| viewer == player);
        f.one_hot(PLOTS.len(), seen.map(|p| p as usize));
        for p in PLOTS {
            f.flag(c.ruled_out[clearing] & 1 << p as u8 != 0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{CorvidStep, Plot, PLOTS};
    use crate::board::{BuildingKind, Piece, Token, TokenKind};
    use crate::cards::Item;
    use crate::factions::vagabond::{Character, ItemState};
    use crate::factions::Faction;
    use crate::map::Suit;
    use crate::state::{Action, Button, Chance, ChanceOutcome, GameState, Pending, Question, Step};
    use crate::testutil::{bare_table, give, new_game_on, place_buildings};

    // Mappa Autunno: volpe 0, 5, 7, 10; coniglio 1, 3, 8, 11; topo 2, 4, 6, 9; 0 tocca 1, 3, 4
    const ENEMY: usize = 0;
    const CORVID: usize = 1;

    fn table(third: Faction) -> GameState {
        bare_table(&[Faction::Generic, Faction::Corvid, third], CORVID)
    }

    /// Generic, Corvi, Generic; tocca ai Corvi.
    fn corvids() -> GameState {
        table(Faction::Generic)
    }

    fn facedown(g: &mut GameState, clearing: usize, plot: Plot) {
        g.board[clearing].tokens.push(Token {
            owner: CORVID,
            kind: TokenKind::Plot,
        });
        g.corvid_mut(CORVID).hidden[clearing] = Some(plot);
    }

    fn faceup(g: &mut GameState, clearing: usize, plot: Plot) {
        g.board[clearing].tokens.push(Token {
            owner: CORVID,
            kind: plot.token(),
        });
    }

    fn step(g: &mut GameState, step: CorvidStep) {
        g.stack = vec![Step::Turn, Step::Daylight];
        g.start(Step::Corvid {
            player: CORVID,
            step,
        });
    }

    fn daylight(g: &mut GameState, player: usize, actions: u8) {
        g.current = player;
        g.stack = vec![Step::Turn];
        g.turn_state.actions = actions;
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

    fn guess(plot: Plot) -> Action {
        Action::Piece(Piece::Token(plot.token()))
    }

    #[test]
    fn setup_scatters_one_warrior_per_suit() {
        // Law 13.3.2
        let mut g = new_game_on("fall", &[Faction::Corvid, Faction::Alliance], 2).unwrap();
        let outcome = g.sample_chance().unwrap();
        g.resolve_chance(outcome).unwrap();
        for (options, chosen) in [([0, 5, 7, 10], 5), ([1, 3, 8, 11], 1), ([2, 4, 6, 9], 9)] {
            assert_eq!(g.legal_actions(), options.map(Action::Clearing).to_vec());
            g.apply(Action::Clearing(chosen)).unwrap();
        }
        for c in 0..12 {
            assert_eq!(g.board[c].warriors[0], u8::from([1, 5, 9].contains(&c)));
        }
        assert_eq!(g.warrior_supply(0), 15 - 3);
    }

    #[test]
    fn flipping_scores_every_faceup_plot() {
        // Law 13.4.2: serve un guerriero nella radura; un punto per complotto scoperto
        let mut g = corvids();
        faceup(&mut g, 2, Plot::Snare);
        facedown(&mut g, 0, Plot::Raid);
        facedown(&mut g, 5, Plot::Snare);
        facedown(&mut g, 7, Plot::Bomb);
        for c in [0, 5] {
            g.board[c].warriors[CORVID] = 1;
        }
        step(&mut g, CorvidStep::Flip);
        assert_eq!(
            g.legal_actions(),
            vec![Action::Clearing(0), Action::Clearing(5), Action::Pass]
        );
        g.apply(Action::Clearing(5)).unwrap();
        assert_eq!(g.vp(CORVID), 2);
        assert_eq!(g.board[5].tokens[0].kind, TokenKind::Snare);
        g.apply(Action::Clearing(0)).unwrap();
        assert_eq!(g.vp(CORVID), 5);
        // la 7 non ha guerrieri: il passo finisce
        assert!(matches!(g.stack.last(), Some(Step::Daylight)));
        assert_eq!(g.corvid(CORVID).hidden[7], Some(Plot::Bomb));
    }

    #[test]
    fn a_bomb_clears_the_enemies_and_leaves() {
        // Law 13.7.1
        let mut g = corvids();
        facedown(&mut g, 5, Plot::Bomb);
        g.board[5].warriors = [3, 1, 2, 0, 0];
        place_buildings(&mut g, 5, ENEMY, BuildingKind::Workshop, 1);
        step(&mut g, CorvidStep::Flip);
        g.apply(Action::Clearing(5)).unwrap();
        assert_eq!(g.board[5].warriors, [0, 1, 0, 0, 0]);
        assert!(g.board[5].buildings.is_empty() && g.board[5].tokens.is_empty());
        // un punto per il complotto scoperto e uno per l'edificio
        assert_eq!(g.vp(CORVID), 2);
        // la Bomba torna nella riserva
        assert_eq!(g.spare_plots(CORVID), PLOTS);
    }

    #[test]
    fn an_extortion_takes_a_card_from_everyone_there() {
        // Law 13.7.3: un nemico senza pezzi nella radura non perde nulla
        let mut g = corvids();
        facedown(&mut g, 5, Plot::Extortion);
        g.board[5].warriors = [1, 1, 0, 0, 0];
        let taken = give(&mut g, ENEMY, "fox_anvil");
        give(&mut g, 2, "mouse_sword");
        step(&mut g, CorvidStep::Flip);
        g.apply(Action::Clearing(5)).unwrap();
        assert_eq!(
            g.pending(),
            &Pending::Chance(Chance::RandomCard { cards: 1 })
        );
        g.resolve_chance(ChanceOutcome::Index(0)).unwrap();
        assert_eq!(g.hand(CORVID), &[taken]);
        assert_eq!(g.hand(2).len(), 1);
        assert_eq!(g.vp(ENEMY), 0);
    }

    #[test]
    fn recruiting_fills_every_clearing_of_the_suit() {
        // Law 13.4.3
        let mut g = corvids();
        let anvil = give(&mut g, CORVID, "fox_anvil");
        let bird = give(&mut g, CORVID, "bird_armorers");
        let start = g.clone();
        step(&mut g, CorvidStep::RecruitCard);
        assert_eq!(
            g.legal_actions(),
            vec![Action::Card(anvil), Action::Card(bird), Action::Pass]
        );
        g.apply(Action::Card(anvil)).unwrap();
        for c in 0..12 {
            assert_eq!(
                g.board[c].warriors[CORVID],
                u8::from([0, 5, 7, 10].contains(&c))
            );
        }
        // un uccello: si sceglie il seme; riserva corta: si sceglie dove
        let mut g = start;
        g.board[0].warriors[CORVID] = 13;
        step(&mut g, CorvidStep::RecruitCard);
        g.apply(Action::Card(bird)).unwrap();
        g.apply(Action::Suit(Suit::Mouse)).unwrap();
        for (options, chosen) in [(4, 2), (3, 9)] {
            assert_eq!(g.legal_actions().len(), options);
            g.apply(Action::Clearing(chosen)).unwrap();
        }
        assert_eq!(g.warrior_supply(CORVID), 0);
        assert!(matches!(g.stack.last(), Some(Step::Daylight)));
    }

    #[test]
    fn each_plot_of_the_turn_costs_one_more_warrior() {
        // Law 13.5.2; 13.2.2.II: un segnalino per radura
        let mut g = corvids();
        g.board[0].warriors[CORVID] = 1;
        g.board[5].warriors[CORVID] = 3;
        daylight(&mut g, CORVID, 3);
        press(&mut g, Button::Plot);
        assert_eq!(
            g.legal_actions(),
            vec![Action::Clearing(0), Action::Clearing(5)]
        );
        g.apply(Action::Clearing(0)).unwrap();
        assert_eq!(g.legal_actions(), PLOTS.map(guess).to_vec());
        g.apply(guess(Plot::Raid)).unwrap();
        assert_eq!(g.board[0].warriors[CORVID], 0);
        assert_eq!(g.corvid(CORVID).hidden[0], Some(Plot::Raid));
        // il secondo costa due guerrieri: solo la 5
        press(&mut g, Button::Plot);
        g.apply(guess(Plot::Raid)).unwrap();
        assert_eq!(g.board[5].warriors[CORVID], 1);
        // finite le Incursioni
        assert_eq!(g.spare_plots(CORVID), PLOTS[..3]);
        assert!(!buttons(&g).contains(&Button::Plot));
    }

    #[test]
    fn only_the_corvids_see_the_type_of_a_facedown_plot() {
        // Law 13.2.2.I
        let mut g = corvids();
        facedown(&mut g, 5, Plot::Raid);
        let mut h = g.clone();
        h.corvid_mut(CORVID).hidden[5] = Some(Plot::Bomb);
        for enemy in [0, 2] {
            assert_eq!(g.observe(enemy), h.observe(enemy));
        }
        assert_ne!(g.observe(CORVID), h.observe(CORVID));
        // le ipotesi sbagliate invece le ricordano tutti
        h.corvid_mut(CORVID).ruled_out[5] = 1;
        assert_ne!(g.observe(2), h.observe(2));
    }

    #[test]
    fn a_trick_swaps_two_plots_facing_the_same_way() {
        // Law 13.5.4
        let mut g = corvids();
        facedown(&mut g, 0, Plot::Bomb);
        facedown(&mut g, 5, Plot::Raid);
        g.corvid_mut(CORVID).ruled_out[5] = 2;
        faceup(&mut g, 7, Plot::Snare);
        daylight(&mut g, CORVID, 3);
        press(&mut g, Button::Trick);
        // la Trappola scoperta non ha con chi scambiarsi
        assert_eq!(
            g.legal_actions(),
            vec![Action::Clearing(0), Action::Clearing(5)]
        );
        g.apply(Action::Clearing(5)).unwrap();
        let c = g.corvid(CORVID);
        assert_eq!(
            (c.hidden[0], c.hidden[5]),
            (Some(Plot::Raid), Some(Plot::Bomb))
        );
        assert_eq!((c.ruled_out[0], c.ruled_out[5]), (2, 0));
        faceup(&mut g, 2, Plot::Extortion);
        g.refresh();
        press(&mut g, Button::Trick);
        g.apply(Action::Clearing(7)).unwrap();
        assert_eq!(g.board[7].tokens[0].kind, TokenKind::Extortion);
        assert_eq!(g.board[2].tokens[0].kind, TokenKind::Snare);
    }

    #[test]
    fn corvids_move_without_ruling() {
        // Law 13.2.3
        let mut g = corvids();
        g.board[0].warriors = [5, 1, 0, 0, 0];
        for c in [1, 3, 4] {
            g.board[c].warriors[ENEMY] = 1;
        }
        assert_eq!(g.move_destinations(CORVID, 0), vec![1, 3, 4]);
    }

    #[test]
    fn a_snare_stops_placing_and_leaving() {
        // Law 13.7.2
        let mut g = table(Faction::Vagabond);
        g.board[5].warriors = [3, 1, 0, 0, 0];
        assert!(g.can_place(ENEMY, 5) && !g.move_destinations(ENEMY, 5).is_empty());
        let v = g.vagabond_mut(2);
        v.pawn = Some(5);
        v.character = Some(Character::Harrier);
        v.items = Default::default();
        for item in [Item::Boot, Item::Torch] {
            v.add_item(item, ItemState::READY);
        }
        assert!(!g.vagabond_moves(2).is_empty() && !g.glide_targets(2).is_empty());
        faceup(&mut g, 5, Plot::Snare);
        assert!(!g.can_place(ENEMY, 5));
        assert!(g.move_destinations(ENEMY, 5).is_empty());
        assert!(g.vagabond_moves(2).is_empty() && g.slip_options(2).is_empty());
        assert!(g.glide_targets(2).is_empty());
        // entrare si può, e i Corvi fanno quello che vogliono
        g.board[6].warriors[ENEMY] = 1;
        assert!(g.move_destinations(ENEMY, 6).contains(&5));
        assert!(g.can_place(CORVID, 5) && !g.move_destinations(CORVID, 5).is_empty());
    }

    #[test]
    fn a_removed_raid_brings_warriors_around() {
        // Law 13.7.4: anche coperta; 0 tocca 1, 3 e 4
        for hidden in [true, false] {
            let mut g = corvids();
            if hidden {
                facedown(&mut g, 0, Plot::Raid);
            } else {
                faceup(&mut g, 0, Plot::Raid);
            }
            g.board[0].warriors[ENEMY] = 2;
            g.current = ENEMY;
            g.stack.push(Step::Daylight);
            g.begin_battle(ENEMY, CORVID, 0, None);
            g.refresh();
            g.resolve_chance(ChanceOutcome::Dice([0, 0])).unwrap();
            for c in 0..12 {
                assert_eq!(
                    g.board[c].warriors[CORVID],
                    u8::from([1, 3, 4].contains(&c)),
                    "radura {c}"
                );
            }
            assert_eq!(g.vp(ENEMY), 1);
            // Law 13.2.5: solo il complotto coperto infligge il colpo in più, anche senza difesa
            assert_eq!(g.board[0].warriors[ENEMY], if hidden { 1 } else { 2 });
        }
    }

    #[test]
    fn a_right_guess_removes_the_plot() {
        // Law 13.2.4: un punto, e l'Incursione non porta guerrieri
        let mut g = corvids();
        facedown(&mut g, 0, Plot::Raid);
        g.board[0].warriors[ENEMY] = 1;
        let shown = give(&mut g, ENEMY, "fox_anvil");
        give(&mut g, ENEMY, "mouse_sword");
        daylight(&mut g, ENEMY, 0);
        press(&mut g, Button::Expose);
        // una sola radura e una sola carta del suo seme: si chiede solo il tipo
        g.apply(guess(Plot::Raid)).unwrap();
        assert_eq!(g.vp(ENEMY), 1);
        assert!(g.board[0].tokens.is_empty());
        assert!(g.board.iter().all(|c| c.warriors[CORVID] == 0));
        // la carta resta in mano, ma i Corvi l'hanno vista
        assert!(g.hand(ENEMY).contains(&shown));
        assert_eq!(g.known_by(ENEMY, CORVID), vec![shown]);
        assert!(g.known_by(ENEMY, 2).is_empty());
        assert!(!buttons(&g).contains(&Button::Expose));
    }

    #[test]
    fn a_wrong_guess_costs_the_card() {
        // Law 13.2.4: tutte le volte che si vuole
        let mut g = corvids();
        facedown(&mut g, 0, Plot::Raid);
        g.board[0].warriors[ENEMY] = 1;
        let first = give(&mut g, ENEMY, "fox_anvil");
        let second = give(&mut g, ENEMY, "bird_armorers");
        daylight(&mut g, ENEMY, 0);
        press(&mut g, Button::Expose);
        g.apply(Action::Card(first)).unwrap();
        g.apply(guess(Plot::Bomb)).unwrap();
        assert_eq!(g.hand(CORVID), &[first]);
        assert_eq!(g.known_by(CORVID, ENEMY), vec![first]);
        assert_eq!(g.corvid(CORVID).ruled_out[0], 1);
        press(&mut g, Button::Expose);
        g.apply(guess(Plot::Snare)).unwrap();
        assert_eq!(g.hand(CORVID), &[first, second]);
        assert_eq!(g.corvid(CORVID).ruled_out[0], 0b11);
        assert_eq!(buttons(&g), vec![Button::EndDaylight]);
    }

    #[test]
    fn exposure_needs_pieces_and_ones_own_turn() {
        // Law 13.2.4
        let mut g = corvids();
        facedown(&mut g, 0, Plot::Raid);
        faceup(&mut g, 5, Plot::Snare);
        give(&mut g, ENEMY, "fox_anvil");
        g.current = ENEMY;
        assert!(!g.can_expose(ENEMY));
        g.board[5].warriors[ENEMY] = 1; // il complotto lì è scoperto
        assert!(!g.can_expose(ENEMY));
        g.board[0].warriors[ENEMY] = 1;
        assert!(g.can_expose(ENEMY));
        g.current = 2;
        assert!(!g.can_expose(ENEMY));
        // nell'Alba si offre fra le carte
        g.current = ENEMY;
        assert_eq!(
            g.birdsong_menu(ENEMY),
            vec![Button::EndBirdsong, Button::Expose]
        );
    }

    #[test]
    fn the_last_exposure_comes_before_the_last_step() {
        // Law 1.4.3: prima della pesca, per chi ha come ultimo passo pesca e scarto; il Vagabondo
        // dopo la pesca, prima del limite degli oggetti
        let evening = |faction: Faction| {
            let mut g = table(faction);
            if faction == Faction::Vagabond {
                g.vagabond_mut(2).pawn = Some(0);
            } else {
                g.board[0].warriors[2] = 1;
            }
            facedown(&mut g, 0, Plot::Raid);
            give(&mut g, 2, "fox_anvil");
            g.current = 2;
            g.start(Step::Evening);
            while !matches!(
                g.stack.last(),
                Some(Step::Corvid {
                    step: CorvidStep::LastExposure,
                    ..
                })
            ) {
                let last = *g.legal_actions().last().unwrap();
                g.apply(last).unwrap();
            }
            assert_eq!(g.legal_actions(), vec![Action::Clearing(0), Action::Pass]);
            let hand = g.hand(2).len();
            g.apply(Action::Pass).unwrap();
            hand
        };
        assert_eq!(evening(Faction::Marquise), 1);
        assert_eq!(evening(Faction::Alliance), 1);
        assert_eq!(evening(Faction::Vagabond), 2);
        assert_eq!(evening(Faction::Hundreds), 1);
    }

    #[test]
    fn the_hundreds_may_incite_again_after_an_exposure() {
        // Law 13.2.4, 14.6.1: il complotto tolto può liberare una radura da Opprimere
        let mut g = table(Faction::Hundreds);
        g.board[0].warriors[2] = 1;
        facedown(&mut g, 0, Plot::Raid);
        give(&mut g, 2, "fox_anvil");
        g.current = 2;
        g.start(Step::Evening);
        g.apply(Action::Pass).unwrap(); // niente folla, per ora
        g.apply(Action::Clearing(0)).unwrap();
        g.apply(guess(Plot::Raid)).unwrap();
        assert_eq!(g.vp(2), 1);
        // la carta mostrata è ancora in mano e si può spendere per la folla
        assert_eq!(g.legal_actions(), vec![Action::Clearing(0), Action::Pass]);
        g.apply(Action::Clearing(0)).unwrap();
        assert_eq!(g.vp(2), 2);
        assert!(g.board[0].tokens.iter().any(|t| t.kind == TokenKind::Mob));
    }

    #[test]
    fn exert_replaces_the_evening_draw() {
        // Law 13.6
        let start = || {
            let mut g = corvids();
            g.board[0].warriors[CORVID] = 2;
            faceup(&mut g, 5, Plot::Extortion);
            faceup(&mut g, 7, Plot::Extortion);
            g.stack.push(Step::Daylight);
            g.start(Step::Evening);
            g
        };
        let mut g = start();
        assert_eq!(
            buttons(&g),
            vec![Button::DrawCard, Button::Move, Button::Plot, Button::Trick]
        );
        press(&mut g, Button::DrawCard);
        // Law 13.7.3: una carta in più per ogni Estorsione scoperta
        assert_eq!(g.hand(CORVID).len(), 3);
        let mut g = start();
        press(&mut g, Button::Plot);
        g.apply(guess(Plot::Bomb)).unwrap();
        assert!(g.hand(CORVID).is_empty());
        assert!(matches!(g.stack.last(), Some(Step::Daylight)));
    }

    #[test]
    fn birdsong_crafts_with_plots_of_either_face() {
        // Law 13.2.1, 13.4.1
        let mut g = corvids();
        facedown(&mut g, 0, Plot::Raid);
        faceup(&mut g, 5, Plot::Snare);
        let steel = give(&mut g, CORVID, "fox_foxfolksteel");
        g.stack = vec![Step::Turn];
        g.refresh();
        assert_eq!(g.legal_actions(), vec![Action::Card(steel), Action::Pass]);
        g.apply(Action::Card(steel)).unwrap();
        // due volpi: la prima icona si può pagare con uno qualsiasi dei due complotti
        g.apply(Action::Clearing(5)).unwrap();
        assert_eq!(g.items(CORVID).len(), 1);
    }

    #[test]
    fn a_possible_world_keeps_what_everyone_knows() {
        // Per la ricerca: tipi coperti a caso, ma coerenti con i segnalini scoperti e le ipotesi
        let mut g = corvids();
        faceup(&mut g, 2, Plot::Snare);
        faceup(&mut g, 4, Plot::Snare);
        for (c, plot) in [(0, Plot::Bomb), (5, Plot::Raid), (7, Plot::Bomb)] {
            facedown(&mut g, c, plot);
        }
        // sulla 5 è rimasta possibile solo l'Incursione
        g.corvid_mut(CORVID).ruled_out[5] = 0b0101;
        let mut seen = [false; 4];
        for seed in 0..60 {
            let world = g.determinize(ENEMY, seed);
            let hidden = world.corvid(CORVID).hidden;
            assert_eq!(hidden[5], Some(Plot::Raid));
            assert!(!hidden.contains(&Some(Plot::Snare)));
            for plot in PLOTS {
                assert!(hidden.iter().filter(|&&h| h == Some(plot)).count() <= 2);
            }
            seen[hidden[0].unwrap() as usize] = true;
            assert_eq!(g.observe(ENEMY), world.observe(ENEMY));
            // i Corvi conoscono i propri
            let own = g.determinize(CORVID, seed);
            assert_eq!(own.corvid(CORVID).hidden, g.corvid(CORVID).hidden);
        }
        assert_eq!(seen, [true, false, true, true]);
    }
}
