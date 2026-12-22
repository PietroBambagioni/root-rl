//! Compagnia del Fiume (Law 11). Passi, domande e risposte stanno qui; `state.rs` li esegue come
//! `Step::Riverfolk`.
//!
//! I guerrieri sulla plancia possono essere di qualunque fazione: si contano per proprietario,
//! perché quelli spesi tornano nella sua riserva.

use serde::Serialize;

use crate::board::{Token, TokenKind, MAX_PLAYERS};
use crate::cards::CardId;
use crate::encoding::Features;
use crate::factions::{Faction, FactionState};
use crate::map::Suit;
use crate::state::{Action, Button, GameState, Question, Step, StepInfo};

/// Law 11.3.1.
pub(crate) const WARRIORS: usize = 15;
/// Law 11.3.3: stazioni commerciali di ogni seme.
const TRADE_POSTS: usize = 3;
/// Law 11.5.6.III: punti di ogni stazione (plancia della fazione).
const TRADE_POST_VP: u32 = 2;
/// Law 11.3.2, 11.3.4.
pub(crate) const STARTING_WARRIORS: u8 = 4;
const STARTING_PAYMENTS: u8 = 3;
/// Law 11.4.1.
const PROTECTIONISM: u8 = 2;
/// Law 11.5.6.II.
const TRADE_POST_COST: u8 = 2;
/// Law 11.3.5: spazi dei tracciati dei Servizi (plancia della fazione).
const MAX_PRICE: u32 = 4;
const SUITS: [Suit; 3] = [Suit::Fox, Suit::Rabbit, Suit::Mouse];

/// Law 11.2.7.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum Service {
    HandCard,
    Riverboats,
    Mercenaries,
}

const SERVICES: [Service; 3] = [Service::HandCard, Service::Riverboats, Service::Mercenaries];

/// Guerrieri per seggio del proprietario.
type Warriors = [u8; MAX_PLAYERS];

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub(crate) struct RiverfolkState {
    pub(crate) payments: Warriors,
    pub(crate) funds: Warriors,
    pub(crate) committed: Warriors,
    /// Law 11.5.3: fondi sugli spazi vuoti dei tracciati delle stazioni, per seme.
    pub(crate) tracks: [Warriors; 3],
    /// Law 11.2.5.I: stazioni tolte dalla partita, per seme.
    pub(crate) lost_posts: [u8; 3],
    /// Law 11.3.5: prezzo di ogni servizio (0 fino al setup).
    pub(crate) prices: [u8; 3],
}

impl RiverfolkState {
    /// Guerrieri di `owner` sulla plancia.
    pub(crate) fn held(&self, owner: usize) -> u8 {
        let tracks: u8 = self.tracks.iter().map(|t| t[owner]).sum();
        self.payments[owner] + self.funds[owner] + self.committed[owner] + tracks
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum RiverfolkStep {
    /// Law 11.3.2: un guerriero alla volta, in una radura sul fiume.
    Setup {
        left: u8,
    },
    /// Law 11.3.5, 11.6.2.
    SetPrice(Service),
    /// Law 11.4: Protezionismo, Dividendi e raccolta dei Fondi (automatico).
    Business,
    /// Law 11.5: di chi è il fondo da impegnare.
    Commit,
    /// Law 11.5.5: di chi è il fondo da spendere, poi dove va il guerriero.
    SpendToRecruit,
    Recruit,
    /// Law 11.5.6.I.
    TradePost,
    /// Law 11.5.3: la carta, se fabbricarla o esportarla, e per ogni icona il tracciato e di chi
    /// è il fondo.
    CraftCard,
    CraftOrExport {
        card: CardId,
    },
    CraftTrack {
        card: CardId,
        left: u8,
        export: bool,
    },
    CraftFund {
        card: CardId,
        left: u8,
        export: bool,
        suit: Suit,
    },
    /// Law 11.2.5.I: fondi da togliere; None finché tocca a questa stazione.
    Disruption {
        left: Option<u8>,
    },
    /// Law 11.2.6: il compratore sceglie i servizi.
    Services {
        left: u8,
    },
    /// Law 11.2.7.I.
    BuyCard,
    /// Law 11.2.6.III: oggetti che il Vagabondo deve ancora esaurire.
    PayItems {
        left: u8,
    },
}

impl RiverfolkStep {
    pub(crate) const KINDS: usize = 17;

    pub(crate) fn info(self) -> StepInfo {
        let mut info = StepInfo::default();
        info.kind = match self {
            RiverfolkStep::Setup { left } => {
                info.left = left;
                0
            }
            RiverfolkStep::SetPrice(service) => 1 + service as usize,
            RiverfolkStep::Business => 4,
            RiverfolkStep::Commit => 5,
            RiverfolkStep::SpendToRecruit => 6,
            RiverfolkStep::Recruit => 7,
            RiverfolkStep::TradePost => 8,
            RiverfolkStep::CraftCard => 9,
            RiverfolkStep::CraftOrExport { card } => {
                info.card = Some(card);
                10
            }
            RiverfolkStep::CraftTrack { card, left, .. } => {
                info.card = Some(card);
                info.left = left;
                11
            }
            RiverfolkStep::CraftFund {
                card, left, suit, ..
            } => {
                info.card = Some(card);
                info.left = left;
                info.suit = Some(suit);
                12
            }
            RiverfolkStep::Disruption { left } => {
                info.left = left.unwrap_or(0);
                13
            }
            RiverfolkStep::Services { left } => {
                info.left = left;
                14
            }
            RiverfolkStep::BuyCard => 15,
            RiverfolkStep::PayItems { left } => {
                info.left = left;
                16
            }
        };
        info
    }
}

impl GameState {
    pub(crate) fn riverfolk(&self, player: usize) -> &RiverfolkState {
        let FactionState::Riverfolk(r) = &self.players[player].state else {
            unreachable!("stato della Compagnia chiesto per un'altra fazione");
        };
        r
    }

    pub(crate) fn riverfolk_mut(&mut self, player: usize) -> &mut RiverfolkState {
        let FactionState::Riverfolk(r) = &mut self.players[player].state else {
            unreachable!("stato della Compagnia chiesto per un'altra fazione");
        };
        r
    }

    fn push_riverfolk(&mut self, player: usize, step: RiverfolkStep) {
        self.stack.push(Step::Riverfolk { player, step });
    }

    /// Law 11.2.2, 11.2.7.II: il giocatore tratta i fiumi come sentieri.
    pub(crate) fn swims(&self, player: usize) -> bool {
        self.players[player].faction == Faction::Riverfolk
            || (self.turn_state.riverboats && self.current == player)
    }

    /// Radure collegate a `clearing` da un fiume che il giocatore può usare.
    pub(crate) fn river_links(
        &self,
        player: usize,
        clearing: usize,
    ) -> impl Iterator<Item = usize> + '_ {
        let swims = self.swims(player);
        self.map
            .rivers
            .iter()
            .filter(move |_| swims)
            .filter_map(move |&[a, b]| match clearing {
                c if c == a => Some(b),
                c if c == b => Some(a),
                _ => None,
            })
    }

    /// Law 2.2.1: radure adiacenti per il giocatore, coi sentieri e coi fiumi se li può usare.
    pub(crate) fn adjacent_to(
        &self,
        player: usize,
        clearing: usize,
    ) -> impl Iterator<Item = usize> + '_ {
        self.map.adjacent[clearing]
            .iter()
            .copied()
            .chain(self.river_links(player, clearing))
    }

    fn river_clearings(&self) -> Vec<usize> {
        let mut clearings: Vec<usize> = self.map.rivers.iter().flatten().copied().collect();
        clearings.sort_unstable();
        clearings.dedup();
        clearings
    }

    /// Law 11.2.7.III: chi tratta i guerrieri della Compagnia come propri, e la Compagnia. Vale
    /// solo nel Giorno e nella Sera di chi li ha comprati.
    pub(crate) fn mercenaries(&self) -> Option<(usize, usize)> {
        if !(self.turn_state.mercenaries && self.turn_state.daylight) {
            return None;
        }
        Some((self.current, self.seat_of(Faction::Riverfolk)?))
    }

    /// I mercenari di `player` nella radura, per governarla e per combattere.
    pub(crate) fn hired_warriors(&self, player: usize, clearing: usize) -> u8 {
        match self.mercenaries() {
            Some((buyer, company)) if buyer == player => self.board[clearing].warriors[company],
            _ => 0,
        }
    }

    /// Stazioni del seme sulla mappa.
    fn trade_posts_on_map(&self, suit: Suit) -> usize {
        (0..self.board.len())
            .filter(|&c| self.map.clearings[c].suit == Some(suit) && self.has_trade_post(c))
            .count()
    }

    fn has_trade_post(&self, clearing: usize) -> bool {
        self.board[clearing]
            .tokens
            .iter()
            .any(|t| t.kind == TokenKind::TradePost)
    }

    /// Law 11.5.3: spazi vuoti del tracciato senza un fondo sopra. Gli spazi delle stazioni tolte
    /// dalla partita restano vuoti.
    fn free_track(&self, player: usize, suit: Suit) -> usize {
        let r = self.riverfolk(player);
        let used: usize = r.tracks[suit as usize]
            .iter()
            .map(|&n| usize::from(n))
            .sum();
        (self.trade_posts_on_map(suit) + usize::from(r.lost_posts[suit as usize])) - used
    }

    fn total_funds(&self, player: usize) -> u8 {
        self.riverfolk(player).funds.iter().sum()
    }

    fn fund_owners(&self, player: usize) -> Vec<usize> {
        (0..self.players.len())
            .filter(|&p| self.riverfolk(player).funds[p] > 0)
            .collect()
    }

    /// La domanda del passo in cima alla pila, o None se il passo è automatico (e già eseguito).
    pub(crate) fn riverfolk_question(
        &mut self,
        player: usize,
        step: RiverfolkStep,
    ) -> Option<Question> {
        Some(match step {
            RiverfolkStep::Setup { .. } => Question::Clearing(self.river_placements(player)),
            RiverfolkStep::SetPrice(_) => Question::Number {
                min: 1,
                max: MAX_PRICE,
            },
            RiverfolkStep::Business => {
                self.stack.pop();
                self.business(player);
                return None;
            }
            RiverfolkStep::Commit => Question::Player(self.fund_owners(player)),
            RiverfolkStep::SpendToRecruit => Question::Player(self.recruiting_funds(player)),
            RiverfolkStep::Recruit => Question::Clearing(self.river_placements(player)),
            RiverfolkStep::TradePost => Question::Clearing(self.trade_post_clearings(player)),
            RiverfolkStep::CraftCard => Question::Card {
                cards: self.craftable(player),
                optional: false,
            },
            RiverfolkStep::CraftOrExport { .. } => {
                let mut buttons = vec![Button::Craft];
                if self.warrior_supply(player) > 0 {
                    buttons.push(Button::Export);
                }
                Question::Buttons(buttons)
            }
            RiverfolkStep::CraftTrack { card, left, .. } => {
                // un seme preciso ha il suo tracciato; per le icone qualsiasi si sceglie
                let tracks = match self.craft_icon(card, left) {
                    Suit::Bird => SUITS
                        .into_iter()
                        .filter(|&s| self.free_track(player, s) > 0)
                        .collect(),
                    suit => vec![suit],
                };
                Question::Suit(tracks)
            }
            RiverfolkStep::CraftFund { .. } => Question::Player(self.fund_owners(player)),
            RiverfolkStep::Disruption { left } => {
                let left = left.unwrap_or(self.total_funds(player).div_ceil(2));
                self.stack.pop();
                if left == 0 {
                    return None;
                }
                self.push_riverfolk(player, RiverfolkStep::Disruption { left: Some(left) });
                Question::Player(self.fund_owners(player))
            }
            RiverfolkStep::Services { left } => Question::Buttons(self.services_menu(player, left)),
            RiverfolkStep::BuyCard => {
                let cards = match self.seat_of(Faction::Riverfolk) {
                    Some(company) => self.players[company].hand.clone(),
                    None => Vec::new(),
                };
                Question::Card {
                    cards,
                    optional: false,
                }
            }
            RiverfolkStep::PayItems { .. } => Question::Item(
                self.vagabond(player)
                    .ready_slots()
                    .into_iter()
                    .map(|(item, state, _)| (item, state))
                    .collect(),
            ),
        })
    }

    pub(crate) fn riverfolk_apply(&mut self, player: usize, step: RiverfolkStep, action: Action) {
        match (step, action) {
            (RiverfolkStep::Setup { left }, Action::Clearing(c)) => {
                self.board[c].warriors[player] += 1;
                if left > 1 {
                    self.push_riverfolk(player, RiverfolkStep::Setup { left: left - 1 });
                } else {
                    // Law 11.3.4–11.3.5
                    self.riverfolk_mut(player).payments[player] = STARTING_PAYMENTS;
                    self.push_prices(player);
                }
            }
            (RiverfolkStep::SetPrice(service), Action::Number(price)) => {
                self.riverfolk_mut(player).prices[service as usize] = price as u8;
            }
            (RiverfolkStep::Commit, Action::Player(owner)) => {
                let r = self.riverfolk_mut(player);
                r.funds[owner] -= 1;
                r.committed[owner] += 1;
            }
            (RiverfolkStep::SpendToRecruit, Action::Player(owner)) => {
                self.riverfolk_mut(player).funds[owner] -= 1;
            }
            (RiverfolkStep::Recruit, Action::Clearing(c)) => {
                self.board[c].warriors[player] += 1;
            }
            (RiverfolkStep::TradePost, Action::Clearing(c)) => self.establish(player, c),
            (RiverfolkStep::CraftCard, Action::Card(card)) => {
                self.push_riverfolk(player, RiverfolkStep::CraftOrExport { card });
            }
            (RiverfolkStep::CraftOrExport { card }, Action::Button(i)) => {
                let left = self.craft_cost(card).len() as u8;
                self.push_riverfolk(
                    player,
                    RiverfolkStep::CraftTrack {
                        card,
                        left,
                        export: i == 1,
                    },
                );
            }
            (RiverfolkStep::CraftTrack { card, left, export }, Action::Suit(suit)) => {
                self.push_riverfolk(
                    player,
                    RiverfolkStep::CraftFund {
                        card,
                        left,
                        export,
                        suit,
                    },
                );
            }
            (
                RiverfolkStep::CraftFund {
                    card,
                    left,
                    export,
                    suit,
                },
                Action::Player(owner),
            ) => {
                let r = self.riverfolk_mut(player);
                r.funds[owner] -= 1;
                r.tracks[suit as usize][owner] += 1;
                if left > 1 {
                    let left = left - 1;
                    self.push_riverfolk(player, RiverfolkStep::CraftTrack { card, left, export });
                } else if export {
                    // Law 11.5.3.I
                    self.play_card(player, card);
                    self.riverfolk_mut(player).payments[player] += 1;
                } else {
                    self.finish_craft(player, card);
                }
            }
            (RiverfolkStep::Disruption { left }, Action::Player(owner)) => {
                self.riverfolk_mut(player).funds[owner] -= 1;
                let left = left.map(|n| n - 1);
                self.push_riverfolk(player, RiverfolkStep::Disruption { left });
            }
            (RiverfolkStep::Services { left }, Action::Button(i)) => {
                let service = match self.services_menu(player, left)[i] {
                    Button::BuyCard => Service::HandCard,
                    Button::BuyRiverboats => Service::Riverboats,
                    Button::BuyMercenaries => Service::Mercenaries,
                    _ => return,
                };
                self.push_riverfolk(player, RiverfolkStep::Services { left: left - 1 });
                self.buy(player, service);
            }
            (RiverfolkStep::BuyCard, Action::Card(card)) => {
                if let Some(company) = self.seat_of(Faction::Riverfolk) {
                    self.players[company].hand.retain(|&c| c != card);
                    self.players[player].hand.push(card);
                    // la mano della Compagnia era scoperta (11.2.3)
                    self.reveal(player, &[card], u8::MAX);
                }
            }
            (RiverfolkStep::PayItems { left }, Action::Item(item, _)) => {
                self.vagabond_mut(player).exhaust(item);
                self.pay_from_company_supply();
                if left > 1 {
                    self.push_riverfolk(player, RiverfolkStep::PayItems { left: left - 1 });
                }
            }
            _ => unreachable!("risposta {action:?} al passo {step:?} della Compagnia"),
        }
    }

    /// Law 11.3.5, 11.6.2: i tre prezzi, in ordine (in pila al contrario).
    fn push_prices(&mut self, player: usize) {
        for service in SERVICES.into_iter().rev() {
            self.push_riverfolk(player, RiverfolkStep::SetPrice(service));
        }
    }

    fn river_placements(&self, player: usize) -> Vec<usize> {
        let mut clearings = self.river_clearings();
        clearings.retain(|&c| self.can_place(player, c));
        clearings
    }

    /// Law 11.4: Protezionismo, Dividendi, raccolta dei Fondi.
    fn business(&mut self, player: usize) {
        let supply = self.warrior_supply(player) as u8;
        let r = self.riverfolk_mut(player);
        if r.payments.iter().all(|&n| n == 0) {
            r.payments[player] += PROTECTIONISM.min(supply);
        }
        let dividends = u32::from(self.total_funds(player) / 2);
        if (0..self.board.len()).any(|c| self.has_trade_post(c)) {
            self.score(player, dividends);
        }
        let r = self.riverfolk_mut(player);
        for owner in 0..MAX_PLAYERS {
            r.funds[owner] = r.held(owner);
            r.payments[owner] = 0;
            r.committed[owner] = 0;
            for track in &mut r.tracks {
                track[owner] = 0;
            }
        }
    }

    /// Law 11.5.5: fondi da spendere per reclutare; un guerriero della Compagnia appena speso
    /// torna nella riserva e si può piazzare.
    fn recruiting_funds(&self, player: usize) -> Vec<usize> {
        let mut owners = self.fund_owners(player);
        if self.warrior_supply(player) == 0 {
            owners.retain(|&o| o == player);
        }
        owners
    }

    /// Law 11.5.6: radure senza stazione governate da un giocatore con due guerrieri nei Fondi,
    /// se resta una stazione del seme.
    fn trade_post_clearings(&self, player: usize) -> Vec<usize> {
        let r = self.riverfolk(player);
        (0..self.board.len())
            .filter(|&c| !self.has_trade_post(c) && self.can_place(player, c))
            .filter(|&c| {
                self.ruler(c)
                    .is_some_and(|ruler| r.funds[ruler] >= TRADE_POST_COST)
            })
            .filter(|&c| {
                self.map.clearings[c].suit.is_some_and(|s| {
                    let gone = usize::from(r.lost_posts[s as usize]);
                    self.trade_posts_on_map(s) + gone < TRADE_POSTS
                })
            })
            .collect()
    }

    /// Law 11.5.6.II–III. Senza guerrieri nella riserva si piazza solo la stazione (1.5.4).
    fn establish(&mut self, player: usize, clearing: usize) {
        let Some(ruler) = self.ruler(clearing) else {
            unreachable!("stazione in una radura che nessuno governa");
        };
        self.riverfolk_mut(player).funds[ruler] -= TRADE_POST_COST;
        let garrison = self.warrior_supply(player).min(1) as u8;
        self.board[clearing].tokens.push(Token {
            owner: player,
            kind: TokenKind::TradePost,
        });
        self.board[clearing].warriors[player] += garrison;
        self.score(player, TRADE_POST_VP);
    }

    /// Law 11.5.3: un fondo per icona, sugli spazi vuoti del tracciato del suo seme.
    pub(crate) fn riverfolk_can_pay(&self, player: usize, cost: &[Suit]) -> bool {
        let need = |s: Suit| cost.iter().filter(|&&c| c == s).count();
        let free = SUITS.map(|s| self.free_track(player, s));
        usize::from(self.total_funds(player)) >= cost.len()
            && free.iter().sum::<usize>() >= cost.len()
            && SUITS.into_iter().all(|s| free[s as usize] >= need(s))
    }

    /// Law 11.5: azioni che si possono pagare e compiere ora.
    pub(crate) fn riverfolk_daylight_buttons(&self, player: usize) -> Vec<Button> {
        let mut buttons = Vec::new();
        if self.total_funds(player) > 0 {
            if self.can_move(player) {
                buttons.push(Button::Move);
            }
            if self.can_battle(player) {
                buttons.push(Button::Battle);
            }
            if !(self.deck.is_empty() && self.discard.is_empty()) {
                buttons.push(Button::DrawCard);
            }
            if !self.recruiting_funds(player).is_empty()
                && !self.river_placements(player).is_empty()
            {
                buttons.push(Button::Recruit);
            }
            if !self.trade_post_clearings(player).is_empty() {
                buttons.push(Button::TradePost);
            }
        }
        if !self.craftable(player).is_empty() {
            buttons.push(Button::Craft);
        }
        buttons
    }

    pub(crate) fn riverfolk_daylight(&mut self, player: usize, button: Button) -> bool {
        // prima si impegna il fondo, poi l'azione (in pila sotto)
        let action = match button {
            Button::Move => Step::MoveOrigin {
                player,
                optional: false,
            },
            Button::Battle => Step::BattleClearing { attacker: player },
            Button::DrawCard => Step::Draw { player, n: 1 },
            Button::Recruit => {
                self.push_riverfolk(player, RiverfolkStep::Recruit);
                self.push_riverfolk(player, RiverfolkStep::SpendToRecruit);
                return true;
            }
            Button::TradePost => {
                self.push_riverfolk(player, RiverfolkStep::TradePost);
                return true;
            }
            Button::Craft => {
                self.push_riverfolk(player, RiverfolkStep::CraftCard);
                return true;
            }
            _ => return false,
        };
        self.stack.push(action);
        self.push_riverfolk(player, RiverfolkStep::Commit);
        true
    }

    /// Law 11.6: scarto fino a cinque, poi i prezzi.
    pub(crate) fn riverfolk_evening(&mut self, player: usize) {
        self.push_prices(player);
        self.stack.push(Step::DiscardDown { player });
    }

    /// Law 11.2.5.I: la stazione tolta esce dalla partita e la Compagnia perde metà dei Fondi.
    pub(crate) fn trade_post_removed(&mut self, player: usize, clearing: usize) {
        if let Some(suit) = self.map.clearings[clearing].suit {
            self.riverfolk_mut(player).lost_posts[suit as usize] += 1;
        }
        self.push_riverfolk(player, RiverfolkStep::Disruption { left: None });
    }

    /// Law 11.2.6: all'inizio dell'Alba degli altri si possono comprare servizi: uno, più uno per
    /// ogni radura con una stazione e pezzi del compratore.
    pub(crate) fn offer_services(&mut self, buyer: usize) {
        if self.seat_of(Faction::Riverfolk).is_none_or(|r| r == buyer) {
            return;
        }
        let markets = (0..self.board.len())
            .filter(|&c| self.has_trade_post(c) && self.has_pieces(buyer, c))
            .count();
        let left = 1 + markets as u8;
        self.push_riverfolk(buyer, RiverfolkStep::Services { left });
    }

    /// Quello che il compratore può ancora pagare: guerrieri della riserva, o per il Vagabondo
    /// (11.2.6.III) oggetti da esaurire.
    fn purse(&self, buyer: usize) -> usize {
        if self.players[buyer].faction == Faction::Vagabond {
            let ready = self.vagabond(buyer).ready_slots();
            return ready.iter().map(|&(_, _, n)| usize::from(n)).sum();
        }
        self.warrior_supply(buyer)
    }

    fn services_menu(&self, buyer: usize, left: u8) -> Vec<Button> {
        let mut menu = vec![Button::EndServices];
        let Some(company) = self.seat_of(Faction::Riverfolk) else {
            return menu;
        };
        let purse = self.purse(buyer);
        let t = &self.turn_state;
        for (service, button, offered) in [
            // Law 11.2.7.I: la carta si può ricomprare; gli altri servizi durano tutto il turno
            (
                Service::HandCard,
                Button::BuyCard,
                !self.players[company].hand.is_empty(),
            ),
            (
                Service::Riverboats,
                Button::BuyRiverboats,
                !t.riverboats && !self.map.rivers.is_empty(),
            ),
            // Law 11.2.7.IIIb: niente mercenari per il Vagabondo
            (
                Service::Mercenaries,
                Button::BuyMercenaries,
                !t.mercenaries && self.players[buyer].faction != Faction::Vagabond,
            ),
        ] {
            let price = usize::from(self.riverfolk(company).prices[service as usize]);
            if left > 0 && offered && price <= purse {
                menu.push(button);
            }
        }
        menu
    }

    /// Law 11.2.6.I, 11.2.6.III: paga, poi riceve il servizio.
    fn buy(&mut self, buyer: usize, service: Service) {
        let Some(company) = self.seat_of(Faction::Riverfolk) else {
            return;
        };
        match service {
            Service::HandCard => self.push_riverfolk(buyer, RiverfolkStep::BuyCard),
            Service::Riverboats => self.turn_state.riverboats = true,
            Service::Mercenaries => self.turn_state.mercenaries = true,
        }
        let price = self.riverfolk(company).prices[service as usize];
        if self.players[buyer].faction == Faction::Vagabond {
            self.push_riverfolk(buyer, RiverfolkStep::PayItems { left: price });
        } else {
            self.riverfolk_mut(company).payments[buyer] += price;
        }
    }

    /// Law 11.2.6.III: per ogni oggetto esaurito la Compagnia mette un suo guerriero, se ne ha.
    fn pay_from_company_supply(&mut self) {
        if let Some(company) = self.seat_of(Faction::Riverfolk) {
            if self.warrior_supply(company) > 0 {
                self.riverfolk_mut(company).payments[company] += 1;
            }
        }
    }

    /// Voci globali della Compagnia: la plancia è pubblica. `p0` è chi osserva, come altrove.
    pub(crate) fn riverfolk_feature_names() -> Vec<String> {
        let mut names = Vec::new();
        for r in 0..MAX_PLAYERS {
            for box_name in ["payments", "funds", "committed", "tracks"] {
                names.push(format!("riverfolk:{box_name}:p{r}"));
            }
        }
        for prefix in ["crafted_on", "lost_posts"] {
            names.extend(SUITS.map(|s| format!("riverfolk:{prefix}:{s:?}")));
        }
        names.extend(SERVICES.map(|s| format!("riverfolk:price:{s:?}")));
        names.push("riverfolk:riverboats".to_string());
        names.push("riverfolk:mercenaries".to_string());
        names
    }

    pub(crate) const RIVERFOLK_FEATURES: usize = 4 * MAX_PLAYERS + 2 * SUITS.len() + 3 + 2;

    pub(crate) fn encode_riverfolk(&self, f: &mut Features, viewer: usize) {
        let Some(player) = self.seat_of(Faction::Riverfolk) else {
            f.skip(Self::RIVERFOLK_FEATURES);
            return;
        };
        let r = self.riverfolk(player);
        let n = self.players.len();
        for rel in 0..MAX_PLAYERS {
            if rel >= n {
                f.skip(4);
                continue;
            }
            let owner = (viewer + rel) % n;
            let tracks: u8 = r.tracks.iter().map(|t| t[owner]).sum();
            for count in [
                r.payments[owner],
                r.funds[owner],
                r.committed[owner],
                tracks,
            ] {
                f.push(f32::from(count) / 10.0);
            }
        }
        for track in r.tracks {
            f.push(f32::from(track.iter().sum::<u8>()) / 3.0);
        }
        for lost in r.lost_posts {
            f.push(f32::from(lost) / 3.0);
        }
        for price in r.prices {
            f.push(f32::from(price) / 4.0);
        }
        f.flag(self.turn_state.riverboats);
        f.flag(self.turn_state.mercenaries);
    }
}

#[cfg(test)]
mod tests {
    use super::{RiverfolkStep, SERVICES};
    use crate::board::{Piece, Token, TokenKind};
    use crate::cards::{CardId, Item};
    use crate::factions::Faction;
    use crate::map::Suit;
    use crate::state::{Action, Button, ChanceOutcome, GameState, Pending, Question, Step};
    use crate::testutil::{bare_table, give, new_game_on};

    // Mappa Autunno: fiume 1-3-6-9-11; 0 volpe, 1 e 3 coniglio, 2, 4, 6, 9 topo, 5 volpe,
    // 11 coniglio (data/maps/fall.json)
    const BUYER: usize = 0;
    const COMPANY: usize = 1;

    fn table(factions: &[Faction]) -> GameState {
        let mut g = bare_table(factions, COMPANY);
        g.riverfolk_mut(COMPANY).prices = [2, 1, 3];
        g
    }

    /// Generic, Compagnia, Generic; tocca alla Compagnia.
    fn company() -> GameState {
        table(&[Faction::Generic, Faction::Riverfolk, Faction::Generic])
    }

    fn post(g: &mut GameState, clearing: usize) {
        g.board[clearing].tokens.push(Token {
            owner: COMPANY,
            kind: TokenKind::TradePost,
        });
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

    /// Inizio dell'Alba di `player`, col resto del turno in pila.
    fn birdsong(g: &mut GameState, player: usize) {
        g.current = player;
        g.stack = vec![Step::Turn];
        g.refresh();
    }

    #[test]
    fn setup_on_the_river_then_payments_and_prices() {
        // Law 11.3.2–11.3.5
        let mut g = new_game_on("fall", &[Faction::Riverfolk, Faction::Alliance], 2).unwrap();
        let outcome = g.sample_chance().unwrap();
        g.resolve_chance(outcome).unwrap();
        for c in [1, 1, 9, 11] {
            assert_eq!(
                g.pending(),
                &Pending::Decision {
                    player: 0,
                    question: Question::Clearing(vec![1, 3, 6, 9, 11])
                }
            );
            g.apply(Action::Clearing(c)).unwrap();
        }
        assert_eq!((g.board[1].warriors[0], g.board[9].warriors[0]), (2, 1));
        assert_eq!(g.riverfolk(0).payments[0], 3);
        assert_eq!(g.warrior_supply(0), 15 - 7);
        for price in [4, 1, 2] {
            assert_eq!(
                g.legal_actions(),
                (1..=4).map(Action::Number).collect::<Vec<_>>()
            );
            g.apply(Action::Number(price)).unwrap();
        }
        assert_eq!(g.riverfolk(0).prices, [4, 1, 2]);
        // Law 11.2.3: la mano è scoperta
        assert_eq!(g.known_by(0, 1), g.hand(0));
        assert_eq!(g.hand(0).len(), 3);
    }

    #[test]
    fn birdsong_protects_scores_and_gathers() {
        // Law 11.4: due guerrieri se i Pagamenti sono vuoti, un punto ogni due Fondi, poi tutto
        // nei Fondi
        let gathered = |posts: bool, payments: u8| {
            let mut g = company();
            let r = g.riverfolk_mut(COMPANY);
            r.payments[0] = payments;
            r.funds = [2, 1, 2, 0, 0];
            r.committed[2] = 1;
            r.tracks[0][1] = 1;
            if posts {
                post(&mut g, 0);
            }
            birdsong(&mut g, COMPANY);
            let r = g.riverfolk(COMPANY).clone();
            assert_eq!(r.payments.iter().chain(&r.committed).sum::<u8>(), 0);
            assert_eq!(r.tracks[0], [0; 5]);
            (r.funds, g.vp(COMPANY))
        };
        assert_eq!(gathered(true, 3), ([5, 2, 3, 0, 0], 2));
        // Law 11.4.2: senza stazioni sulla mappa niente Dividendi; 11.4.1: Pagamenti vuoti
        assert_eq!(gathered(false, 0), ([2, 4, 3, 0, 0], 0));
    }

    #[test]
    fn services_are_sold_at_the_start_of_the_other_birdsongs() {
        // Law 11.2.6: uno, più uno per radura con stazione e pezzi del compratore
        let mut g = company();
        post(&mut g, 0);
        g.board[0].warriors[BUYER] = 1;
        post(&mut g, 2); // qui il compratore non ha pezzi
        let sold = give(&mut g, COMPANY, "fox_anvil");
        give(&mut g, COMPANY, "mouse_sword");
        birdsong(&mut g, BUYER);
        assert_eq!(
            buttons(&g),
            vec![
                Button::EndServices,
                Button::BuyCard,
                Button::BuyRiverboats,
                Button::BuyMercenaries
            ]
        );
        let supply = g.warrior_supply(BUYER);
        press(&mut g, Button::BuyCard);
        g.apply(Action::Card(sold)).unwrap();
        // Law 11.2.6.I: i guerrieri pagati escono dalla riserva del compratore
        assert_eq!(g.riverfolk(COMPANY).payments[BUYER], 2);
        assert_eq!(g.warrior_supply(BUYER), supply - 2);
        assert_eq!(g.hand(BUYER), &[sold]);
        assert_eq!(g.known_by(BUYER, 2), vec![sold]);
        press(&mut g, Button::BuyRiverboats);
        assert!(g.turn_state.riverboats);
        // finiti i due servizi si passa oltre
        assert!(!matches!(g.stack.last(), Some(Step::Riverfolk { .. })));
        // la Compagnia non compra da sé
        birdsong(&mut g, COMPANY);
        assert!(!g.stack.iter().any(|s| matches!(
            s,
            Step::Riverfolk {
                step: RiverfolkStep::Services { .. },
                ..
            }
        )));
    }

    #[test]
    fn a_service_needs_enough_warriors_in_supply() {
        // Law 11.2.6.I: Generic ha 25 guerrieri
        let mut g = company();
        give(&mut g, COMPANY, "fox_anvil");
        g.board[5].warriors[BUYER] = 24;
        birdsong(&mut g, BUYER);
        assert_eq!(
            buttons(&g),
            vec![Button::EndServices, Button::BuyRiverboats]
        );
        g.board[5].warriors[BUYER] = 25;
        birdsong(&mut g, BUYER);
        assert!(!matches!(g.stack.last(), Some(Step::Riverfolk { .. })));
    }

    #[test]
    fn the_vagabond_pays_with_items_and_hires_nobody() {
        // Law 11.2.6.III, 11.2.7.IIIb
        let mut g = table(&[Faction::Vagabond, Faction::Riverfolk, Faction::Generic]);
        let v = g.vagabond_mut(0);
        v.pawn = Some(0);
        v.items = Default::default();
        for item in [Item::Sword, Item::Boot, Item::Torch] {
            v.add_item(item, crate::factions::vagabond::ItemState::READY);
        }
        let sold = give(&mut g, COMPANY, "fox_anvil");
        birdsong(&mut g, 0);
        assert_eq!(
            buttons(&g),
            vec![Button::EndServices, Button::BuyCard, Button::BuyRiverboats]
        );
        press(&mut g, Button::BuyCard);
        for left in [3, 2] {
            assert_eq!(g.legal_actions().len(), left);
            g.apply(g.legal_actions()[0]).unwrap();
        }
        assert_eq!(g.riverfolk(COMPANY).payments[COMPANY], 2);
        // una sola carta in vendita: non si chiede
        assert_eq!(g.hand(0), &[sold]);
    }

    #[test]
    fn the_company_swims_without_ruling() {
        // Law 11.2.2: lungo il fiume senza governare, sui sentieri come tutti
        let mut g = company();
        g.board[1].warriors = [3, 1, 0, 0, 0];
        assert_eq!(g.move_destinations(COMPANY, 1), vec![3]);
        assert_eq!(g.move_destinations(0, 1), vec![0, 2]);
        g.board[1].warriors[COMPANY] = 4;
        assert_eq!(g.move_destinations(COMPANY, 1), vec![0, 2, 3]);
    }

    #[test]
    fn the_network_sees_the_rivers_when_the_company_plays() {
        let river = |g: &GameState| g.node_adjacency()[3 * 22 * 22 + 22 + 3];
        assert_eq!(river(&company()), 1.0);
        let without = bare_table(&[Faction::Generic, Faction::Generic], 0);
        assert_eq!(river(&without), 0.0);
    }

    #[test]
    fn riverboats_make_rivers_paths_until_the_end_of_the_turn() {
        // Law 11.2.7.II: anche per l'adiacenza, ma bisogna governare come sui sentieri
        let mut g = company();
        g.board[1].warriors = [1, 0, 0, 0, 0];
        g.board[6].warriors = [1, 0, 2, 0, 0];
        g.current = BUYER;
        g.turn_state.riverboats = true;
        assert_eq!(g.move_destinations(BUYER, 1), vec![0, 2, 3]);
        assert!(g.move_destinations(BUYER, 6).is_empty());
        assert!(g.adjacent_to(BUYER, 1).any(|c| c == 3));
        assert!(!g.adjacent_to(2, 1).any(|c| c == 3));
        birdsong(&mut g, 2);
        assert!(!g.turn_state.riverboats);
    }

    #[test]
    fn mercenaries_rule_and_fight_only_after_birdsong() {
        // Law 11.2.7.III
        let mut g = company();
        g.current = BUYER;
        g.turn_state.mercenaries = true;
        g.board[0].warriors = [1, 2, 2, 0, 0];
        g.board[5].warriors = [0, 1, 0, 0, 0];
        g.board[7].warriors = [0, 1, 1, 0, 0];
        assert_eq!((g.ruler(0), g.ruler(5)), (None, Some(COMPANY)));
        assert_eq!(g.battle_clearings(BUYER), vec![0]);
        g.turn_state.daylight = true;
        assert_eq!((g.ruler(0), g.ruler(5)), (Some(BUYER), Some(BUYER)));
        // anche solo con mercenari, ma non contro la Compagnia
        assert_eq!(g.battle_clearings(BUYER), vec![0, 7]);
        assert_eq!(g.battle_defenders(BUYER, 0), vec![COMPANY, 2]);
        assert_eq!(g.battle_defenders(BUYER, 7), vec![2]);
        // non si muovono, e non sono nemici da togliere con un Favore
        assert_eq!(g.move_origins(BUYER), vec![0]);
        g.remove_enemy_pieces(BUYER, 0, false);
        assert_eq!(g.board[0].warriors, [1, 2, 0, 0, 0]);
    }

    #[test]
    fn mercenaries_share_the_hits() {
        // Law 11.2.7.IIIa: il colpo dispari ai propri guerrieri
        let fight = |own: u8, hired: u8, defender: usize, dice: [u8; 2]| {
            let mut g = company();
            g.current = BUYER;
            g.turn_state.mercenaries = true;
            g.turn_state.daylight = true;
            g.stack.push(Step::Daylight);
            g.board[0].warriors = [own, hired, 3, 0, 0];
            g.begin_battle(BUYER, defender, 0, None);
            g.refresh();
            g.resolve_chance(ChanceOutcome::Dice(dice)).unwrap();
            g.board[0].warriors
        };
        assert_eq!(fight(2, 1, 2, [3, 3]), [0, 0, 0, 0, 0]);
        assert_eq!(fight(3, 3, 2, [3, 3]), [1, 2, 0, 0, 0]);
        assert_eq!(fight(1, 3, 2, [1, 1]), [0, 3, 2, 0, 0]);
        // senza guerrieri propri i colpi li prendono i mercenari
        assert_eq!(fight(0, 2, 2, [2, 1]), [0, 1, 1, 0, 0]);
        // contro la Compagnia combattono per lei
        assert_eq!(fight(2, 3, COMPANY, [3, 1]), [1, 1, 3, 0, 0]);
    }

    #[test]
    fn committed_funds_pay_for_actions() {
        // Law 11.5.1–11.5.2, 11.5.4: di chi è il fondo lo sceglie la Compagnia
        let mut g = company();
        g.riverfolk_mut(COMPANY).funds = [1, 0, 1, 0, 0];
        g.board[1].warriors[COMPANY] = 2;
        g.start(Step::Daylight);
        assert_eq!(
            buttons(&g),
            vec![
                Button::EndDaylight,
                Button::Move,
                Button::DrawCard,
                Button::Recruit
            ]
        );
        press(&mut g, Button::Move);
        assert_eq!(
            g.legal_actions(),
            vec![Action::Player(0), Action::Player(2)]
        );
        g.apply(Action::Player(2)).unwrap();
        assert_eq!(g.riverfolk(COMPANY).committed, [0, 0, 1, 0, 0]);
        g.apply(Action::Clearing(1)).unwrap();
        g.apply(Action::Clearing(3)).unwrap();
        g.apply(Action::Number(1)).unwrap();
        assert_eq!(g.board[3].warriors[COMPANY], 1);
        press(&mut g, Button::DrawCard);
        assert_eq!(g.hand(COMPANY).len(), 1);
        assert_eq!(g.known_by(COMPANY, 0), g.hand(COMPANY));
        // finiti i Fondi, finite le azioni
        assert_eq!(buttons(&g), vec![Button::EndDaylight]);
    }

    #[test]
    fn recruiting_spends_a_fund_and_returns_it() {
        // Law 11.5, 11.5.5: il guerriero speso torna al proprietario
        let mut g = company();
        g.riverfolk_mut(COMPANY).funds = [1, 0, 0, 0, 0];
        let supply = g.warrior_supply(0);
        g.start(Step::Daylight);
        press(&mut g, Button::Recruit);
        g.apply(Action::Clearing(6)).unwrap();
        assert_eq!(g.board[6].warriors[COMPANY], 1);
        assert_eq!(g.warrior_supply(0), supply + 1);
        // riserva vuota: solo un fondo proprio libera il guerriero da piazzare
        let mut g = company();
        g.board[5].warriors[COMPANY] = 14;
        g.riverfolk_mut(COMPANY).funds = [1, 1, 0, 0, 0];
        assert_eq!(g.recruiting_funds(COMPANY), vec![COMPANY]);
    }

    #[test]
    fn trade_posts_cost_two_funds_of_the_ruler() {
        // Law 11.5.6
        let mut g = company();
        g.riverfolk_mut(COMPANY).funds = [2, 1, 1, 0, 0];
        g.board[0].warriors[0] = 1;
        g.board[1].warriors[COMPANY] = 1; // un solo fondo proprio
        g.board[2].warriors[2] = 1;
        g.start(Step::Daylight);
        press(&mut g, Button::TradePost);
        // una sola radura possibile
        assert_eq!(g.board[0].tokens[0].kind, TokenKind::TradePost);
        assert_eq!(g.board[0].warriors[COMPANY], 1);
        assert_eq!(g.riverfolk(COMPANY).funds, [0, 1, 1, 0, 0]);
        assert_eq!(g.vp(COMPANY), 2);
        assert!(!buttons(&g).contains(&Button::TradePost));
        // Law 11.3.3: tre stazioni per seme, contando quelle tolte dalla partita
        g.riverfolk_mut(COMPANY).funds[0] = 2;
        g.board[5].warriors[0] = 1; // volpe
        assert_eq!(g.trade_post_clearings(COMPANY), vec![5]);
        g.riverfolk_mut(COMPANY).lost_posts[Suit::Fox as usize] = 2;
        assert!(g.trade_post_clearings(COMPANY).is_empty());
    }

    #[test]
    fn a_lost_trade_post_costs_half_of_the_funds() {
        // Law 11.2.5.I: metà arrotondata per eccesso, e la stazione esce dalla partita
        let mut g = company();
        g.stack.push(Step::Daylight);
        g.riverfolk_mut(COMPANY).funds = [2, 1, 2, 0, 0];
        post(&mut g, 0);
        g.remove_piece(0, COMPANY, 0, Piece::Token(TokenKind::TradePost));
        g.refresh();
        for owner in [0, 0, 2] {
            g.apply(Action::Player(owner)).unwrap();
        }
        assert_eq!(g.riverfolk(COMPANY).funds, [0, 1, 1, 0, 0]);
        assert_eq!(g.riverfolk(COMPANY).lost_posts, [1, 0, 0]);
        assert_eq!(g.vp(0), 1);
        assert!(matches!(g.stack.last(), Some(Step::Daylight)));
        // Fondi vuoti: niente da togliere
        g.riverfolk_mut(COMPANY).funds = [0; 5];
        post(&mut g, 1);
        g.remove_piece(0, COMPANY, 1, Piece::Token(TokenKind::TradePost));
        g.refresh();
        assert!(matches!(g.stack.last(), Some(Step::Daylight)));
    }

    #[test]
    fn crafting_fills_the_empty_spaces_of_the_tracks() {
        // Law 11.2.1, 11.5.3
        let mut g = company();
        let anvil = give(&mut g, COMPANY, "fox_anvil"); // una volpe
        let steel = give(&mut g, COMPANY, "fox_foxfolksteel"); // due volpi
        g.riverfolk_mut(COMPANY).funds = [2, 0, 1, 0, 0];
        assert!(g.craftable(COMPANY).is_empty());
        post(&mut g, 0);
        assert_eq!(g.craftable(COMPANY), vec![anvil]);
        // lo spazio di una stazione tolta dalla partita resta vuoto
        g.riverfolk_mut(COMPANY).lost_posts[Suit::Fox as usize] = 1;
        assert_eq!(g.craftable(COMPANY), vec![anvil, steel]);
        g.start(Step::Daylight);
        press(&mut g, Button::Craft);
        g.apply(Action::Card(steel)).unwrap();
        press(&mut g, Button::Craft);
        g.apply(Action::Player(0)).unwrap();
        g.apply(Action::Player(2)).unwrap();
        assert_eq!(g.items(COMPANY), &[Item::Sword]);
        assert_eq!(g.vp(COMPANY), 2);
        assert_eq!(g.riverfolk(COMPANY).tracks[0], [1, 0, 1, 0, 0]);
        // tracciato pieno
        assert!(g.craftable(COMPANY).is_empty());
    }

    #[test]
    fn any_suit_icons_choose_the_track() {
        // Law 4.1.1: Royal Claim costa quattro icone qualsiasi
        let mut g = company();
        let claim = give(&mut g, COMPANY, "bird_royalclaim");
        for c in [0, 5, 1, 2] {
            post(&mut g, c);
        }
        g.riverfolk_mut(COMPANY).funds = [4, 0, 0, 0, 0];
        g.start(Step::Daylight);
        press(&mut g, Button::Craft);
        press(&mut g, Button::Craft);
        assert_eq!(
            g.legal_actions(),
            vec![
                Action::Suit(Suit::Fox),
                Action::Suit(Suit::Rabbit),
                Action::Suit(Suit::Mouse)
            ]
        );
        g.apply(Action::Suit(Suit::Rabbit)).unwrap();
        g.apply(Action::Suit(Suit::Mouse)).unwrap();
        // restano due spazi volpe: non si chiede altro
        assert_eq!(g.crafted(COMPANY), &[claim]);
        assert_eq!(g.riverfolk(COMPANY).tracks.map(|t| t[0]), [2, 1, 1]);
    }

    #[test]
    fn an_export_gives_a_payment_instead_of_the_benefit() {
        // Law 11.5.3.I
        let mut g = company();
        let anvil = give(&mut g, COMPANY, "fox_anvil");
        post(&mut g, 0);
        g.riverfolk_mut(COMPANY).funds = [1, 0, 0, 0, 0];
        g.start(Step::Daylight);
        press(&mut g, Button::Craft);
        press(&mut g, Button::Export);
        assert!(g.items(COMPANY).is_empty() && g.vp(COMPANY) == 0);
        assert_eq!(g.discard().last(), Some(&anvil));
        assert_eq!(g.riverfolk(COMPANY).payments[COMPANY], 1);
    }

    #[test]
    fn evening_discards_then_sets_the_prices() {
        // Law 11.6
        let mut g = company();
        let extra: Vec<CardId> = [
            "fox_anvil",
            "mouse_sword",
            "bunny_cobbler",
            "bird_sappers",
            "bird_armorers",
            "mouse_crossbow",
        ]
        .map(|k| give(&mut g, COMPANY, k))
        .to_vec();
        g.stack.push(Step::Daylight);
        g.start(Step::Evening);
        g.apply(Action::Card(extra[0])).unwrap();
        for service in SERVICES {
            assert!(matches!(
                g.stack.last(),
                Some(Step::Riverfolk { step: RiverfolkStep::SetPrice(s), .. }) if *s == service
            ));
            g.apply(Action::Number(4)).unwrap();
        }
        assert_eq!(g.riverfolk(COMPANY).prices, [4, 4, 4]);
    }

    #[test]
    fn a_random_card_taken_from_the_company_is_seen_by_all() {
        // Law 11.2.3
        let mut g = company();
        let anvil = give(&mut g, COMPANY, "fox_anvil");
        g.steal_card(0, COMPANY, 0, true);
        assert_eq!(g.known_by(0, 2), vec![anvil]);
    }

    #[test]
    fn on_the_lake_ferry_or_swim() {
        // Law M.3.5: "you may move": chi nuota può anche prendere il Traghetto, se governa
        let mut g = new_game_on("lake", &[Faction::Generic, Faction::Riverfolk], 2).unwrap();
        while matches!(g.pending(), Pending::Chance(_)) {
            let outcome = g.sample_chance().unwrap();
            g.resolve_chance(outcome).unwrap();
        }
        g.stack = vec![Step::Turn, Step::Daylight];
        g.current = 1;
        let (ferry, coast) = (g.map.ferry.unwrap(), g.map.coastal.clone());
        let to = *coast.iter().find(|&&c| c != ferry).unwrap();
        g.board[ferry].warriors[1] = 2;
        let hand = g.hand(1).len();
        let go = |g: &GameState, choice: Option<Button>| {
            let mut g = g.clone();
            g.start(Step::MoveDestination {
                player: 1,
                from: ferry,
            });
            g.apply(Action::Clearing(to)).unwrap();
            g.apply(Action::Number(1)).unwrap();
            if let Some(choice) = choice {
                assert_eq!(buttons(&g), vec![Button::TakeFerry, Button::Swim]);
                press(&mut g, choice);
            }
            assert_eq!(g.board[to].warriors[1], 1);
            (g.map.ferry, g.hand(1).len() - hand)
        };
        assert_eq!(go(&g, Some(Button::TakeFerry)), (Some(to), 1));
        assert_eq!(go(&g, Some(Button::Swim)), (Some(ferry), 0));
        // senza governare si può solo nuotare
        g.board[ferry].warriors[0] = 5;
        assert_eq!(go(&g, None), (Some(ferry), 0));
    }

    #[test]
    fn everything_on_the_board_of_the_company_is_observed() {
        let g = company();
        let observed = |change: &dyn Fn(&mut GameState)| {
            let mut h = g.clone();
            change(&mut h);
            for viewer in 0..3 {
                assert_ne!(g.observe(viewer), h.observe(viewer));
            }
        };
        observed(&|h| h.riverfolk_mut(COMPANY).payments[2] = 1);
        observed(&|h| h.riverfolk_mut(COMPANY).funds[0] = 1);
        observed(&|h| h.riverfolk_mut(COMPANY).committed[1] = 1);
        observed(&|h| h.riverfolk_mut(COMPANY).tracks[2][0] = 1);
        observed(&|h| h.riverfolk_mut(COMPANY).lost_posts[1] = 1);
        observed(&|h| h.riverfolk_mut(COMPANY).prices[1] = 4);
        observed(&|h| h.turn_state.riverboats = true);
        observed(&|h| h.turn_state.mercenaries = true);
        observed(&|h| post(h, 4));
    }
}
