//! Alleanza dei Boschi (Law 8). Le domande sono passi della pila in `state.rs` (`Alliance*`,
//! `Supporter*`).

use crate::board::{BuildingKind, Piece, Token, TokenKind, MAX_PLAYERS};
use crate::cards::CardId;
use crate::factions::{Faction, FactionState};
use crate::map::Suit;
use crate::state::{Button, GameState, Step};

/// Law 8.3.1: guerrieri dell'Alleanza (ufficiali compresi).
const WARRIORS: usize = 10;
/// Law 8.2.5: segnalini Simpatia.
pub(crate) const SYMPATHY: usize = 10;
/// Law 8.4.2.II, 8.4.2.III: costo in sostenitori e punti di ogni spazio del tracciato Simpatia,
/// dal primo segnalino piazzato all'ultimo (plancia della fazione).
const SYMPATHY_COST: [u8; SYMPATHY] = [1, 1, 1, 2, 2, 2, 3, 3, 3, 3];
const SYMPATHY_VP: [u32; SYMPATHY] = [1, 1, 1, 2, 2, 3, 4, 4, 4, 4];
/// Punti che il gioco digitale dà alla n-esima Simpatia: quelli della casella n-1 della plancia,
/// 0 alla prima (T4.10, 73.497 piazzamenti nei log dell'oracolo, nessuna eccezione). Solo con
/// `digital_sympathy_vp`.
const SYMPATHY_VP_DIGITAL: [u32; SYMPATHY] = [0, 1, 1, 1, 2, 2, 3, 4, 4, 4];
/// Law 8.4.1.II: sostenitori spesi per una Rivolta.
pub(crate) const REVOLT_COST: u8 = 2;
/// Law 8.4.2.II.a: guerrieri di un altro giocatore che fanno scattare la Legge Marziale.
pub(crate) const MARTIAL_LAW_WARRIORS: u8 = 3;
/// Law 8.3.4: sostenitori iniziali.
pub(crate) const STARTING_SUPPORTERS: u8 = 3;
/// Law 8.2.3.I: sostenitori al massimo senza Basi sulla mappa.
const SUPPORTER_LIMIT: usize = 5;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct AllianceState {
    /// Law 8.2.3: pila dei Sostenitori, coperta (la vede solo l'Alleanza).
    pub(crate) supporters: Vec<CardId>,
    /// Law 8.4.1.III, 8.5.3: guerrieri nel riquadro degli Ufficiali.
    pub(crate) officers: u8,
}

impl GameState {
    pub(crate) fn alliance(&self, player: usize) -> &AllianceState {
        let Some(a) = self.players[player].state.alliance() else {
            unreachable!("stato dell'Alleanza chiesto per un'altra fazione");
        };
        a
    }

    pub(crate) fn alliance_mut(&mut self, player: usize) -> &mut AllianceState {
        let FactionState::Alliance(a) = &mut self.players[player].state else {
            unreachable!("stato dell'Alleanza chiesto per un'altra fazione");
        };
        a
    }

    /// Law 8.2.3: i Sostenitori dell'Alleanza (vuoto per le altre fazioni).
    pub fn supporters(&self, player: usize) -> &[CardId] {
        self.players[player]
            .state
            .alliance()
            .map_or(&[], |a| &a.supporters)
    }

    /// Law 8.4.1.III, 8.5.3: ufficiali dell'Alleanza (0 per le altre fazioni).
    pub fn officers(&self, player: usize) -> u8 {
        self.players[player]
            .state
            .alliance()
            .map_or(0, |a| a.officers)
    }

    pub(crate) fn bases_on_map(&self, player: usize) -> usize {
        self.board
            .iter()
            .flat_map(|c| &c.buildings)
            .filter(|b| b.owner == player && matches!(b.kind, BuildingKind::Base(_)))
            .count()
    }

    /// Law 8.2.3.I: senza Basi sulla mappa la pila tiene al massimo cinque carte; una carta in
    /// più va negli scarti.
    pub(crate) fn gain_supporter(&mut self, player: usize, card: CardId) {
        if self.bases_on_map(player) == 0 && self.supporters(player).len() >= SUPPORTER_LIMIT {
            self.discard_card(card);
        } else {
            self.alliance_mut(player).supporters.push(card);
        }
    }

    /// Law 1.5.3: guerrieri nella riserva (né sulla mappa né ufficiali).
    pub(crate) fn alliance_warrior_supply(&self, player: usize) -> usize {
        let on_map: usize = self
            .board
            .iter()
            .map(|c| usize::from(c.warriors[player]))
            .sum();
        WARRIORS.saturating_sub(on_map + usize::from(self.alliance(player).officers))
    }

    pub(crate) fn sympathy_on_map(&self, player: usize) -> usize {
        (0..self.board.len())
            .filter(|&c| self.sympathetic(player, c))
            .count()
    }

    /// Law 8.2.5.II: radura con un segnalino Simpatia dell'Alleanza `player`.
    pub(crate) fn sympathetic(&self, player: usize, clearing: usize) -> bool {
        self.board[clearing]
            .tokens
            .iter()
            .any(|t| t.owner == player && t.kind == TokenKind::Sympathy)
    }

    /// Sostenitori che si possono spendere per la radura: del suo seme o uccelli (Law 2.1.1).
    pub(crate) fn matching_supporters(&self, player: usize, clearing: usize) -> Vec<CardId> {
        let suit = self.map.clearings[clearing].suit;
        self.supporters(player)
            .iter()
            .copied()
            .filter(|&id| {
                let s = self.cards.cards[usize::from(id)].suit;
                s == Suit::Bird || Some(s) == suit
            })
            .collect()
    }

    /// Sostenitori tra cui scegliere il prossimo da spendere; vuoto se la scelta non conta
    /// (si spendono tutti, o sono tutti copie della stessa carta).
    pub(crate) fn supporter_choices(
        &self,
        player: usize,
        clearing: usize,
        left: u8,
    ) -> Vec<CardId> {
        let cards = self.matching_supporters(player, clearing);
        let kind = |id: CardId| self.cards.cards[usize::from(id)].kind_index;
        let same = cards.windows(2).all(|w| kind(w[0]) == kind(w[1]));
        if cards.len() <= usize::from(left) || same {
            Vec::new()
        } else {
            cards
        }
    }

    /// Law 8.4.1.II, 8.4.2.II: un sostenitore speso va negli scarti.
    pub(crate) fn spend_supporter(&mut self, player: usize, card: CardId) {
        self.alliance_mut(player).supporters.retain(|&c| c != card);
        self.discard_card(card);
    }

    /// Spende `left` sostenitori senza chiedere (la scelta non conta).
    pub(crate) fn spend_supporters_auto(&mut self, player: usize, clearing: usize, left: u8) {
        let cards = self.matching_supporters(player, clearing);
        for card in cards.into_iter().take(usize::from(left)) {
            self.spend_supporter(player, card);
        }
    }

    /// Base del seme della radura, se è ancora sulla plancia (Law 8.4.1.I).
    fn base_in_supply(&self, player: usize, clearing: usize) -> Option<BuildingKind> {
        let suit = self.map.clearings[clearing].suit?;
        let base = BuildingKind::Base(suit);
        let on_map = self.board.iter().flat_map(|c| &c.buildings);
        (!on_map.clone().any(|b| b.owner == player && b.kind == base)).then_some(base)
    }

    /// Law 8.4.1.I: radure simpatetiche senza Base, del seme di una Base sulla plancia, con due
    /// sostenitori del seme. La Base va in uno spazio libero dopo aver tolto gli edifici nemici.
    /// Law V.6.2: non nella Terra bruciata, dove resta la Simpatia del partner di coalizione.
    pub(crate) fn revolt_options(&self, player: usize) -> Vec<usize> {
        (0..self.board.len())
            .filter(|&c| self.sympathetic(player, c) && !self.board[c].scorched)
            .filter(|&c| self.board[c].buildings_of(player) == 0)
            .filter(|&c| self.base_in_supply(player, c).is_some())
            .filter(|&c| {
                let slots = usize::from(self.map.clearings[c].slots);
                slots > usize::from(self.board[c].ruin)
            })
            .filter(|&c| self.matching_supporters(player, c).len() >= usize::from(REVOLT_COST))
            .collect()
    }

    /// Law 8.4.1.III: toglie tutti i pezzi nemici (un punto per edificio o segnalino, 3.2.1),
    /// piazza la Base, un guerriero per radura simpatetica del suo seme e un ufficiale.
    pub(crate) fn revolt(&mut self, player: usize, clearing: usize) {
        let Some(base) = self.base_in_supply(player, clearing) else {
            unreachable!("Rivolta offerta senza la Base del seme");
        };
        // Law 1.1.3 e 1.5.4: il danno al Vagabondo (9.2.3) in pila per primo, così arriva dopo
        // le altre reazioni (es. Ospedali da campo) qualunque sia il seggio, come nel gioco.
        // Glossario "Enemy": il partner di coalizione (9.2.8) non è nemico e resta intatto.
        for enemy in self.enemies(player) {
            self.full_removal(enemy, clearing);
        }
        for enemy in self.enemies(player) {
            let warriors = std::mem::take(&mut self.board[clearing].warriors[enemy]);
            if warriors > 0 {
                self.warriors_removed(enemy, clearing, warriors);
            }
            let c = &self.board[clearing];
            let buildings = c.buildings.iter().filter(|b| b.owner == enemy);
            let tokens = c.tokens.iter().filter(|t| t.owner == enemy);
            let pieces: Vec<Piece> = buildings
                .map(|b| Piece::Building(b.kind))
                .chain(tokens.map(|t| Piece::Token(t.kind)))
                .collect();
            for piece in pieces {
                self.remove_piece(player, enemy, clearing, piece);
            }
        }
        self.place_building(player, base, clearing);
        let suit = self.map.clearings[clearing].suit;
        let matching = (0..self.board.len())
            .filter(|&c| self.map.clearings[c].suit == suit && self.sympathetic(player, c))
            .count();
        let warriors = matching.min(self.alliance_warrior_supply(player));
        self.board[clearing].warriors[player] += warriors as u8;
        if self.alliance_warrior_supply(player) > 0 {
            self.alliance_mut(player).officers += 1;
        }
    }

    /// Law 8.4.2.II: costo della prossima Simpatia nella radura, con la Legge Marziale (a).
    pub(crate) fn spread_cost(&self, player: usize, clearing: usize) -> u8 {
        let base = SYMPATHY_COST[self.sympathy_on_map(player).min(SYMPATHY - 1)];
        let martial_law = (0..MAX_PLAYERS)
            .any(|p| p != player && self.board[clearing].warriors[p] >= MARTIAL_LAW_WARRIORS);
        base + u8::from(martial_law)
    }

    /// Law 8.4.2.I: radure non simpatetiche adiacenti a una simpatetica (qualsiasi se non ce
    /// ne sono), dove si può piazzare (6.2.2) e con abbastanza sostenitori del seme.
    pub(crate) fn spread_options(&self, player: usize) -> Vec<usize> {
        let on_map = self.sympathy_on_map(player);
        if on_map >= SYMPATHY {
            return Vec::new();
        }
        (0..self.board.len())
            .filter(|&c| !self.sympathetic(player, c) && self.can_place(player, c))
            .filter(|&c| {
                on_map == 0
                    || self.map.adjacent[c]
                        .iter()
                        .any(|&a| self.sympathetic(player, a))
            })
            .filter(|&c| {
                self.matching_supporters(player, c).len()
                    >= usize::from(self.spread_cost(player, c))
            })
            .collect()
    }

    /// T4.10: punti Simpatia come nel gioco digitale invece che dalla plancia (Law 8.4.2.III).
    /// Per replay, specchio e training da benchmark; il default resta la Law.
    pub fn set_digital_sympathy_vp(&mut self, on: bool) {
        self.digital_sympathy_vp = on;
    }

    pub fn digital_sympathy_vp(&self) -> bool {
        self.digital_sympathy_vp
    }

    /// Law 8.4.2.III: punti del prossimo segnalino Simpatia con `on_map` già sulla mappa (0 a
    /// tracciato vuoto).
    pub(crate) fn sympathy_vp(&self, on_map: usize) -> u32 {
        let track = if self.digital_sympathy_vp {
            &SYMPATHY_VP_DIGITAL
        } else {
            &SYMPATHY_VP
        };
        track.get(on_map).copied().unwrap_or(0)
    }

    /// Law 8.4.2.III, 8.6.1.IV: piazza un segnalino Simpatia e segna i punti dello spazio
    /// scoperto.
    pub(crate) fn place_sympathy(&mut self, player: usize, clearing: usize) {
        let vp = self.sympathy_vp(self.sympathy_on_map(player));
        self.board[clearing].tokens.push(Token {
            owner: player,
            kind: TokenKind::Sympathy,
        });
        self.score(player, vp);
    }

    /// Law 8.5: crafting, Mobilitazione e Addestramento, in qualsiasi ordine e numero.
    pub(crate) fn alliance_daylight_buttons(&self, player: usize) -> Vec<Button> {
        let mut buttons = Vec::new();
        // Law 8.5.1: con i segnalini Simpatia (4.1.1: ognuno una volta per turno)
        if !self.craftable(player).is_empty() {
            buttons.push(Button::Craft);
        }
        // Law 8.5.2: qualsiasi carta della mano
        if !self.players[player].hand.is_empty() {
            buttons.push(Button::Mobilize);
        }
        if !self.train_cards(player).is_empty() {
            buttons.push(Button::Train);
        }
        buttons
    }

    /// Law 8.5.2: la carta passa dalla mano ai Sostenitori (8.2.3.I: oltre il limite, scartata).
    pub(crate) fn mobilize(&mut self, player: usize, card: CardId) {
        self.players[player].hand.retain(|&c| c != card);
        self.gain_supporter(player, card);
    }

    /// Law 8.5.3: carte della mano del seme di una radura con una Base (uccelli jolly, 2.1.1);
    /// serve un guerriero nella riserva da far diventare ufficiale.
    pub(crate) fn train_cards(&self, player: usize) -> Vec<CardId> {
        if self.alliance_warrior_supply(player) == 0 {
            return Vec::new();
        }
        let base_suits: Vec<Suit> = (0..self.board.len())
            .filter(|&c| self.board[c].buildings_of(player) > 0)
            .filter_map(|c| self.map.clearings[c].suit)
            .collect();
        self.players[player]
            .hand
            .iter()
            .copied()
            .filter(|&id| {
                let s = self.cards.cards[usize::from(id)].suit;
                !base_suits.is_empty() && (s == Suit::Bird || base_suits.contains(&s))
            })
            .collect()
    }

    /// Law 8.5.3: spendi la carta, un guerriero della riserva diventa ufficiale.
    pub(crate) fn train(&mut self, player: usize, card: CardId) {
        self.play_card(player, card);
        self.alliance_mut(player).officers += 1;
    }

    /// Law 8.6.1: Operazioni Militari, una per ufficiale. La prima chiude le operazioni.
    pub(crate) fn military_operations(&self, player: usize) -> Vec<Button> {
        let mut buttons = vec![Button::EndOperations];
        if self.can_move(player) {
            buttons.push(Button::Move);
        }
        if self.can_battle(player) {
            buttons.push(Button::Battle);
        }
        if !self.alliance_recruit_options(player).is_empty() {
            buttons.push(Button::Recruit);
        }
        if !self.organize_options(player).is_empty() {
            buttons.push(Button::Organize);
        }
        buttons
    }

    /// Law 8.6.1.III: radure con una Base, se c'è un guerriero nella riserva.
    pub(crate) fn alliance_recruit_options(&self, player: usize) -> Vec<usize> {
        if self.alliance_warrior_supply(player) == 0 {
            return Vec::new();
        }
        (0..self.board.len())
            .filter(|&c| self.board[c].buildings_of(player) > 0 && self.can_place(player, c))
            .collect()
    }

    /// Law 8.6.1.IV: radure non simpatetiche con un guerriero dell'Alleanza, dove si può
    /// piazzare un segnalino (8.2.5.I, 6.2.2) e ne resta uno sulla plancia.
    pub(crate) fn organize_options(&self, player: usize) -> Vec<usize> {
        if self.sympathy_on_map(player) >= SYMPATHY {
            return Vec::new();
        }
        (0..self.board.len())
            .filter(|&c| self.board[c].warriors[player] > 0)
            .filter(|&c| !self.sympathetic(player, c) && self.can_place(player, c))
            .collect()
    }

    /// Law 8.6.1.IV: il guerriero torna nella riserva, al suo posto un segnalino Simpatia.
    pub(crate) fn organize(&mut self, player: usize, clearing: usize) {
        self.board[clearing].warriors[player] -= 1;
        self.place_sympathy(player, clearing);
    }

    /// Law 8.2.6: Oltraggio, se `player` entra con dei guerrieri in una radura simpatetica di
    /// un'Alleanza (o ne toglie la Simpatia, `piece_removed`).
    pub(crate) fn check_outrage(&mut self, player: usize, clearing: usize) {
        for alliance in 0..self.players.len() {
            if alliance != player
                && self.players[alliance].faction == Faction::Alliance
                && self.sympathetic(alliance, clearing)
            {
                self.stack.push(Step::Outrage {
                    player,
                    alliance,
                    clearing,
                });
            }
        }
    }

    /// Reazioni dell'Alleanza alla rimozione di un suo pezzo: Oltraggio (Law 8.2.6) e Basi
    /// (8.2.4).
    pub(crate) fn piece_removed(
        &mut self,
        dealer: usize,
        taker: usize,
        clearing: usize,
        piece: Piece,
    ) {
        if self.players[taker].faction != Faction::Alliance {
            return;
        }
        match piece {
            Piece::Token(TokenKind::Sympathy) if dealer != taker => {
                self.stack.push(Step::Outrage {
                    player: dealer,
                    alliance: taker,
                    clearing,
                });
            }
            Piece::Building(BuildingKind::Base(_)) => self.base_removed(taker, clearing),
            _ => {}
        }
    }

    /// Law 8.2.6: chi provoca l'Oltraggio dà una carta del seme della radura; scelta solo se
    /// ha carte diverse. Senza carte del seme mostra la mano all'Alleanza, che pesca una
    /// carta nei Sostenitori.
    pub(crate) fn outrage_choices(&self, player: usize, clearing: usize) -> Vec<CardId> {
        let cards = self.matching_cards(player, clearing);
        let kind = |id: CardId| self.cards.cards[usize::from(id)].kind_index;
        if cards.windows(2).all(|w| kind(w[0]) == kind(w[1])) {
            Vec::new()
        } else {
            cards
        }
    }

    /// Risolve l'Oltraggio senza chiedere (nessuna carta del seme, o tutte uguali).
    pub(crate) fn outrage_auto(&mut self, player: usize, alliance: usize, clearing: usize) {
        match self.matching_cards(player, clearing).first() {
            Some(&card) => self.give_supporter(player, alliance, card),
            None => {
                let hand = self.players[player].hand.clone();
                self.reveal(player, &hand, 1 << alliance);
                self.stack.push(Step::SupporterDraw {
                    player: alliance,
                    n: 1,
                });
            }
        }
    }

    pub(crate) fn give_supporter(&mut self, player: usize, alliance: usize, card: CardId) {
        self.players[player].hand.retain(|&c| c != card);
        self.gain_supporter(alliance, card);
    }

    /// Law 8.2.4: tolta una Base, si scartano i sostenitori del seme della sua radura (uccelli
    /// compresi) e metà degli ufficiali, per eccesso; senza più Basi, sostenitori fino a cinque.
    fn base_removed(&mut self, player: usize, clearing: usize) {
        for card in self.matching_supporters(player, clearing) {
            self.spend_supporter(player, card);
        }
        let a = self.alliance_mut(player);
        a.officers -= a.officers.div_ceil(2);
        if self.bases_on_map(player) == 0 {
            self.stack.push(Step::DiscardSupporters { player });
        }
    }

    /// Law 8.2.4: sostenitori tra cui scegliere quello da scartare (oltre cinque, senza Basi);
    /// vuoto se non ce n'è bisogno o se la scelta non conta.
    pub(crate) fn excess_supporters(&self, player: usize) -> Vec<CardId> {
        let cards = self.supporters(player);
        let kind = |id: CardId| self.cards.cards[usize::from(id)].kind_index;
        if cards.len() <= SUPPORTER_LIMIT || cards.windows(2).all(|w| kind(w[0]) == kind(w[1])) {
            Vec::new()
        } else {
            cards.to_vec()
        }
    }

    pub(crate) fn discard_supporters_auto(&mut self, player: usize) {
        while self.supporters(player).len() > SUPPORTER_LIMIT {
            let card = self.supporters(player)[0];
            self.spend_supporter(player, card);
        }
    }

    /// Law 8.6.2: una carta più una per ogni bonus scoperto (uno per Base sulla mappa).
    pub(crate) fn alliance_evening_draw(&self, player: usize) -> u8 {
        1 + self.bases_on_map(player) as u8
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::sync::Arc;

    use crate::board::{Building, BuildingKind, Token, TokenKind};
    use crate::cards::{CardDb, CardId};
    use crate::factions::Faction;
    use crate::map::{Map, Suit};
    use crate::state::Button;
    use crate::state::{Action, ChanceOutcome, Config, GameState, Pending, Question, Step};
    use crate::testutil::{clear_hand, give, place_buildings};

    /// Marquise, Eyrie e Alleanza su Autunno, mazzo mescolato, in attesa del setup.
    pub(crate) fn three_factions() -> GameState {
        let map = Map::from_json(include_str!("../../../../data/maps/fall.json")).unwrap();
        let cards = CardDb::from_json(include_str!("../../../../data/cards/base.json")).unwrap();
        let config = Config {
            factions: vec![Faction::Marquise, Faction::Eyrie, Faction::Alliance],
            seed: 1,
            random_suits: false,
        };
        let mut g = GameState::new(Arc::new(map), Arc::new(cards), config).unwrap();
        let outcome = g.sample_chance().unwrap();
        g.resolve_chance(outcome).unwrap();
        g
    }

    /// Setup completo (Mastio in 11, Eyrie in 2 con il Despota): tocca alla Marquise.
    pub(crate) fn set_up() -> GameState {
        let mut g = three_factions();
        for c in [11, 11, 5, 4] {
            g.apply(Action::Clearing(c)).unwrap();
        }
        g.apply(Action::Leader(crate::factions::eyrie::Leader::Despot))
            .unwrap();
        g
    }

    #[test]
    fn setup_draws_three_supporters() {
        // Law 8.3: tre carte nei Sostenitori, niente sulla mappa
        let g = set_up();
        assert!(matches!(g.pending(), Pending::Decision { player: 0, .. }));
        assert_eq!(g.supporters(2).len(), 3);
        assert_eq!(g.hand(2).len(), 3);
        assert_eq!(g.officers(2), 0);
        assert!(g.board().iter().all(|c| c.warriors[2] == 0));
        // le carte dei Sostenitori non sono né nel mazzo né in una mano
        let s = g.supporters(2)[0];
        assert!(!g.deck().contains(&s) && (0..3).all(|p| !g.hand(p).contains(&s)));
    }

    #[test]
    fn supporters_are_capped_at_five_without_bases() {
        // Law 8.2.3.I
        let mut g = set_up();
        let extra: Vec<_> = g.deck()[..3].to_vec();
        g.deck.drain(..3);
        for &c in &extra {
            g.gain_supporter(2, c);
        }
        assert_eq!(g.supporters(2).len(), 5);
        assert_eq!(g.discard(), &extra[2..]);
        // con una Base la pila non ha limite
        crate::testutil::place_buildings(
            &mut g,
            0,
            2,
            crate::board::BuildingKind::Base(crate::map::Suit::Fox),
            1,
        );
        let more = g.deck.remove(0);
        g.gain_supporter(2, more);
        assert_eq!(g.supporters(2).len(), 6);
    }

    #[test]
    fn a_delayed_refill_also_waits_for_the_supporters_draw() {
        // T4.7: come la pescata (`Step::Draw`), a mazzo vuoto si rimescola solo alla prossima
        let mut g = set_up();
        g.delayed_refill = true;
        let moved: Vec<CardId> = g.deck.drain(1..).collect();
        g.discard.extend(&moved);
        g.start(Step::SupporterDraw { player: 2, n: 1 });
        assert!(g.deck().is_empty());
        assert_eq!(g.discard(), &moved[..]);
    }

    /// Sposta una copia della carta `kind` nei Sostenitori del giocatore 2.
    pub(crate) fn support(g: &mut GameState, kind: &str) -> CardId {
        let id = give(g, 2, kind);
        g.players[2].hand.retain(|&c| c != id);
        g.alliance_mut(2).supporters.push(id);
        id
    }

    pub(crate) fn sympathy(g: &mut GameState, clearing: usize) {
        g.board[clearing].tokens.push(Token {
            owner: 2,
            kind: TokenKind::Sympathy,
        });
    }

    /// Setup fatto, Sostenitori vuoti, Marquise senza carte (niente Ospedali da campo).
    fn bare() -> GameState {
        let mut g = set_up();
        clear_hand(&mut g, 0);
        let s = std::mem::take(&mut g.alliance_mut(2).supporters);
        g.deck.extend(s);
        g
    }

    #[test]
    fn revolt_removes_enemies_and_places_base_warriors_and_officer() {
        // Law 8.4.1 (Autunno: 4 e 9 topo; in 4 reclutatore e guerriero della Marquise)
        let mut g = bare();
        let sword = support(&mut g, "mouse_sword");
        let crossbow = support(&mut g, "mouse_crossbow");
        let anvil = support(&mut g, "fox_anvil");
        sympathy(&mut g, 4);
        sympathy(&mut g, 9);
        let vp = g.vp(2);
        g.start(Step::AllianceRevolt { player: 2 });
        assert_eq!(
            g.legal_actions(),
            vec![Action::Clearing(4), Action::Clearing(9), Action::Pass]
        );
        // due sostenitori topo, gli unici: si spendono senza chiedere
        g.apply(Action::Clearing(4)).unwrap();
        let c = &g.board()[4];
        assert_eq!(c.warriors[0], 0);
        assert_eq!(
            c.buildings,
            vec![Building {
                owner: 2,
                kind: BuildingKind::Base(Suit::Mouse)
            }]
        );
        // Law 8.4.1.III: un guerriero per radura simpatetica topo (4 e 9) e un ufficiale
        assert_eq!(c.warriors[2], 2);
        assert_eq!(g.officers(2), 1);
        assert_eq!(g.alliance_warrior_supply(2), 7);
        // Law 3.2.1: un punto per il reclutatore tolto
        assert_eq!(g.vp(2), vp + 1);
        assert_eq!(g.supporters(2), &[anvil]);
        assert!(g.discard().ends_with(&[sword, crossbow]));
        // la Base topo è sulla mappa: niente più Rivolte in radure topo
        assert!(!matches!(g.stack.last(), Some(Step::AllianceRevolt { .. })));
    }

    #[test]
    fn revolt_needs_two_matching_supporters_birds_are_wild() {
        // Law 8.4.1.II, 2.1.1
        let mut g = bare();
        sympathy(&mut g, 4);
        support(&mut g, "mouse_sword");
        support(&mut g, "fox_anvil");
        assert!(g.revolt_options(2).is_empty());
        support(&mut g, "bird_armorers");
        assert_eq!(g.revolt_options(2), vec![4]);
    }

    #[test]
    fn supporters_to_spend_are_chosen_only_when_it_matters() {
        let mut g = bare();
        sympathy(&mut g, 4);
        let sword = support(&mut g, "mouse_sword");
        let crossbow = support(&mut g, "mouse_crossbow");
        let bird = support(&mut g, "bird_armorers");
        g.start(Step::AllianceRevolt { player: 2 });
        g.apply(Action::Clearing(4)).unwrap();
        assert_eq!(
            g.legal_actions(),
            vec![
                Action::Card(sword),
                Action::Card(crossbow),
                Action::Card(bird)
            ]
        );
        g.apply(Action::Card(bird)).unwrap();
        g.apply(Action::Card(sword)).unwrap();
        assert_eq!(g.supporters(2), &[crossbow]);
        assert_eq!(g.board()[4].buildings_of(2), 1);
    }

    #[test]
    fn first_sympathy_goes_anywhere_but_the_keep() {
        // Law 8.4.2.I: senza radure simpatetiche, qualsiasi radura; Law 6.2.2: non nel Mastio
        // (11); Law 8.4.2.II.a: in 2 i sei guerrieri dell'Eyrie fanno costare 2
        let mut g = bare();
        support(&mut g, "bird_armorers");
        let expected: Vec<usize> = (0..11).filter(|&c| c != 2).collect();
        assert_eq!(g.spread_options(2), expected);
        let mut g = bare();
        let anvil = support(&mut g, "fox_anvil");
        let vp = g.vp(2);
        g.start(Step::AllianceSpread { player: 2 });
        assert_eq!(
            g.legal_actions(),
            vec![
                Action::Clearing(0),
                Action::Clearing(5),
                Action::Clearing(7),
                Action::Clearing(10),
                Action::Pass
            ]
        );
        g.apply(Action::Clearing(5)).unwrap();
        // Law 8.4.2.III: un punto per il primo spazio del tracciato
        assert!(g.sympathetic(2, 5));
        assert_eq!(g.vp(2), vp + 1);
        assert!(g.supporters(2).is_empty());
        assert!(g.discard().ends_with(&[anvil]));
    }

    #[test]
    fn sympathy_spreads_to_adjacent_clearings_at_the_track_cost() {
        // Law 8.4.2.I–II: dopo tre segnalini il costo è 2; Legge Marziale in 2 (6 guerrieri
        // dell'Eyrie): 3. Adiacenti non simpatetiche a {0, 1, 3}: 2, 4, 5
        let mut g = bare();
        for c in [0, 1, 3] {
            sympathy(&mut g, c);
        }
        support(&mut g, "mouse_sword");
        support(&mut g, "mouse_crossbow");
        assert_eq!(g.spread_cost(2, 4), 2);
        assert_eq!(g.spread_cost(2, 2), 3);
        assert_eq!(g.spread_options(2), vec![4]);
        support(&mut g, "bird_armorers");
        assert_eq!(g.spread_options(2), vec![2, 4]);
        let vp = g.vp(2);
        g.place_sympathy(2, 4);
        // quarto spazio del tracciato: 2 punti
        assert_eq!(g.vp(2), vp + 2);
    }

    #[test]
    fn the_digital_game_scores_each_sympathy_with_the_previous_box() {
        // Law 8.4.2.III: la plancia dà 1,1,1,2,2,3,4,4,4,4; il gioco digitale dà alla n-esima
        // Simpatia i punti della casella n-1 (T4.10, 73.497 piazzamenti nei log dell'oracolo)
        for (digital, track) in [
            (false, [1, 1, 1, 2, 2, 3, 4, 4, 4, 4]),
            (true, [0, 1, 1, 1, 2, 2, 3, 4, 4, 4]),
        ] {
            let mut g = bare();
            g.set_digital_sympathy_vp(digital);
            // i rollout della ricerca partono da un mondo campionato: stessa tabella
            assert_eq!(g.determinize(0, 7).alliance_next_sympathy_vp(2), track[0]);
            let mut scored = Vec::new();
            for (c, &next) in track.iter().enumerate() {
                assert_eq!(g.alliance_next_sympathy_vp(2), next);
                let vp = g.vp(2);
                g.place_sympathy(2, c);
                scored.push(g.vp(2) - vp);
            }
            assert_eq!(scored, track);
            assert_eq!(g.alliance_next_sympathy_vp(2), 0);
        }
    }

    #[test]
    fn birdsong_revolts_first_then_spreads_sympathy() {
        // Law 8.4: due passi in quest'ordine
        let mut g = bare();
        sympathy(&mut g, 4);
        support(&mut g, "mouse_sword");
        support(&mut g, "mouse_crossbow");
        support(&mut g, "fox_anvil");
        g.current = 2;
        g.start(Step::Birdsong);
        assert_eq!(g.stack.last(), Some(&Step::AllianceRevolt { player: 2 }));
        g.apply(Action::Pass).unwrap();
        assert_eq!(g.stack.last(), Some(&Step::AllianceSpread { player: 2 }));
        // adiacenti a 4: 0 e 5 (volpe), 11 (Mastio)
        assert_eq!(
            g.legal_actions(),
            vec![Action::Clearing(0), Action::Clearing(5), Action::Pass]
        );
    }

    #[test]
    fn birdsong_cards_are_offered_between_revolt_and_spread() {
        // "In Alba" vale per tutta l'Alba (Law 1.4.1 fissa solo "all'inizio di"): il gioco usa
        // Pretesa reale fra la Rivolta e Diffondere la Simpatia (oracolo 6e0999a1)
        let mut g = bare();
        sympathy(&mut g, 4);
        support(&mut g, "mouse_sword");
        support(&mut g, "mouse_crossbow");
        support(&mut g, "fox_anvil");
        let claim = give(&mut g, 2, "bird_royalclaim");
        g.players[2].hand.retain(|&c| c != claim);
        g.players[2].crafted.push(claim);
        g.current = 2;
        g.start(Step::Birdsong);
        assert_eq!(g.stack.last(), Some(&Step::BirdsongCards { player: 2 }));
        g.apply(Action::Button(0)).unwrap();
        assert_eq!(g.stack.last(), Some(&Step::AllianceRevolt { player: 2 }));
        g.apply(Action::Pass).unwrap();
        assert_eq!(g.stack.last(), Some(&Step::BirdsongCards { player: 2 }));
        g.board[4].warriors[2] = 5;
        let ruled = (0..g.board.len())
            .filter(|&c| g.ruler(c) == Some(2))
            .count();
        assert!(ruled > 0);
        let vp = g.vp(2);
        g.apply(Action::Button(1)).unwrap();
        assert_eq!(g.vp(2), vp + ruled as u32);
        assert_eq!(g.stack.last(), Some(&Step::AllianceSpread { player: 2 }));
    }

    fn base(g: &mut GameState, clearing: usize, suit: Suit) {
        place_buildings(g, clearing, 2, BuildingKind::Base(suit), 1);
    }

    #[test]
    fn daylight_crafts_with_sympathy_tokens() {
        // Law 8.5.1, 4.1.1: un segnalino Simpatia volpe paga un costo volpe
        let mut g = bare();
        clear_hand(&mut g, 2);
        let anvil = give(&mut g, 2, "fox_anvil");
        g.current = 2;
        assert!(g.craftable(2).is_empty());
        sympathy(&mut g, 0);
        assert_eq!(g.craftable(2), vec![anvil]);
        assert_eq!(
            g.daylight_buttons(2),
            vec![Button::EndDaylight, Button::Craft, Button::Mobilize]
        );
    }

    #[test]
    fn mobilize_moves_a_card_from_hand_to_supporters() {
        // Law 8.5.2
        let mut g = bare();
        clear_hand(&mut g, 2);
        let anvil = give(&mut g, 2, "fox_anvil");
        g.start(Step::Mobilize { player: 2 });
        assert_eq!(g.legal_actions(), vec![Action::Card(anvil)]);
        g.apply(Action::Card(anvil)).unwrap();
        assert!(g.hand(2).is_empty());
        assert_eq!(g.supporters(2), &[anvil]);
    }

    #[test]
    fn train_spends_a_card_matching_a_base_for_an_officer() {
        // Law 8.5.3: senza Basi niente Addestramento; uccelli jolly (2.1.1)
        let mut g = bare();
        clear_hand(&mut g, 2);
        let fox = give(&mut g, 2, "fox_anvil");
        let mouse = give(&mut g, 2, "mouse_sword");
        let bird = give(&mut g, 2, "bird_armorers");
        assert!(g.train_cards(2).is_empty());
        base(&mut g, 4, Suit::Mouse);
        assert_eq!(g.train_cards(2), vec![mouse, bird]);
        g.start(Step::Train { player: 2 });
        g.apply(Action::Card(mouse)).unwrap();
        assert_eq!(g.officers(2), 1);
        assert_eq!(g.hand(2), &[fox, bird]);
        assert!(g.discard().ends_with(&[mouse]));
        // ufficiali dalla riserva: senza guerrieri nella riserva niente Addestramento
        g.board[4].warriors[2] = 9;
        assert_eq!(g.alliance_warrior_supply(2), 0);
        assert!(g.train_cards(2).is_empty());
    }

    fn press(g: &mut GameState, button: Button) {
        let Pending::Decision {
            question: crate::state::Question::Buttons(b),
            ..
        } = g.pending()
        else {
            panic!("nessun menu: {:?}", g.pending());
        };
        let i = b.iter().position(|&x| x == button).unwrap();
        g.apply(Action::Button(i)).unwrap();
    }

    #[test]
    fn evening_takes_one_military_operation_per_officer() {
        // Law 8.6.1 (Autunno: in 9, topo, un guerriero della Marquise)
        let mut g = bare();
        base(&mut g, 9, Suit::Mouse);
        g.board[9].warriors[2] = 2;
        g.alliance_mut(2).officers = 2;
        let hand = g.hand(2).len();
        let vp = g.vp(2);
        g.current = 2;
        g.start(Step::Evening);
        assert_eq!(
            g.pending(),
            &Pending::Decision {
                player: 2,
                question: crate::state::Question::Buttons(vec![
                    Button::EndOperations,
                    Button::Move,
                    Button::Battle,
                    Button::Recruit,
                    Button::Organize
                ])
            }
        );
        // Law 8.6.1.III: un guerriero in una radura con una Base
        press(&mut g, Button::Recruit);
        assert_eq!(g.legal_actions(), vec![Action::Clearing(9)]);
        g.apply(Action::Clearing(9)).unwrap();
        assert_eq!(g.board()[9].warriors[2], 3);
        // Law 8.6.1.IV: un guerriero lascia il posto a un segnalino Simpatia, con i punti
        press(&mut g, Button::Organize);
        g.apply(Action::Clearing(9)).unwrap();
        assert_eq!(g.board()[9].warriors[2], 2);
        assert!(g.sympathetic(2, 9));
        assert_eq!(g.vp(2), vp + 1);
        // due ufficiali, due operazioni; Law 8.6.2: pesca 1 + 1 per la Base; la Sera è finita (si
        // torna al passo sotto, avviato a mano)
        assert_eq!(g.hand(2).len(), hand + 2);
        assert_eq!(g.stack.last(), Some(&Step::Daylight));
    }

    #[test]
    fn evening_without_officers_only_draws() {
        let mut g = bare();
        base(&mut g, 9, Suit::Mouse);
        g.board[9].warriors[2] = 2;
        let hand = g.hand(2).len();
        g.current = 2;
        g.start(Step::Evening);
        assert_eq!(g.hand(2).len(), hand + 2);
        assert_eq!(g.stack.last(), Some(&Step::Daylight));
    }

    #[test]
    fn guerrilla_war_defender_uses_the_higher_roll() {
        // Law 8.2.2 (Autunno 9: la Marquise attacca con tre guerrieri due dell'Alleanza)
        let mut g = bare();
        clear_hand(&mut g, 2);
        g.board[9].warriors[0] = 3;
        g.board[9].warriors[2] = 2;
        g.start(Step::BattleDefender {
            attacker: 0,
            clearing: 9,
        });
        g.apply(Action::Player(2)).unwrap();
        g.resolve_chance(ChanceOutcome::Dice([2, 0])).unwrap();
        // l'attaccante usa lo 0, il difensore il 2
        assert_eq!(g.board()[9].warriors[0], 1);
        assert_eq!(g.board()[9].warriors[2], 2);
    }

    #[test]
    fn moving_into_sympathy_gives_a_matching_card_to_supporters() {
        // Law 8.2.6 (Autunno: da 10 a 9, topo)
        let mut g = bare();
        sympathy(&mut g, 9);
        let sword = give(&mut g, 0, "mouse_sword");
        let crossbow = give(&mut g, 0, "mouse_crossbow");
        give(&mut g, 0, "fox_anvil");
        g.board[10].warriors[0] = 3;
        g.start(Step::MoveDestination {
            player: 0,
            from: 10,
        });
        g.apply(Action::Clearing(9)).unwrap();
        g.apply(Action::Number(1)).unwrap();
        // due carte topo diverse: sceglie la Marquise
        assert_eq!(
            g.pending(),
            &Pending::Decision {
                player: 0,
                question: crate::state::Question::Card {
                    cards: vec![sword, crossbow],
                    optional: false
                }
            }
        );
        g.apply(Action::Card(crossbow)).unwrap();
        assert_eq!(g.supporters(2), &[crossbow]);
        assert!(!g.hand(0).contains(&crossbow));
    }

    #[test]
    fn outrage_without_matching_cards_shows_the_hand_and_draws() {
        // Law 8.2.6: niente carte del seme (né uccelli): mano mostrata, l'Alleanza pesca
        let mut g = bare();
        sympathy(&mut g, 9);
        let anvil = give(&mut g, 0, "fox_anvil");
        let top = g.deck()[0];
        g.board[10].warriors[0] = 3;
        g.start(Step::MoveDestination {
            player: 0,
            from: 10,
        });
        g.apply(Action::Clearing(9)).unwrap();
        g.apply(Action::Number(2)).unwrap();
        assert_eq!(g.supporters(2), &[top]);
        assert_eq!(g.hand(0), &[anvil]);
        assert_eq!(g.known_by(0, 2), vec![anvil]);
        assert!(g.known_by(0, 1).is_empty());
    }

    #[test]
    fn the_alliance_moving_into_its_own_sympathy_is_no_outrage() {
        let mut g = bare();
        sympathy(&mut g, 9);
        let supporters = g.supporters(2).to_vec();
        g.board[10].warriors[2] = 3;
        g.board[10].warriors[0] = 0;
        g.start(Step::MoveDestination {
            player: 2,
            from: 10,
        });
        g.apply(Action::Clearing(9)).unwrap();
        g.apply(Action::Number(1)).unwrap();
        assert_eq!(g.supporters(2), &supporters[..]);
    }

    #[test]
    fn removing_sympathy_in_battle_is_an_outrage() {
        // Law 8.2.6 (Autunno 9: la Marquise toglie il segnalino, Alleanza senza guerrieri)
        let mut g = bare();
        sympathy(&mut g, 9);
        let sword = give(&mut g, 0, "mouse_sword");
        let vp = g.vp(0);
        g.start(Step::BattleDefender {
            attacker: 0,
            clearing: 9,
        });
        g.apply(Action::Player(2)).unwrap();
        g.resolve_chance(ChanceOutcome::Dice([1, 0])).unwrap();
        assert!(!g.sympathetic(2, 9));
        assert_eq!(g.vp(0), vp + 1);
        assert_eq!(g.supporters(2), &[sword]);
    }

    #[test]
    fn losing_a_base_discards_matching_supporters_and_half_the_officers() {
        // Law 8.2.4 (Autunno 9 topo e 0 volpe): via topo e uccelli, 3 ufficiali → 1
        let mut g = bare();
        base(&mut g, 9, Suit::Mouse);
        base(&mut g, 0, Suit::Fox);
        let sword = support(&mut g, "mouse_sword");
        let bird = support(&mut g, "bird_armorers");
        let anvil = support(&mut g, "fox_anvil");
        g.alliance_mut(2).officers = 3;
        g.start(Step::RemovePieces {
            dealer: 0,
            taker: 2,
            clearing: 9,
            left: 1,
        });
        assert_eq!(g.supporters(2), &[anvil]);
        assert!(g.discard().ends_with(&[sword, bird]));
        assert_eq!(g.officers(2), 1);
    }

    #[test]
    fn losing_the_last_base_discards_supporters_down_to_five() {
        // Law 8.2.4: senza Basi la pila torna a cinque, scelte dall'Alleanza
        let mut g = bare();
        clear_hand(&mut g, 2);
        base(&mut g, 9, Suit::Mouse);
        let kept: Vec<CardId> = [
            "fox_anvil",
            "fox_roottea",
            "fox_protectionracket",
            "fox_foxfolksteel",
        ]
        .iter()
        .map(|k| support(&mut g, k))
        .collect();
        let extra = support(&mut g, "fox_gentlyusedknapsack");
        let last = support(&mut g, "fox_travelgear");
        g.start(Step::RemovePieces {
            dealer: 0,
            taker: 2,
            clearing: 9,
            left: 1,
        });
        assert_eq!(g.supporters(2).len(), 6);
        assert_eq!(g.legal_actions().len(), 6);
        g.apply(Action::Card(extra)).unwrap();
        let mut expected = kept.clone();
        expected.push(last);
        assert_eq!(g.supporters(2), &expected[..]);
        assert!(g.discard().ends_with(&[extra]));
    }

    #[test]
    fn a_favor_removing_sympathy_is_an_outrage() {
        // Law 8.2.6 (Autunno 10 volpe): il Favore toglie il segnalino, la Marquise paga
        let mut g = bare();
        sympathy(&mut g, 10);
        // fabbricata: non è più in mano
        let favor = crate::testutil::card(&g, "fox_favorofthefoxes");
        let anvil = give(&mut g, 0, "fox_anvil");
        assert!(g.favor(0, favor));
        g.refresh();
        assert!(!g.sympathetic(2, 10));
        assert_eq!(g.supporters(2), &[anvil]);
    }

    #[test]
    fn a_favor_removing_a_base_discards_matching_supporters_and_half_the_officers() {
        // Law 8.2.4 (Autunno 0 volpe): via volpe e uccelli, 3 ufficiali → 1
        let mut g = bare();
        base(&mut g, 0, Suit::Fox);
        let anvil = support(&mut g, "fox_anvil");
        let bird = support(&mut g, "bird_armorers");
        let sword = support(&mut g, "mouse_sword");
        g.alliance_mut(2).officers = 3;
        let favor = give(&mut g, 0, "fox_favorofthefoxes");
        assert!(g.favor(0, favor));
        g.refresh();
        assert!(g.board()[0].buildings.is_empty());
        assert_eq!(g.supporters(2), &[sword]);
        assert!(g.discard().contains(&anvil) && g.discard().contains(&bird));
        assert_eq!(g.officers(2), 1);
    }

    #[test]
    fn a_despot_favor_scores_no_extra_point() {
        // Law 7.8.4: il punto del Despota è solo in battaglia; qui un punto per pezzo (3.2.1)
        let mut g = bare();
        clear_hand(&mut g, 1);
        for c in [0, 5, 7, 10] {
            g.board[c].buildings.retain(|b| b.owner != 0);
            g.board[c].tokens.retain(|t| t.owner != 0);
        }
        place_buildings(&mut g, 7, 0, BuildingKind::Sawmill, 1);
        place_buildings(&mut g, 10, 0, BuildingKind::Workshop, 1);
        let vp = g.vp(1);
        let favor = give(&mut g, 1, "fox_favorofthefoxes");
        assert!(g.favor(1, favor));
        g.refresh();
        // Law 1.1.3: l'ordine delle radure non conta qui, si prende la prima
        while let Pending::Decision {
            question: Question::Clearing(options),
            ..
        } = g.pending()
        {
            let first = options[0];
            g.apply(Action::Clearing(first)).unwrap();
        }
        assert!(g.board()[7].buildings.is_empty() && g.board()[10].buildings.is_empty());
        assert_eq!(g.vp(1), vp + 2);
    }

    #[test]
    fn supporters_are_hidden_from_the_other_players() {
        // Law 8.2.3: coperti; gli altri ne vedono solo il numero
        let g = bare();
        let mut h = g.clone();
        let a = support(&mut h, "fox_anvil");
        let mut k = g.clone();
        let b = support(&mut k, "mouse_sword");
        assert_ne!(a, b);
        assert_eq!(h.observe(0), k.observe(0));
        assert_ne!(h.observe(2), k.observe(2));
    }

    #[test]
    fn evening_draws_one_plus_one_per_base() {
        // Law 8.6.2
        let mut g = set_up();
        assert_eq!(g.alliance_evening_draw(2), 1);
        crate::testutil::place_buildings(
            &mut g,
            0,
            2,
            crate::board::BuildingKind::Base(crate::map::Suit::Fox),
            1,
        );
        assert_eq!(g.alliance_evening_draw(2), 2);
    }
}
