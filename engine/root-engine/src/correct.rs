//! Correzioni a mano di una partita seguita al tavolo (`table.rs`, PLAN.md T6.2): quando si è
//! sbagliata una regola, qui si mette quello che c'è davvero. Non sono mosse, quindi si controlla
//! solo che i pezzi esistano e ci stiano.

use std::str::FromStr;

use serde::Deserialize;

use crate::board::{Building, BuildingKind, Piece, Token, TokenKind};
use crate::cards::{CardId, Item};
use crate::factions::corvid::CorvidStep;
use crate::factions::duchy::DuchyStep;
use crate::factions::hundreds::HundredsStep;
use crate::factions::keepers::KeepersStep;
use crate::factions::lizard::LizardStep;
use crate::factions::riverfolk::RiverfolkStep;
use crate::factions::vagabond::ItemState;
use crate::factions::{Faction, FactionState};
use crate::map::Suit;
use crate::rules::knowledge::{bit, cards_in, CardSet};
use crate::state::{GameState, Step};

/// Com'è davvero il tavolo per un giocatore. Si legge dal JSON, coi pezzi scritti come in `view.rs`:
/// `{"Pieces": {"piece": {"Building": "Sawmill"}, "clearing": 3, "count": 1}}`.
#[derive(Clone, Copy, Debug, Deserialize)]
pub enum Correction {
    /// Punti sul tracciato.
    Points(u32),
    /// Guerrieri in una radura o, senza radura, sulla propria plancia: ufficiali, Accoliti, Tana.
    /// Il Signore della Guerra è una pedina e non si conta.
    Warriors { clearing: Option<usize>, count: u8 },
    /// Edifici o segnalini di un tipo in una radura.
    Pieces {
        piece: Piece,
        clearing: usize,
        count: usize,
    },
    /// Il nodo della pedina del Vagabondo, o la radura del Signore della Guerra se è sulla mappa.
    Pawn(Option<usize>),
    /// Oggetti del Vagabondo in uno stato.
    Items {
        item: Item,
        state: ItemState,
        count: u8,
    },
    /// Ha pescato una carta in più, in mano o fra i Sostenitori.
    Draw { supporters: bool },
    /// Ha una carta in meno: una del tipo di `card` se si sapeva che l'aveva, altrimenti una
    /// nascosta. Torna nel mazzo, come se non l'avesse pescata, o va negli scarti: lì quella
    /// nascosta si vede, e poi il tavolo la nomina.
    Lose {
        supporters: bool,
        card: Option<CardId>,
        discarded: bool,
    },
}

impl FromStr for Correction {
    type Err = serde_json::Error;

    fn from_str(json: &str) -> Result<Self, Self::Err> {
        serde_json::from_str(json)
    }
}

/// Law 3.1: con questi punti la partita è finita.
const GOAL: u32 = 30;
/// Più oggetti uguali di così in uno stato solo sono un errore di battitura.
const MAX_ITEMS: u8 = 6;

/// Di chi è un tipo di pezzo, quanti ne esistono e quanti ne stanno in una radura. Giardini e
/// stazioni commerciali si contano per seme.
fn supply(piece: Piece) -> Option<(Faction, usize, usize)> {
    use BuildingKind::*;
    use TokenKind::*;
    Some(match piece {
        Piece::Building(Sawmill | Workshop | Recruiter) => (Faction::Marquise, 6, 3),
        Piece::Token(Keep) => (Faction::Marquise, 1, 1),
        Piece::Token(Wood) => (Faction::Marquise, 8, 8),
        Piece::Building(Roost) => (Faction::Eyrie, 7, 1),
        Piece::Building(Base(_)) => (Faction::Alliance, 1, 1),
        Piece::Token(Sympathy) => (Faction::Alliance, 10, 1),
        Piece::Building(Garden) => (Faction::Lizard, 5, 3),
        Piece::Token(TradePost) => (Faction::Riverfolk, 3, 1),
        Piece::Building(Citadel | Market) => (Faction::Duchy, 3, 3),
        Piece::Token(Tunnel) => (Faction::Duchy, 3, 1),
        Piece::Token(Plot) => (Faction::Corvid, 8, 1),
        Piece::Building(Stronghold) => (Faction::Hundreds, 6, 3),
        Piece::Token(Mob) => (Faction::Hundreds, 5, 1),
        // i complotti scoperti e quello che riguarda le reliquie non si correggono
        _ => return None,
    })
}

impl Step {
    /// Si sceglie la prossima cosa da fare nel turno: nessun passo dà per scontati dei pezzi o
    /// delle carte.
    fn is_between_moves(&self) -> bool {
        match self {
            Step::Daylight
            | Step::BirdsongCards { .. }
            | Step::CommandWarren { .. }
            | Step::BetterBurrowBank { .. }
            | Step::Craft { .. }
            | Step::DiscardDown { .. }
            | Step::DecreeAdd { .. }
            | Step::DecreeResolve { .. }
            | Step::AllianceRevolt { .. }
            | Step::AllianceSpread { .. }
            | Step::MilitaryOperations { .. }
            | Step::VagabondRefresh { .. }
            | Step::VagabondSlip { .. } => true,
            Step::Lizard { step, .. } => matches!(
                step,
                LizardStep::Outcast | LizardStep::Conspiracies | LizardStep::Ritual(_)
            ),
            Step::Riverfolk { step, .. } => matches!(
                step,
                RiverfolkStep::SetPrice(_) | RiverfolkStep::Services { .. }
            ),
            Step::Duchy { step, .. } => matches!(step, DuchyStep::SwayMinister),
            Step::Corvid { step, .. } => matches!(
                step,
                CorvidStep::Flip
                    | CorvidStep::RecruitCard
                    | CorvidStep::Exert
                    | CorvidStep::LastExposure
            ),
            Step::Hundreds { step, .. } => matches!(
                step,
                HundredsStep::Mood
                    | HundredsStep::Lavish
                    | HundredsStep::AdvanceMove { bonus: false }
                    | HundredsStep::Incite
                    | HundredsStep::Jubilant { .. }
            ),
            Step::Keepers { step, .. } => matches!(
                step,
                KeepersStep::Encamp { .. }
                    | KeepersStep::Decamp { .. }
                    | KeepersStep::Recruit
                    | KeepersStep::Gather
            ),
            _ => false,
        }
    }
}

impl GameState {
    /// Non c'è una mossa a metà: adesso il tavolo si può correggere.
    pub(crate) fn is_between_moves(&self) -> bool {
        self.winner.is_none() && self.stack.last().is_some_and(Step::is_between_moves)
    }

    /// La partita come `correction` dice che è il tavolo: di solito un modo solo, nessuno se non
    /// può essere così o se c'è una mossa a metà. Le carte di `free` sono quelle che il tavolo può
    /// ancora nominare.
    pub(crate) fn corrected(
        &self,
        player: usize,
        correction: Correction,
        free: CardSet,
    ) -> Vec<GameState> {
        if !self.is_between_moves() || player >= self.players.len() {
            return Vec::new();
        }
        let hidden = match (correction, self.table_viewer) {
            (
                Correction::Lose {
                    supporters,
                    card: None,
                    discarded: true,
                },
                Some(viewer),
            ) => Some((supporters, self.hidden_cards(viewer))),
            _ => None,
        };
        let Some((supporters, hidden)) = hidden else {
            let mut g = self.clone();
            return Vec::from_iter(g.correct(player, correction).map(|()| g));
        };
        let pile = self.pile(player, supporters);
        let Some(slot) = pile.iter().copied().find(|&c| hidden & bit(c) != 0) else {
            return Vec::new();
        };
        // una qualsiasi di quelle nascoste: o il tavolo la nomina, e intanto è quella che c'è in
        // questo mondo, o è una di cui fino a poco fa si sapeva chi l'aveva
        let mut unnamed = pile.iter().chain(&self.deck).copied();
        let unnamed = unnamed.find(|&c| hidden & free & bit(c) != 0);
        let doubted: Vec<CardId> = cards_in(hidden & !free).collect();
        let cards = unnamed.into_iter().chain(self.kinds_of(&doubted));
        cards
            .map(|card| {
                let mut g = self.relabeled(&[slot], &[card]);
                g.take_away(player, supporters, card, true);
                g
            })
            .collect()
    }

    /// Le carte in mano, o i Sostenitori.
    pub(crate) fn pile(&self, player: usize, supporters: bool) -> &[CardId] {
        match supporters {
            true => self.supporters(player),
            false => self.hand(player),
        }
    }

    /// Toglie `card` dalla mano, o dai Sostenitori: va negli scarti o in fondo al mazzo.
    pub(crate) fn take_away(
        &mut self,
        player: usize,
        supporters: bool,
        card: CardId,
        discarded: bool,
    ) {
        match supporters {
            true => self.alliance_mut(player).supporters.retain(|&c| c != card),
            false => self.players[player].hand.retain(|&c| c != card),
        }
        if discarded {
            self.discard_card(card);
        } else {
            self.deck.push(card);
        }
    }

    fn correct(&mut self, player: usize, correction: Correction) -> Option<()> {
        match correction {
            Correction::Points(vp) => {
                // Law 3.3.1, 9.2.8: chi ha un Dominio attivo, o è in coalizione, non ha più il
                // segnalino sul tracciato
                let off_track = self.players[player].dominance.is_some()
                    || self.vagabond_coalition(player).is_some();
                if vp >= GOAL || off_track {
                    return None;
                }
                self.players[player].vp = vp;
            }
            Correction::Warriors { clearing, count } => {
                self.set_warriors(player, clearing, count)?
            }
            Correction::Pieces {
                piece,
                clearing,
                count,
            } => self.set_pieces(player, piece, clearing, count)?,
            Correction::Pawn(node) => self.set_pawn(player, node)?,
            Correction::Items { item, state, count } => {
                let FactionState::Vagabond(vagabond) = &mut self.players[player].state else {
                    return None;
                };
                if count > MAX_ITEMS {
                    return None;
                }
                vagabond.items[item as usize][state.index()] = count;
            }
            Correction::Draw { supporters } => {
                let nothing_left = self.deck.is_empty() && self.discard.is_empty();
                if nothing_left || supporters && self.players[player].faction != Faction::Alliance {
                    return None;
                }
                self.stack.push(match supporters {
                    true => Step::SupporterDraw { player, n: 1 },
                    false => Step::Draw { player, n: 1 },
                });
            }
            Correction::Lose {
                supporters,
                card,
                discarded,
            } => {
                let hidden = self.hidden_cards(self.table_viewer?);
                let pile = self.pile(player, supporters).iter().copied();
                let lost = |&c: &CardId| match card {
                    Some(card) => hidden & bit(c) == 0 && self.kind_of(c) == self.kind_of(card),
                    None => hidden & bit(c) != 0,
                };
                // di due copie uguali quella che si sapeva dov'era, come in `GameState::answer`
                let known = self.known_to_others();
                let lost = pile.filter(lost).min_by_key(|&c| known & bit(c) == 0)?;
                self.take_away(player, supporters, lost, discarded);
            }
        }
        Some(())
    }

    fn set_warriors(&mut self, player: usize, clearing: Option<usize>, count: u8) -> Option<()> {
        let supply = self.warrior_supply(player);
        // Law 14.2.2: nello stato il Signore della Guerra conta fra i guerrieri della sua radura
        let warlord = clearing.is_some() && self.warlord_at(player) == clearing;
        let count = count.checked_add(u8::from(warlord))?;
        let place = match (clearing, &mut self.players[player].state) {
            (Some(c), _) => &mut self.board.get_mut(c)?.warriors[player],
            (None, FactionState::Alliance(alliance)) => &mut alliance.officers,
            (None, FactionState::Lizard(cult)) => &mut cult.acolytes,
            (None, FactionState::Duchy(duchy)) => &mut duchy.burrow,
            _ => return None,
        };
        if usize::from(count) > usize::from(*place) + supply {
            return None;
        }
        *place = count;
        Some(())
    }

    fn warlord_at(&self, player: usize) -> Option<usize> {
        match &self.players[player].state {
            FactionState::Hundreds(hundreds) => hundreds.warlord,
            _ => None,
        }
    }

    fn set_pieces(
        &mut self,
        player: usize,
        piece: Piece,
        clearing: usize,
        count: usize,
    ) -> Option<()> {
        let (faction, in_all, in_clearing) = supply(piece)?;
        let suit = self.map.clearings.get(clearing)?.suit;
        let by_suit = matches!(
            piece,
            Piece::Building(BuildingKind::Garden) | Piece::Token(TokenKind::TradePost)
        );
        let same =
            (0..self.board.len()).filter(|&c| !by_suit || self.map.clearings[c].suit == suit);
        let placed: usize = same.map(|c| self.board[c].count_of(piece)).sum();
        let now = self.board[clearing].count_of(piece);
        let elsewhere = placed - now;
        if self.players[player].faction != faction
            || count > in_clearing
            || elsewhere + count > in_all
        {
            return None;
        }
        match piece {
            Piece::Building(kind) => {
                // Law 8.2: ogni Base sta solo in una radura del suo seme
                let base_elsewhere = matches!(kind, BuildingKind::Base(s) if Some(s) != suit);
                if count > now + self.free_slots(clearing) || count > 0 && base_elsewhere {
                    return None;
                }
                let buildings = &mut self.board[clearing].buildings;
                buildings.retain(|b| b.kind != kind);
                let owner = player;
                buildings.extend(vec![Building { owner, kind }; count]);
            }
            Piece::Token(kind) => {
                if kind == TokenKind::Plot && count != now {
                    self.set_hidden_plot(player, clearing, count > 0)?;
                }
                if kind == TokenKind::TradePost {
                    // Law 11.2.5.I: una stazione tolta dalla mappa è fuori dalla partita
                    let i = [Suit::Fox, Suit::Rabbit, Suit::Mouse]
                        .into_iter()
                        .position(|s| Some(s) == suit)?;
                    let lost = &mut self.riverfolk_mut(player).lost_posts[i];
                    *lost += now.saturating_sub(count) as u8;
                    *lost = (*lost).min((in_all - elsewhere - count) as u8);
                }
                let tokens = &mut self.board[clearing].tokens;
                tokens.retain(|t| t.kind != kind);
                let owner = player;
                tokens.extend(vec![Token { owner, kind }; count]);
            }
        }
        Some(())
    }

    /// Law 13.2.2: un complotto coperto ha un tipo che sanno solo i Corvi: qui se ne ipotizza uno.
    fn set_hidden_plot(&mut self, player: usize, clearing: usize, there: bool) -> Option<()> {
        let plot = if there {
            if self.table_viewer == Some(player) || self.has_plot(clearing) {
                return None;
            }
            Some(*self.spare_plots(player).first()?)
        } else {
            None
        };
        let corvid = self.corvid_mut(player);
        corvid.hidden[clearing] = plot;
        corvid.ruled_out[clearing] = 0;
        Some(())
    }

    fn set_pawn(&mut self, player: usize, node: Option<usize>) -> Option<()> {
        let nodes = self.board.len() + self.map.forests.len();
        match &mut self.players[player].state {
            FactionState::Vagabond(vagabond) => {
                vagabond.pawn = Some(node.filter(|&n| n < nodes)?);
            }
            FactionState::Hundreds(hundreds) => {
                if node.is_some_and(|c| c >= self.board.len()) {
                    return None;
                }
                if let Some(from) = std::mem::replace(&mut hundreds.warlord, node) {
                    self.board[from].warriors[player] -= 1;
                }
                if let Some(to) = node {
                    self.board[to].warriors[player] += 1;
                }
            }
            _ => return None,
        }
        Some(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::{bare_table, give, place_buildings};

    /// Il Giorno della Marquise (seggio 0) sulla mappa Autunno, senza pezzi; poi Eyrie, Alleanza,
    /// Compagnia e Centurie. Si segue dal seggio 0.
    fn table() -> GameState {
        let factions = [
            Faction::Marquise,
            Faction::Eyrie,
            Faction::Alliance,
            Faction::Riverfolk,
            Faction::Hundreds,
        ];
        let mut g = bare_table(&factions, 0);
        g.table_viewer = Some(0);
        g.start(Step::Daylight);
        assert_eq!(g.stack.last(), Some(&Step::Daylight));
        g
    }

    /// Corregge con il JSON che manda la pagina.
    fn correct(g: &mut GameState, player: usize, json: &str) -> bool {
        let correction = json.parse().unwrap();
        let after = g.corrected(player, correction, CardSet::MAX).into_iter();
        after.last().map(|after| *g = after).is_some()
    }

    #[test]
    fn warriors_come_from_the_supply() {
        let mut g = table();
        // Law 7.3: l'Eyrie ha 20 guerrieri
        assert!(correct(
            &mut g,
            1,
            r#"{"Warriors": {"clearing": 4, "count": 15}}"#
        ));
        assert!(!correct(
            &mut g,
            1,
            r#"{"Warriors": {"clearing": 5, "count": 6}}"#
        ));
        assert!(correct(
            &mut g,
            1,
            r#"{"Warriors": {"clearing": 5, "count": 5}}"#
        ));
        assert_eq!((g.board[4].warriors[1], g.warrior_supply(1)), (15, 0));
        // Law 8.2.4: gli ufficiali stanno sulla plancia; l'Eyrie non ne ha
        assert!(correct(
            &mut g,
            2,
            r#"{"Warriors": {"clearing": null, "count": 2}}"#
        ));
        assert!(!correct(
            &mut g,
            1,
            r#"{"Warriors": {"clearing": null, "count": 2}}"#
        ));
        assert_eq!((g.officers(2), g.warrior_supply(2)), (2, 8));
    }

    #[test]
    fn the_warlord_is_moved_as_a_pawn_and_not_counted() {
        let mut g = table();
        assert!(correct(&mut g, 4, r#"{"Pawn": 3}"#));
        assert!(correct(
            &mut g,
            4,
            r#"{"Warriors": {"clearing": 3, "count": 2}}"#
        ));
        // Law 14.2.2: con lui in quella radura i guerrieri sono tre, ma dalla riserva ne sono usciti due
        assert_eq!((g.board[3].warriors[4], g.warrior_supply(4)), (3, 18));
        assert!(correct(&mut g, 4, r#"{"Pawn": 7}"#));
        assert_eq!((g.board[3].warriors[4], g.board[7].warriors[4]), (2, 1));
        assert!(correct(&mut g, 4, r#"{"Pawn": null}"#));
        assert_eq!((g.board[7].warriors[4], g.warrior_supply(4)), (0, 18));
        assert!(
            !correct(&mut g, 4, r#"{"Pawn": 12}"#),
            "non entra nelle foreste"
        );
        assert!(
            !correct(&mut g, 0, r#"{"Pawn": 3}"#),
            "la Marquise non ha pedine"
        );
    }

    #[test]
    fn buildings_need_a_free_slot_and_their_owner() {
        let mut g = table();
        let sawmills = |clearing: usize, count: usize| {
            format!(
                r#"{{"Pieces": {{"piece": {{"Building": "Sawmill"}}, "clearing": {clearing}, "count": {count}}}}}"#
            )
        };
        // la radura 1 ha due spazi
        assert!(!correct(&mut g, 0, &sawmills(1, 3)));
        assert!(correct(&mut g, 0, &sawmills(1, 2)));
        assert!(!correct(&mut g, 1, &sawmills(2, 1)), "è della Marquise");
        // gli altri edifici della radura restano
        assert!(correct(&mut g, 0, &sawmills(1, 1)));
        place_buildings(&mut g, 1, 1, BuildingKind::Roost, 1);
        assert!(correct(&mut g, 0, &sawmills(1, 0)));
        assert_eq!(g.board[1].buildings.len(), 1);
        // Law 6.2.2: sei segherie in tutto
        for clearing in [2, 4, 9] {
            assert!(correct(&mut g, 0, &sawmills(clearing, 2)), "{clearing}");
        }
        assert!(!correct(&mut g, 0, &sawmills(1, 1)));
    }

    #[test]
    fn a_base_stands_only_in_a_clearing_of_its_suit() {
        let mut g = table();
        let base = |clearing: usize| {
            format!(
                r#"{{"Pieces": {{"piece": {{"Building": {{"Base": "fox"}}}}, "clearing": {clearing}, "count": 1}}}}"#
            )
        };
        // sull'Autunno la 1 è di coniglio, la 0 e la 5 di volpe
        assert!(!correct(&mut g, 2, &base(1)));
        assert!(correct(&mut g, 2, &base(0)));
        assert!(!correct(&mut g, 2, &base(5)), "ce n'è una sola");
    }

    #[test]
    fn a_trade_post_put_back_is_not_lost() {
        let mut g = table();
        let posts = |count: usize| {
            format!(
                r#"{{"Pieces": {{"piece": {{"Token": "TradePost"}}, "clearing": 0, "count": {count}}}}}"#
            )
        };
        assert!(correct(&mut g, 3, &posts(1)));
        assert_eq!(g.riverfolk(3).lost_posts, [0; 3]);
        // Law 11.2.5.I: tolta dalla mappa è fuori dalla partita
        g.riverfolk_mut(3).lost_posts = [2, 0, 0];
        assert!(correct(&mut g, 3, &posts(0)));
        assert_eq!(g.riverfolk(3).lost_posts, [3, 0, 0]);
        assert!(correct(&mut g, 3, &posts(1)));
        assert_eq!(g.riverfolk(3).lost_posts, [2, 0, 0]);
    }

    #[test]
    fn points_stay_on_the_track() {
        let mut g = table();
        assert!(correct(&mut g, 1, r#"{"Points": 29}"#));
        assert_eq!(g.vp(1), 29);
        // Law 3.1: a 30 si è già vinto; 3.3.1: con un Dominio attivo i punti non ci sono più
        assert!(!correct(&mut g, 1, r#"{"Points": 30}"#));
        g.players[1].dominance = Some(0);
        assert!(!correct(&mut g, 1, r#"{"Points": 3}"#));
    }

    #[test]
    fn a_card_drawn_too_few_stays_in_the_deck() {
        let mut g = table();
        give(&mut g, 1, "mouse_sword");
        let sappers = [0; 2].map(|_| give(&mut g, 0, "bird_sappers"));
        let deck = g.deck().len();
        let hidden = r#"{"Lose": {"supporters": false, "card": null, "discarded": false}}"#;
        assert!(correct(&mut g, 1, hidden));
        assert_eq!((g.hand(1).len(), g.deck().len()), (0, deck + 1));
        // di due uguali va via quella che un altro aveva visto
        g.reveal(0, &sappers[1..], 1 << 1);
        let known = format!(
            r#"{{"Lose": {{"supporters": false, "card": {}, "discarded": false}}}}"#,
            sappers[0]
        );
        assert!(correct(&mut g, 0, &known));
        assert_eq!((g.hand(0), g.deck().len()), (&sappers[..1], deck + 2));
        assert!(g.discard().is_empty());
    }

    #[test]
    fn a_card_discarded_by_mistake_is_on_the_pile() {
        let mut g = table();
        let anvil = give(&mut g, 0, "fox_anvil");
        let sword = give(&mut g, 1, "mouse_sword");
        let known =
            format!(r#"{{"Lose": {{"supporters": false, "card": {anvil}, "discarded": true}}}}"#);
        assert!(!correct(&mut g, 1, &known), "non ce l'ha");
        assert!(correct(&mut g, 0, &known));
        assert_eq!((g.hand(0), g.discard()), (&[][..], &[anvil][..]));
        // quella di un altro è una qualsiasi: poi il tavolo la nomina
        let hidden = r#"{"Lose": {"supporters": false, "card": null, "discarded": true}}"#;
        assert!(correct(&mut g, 1, hidden));
        assert!(g.hand(1).is_empty() && g.discard().len() == 2);
        assert!(!correct(&mut g, 1, hidden), "non ha più carte");
        assert!(g.deck.contains(&sword) || g.discard.contains(&sword));
        // pescare è il passo del motore, che rimescola gli scarti se serve
        assert!(correct(&mut g, 1, r#"{"Draw": {"supporters": false}}"#));
        g.refresh();
        assert_eq!(
            (g.hand(1).len(), g.stack.last()),
            (1, Some(&Step::Daylight))
        );
        assert!(
            !correct(&mut g, 1, r#"{"Draw": {"supporters": true}}"#),
            "non è l'Alleanza"
        );
    }

    #[test]
    fn nothing_is_corrected_in_the_middle_of_a_move() {
        let mut g = table();
        g.board[0].warriors[0] = 3;
        g.start(Step::MoveOrigin {
            player: 0,
            optional: false,
        });
        assert!(!g.is_between_moves());
        assert!(!correct(&mut g, 0, r#"{"Points": 3}"#));
    }
}
