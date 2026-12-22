//! Fazioni ai seggi. Le regole di ciascuna sono nei passi della pila (`state.rs`) e nei moduli
//! della fazione; qui solo le proprietà che servono alle regole comuni.

use serde::Serialize;

use crate::board::{BuildingKind, Piece, TokenKind};
use crate::state::{Button, GameState, Step};
use alliance::AllianceState;
use corvid::CorvidState;
use duchy::{DuchyState, DuchyStep};
use eyrie::EyrieState;
use hundreds::HundredsState;
use keepers::KeepersState;
use lizard::LizardState;
use riverfolk::{RiverfolkState, RiverfolkStep};
use vagabond::VagabondState;

pub(crate) mod alliance;
pub(crate) mod corvid;
pub(crate) mod duchy;
pub(crate) mod eyrie;
pub(crate) mod hundreds;
pub(crate) mod keepers;
pub(crate) mod lizard;
pub(crate) mod marquise;
pub(crate) mod riverfolk;
pub mod vagabond;

/// Stato proprio di una fazione oltre ai pezzi sulla mappa, alla mano e ai punti.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub(crate) enum FactionState {
    /// Tutto lo stato è sulla mappa (Marquise, Generic).
    Board,
    Eyrie(EyrieState),
    Alliance(AllianceState),
    Vagabond(VagabondState),
    Lizard(LizardState),
    Riverfolk(RiverfolkState),
    Duchy(DuchyState),
    Corvid(CorvidState),
    Hundreds(HundredsState),
    Keepers(KeepersState),
}

impl FactionState {
    pub(crate) fn new(faction: Faction) -> Self {
        match faction {
            Faction::Eyrie => FactionState::Eyrie(EyrieState::new()),
            Faction::Alliance => FactionState::Alliance(AllianceState::default()),
            Faction::Vagabond => FactionState::Vagabond(VagabondState::default()),
            Faction::Lizard => FactionState::Lizard(LizardState::default()),
            Faction::Riverfolk => FactionState::Riverfolk(RiverfolkState::default()),
            Faction::Duchy => FactionState::Duchy(DuchyState::default()),
            Faction::Corvid => FactionState::Corvid(CorvidState::default()),
            Faction::Hundreds => FactionState::Hundreds(HundredsState::default()),
            Faction::Keepers => FactionState::Keepers(KeepersState::default()),
            Faction::Marquise | Faction::Generic => FactionState::Board,
        }
    }

    pub(crate) fn eyrie(&self) -> Option<&EyrieState> {
        match self {
            FactionState::Eyrie(e) => Some(e),
            _ => None,
        }
    }

    pub(crate) fn alliance(&self) -> Option<&AllianceState> {
        match self {
            FactionState::Alliance(a) => Some(a),
            _ => None,
        }
    }

    pub(crate) fn vagabond(&self) -> Option<&VagabondState> {
        match self {
            FactionState::Vagabond(v) => Some(v),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum Faction {
    Marquise,
    Eyrie,
    Alliance,
    Vagabond,
    /// Solo per i test delle regole comuni: nessun setup né azioni di fazione; le officine
    /// fanno da pezzi di crafting. Non usarla in partite vere.
    Generic,
    // Le fazioni di espansione stanno dopo Generic: è l'ordine del one-hot nell'osservazione
    /// Culto delle Lucertole (Law 10).
    Lizard,
    /// Compagnia del Fiume (Law 11).
    Riverfolk,
    /// Ducato Sotterraneo (Law 12).
    Duchy,
    /// Congiura dei Corvi (Law 13).
    Corvid,
    /// Signore delle Centurie (Law 14).
    Hundreds,
    /// Custodi di Ferro (Law 15).
    Keepers,
}

impl Faction {
    /// Le fazioni fuori dalla scatola base: in `root-ai` manca il loro profilo.
    pub fn is_expansion(self) -> bool {
        self as usize > Faction::Generic as usize
    }

    /// Law 4.1.1: pezzi di crafting della fazione (sezione Crafting della sua scheda). Il
    /// Vagabondo esaurisce martelli (9.2.1) e la Compagnia impegna fondi (11.2.1): non ne hanno.
    pub(crate) fn crafts_with(self, piece: Piece) -> bool {
        match self {
            Faction::Marquise | Faction::Generic => {
                piece == Piece::Building(BuildingKind::Workshop)
            }
            // Law 7.2.1
            Faction::Eyrie => piece == Piece::Building(BuildingKind::Roost),
            // Law 8.2.1
            Faction::Alliance => piece == Piece::Token(TokenKind::Sympathy),
            // Law 10.2.1
            Faction::Lizard => piece == Piece::Building(BuildingKind::Garden),
            // Law 12.2.1
            Faction::Duchy => matches!(
                piece,
                Piece::Building(BuildingKind::Citadel | BuildingKind::Market)
            ),
            // Law 13.2.1: i complotti, coperti o scoperti
            Faction::Corvid => matches!(
                piece,
                Piece::Token(
                    TokenKind::Plot
                        | TokenKind::Bomb
                        | TokenKind::Snare
                        | TokenKind::Extortion
                        | TokenKind::Raid
                )
            ),
            // Law 14.2.1
            Faction::Hundreds => piece == Piece::Building(BuildingKind::Stronghold),
            // Law 15.2.3: le stazioni, di qualsiasi tipo
            Faction::Keepers => matches!(piece, Piece::Building(BuildingKind::Waystation(..))),
            Faction::Vagabond | Faction::Riverfolk => false,
        }
    }

    /// Azioni del Giorno a inizio turno (Marquise: 3, Law 6.5; Ducato: 2, 12.5.1; Corvi: 3, 13.5).
    pub(crate) fn daylight_actions(self) -> u8 {
        match self {
            Faction::Marquise | Faction::Corvid => 3,
            Faction::Duchy => 2,
            _ => 0,
        }
    }

    /// Law 5.1.7: le fazioni si preparano in ordine di lettera di setup (A, B, ...).
    /// None: nessun setup di fazione.
    pub(crate) fn setup_letter(self) -> Option<char> {
        match self {
            Faction::Marquise => Some('A'),
            Faction::Eyrie => Some('B'),
            Faction::Alliance => Some('C'),
            Faction::Vagabond => Some('D'),
            // E è il secondo Vagabondo
            Faction::Lizard => Some('F'),
            Faction::Riverfolk => Some('G'),
            Faction::Duchy => Some('H'),
            Faction::Corvid => Some('I'),
            Faction::Hundreds => Some('J'),
            Faction::Keepers => Some('K'),
            Faction::Generic => None,
        }
    }

    /// Guerrieri della fazione (Law 1.5.1; sezioni Setup), senza il Signore della Guerra (14.2.2).
    pub(crate) fn warriors(self) -> usize {
        match self {
            Faction::Marquise | Faction::Generic => marquise::WARRIORS,
            Faction::Eyrie => eyrie::WARRIORS,
            Faction::Alliance => alliance::WARRIORS,
            Faction::Vagabond => 0,
            Faction::Lizard => lizard::WARRIORS,
            Faction::Riverfolk => riverfolk::WARRIORS,
            Faction::Duchy => duchy::WARRIORS,
            Faction::Corvid => corvid::WARRIORS,
            Faction::Hundreds => hundreds::WARRIORS,
            Faction::Keepers => keepers::WARRIORS,
        }
    }

    /// Fazioni che partono da una radura d'angolo (Law 6.3.2, 7.3.2, 10.3.2, 12.3.3, 14.3.2,
    /// 15.3.3).
    pub(crate) fn starts_in_corner(self) -> bool {
        matches!(
            self,
            Faction::Marquise
                | Faction::Eyrie
                | Faction::Lizard
                | Faction::Duchy
                | Faction::Hundreds
                | Faction::Keepers
        )
    }
}

/// Agganci delle fazioni di espansione nelle regole comuni.
impl GameState {
    /// Seggio di una fazione che può essere in gioco una volta sola.
    pub(crate) fn seat_of(&self, faction: Faction) -> Option<usize> {
        self.players.iter().position(|p| p.faction == faction)
    }

    /// Law 1.5.1, 1.5.3: guerrieri nella riserva, cioè né sulla mappa né su una plancia.
    pub(crate) fn warrior_supply(&self, player: usize) -> usize {
        let total = self.players[player].faction.warriors();
        total.saturating_sub(self.warriors_in_play(player))
    }

    /// Guerrieri sulla mappa, sulla propria plancia e su quella della Compagnia (11.2.6.I).
    fn warriors_in_play(&self, player: usize) -> usize {
        let on_map: usize = self
            .board
            .iter()
            .map(|c| usize::from(c.warriors[player]))
            .sum();
        let on_boards: u8 = self
            .players
            .iter()
            .enumerate()
            .map(|(p, other)| match &other.state {
                FactionState::Alliance(a) if p == player => a.officers,
                FactionState::Lizard(l) if p == player => l.acolytes,
                FactionState::Duchy(d) if p == player => d.burrow,
                FactionState::Riverfolk(r) => r.held(player),
                _ => 0,
            })
            .sum();
        // Law 14.2.2: il Signore della Guerra sta nella radura ma non viene dalla riserva
        let warlord = match &self.players[player].state {
            FactionState::Hundreds(h) => usize::from(h.warlord.is_some()),
            _ => 0,
        };
        on_map + usize::from(on_boards) - warlord
    }

    pub(crate) fn expansion_daylight_buttons(&self, player: usize) -> Vec<Button> {
        match self.players[player].faction {
            Faction::Lizard => self.lizard_daylight_buttons(player),
            Faction::Riverfolk => self.riverfolk_daylight_buttons(player),
            Faction::Duchy => self.duchy_daylight_buttons(player),
            Faction::Corvid => self.corvid_daylight_buttons(player),
            Faction::Hundreds => self.hundreds_daylight_buttons(player),
            Faction::Keepers => self.keepers_daylight_buttons(player),
            _ => Vec::new(),
        }
    }

    /// Prepara l'azione del Giorno di una fazione di espansione; `false` se il bottone è uno di
    /// quelli comuni a tutti.
    pub(crate) fn expansion_daylight(&mut self, player: usize, button: Button) -> bool {
        match self.players[player].faction {
            Faction::Lizard => self.lizard_daylight(player, button),
            Faction::Riverfolk => self.riverfolk_daylight(player, button),
            Faction::Duchy => self.duchy_daylight(player, button),
            Faction::Corvid => self.corvid_daylight(player, button),
            Faction::Hundreds => self.hundreds_daylight(player, button),
            Faction::Keepers => self.keepers_daylight(player, button),
            _ => false,
        }
    }

    /// Mette in pila i passi dell'Alba, in ordine inverso.
    pub(crate) fn expansion_birdsong(&mut self, player: usize) {
        match self.players[player].faction {
            Faction::Lizard => self.lizard_birdsong(player),
            Faction::Riverfolk => self.stack.push(Step::Riverfolk {
                player,
                step: RiverfolkStep::Business,
            }),
            Faction::Duchy => self.stack.push(Step::Duchy {
                player,
                step: DuchyStep::Muster,
            }),
            Faction::Corvid => self.corvid_birdsong(player),
            Faction::Hundreds => self.hundreds_birdsong(player),
            Faction::Keepers => self.keepers_birdsong(player),
            _ => {}
        }
    }

    /// Mette in pila i passi della Sera, in ordine inverso.
    pub(crate) fn expansion_evening(&mut self, player: usize) {
        match self.players[player].faction {
            Faction::Lizard => self.lizard_evening(player),
            Faction::Riverfolk => self.riverfolk_evening(player),
            Faction::Duchy => self.duchy_evening(player),
            Faction::Corvid => self.corvid_evening(player),
            Faction::Hundreds => self.hundreds_evening(player),
            Faction::Keepers => self.keepers_evening(player),
            _ => {}
        }
    }

    /// Reazioni alla rimozione di un edificio o segnalino di `taker`. Law 1.5.4: vanno in pila, e
    /// si risolvono quando tutti i pezzi sono stati tolti.
    pub(crate) fn piece_removed(
        &mut self,
        dealer: usize,
        taker: usize,
        clearing: usize,
        piece: Piece,
    ) {
        match self.players[taker].faction {
            Faction::Alliance => self.alliance_piece_removed(dealer, taker, clearing, piece),
            Faction::Lizard => self.garden_removed(taker),
            Faction::Riverfolk => self.trade_post_removed(taker, clearing),
            Faction::Duchy => self.duchy_piece_removed(taker, piece),
            Faction::Corvid => self.plot_removed(taker, clearing, piece),
            Faction::Keepers => self.relic_removed(dealer, piece),
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::keepers::{self, KeepersStep};
    use super::{corvid, Faction, FactionState};
    use crate::board::{Piece, TokenKind, BURROW};
    use crate::cards::CardId;
    use crate::rng::Rng;
    use crate::state::{Action, GameState, Pending, Question, Step};
    use crate::testutil::new_game_on;

    /// Fazioni di espansione già scritte.
    const EXPANSIONS: [Faction; 6] = [
        Faction::Lizard,
        Faction::Riverfolk,
        Faction::Duchy,
        Faction::Corvid,
        Faction::Hundreds,
        Faction::Keepers,
    ];
    const BASE: [Faction; 4] = [
        Faction::Marquise,
        Faction::Eyrie,
        Faction::Alliance,
        Faction::Vagabond,
    ];
    const MAPS: [&str; 4] = ["fall", "winter", "lake", "mountain"];

    /// Tutte le carte del mazzo, ovunque siano.
    fn all_cards(g: &GameState) -> Vec<CardId> {
        let mut cards = [&g.deck[..], &g.discard, &g.available_dominance].concat();
        for p in &g.players {
            cards.extend(p.hand.iter().chain(&p.crafted).chain(&p.dominance));
            match &p.state {
                FactionState::Eyrie(e) => {
                    cards.extend(e.decree.iter().flatten().filter_map(|c| match c {
                        crate::factions::eyrie::DecreeCard::Card(id) => Some(*id),
                        crate::factions::eyrie::DecreeCard::Vizier => None,
                    }))
                }
                FactionState::Alliance(a) => cards.extend(&a.supporters),
                FactionState::Lizard(l) => cards.extend(l.lost_souls.iter().chain(&l.revealed)),
                FactionState::Duchy(d) => cards.extend(&d.revealed),
                FactionState::Keepers(k) => {
                    cards.extend(k.retinue.iter().flatten().filter_map(|c| match c {
                        keepers::RetinueCard::Card(id) => Some(*id),
                        keepers::RetinueCard::Faithful => None,
                    }))
                }
                FactionState::Board
                | FactionState::Vagabond(_)
                | FactionState::Riverfolk(_)
                | FactionState::Corvid(_)
                | FactionState::Hundreds(_) => {}
            }
        }
        cards.sort_unstable();
        cards
    }

    /// Law 1.5.1: i pezzi sono limitati da quelli in scatola.
    fn limit(piece: Piece) -> usize {
        use crate::board::{BuildingKind as B, TokenKind as T};
        match piece {
            Piece::Building(B::Sawmill | B::Workshop | B::Recruiter) => 6,
            Piece::Building(B::Roost) => 7,
            Piece::Building(B::Base(_)) => 1,
            Piece::Building(B::Garden) => 15,
            Piece::Building(B::Citadel | B::Market) => 3,
            Piece::Building(B::Stronghold) => 6,
            Piece::Building(B::Waystation(..)) => 1,
            Piece::Token(T::Keep) => 1,
            Piece::Token(T::Wood) => 8,
            Piece::Token(T::Sympathy) => 10,
            Piece::Token(T::TradePost) => 9,
            Piece::Token(T::Tunnel) => 3,
            Piece::Token(T::Plot) => 8,
            Piece::Token(T::Bomb | T::Snare | T::Extortion | T::Raid) => 2,
            Piece::Token(T::Mob) => 5,
            Piece::Token(T::Relic(_, value)) => [0, 1, 1, 2][usize::from(value)],
        }
    }

    fn check(g: &GameState, cards: &[CardId]) {
        assert_eq!(all_cards(g), cards, "carte perse o doppie");
        for (p, player) in g.players.iter().enumerate() {
            let used = g.warriors_in_play(p);
            assert!(used <= player.faction.warriors(), "troppi guerrieri a {p}");
        }
        let mut pieces: BTreeMap<String, (Piece, usize)> = BTreeMap::new();
        for (c, state) in g.board.iter().enumerate() {
            let used = state.buildings.len() + usize::from(state.ruin);
            assert!(used <= usize::from(g.map.clearings[c].slots), "radura {c}");
            let buildings = state.buildings.iter().map(|b| Piece::Building(b.kind));
            let tokens = state.tokens.iter().map(|t| Piece::Token(t.kind));
            for piece in buildings.chain(tokens) {
                pieces.entry(format!("{piece:?}")).or_insert((piece, 0)).1 += 1;
            }
        }
        for (name, (piece, n)) in pieces {
            assert!(n <= limit(piece), "{n} pezzi {name}");
        }
        if let Some(p) = g.seat_of(Faction::Hundreds) {
            let items = &g.players[p].items;
            // Law 14.2.4: quattro per tracciato, più quello che si sta scambiando
            assert!(items.len() <= 9, "Tesoro: {items:?}");
            if let Some(c) = g.hundreds(p).warlord {
                assert!(
                    g.board[c].warriors[p] > 0,
                    "Signore della Guerra fuori da {c}"
                );
            }
        }
        if let Some(p) = g.seat_of(Faction::Keepers) {
            // Law 15.2.1, 15.2.2: dodici reliquie fra foreste, radure e plancia (una può essere
            // in mano a chi la sta spostando), tre stazioni
            let k = g.keepers(p);
            let relics = |c: &crate::board::ClearingState| {
                let relic = |t: &&crate::board::Token| matches!(t.kind, TokenKind::Relic(..));
                c.tokens.iter().filter(relic).count()
            };
            let total = g.board.iter().map(relics).sum::<usize>()
                + k.forests.iter().map(Vec::len).sum::<usize>()
                + k.pile.len()
                + k.recovered.iter().map(|&n| usize::from(n)).sum::<usize>();
            let moving = |s: &Step| {
                matches!(
                    s,
                    Step::Keepers {
                        step: KeepersStep::Trophy { .. } | KeepersStep::Unearth { .. },
                        ..
                    }
                )
            };
            let moving = g.stack.iter().filter(|s| moving(s)).count();
            let setup = g.players[p].corner.is_none() && total == 0;
            assert!(
                setup || total + moving == 12,
                "reliquie: {total} e {moving}"
            );
            assert!(g.board.iter().map(|c| c.buildings_of(p)).sum::<usize>() <= 3);
            assert!(k.retinue.iter().map(Vec::len).sum::<usize>() <= 10);
        }
        if let Some(p) = g.seat_of(Faction::Corvid) {
            // un tipo per ogni segnalino coperto, due segnalini per tipo in tutto
            for plot in corvid::PLOTS {
                let faceup = g.board.iter().flat_map(|c| &c.tokens);
                let faceup = faceup.filter(|t| t.kind == plot.token()).count();
                let hidden = g.corvid(p).hidden.iter().flatten();
                let hidden = hidden.filter(|&&h| h == plot).count();
                assert!(faceup + hidden <= 2, "troppi {plot:?}");
            }
            for (c, state) in g.board.iter().enumerate() {
                let facedown = state.tokens.iter().any(|t| t.kind == TokenKind::Plot);
                assert_eq!(facedown, g.corvid(p).hidden[c].is_some(), "radura {c}");
            }
        }
    }

    /// Gioca a caso fino alla fine o a `steps` decisioni; `true` se la partita è finita.
    fn play(g: &mut GameState, seed: u64, steps: usize) -> bool {
        let cards: Vec<CardId> = all_cards(g);
        let mut pick = Rng::new(seed ^ 0x6c1f);
        for step in 0..steps {
            match g.pending() {
                Pending::GameOver { .. } => return true,
                Pending::Chance(_) => {
                    let outcome = g.sample_chance().unwrap();
                    g.resolve_chance(outcome).unwrap();
                }
                Pending::Decision { .. } => {
                    let actions: Vec<Action> = g.legal_actions();
                    assert!(!actions.is_empty(), "{:?} {:?}", g.pending(), g.stack);
                    if step % 64 == 0 {
                        // ogni azione ha un indice, e l'indice il suo nome
                        let names = g.action_names();
                        for &a in &actions {
                            let name = &names[g.encode_action(a).unwrap()];
                            match (a, g.pending()) {
                                (
                                    Action::Button(i),
                                    Pending::Decision {
                                        question: Question::Buttons(b),
                                        ..
                                    },
                                ) => assert_eq!(name, &format!("button:{:?}", b[i])),
                                (Action::Clearing(BURROW), _) => assert_eq!(name, "burrow"),
                                (Action::Piece(p), _) => {
                                    let letters = |s: &str| -> String {
                                        s.chars().filter(|c| c.is_alphanumeric()).collect()
                                    };
                                    let kind = letters(name.strip_prefix("piece:").unwrap());
                                    assert!(letters(&format!("{p:?}")).ends_with(&kind));
                                }
                                _ => {}
                            }
                        }
                        // l'osservazione non dipende da quello che chi guarda non sa
                        let viewer = step / 64 % g.players.len();
                        let world = g.determinize(viewer, step as u64);
                        assert_eq!(g.observe(viewer), world.observe(viewer));
                        check(&world, &cards);
                    }
                    let a = actions[pick.below(actions.len() as u64) as usize];
                    g.apply(a).unwrap();
                }
            }
            check(g, &cards);
        }
        false
    }

    /// 48 partite a caso con la fazione `new` e altre 1–4 fra tutte, sulle quattro mappe.
    fn random_games(new: Faction) {
        let (mut finished, mut games, mut turns) = (0, 0, 0);
        for seed in 0..48u64 {
            let mut rng = Rng::new(seed ^ 0x3a7);
            let mut others: Vec<Faction> = BASE.into_iter().chain(EXPANSIONS).collect();
            others.retain(|&f| f != new);
            let order = rng.permutation(others.len());
            let n = 1 + rng.below(4) as usize;
            let mut factions: Vec<Faction> = order.into_iter().take(n).map(|i| others[i]).collect();
            factions.insert(rng.below(n as u64 + 1) as usize, new);
            let map = MAPS[seed as usize % 4];
            let Ok(mut g) = new_game_on(map, &factions, seed) else {
                // Law 5: al massimo quattro fazioni negli angoli
                let corners = factions.iter().filter(|f| f.starts_in_corner()).count();
                assert!(corners > 4, "{factions:?}");
                continue;
            };
            games += 1;
            finished += usize::from(play(&mut g, seed, 6_000));
            turns += g.turn();
        }
        eprintln!("{new:?}: finite {finished} su {games}, {turns} giri in tutto");
        assert!(
            finished * 3 > games,
            "{new:?}: finite {finished} partite su {games}"
        );
    }

    // un test per fazione, così girano in parallelo
    #[test]
    fn random_games_with_the_lizards() {
        random_games(Faction::Lizard);
    }

    #[test]
    fn random_games_with_the_riverfolk() {
        random_games(Faction::Riverfolk);
    }

    #[test]
    fn random_games_with_the_duchy() {
        random_games(Faction::Duchy);
    }

    #[test]
    fn random_games_with_the_corvids() {
        random_games(Faction::Corvid);
    }

    #[test]
    fn random_games_with_the_hundreds() {
        random_games(Faction::Hundreds);
    }

    #[test]
    fn random_games_with_the_keepers() {
        random_games(Faction::Keepers);
    }
}
