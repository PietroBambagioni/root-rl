//! Culto delle Lucertole (Law 10). Passi, domande e risposte stanno qui; `state.rs` li esegue
//! come `Step::Lizard`.

use crate::board::{BuildingKind, Piece};
use crate::cards::CardId;
use crate::encoding::Features;
use crate::factions::{Faction, FactionState};
use crate::map::Suit;
use crate::state::{Action, Button, GameState, Question, Step, StepInfo};

/// Law 10.3.2, 10.3.4: giardini di ogni seme.
const GARDENS: usize = 5;
/// Law 10.5.3: punti dello spazio vuoto più a destra con 1, 2... giardini del seme sulla mappa
/// (plancia della fazione).
const GARDEN_VP: [u32; GARDENS] = [0, 2, 2, 3, 4];
/// Law 10.6.3: carte bonus degli spazi scoperti (dati del gioco digitale: il secondo spazio di
/// ogni seme; vedi docs/decisioni.md per la plancia della prima edizione).
const GARDEN_DRAW: [u8; GARDENS] = [0, 1, 0, 0, 0];
/// Law 10.3.2: guerrieri nella radura iniziale.
const STARTING_WARRIORS: u8 = 4;
const SUITS: [Suit; 3] = [Suit::Fox, Suit::Rabbit, Suit::Mouse];

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct LizardState {
    /// Law 10.2.3, 10.5.4: guerrieri nel riquadro degli Accoliti.
    pub(crate) acolytes: u8,
    /// Law 10.3.3, 10.4.1: seme dell'Emarginato (None fino al setup) e se è Odiato.
    pub(crate) outcast: Option<Suit>,
    pub(crate) hated: bool,
    /// Law 10.2.6: la pila delle Anime Perdute, scoperta.
    pub(crate) lost_souls: Vec<CardId>,
    /// Law 10.5: carte mostrate in questo Giorno, fuori dalla mano fino alla Sera (10.6.1).
    pub(crate) revealed: Vec<CardId>,
    /// Law 10.5.3: semi per cui si sono già segnati i punti in questo turno.
    pub(crate) scored: [bool; 3],
}

/// Law 10.5: i rituali del Giorno, uno per carta mostrata.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ritual {
    Build,
    Recruit,
    Score,
    Sacrifice,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LizardStep {
    /// Law 10.3.2: angolo iniziale.
    Corner,
    /// Law 10.3.3: seme dell'Emarginato.
    Outcast,
    /// Law 10.4.1–10.4.2: nuovo Emarginato, poi le Anime Perdute negli scarti (automatico).
    AdjustOutcast,
    /// Law 10.4.3: Cospirazioni, finché si vuole.
    Conspiracies,
    /// Law 10.4.3.I: radura in cui combattere...
    CrusadeBattle,
    /// ...o da cui muovere,
    CrusadeMove,
    /// e battaglia facoltativa nella radura di arrivo, nota quando il movimento è fatto.
    CrusadeFollowUp {
        clearing: Option<usize>,
    },
    /// Law 10.4.3.II: radura e fazione del guerriero da convertire.
    ConvertClearing,
    ConvertTarget {
        clearing: usize,
    },
    /// Law 10.4.3.III: radura ed edificio da santificare.
    SanctifyClearing,
    SanctifyTarget {
        clearing: usize,
    },
    /// Law 10.5: carta da mostrare (o da spendere, per i punti).
    Ritual(Ritual),
    /// Law 10.5.1–10.5.2: radura del seme della carta mostrata.
    BuildClearing {
        suit: Suit,
    },
    RecruitClearing {
        suit: Suit,
    },
}

impl LizardStep {
    pub(crate) const KINDS: usize = 17;

    pub(crate) fn info(self) -> StepInfo {
        let (kind, focus, suit) = match self {
            LizardStep::Corner => (0, None, None),
            LizardStep::Outcast => (1, None, None),
            LizardStep::AdjustOutcast => (2, None, None),
            LizardStep::Conspiracies => (3, None, None),
            LizardStep::CrusadeBattle => (4, None, None),
            LizardStep::CrusadeMove => (5, None, None),
            LizardStep::CrusadeFollowUp { clearing } => (6, clearing, None),
            LizardStep::ConvertClearing => (7, None, None),
            LizardStep::ConvertTarget { clearing } => (8, Some(clearing), None),
            LizardStep::SanctifyClearing => (9, None, None),
            LizardStep::SanctifyTarget { clearing } => (10, Some(clearing), None),
            LizardStep::Ritual(ritual) => (11 + ritual as usize, None, None),
            LizardStep::BuildClearing { suit } => (15, None, Some(suit)),
            LizardStep::RecruitClearing { suit } => (16, None, Some(suit)),
        };
        StepInfo {
            kind,
            focus: [focus, None],
            suit,
            ..StepInfo::default()
        }
    }
}

impl GameState {
    pub(crate) fn lizard(&self, player: usize) -> &LizardState {
        let FactionState::Lizard(l) = &self.players[player].state else {
            unreachable!("stato del Culto chiesto per un'altra fazione");
        };
        l
    }

    pub(crate) fn lizard_mut(&mut self, player: usize) -> &mut LizardState {
        let FactionState::Lizard(l) = &mut self.players[player].state else {
            unreachable!("stato del Culto chiesto per un'altra fazione");
        };
        l
    }

    fn push_lizard(&mut self, player: usize, step: LizardStep) {
        self.stack.push(Step::Lizard { player, step });
    }

    /// La radura è del seme dell'Emarginato.
    pub(crate) fn is_outcast(&self, player: usize, clearing: usize) -> bool {
        self.map.clearings[clearing].suit == self.lizard(player).outcast
    }

    fn outcast_clearings(&self, player: usize) -> impl Iterator<Item = usize> + '_ {
        (0..self.board.len()).filter(move |&c| self.is_outcast(player, c))
    }

    /// Giardini del seme sulla mappa.
    pub(crate) fn gardens_on_map(&self, suit: Suit) -> usize {
        (0..self.board.len())
            .filter(|&c| self.map.clearings[c].suit == Some(suit))
            .flat_map(|c| &self.board[c].buildings)
            .filter(|b| b.kind == BuildingKind::Garden)
            .count()
    }

    /// La domanda del passo in cima alla pila, o None se il passo è automatico (e già eseguito).
    pub(crate) fn lizard_question(&mut self, player: usize, step: LizardStep) -> Option<Question> {
        Some(match step {
            LizardStep::Corner => Question::Clearing(self.corner_options(player)),
            LizardStep::Outcast => Question::Suit(SUITS.to_vec()),
            LizardStep::AdjustOutcast => {
                self.stack.pop();
                self.adjust_outcast(player);
                return None;
            }
            LizardStep::Conspiracies => Question::Buttons(self.conspiracies(player)),
            LizardStep::CrusadeBattle => Question::Clearing(self.crusade_battles(player)),
            LizardStep::CrusadeMove => Question::Clearing(self.crusade_moves(player)),
            LizardStep::CrusadeFollowUp { clearing } => {
                let defenders = clearing
                    .filter(|&c| self.board[c].warriors[player] > 0)
                    .map_or(Vec::new(), |c| self.battle_defenders(player, c));
                Question::OptionalPlayer(defenders)
            }
            LizardStep::ConvertClearing => Question::Clearing(self.convert_clearings(player)),
            LizardStep::ConvertTarget { clearing } => {
                Question::Player(self.convert_targets(player, clearing))
            }
            LizardStep::SanctifyClearing => Question::Clearing(self.sanctify_clearings(player)),
            LizardStep::SanctifyTarget { clearing } => {
                Question::Piece(self.sanctify_targets(player, clearing))
            }
            LizardStep::Ritual(ritual) => Question::Card {
                cards: self.ritual_cards(player, ritual),
                optional: false,
            },
            LizardStep::BuildClearing { suit } => {
                Question::Clearing(self.garden_clearings(player, suit))
            }
            LizardStep::RecruitClearing { suit } => {
                Question::Clearing(self.cult_recruit_clearings(player, suit))
            }
        })
    }

    pub(crate) fn lizard_apply(&mut self, player: usize, step: LizardStep, action: Action) {
        match (step, action) {
            (LizardStep::Corner, Action::Clearing(c)) => self.found_cult(player, c),
            (LizardStep::Outcast, Action::Suit(suit)) => {
                self.lizard_mut(player).outcast = Some(suit);
            }
            (LizardStep::Conspiracies, Action::Button(i)) => {
                let button = self.conspiracies(player)[i];
                if button != Button::EndBirdsong {
                    self.push_lizard(player, LizardStep::Conspiracies);
                    self.conspire(player, button);
                }
            }
            (LizardStep::CrusadeBattle, Action::Clearing(clearing)) => {
                self.stack.push(Step::BattleDefender {
                    attacker: player,
                    clearing,
                });
            }
            (LizardStep::CrusadeMove, Action::Clearing(from)) => {
                self.stack.push(Step::MoveDestination { player, from });
            }
            (LizardStep::CrusadeFollowUp { clearing }, Action::Player(defender)) => {
                if let Some(clearing) = clearing {
                    self.begin_battle(player, defender, clearing, None);
                }
            }
            (LizardStep::CrusadeFollowUp { .. }, Action::Pass) => {}
            (LizardStep::ConvertClearing, Action::Clearing(clearing)) => {
                self.push_lizard(player, LizardStep::ConvertTarget { clearing });
            }
            (LizardStep::ConvertTarget { clearing }, Action::Player(enemy)) => {
                self.board[clearing].warriors[enemy] -= 1;
                self.board[clearing].warriors[player] += 1;
                self.warriors_removed(enemy, clearing, 1);
            }
            (LizardStep::SanctifyClearing, Action::Clearing(clearing)) => {
                self.push_lizard(player, LizardStep::SanctifyTarget { clearing });
            }
            (LizardStep::SanctifyTarget { clearing }, Action::Piece(piece)) => {
                self.sanctify(player, clearing, piece);
            }
            (LizardStep::Ritual(ritual), Action::Card(card)) => {
                self.perform_ritual(player, ritual, card);
            }
            (LizardStep::BuildClearing { .. }, Action::Clearing(c)) => {
                self.place_building(player, BuildingKind::Garden, c);
            }
            (LizardStep::RecruitClearing { .. }, Action::Clearing(c)) => {
                self.board[c].warriors[player] += 1;
            }
            _ => unreachable!("risposta {action:?} al passo {step:?} del Culto"),
        }
    }

    /// Law 10.3.2: quattro guerrieri e un giardino nell'angolo, un guerriero in ogni adiacente;
    /// poi l'Emarginato (10.3.3).
    fn found_cult(&mut self, player: usize, corner: usize) {
        self.players[player].corner = Some(corner);
        self.board[corner].warriors[player] += STARTING_WARRIORS;
        self.place_building(player, BuildingKind::Garden, corner);
        for c in self.map.adjacent[corner].clone() {
            if self.can_place(player, c) {
                self.board[c].warriors[player] += 1;
            }
        }
        self.push_lizard(player, LizardStep::Outcast);
    }

    /// Law 10.4: prima l'Emarginato e le Anime Perdute, poi le Cospirazioni; le carte dell'Alba
    /// anche fra un passo e l'altro.
    pub(crate) fn lizard_birdsong(&mut self, player: usize) {
        self.push_lizard(player, LizardStep::Conspiracies);
        self.stack.push(Step::BirdsongCards { player });
        self.push_lizard(player, LizardStep::AdjustOutcast);
    }

    /// Law 10.4.1: il seme più presente fra le Anime Perdute, uccelli esclusi, diventa
    /// l'Emarginato; se lo era già, o se nessun seme è il più presente, l'Emarginato diventa
    /// Odiato. Law 10.4.2: poi le Anime Perdute vanno negli scarti.
    fn adjust_outcast(&mut self, player: usize) {
        let souls = std::mem::take(&mut self.lizard_mut(player).lost_souls);
        let count = |suit: Suit| {
            souls
                .iter()
                .filter(|&&c| self.cards.cards[usize::from(c)].suit == suit)
                .count()
        };
        let counts = SUITS.map(count);
        let top = counts.into_iter().max().unwrap_or(0);
        let first: Vec<Suit> = SUITS
            .into_iter()
            .filter(|&s| counts[s as usize] == top)
            .collect();
        let cult = self.lizard_mut(player);
        match first[..] {
            [only] if cult.outcast != Some(only) => {
                cult.outcast = Some(only);
                cult.hated = false;
            }
            _ => cult.hated = true,
        }
        for card in souls {
            self.put_on_discard_pile(card);
        }
        // Law 2.1: un mazzo rimasto vuoto si riforma appena ci sono scarti
        if self.deck.is_empty() && !self.discard.is_empty() && !self.delayed_refill {
            self.reshuffle();
        }
    }

    /// Law 10.4.3: accoliti da spendere, uno in meno se l'Emarginato è Odiato.
    fn conspiracy_cost(&self, player: usize, button: Button) -> u8 {
        let cost = if button == Button::Sanctify { 3 } else { 2 };
        cost - u8::from(self.lizard(player).hated)
    }

    /// Cospirazioni che si possono compiere ora; la prima chiude il passo.
    fn conspiracies(&self, player: usize) -> Vec<Button> {
        let possible = |b: &Button| match b {
            Button::Crusade => !self.crusade_battles(player).is_empty(),
            Button::CrusadeMove => !self.crusade_moves(player).is_empty(),
            Button::Convert => !self.convert_clearings(player).is_empty(),
            _ => !self.sanctify_clearings(player).is_empty(),
        };
        let acolytes = self.lizard(player).acolytes;
        let mut menu = vec![Button::EndBirdsong];
        menu.extend(
            [
                Button::Crusade,
                Button::CrusadeMove,
                Button::Convert,
                Button::Sanctify,
            ]
            .into_iter()
            .filter(|&b| self.conspiracy_cost(player, b) <= acolytes)
            .filter(possible),
        );
        menu
    }

    /// Law 10.4.3: gli accoliti spesi tornano nella riserva, poi la Cospirazione.
    fn conspire(&mut self, player: usize, button: Button) {
        self.lizard_mut(player).acolytes -= self.conspiracy_cost(player, button);
        match button {
            Button::Crusade => self.push_lizard(player, LizardStep::CrusadeBattle),
            Button::CrusadeMove => {
                self.push_lizard(player, LizardStep::CrusadeFollowUp { clearing: None });
                self.push_lizard(player, LizardStep::CrusadeMove);
            }
            Button::Convert => self.push_lizard(player, LizardStep::ConvertClearing),
            _ => self.push_lizard(player, LizardStep::SanctifyClearing),
        }
    }

    fn crusade_battles(&self, player: usize) -> Vec<usize> {
        let mut clearings = self.battle_clearings(player);
        clearings.retain(|&c| self.is_outcast(player, c));
        clearings
    }

    fn crusade_moves(&self, player: usize) -> Vec<usize> {
        let mut clearings = self.move_origins(player);
        clearings.retain(|&c| self.is_outcast(player, c));
        clearings
    }

    /// Law 10.4.3.I: il movimento della Crociata è arrivato in `to`, dove si può combattere.
    pub(crate) fn crusade_arrives(&mut self, to: usize) {
        if let Some(Step::Lizard {
            step: LizardStep::CrusadeFollowUp { clearing },
            ..
        }) = self.stack.last_mut()
        {
            *clearing = Some(to);
        }
    }

    /// Nemici con un guerriero da convertire nella radura.
    fn convert_targets(&self, player: usize, clearing: usize) -> Vec<usize> {
        let mut enemies = self.enemies(player);
        enemies.retain(|&e| self.board[clearing].warriors[e] > 0);
        enemies
    }

    /// Law 10.4.3.II e G.23: per sostituire un pezzo bisogna poter piazzare il proprio. Il
    /// guerriero c'è sempre: gli accoliti spesi sono appena tornati nella riserva.
    fn convert_clearings(&self, player: usize) -> Vec<usize> {
        self.outcast_clearings(player)
            .filter(|&c| self.can_place(player, c))
            .filter(|&c| !self.convert_targets(player, c).is_empty())
            .collect()
    }

    /// Tipi degli edifici nemici nella radura (ogni tipo è di una sola fazione).
    fn sanctify_targets(&self, player: usize, clearing: usize) -> Vec<Piece> {
        let mut kinds: Vec<Piece> = Vec::new();
        for b in &self.board[clearing].buildings {
            let piece = Piece::Building(b.kind);
            if self.is_enemy(player, b.owner) && !kinds.contains(&piece) {
                kinds.push(piece);
            }
        }
        kinds
    }

    /// Law 10.4.3.III: edificio nemico in una radura dell'Emarginato, con un giardino di quel seme
    /// ancora sulla plancia.
    fn sanctify_clearings(&self, player: usize) -> Vec<usize> {
        let spare = self
            .lizard(player)
            .outcast
            .is_some_and(|s| self.gardens_on_map(s) < GARDENS);
        self.outcast_clearings(player)
            .filter(|&c| spare && self.can_place(player, c))
            .filter(|&c| !self.sanctify_targets(player, c).is_empty())
            .collect()
    }

    /// Law 10.4.3.III: l'edificio tolto vale un punto (3.2.1); al suo posto un giardino.
    fn sanctify(&mut self, player: usize, clearing: usize, piece: Piece) {
        let owner = self.board[clearing]
            .buildings
            .iter()
            .find(|b| Piece::Building(b.kind) == piece && self.is_enemy(player, b.owner))
            .map(|b| b.owner);
        let Some(owner) = owner else {
            unreachable!("edificio scelto fra quelli presenti");
        };
        self.remove_piece(player, owner, clearing, piece);
        self.place_building(player, BuildingKind::Garden, clearing);
    }

    fn card_suit(&self, card: CardId) -> Suit {
        self.cards.cards[usize::from(card)].suit
    }

    /// Law 10.5.1: radure del seme governate con uno spazio libero, se c'è un giardino del seme.
    fn garden_clearings(&self, player: usize, suit: Suit) -> Vec<usize> {
        if self.gardens_on_map(suit) >= GARDENS {
            return Vec::new();
        }
        (0..self.board.len())
            .filter(|&c| self.map.clearings[c].suit == Some(suit))
            .filter(|&c| self.ruler(c) == Some(player))
            .filter(|&c| self.free_slots(c) > 0 && self.can_place(player, c))
            .collect()
    }

    /// Law 10.5.2: radure del seme, se c'è un guerriero nella riserva.
    fn cult_recruit_clearings(&self, player: usize, suit: Suit) -> Vec<usize> {
        if self.warrior_supply(player) == 0 {
            return Vec::new();
        }
        (0..self.board.len())
            .filter(|&c| self.map.clearings[c].suit == Some(suit))
            .filter(|&c| self.can_place(player, c))
            .collect()
    }

    /// Law 10.5: carte della mano con cui si può compiere il rituale. Law 10.2.2: gli uccelli non
    /// sono jolly, servono solo al Sacrificio.
    fn ritual_cards(&self, player: usize, ritual: Ritual) -> Vec<CardId> {
        let possible = |suit: Suit| match ritual {
            Ritual::Sacrifice => suit == Suit::Bird && self.warrior_supply(player) > 0,
            _ if suit == Suit::Bird => false,
            Ritual::Build => !self.garden_clearings(player, suit).is_empty(),
            Ritual::Recruit => !self.cult_recruit_clearings(player, suit).is_empty(),
            // Law 10.5.3: almeno un giardino del seme sulla mappa, una volta per seme
            Ritual::Score => {
                !self.lizard(player).scored[suit as usize] && self.gardens_on_map(suit) > 0
            }
        };
        self.players[player]
            .hand
            .iter()
            .copied()
            .filter(|&c| possible(self.card_suit(c)))
            .collect()
    }

    /// Law 10.5: rituali che si possono compiere ora.
    pub(crate) fn lizard_daylight_buttons(&self, player: usize) -> Vec<Button> {
        [
            (Button::Build, Ritual::Build),
            (Button::Recruit, Ritual::Recruit),
            (Button::Score, Ritual::Score),
            (Button::Sacrifice, Ritual::Sacrifice),
        ]
        .into_iter()
        .filter(|&(_, ritual)| !self.ritual_cards(player, ritual).is_empty())
        .map(|(button, _)| button)
        .collect()
    }

    pub(crate) fn lizard_daylight(&mut self, player: usize, button: Button) -> bool {
        let ritual = match button {
            Button::Build => Ritual::Build,
            Button::Recruit => Ritual::Recruit,
            Button::Score => Ritual::Score,
            Button::Sacrifice => Ritual::Sacrifice,
            _ => return false,
        };
        self.push_lizard(player, LizardStep::Ritual(ritual));
        true
    }

    fn perform_ritual(&mut self, player: usize, ritual: Ritual, card: CardId) {
        let suit = self.card_suit(card);
        if ritual == Ritual::Score {
            // Law 10.5.3: la carta mostrata si spende
            self.play_card(player, card);
            self.lizard_mut(player).scored[suit as usize] = true;
            let vp = GARDEN_VP[self.gardens_on_map(suit) - 1];
            self.score(player, vp);
            return;
        }
        self.players[player].hand.retain(|&c| c != card);
        self.lizard_mut(player).revealed.push(card);
        match ritual {
            Ritual::Build => self.push_lizard(player, LizardStep::BuildClearing { suit }),
            Ritual::Recruit => self.push_lizard(player, LizardStep::RecruitClearing { suit }),
            _ => self.lizard_mut(player).acolytes += 1,
        }
    }

    /// Law 10.6: le carte mostrate tornano in mano (le hanno viste tutti), poi crafting, pesca e
    /// scarto fino a cinque.
    pub(crate) fn lizard_evening(&mut self, player: usize) {
        let cult = self.lizard_mut(player);
        cult.scored = [false; 3];
        let revealed = std::mem::take(&mut cult.revealed);
        self.players[player].hand.extend(&revealed);
        self.reveal(player, &revealed, u8::MAX);
        let n = 1 + self.garden_draw();
        self.stack.extend([
            Step::DiscardDown { player },
            Step::Draw { player, n },
            Step::Craft {
                player,
                first: false,
            },
        ]);
    }

    /// Law 10.6.3: bonus di pesca scoperti.
    fn garden_draw(&self) -> u8 {
        SUITS
            .iter()
            .map(|&s| GARDEN_DRAW.iter().take(self.gardens_on_map(s)).sum::<u8>())
            .sum()
    }

    /// Law 10.2.3: i guerrieri del Culto tolti mentre difende in battaglia diventano accoliti.
    pub(crate) fn revenge(&mut self, defender: usize, warriors: u8) {
        if self.players[defender].faction == Faction::Lizard {
            self.lizard_mut(defender).acolytes += warriors;
        }
    }

    /// Law 10.2.5: per ogni giardino tolto il Culto scarta una carta a caso.
    pub(crate) fn garden_removed(&mut self, player: usize) {
        self.stack.push(Step::DiscardRandom { player });
    }

    /// Voci globali del Culto: stato della plancia, tutto pubblico.
    pub(crate) fn lizard_feature_names(cards: &[String]) -> Vec<String> {
        let suits = |prefix: &str| SUITS.map(|s| format!("lizard:{prefix}:{s:?}"));
        let mut names = vec!["lizard:acolytes".to_string()];
        names.extend(suits("outcast"));
        names.push("lizard:hated".to_string());
        names.extend(suits("scored"));
        names.extend(cards.iter().map(|c| format!("lizard:lost_souls:{c}")));
        names.extend(cards.iter().map(|c| format!("lizard:revealed:{c}")));
        names
    }

    pub(crate) fn lizard_features(kinds: usize) -> usize {
        1 + SUITS.len() + 1 + SUITS.len() + 2 * kinds
    }

    pub(crate) fn encode_lizard(&self, f: &mut Features) {
        let kinds = self.cards.kinds;
        let Some(player) = self.seat_of(Faction::Lizard) else {
            f.skip(Self::lizard_features(kinds));
            return;
        };
        let cult = self.lizard(player);
        f.push(f32::from(cult.acolytes) / 10.0);
        f.one_hot(SUITS.len(), cult.outcast.map(|s| s as usize));
        f.flag(cult.hated);
        for scored in cult.scored {
            f.flag(scored);
        }
        f.counts(kinds, cult.lost_souls.iter().map(|&c| self.kind_of(c)));
        f.counts(kinds, cult.revealed.iter().map(|&c| self.kind_of(c)));
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::SUITS;
    use crate::board::{Building, BuildingKind, Piece, Token, TokenKind};
    use crate::cards::{CardDb, CardId, Item};
    use crate::factions::Faction;
    use crate::map::{Map, Suit};
    use crate::state::{
        Action, Button, Chance, ChanceOutcome, Config, GameState, Pending, Question, Step,
    };
    use crate::testutil::{card, clear_hand, give, place_buildings};

    // Mappa Autunno: 0 volpe, 1 coniglio, 2 topo... (data/maps/fall.json); angoli 0-8 e 2-11.
    const CULT: usize = 1;

    fn new_game(factions: &[Faction]) -> GameState {
        let map = Map::from_json(include_str!("../../../../data/maps/fall.json")).unwrap();
        let cards = CardDb::from_json(include_str!("../../../../data/cards/base.json")).unwrap();
        let config = Config {
            factions: factions.to_vec(),
            seed: 1,
            random_suits: false,
        };
        let mut g = GameState::new(Arc::new(map), Arc::new(cards), config).unwrap();
        let outcome = g.sample_chance().unwrap();
        g.resolve_chance(outcome).unwrap();
        g
    }

    /// Generic, Culto e un'altra fazione senza setup: plance vuote, Emarginato volpe, mani vuote.
    fn cult_with(third: Faction) -> GameState {
        let mut g = new_game(&[Faction::Generic, Faction::Lizard, third]);
        g.stack.truncate(1); // resta Step::Turn: niente setup
        for c in &mut g.board {
            c.warriors = Default::default();
            c.buildings.clear();
        }
        for p in 0..3 {
            clear_hand(&mut g, p);
        }
        g.lizard_mut(CULT).outcast = Some(Suit::Fox);
        g.current = CULT;
        g
    }

    fn cult() -> GameState {
        cult_with(Faction::Generic)
    }

    fn garden(g: &mut GameState, clearing: usize) {
        place_buildings(g, clearing, CULT, BuildingKind::Garden, 1);
    }

    fn clearings_of(g: &GameState, suit: Suit) -> Vec<usize> {
        (0..12)
            .filter(|&c| g.map.clearings[c].suit == Some(suit))
            .collect()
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

    /// Avvia l'Alba del Culto (Emarginato, Anime Perdute, Cospirazioni).
    fn birdsong(g: &mut GameState) {
        g.stack.push(Step::Daylight);
        g.start(Step::Birdsong);
    }

    fn souls(g: &mut GameState, kinds: &[&str]) {
        for kind in kinds {
            let c = give(g, 0, kind);
            g.play_card(0, c);
        }
    }

    #[test]
    fn setup_in_the_corner_opposite_to_another_start() {
        // Law 10.3.2: con il Mastio in 11 l'unico angolo opposto è 2, quindi non si chiede
        let mut g = new_game(&[Faction::Marquise, Faction::Lizard]);
        for c in [11, 11, 5, 4] {
            g.apply(Action::Clearing(c)).unwrap();
        }
        let adjacent = g.map.adjacent[2].clone();
        assert_eq!(g.board[2].warriors[CULT], 4);
        assert_eq!(g.board[2].buildings[0].kind, BuildingKind::Garden);
        for c in 0..12 {
            let expected = match c {
                2 => 4,
                _ => u8::from(adjacent.contains(&c)),
            };
            assert_eq!(g.board[c].warriors[CULT], expected, "radura {c}");
        }
        // Law 10.3.3: poi l'Emarginato
        assert_eq!(
            g.pending(),
            &Pending::Decision {
                player: CULT,
                question: Question::Suit(SUITS.to_vec())
            }
        );
        g.apply(Action::Suit(Suit::Mouse)).unwrap();
        let cult = g.lizard(CULT);
        assert_eq!((cult.outcast, cult.hated), (Some(Suit::Mouse), false));
        // Law 10.3.1: 25 guerrieri in tutto
        assert_eq!(g.warrior_supply(CULT), 25 - 4 - adjacent.len());
    }

    #[test]
    fn setup_takes_any_free_corner_when_no_opposite_is_left() {
        // Law 10.3.2: Marquise in 11 ed Eyrie in 2 occupano la diagonale, restano 0 e 8
        let mut g = new_game(&[Faction::Marquise, Faction::Eyrie, Faction::Lizard]);
        for c in [11, 11, 5, 4] {
            g.apply(Action::Clearing(c)).unwrap();
        }
        g.apply(g.legal_actions()[0]).unwrap(); // leader dell'Eyrie
        assert_eq!(
            g.legal_actions(),
            vec![Action::Clearing(0), Action::Clearing(8)]
        );
    }

    #[test]
    fn gardens_rule_even_over_the_lords_of_the_forest() {
        // Law 10.2.4, 7.2.2
        let mut g = cult_with(Faction::Eyrie);
        g.board[0].warriors = [5, 0, 5, 0, 0];
        assert_eq!(g.ruler(0), Some(2));
        garden(&mut g, 0);
        assert_eq!(g.ruler(0), Some(CULT));
    }

    #[test]
    fn spent_cards_wait_in_the_lost_souls() {
        // Law 10.2.6: ogni carta spesa o scartata da chiunque, anche un Dominio
        let mut g = cult();
        souls(&mut g, &["fox_anvil", "fox_dominance"]);
        assert!(g.discard().is_empty() && g.available_dominance().is_empty());
        assert_eq!(g.lizard(CULT).lost_souls.len(), 2);
        // Law 10.4.2: nell'Alba vanno negli scarti e il Dominio diventa disponibile
        birdsong(&mut g);
        assert_eq!(g.discard(), &[card(&g, "fox_anvil")]);
        assert_eq!(g.available_dominance(), &[card(&g, "fox_dominance")]);
        assert!(g.lizard(CULT).lost_souls.is_empty());
    }

    #[test]
    fn the_most_common_lost_suit_becomes_the_outcast() {
        // Law 10.4.1
        let after = |hated: bool, kinds: &[&str]| {
            let mut g = cult();
            g.lizard_mut(CULT).hated = hated;
            souls(&mut g, kinds);
            birdsong(&mut g);
            (g.lizard(CULT).outcast.unwrap(), g.lizard(CULT).hated)
        };
        // un altro seme: Emarginato, non Odiato; gli uccelli non contano
        assert_eq!(
            after(
                true,
                &[
                    "mouse_sword",
                    "bird_armorers",
                    "bird_sappers",
                    "bird_brutaltactics"
                ]
            ),
            (Suit::Mouse, false)
        );
        // lo stesso seme: Odiato
        assert_eq!(after(false, &["fox_anvil"]), (Suit::Fox, true));
        // parità o pila vuota: resta quello di prima, Odiato
        assert_eq!(
            after(false, &["mouse_sword", "bunny_cobbler"]),
            (Suit::Fox, true)
        );
        assert_eq!(after(false, &[]), (Suit::Fox, true));
        assert_eq!(after(true, &[]), (Suit::Fox, true));
    }

    #[test]
    fn conspiracies_need_acolytes_and_hatred_lowers_the_cost() {
        // Law 10.4.3: la Conversione costa due accoliti, uno se l'Emarginato è Odiato
        let mut g = cult();
        let fox = clearings_of(&g, Suit::Fox)[0];
        g.board[fox].warriors[0] = 2;
        g.lizard_mut(CULT).acolytes = 1;
        souls(&mut g, &["fox_anvil"]); // volpe di nuovo: Odiato
        birdsong(&mut g);
        assert_eq!(buttons(&g), vec![Button::EndBirdsong, Button::Convert]);
        let supply = g.warrior_supply(CULT);
        press(&mut g, Button::Convert);
        // una sola radura e un solo nemico: non si chiede altro
        assert_eq!(g.board[fox].warriors[..2], [1, 1]);
        assert_eq!(g.lizard(CULT).acolytes, 0);
        // l'accolito torna nella riserva e il guerriero ne esce
        assert_eq!(g.warrior_supply(CULT), supply);
        assert!(matches!(g.stack.last(), Some(Step::Daylight)));
    }

    #[test]
    fn without_acolytes_there_is_nothing_to_ask() {
        let mut g = cult();
        g.board[0].warriors = [2, 2, 0, 0, 0]; // 0 è volpe
        g.lizard_mut(CULT).acolytes = 1;
        souls(&mut g, &["mouse_sword", "mouse_mouseinasack", "fox_anvil"]);
        birdsong(&mut g);
        assert!(matches!(g.stack.last(), Some(Step::Daylight)));
    }

    #[test]
    fn convert_cannot_place_at_the_keep() {
        // Law G.23: "enemies of the Marquise cannot replace a Marquise warrior at the keep"
        let mut g = cult_with(Faction::Marquise);
        let fox = clearings_of(&g, Suit::Fox)[0];
        g.board[fox].warriors[2] = 1;
        assert_eq!(g.convert_clearings(CULT), vec![fox]);
        g.board[fox].tokens.push(Token {
            owner: 2,
            kind: TokenKind::Keep,
        });
        assert!(g.convert_clearings(CULT).is_empty());
    }

    #[test]
    fn a_converted_marquise_warrior_can_go_to_the_field_hospital() {
        // Law 6.2.3: "whenever a Marquise warrior is removed", anche fuori da una battaglia
        let mut g = cult_with(Faction::Marquise);
        let fox = clearings_of(&g, Suit::Fox)[0];
        g.board[11].tokens.push(Token {
            owner: 2,
            kind: TokenKind::Keep,
        });
        g.board[fox].warriors[2] = 1;
        let anvil = give(&mut g, 2, "fox_anvil");
        g.lizard_mut(CULT).acolytes = 2;
        g.stack.push(Step::Daylight);
        g.conspire(CULT, Button::Convert);
        g.refresh();
        assert_eq!(g.legal_actions(), vec![Action::Card(anvil), Action::Pass]);
        g.apply(Action::Card(anvil)).unwrap();
        assert_eq!(g.board[11].warriors[2], 1);
    }

    #[test]
    fn sanctify_replaces_a_building_and_scores() {
        // Law 10.4.3.III, 3.2.1; 8.2.4: togliere una Base fa perdere i sostenitori
        let mut g = cult_with(Faction::Alliance);
        let fox = clearings_of(&g, Suit::Fox)[0];
        g.board[fox].buildings.push(Building {
            owner: 2,
            kind: BuildingKind::Base(Suit::Fox),
        });
        let anvil = give(&mut g, 2, "fox_anvil");
        g.players[2].hand.clear();
        g.alliance_mut(2).supporters = vec![anvil];
        g.lizard_mut(CULT).acolytes = 3;
        g.stack.push(Step::Daylight);
        g.conspire(CULT, Button::Sanctify);
        g.refresh();
        assert_eq!(
            g.board[fox].buildings,
            vec![Building {
                owner: CULT,
                kind: BuildingKind::Garden
            }]
        );
        assert_eq!(g.vp(CULT), 1);
        assert_eq!(g.lizard(CULT).acolytes, 0);
        assert!(g.supporters(2).is_empty());
    }

    #[test]
    fn sanctify_asks_which_building_and_needs_a_spare_garden() {
        let mut g = cult_with(Faction::Marquise);
        let fox = clearings_of(&g, Suit::Fox);
        let two = *fox
            .iter()
            .find(|&&c| g.map.clearings[c].slots >= 2)
            .unwrap();
        place_buildings(&mut g, two, 2, BuildingKind::Sawmill, 1);
        place_buildings(&mut g, two, 2, BuildingKind::Recruiter, 1);
        g.lizard_mut(CULT).acolytes = 3;
        g.stack.push(Step::Daylight);
        g.conspire(CULT, Button::Sanctify);
        g.refresh();
        assert_eq!(
            g.legal_actions(),
            vec![
                Action::Piece(Piece::Building(BuildingKind::Sawmill)),
                Action::Piece(Piece::Building(BuildingKind::Recruiter)),
            ]
        );
        // Law 10.3.4: cinque giardini per seme
        for _ in 0..5 {
            garden(&mut g, fox[0]);
        }
        assert!(g.sanctify_clearings(CULT).is_empty());
    }

    #[test]
    fn crusade_battles_only_in_outcast_clearings() {
        // Law 10.4.3.I
        let mut g = cult();
        for c in 0..12 {
            g.board[c].warriors = [1, 1, 0, 0, 0];
        }
        assert_eq!(g.crusade_battles(CULT), clearings_of(&g, Suit::Fox));
        g.lizard_mut(CULT).acolytes = 2;
        g.stack.push(Step::Daylight);
        g.conspire(CULT, Button::Crusade);
        g.refresh();
        let fox = clearings_of(&g, Suit::Fox)[0];
        g.apply(Action::Clearing(fox)).unwrap();
        g.apply(Action::Player(0)).unwrap();
        assert_eq!(g.pending(), &Pending::Chance(Chance::BattleDice));
    }

    #[test]
    fn crusade_moves_then_may_battle_where_it_arrives() {
        // Law 10.4.3.I: movimento da una radura dell'Emarginato, poi battaglia facoltativa
        let start = || {
            let mut g = cult();
            g.board[0].warriors[CULT] = 3; // 0 è volpe
            g.board[1].warriors[0] = 1;
            g.lizard_mut(CULT).acolytes = 2;
            g.stack.push(Step::Daylight);
            g.conspire(CULT, Button::CrusadeMove);
            g.refresh();
            g
        };
        let mut g = start();
        g.apply(Action::Clearing(1)).unwrap();
        g.apply(Action::Number(2)).unwrap();
        assert_eq!(g.board[1].warriors[..2], [1, 2]);
        assert_eq!(g.legal_actions(), vec![Action::Player(0), Action::Pass]);
        g.apply(Action::Player(0)).unwrap();
        assert_eq!(g.pending(), &Pending::Chance(Chance::BattleDice));
        // dove non c'è nessuno il movimento finisce lì
        let mut g = start();
        g.apply(Action::Clearing(3)).unwrap();
        g.apply(Action::Number(1)).unwrap();
        assert!(matches!(g.stack.last(), Some(Step::Daylight)));
    }

    #[test]
    fn only_defending_warriors_become_acolytes() {
        // Law 10.2.3
        let battle = |attacker: usize, defender: usize| {
            let mut g = cult();
            g.stack.push(Step::Daylight);
            g.board[0].warriors = [3, 3, 0, 0, 0];
            g.current = attacker;
            g.begin_battle(attacker, defender, 0, None);
            g.refresh();
            g.resolve_chance(ChanceOutcome::Dice([2, 1])).unwrap();
            (g.board[0].warriors[CULT], g.lizard(CULT).acolytes)
        };
        assert_eq!(battle(0, CULT), (1, 2));
        assert_eq!(battle(CULT, 0), (2, 0));
    }

    #[test]
    fn a_lost_garden_costs_a_random_card() {
        // Law 10.2.5: una carta per giardino; Law 10.2.6: finisce nelle Anime Perdute
        let mut g = cult();
        g.stack.push(Step::Daylight);
        let kept = give(&mut g, CULT, "fox_anvil");
        let lost = give(&mut g, CULT, "mouse_sword");
        garden(&mut g, 0);
        g.board[0].warriors[0] = 1;
        g.current = 0;
        g.begin_battle(0, CULT, 0, None);
        g.refresh();
        g.resolve_chance(ChanceOutcome::Dice([1, 0])).unwrap();
        assert_eq!(
            g.pending(),
            &Pending::Chance(Chance::RandomCard { cards: 2 })
        );
        g.resolve_chance(ChanceOutcome::Index(1)).unwrap();
        assert_eq!(g.hand(CULT), &[kept]);
        assert_eq!(g.lizard(CULT).lost_souls, vec![lost]);
        // con la mano vuota non succede nulla
        let mut g = cult();
        g.stack.push(Step::Daylight);
        garden(&mut g, 0);
        g.remove_piece(0, CULT, 0, Piece::Building(BuildingKind::Garden));
        g.refresh();
        assert!(matches!(g.stack.last(), Some(Step::Daylight)));
    }

    #[test]
    fn rituals_reveal_one_card_each() {
        // Law 10.5.1–10.5.2, 10.5.4; 10.2.2: gli uccelli non sono jolly
        let mut g = cult();
        g.board[0].warriors[CULT] = 1; // volpe, un solo spazio
        let anvil = give(&mut g, CULT, "fox_anvil");
        let bird = give(&mut g, CULT, "bird_armorers");
        let steel = give(&mut g, CULT, "fox_foxfolksteel");
        g.start(Step::Daylight);
        assert_eq!(
            buttons(&g),
            vec![
                Button::EndDaylight,
                Button::Build,
                Button::Recruit,
                Button::Sacrifice
            ]
        );
        press(&mut g, Button::Build);
        assert_eq!(
            g.legal_actions(),
            vec![Action::Card(anvil), Action::Card(steel)]
        );
        g.apply(Action::Card(anvil)).unwrap();
        // governa solo la 0: il giardino va lì
        assert_eq!(g.gardens_on_map(Suit::Fox), 1);
        assert_eq!(g.board[0].buildings[0].kind, BuildingKind::Garden);
        press(&mut g, Button::Recruit);
        // resta una sola carta volpe: si sceglie la radura
        let fox = clearings_of(&g, Suit::Fox);
        assert_eq!(
            g.legal_actions(),
            fox.iter().map(|&c| Action::Clearing(c)).collect::<Vec<_>>()
        );
        g.apply(Action::Clearing(fox[1])).unwrap();
        assert_eq!(g.board[fox[1]].warriors[CULT], 1);
        press(&mut g, Button::Sacrifice);
        assert_eq!(g.lizard(CULT).acolytes, 1);
        assert!(g.hand(CULT).is_empty());
        assert_eq!(g.lizard(CULT).revealed, vec![anvil, steel, bird]);
        // Law 10.6.1: nella Sera tornano in mano, e gli altri sanno quali sono
        g.stack.clear();
        g.stack.push(Step::Daylight);
        g.start(Step::Evening);
        for c in [anvil, steel, bird] {
            assert!(g.hand(CULT).contains(&c));
            assert!(g.known_by(CULT, 0).contains(&c));
        }
        assert!(g.lizard(CULT).revealed.is_empty());
    }

    #[test]
    fn scoring_spends_the_card_once_per_suit() {
        // Law 10.5.3: punti dello spazio scoperto, con 1–5 giardini del seme
        for (gardens, vp) in [(1, 0), (2, 2), (3, 2), (4, 3), (5, 4)] {
            let mut g = cult();
            let first = give(&mut g, CULT, "fox_anvil");
            give(&mut g, CULT, "fox_foxfolksteel");
            give(&mut g, CULT, "mouse_sword");
            for _ in 0..gardens {
                garden(&mut g, 0);
            }
            g.start(Step::Daylight);
            press(&mut g, Button::Score);
            // senza giardini topo quella carta non si può usare
            g.apply(Action::Card(first)).unwrap();
            assert_eq!(g.vp(CULT), vp, "{gardens} giardini");
            assert_eq!(g.lizard(CULT).lost_souls, vec![first]);
            // la seconda volpe non segna più in questo turno
            assert!(!buttons(&g).contains(&Button::Score));
        }
    }

    #[test]
    fn evening_crafts_with_outcast_gardens_only() {
        // Law 10.2.1, 10.6.2: con l'Emarginato volpe contano solo i giardini nelle radure volpe
        let craftable = |outcast: Suit| {
            let mut g = cult();
            g.lizard_mut(CULT).outcast = Some(outcast);
            let mouse = clearings_of(&g, Suit::Mouse)[0];
            garden(&mut g, mouse);
            let sack = give(&mut g, CULT, "mouse_mouseinasack");
            g.stack.push(Step::Daylight);
            g.start(Step::Evening);
            (g, sack)
        };
        let (g, sack) = craftable(Suit::Fox);
        assert!(g.hand(CULT).contains(&sack) && matches!(g.stack.last(), Some(Step::Daylight)));
        let (mut g, sack) = craftable(Suit::Mouse);
        assert_eq!(g.legal_actions(), vec![Action::Card(sack), Action::Pass]);
        g.apply(Action::Card(sack)).unwrap();
        assert_eq!(g.items(CULT), &[Item::Sack]);
    }

    #[test]
    fn evening_draws_one_card_plus_the_uncovered_bonuses() {
        // Law 10.6.3: una carta, più una per ogni seme con almeno due giardini
        let drawn = |gardens: &[(Suit, usize)]| {
            let mut g = cult();
            for &(suit, n) in gardens {
                let c = clearings_of(&g, suit)[0];
                place_buildings(&mut g, c, CULT, BuildingKind::Garden, n);
            }
            g.stack.push(Step::Daylight);
            g.start(Step::Evening);
            g.hand(CULT).len()
        };
        assert_eq!(drawn(&[(Suit::Fox, 1)]), 1);
        assert_eq!(drawn(&[(Suit::Rabbit, 2)]), 2);
        assert_eq!(drawn(&[(Suit::Fox, 2), (Suit::Mouse, 5)]), 3);
    }

    #[test]
    fn everything_on_the_board_of_the_cult_is_observed() {
        let g = cult();
        let observed = |change: &dyn Fn(&mut GameState)| {
            let mut h = g.clone();
            change(&mut h);
            for viewer in 0..3 {
                assert_ne!(g.observe(viewer), h.observe(viewer));
            }
        };
        let anvil: CardId = card(&g, "fox_anvil");
        observed(&|h| h.lizard_mut(CULT).acolytes += 1);
        observed(&|h| h.lizard_mut(CULT).hated = true);
        observed(&|h| h.lizard_mut(CULT).outcast = Some(Suit::Rabbit));
        observed(&|h| h.lizard_mut(CULT).scored[2] = true);
        observed(&|h| h.lizard_mut(CULT).lost_souls.push(anvil));
        observed(&|h| h.lizard_mut(CULT).revealed.push(anvil));
        observed(&|h| garden(h, 0));
    }
}
