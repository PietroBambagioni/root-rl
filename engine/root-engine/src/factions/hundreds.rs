//! Signore delle Centurie (Law 14). Passi, domande e risposte stanno qui; `state.rs` li esegue
//! come `Step::Hundreds`.
//!
//! Il Signore della Guerra (14.2.2) è un guerriero: sta nel conteggio della sua radura, e
//! `HundredsState::warlord` dice qual è. Il Tesoro (14.2.4) sono gli oggetti del giocatore.

use serde::Serialize;

use crate::board::{BuildingKind, Token, TokenKind, MAX_CLEARINGS, MAX_PLAYERS};
use crate::cards::{CardId, CraftEffect, Item};
use crate::encoding::Features;
use crate::factions::vagabond::ItemState;
use crate::factions::{Faction, FactionState};
use crate::map::Suit;
use crate::state::{Action, Button, GameState, Question, Step, StepInfo};

/// Law 14.3.1, senza contare il Signore della Guerra.
pub(crate) const WARRIORS: usize = 20;
const STRONGHOLDS: usize = 6;
/// Law C.4: segnalini folla in scatola.
const MOBS: usize = 5;
/// Law 14.3.2: guerrieri nell'angolo, oltre al Signore della Guerra.
const STARTING_WARRIORS: u8 = 4;
/// Law 14.2.4.II: Comando o Prodezza con tanti oggetti sul tracciato.
const TRACK: [u8; 5] = [1, 2, 2, 3, 4];
/// Law 14.6.2: punti con tante radure oppresse (sei o più: gli ultimi).
const OPPRESS_VP: [u32; 7] = [0, 1, 1, 2, 2, 3, 4];
/// Law 14.7.3, 14.7.4.
const JUBILANT_ROLLS: u8 = 4;
const LAVISH_WARRIORS: usize = 2;
/// Law 14.7.6: pezzi nemici che fanno pescare due carte in più.
const ROWDY_PIECES: usize = 3;
/// Facce del dado della folla, per seme.
pub(crate) const MOB_DIE: [Suit; 3] = [Suit::Fox, Suit::Rabbit, Suit::Mouse];

/// Law 14.7: gli umori.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub(crate) enum Mood {
    Bitter,
    Grandiose,
    Jubilant,
    Lavish,
    Relentless,
    Rowdy,
    /// Law 14.3.4: quello di partenza.
    #[default]
    Stubborn,
    Wrathful,
}

const MOODS: [Mood; 8] = [
    Mood::Bitter,
    Mood::Grandiose,
    Mood::Jubilant,
    Mood::Lavish,
    Mood::Relentless,
    Mood::Rowdy,
    Mood::Stubborn,
    Mood::Wrathful,
];

impl Mood {
    /// Law 14.4.4: l'oggetto sulla carta; se è nel Tesoro l'umore non si può scegliere.
    fn item(self) -> Option<Item> {
        match self {
            Mood::Bitter => Some(Item::Hammer),
            Mood::Grandiose => Some(Item::Teapot),
            Mood::Jubilant => Some(Item::Boot),
            Mood::Lavish => None,
            Mood::Relentless => Some(Item::Sack),
            Mood::Rowdy => Some(Item::Goldstack),
            Mood::Stubborn => Some(Item::Crossbow),
            Mood::Wrathful => Some(Item::Sword),
        }
    }

    fn button(self) -> Button {
        match self {
            Mood::Bitter => Button::Bitter,
            Mood::Grandiose => Button::Grandiose,
            Mood::Jubilant => Button::Jubilant,
            Mood::Lavish => Button::Lavish,
            Mood::Relentless => Button::Relentless,
            Mood::Rowdy => Button::Rowdy,
            Mood::Stubborn => Button::Stubborn,
            Mood::Wrathful => Button::Wrathful,
        }
    }
}

/// Law 14.2.4: gli altri oggetti vanno sul tracciato della Prodezza.
fn is_command(item: Item) -> bool {
    matches!(item, Item::Boot | Item::Sack | Item::Goldstack)
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub(crate) struct HundredsState {
    /// Law 14.2.2: radura del Signore della Guerra.
    pub(crate) warlord: Option<usize>,
    pub(crate) mood: Mood,
    /// Azioni già fatte in questo turno: Comandare (14.5.2) e Avanzare (14.5.3).
    pub(crate) commanded: u8,
    pub(crate) advanced: u8,
    /// Law 14.5.3: il movimento in corso è un'Avanzata, il Signore della Guerra parte coi suoi.
    pub(crate) advancing: bool,
    /// Law 9.7.3: gli oggetti "R" nel Tesoro.
    pub(crate) razed: Vec<Item>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum HundredsStep {
    /// Law 14.3.2.
    Corner,
    /// Law 14.4.1: la folla in una radura (automatico) e, con due oggetti nella rovina, quale
    /// prendere (9.7.3).
    Raze {
        clearing: usize,
    },
    RazeItem {
        clearing: usize,
    },
    /// Dove va la folla del seme tirato (14.4.1, 14.7.3).
    MobClearing {
        suit: Suit,
    },
    /// Law 14.4.2 (automatico) e, se la riserva non basta, quali roccaforti riempire: quante ne
    /// restano per radura (1.5.4).
    Recruit,
    Garrison {
        left: [u8; MAX_CLEARINGS],
    },
    /// Law 14.4.3, 14.4.4.
    Anoint,
    Mood,
    /// Law 14.7.4: oggetti da togliere, uno alla volta.
    Lavish,
    /// Law 14.2.4.I: quale oggetto togliere da un tracciato pieno.
    Overflow {
        command: bool,
    },
    /// Law 14.2.3: oggetto nel Tesoro o punti.
    Trade {
        card: CardId,
    },
    /// Il Signore della Guerra va con i guerrieri appena mossi, o resta indietro?
    WarlordMoves {
        to: usize,
    },
    /// Law 4.3.6: il Signore della Guerra è fra i guerrieri appena tolti in battaglia?
    WarlordFalls {
        clearing: usize,
    },
    /// Law 14.5.2.III.
    BuildClearing,
    BuildCard {
        clearing: usize,
    },
    /// Law 14.5.3: movimento, guerrieri al seguito, battaglia. `bonus`: l'azione in più di
    /// Relentless (14.7.5). `moved`: la battaglia è facoltativa.
    AdvanceMove {
        bonus: bool,
    },
    AdvanceCount {
        to: usize,
        bonus: bool,
    },
    AdvanceBattle {
        moved: bool,
        bonus: bool,
    },
    /// Law 14.2.5: dichiarare il Saccheggio, poi a fine battaglia l'oggetto da prendere.
    LootChoice {
        defender: usize,
        clearing: usize,
    },
    Loot {
        defender: usize,
        clearing: usize,
    },
    /// Law 14.7.1: folla da togliere per un guerriero, prima del tiro.
    Bitter {
        clearing: usize,
    },
    /// Law 14.6.1: radura e carta, finché si vuole.
    Incite,
    InciteCard {
        clearing: usize,
    },
    /// Law 14.7.3: un altro tiro del dado della folla?
    Jubilant {
        left: u8,
    },
    /// Law 14.6.2, 14.6.3 (automatici).
    Oppress,
    Draw,
}

impl HundredsStep {
    pub(crate) const KINDS: usize = 25;

    pub(crate) fn info(self) -> StepInfo {
        let mut info = StepInfo::default();
        info.kind = match self {
            HundredsStep::Corner => 0,
            HundredsStep::Raze { clearing } => {
                info.focus[0] = Some(clearing);
                1
            }
            HundredsStep::RazeItem { clearing } => {
                info.focus[0] = Some(clearing);
                2
            }
            HundredsStep::MobClearing { suit } => {
                info.suit = Some(suit);
                3
            }
            HundredsStep::Recruit => 4,
            HundredsStep::Garrison { left } => {
                info.left = left.iter().sum();
                5
            }
            HundredsStep::Anoint => 6,
            HundredsStep::Mood => 7,
            HundredsStep::Lavish => 8,
            HundredsStep::Overflow { .. } => 9,
            HundredsStep::Trade { card } => {
                info.card = Some(card);
                10
            }
            HundredsStep::WarlordMoves { to } => {
                info.focus[0] = Some(to);
                11
            }
            HundredsStep::WarlordFalls { clearing } => {
                info.focus[0] = Some(clearing);
                12
            }
            HundredsStep::BuildClearing => 13,
            HundredsStep::BuildCard { clearing } => {
                info.focus[0] = Some(clearing);
                14
            }
            HundredsStep::AdvanceMove { bonus } => {
                info.left = u8::from(bonus);
                15
            }
            HundredsStep::AdvanceCount { to, .. } => {
                info.focus[0] = Some(to);
                16
            }
            HundredsStep::AdvanceBattle { .. } => 17,
            HundredsStep::LootChoice { defender, clearing } => {
                info.focus[0] = Some(clearing);
                info.other = Some(defender);
                18
            }
            HundredsStep::Loot { defender, clearing } => {
                info.focus[0] = Some(clearing);
                info.other = Some(defender);
                19
            }
            HundredsStep::Bitter { clearing } => {
                info.focus[0] = Some(clearing);
                20
            }
            HundredsStep::Incite => 21,
            HundredsStep::InciteCard { clearing } => {
                info.focus[0] = Some(clearing);
                22
            }
            HundredsStep::Jubilant { left } => {
                info.left = left;
                23
            }
            HundredsStep::Oppress | HundredsStep::Draw => 24,
        };
        info
    }
}

/// Oggetti senza doppioni, come opzioni di una domanda.
fn choices(items: impl IntoIterator<Item = Item>) -> Vec<(Item, ItemState)> {
    let mut options = Vec::new();
    for item in items {
        if !options.contains(&(item, ItemState::READY)) {
            options.push((item, ItemState::READY));
        }
    }
    options
}

impl GameState {
    pub(crate) fn hundreds(&self, player: usize) -> &HundredsState {
        let FactionState::Hundreds(h) = &self.players[player].state else {
            unreachable!("stato delle Centurie chiesto per un'altra fazione");
        };
        h
    }

    pub(crate) fn hundreds_mut(&mut self, player: usize) -> &mut HundredsState {
        let FactionState::Hundreds(h) = &mut self.players[player].state else {
            unreachable!("stato delle Centurie chiesto per un'altra fazione");
        };
        h
    }

    fn push_hundreds(&mut self, player: usize, step: HundredsStep) {
        self.stack.push(Step::Hundreds { player, step });
    }

    fn warlord_in(&self, player: usize, clearing: usize) -> bool {
        matches!(&self.players[player].state,
            FactionState::Hundreds(h) if h.warlord == Some(clearing))
    }

    /// Law 14.2.2: i guerrieri che si possono togliere fuori battaglia, o muovere fuori dal turno
    /// delle Centurie: tutti tranne il Signore della Guerra.
    pub(crate) fn common_warriors(&self, player: usize, clearing: usize) -> u8 {
        let warlord = u8::from(self.warlord_in(player, clearing));
        self.board[clearing].warriors[player].saturating_sub(warlord)
    }

    /// Law 14.7: l'umore vale nella radura del Signore della Guerra.
    fn has_mood_in(&self, player: usize, clearing: usize, mood: Mood) -> bool {
        self.warlord_in(player, clearing) && self.hundreds(player).mood == mood
    }

    /// Oggetti di un tracciato del Tesoro.
    fn track(&self, player: usize, command: bool) -> impl Iterator<Item = Item> + '_ {
        let items = self.players[player].items.iter().copied();
        items.filter(move |&i| is_command(i) == command)
    }

    /// Law 14.2.4.II: Comando o Prodezza.
    fn track_level(&self, player: usize, command: bool) -> u8 {
        TRACK[self.track(player, command).count().min(TRACK.len() - 1)]
    }

    fn has_mob(&self, clearing: usize) -> bool {
        let tokens = &self.board[clearing].tokens;
        tokens.iter().any(|t| t.kind == TokenKind::Mob)
    }

    /// Radure senza folla in cui metterne una, se ne restano nella riserva.
    fn open_to_mobs(&self, player: usize) -> Vec<usize> {
        let clearings = 0..self.board.len();
        if clearings.clone().filter(|&c| self.has_mob(c)).count() >= MOBS {
            return Vec::new();
        }
        clearings
            .filter(|&c| !self.has_mob(c) && self.can_place(player, c))
            .collect()
    }

    /// Law 14.4.1, 14.7.3: radure del seme senza folla, adiacenti a una con la folla.
    fn mob_clearings(&self, player: usize, suit: Suit) -> Vec<usize> {
        let mut clearings = self.open_to_mobs(player);
        clearings.retain(|&c| {
            self.map.clearings[c].suit == Some(suit)
                && self.adjacent_to(player, c).any(|n| self.has_mob(n))
        });
        clearings
    }

    /// Il dado della folla può servire a qualcosa?
    pub(crate) fn mobs_can_spread(&self, player: usize) -> bool {
        MOB_DIE
            .into_iter()
            .any(|suit| !self.mob_clearings(player, suit).is_empty())
    }

    pub(crate) fn mob_rolled(&mut self, player: usize, suit: Suit) {
        self.push_hundreds(player, HundredsStep::MobClearing { suit });
    }

    fn place_mob(&mut self, player: usize, clearing: usize) {
        self.board[clearing].tokens.push(Token {
            owner: player,
            kind: TokenKind::Mob,
        });
    }

    /// La domanda del passo in cima alla pila, o None se il passo è automatico (e già eseguito) o
    /// non c'è niente da scegliere.
    pub(crate) fn hundreds_question(
        &mut self,
        player: usize,
        step: HundredsStep,
    ) -> Option<Question> {
        let warlord = self.hundreds(player).warlord;
        let question = match step {
            HundredsStep::Corner => Some(Question::Clearing(self.corner_options(player))),
            HundredsStep::Raze { clearing } => {
                self.stack.pop();
                self.raze(player, clearing);
                return None;
            }
            HundredsStep::RazeItem { clearing } => {
                Some(Question::Item(self.raze_options(player, clearing)))
            }
            HundredsStep::MobClearing { suit } => {
                Some(Question::Clearing(self.mob_clearings(player, suit)))
            }
            HundredsStep::Recruit => {
                self.stack.pop();
                self.hundreds_recruit(player);
                return None;
            }
            HundredsStep::Garrison { left } => {
                let clearings = (0..self.board.len()).filter(|&c| left[c] > 0);
                (self.warrior_supply(player) > 0).then(|| Question::Clearing(clearings.collect()))
            }
            HundredsStep::Anoint => Some(Question::Clearing(self.anoint_clearings(player))),
            HundredsStep::Mood => {
                let moods = self.mood_options(player);
                Some(Question::Buttons(
                    moods.into_iter().map(Mood::button).collect(),
                ))
            }
            HundredsStep::Lavish => {
                let items = choices(self.players[player].items.iter().copied());
                (self.hundreds(player).mood == Mood::Lavish)
                    .then_some(Question::OptionalItem(items))
            }
            HundredsStep::Overflow { command } => {
                Some(Question::Item(choices(self.track(player, command))))
            }
            HundredsStep::Trade { .. } => {
                Some(Question::Buttons(vec![Button::Hoard, Button::Scrap]))
            }
            HundredsStep::WarlordMoves { .. } | HundredsStep::WarlordFalls { .. } => {
                Some(Question::Buttons(vec![Button::Warlord, Button::Decline]))
            }
            HundredsStep::BuildClearing => {
                Some(Question::Clearing(self.stronghold_clearings(player)))
            }
            HundredsStep::BuildCard { clearing } | HundredsStep::InciteCard { clearing } => {
                Some(Question::Card {
                    cards: self.matching_cards(player, clearing),
                    optional: false,
                })
            }
            HundredsStep::AdvanceMove { bonus } => warlord.map(|here| {
                let to = self.move_destinations(player, here);
                // un'Avanzata senza muovere né combattere non cambierebbe niente
                if bonus || !self.battle_defenders(player, here).is_empty() {
                    Question::OptionalClearing(to)
                } else {
                    Question::Clearing(to)
                }
            }),
            HundredsStep::AdvanceCount { .. } => warlord.map(|here| Question::Number {
                min: 0,
                max: u32::from(self.common_warriors(player, here)),
            }),
            HundredsStep::AdvanceBattle { moved, .. } => warlord.map(|here| {
                let defenders = self.battle_defenders(player, here);
                if moved {
                    Question::OptionalPlayer(defenders)
                } else {
                    Question::Player(defenders)
                }
            }),
            HundredsStep::LootChoice { .. } => {
                Some(Question::Buttons(vec![Button::Loot, Button::Decline]))
            }
            HundredsStep::Loot { defender, clearing } => {
                let items = choices(self.players[defender].items.iter().copied());
                (self.ruler(clearing) == Some(player)).then_some(Question::Item(items))
            }
            HundredsStep::Bitter { clearing } => Some(Question::OptionalClearing(
                self.bitter_mobs(player, clearing),
            )),
            HundredsStep::Incite => {
                let mut clearings = self.open_to_mobs(player);
                clearings.retain(|&c| {
                    self.board[c].warriors[player] > 0 && !self.matching_cards(player, c).is_empty()
                });
                Some(Question::OptionalClearing(clearings))
            }
            HundredsStep::Jubilant { left } => (left > 0 && self.mobs_can_spread(player))
                .then(|| Question::Buttons(vec![Button::RollMob, Button::Decline])),
            HundredsStep::Oppress => {
                self.stack.pop();
                let clearings = self.oppressed(player).min(OPPRESS_VP.len() - 1);
                self.score(player, OPPRESS_VP[clearings]);
                return None;
            }
            HundredsStep::Draw => {
                self.stack.pop();
                let n = 1 + self.rowdy_draw(player);
                self.stack.push(Step::Draw { player, n });
                return None;
            }
        };
        let question = question.filter(|q| !q.answers().is_empty());
        if question.is_none() {
            self.stack.pop();
        }
        question
    }

    pub(crate) fn hundreds_apply(&mut self, player: usize, step: HundredsStep, action: Action) {
        match (step, action) {
            (HundredsStep::Corner, Action::Clearing(c)) => self.found_hundreds(player, c),
            (HundredsStep::RazeItem { clearing }, Action::Item(item, _)) => {
                self.take_razed_item(player, clearing, item);
            }
            (HundredsStep::MobClearing { .. }, Action::Clearing(c)) => self.place_mob(player, c),
            (HundredsStep::Garrison { mut left }, Action::Clearing(c)) => {
                self.board[c].warriors[player] += 1;
                left[c] -= 1;
                self.push_hundreds(player, HundredsStep::Garrison { left });
            }
            (HundredsStep::Anoint, Action::Clearing(c)) => {
                // Law 14.4.3: al posto di un guerriero, o in più se non si può
                let warriors = &mut self.board[c].warriors[player];
                *warriors = (*warriors).max(1);
                self.hundreds_mut(player).warlord = Some(c);
            }
            (HundredsStep::Mood, Action::Button(i)) => {
                let mood = self.mood_options(player)[i];
                self.hundreds_mut(player).mood = mood;
            }
            (HundredsStep::Lavish, Action::Item(item, _)) => {
                self.remove_from_hoard(player, item);
                if let Some(c) = self.hundreds(player).warlord {
                    self.muster_hundreds(player, c, LAVISH_WARRIORS);
                }
                self.push_hundreds(player, HundredsStep::Lavish);
            }
            (HundredsStep::Overflow { .. }, Action::Item(item, _)) => {
                self.remove_from_hoard(player, item);
                self.score(player, 1);
            }
            (HundredsStep::Trade { card }, Action::Button(i)) => {
                let Some(craft) = &self.cards.cards[usize::from(card)].craft else {
                    unreachable!("oggetto fabbricato con una carta senza crafting");
                };
                let (effect, vp) = (craft.effect, craft.vp);
                match effect {
                    CraftEffect::Item(item) if i == 0 => self.gain_item(player, item),
                    _ => self.score(player, vp),
                }
            }
            (HundredsStep::WarlordMoves { to }, Action::Button(i)) => {
                if i == 0 {
                    self.hundreds_mut(player).warlord = Some(to);
                }
            }
            (HundredsStep::WarlordFalls { .. }, Action::Button(i)) => {
                if i == 0 {
                    self.hundreds_mut(player).warlord = None;
                }
            }
            (HundredsStep::BuildClearing, Action::Clearing(clearing)) => {
                self.push_hundreds(player, HundredsStep::BuildCard { clearing });
            }
            (HundredsStep::BuildCard { clearing }, Action::Card(card)) => {
                self.play_card(player, card);
                self.place_building(player, BuildingKind::Stronghold, clearing);
            }
            (HundredsStep::AdvanceMove { bonus }, Action::Clearing(to)) => {
                self.push_hundreds(player, HundredsStep::AdvanceCount { to, bonus });
            }
            (HundredsStep::AdvanceMove { bonus }, Action::Pass) => {
                let moved = bonus;
                self.push_hundreds(player, HundredsStep::AdvanceBattle { moved, bonus });
            }
            (HundredsStep::AdvanceCount { to, bonus }, Action::Number(n)) => {
                if !bonus {
                    let moved = true;
                    self.push_hundreds(player, HundredsStep::AdvanceBattle { moved, bonus });
                }
                self.advance_to(player, to, 1 + n as u8);
            }
            (HundredsStep::AdvanceBattle { moved, bonus }, Action::Player(defender)) => {
                let hundreds = self.hundreds(player);
                let Some(here) = hundreds.warlord else {
                    unreachable!("Avanzata senza il Signore della Guerra");
                };
                if moved && !bonus && hundreds.mood == Mood::Relentless {
                    self.push_hundreds(player, HundredsStep::AdvanceMove { bonus: true });
                }
                self.begin_battle(player, defender, here, None);
            }
            (HundredsStep::LootChoice { defender, clearing }, Action::Button(i)) => {
                if i == 0 {
                    self.turn_state.looting = true;
                    self.push_hundreds(player, HundredsStep::Loot { defender, clearing });
                }
                self.stack.push(Step::BattleAmbush {
                    attacker: player,
                    defender,
                    clearing,
                });
            }
            (HundredsStep::Loot { defender, .. }, Action::Item(item, _)) => {
                let items = &mut self.players[defender].items;
                if let Some(i) = items.iter().position(|&x| x == item) {
                    items.remove(i);
                }
                self.gain_item(player, item);
            }
            (HundredsStep::Bitter { clearing }, Action::Clearing(c)) => {
                self.board[c].tokens.retain(|t| t.kind != TokenKind::Mob);
                self.muster_hundreds(player, clearing, 1);
                self.push_hundreds(player, HundredsStep::Bitter { clearing });
            }
            (HundredsStep::Incite, Action::Clearing(clearing)) => {
                self.push_hundreds(player, HundredsStep::InciteCard { clearing });
            }
            (HundredsStep::InciteCard { clearing }, Action::Card(card)) => {
                self.play_card(player, card);
                self.place_mob(player, clearing);
                self.push_hundreds(player, HundredsStep::Incite);
                if self.has_mood_in(player, clearing, Mood::Jubilant) {
                    let left = JUBILANT_ROLLS;
                    self.push_hundreds(player, HundredsStep::Jubilant { left });
                }
            }
            (HundredsStep::Jubilant { left }, Action::Button(i)) => {
                if i == 0 {
                    self.push_hundreds(player, HundredsStep::Jubilant { left: left - 1 });
                    self.stack.push(Step::MobDie { player });
                }
            }
            (
                HundredsStep::Lavish
                | HundredsStep::AdvanceBattle { .. }
                | HundredsStep::Bitter { .. }
                | HundredsStep::Incite,
                Action::Pass,
            ) => {}
            _ => unreachable!("risposta {action:?} al passo {step:?} delle Centurie"),
        }
    }

    /// Law 14.3.2–14.3.3: gli oggetti "R" si mettono solo se non l'ha già fatto un Vagabondo.
    fn found_hundreds(&mut self, player: usize, clearing: usize) {
        self.players[player].corner = Some(clearing);
        self.hundreds_mut(player).warlord = Some(clearing);
        self.board[clearing].warriors[player] += STARTING_WARRIORS + 1;
        self.place_building(player, BuildingKind::Stronghold, clearing);
        if self.board.iter().all(|c| c.ruin_items.is_empty()) {
            self.stack.push(Step::RuinItems);
        }
    }

    /// Law 14.4 (in pila in ordine inverso). Le radure con la folla si risolvono in ordine fisso,
    /// come nel gioco digitale: l'esito non cambia.
    pub(crate) fn hundreds_birdsong(&mut self, player: usize) {
        let h = self.hundreds_mut(player);
        h.commanded = 0;
        h.advanced = 0;
        for step in [
            HundredsStep::Lavish,
            HundredsStep::Mood,
            HundredsStep::Anoint,
        ] {
            self.push_hundreds(player, step);
        }
        self.stack.push(Step::BirdsongCards { player });
        self.push_hundreds(player, HundredsStep::Recruit);
        self.stack.push(Step::BirdsongCards { player });
        self.stack.push(Step::MobDie { player });
        for clearing in (0..self.board.len()).rev() {
            if self.has_mob(clearing) {
                self.push_hundreds(player, HundredsStep::Raze { clearing });
            }
        }
    }

    /// Law 14.4.1: via gli edifici e i segnalini nemici, poi un oggetto della rovina.
    fn raze(&mut self, player: usize, clearing: usize) {
        for enemy in self.enemies(player) {
            for piece in self.pieces_of(enemy, clearing) {
                self.remove_piece(player, enemy, clearing, piece);
            }
        }
        if !self.raze_options(player, clearing).is_empty() {
            self.push_hundreds(player, HundredsStep::RazeItem { clearing });
        }
    }

    /// Law 9.7.3: niente oggetto "R" di un tipo che si ha già fra i propri "R".
    fn raze_options(&self, player: usize, clearing: usize) -> Vec<(Item, ItemState)> {
        let razed = &self.hundreds(player).razed;
        let items = self.board[clearing].ruin_items.iter().copied();
        choices(items.filter(|i| !razed.contains(i)))
    }

    fn take_razed_item(&mut self, player: usize, clearing: usize, item: Item) {
        let c = &mut self.board[clearing];
        if let Some(i) = c.ruin_items.iter().position(|&r| r == item) {
            c.ruin_items.remove(i);
        }
        c.ruin = !c.ruin_items.is_empty();
        self.hundreds_mut(player).razed.push(item);
        self.gain_item(player, item);
    }

    /// Law 14.2.4.I: con il tracciato pieno se ne toglie uno, per un punto.
    fn gain_item(&mut self, player: usize, item: Item) {
        self.players[player].items.push(item);
        let command = is_command(item);
        if self.track(player, command).count() >= TRACK.len() {
            self.push_hundreds(player, HundredsStep::Overflow { command });
        }
    }

    /// Fra oggetti uguali si toglie per ultimo quello "R".
    fn remove_from_hoard(&mut self, player: usize, item: Item) {
        let items = &mut self.players[player].items;
        if let Some(i) = items.iter().position(|&x| x == item) {
            items.remove(i);
        }
        if !items.contains(&item) {
            self.hundreds_mut(player).razed.retain(|&x| x != item);
        }
    }

    /// Fino a `n` guerrieri dalla riserva alla radura, se ci si può piazzare.
    fn muster_hundreds(&mut self, player: usize, clearing: usize, n: usize) {
        if self.can_place(player, clearing) {
            let n = n.min(self.warrior_supply(player));
            self.board[clearing].warriors[player] += n as u8;
        }
    }

    /// Law 14.4.2: prima la radura del Signore della Guerra, poi le roccaforti.
    fn hundreds_recruit(&mut self, player: usize) {
        if let Some(c) = self.hundreds(player).warlord {
            let n = usize::from(self.track_level(player, false));
            self.muster_hundreds(player, c, n);
        }
        let mut left = [0; MAX_CLEARINGS];
        for (c, state) in self.board.iter().enumerate() {
            if self.can_place(player, c) {
                left[c] = state.buildings_of(player) as u8;
            }
        }
        let total: u8 = left.iter().sum();
        if usize::from(total) > self.warrior_supply(player) {
            self.push_hundreds(player, HundredsStep::Garrison { left });
            return;
        }
        for (c, n) in left.into_iter().enumerate().take(self.board.len()) {
            self.board[c].warriors[player] += n;
        }
    }

    /// Law 14.4.3, G.23: dove rimpiazzare un guerriero, o una radura qualsiasi se non si può.
    fn anoint_clearings(&self, player: usize) -> Vec<usize> {
        if self.hundreds(player).warlord.is_some() {
            return Vec::new();
        }
        let open: Vec<usize> = (0..self.board.len())
            .filter(|&c| self.can_place(player, c))
            .collect();
        let garrisoned: Vec<usize> = open
            .iter()
            .copied()
            .filter(|&c| self.board[c].warriors[player] > 0)
            .collect();
        if garrisoned.is_empty() {
            open
        } else {
            garrisoned
        }
    }

    /// Law 14.4.4: un umore diverso il cui oggetto non sia nel Tesoro (Lavish non ne ha).
    fn mood_options(&self, player: usize) -> Vec<Mood> {
        let items = &self.players[player].items;
        MOODS
            .into_iter()
            .filter(|&m| m != self.hundreds(player).mood)
            .filter(|m| m.item().is_none_or(|i| !items.contains(&i)))
            .collect()
    }

    /// Law 14.5: Crafting, poi Comandare e Avanzare, o al contrario con Grandiose (14.7.2).
    pub(crate) fn hundreds_daylight_buttons(&self, player: usize) -> Vec<Button> {
        let h = self.hundreds(player);
        let grandiose = h.mood == Mood::Grandiose;
        let mut buttons = Vec::new();
        if h.commanded + h.advanced == 0 && !self.craftable(player).is_empty() {
            buttons.push(Button::Craft);
        }
        if h.commanded < self.track_level(player, true) && (grandiose || h.advanced == 0) {
            for (button, possible) in [
                (Button::Move, self.can_move(player)),
                (Button::Battle, self.can_battle(player)),
                (Button::Build, !self.stronghold_clearings(player).is_empty()),
            ] {
                if possible {
                    buttons.push(button);
                }
            }
        }
        if h.advanced < self.track_level(player, false) && (!grandiose || h.commanded == 0) {
            let possible = h.warlord.is_some_and(|here| {
                !self.move_destinations(player, here).is_empty()
                    || !self.battle_defenders(player, here).is_empty()
            });
            if possible {
                buttons.push(Button::Advance);
            }
        }
        buttons
    }

    pub(crate) fn hundreds_daylight(&mut self, player: usize, button: Button) -> bool {
        let step = match button {
            Button::Move => Step::MoveOrigin {
                player,
                optional: false,
            },
            Button::Battle => Step::BattleClearing { attacker: player },
            Button::Build => Step::Hundreds {
                player,
                step: HundredsStep::BuildClearing,
            },
            Button::Advance => Step::Hundreds {
                player,
                step: HundredsStep::AdvanceMove { bonus: false },
            },
            _ => return false,
        };
        self.stack.push(step);
        let h = self.hundreds_mut(player);
        if button == Button::Advance {
            h.advanced += 1;
        } else {
            h.commanded += 1;
        }
        true
    }

    /// Law 14.5.2.III: radure governate con uno spazio e una carta del seme.
    fn stronghold_clearings(&self, player: usize) -> Vec<usize> {
        let built: usize = self.board.iter().map(|c| c.buildings_of(player)).sum();
        if built >= STRONGHOLDS {
            return Vec::new();
        }
        (0..self.board.len())
            .filter(|&c| self.ruler(c) == Some(player) && self.free_slots(c) > 0)
            .filter(|&c| self.can_place(player, c) && !self.matching_cards(player, c).is_empty())
            .collect()
    }

    /// Law 14.5.3: il Signore della Guerra muove con `n - 1` guerrieri.
    fn advance_to(&mut self, player: usize, to: usize, n: u8) {
        let hundreds = self.hundreds_mut(player);
        hundreds.advancing = true;
        let Some(from) = hundreds.warlord else {
            unreachable!("Avanzata senza il Signore della Guerra");
        };
        if self.may_ride_or_swim(player, from, to) {
            self.stack.push(Step::Crossing {
                player,
                from,
                to,
                n,
            });
        } else {
            self.move_warriors(player, from, to, n);
        }
    }

    /// Mossi dei guerrieri da `from` a `to`: il Signore della Guerra è fra loro?
    pub(crate) fn warlord_follows(&mut self, player: usize, from: usize, to: usize) {
        if !self.warlord_in(player, from) {
            return;
        }
        let left_alone = self.board[from].warriors[player] == 0;
        let hundreds = self.hundreds_mut(player);
        if std::mem::take(&mut hundreds.advancing) || left_alone {
            hundreds.warlord = Some(to);
        } else {
            self.push_hundreds(player, HundredsStep::WarlordMoves { to });
        }
    }

    /// Law 4.3.6: tolti in battaglia `hits` guerrieri, il Signore della Guerra è fra loro? Lo
    /// decide chi li perde, se ne resta qualcuno.
    pub(crate) fn warlord_hit(&mut self, player: usize, clearing: usize, hits: u8) {
        if !self.warlord_in(player, clearing) {
            return;
        }
        if self.board[clearing].warriors[player] == 0 {
            self.hundreds_mut(player).warlord = None;
        } else if hits > 0 {
            self.push_hundreds(player, HundredsStep::WarlordFalls { clearing });
        }
    }

    /// Law 14.2.5: a inizio battaglia, contro chi ha oggetti fabbricati (il Vagabondo li tiene
    /// altrove), si può dichiarare il Saccheggio.
    pub(crate) fn offer_loot(&mut self, attacker: usize, defender: usize, clearing: usize) -> bool {
        let offered = self.players[attacker].faction == Faction::Hundreds
            && !self.players[defender].items.is_empty();
        if offered {
            self.push_hundreds(attacker, HundredsStep::LootChoice { defender, clearing });
        }
        offered
    }

    /// Law 14.7.1: prima del tiro, una volta per battaglia.
    pub(crate) fn offer_bitter(&mut self, sides: [usize; 2], clearing: usize) -> bool {
        if self.turn_state.bitter_offered {
            return false;
        }
        self.turn_state.bitter_offered = true;
        let bitter = sides.into_iter().find(|&p| {
            self.has_mood_in(p, clearing, Mood::Bitter) && !self.bitter_mobs(p, clearing).is_empty()
        });
        if let Some(player) = bitter {
            self.push_hundreds(player, HundredsStep::Bitter { clearing });
        }
        bitter.is_some()
    }

    /// Law 14.7.1: folla nella radura del Signore della Guerra o accanto. Senza un guerriero da
    /// piazzare toglierla non serve.
    fn bitter_mobs(&self, player: usize, clearing: usize) -> Vec<usize> {
        if self.warrior_supply(player) == 0 || !self.can_place(player, clearing) {
            return Vec::new();
        }
        let near: Vec<usize> = self.adjacent_to(player, clearing).collect();
        (0..self.board.len())
            .filter(|&c| (c == clearing || near.contains(&c)) && self.has_mob(c))
            .collect()
    }

    /// Law 14.7.7, 15.2.4: con Stubborn, o da cavalieri devoti, si ignora il primo colpo della
    /// battaglia, imboscata compresa.
    pub(crate) fn ignore_first_hit(&mut self, taker: usize, clearing: usize, hits: u32) -> u32 {
        let ignores = self.has_mood_in(taker, clearing, Mood::Stubborn)
            || self.devout_knights(taker, clearing);
        if hits == 0 || !ignores || self.turn_state.hit_ignored[taker] {
            return hits;
        }
        self.turn_state.hit_ignored[taker] = true;
        hits - 1
    }

    /// Law 14.7.8: un colpo in più in attacco.
    pub(crate) fn wrathful(&self, attacker: usize, clearing: usize) -> bool {
        self.has_mood_in(attacker, clearing, Mood::Wrathful)
    }

    /// Law 14.6: Incitare, Opprimere, pesca e scarto fino a cinque (in pila in ordine inverso).
    pub(crate) fn hundreds_evening(&mut self, player: usize) {
        self.stack.push(Step::DiscardDown { player });
        for step in [
            HundredsStep::Draw,
            HundredsStep::Oppress,
            HundredsStep::Incite,
        ] {
            self.push_hundreds(player, step);
        }
    }

    /// Law 13.2.4: dopo un'Esposizione della Sera si può ancora incitare.
    pub(crate) fn incite_again(&mut self, player: usize) {
        if self.players[player].faction == Faction::Hundreds {
            self.push_hundreds(player, HundredsStep::Incite);
        }
    }

    /// Glossario ("Enemy Piece"): pezzi nemici nella radura, pedine comprese; i mercenari no.
    fn enemy_pieces(&self, player: usize, clearing: usize) -> usize {
        let c = &self.board[clearing];
        self.enemies(player)
            .into_iter()
            .map(|e| {
                let hired = self.mercenaries() == Some((player, e));
                let warriors = if hired { 0 } else { c.warriors[e] };
                usize::from(warriors)
                    + c.buildings_of(e)
                    + c.tokens_of(e)
                    + usize::from(self.pawn_in(e, clearing))
            })
            .sum()
    }

    /// Law 14.6.2: radure governate con pezzi delle Centurie e nessun pezzo nemico.
    fn oppressed(&self, player: usize) -> usize {
        (0..self.board.len())
            .filter(|&c| self.ruler(c) == Some(player) && self.has_pieces(player, c))
            .filter(|&c| self.enemy_pieces(player, c) == 0)
            .count()
    }

    /// Law 14.7.6: carte in più con Rowdy.
    fn rowdy_draw(&self, player: usize) -> u8 {
        let h = self.hundreds(player);
        let crowded = h
            .warlord
            .is_some_and(|c| self.enemy_pieces(player, c) >= ROWDY_PIECES);
        match (h.mood, crowded) {
            (Mood::Rowdy, true) => 2,
            (Mood::Rowdy, false) => 1,
            _ => 0,
        }
    }

    pub(crate) fn hundreds_feature_names() -> Vec<String> {
        let mut names: Vec<String> = MOODS.map(|m| format!("hundreds:mood:{m:?}")).to_vec();
        names.extend(
            ["command", "prowess", "commanded", "advanced", "looting"]
                .map(|n| format!("hundreds:{n}")),
        );
        names
    }

    pub(crate) const HUNDREDS_FEATURES: usize = MOODS.len() + 5;

    pub(crate) fn encode_hundreds(&self, f: &mut Features) {
        let Some(player) = self.seat_of(Faction::Hundreds) else {
            f.skip(Self::HUNDREDS_FEATURES);
            return;
        };
        let h = self.hundreds(player);
        f.one_hot(MOODS.len(), Some(h.mood as usize));
        for n in [
            self.track_level(player, true),
            self.track_level(player, false),
            h.commanded,
            h.advanced,
        ] {
            f.push(f32::from(n) / 4.0);
        }
        f.flag(self.turn_state.looting);
    }

    /// Colonna dei nodi: il Signore della Guerra è qui.
    pub(crate) fn has_warlord(&self, clearing: usize) -> bool {
        (0..self.players.len().min(MAX_PLAYERS)).any(|p| self.warlord_in(p, clearing))
    }
}

#[cfg(test)]
mod tests {
    use super::{HundredsStep, Mood};
    use crate::board::{BuildingKind, Token, TokenKind};
    use crate::cards::Item;
    use crate::factions::vagabond::{ItemState, Relationship};
    use crate::factions::Faction;
    use crate::state::{Action, Button, Chance, ChanceOutcome, GameState, Pending, Question, Step};
    use crate::testutil::{bare_table, give, new_game_on, place_buildings};

    // Mappa Autunno: volpe 0, 5, 7, 10; coniglio 1, 3, 8, 11; topo 2, 4, 6, 9; 0 tocca 1, 3, 4;
    // 1 tocca 0 e 2; rovine in 3, 5, 6, 7
    const ENEMY: usize = 0;
    const LORD: usize = 1;

    fn table(third: Faction) -> GameState {
        bare_table(&[Faction::Generic, Faction::Hundreds, third], LORD)
    }

    /// Generic, Centurie, Generic; tocca alle Centurie. In 0 il Signore della Guerra e `n`
    /// guerrieri.
    fn hundreds(n: u8) -> GameState {
        let mut g = table(Faction::Generic);
        settle(&mut g, 0, n);
        g
    }

    fn settle(g: &mut GameState, clearing: usize, n: u8) {
        g.board[clearing].warriors[LORD] = n + 1;
        g.hundreds_mut(LORD).warlord = Some(clearing);
    }

    fn mob(g: &mut GameState, clearing: usize) {
        g.board[clearing].tokens.push(Token {
            owner: LORD,
            kind: TokenKind::Mob,
        });
    }

    fn mobs(g: &GameState) -> Vec<usize> {
        (0..12).filter(|&c| g.has_mob(c)).collect()
    }

    fn strongholds(g: &mut GameState, clearing: usize, n: usize) {
        place_buildings(g, clearing, LORD, BuildingKind::Stronghold, n);
    }

    fn step(g: &mut GameState, step: HundredsStep) {
        g.stack = vec![Step::Turn, Step::Daylight];
        g.start(Step::Hundreds { player: LORD, step });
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

    fn item(item: Item) -> Action {
        Action::Item(item, ItemState::READY)
    }

    fn fight(g: &mut GameState, attacker: usize, defender: usize, clearing: usize) {
        g.current = attacker;
        g.stack = vec![Step::Turn, Step::Daylight];
        g.begin_battle(attacker, defender, clearing, None);
        g.refresh();
    }

    fn roll(g: &mut GameState, dice: [u8; 2]) {
        g.resolve_chance(ChanceOutcome::Dice(dice)).unwrap();
    }

    #[test]
    fn setup_garrisons_a_corner_and_fills_the_ruins() {
        // Law 14.3: anche senza Vagabondo gli oggetti "R" vanno sotto le rovine
        let mut g = new_game_on("fall", &[Faction::Hundreds, Faction::Alliance], 2).unwrap();
        while let Pending::Chance(_) = g.pending() {
            let outcome = g.sample_chance().unwrap();
            g.resolve_chance(outcome).unwrap();
        }
        assert_eq!(g.legal_actions(), clearings(&[0, 2, 8, 11]));
        g.apply(Action::Clearing(8)).unwrap();
        assert_eq!(
            g.pending(),
            &Pending::Chance(Chance::RuinItems { items: 4 })
        );
        assert_eq!(g.board[8].warriors[0], 5);
        assert_eq!(g.board[8].buildings_of(0), 1);
        assert_eq!(g.warrior_supply(0), 16);
        assert_eq!(g.hundreds(0).warlord, Some(8));
        assert_eq!(g.hundreds(0).mood, Mood::Stubborn);
        g.resolve_chance(ChanceOutcome::Permutation(vec![0, 1, 2, 3]))
            .unwrap();
        assert_eq!(g.board[3].ruin_items, vec![Item::Boot]);
    }

    #[test]
    fn items_raise_command_and_prowess() {
        // Law 14.2.4.II
        let mut g = hundreds(0);
        assert_eq!(
            (g.track_level(LORD, true), g.track_level(LORD, false)),
            (1, 1)
        );
        for (item, command, prowess) in [
            (Item::Boot, 2, 1),
            (Item::Sack, 2, 1),
            (Item::Goldstack, 3, 1),
            (Item::Sack, 4, 1),
            (Item::Hammer, 4, 2),
            (Item::Teapot, 4, 2),
            (Item::Sword, 4, 3),
            (Item::Crossbow, 4, 4),
        ] {
            g.gain_item(LORD, item);
            assert_eq!(g.track_level(LORD, true), command, "{item:?}");
            assert_eq!(g.track_level(LORD, false), prowess, "{item:?}");
        }
        assert_eq!(g.vp(LORD), 0);
    }

    #[test]
    fn a_full_track_loses_an_item_for_a_point() {
        // Law 14.2.4.I: quello nuovo o uno qualsiasi dello stesso tracciato
        let mut g = hundreds(0);
        g.players[LORD].items = vec![
            Item::Boot,
            Item::Boot,
            Item::Sack,
            Item::Goldstack,
            Item::Hammer,
        ];
        g.stack = vec![Step::Turn, Step::Daylight];
        g.gain_item(LORD, Item::Sack);
        g.refresh();
        assert_eq!(
            g.legal_actions(),
            vec![item(Item::Boot), item(Item::Sack), item(Item::Goldstack)]
        );
        g.apply(item(Item::Boot)).unwrap();
        assert_eq!(g.vp(LORD), 1);
        assert_eq!(g.items(LORD).len(), 5);
        assert_eq!(g.track_level(LORD, true), 4);
    }

    #[test]
    fn crafting_an_item_gives_the_item_or_the_points() {
        // Law 14.2.1, 14.2.3
        let mut g = hundreds(0);
        strongholds(&mut g, 0, 1);
        give(&mut g, LORD, "fox_anvil");
        daylight(&mut g);
        press(&mut g, Button::Craft);
        let card = g.legal_actions()[0];
        g.apply(card).unwrap();
        assert_eq!(buttons(&g), vec![Button::Hoard, Button::Scrap]);
        let mut scrapped = g.clone();
        press(&mut g, Button::Hoard);
        assert_eq!((g.items(LORD), g.vp(LORD)), (&[Item::Hammer][..], 0));
        press(&mut scrapped, Button::Scrap);
        assert!(scrapped.items(LORD).is_empty() && scrapped.vp(LORD) == 2);
        for g in [g, scrapped] {
            assert_eq!(g.item_supply[Item::Hammer as usize], 0);
            assert!(g.hand(LORD).is_empty());
        }
    }

    #[test]
    fn only_a_battle_removes_the_warlord() {
        // Law 14.2.2: un Favore e il Colpo del Vagabondo tolgono gli altri guerrieri, non lui
        let mut g = table(Faction::Vagabond);
        settle(&mut g, 0, 2);
        g.vagabond_mut(2).pawn = Some(0);
        assert_eq!(g.strike_targets(2), vec![LORD]);
        let favor = give(&mut g, ENEMY, "fox_favorofthefoxes");
        g.current = ENEMY;
        g.favor(ENEMY, favor);
        g.refresh();
        assert_eq!(g.board[0].warriors[LORD], 1);
        assert_eq!(g.hundreds(LORD).warlord, Some(0));
        assert_eq!(g.warrior_supply(LORD), 20);
        // da solo non è un bersaglio: né il Colpo né i pezzi accanto a lui, finché c'è
        strongholds(&mut g, 0, 1);
        assert!(g.strike_targets(2).is_empty());
        // un altro Favore, o una Rivolta, toglie solo la roccaforte
        g.remove_enemy_pieces(ENEMY, 0, true);
        assert_eq!(g.board[0].warriors[LORD], 1);
        assert!(g.board[0].buildings.is_empty());
        fight(&mut g, ENEMY, LORD, 0);
        g.board[0].warriors[ENEMY] = 3;
        g.hundreds_mut(LORD).mood = Mood::Lavish;
        roll(&mut g, [1, 0]);
        assert_eq!(g.hundreds(LORD).warlord, None);
        assert_eq!(g.board[0].warriors[LORD], 0);
        assert_eq!(g.warrior_supply(LORD), 20);
    }

    #[test]
    fn a_revolt_leaves_the_warlord() {
        // Law 14.2.2, 8.4.1.III
        let mut g = table(Faction::Alliance);
        settle(&mut g, 0, 2);
        strongholds(&mut g, 0, 1);
        g.revolt(2, 0);
        assert_eq!(g.board[0].warriors[LORD], 1);
        assert_eq!(g.hundreds(LORD).warlord, Some(0));
        assert_eq!(g.board[0].buildings_of(LORD), 0);
        assert_eq!(g.board[0].buildings_of(2), 1);
    }

    #[test]
    fn aid_takes_nothing_from_the_hoard() {
        // Law 14.2.4, 9.5.4
        let mut g = table(Faction::Vagabond);
        for p in [ENEMY, LORD] {
            g.players[p].items = vec![Item::Boot];
        }
        assert_eq!(g.aid_items(ENEMY).len(), 1);
        assert!(g.aid_items(LORD).is_empty());
    }

    #[test]
    fn the_lizards_cannot_convert_the_warlord() {
        // Law 14.2.2, 10.4.3.II
        let mut g = table(Faction::Lizard);
        settle(&mut g, 0, 0);
        assert!(g.convert_targets(2, 0).is_empty());
        g.board[0].warriors[LORD] = 2;
        assert_eq!(g.convert_targets(2, 0), vec![LORD]);
    }

    #[test]
    fn an_allied_vagabond_leaves_the_warlord_behind() {
        // Law 14.2.2, 9.2.9.IIb
        let mut g = table(Faction::Vagabond);
        settle(&mut g, 0, 2);
        g.vagabond_mut(2).pawn = Some(0);
        g.vagabond_mut(2).relationships[LORD] = Relationship::Track(3);
        assert_eq!(g.allies_to_move(2, 0, 1), vec![LORD]);
        g.current = 2;
        g.start(Step::VagabondAllyCount {
            player: 2,
            ally: LORD,
            from: 0,
            to: 1,
        });
        assert_eq!(g.legal_actions().last(), Some(&Action::Number(2)));
        g.board[0].warriors[LORD] = 1;
        assert!(g.allies_to_move(2, 0, 1).is_empty());
    }

    #[test]
    fn whoever_takes_the_hits_decides_if_the_warlord_falls() {
        // Law 4.3.6
        let mut g = hundreds(2);
        g.hundreds_mut(LORD).mood = Mood::Lavish;
        g.board[0].warriors[ENEMY] = 3;
        fight(&mut g, ENEMY, LORD, 0);
        roll(&mut g, [2, 0]);
        assert_eq!(
            g.pending(),
            &Pending::Decision {
                player: LORD,
                question: Question::Buttons(vec![Button::Warlord, Button::Decline])
            }
        );
        let mut fallen = g.clone();
        press(&mut g, Button::Decline);
        assert_eq!(g.hundreds(LORD).warlord, Some(0));
        assert_eq!(g.warrior_supply(LORD), 20);
        press(&mut fallen, Button::Warlord);
        assert_eq!(fallen.hundreds(LORD).warlord, None);
        assert_eq!(fallen.board[0].warriors[LORD], 1);
        assert_eq!(fallen.warrior_supply(LORD), 19);
    }

    #[test]
    fn looting_trades_the_rolled_hits_for_an_item() {
        // Law 14.2.5
        let start = |warriors: u8| {
            let mut g = hundreds(3);
            g.board[0].warriors[ENEMY] = warriors;
            g.players[ENEMY].items = vec![Item::Boot, Item::Sword, Item::Boot];
            fight(&mut g, LORD, ENEMY, 0);
            assert_eq!(buttons(&g), vec![Button::Loot, Button::Decline]);
            g
        };
        let mut g = start(2);
        press(&mut g, Button::Loot);
        roll(&mut g, [3, 0]);
        // nessun colpo tirato, e le Centurie governano ancora
        assert_eq!(g.board[0].warriors[ENEMY], 2);
        assert_eq!(g.legal_actions(), vec![item(Item::Boot), item(Item::Sword)]);
        g.apply(item(Item::Sword)).unwrap();
        assert_eq!(g.items(LORD), &[Item::Sword]);
        assert_eq!(g.items(ENEMY), &[Item::Boot, Item::Boot]);
        assert!(at_daylight(&g));
        // senza governare la radura alla fine, niente oggetto
        let mut g = start(4);
        press(&mut g, Button::Loot);
        roll(&mut g, [3, 0]);
        assert!(g.items(LORD).is_empty() && at_daylight(&g));
        // rinunciare lascia i colpi
        let mut g = start(4);
        press(&mut g, Button::Decline);
        roll(&mut g, [3, 0]);
        assert_eq!(g.board[0].warriors[ENEMY], 1);
        assert!(g.items(LORD).is_empty());
        // difendendo non si saccheggia, e senza oggetti non si chiede
        let mut g = hundreds(3);
        g.board[0].warriors[ENEMY] = 2;
        g.players[ENEMY].items = vec![Item::Boot];
        fight(&mut g, ENEMY, LORD, 0);
        assert_eq!(g.pending(), &Pending::Chance(Chance::BattleDice));
        g.players[ENEMY].items.clear();
        fight(&mut g, LORD, ENEMY, 0);
        assert_eq!(g.pending(), &Pending::Chance(Chance::BattleDice));
    }

    #[test]
    fn mobs_raze_buildings_tokens_and_ruins() {
        // Law 14.4.1
        let mut g = hundreds(0);
        for c in [1, 3] {
            mob(&mut g, c);
        }
        place_buildings(&mut g, 1, ENEMY, BuildingKind::Workshop, 1);
        g.board[1].tokens.push(Token {
            owner: 2,
            kind: TokenKind::Wood,
        });
        g.board[1].warriors[ENEMY] = 2;
        g.board[3].ruin_items = vec![Item::Hammer];
        assert!(g.board[3].ruin);
        g.stack = vec![Step::Turn, Step::Daylight];
        g.hundreds_birdsong(LORD);
        g.refresh();
        assert_eq!(g.vp(LORD), 2);
        assert!(g.board[1].buildings.is_empty() && g.board[1].tokens.len() == 1);
        assert_eq!(g.board[1].warriors[ENEMY], 2);
        assert_eq!(g.items(LORD), &[Item::Hammer]);
        assert!(!g.board[3].ruin);
        // la folla si allarga nel seme tirato, accanto a un'altra folla: volpe 0 o 5
        assert_eq!(g.pending(), &Pending::Chance(Chance::MobDie));
        let mut rabbit = g.clone();
        g.resolve_chance(ChanceOutcome::Index(0)).unwrap();
        assert_eq!(g.legal_actions(), clearings(&[0, 5]));
        g.apply(Action::Clearing(5)).unwrap();
        assert_eq!(mobs(&g), vec![1, 3, 5]);
        // nessun coniglio libero accanto: niente folla nuova
        rabbit.resolve_chance(ChanceOutcome::Index(1)).unwrap();
        assert_eq!(mobs(&rabbit), vec![1, 3]);
    }

    #[test]
    fn a_ruin_with_two_items_gives_one_of_choice() {
        // Law 9.7.3: con due Vagabondi; mai un secondo oggetto "R" dello stesso tipo
        let mut g = hundreds(0);
        g.board[3].ruin_items = vec![Item::Boot, Item::Sword];
        step(&mut g, HundredsStep::Raze { clearing: 3 });
        assert_eq!(g.legal_actions(), vec![item(Item::Boot), item(Item::Sword)]);
        g.apply(item(Item::Sword)).unwrap();
        assert!(g.board[3].ruin);
        assert_eq!(g.board[3].ruin_items, vec![Item::Boot]);
        g.board[5].ruin_items = vec![Item::Sword];
        step(&mut g, HundredsStep::Raze { clearing: 5 });
        assert_eq!(g.items(LORD), &[Item::Sword]);
        assert_eq!(g.board[5].ruin_items, vec![Item::Sword]);
        // tolto quello dal Tesoro, si può prendere di nuovo
        g.remove_from_hoard(LORD, Item::Sword);
        step(&mut g, HundredsStep::Raze { clearing: 5 });
        assert_eq!(g.items(LORD), &[Item::Sword]);
    }

    #[test]
    fn recruiting_follows_prowess_and_strongholds() {
        // Law 14.4.2
        let mut g = hundreds(0);
        g.players[LORD].items = vec![Item::Hammer, Item::Sword, Item::Sword];
        strongholds(&mut g, 1, 2);
        strongholds(&mut g, 10, 1);
        let start = g.clone();
        step(&mut g, HundredsStep::Recruit);
        assert_eq!(g.board[0].warriors[LORD], 1 + 3);
        assert_eq!(g.board[1].warriors[LORD], 2);
        assert_eq!(g.board[10].warriors[LORD], 1);
        // riserva corta: prima il Signore della Guerra, poi si sceglie quali roccaforti
        let mut g = start;
        g.board[4].warriors[LORD] = 15;
        step(&mut g, HundredsStep::Recruit);
        assert_eq!(g.board[0].warriors[LORD], 4);
        assert_eq!(g.legal_actions(), clearings(&[1, 10]));
        g.apply(Action::Clearing(1)).unwrap();
        g.apply(Action::Clearing(1)).unwrap();
        assert_eq!(g.board[1].warriors[LORD], 2);
        assert_eq!(g.board[10].warriors[LORD], 0);
        assert!(at_daylight(&g));
    }

    #[test]
    fn a_new_warlord_replaces_a_warrior() {
        // Law 14.4.3
        let mut g = hundreds(0);
        step(&mut g, HundredsStep::Anoint);
        assert!(at_daylight(&g)); // c'è già
        g.board[0].warriors[LORD] = 0;
        g.hundreds_mut(LORD).warlord = None;
        g.board[4].warriors[LORD] = 2;
        g.board[9].warriors[LORD] = 1;
        step(&mut g, HundredsStep::Anoint);
        assert_eq!(g.legal_actions(), clearings(&[4, 9]));
        g.apply(Action::Clearing(4)).unwrap();
        assert_eq!(g.hundreds(LORD).warlord, Some(4));
        assert_eq!(g.board[4].warriors[LORD], 2);
        assert_eq!(g.warrior_supply(LORD), 18);
        // senza guerrieri sulla mappa: in una radura qualsiasi
        for c in &mut g.board {
            c.warriors[LORD] = 0;
        }
        g.hundreds_mut(LORD).warlord = None;
        step(&mut g, HundredsStep::Anoint);
        assert_eq!(g.legal_actions().len(), 12);
        g.apply(Action::Clearing(6)).unwrap();
        assert_eq!(g.board[6].warriors[LORD], 1);
        assert_eq!(g.warrior_supply(LORD), 20);
    }

    #[test]
    fn a_new_mood_avoids_the_items_of_the_hoard() {
        // Law 14.4.4
        let mut g = hundreds(0);
        g.players[LORD].items = vec![Item::Hammer, Item::Boot];
        step(&mut g, HundredsStep::Mood);
        assert_eq!(
            buttons(&g),
            vec![
                Button::Grandiose,
                Button::Lavish,
                Button::Relentless,
                Button::Rowdy,
                Button::Wrathful
            ]
        );
        press(&mut g, Button::Lavish);
        assert_eq!(g.hundreds(LORD).mood, Mood::Lavish);
        // con ogni tipo di oggetto resta Lavish
        g.players[LORD].items = vec![
            Item::Boot,
            Item::Sack,
            Item::Goldstack,
            Item::Hammer,
            Item::Teapot,
            Item::Sword,
            Item::Crossbow,
        ];
        step(&mut g, HundredsStep::Mood);
        assert!(at_daylight(&g));
        assert_eq!(g.hundreds(LORD).mood, Mood::Lavish);
    }

    #[test]
    fn daylight_goes_from_crafting_to_command_to_advancing() {
        // Law 14.5
        let mut g = hundreds(2);
        strongholds(&mut g, 0, 1);
        give(&mut g, LORD, "fox_anvil");
        g.players[LORD].items = vec![Item::Boot, Item::Sword];
        g.board[0].warriors[ENEMY] = 1;
        daylight(&mut g);
        let all = [Button::Craft, Button::Move, Button::Battle, Button::Advance];
        assert_eq!(buttons(&g)[1..], all);
        let battle = |g: &mut GameState| {
            press(g, Button::Battle);
            g.apply(Action::Clearing(0)).unwrap();
            g.apply(Action::Player(ENEMY)).unwrap();
            roll(g, [0, 0]);
        };
        battle(&mut g);
        // Comando 2: ne resta una; niente più crafting
        assert_eq!(buttons(&g)[1..], all[1..]);
        let mut spent = g.clone();
        battle(&mut spent);
        assert_eq!(buttons(&spent)[1..], [Button::Advance]);
        // avanzare chiude Comandare
        press(&mut g, Button::Advance);
        g.apply(Action::Clearing(1)).unwrap();
        g.apply(Action::Number(0)).unwrap();
        assert_eq!(buttons(&g)[1..], [Button::Advance]);
    }

    #[test]
    fn a_grandiose_warlord_advances_first() {
        // Law 14.7.2
        let mut g = hundreds(2);
        g.hundreds_mut(LORD).mood = Mood::Grandiose;
        daylight(&mut g);
        assert_eq!(buttons(&g)[1..], [Button::Move, Button::Advance]);
        let mut moved = g.clone();
        press(&mut g, Button::Advance);
        g.apply(Action::Clearing(1)).unwrap();
        g.apply(Action::Number(2)).unwrap();
        assert_eq!(buttons(&g)[1..], [Button::Move]);
        // Comandare chiude Avanzare
        moved.hundreds_mut(LORD).commanded = 1;
        moved.refresh();
        assert_eq!(buttons(&moved), vec![Button::EndDaylight]);
    }

    #[test]
    fn strongholds_need_a_card_a_slot_and_rule() {
        // Law 14.5.2.III
        let mut g = hundreds(1);
        g.board[1].warriors[LORD] = 1;
        g.board[4].warriors = [2, 1, 0, 0, 0];
        let card = give(&mut g, LORD, "bunny_cobbler");
        give(&mut g, LORD, "mouse_sword");
        daylight(&mut g);
        // coniglio 1 sì; topo 4 non è governata; per la volpe 0 non c'è la carta
        press(&mut g, Button::Build);
        assert_eq!(g.board[1].buildings_of(LORD), 1);
        assert!(!g.hand(LORD).contains(&card));
        assert_eq!(g.hundreds(LORD).commanded, 1);
        // Law 14.3.1: sei roccaforti in tutto
        strongholds(&mut g, 11, 5);
        give(&mut g, LORD, "bunny_cobbler");
        assert!(g.stronghold_clearings(LORD).is_empty());
    }

    #[test]
    fn a_command_move_asks_about_the_warlord() {
        // Law 14.5.2.I: è un guerriero come gli altri, può restare o partire
        let mut g = hundreds(2);
        daylight(&mut g);
        let mv = |g: &GameState, n: u32| {
            let mut g = g.clone();
            press(&mut g, Button::Move);
            g.apply(Action::Clearing(0)).unwrap();
            g.apply(Action::Clearing(4)).unwrap();
            g.apply(Action::Number(n)).unwrap();
            g
        };
        let mut some = mv(&g, 1);
        assert_eq!(buttons(&some), vec![Button::Warlord, Button::Decline]);
        let mut stays = some.clone();
        press(&mut some, Button::Warlord);
        assert_eq!(some.hundreds(LORD).warlord, Some(4));
        press(&mut stays, Button::Decline);
        assert_eq!(stays.hundreds(LORD).warlord, Some(0));
        let all = mv(&g, 3);
        assert_eq!(all.hundreds(LORD).warlord, Some(4));
    }

    #[test]
    fn advancing_moves_and_then_battles() {
        // Law 14.5.3
        let mut g = hundreds(2);
        for c in [1, 4] {
            g.board[c].warriors[ENEMY] = 1;
        }
        daylight(&mut g);
        press(&mut g, Button::Advance);
        // senza nemici accanto deve muovere
        assert_eq!(g.legal_actions(), clearings(&[1, 3, 4]));
        g.apply(Action::Clearing(4)).unwrap();
        assert_eq!(g.legal_actions().len(), 3); // 0, 1 o 2 guerrieri con lui
        g.apply(Action::Number(1)).unwrap();
        assert_eq!(g.hundreds(LORD).warlord, Some(4));
        assert_eq!(g.board[0].warriors[LORD], 1);
        assert_eq!(g.board[4].warriors[LORD], 2);
        assert_eq!(g.legal_actions(), vec![Action::Player(ENEMY), Action::Pass]);
        g.apply(Action::Player(ENEMY)).unwrap();
        roll(&mut g, [1, 0]);
        assert_eq!(g.board[4].warriors[ENEMY], 0);
        assert!(at_daylight(&g));
    }

    #[test]
    fn a_relentless_warlord_acts_again_after_moving_and_battling() {
        // Law 14.7.5
        let start = || {
            let mut g = hundreds(2);
            g.hundreds_mut(LORD).mood = Mood::Relentless;
            g.board[1].warriors[ENEMY] = 2;
            daylight(&mut g);
            press(&mut g, Button::Advance);
            g.apply(Action::Clearing(1)).unwrap();
            g.apply(Action::Number(2)).unwrap();
            g
        };
        let mut g = start();
        g.apply(Action::Player(ENEMY)).unwrap();
        roll(&mut g, [1, 0]);
        // un altro movimento, o niente e allora un'altra battaglia
        assert_eq!(
            g.legal_actions(),
            [clearings(&[0, 2]), vec![Action::Pass]].concat()
        );
        let mut again = g.clone();
        g.apply(Action::Clearing(2)).unwrap();
        g.apply(Action::Number(0)).unwrap();
        assert_eq!(g.hundreds(LORD).warlord, Some(2));
        assert!(at_daylight(&g));
        again.apply(Action::Pass).unwrap();
        again.apply(Action::Player(ENEMY)).unwrap();
        roll(&mut again, [1, 0]);
        assert_eq!(again.board[1].warriors[ENEMY], 0);
        assert!(at_daylight(&again));
        // senza battaglia niente azione in più
        let mut g = start();
        g.apply(Action::Pass).unwrap();
        assert!(at_daylight(&g));
    }

    #[test]
    fn inciting_spends_cards_for_mobs() {
        // Law 14.6.1
        let mut g = hundreds(0);
        g.board[4].warriors[LORD] = 1;
        let mouse = give(&mut g, LORD, "mouse_sword");
        let bird = give(&mut g, LORD, "bird_armorers");
        step(&mut g, HundredsStep::Incite);
        assert_eq!(
            g.legal_actions(),
            [clearings(&[0, 4]), vec![Action::Pass]].concat()
        );
        g.apply(Action::Clearing(4)).unwrap();
        g.apply(Action::Card(mouse)).unwrap();
        // nella 4 la folla c'è già; per la 0 resta l'uccello
        assert_eq!(
            g.legal_actions(),
            [clearings(&[0]), vec![Action::Pass]].concat()
        );
        g.apply(Action::Clearing(0)).unwrap();
        assert_eq!(mobs(&g), vec![0, 4]);
        assert!(!g.hand(LORD).contains(&bird) && at_daylight(&g));
    }

    #[test]
    fn a_jubilant_warlord_spreads_the_mob_up_to_four_times() {
        // Law 14.7.3
        let mut g = hundreds(0);
        g.hundreds_mut(LORD).mood = Mood::Jubilant;
        give(&mut g, LORD, "fox_anvil");
        step(&mut g, HundredsStep::Incite);
        g.apply(Action::Clearing(0)).unwrap();
        for (suit, chosen) in [(2, 4), (0, 5), (0, 7), (1, 1)] {
            assert_eq!(buttons(&g), vec![Button::RollMob, Button::Decline]);
            press(&mut g, Button::RollMob);
            assert_eq!(g.pending(), &Pending::Chance(Chance::MobDie));
            // il seme 7 (volpe) tocca solo 2, 6 e 8: con la folla in 5 non c'è dove metterla
            g.resolve_chance(ChanceOutcome::Index(suit)).unwrap();
            if g.legal_actions().contains(&Action::Clearing(chosen)) {
                g.apply(Action::Clearing(chosen)).unwrap();
            }
        }
        assert_eq!(mobs(&g), vec![0, 1, 4, 5]);
        assert!(at_daylight(&g));
        // fuori dalla sua radura niente dado
        let mut g = hundreds(0);
        g.hundreds_mut(LORD).mood = Mood::Jubilant;
        g.board[4].warriors[LORD] = 1;
        give(&mut g, LORD, "mouse_sword");
        step(&mut g, HundredsStep::Incite);
        g.apply(Action::Clearing(4)).unwrap();
        assert!(at_daylight(&g));
    }

    #[test]
    fn oppressing_counts_ruled_clearings_without_enemies() {
        // Law 14.6.2
        let mut g = table(Faction::Vagabond);
        settle(&mut g, 0, 0);
        for c in [1, 2, 3] {
            g.board[c].warriors[LORD] = 2;
        }
        g.board[1].warriors[ENEMY] = 1; // governata, ma c'è un nemico
        g.vagabond_mut(2).pawn = Some(2); // anche la pedina è un pezzo nemico
        assert_eq!(g.oppressed(LORD), 2);
        for (n, vp) in [(1, 1), (2, 1), (3, 2), (4, 2), (5, 3), (6, 4), (9, 4)] {
            let mut g = table(Faction::Generic);
            for c in 0..n {
                g.board[c].warriors[LORD] = 1;
            }
            step(&mut g, HundredsStep::Oppress);
            assert_eq!(g.vp(LORD), vp, "{n} radure");
        }
    }

    #[test]
    fn a_rowdy_warlord_draws_more_cards() {
        // Law 14.6.3, 14.7.6
        let drawn = |mood: Mood, enemies: u8| {
            let mut g = hundreds(0);
            g.hundreds_mut(LORD).mood = mood;
            g.board[0].warriors[ENEMY] = enemies;
            g.board[0].tokens.push(Token {
                owner: 2,
                kind: TokenKind::Wood,
            });
            step(&mut g, HundredsStep::Draw);
            g.hand(LORD).len()
        };
        assert_eq!(drawn(Mood::Stubborn, 5), 1);
        assert_eq!(drawn(Mood::Rowdy, 1), 2);
        assert_eq!(drawn(Mood::Rowdy, 2), 3);
    }

    #[test]
    fn a_bitter_warlord_turns_mobs_into_warriors_before_the_roll() {
        // Law 14.7.1: anche in difesa, dalla sua radura e da quelle adiacenti
        let mut g = hundreds(0);
        g.hundreds_mut(LORD).mood = Mood::Bitter;
        for c in [0, 1, 2] {
            mob(&mut g, c);
        }
        g.board[0].warriors[ENEMY] = 2;
        fight(&mut g, ENEMY, LORD, 0);
        assert_eq!(
            g.legal_actions(),
            [clearings(&[0, 1]), vec![Action::Pass]].concat()
        );
        g.apply(Action::Clearing(1)).unwrap();
        assert_eq!(g.board[0].warriors[LORD], 2);
        g.apply(Action::Pass).unwrap();
        assert_eq!(g.pending(), &Pending::Chance(Chance::BattleDice));
        assert_eq!(mobs(&g), vec![0, 2]);
        assert_eq!(g.vp(ENEMY), 0);
    }

    #[test]
    fn a_stubborn_warlord_ignores_the_first_hit() {
        // Law 14.7.7
        let mut g = hundreds(3);
        g.board[0].warriors[ENEMY] = 3;
        fight(&mut g, ENEMY, LORD, 0);
        roll(&mut g, [2, 0]);
        press(&mut g, Button::Decline);
        assert_eq!(g.board[0].warriors[LORD], 3);
        // altrove no
        g.board[4].warriors = [3, 3, 0, 0, 0];
        fight(&mut g, ENEMY, LORD, 4);
        roll(&mut g, [2, 0]);
        assert_eq!(g.board[4].warriors[LORD], 1);
        // un'imboscata: un colpo invece di due, e poi si contano tutti
        let mut g = hundreds(3);
        g.board[0].warriors[ENEMY] = 3;
        let ambush = give(&mut g, ENEMY, "fox_ambush");
        fight(&mut g, LORD, ENEMY, 0);
        g.apply(Action::Card(ambush)).unwrap();
        press(&mut g, Button::Decline);
        assert_eq!(g.board[0].warriors[LORD], 3);
        roll(&mut g, [1, 1]);
        press(&mut g, Button::Decline);
        assert_eq!(g.board[0].warriors[LORD], 2);
    }

    #[test]
    fn a_wrathful_warlord_hits_harder_when_attacking() {
        // Law 14.7.8
        let mut g = hundreds(3);
        g.hundreds_mut(LORD).mood = Mood::Wrathful;
        g.board[0].warriors[ENEMY] = 4;
        fight(&mut g, LORD, ENEMY, 0);
        roll(&mut g, [1, 0]);
        assert_eq!(g.board[0].warriors[ENEMY], 2);
        fight(&mut g, ENEMY, LORD, 0);
        roll(&mut g, [0, 0]);
        assert_eq!(g.board[0].warriors, [2, 4, 0, 0, 0]);
    }

    #[test]
    fn a_lavish_warlord_trades_items_for_warriors() {
        // Law 14.7.4
        let mut g = hundreds(0);
        g.hundreds_mut(LORD).mood = Mood::Lavish;
        g.players[LORD].items = vec![Item::Boot, Item::Sword];
        step(&mut g, HundredsStep::Lavish);
        assert_eq!(
            g.legal_actions(),
            vec![item(Item::Boot), item(Item::Sword), Action::Pass]
        );
        g.apply(item(Item::Boot)).unwrap();
        assert_eq!(g.board[0].warriors[LORD], 3);
        g.apply(Action::Pass).unwrap();
        assert_eq!(g.items(LORD), &[Item::Sword]);
        assert_eq!(g.vp(LORD), 0);
        assert!(at_daylight(&g));
    }

    #[test]
    fn enemies_remove_mobs_and_strongholds_for_points() {
        // Law 3.2.1, 4.3.6
        let mut g = hundreds(0);
        g.board[1].warriors[ENEMY] = 3;
        mob(&mut g, 1);
        strongholds(&mut g, 1, 1);
        fight(&mut g, ENEMY, LORD, 1);
        roll(&mut g, [1, 0]);
        // difensore senza guerrieri: due colpi, tutti e due i pezzi
        assert_eq!(g.vp(ENEMY), 2);
        assert!(g.board[1].buildings.is_empty() && mobs(&g).is_empty());
    }
}
