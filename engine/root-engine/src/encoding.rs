//! Codifica per il RL (T3.5): le azioni in uno spazio piatto di dimensione fissa con maschera, le
//! osservazioni dal punto di vista di un giocatore (PLAN.md §3.1).
//!
//! I giocatori sono sempre **relativi** a chi osserva (0 = sé stesso, 1 = il successivo in senso
//! orario, ...), così la stessa rete gioca da ogni seggio. Le informazioni nascoste (le mani degli
//! altri, l'ordine del mazzo) non entrano nell'osservazione.

use crate::board::{
    BuildingKind, Piece, RelicKind, TokenKind, BURROW, MAX_CLEARINGS, MAX_NODES, MAX_PLAYERS,
};
use crate::cards::{CardId, Item};
use crate::factions::eyrie::{DECREE_COLUMNS, LEADERS as LEADER_KINDS};
use crate::factions::vagabond::{quests, ItemState, Relationship, CHARACTERS, ITEMS, QUEST_CARDS};
use crate::factions::Faction;
use crate::map::Suit;
use crate::state::{Action, Button, GameState, Pending, Question, Step};

/// Numeri che si possono chiedere: da 0 a 25 (i guerrieri della Marquise).
pub const MAX_NUMBER: u32 = 25;
/// Canali di `GameState::node_adjacency` (T4.4):
/// 0 = sentieri aperti (Law 2.2.1), 1 = foreste (Law 2.4.1),
/// 2 = sentieri chiusi (Law M.4.2), 3 = lago/fiumi navigabili col Traghetto (Law M.3.2 / M.3.5).
pub const EDGE_CHANNELS: usize = 4;

const BUILDING_KINDS: [BuildingKind; 7] = [
    BuildingKind::Sawmill,
    BuildingKind::Workshop,
    BuildingKind::Recruiter,
    BuildingKind::Roost,
    BuildingKind::Base(Suit::Fox),
    BuildingKind::Base(Suit::Rabbit),
    BuildingKind::Base(Suit::Mouse),
];
const TOKEN_KINDS: [TokenKind; 3] = [TokenKind::Keep, TokenKind::Wood, TokenKind::Sympathy];
const PIECES: [Piece; 10] = [
    Piece::Building(BUILDING_KINDS[0]),
    Piece::Building(BUILDING_KINDS[1]),
    Piece::Building(BUILDING_KINDS[2]),
    Piece::Building(BUILDING_KINDS[3]),
    Piece::Building(BUILDING_KINDS[4]),
    Piece::Building(BUILDING_KINDS[5]),
    Piece::Building(BUILDING_KINDS[6]),
    Piece::Token(TOKEN_KINDS[0]),
    Piece::Token(TOKEN_KINDS[1]),
    Piece::Token(TOKEN_KINDS[2]),
];
/// Pezzi delle fazioni di espansione, col loro nome. Ogni tipo è di una sola fazione, quindi basta
/// una colonna per nodo (quanti ce ne sono) invece di una per giocatore; come azioni stanno in
/// coda allo spazio.
const EXTRA_PIECES: [(&str, Piece); 30] = [
    ("Garden", Piece::Building(BuildingKind::Garden)),
    ("TradePost", Piece::Token(TokenKind::TradePost)),
    ("Citadel", Piece::Building(BuildingKind::Citadel)),
    ("Market", Piece::Building(BuildingKind::Market)),
    ("Tunnel", Piece::Token(TokenKind::Tunnel)),
    ("Plot", Piece::Token(TokenKind::Plot)),
    ("Bomb", Piece::Token(TokenKind::Bomb)),
    ("Snare", Piece::Token(TokenKind::Snare)),
    ("Extortion", Piece::Token(TokenKind::Extortion)),
    ("Raid", Piece::Token(TokenKind::Raid)),
    ("Stronghold", Piece::Building(BuildingKind::Stronghold)),
    ("Mob", Piece::Token(TokenKind::Mob)),
    // il lato scoperto, poi quello coperto
    (
        "WaystationFigureJewelry",
        waystation(RelicKind::Figure, RelicKind::Jewelry),
    ),
    (
        "WaystationJewelryFigure",
        waystation(RelicKind::Jewelry, RelicKind::Figure),
    ),
    (
        "WaystationJewelryTablet",
        waystation(RelicKind::Jewelry, RelicKind::Tablet),
    ),
    (
        "WaystationTabletJewelry",
        waystation(RelicKind::Tablet, RelicKind::Jewelry),
    ),
    (
        "WaystationTabletFigure",
        waystation(RelicKind::Tablet, RelicKind::Figure),
    ),
    (
        "WaystationFigureTablet",
        waystation(RelicKind::Figure, RelicKind::Tablet),
    ),
    ("RelicFigure0", relic(RelicKind::Figure, 0)),
    ("RelicFigure1", relic(RelicKind::Figure, 1)),
    ("RelicFigure2", relic(RelicKind::Figure, 2)),
    ("RelicFigure3", relic(RelicKind::Figure, 3)),
    ("RelicTablet0", relic(RelicKind::Tablet, 0)),
    ("RelicTablet1", relic(RelicKind::Tablet, 1)),
    ("RelicTablet2", relic(RelicKind::Tablet, 2)),
    ("RelicTablet3", relic(RelicKind::Tablet, 3)),
    ("RelicJewelry0", relic(RelicKind::Jewelry, 0)),
    ("RelicJewelry1", relic(RelicKind::Jewelry, 1)),
    ("RelicJewelry2", relic(RelicKind::Jewelry, 2)),
    ("RelicJewelry3", relic(RelicKind::Jewelry, 3)),
];

const fn waystation(up: RelicKind, down: RelicKind) -> Piece {
    Piece::Building(BuildingKind::Waystation(up, down))
}

const fn relic(kind: RelicKind, value: u8) -> Piece {
    Piece::Token(TokenKind::Relic(kind, value))
}

/// Azioni delle fazioni di espansione: bottoni, pezzi e la Tana del Ducato (12.2.2).
const EXTRA_BUTTONS: usize = Button::COUNT - Button::BASE_COUNT;
const EXTRA_ACTIONS: usize = EXTRA_BUTTONS + EXTRA_PIECES.len() + 1;
const BUILDINGS: usize = BUILDING_KINDS.len();
const TOKENS: usize = TOKEN_KINDS.len();
const SUITS: usize = 4;
const LEADERS: usize = 4;
const COLUMNS: usize = 4;
/// Fazioni nell'ordine di `Faction as usize` (il one-hot della fazione).
const FACTION_KINDS: [Faction; 11] = [
    Faction::Marquise,
    Faction::Eyrie,
    Faction::Alliance,
    Faction::Vagabond,
    Faction::Generic,
    Faction::Lizard,
    Faction::Riverfolk,
    Faction::Duchy,
    Faction::Corvid,
    Faction::Hundreds,
    Faction::Keepers,
];
const FACTIONS: usize = FACTION_KINDS.len();
const QUESTIONS: usize = 16;
const PLACEMENTS: usize = 2;
const STARTING_BUILDINGS: usize = 3;
/// Flag dei passi: primo (craft/Decreto), uccello già aggiunto, abilità già offerte, facoltativo,
/// turno del difensore.
const STEP_FLAGS: usize = 5;
/// Modificatori di battaglia: tattiche brutali, genieri, armerie e Colpo rapido (Law V.9.2) di
/// attaccante e difensore.
const BATTLE_MODS: usize = 6;
/// Alleanza: numero di sostenitori e ufficiali.
const ALLIANCE: usize = 2;
/// Law 9.2.9: casella Ostile e le quattro del tracciato.
const RELATIONSHIPS: usize = 5;
/// Vagabondo (Law 9.2): personaggio, oggetti per stato, relazioni, missioni completate per seme,
/// coalizione.
const VAGABOND: usize = CHARACTERS.len()
    + Item::COUNT * ItemState::STATES.len()
    + MAX_PLAYERS * RELATIONSHIPS
    + SUITS
    + MAX_PLAYERS;
/// Caratteristiche di un nodo prima di quelle dei giocatori, e di ogni giocatore.
const NODE_HEAD: usize = 3 + 4 + 2;
const NODE_PLAYER: usize = 4 + BUILDINGS + TOKENS;
/// Posizione della pedina del Vagabondo nel blocco di un giocatore.
const NODE_PAWN: usize = 3;

// Spazio delle azioni: segmenti uno dopo l'altro, poi le carte (dipendono dal mazzo) e in coda le
// azioni delle fazioni di espansione (`GameState::extra_actions`): gli indici delle altre non
// cambiano, quindi partite registrate e campioni di imitazione restano validi.
const PASS: usize = 0;
const BUTTON: usize = PASS + 1;
const CLEARING: usize = BUTTON + Button::BASE_COUNT;
const NUMBER: usize = CLEARING + MAX_NODES;
const PLAYER: usize = NUMBER + MAX_NUMBER as usize + 1;
const LEADER: usize = PLAYER + MAX_PLAYERS;
const COLUMN: usize = LEADER + LEADERS;
const SUIT: usize = COLUMN + COLUMNS;
const PIECE: usize = SUIT + SUITS;
const CHARACTER: usize = PIECE + PIECES.len();
const ITEM: usize = CHARACTER + CHARACTERS.len();
const QUEST: usize = ITEM + Item::COUNT * ItemState::STATES.len();
const CARD: usize = QUEST + QUEST_CARDS;

/// Primo indice delle azioni "radura" (una per nodo: radure, poi foreste), per i logit per nodo.
pub const CLEARING_ACTIONS: usize = CLEARING;

/// Colonna che segna le foreste (Law 2.4).
const NODE_FOREST: usize = NODE_HEAD + MAX_PLAYERS * NODE_PLAYER + 1 + 4;
/// Prima colonna dei pezzi di espansione.
const NODE_EXTRA_PIECES: usize = NODE_FOREST + 1 + 2 * MAX_PLAYERS;
/// Caratteristiche di ogni radura (righe di `Observation::clearings`).
pub const CLEARING_FEATURES: usize =
    NODE_EXTRA_PIECES + EXTRA_PIECES.len() + GameState::PLOT_FEATURES + 1;

/// Nome di ogni colonna di `Observation::clearings` (`p1:warriors`, `p2:token:Sympathy`...;
/// giocatori relativi a chi osserva): come per `action_names`, gli strumenti Python usano i nomi
/// e non gli offset. Stesso ordine di `GameState::observe`.
pub fn clearing_feature_names() -> Vec<String> {
    let mut names: Vec<String> = [
        "suit:fox",
        "suit:rabbit",
        "suit:mouse",
        "slots",
        "free_slots",
        "ruin",
        "corner",
        "focus:0",
        "focus:1",
    ]
    .map(String::from)
    .to_vec();
    for rel in 0..MAX_PLAYERS {
        names.push(format!("p{rel}:warriors"));
        names.push(format!("p{rel}:ruler"));
        names.push(format!("p{rel}:crafters_used"));
        names.push(format!("p{rel}:pawn"));
        names.extend(BUILDING_KINDS.map(|k| format!("p{rel}:building:{k:?}")));
        names.extend(TOKEN_KINDS.map(|k| format!("p{rel}:token:{k:?}")));
    }
    names.extend(
        [
            "placed",
            "tower",
            "ferry",
            "closed_paths",
            "scorched",
            "forest",
        ]
        .map(String::from),
    );
    names
        .extend((0..MAX_PLAYERS).flat_map(|r| [format!("p{r}:buildings"), format!("p{r}:tokens")]));
    names.extend(EXTRA_PIECES.map(|(name, _)| format!("piece:{name}")));
    names.extend(GameState::plot_feature_names());
    names.push("warlord".to_string());
    names
}

/// Osservazione di un giocatore: una riga per radura (per una rete sul grafo della mappa) e un
/// vettore globale.
#[derive(Clone, Debug, PartialEq)]
pub struct Observation {
    /// `MAX_NODES × CLEARING_FEATURES`, per righe (radure, poi foreste); i nodi che la mappa non
    /// ha restano a 0.
    pub clearings: Vec<f32>,
    pub global: Vec<f32>,
}

impl GameState {
    pub fn action_space_size(&self) -> usize {
        self.extra_actions() + EXTRA_ACTIONS
    }

    /// Primo indice delle azioni delle fazioni di espansione.
    fn extra_actions(&self) -> usize {
        CARD + self.cards.kinds
    }

    /// Adiacenza fra i nodi della mappa, `EDGE_CHANNELS × MAX_NODES × MAX_NODES` per righe:
    /// - canale 0: sentieri aperti fra radure (Law 2.2.1);
    /// - canale 1: foreste con le radure che le circondano e con le foreste vicine (Law 2.4.1);
    /// - canale 2: sentieri chiusi ancora coperti su Montagna (Law M.4.2);
    /// - canale 3: fiumi/lago, popolato solo quando il Traghetto è presente (Law M.3.2 / M.3.5;
    ///   in T3.9 con la Compagnia del Fiume si popolerà su tutte le mappe).
    pub fn node_adjacency(&self) -> Vec<f32> {
        let n = MAX_NODES;
        let stride = n * n;
        let mut a = vec![0.0; EDGE_CHANNELS * stride];
        for (c, near) in self.map.adjacent.iter().enumerate() {
            for &d in near {
                a[c * n + d] = 1.0;
            }
        }
        for (i, forest) in self.map.forests.iter().enumerate() {
            let v = MAX_CLEARINGS + i;
            for &c in &forest.clearings {
                a[stride + v * n + c] = 1.0;
                a[stride + c * n + v] = 1.0;
            }
            for &other in &forest.adjacent {
                a[stride + v * n + MAX_CLEARINGS + other] = 1.0;
            }
        }
        for &[u, v] in &self.map.closed_paths {
            a[2 * stride + u * n + v] = 1.0;
            a[2 * stride + v * n + u] = 1.0;
        }
        // Law M.3.2 e 11.2.2: i fiumi contano sul Lago e quando gioca la Compagnia
        if self.map.ferry.is_some() || self.seat_of(Faction::Riverfolk).is_some() {
            for &[u, v] in &self.map.rivers {
                a[3 * stride + u * n + v] = 1.0;
                a[3 * stride + v * n + u] = 1.0;
            }
        }
        a
    }

    /// Indice dell'azione nello spazio piatto. Le copie della stessa carta hanno lo stesso indice
    /// (sono equivalenti); i bottoni si codificano per tipo, non per posizione nel menu.
    pub fn encode_action(&self, action: Action) -> Option<usize> {
        let Pending::Decision { player, question } = self.pending() else {
            return None;
        };
        Some(match action {
            Action::Pass => PASS,
            Action::Button(i) => match question {
                Question::Buttons(b) => match *b.get(i)? as usize {
                    base if base < Button::BASE_COUNT => BUTTON + base,
                    extra => self.extra_actions() + extra - Button::BASE_COUNT,
                },
                _ => return None,
            },
            Action::Clearing(BURROW) => self.extra_actions() + EXTRA_BUTTONS + EXTRA_PIECES.len(),
            Action::Clearing(c) => CLEARING + c,
            Action::Number(n) if n <= MAX_NUMBER => NUMBER + n as usize,
            Action::Number(_) => return None,
            Action::Player(p) => PLAYER + self.relative(*player, p),
            Action::Leader(l) => LEADER + l as usize,
            Action::Column(c) => COLUMN + c as usize,
            Action::Suit(s) => SUIT + s as usize,
            Action::Piece(p) => match PIECES.iter().position(|&q| q == p) {
                Some(base) => PIECE + base,
                None => {
                    self.extra_actions()
                        + EXTRA_BUTTONS
                        + EXTRA_PIECES.iter().position(|&(_, q)| q == p)?
                }
            },
            Action::Card(c) => self.card_action(c),
            Action::Character(c) => CHARACTER + c as usize,
            Action::Item(i, s) => ITEM + i as usize * ItemState::STATES.len() + s.index(),
            Action::Quest(q) => QUEST + usize::from(q),
        })
    }

    /// Indice del tipo di `card` nello spazio delle azioni.
    pub(crate) fn card_action(&self, card: CardId) -> usize {
        CARD + self.kind_of(card)
    }

    /// Nome di ogni indice dello spazio delle azioni (`pass`, `button:Craft`, `clearing:3`,
    /// `player:1` relativo a chi decide, `card:fox_anvil`...): gli strumenti Python usano i nomi,
    /// non gli offset, così aggiungere azioni non li rompe.
    pub fn action_names(&self) -> Vec<String> {
        let mut names = vec!["pass".to_string()];
        let (base, extra) = Button::ALL.split_at(Button::BASE_COUNT);
        names.extend(base.iter().map(|b| format!("button:{b:?}")));
        names.extend((0..MAX_CLEARINGS).map(|c| format!("clearing:{c}")));
        names.extend((0..MAX_NODES - MAX_CLEARINGS).map(|f| format!("forest:{f}")));
        names.extend((0..=MAX_NUMBER).map(|n| format!("number:{n}")));
        names.extend((0..MAX_PLAYERS).map(|p| format!("player:{p}")));
        names.extend(LEADER_KINDS.iter().map(|l| format!("leader:{l:?}")));
        names.extend(DECREE_COLUMNS.iter().map(|c| format!("column:{c:?}")));
        names.extend(
            [Suit::Fox, Suit::Rabbit, Suit::Mouse, Suit::Bird]
                .iter()
                .map(|s| format!("suit:{s:?}")),
        );
        names.extend(PIECES.iter().map(|p| match p {
            Piece::Building(b) => format!("piece:{b:?}"),
            Piece::Token(t) => format!("piece:{t:?}"),
        }));
        names.extend(CHARACTERS.iter().map(|c| format!("character:{c:?}")));
        for item in ITEMS {
            names.extend(ItemState::STATES.iter().map(|s| {
                let name = match (s.damaged, s.exhausted) {
                    (false, false) => "ready",
                    (false, true) => "exhausted",
                    (true, false) => "damaged",
                    (true, true) => "damaged_exhausted",
                };
                // Law 9.7.2: oggetto "R" (solo con due Vagabondi)
                format!("item:{item:?}:{name}{}", if s.ruin { ":ruin" } else { "" })
            }));
        }
        names.extend((0..QUEST_CARDS).map(|q| format!("quest:{q}")));
        names.extend(self.card_kind_names().iter().map(|k| format!("card:{k}")));
        names.extend(extra.iter().map(|b| format!("button:{b:?}")));
        names.extend(EXTRA_PIECES.map(|(name, _)| format!("piece:{name}")));
        names.push("burrow".to_string());
        names
    }

    /// Nome del tipo di ogni carta, per `kind_index`.
    fn card_kind_names(&self) -> Vec<String> {
        let mut kinds = vec![String::new(); self.cards.kinds];
        for card in &self.cards.cards {
            kinds[card.kind_index].clone_from(&card.kind);
        }
        kinds
    }

    /// Nome di ogni elemento di `Observation::global`, nello stesso ordine di `observe`
    /// (`p1:vp`, `hand:fox_anvil`, `step:17`...). Serve ad adattare per nome le reti salvate
    /// quando la codifica cresce (`rl/layout.py`): un nome non cambia mai significato, e i passi
    /// (`Step::kind`) e le domande si aggiungono solo in coda.
    pub fn global_feature_names(&self) -> Vec<String> {
        const SUIT_KINDS: [Suit; SUITS] = [Suit::Fox, Suit::Rabbit, Suit::Mouse, Suit::Bird];
        let kinds = self.card_kind_names();
        let cards = |prefix: &str| -> Vec<String> {
            kinds.iter().map(|k| format!("{prefix}:{k}")).collect()
        };
        let suits = |prefix: &str| SUIT_KINDS.map(|s| format!("{prefix}:{s:?}"));
        let seats = |prefix: &str| -> Vec<String> {
            (0..MAX_PLAYERS).map(|r| format!("{prefix}:{r}")).collect()
        };
        let numbered = |prefix: &str, n: usize| -> Vec<String> {
            (0..n).map(|i| format!("{prefix}:{i}")).collect()
        };
        let mut names: Vec<String> = Vec::with_capacity(self.global_features());
        for rel in 0..MAX_PLAYERS {
            let p = format!("p{rel}");
            names.push(format!("{p}:present"));
            names.extend(FACTION_KINDS.map(|f| format!("{p}:faction:{f:?}")));
            names.push(format!("{p}:vp"));
            names.push(format!("{p}:hand_size"));
            names.extend(ITEMS.map(|i| format!("{p}:item:{i:?}")));
            names.extend(suits(&format!("{p}:dominance")));
            names.extend(cards(&format!("{p}:crafted")));
            names.extend(cards(&format!("{p}:known")));
            names.extend(LEADER_KINDS.map(|l| format!("{p}:leader:{l:?}")));
            names.extend(LEADER_KINDS.map(|l| format!("{p}:leader_available:{l:?}")));
            for column in DECREE_COLUMNS {
                names.extend(suits(&format!("{p}:decree:{column:?}")));
            }
            names.push(format!("{p}:supporters"));
            names.push(format!("{p}:officers"));
            names.extend(CHARACTERS.map(|c| format!("{p}:character:{c:?}")));
            for item in ITEMS {
                names.extend(numbered(
                    &format!("{p}:satchel:{item:?}"),
                    ItemState::STATES.len(),
                ));
            }
            for other in 0..MAX_PLAYERS {
                names.push(format!("{p}:relationship:{other}:hostile"));
                names.extend(numbered(
                    &format!("{p}:relationship:{other}:track"),
                    RELATIONSHIPS - 1,
                ));
            }
            names.extend(suits(&format!("{p}:quests_done")));
            names.extend(seats(&format!("{p}:coalition")));
        }
        names.extend(cards("hand"));
        names.extend(cards("supporters"));
        names.extend(cards("discard"));
        names.push("deck".to_string());
        names.extend(ITEMS.map(|i| format!("supply:{i:?}")));
        names.extend(suits("dominance_available"));
        names.extend(seats("current"));
        names.extend(
            [
                "actions",
                "turn",
                "crafted",
                "opened_path",
                "ferry_used",
                "acted",
                "recruited",
                "despot_scored",
                "tax_collected",
                "stood_and_delivered",
                "codebroken",
                "improvised",
                "instigated",
            ]
            .map(String::from),
        );
        names.extend(numbered("quest", QUEST_CARDS));
        names.push("quest_deck".to_string());
        names.extend(seats("aided"));
        names.extend(seats("battle_ally"));
        names.push("ally_hits".to_string());
        names.push("item_hits".to_string());
        names.extend(numbered("question", QUESTIONS));
        names.extend(numbered("step", Step::KINDS));
        names.extend(numbered("step_below", Step::KINDS));
        // `encode_step`
        names.extend(cards("step_card"));
        names.extend(DECREE_COLUMNS.map(|c| format!("step_column:{c:?}")));
        names.extend(suits("step_suit"));
        names.extend(suits("step_used"));
        names.extend(["step_place:Wood", "step_place:Warrior"].map(String::from));
        names.extend(numbered("step_starting_building", STARTING_BUILDINGS));
        names.push("step_left".to_string());
        names.extend(
            [
                "step_first",
                "step_bird_added",
                "step_offered",
                "step_optional",
                "step_defender_turn",
                "step_rolled:0",
                "step_rolled:1",
                "step_mods:brutal",
                "step_mods:sappers",
                "step_mods:attacker_armorers",
                "step_mods:defender_armorers",
                "step_mods:swift_strike:0",
                "step_mods:swift_strike:1",
            ]
            .map(String::from),
        );
        names.extend(seats("step_player:0"));
        names.extend(seats("step_player:1"));
        names.extend(Self::lizard_feature_names(&kinds));
        names.extend(Self::riverfolk_feature_names());
        names.extend(Self::duchy_feature_names(&kinds));
        names.extend(Self::hundreds_feature_names());
        names.extend(Self::keepers_feature_names());
        names
    }

    /// Un'azione legale con questo indice, se c'è.
    pub fn decode_action(&self, index: usize) -> Option<Action> {
        self.legal_actions()
            .into_iter()
            .find(|&a| self.encode_action(a) == Some(index))
    }

    /// 1 per gli indici delle azioni legali (tutto 0 se non si aspetta una decisione).
    pub fn action_mask(&self) -> Vec<u8> {
        let mut mask = vec![0; self.action_space_size()];
        for a in self.legal_actions() {
            if let Some(i) = self.encode_action(a) {
                mask[i] = 1;
            }
        }
        mask
    }

    pub fn global_features(&self) -> usize {
        let k = self.cards.kinds;
        let per_player = 1
            + FACTIONS
            + 2
            + Item::COUNT
            + SUITS
            + 2 * k
            + LEADERS * 2
            + COLUMNS * SUITS
            + ALLIANCE
            + VAGABOND;
        MAX_PLAYERS * per_player
            + 3 * k
            + 1
            + Item::COUNT
            + SUITS
            + MAX_PLAYERS
            + 13
            + QUEST_CARDS
            + 1
            + 2 * MAX_PLAYERS
            + 2
            + QUESTIONS
            + 2 * Step::KINDS
            + Self::step_features(k)
            + Self::lizard_features(k)
            + Self::RIVERFOLK_FEATURES
            + Self::duchy_features(k)
            + Self::HUNDREDS_FEATURES
            + Self::KEEPERS_FEATURES
    }

    /// Parametri del passo corrente che non stanno sulla plancia (la carta scelta, la colonna del
    /// Decreto, quanti pezzi restano...): senza, la rete non saprebbe a cosa si riferisce la domanda.
    fn step_features(kinds: usize) -> usize {
        kinds
            + COLUMNS
            + SUITS
            + SUITS
            + PLACEMENTS
            + STARTING_BUILDINGS
            + 1
            + STEP_FLAGS
            + 2
            + BATTLE_MODS
            + 2 * MAX_PLAYERS
    }

    pub fn observe(&self, viewer: usize) -> Observation {
        let n = self.players.len();
        let seat = |rel: usize| (viewer + rel) % n;
        let top = self.stack.last().map(Step::kind);
        let placed = match self.stack.last() {
            Some(Step::MarquisePlace { placed, .. }) => Some(placed),
            _ => None,
        };

        // con le sole fazioni base le colonne dei pezzi delle espansioni restano a zero
        let expansions = self.players.iter().any(|p| p.faction.is_expansion());

        let mut clearings = vec![0.0; MAX_NODES * CLEARING_FEATURES];
        for (c, (info, state)) in self.map.clearings.iter().zip(&self.board).enumerate() {
            let row = &mut clearings[c * CLEARING_FEATURES..(c + 1) * CLEARING_FEATURES];
            let mut f = Features(row, 0);
            f.one_hot(
                3,
                info.suit.filter(|&s| s != Suit::Bird).map(|s| s as usize),
            );
            f.push(f32::from(info.slots) / 3.0);
            f.push(self.free_slots(c) as f32 / 3.0);
            f.push(f32::from(u8::from(state.ruin)));
            f.push(f32::from(u8::from(info.corner)));
            // radure a cui si riferisce la domanda (es. la partenza di un movimento)
            for r in top.map_or([None, None], |(_, r)| r) {
                f.push(f32::from(u8::from(r == Some(c))));
            }
            let ruler = self.ruler(c);
            for rel in 0..MAX_PLAYERS {
                if rel >= n {
                    f.skip(NODE_PLAYER);
                    continue;
                }
                let p = seat(rel);
                f.push(f32::from(state.warriors[p]) / 10.0);
                f.push(f32::from(u8::from(ruler == Some(p))));
                // Law 4.1.1: pezzi per il crafting già usati in questo turno
                f.push(f32::from(state.crafters_used[p]) / 3.0);
                // Law 9.2.2: la pedina del Vagabondo (anche nelle foreste, sotto)
                f.push(f32::from(u8::from(self.pawn_at(p) == Some(c))));
                for kind in BUILDING_KINDS {
                    let count = state
                        .buildings
                        .iter()
                        .filter(|b| b.owner == p && b.kind == kind);
                    f.push(count.count() as f32);
                }
                for kind in TOKEN_KINDS {
                    let count = state
                        .tokens
                        .iter()
                        .filter(|t| t.owner == p && t.kind == kind);
                    f.push(count.count() as f32);
                }
            }
            // pezzi già piazzati qui nel passo corrente (Law 6.4, 6.5.3: uno per edificio)
            f.push(placed.map_or(0.0, |placed| f32::from(placed[c]) / 3.0));
            // Law M.4.4: il Passo; Law M.3.5: il Traghetto; Law M.4.2: sentieri chiusi che toccano
            // la radura
            f.push(f32::from(u8::from(self.map.tower == Some(c))));
            f.push(f32::from(u8::from(self.map.ferry == Some(c))));
            let closed = self.map.closed_paths.iter().filter(|p| p.contains(&c));
            f.push(closed.count() as f32 / 2.0);
            // Law V.6.2: la F della Terra bruciata
            f.push(f32::from(u8::from(state.scorched)));
            f.skip(1); // la colonna delle foreste
            for rel in 0..MAX_PLAYERS {
                if rel >= n {
                    f.skip(2);
                    continue;
                }
                f.push(state.buildings_of(seat(rel)) as f32);
                f.push(state.tokens_of(seat(rel)) as f32);
            }
            if expansions {
                for (_, piece) in EXTRA_PIECES {
                    f.push(state.count_of(piece) as f32);
                }
            } else {
                f.skip(EXTRA_PIECES.len());
            }
            self.encode_plots(&mut f, viewer, c);
            f.flag(self.has_warlord(c));
        }
        // Law 2.4: le righe delle foreste, segnate da `NODE_FOREST`
        for i in 0..self.map.forests.len() {
            let row = (MAX_CLEARINGS + i) * CLEARING_FEATURES;
            clearings[row + NODE_FOREST] = 1.0;
            for rel in 0..n {
                if self.pawn_at(seat(rel)) == Some(MAX_CLEARINGS + i) {
                    clearings[row + NODE_HEAD + rel * NODE_PLAYER + NODE_PAWN] = 1.0;
                }
            }
            if expansions {
                for (j, (_, piece)) in EXTRA_PIECES.into_iter().enumerate() {
                    clearings[row + NODE_EXTRA_PIECES + j] = self.relics_in_forest(i, piece) as f32;
                }
            }
        }

        let k = self.cards.kinds;
        let mut global = vec![0.0; self.global_features()];
        let mut f = Features(&mut global, 0);
        for rel in 0..MAX_PLAYERS {
            if rel >= n {
                f.skip(
                    1 + FACTIONS
                        + 2
                        + Item::COUNT
                        + SUITS
                        + 2 * k
                        + LEADERS * 2
                        + COLUMNS * SUITS
                        + ALLIANCE
                        + VAGABOND,
                );
                continue;
            }
            let p = &self.players[seat(rel)];
            f.push(1.0);
            f.one_hot(FACTIONS, Some(p.faction as usize));
            f.push(p.vp as f32 / 30.0);
            f.push(p.hand.len() as f32 / 10.0);
            for item in 0..Item::COUNT {
                f.push(p.items.iter().filter(|&&i| i as usize == item).count() as f32);
            }
            // Law 3.3.1: seme del Dominio attivato (decide la condizione di vittoria)
            let dominance = p
                .dominance
                .map(|c| self.cards.cards[usize::from(c)].suit as usize);
            f.one_hot(SUITS, dominance);
            f.counts(k, p.crafted.iter().map(|&c| self.kind_of(c)));
            // carte note (`knowledge.rs`): degli altri, quelle che chi osserva ha visto; di sé,
            // quelle che ha visto qualcun altro
            let known = p.known.iter().filter(|(_, mask)| match rel {
                0 => *mask != 0,
                _ => mask & (1 << viewer) != 0,
            });
            f.counts(k, known.map(|&(c, _)| self.kind_of(c)));
            match p.state.eyrie() {
                Some(e) => {
                    f.one_hot(LEADERS, e.leader.map(|l| l as usize));
                    let available = e.available.iter().map(|&l| l as usize);
                    f.counts(LEADERS, available);
                    for column in &e.decree {
                        let suits = column.iter().map(|&c| self.decree_card_suit(c) as usize);
                        f.counts(SUITS, suits);
                    }
                }
                None => f.skip(LEADERS * 2 + COLUMNS * SUITS),
            }
            // Law 8.2.3: i Sostenitori sono coperti, se ne vede solo il numero
            f.push(self.supporters(seat(rel)).len() as f32 / 10.0);
            f.push(f32::from(self.officers(seat(rel))) / 5.0);
            self.encode_vagabond(&mut f, seat(rel), viewer);
        }
        // la propria mano; gli scarti sono pubblici
        f.counts(
            k,
            self.players[viewer].hand.iter().map(|&c| self.kind_of(c)),
        );
        // i propri Sostenitori (Law 8.2.3: l'Alleanza può guardarli)
        f.counts(k, self.supporters(viewer).iter().map(|&c| self.kind_of(c)));
        f.counts(k, self.discard.iter().map(|&c| self.kind_of(c)));
        f.push(self.deck.len() as f32 / 54.0);
        for &left in &self.item_supply {
            f.push(f32::from(left));
        }
        let dominance = self.available_dominance.iter();
        f.counts(
            SUITS,
            dominance.map(|&c| self.cards.cards[usize::from(c)].suit as usize),
        );
        f.one_hot(MAX_PLAYERS, Some(self.relative(viewer, self.current)));
        f.push(f32::from(self.turn_state.actions) / 3.0);
        f.push(self.turn() as f32 / 100.0);
        f.push(f32::from(u8::from(self.turn_state.crafted)));
        f.push(f32::from(u8::from(self.turn_state.opened_path)));
        f.push(f32::from(u8::from(self.turn_state.ferry_used)));
        // azioni e abilità già usate nel turno (es. Law 6.5.3: Reclutamento una volta)
        let t = &self.turn_state;
        for used in [
            t.acted,
            t.recruited,
            t.despot_scored,
            t.tax_collected,
            t.stood_and_delivered,
            t.codebroken,
            t.improvised,
            t.instigator.is_some(),
        ] {
            f.push(f32::from(u8::from(used)));
        }
        // Law 9.3.3: missioni scoperte e quante ne restano
        f.counts(QUEST_CARDS, self.quests.iter().map(|&q| usize::from(q)));
        f.push(self.quest_deck.len() as f32 / QUEST_CARDS as f32);
        // Law 9.2.9.I: carte date con l'Aiuto in questo turno; Law 9.2.9.IId: l'Alleato in
        // battaglia e i colpi già presi
        for rel in 0..MAX_PLAYERS {
            let aided = if rel < n { t.aided[seat(rel)] } else { 0 };
            f.push(f32::from(aided) / 3.0);
        }
        f.one_hot(MAX_PLAYERS, t.battle_ally.map(|a| self.relative(viewer, a)));
        f.push(f32::from(t.ally_hits) / 3.0);
        f.push(f32::from(t.item_hits) / 3.0);
        let question = match self.pending() {
            Pending::Decision { question, .. } => Some(match question {
                Question::Buttons(_) => 0,
                Question::Clearing(_) => 1,
                Question::OptionalClearing(_) => 2,
                Question::Number { .. } => 3,
                Question::Player(_) => 4,
                Question::Leader(_) => 5,
                Question::Column(_) => 6,
                Question::Suit(_) => 7,
                Question::Piece(_) => 8,
                Question::Card { .. } => 9,
                Question::Character(_) => 10,
                Question::Item(_) => 11,
                Question::OptionalItem(_) => 12,
                Question::Quest(_) => 13,
                Question::OptionalPlayer(_) => 14,
                Question::OptionalPiece(_) => 15,
            }),
            _ => None,
        };
        f.one_hot(QUESTIONS, question);
        f.one_hot(Step::KINDS, top.map(|(kind, _)| kind));
        // passi in attesa sotto la domanda (es. altri Ospedali da campo o Oltraggi da risolvere)
        let below = self.stack.iter().rev().skip(1).map(|s| s.kind().0);
        f.counts(Step::KINDS, below);
        self.encode_step(&mut f, viewer);
        self.encode_lizard(&mut f);
        self.encode_riverfolk(&mut f, viewer);
        self.encode_duchy(&mut f);
        self.encode_hundreds(&mut f);
        self.encode_keepers(&mut f);
        debug_assert_eq!(f.1, global.len());
        Observation { clearings, global }
    }

    fn encode_step(&self, f: &mut Features, viewer: usize) {
        let step = self.stack.last();
        // i passi delle fazioni di espansione dicono da soli che cosa mostrare
        let info = step.and_then(Step::info);
        let card = match step {
            Some(
                Step::CraftPay { card, .. }
                | Step::OverworkClearing { card, .. }
                | Step::DecreeAddColumn { card, .. }
                | Step::SpendForDominance { target: card, .. },
            ) => Some(self.kind_of(*card)),
            _ => info.and_then(|i| i.card).map(|c| self.kind_of(c)),
        };
        f.one_hot(self.cards.kinds, card);
        let column = match step {
            Some(
                Step::DecreeResolve { column, .. } | Step::DecreeTarget { action: column, .. },
            ) => Some(*column as usize),
            _ => None,
        };
        f.one_hot(COLUMNS, column);
        let suit = match step {
            Some(Step::DecreeTarget { suit, .. }) => Some(*suit as usize),
            _ => info.and_then(|i| i.suit).map(|s| s as usize),
        };
        f.one_hot(SUITS, suit);
        match step {
            Some(Step::DecreeResolve { used, .. }) => {
                for &u in used {
                    f.push(f32::from(u));
                }
            }
            _ => f.skip(SUITS),
        }
        let placement = match step {
            Some(Step::MarquisePlace { what, .. }) => Some(*what as usize),
            _ => None,
        };
        f.one_hot(PLACEMENTS, placement);
        let index = match step {
            Some(Step::MarquiseStartingBuilding { index, .. }) => Some(usize::from(*index)),
            _ => None,
        };
        f.one_hot(STARTING_BUILDINGS, index);
        let left = match step {
            Some(
                Step::RemovePieces { left, .. }
                | Step::CraftPay { left, .. }
                | Step::MarquisePlace { left, .. }
                | Step::MarquisePayWood { left, .. }
                | Step::FieldHospital { warriors: left, .. }
                | Step::SpendSupporters { left, .. }
                | Step::MilitaryOperations { left, .. },
            ) => f32::from(*left) / 10.0,
            _ => info.map_or(0.0, |i| f32::from(i.left) / 10.0),
        };
        f.push(left);
        let flag = |b: bool| f32::from(u8::from(b));
        let (first, bird_added, offered, optional, defender_turn) = match step {
            Some(Step::Craft { first, .. } | Step::DecreeAddColumn { first, .. }) => {
                (*first, false, false, false, false)
            }
            Some(Step::DecreeAdd {
                first, bird_added, ..
            }) => (*first, *bird_added, false, false, false),
            Some(Step::DecreeResolve { offered, .. }) => (false, false, *offered, false, false),
            Some(Step::MoveOrigin { optional, .. }) => (false, false, false, *optional, false),
            Some(
                Step::BattleEffects { defender_turn, .. }
                | Step::VagabondSwiftStrike { defender_turn, .. },
            ) => (false, false, false, false, *defender_turn),
            _ => (false, false, false, false, false),
        };
        for b in [first, bird_added, offered, optional, defender_turn] {
            f.push(flag(b));
        }
        match step {
            Some(
                Step::BattleEffects { rolled, mods, .. }
                | Step::VagabondSwiftStrike { rolled, mods, .. },
            ) => {
                for &r in rolled {
                    f.push(f32::from(r) / 3.0);
                }
                f.push(flag(mods.brutal));
                f.push(f32::from(mods.sappers));
                f.push(flag(mods.attacker_armorers));
                f.push(flag(mods.defender_armorers));
                for s in mods.swift_strike {
                    f.push(flag(s));
                }
            }
            _ => f.skip(2 + BATTLE_MODS),
        }
        // i giocatori coinvolti oltre a chi decide (es. il difensore negli effetti di battaglia)
        let players = match step {
            Some(Step::BattleClearing { attacker } | Step::BattleDefender { attacker, .. }) => {
                [Some(*attacker), None]
            }
            Some(
                Step::BattleAmbush {
                    attacker, defender, ..
                }
                | Step::BattleFoil {
                    attacker, defender, ..
                }
                | Step::BattleRoll {
                    attacker, defender, ..
                }
                | Step::BattleEffects {
                    attacker, defender, ..
                }
                | Step::VagabondSwiftStrike {
                    attacker, defender, ..
                },
            ) => [Some(*attacker), Some(*defender)],
            Some(Step::RemovePieces { dealer, taker, .. }) => [Some(*dealer), Some(*taker)],
            Some(Step::StealCard { player, from, .. }) => [Some(*player), Some(*from)],
            // Vagabondo: chi si colpisce, aiuta o combatte con un Alleato (Law 9.5, 9.2.9.II, V)
            Some(
                Step::VagabondStrikePiece { player, target }
                | Step::VagabondAidCard { player, target }
                | Step::VagabondAidExhaust { player, target }
                | Step::VagabondAidTake { player, target }
                | Step::VagabondAllyCount {
                    player,
                    ally: target,
                    ..
                }
                | Step::VagabondBattleAlly {
                    player,
                    defender: target,
                    ..
                }
                | Step::VagabondInstigateDefender {
                    player,
                    attacker: target,
                },
            ) => [Some(*player), Some(*target)],
            Some(Step::VagabondEnlist { defender, arbiter }) => [Some(*defender), Some(*arbiter)],
            Some(Step::Outrage {
                player, alliance, ..
            }) => [Some(*player), Some(*alliance)],
            Some(
                Step::Lizard { player, .. }
                | Step::Riverfolk { player, .. }
                | Step::Duchy { player, .. }
                | Step::Corvid { player, .. }
                | Step::Hundreds { player, .. }
                | Step::Keepers { player, .. },
            ) => [Some(*player), info.and_then(|i| i.other)],
            _ => [None, None],
        };
        for p in players {
            f.one_hot(MAX_PLAYERS, p.map(|p| self.relative(viewer, p)));
        }
    }

    /// Seggio `p` visto da `viewer` (0 = sé stesso).
    /// Nodo della pedina, se `player` è il Vagabondo.
    fn pawn_at(&self, player: usize) -> Option<usize> {
        self.players[player].state.vagabond().and_then(|v| v.pawn)
    }

    /// Blocco `VAGABOND` di `player` (vuoto se non è il Vagabondo).
    fn encode_vagabond(&self, f: &mut Features, player: usize, viewer: usize) {
        let Some(v) = self.players[player].state.vagabond() else {
            f.skip(VAGABOND);
            return;
        };
        let n = self.players.len();
        f.one_hot(CHARACTERS.len(), v.character.map(|c| c as usize));
        for item in ITEMS {
            for state in ItemState::STATES {
                f.push(f32::from(v.items[item as usize][state.index()]) / 3.0);
            }
        }
        // relazioni con i seggi, relativi a chi osserva (Law 9.2.9)
        for rel in 0..MAX_PLAYERS {
            let other = (viewer + rel) % n;
            let slot = (rel < n && self.has_relationship(player, other)).then(|| {
                match v.relationships[other] {
                    Relationship::Hostile => 0,
                    Relationship::Track(t) => 1 + usize::from(t),
                }
            });
            f.one_hot(RELATIONSHIPS, slot);
        }
        let completed = v
            .completed
            .iter()
            .map(|&q| quests()[usize::from(q)].suit as usize);
        f.counts(SUITS, completed);
        f.one_hot(MAX_PLAYERS, v.coalition.map(|c| self.relative(viewer, c)));
    }

    fn relative(&self, viewer: usize, p: usize) -> usize {
        let n = self.players.len();
        (p + n - viewer) % n
    }

    pub(crate) fn kind_of(&self, card: CardId) -> usize {
        self.cards.cards[usize::from(card)].kind_index
    }
}

/// Scrive le caratteristiche in ordine.
pub(crate) struct Features<'a>(&'a mut [f32], usize);

impl Features<'_> {
    pub(crate) fn push(&mut self, v: f32) {
        self.0[self.1] = v;
        self.1 += 1;
    }

    pub(crate) fn flag(&mut self, on: bool) {
        self.push(f32::from(u8::from(on)));
    }

    pub(crate) fn skip(&mut self, n: usize) {
        self.1 += n;
    }

    pub(crate) fn one_hot(&mut self, n: usize, i: Option<usize>) {
        if let Some(i) = i {
            self.0[self.1 + i] = 1.0;
        }
        self.1 += n;
    }

    pub(crate) fn counts(&mut self, n: usize, values: impl Iterator<Item = usize>) {
        for v in values {
            self.0[self.1 + v] += 1.0;
        }
        self.1 += n;
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;
    use std::sync::Arc;

    use super::{CLEARING_ACTIONS, CLEARING_FEATURES};
    use crate::board::{BuildingKind, Token, TokenKind, MAX_CLEARINGS, MAX_NODES};
    use crate::cards::CardDb;
    use crate::factions::Faction;
    use crate::map::{Map, Suit};
    use crate::rng::Rng;
    use crate::state::{Action, Config, GameState, Pending, Question, Step};
    use crate::testutil::place_buildings;

    fn data(path: &str) -> String {
        let full = format!("{}/../../data/{path}", env!("CARGO_MANIFEST_DIR"));
        std::fs::read_to_string(&full).unwrap_or_else(|e| panic!("{full}: {e}"))
    }

    fn new_game(seed: u64) -> GameState {
        new_game_on("fall", seed)
    }

    fn new_game_on(name: &str, seed: u64) -> GameState {
        let map = Arc::new(Map::from_json(&data(&format!("maps/{name}.json"))).unwrap());
        let cards = Arc::new(CardDb::from_json(&data("cards/base.json")).unwrap());
        // seed dispari: anche l'Alleanza; seed 3 modulo 4: anche il Vagabondo
        let mut factions = vec![Faction::Marquise, Faction::Eyrie];
        if seed % 2 == 1 {
            factions.push(Faction::Alliance);
        }
        if seed % 4 == 3 {
            factions.push(Faction::Vagabond);
        }
        let config = Config {
            factions,
            seed,
            random_suits: false,
        };
        GameState::new(map, cards, config).unwrap()
    }

    /// Gioca a caso scegliendo dalla maschera; `check` vede ogni stato con una decisione.
    fn play(seed: u64, check: impl FnMut(&GameState)) {
        play_on("fall", seed, check);
    }

    fn play_on(name: &str, seed: u64, mut check: impl FnMut(&GameState)) {
        let mut g = new_game_on(name, seed);
        let mut pick = Rng::new(seed);
        for _ in 0..3_000 {
            match g.pending() {
                Pending::GameOver { .. } => return,
                Pending::Chance(_) => {
                    let outcome = g.sample_chance().unwrap();
                    g.resolve_chance(outcome).unwrap();
                }
                Pending::Decision { .. } => {
                    check(&g);
                    let mask = g.action_mask();
                    let legal: Vec<usize> = (0..mask.len()).filter(|&i| mask[i] == 1).collect();
                    let i = legal[pick.below(legal.len() as u64) as usize];
                    g.apply(g.decode_action(i).unwrap()).unwrap();
                }
            }
        }
    }

    #[test]
    fn every_legal_action_has_an_index_and_back() {
        for seed in 0..20 {
            play(seed, |g| {
                let legal = g.legal_actions();
                let indices: HashSet<usize> =
                    legal.iter().map(|&a| g.encode_action(a).unwrap()).collect();
                let mask = g.action_mask();
                assert_eq!(mask.len(), g.action_space_size());
                assert_eq!(mask.iter().filter(|&&m| m == 1).count(), indices.len());
                for i in indices {
                    let a = g.decode_action(i).unwrap();
                    assert_eq!(g.encode_action(a), Some(i));
                }
            });
        }
    }

    #[test]
    fn observations_have_a_fixed_shape() {
        for seed in 0..2 {
            play(seed, |g| {
                for viewer in 0..g.num_players() {
                    let o = g.observe(viewer);
                    assert_eq!(o.clearings.len(), MAX_NODES * CLEARING_FEATURES);
                    assert_eq!(o.global.len(), g.global_features());
                    assert!(o.global.iter().chain(&o.clearings).all(|v| v.is_finite()));
                }
            });
        }
    }

    /// Il passo in cima alla pila, con le carte sostituite dalla prima carta dello stesso tipo:
    /// due carte uguali sono indistinguibili anche per chi gioca.
    /// Ciò che chi decide deve poter distinguere: il passo, le azioni legali, le reazioni in
    /// attesa e i contatori del turno.
    #[derive(Debug, PartialEq)]
    struct Seen {
        step: Option<Step>,
        mask: Vec<u8>,
        stack: Vec<usize>,
        turn: crate::state::TurnState,
    }

    fn top_step(g: &GameState) -> Option<Step> {
        let mut step = *g.stack.last()?;
        let kind = |c: crate::cards::CardId| g.cards.cards[usize::from(c)].kind_index;
        if let Step::CraftPay { card, .. }
        | Step::OverworkClearing { card, .. }
        | Step::DecreeAddColumn { card, .. }
        | Step::SpendForDominance { target: card, .. } = &mut step
        {
            let k = kind(*card);
            *card = (0..g.cards.cards.len())
                .map(|i| crate::cards::CardId::try_from(i).unwrap())
                .find(|&c| kind(c) == k)
                .unwrap();
        }
        Some(step)
    }

    #[test]
    fn the_current_step_is_observable() {
        // dopo azioni diverse dalla stessa decisione, se chi decide vede la stessa cosa allora il
        // passo in cui si trova è lo stesso (es. la carta scelta prima della colonna del Decreto)
        let mut checked = 0;
        for (map, seed) in ["fall", "mountain", "lake"]
            .into_iter()
            .flat_map(|m| (0..20).map(move |s| (m, s)))
        {
            play_on(map, seed, |g| {
                let Pending::Decision { player, .. } = g.pending() else {
                    return;
                };
                let player = *player;
                let mut seen: Vec<(super::Observation, Seen)> = Vec::new();
                for a in g.legal_actions() {
                    let mut child = g.clone();
                    child.apply(a).unwrap();
                    // il caso con un esito fisso (stesso generatore in ogni figlio), per
                    // controllare anche i passi dopo i dadi (es. gli effetti di battaglia)
                    for _ in 0..10 {
                        if !matches!(child.pending(), Pending::Chance(_)) {
                            break;
                        }
                        let outcome = child.sample_chance().unwrap();
                        child.resolve_chance(outcome).unwrap();
                    }
                    if !matches!(child.pending(), Pending::Decision { player: p, .. } if *p == player)
                    {
                        continue;
                    }
                    let obs = child.observe(player);
                    let now = Seen {
                        step: top_step(&child),
                        mask: child.action_mask(),
                        stack: child.stack.iter().map(|s| s.kind().0).collect(),
                        turn: child.turn_state,
                    };
                    for (o, s) in &seen {
                        if *o == obs {
                            assert_eq!(*s, now, "stessa osservazione, stati diversi");
                            checked += 1;
                        }
                    }
                    seen.push((obs, now));
                }
            });
        }
        assert!(checked > 0);
    }

    #[test]
    fn map_pieces_and_closed_paths_are_observed() {
        let mut g = new_game_on("mountain", 0);
        let row = |o: &super::Observation, c: usize| {
            o.clearings[c * CLEARING_FEATURES..(c + 1) * CLEARING_FEATURES].to_vec()
        };
        let before = g.observe(0);
        // Law M.4.4: la Torre (radura 3) è visibile; Law M.4.3: aprire un sentiero cambia le radure
        assert_ne!(row(&before, 3), row(&new_game_on("fall", 0).observe(0), 3));
        std::sync::Arc::make_mut(&mut g.map).open_path(0); // [1, 2]
        let after = g.observe(0);
        assert_ne!(row(&before, 1), row(&after, 1));
        assert_ne!(row(&before, 2), row(&after, 2));
        assert_eq!(row(&before, 3), row(&after, 3));
        // Law M.3.5: il Traghetto si sposta e il suo uso nel turno è visibile
        let mut g = new_game_on("lake", 0);
        let before = g.observe(0);
        std::sync::Arc::make_mut(&mut g.map).ferry = Some(5);
        g.turn_state.ferry_used = true;
        let after = g.observe(0);
        assert_ne!(row(&before, 11), row(&after, 11));
        assert_ne!(row(&before, 5), row(&after, 5));
        assert_ne!(before.global, after.global);
    }

    #[test]
    fn forests_are_graph_nodes_after_the_clearings() {
        // Law 2.4: le foreste (Montagna 10, Autunno 7) sono nodi dopo le 12 radure, con un
        // canale di adiacenza proprio (2.4.1) e una loro azione
        let g = new_game_on("mountain", 0);
        let o = g.observe(0);
        assert_eq!(o.clearings.len(), MAX_NODES * CLEARING_FEATURES);
        let forest = |o: &super::Observation, v: usize| {
            o.clearings[v * CLEARING_FEATURES + super::NODE_FOREST]
        };
        assert_eq!(forest(&o, 0), 0.0);
        assert_eq!(forest(&o, MAX_CLEARINGS), 1.0);
        assert_eq!(forest(&o, MAX_NODES - 1), 1.0);
        let fall = new_game_on("fall", 0).observe(0);
        assert_eq!(forest(&fall, MAX_CLEARINGS + 6), 1.0);
        assert_eq!(forest(&fall, MAX_CLEARINGS + 7), 0.0);
        let names = g.action_names();
        assert_eq!(names[CLEARING_ACTIONS + MAX_CLEARINGS - 1], "clearing:11");
        assert_eq!(names[CLEARING_ACTIONS + MAX_CLEARINGS], "forest:0");

        let a = g.node_adjacency();
        assert_eq!(a.len(), super::EDGE_CHANNELS * MAX_NODES * MAX_NODES);
        let at = |channel: usize, u: usize, v: usize| a[(channel * MAX_NODES + u) * MAX_NODES + v];
        let paths: usize = g.map().adjacent.iter().map(Vec::len).sum();
        let channel0: f32 = a[..MAX_NODES * MAX_NODES].iter().sum();
        assert_eq!(channel0 as usize, paths);
        for (c, near) in g.map().adjacent.iter().enumerate() {
            for &d in near {
                assert_eq!(at(0, c, d), 1.0);
            }
        }
        for (i, f) in g.map().forests.iter().enumerate() {
            let v = MAX_CLEARINGS + i;
            for &c in &f.clearings {
                assert_eq!((at(1, v, c), at(1, c, v)), (1.0, 1.0));
                assert_eq!(at(0, v, c), 0.0);
            }
            for &other in &f.adjacent {
                assert_eq!(at(1, v, MAX_CLEARINGS + other), 1.0);
            }
        }
    }

    #[test]
    fn node_adjacency_four_channels_mountain_lake_and_fall() {
        let at = |a: &[f32], ch: usize, u: usize, v: usize| a[(ch * MAX_NODES + u) * MAX_NODES + v];
        let ch_sum = |a: &[f32], ch: usize| -> f32 {
            a[ch * MAX_NODES * MAX_NODES..(ch + 1) * MAX_NODES * MAX_NODES]
                .iter()
                .sum()
        };

        // Montagna: sentieri chiusi sul canale 2 (Law M.4.2), spostati sul canale 0 all'apertura (Law M.4.3)
        let mut mountain = new_game_on("mountain", 0);
        let closed_before = mountain.map().closed_paths.clone();
        assert!(!closed_before.is_empty());
        let a_before = mountain.node_adjacency();
        assert_eq!(a_before.len(), super::EDGE_CHANNELS * MAX_NODES * MAX_NODES);
        assert_eq!(ch_sum(&a_before, 2) as usize, 2 * closed_before.len());
        assert_eq!(ch_sum(&a_before, 3), 0.0);
        let [u, v] = closed_before[0];
        assert_eq!((at(&a_before, 0, u, v), at(&a_before, 0, v, u)), (0.0, 0.0));
        assert_eq!((at(&a_before, 2, u, v), at(&a_before, 2, v, u)), (1.0, 1.0));

        std::sync::Arc::make_mut(&mut mountain.map).open_path(0);
        let a_after = mountain.node_adjacency();
        assert_eq!((at(&a_after, 0, u, v), at(&a_after, 0, v, u)), (1.0, 1.0));
        assert_eq!((at(&a_after, 2, u, v), at(&a_after, 2, v, u)), (0.0, 0.0));
        assert_eq!(ch_sum(&a_after, 2) as usize, 2 * (closed_before.len() - 1));

        // Lago: canale 3 è la cricca 4-5-8-11 del lago con Traghetto (Law M.3.2 / M.3.5)
        let lake = new_game_on("lake", 0);
        let a_lake = lake.node_adjacency();
        assert_eq!(ch_sum(&a_lake, 2), 0.0);
        assert_eq!(ch_sum(&a_lake, 3) as usize, 12); // 6 archi non orientati della cricca {4,5,8,11}
        let coastal = [4usize, 5, 8, 11];
        for &x in &coastal {
            for &y in &coastal {
                let expected = if x == y { 0.0 } else { 1.0 };
                assert_eq!(at(&a_lake, 3, x, y), expected);
            }
        }

        // Autunno e Inverno: nessun sentiero chiuso né Traghetto -> canali 2 e 3 a zero
        for map_name in ["fall", "winter"] {
            let g = new_game_on(map_name, 0);
            let a = g.node_adjacency();
            assert_eq!(ch_sum(&a, 2), 0.0);
            assert_eq!(ch_sum(&a, 3), 0.0);
        }
    }

    #[test]
    fn every_action_index_has_the_name_of_its_action() {
        let g = new_game(0);
        let names = g.action_names();
        assert_eq!(names.len(), g.action_space_size());
        assert_eq!(names.iter().collect::<HashSet<_>>().len(), names.len());
        assert_eq!(names[0], "pass");
        let mut checked = 0;
        for seed in 0..5 {
            play(seed, |g| {
                let Pending::Decision { question, .. } = g.pending() else {
                    return;
                };
                for a in g.legal_actions() {
                    let expected = match (a, question) {
                        (Action::Button(i), Question::Buttons(b)) => format!("button:{:?}", b[i]),
                        (Action::Clearing(c), _) if c >= MAX_CLEARINGS => {
                            format!("forest:{}", c - MAX_CLEARINGS)
                        }
                        (Action::Clearing(c), _) => format!("clearing:{c}"),
                        (Action::Card(c), _) => {
                            format!("card:{}", g.cards.cards[usize::from(c)].kind)
                        }
                        (Action::Number(n), _) => format!("number:{n}"),
                        (Action::Suit(s), _) => format!("suit:{s:?}"),
                        (Action::Leader(l), _) => format!("leader:{l:?}"),
                        (Action::Column(c), _) => format!("column:{c:?}"),
                        _ => continue,
                    };
                    assert_eq!(names[g.encode_action(a).unwrap()], expected);
                    checked += 1;
                }
            });
        }
        assert!(checked > 1000);
    }

    #[test]
    fn every_clearing_feature_has_the_name_of_what_it_encodes() {
        let names = super::clearing_feature_names();
        assert_eq!(names.len(), CLEARING_FEATURES);
        assert_eq!(names.iter().collect::<HashSet<_>>().len(), names.len());
        let index = |name: &str| names.iter().position(|n| n == name).unwrap();
        // seed dispari: Marquise, Eyrie e Alleanza
        let g = new_game(1);
        let row = |o: &super::Observation| {
            o.clearings[4 * CLEARING_FEATURES..5 * CLEARING_FEATURES].to_vec()
        };
        let changed = |h: &GameState| -> Vec<usize> {
            let (a, b) = (row(&g.observe(0)), row(&h.observe(0)));
            (0..CLEARING_FEATURES).filter(|&i| a[i] != b[i]).collect()
        };
        let mut h = g.clone();
        h.board[4].warriors[1] += 1;
        assert!(changed(&h).contains(&index("p1:warriors")));
        let mut h = g.clone();
        h.board[4].tokens.push(Token {
            owner: 2,
            kind: TokenKind::Sympathy,
        });
        assert_eq!(
            changed(&h),
            vec![index("p2:token:Sympathy"), index("p2:tokens")]
        );
        let mut h = g.clone();
        h.board[4].scorched = true;
        assert_eq!(changed(&h), vec![index("scorched")]);
        let mut h = g.clone();
        place_buildings(&mut h, 4, 2, BuildingKind::Base(Suit::Mouse), 1);
        assert!(changed(&h).contains(&index("p2:building:Base(Mouse)")));
    }

    #[test]
    fn every_global_feature_has_the_name_of_what_it_encodes() {
        // seed 3: Marquise, Eyrie, Alleanza e Vagabondo
        let g = new_game(3);
        let names = g.global_feature_names();
        assert_eq!(names.len(), g.global_features());
        assert_eq!(names.iter().collect::<HashSet<_>>().len(), names.len());
        for (i, f) in super::FACTION_KINDS.iter().enumerate() {
            assert_eq!(*f as usize, i);
        }
        let changed = |change: &dyn Fn(&mut GameState)| -> Vec<&str> {
            let mut h = g.clone();
            change(&mut h);
            let (a, b) = (g.observe(0).global, h.observe(0).global);
            (0..a.len())
                .filter(|&i| a[i] != b[i])
                .map(|i| names[i].as_str())
                .collect()
        };
        assert_eq!(changed(&|h| h.players[2].vp += 3), ["p2:vp"]);
        assert_eq!(
            changed(&|h| h.players[1].items.push(crate::cards::Item::Sword)),
            ["p1:item:Sword"]
        );
        assert_eq!(
            changed(&|h| h.alliance_mut(2).officers += 1),
            ["p2:officers"]
        );
        assert_eq!(
            changed(&|h| {
                h.vagabond_mut(3).relationships[1] =
                    crate::factions::vagabond::Relationship::Hostile;
            }),
            ["p3:relationship:1:hostile", "p3:relationship:1:track:0"]
        );
        assert_eq!(changed(&|h| h.item_supply[0] -= 1), ["supply:Boot"]);
        assert_eq!(changed(&|h| h.turn_state.improvised = true), ["improvised"]);
        assert_eq!(changed(&|h| h.turn_state.ally_hits = 1), ["ally_hits"]);
        let anvil = crate::testutil::card(&g, "fox_anvil");
        assert_eq!(changed(&|h| h.discard.push(anvil)), ["discard:fox_anvil"]);
        // l'ultimo blocco: i giocatori del passo corrente
        assert_eq!(
            changed(&|h| {
                h.stack.push(Step::RemovePieces {
                    dealer: 1,
                    taker: 3,
                    clearing: 0,
                    left: 2,
                });
            })
            .into_iter()
            .filter(|n| n.starts_with("step_"))
            .filter(|n| !n.starts_with("step_below"))
            .collect::<Vec<_>>(),
            ["step_left", "step_player:0:1", "step_player:1:3"]
        );
    }

    #[test]
    fn turn_counters_and_pending_reactions_are_observed() {
        // Law 6.5.3: Reclutamento una volta per turno; Ospedali da campo (6.2.3) ancora da risolvere
        let g = new_game(0);
        let mut h = g.clone();
        h.turn_state.recruited = true;
        assert_ne!(g.observe(0), h.observe(0));
        let mut h = g.clone();
        let top = h.stack.len() - 1;
        h.stack.insert(
            top,
            Step::FieldHospital {
                player: 0,
                clearing: 0,
                warriors: 1,
            },
        );
        assert_ne!(g.observe(0), h.observe(0));
    }

    #[test]
    fn the_suit_of_an_activated_dominance_is_observed() {
        // Law 3.3.1: la carta attivata è pubblica e il seme decide la condizione di vittoria
        let g = new_game(0);
        let with = |kind: &str| {
            let mut h = g.clone();
            h.players[1].dominance = Some(crate::testutil::card(&h, kind));
            h
        };
        let (fox, mouse) = (with("fox_dominance"), with("mouse_dominance"));
        assert_ne!(fox.observe(0), mouse.observe(0));
        assert_ne!(fox.observe(0), g.observe(0));
    }

    #[test]
    fn hidden_information_is_not_observed() {
        // mani degli altri e ordine del mazzo: stessa osservazione
        let mut found = None;
        play(3, |g| {
            if found.is_none() && !g.players[1].hand.is_empty() {
                found = Some(g.clone());
            }
        });
        let g = found.unwrap();
        let mut h = g.clone();
        // una carta di un altro tipo dal mazzo nella mano del giocatore 1
        let kind = |c: crate::cards::CardId| g.cards.cards[usize::from(c)].kind_index;
        let d = (0..h.deck.len())
            .find(|&d| kind(h.deck[d]) != kind(h.players[1].hand[0]))
            .unwrap();
        std::mem::swap(&mut h.players[1].hand[0], &mut h.deck[d]);
        h.deck.reverse();
        assert_eq!(g.observe(0), h.observe(0));
        assert_ne!(g.observe(1), h.observe(1));
    }
}
