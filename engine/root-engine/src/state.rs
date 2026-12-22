//! Stato della partita come macchina a stati esplicita (PLAN.md §3, §3.1).
//!
//! `stack` contiene i passi ancora da eseguire (la cima è l'ultimo elemento). `advance` esegue
//! i passi automatici finché un passo ha bisogno di un input: una decisione di un giocatore
//! (`Pending::Decision`) o un evento casuale (`Pending::Chance`). Quel passo resta in cima alla
//! pila e viene completato da `apply` o `resolve_chance`.

use serde::Serialize;

use std::sync::Arc;

use crate::board::{BuildingKind, ClearingState, Piece, MAX_CLEARINGS, MAX_FORESTS, MAX_PLAYERS};
use crate::cards::{CardDb, CardId, Item, ITEM_SUPPLY};
use crate::factions::corvid::CorvidStep;
use crate::factions::duchy::DuchyStep;
use crate::factions::eyrie::DECREE_COLUMNS;
use crate::factions::eyrie::{DecreeAction, DecreeCard, Leader};
use crate::factions::hundreds::{HundredsStep, MOB_DIE};
use crate::factions::keepers::KeepersStep;
use crate::factions::lizard::LizardStep;
use crate::factions::riverfolk::RiverfolkStep;
use crate::factions::vagabond::{self, Character, ItemState, QuestId};
use crate::factions::{alliance, marquise, riverfolk};
use crate::factions::{Faction, FactionState};
use crate::map::{Map, Suit};
use crate::rng::Rng;
use crate::rules::effects::BattleMods;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Config {
    /// Una fazione per seggio, in ordine di turno. Law 5.1.1: da 2 a 5 giocatori (base).
    pub factions: Vec<Faction>,
    pub seed: u64,
    /// Law A.1: semi delle radure dai 12 segnalini mescolati, coprendo quelli stampati. Sempre
    /// così sulle mappe senza semi stampati (Inverno).
    pub random_suits: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EngineError {
    InvalidConfig,
    NoPendingDecision,
    NoPendingChance,
    IllegalAction,
    InvalidOutcome,
}

/// Cosa aspetta il motore.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub enum Pending {
    Decision {
        player: usize,
        question: Question,
    },
    Chance(Chance),
    /// Partita finita (Law 3.1, 3.3.1).
    GameOver {
        /// Chi vince e, dopo, il Vagabondo in coalizione con lui (Law 9.2.8).
        winners: Vec<usize>,
    },
}

/// Domanda a un giocatore (micro-decisione, PLAN.md §3.1).
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub enum Question {
    Buttons(Vec<Button>),
    /// Scegli una radura tra queste (indici, in ordine crescente).
    Clearing(Vec<usize>),
    /// Come `Clearing`, ma si può anche passare.
    OptionalClearing(Vec<usize>),
    /// Scegli un numero tra min e max compresi.
    Number {
        min: u32,
        max: u32,
    },
    /// Scegli un giocatore tra questi.
    Player(Vec<usize>),
    /// Scegli un leader dell'Eyrie (Law 7.3.3, 7.7.3).
    Leader(Vec<Leader>),
    /// Scegli una colonna del Decreto (Law 7.4.2).
    Column(Vec<DecreeAction>),
    /// Scegli il seme della prossima carta del Decreto da risolvere (Law 7.5.2).
    Suit(Vec<Suit>),
    /// Scegli il tipo del prossimo pezzo da togliere.
    Piece(Vec<Piece>),
    /// Come `Piece`, ma si può anche passare.
    OptionalPiece(Vec<Piece>),
    /// Scegli una carta dalla mano tra queste; se `optional`, si può anche passare.
    Card {
        cards: Vec<CardId>,
        optional: bool,
    },
    /// Scegli il personaggio del Vagabondo (Law 9.3.1).
    Character(Vec<Character>),
    /// Scegli un oggetto del Vagabondo, per tipo e stato.
    Item(Vec<(Item, ItemState)>),
    /// Come `Item`, ma si può anche passare.
    OptionalItem(Vec<(Item, ItemState)>),
    /// Come `Player`, ma si può anche passare.
    OptionalPlayer(Vec<usize>),
    /// Scegli una missione scoperta (Law 9.5.5).
    Quest(Vec<QuestId>),
}

impl Question {
    /// Le risposte possibili, nell'ordine delle opzioni.
    pub(crate) fn answers(&self) -> Vec<Action> {
        fn all<T: Copy>(options: &[T], action: fn(T) -> Action) -> Vec<Action> {
            options.iter().copied().map(action).collect()
        }
        fn or_pass(mut actions: Vec<Action>) -> Vec<Action> {
            actions.push(Action::Pass);
            actions
        }
        let item = |(item, state)| Action::Item(item, state);
        match self {
            Question::Buttons(b) => (0..b.len()).map(Action::Button).collect(),
            Question::Clearing(c) => all(c, Action::Clearing),
            Question::OptionalClearing(c) => or_pass(all(c, Action::Clearing)),
            Question::Number { min, max } => (*min..=*max).map(Action::Number).collect(),
            Question::Player(p) => all(p, Action::Player),
            Question::OptionalPlayer(p) => or_pass(all(p, Action::Player)),
            Question::Leader(l) => all(l, Action::Leader),
            Question::Column(c) => all(c, Action::Column),
            Question::Suit(s) => all(s, Action::Suit),
            Question::Piece(p) => all(p, Action::Piece),
            Question::OptionalPiece(p) => or_pass(all(p, Action::Piece)),
            Question::Card { cards, optional } => {
                let actions = all(cards, Action::Card);
                if *optional {
                    or_pass(actions)
                } else {
                    actions
                }
            }
            Question::Character(c) => all(c, Action::Character),
            Question::Item(items) => all(items, item),
            Question::OptionalItem(items) => or_pass(all(items, item)),
            Question::Quest(q) => all(q, Action::Quest),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum Button {
    EndDaylight,
    /// Law 7.5.2: l'Eyrie chiude il crafting e risolve il Decreto (poi il Giorno finisce).
    ResolveDecree,
    /// Esattore: una volta nel Giorno, togli un tuo guerriero per pescare una carta.
    TaxCollector,
    /// Fine delle abilità dell'Alba.
    EndBirdsong,
    /// Pretesa reale: scartala per un punto per radura governata.
    RoyalClaim,
    /// Imboscata ai viandanti: prendi una carta a caso da un altro giocatore, che segna un punto.
    StandAndDeliver,
    /// Law 3.3.1: attiva una carta Dominio dalla mano.
    ActivateDominance,
    /// Law 3.3.4: prendi una carta Dominio disponibile spendendo una carta del suo seme.
    TakeDominance,
    /// Law 4.1: fabbrica carte (Marquise: prima delle azioni, Law 6.5).
    Craft,
    /// Law 6.5.1
    Battle,
    /// Law 6.5.2: fino a due movimenti.
    March,
    /// Law 6.5.3
    Recruit,
    /// Law 6.5.4
    Build,
    /// Law 6.5.5: Straordinari.
    Overwork,
    /// Law 6.5: spendi un uccello per un'azione in più.
    SpendBird,
    /// Law M.4.3: spendi una carta per togliere un sentiero chiuso (+1 punto).
    OpenPath,
    /// Decifratori: una volta nel Giorno guarda la mano di un altro giocatore.
    Codebreakers,
    /// Law 8.5.2: Mobilitazione.
    Mobilize,
    /// Law 8.5.3: Addestramento.
    Train,
    /// Law 8.6.1: fine delle Operazioni Militari.
    EndOperations,
    /// Law 8.6.1.I: un movimento.
    Move,
    /// Law 8.6.1.IV: Organizzare.
    Organize,
    /// Law 9.5.3: Esplorazione del Vagabondo.
    Explore,
    /// Law 9.5.7: Riparazione del Vagabondo.
    Repair,
    /// Law 9.5.6: Colpo del Vagabondo.
    Strike,
    /// Law 9.5.4: Aiuto del Vagabondo.
    Aid,
    /// Law 9.5.5: Missione del Vagabondo...
    Quest,
    /// ...con un punto per missione completata del seme...
    QuestScore,
    /// ...o due carte.
    QuestDraw,
    /// Law 9.5.9: azione speciale del personaggio del Vagabondo.
    Special,
    /// Law 10.4.3.I: Crociata delle Lucertole, una battaglia...
    Crusade,
    /// ...o un movimento e poi, se si vuole, una battaglia.
    CrusadeMove,
    /// Law 10.4.3.II: Conversione di un guerriero.
    Convert,
    /// Law 10.4.3.III: Santificazione di un edificio.
    Sanctify,
    /// Law 10.5.3: rituale dei punti.
    Score,
    /// Law 10.5.4: Sacrificio.
    Sacrifice,
    /// Law 11.2.6–11.2.7: basta servizi della Compagnia, o quale comprare.
    EndServices,
    BuyCard,
    BuyRiverboats,
    BuyMercenaries,
    /// Law 11.5.4: pesca una carta.
    DrawCard,
    /// Law 11.5.6: stazione commerciale con presidio.
    TradePost,
    /// Law 11.5.3.I: Esportazione invece del beneficio della carta.
    Export,
    /// Law M.3.5, 11.2.2: attraversare il lago col Traghetto o a nuoto.
    TakeFerry,
    Swim,
    /// Law 12.5.1.V: scava un tunnel.
    Dig,
    /// Law 12.5.3: convinci un ministro.
    Sway,
    /// Law 12.5.2: i ministri del Ducato, per farli agire, copiarli, convincerli o perderli.
    Foremole,
    Captain,
    Marshal,
    Brigadier,
    Banker,
    Mayor,
    DuchessOfMud,
    BaronOfDirt,
    EarlOfStone,
    /// Law 13.5.2, 13.5.4: complotto da piazzare, scambio di due complotti.
    Plot,
    Trick,
    /// Law 13.2.4: un nemico dei Corvi prova a indovinare un complotto coperto.
    Expose,
    /// Law 14.5.3: fai avanzare il Signore della Guerra.
    Advance,
    /// Law 14.2.3: l'oggetto fabbricato va nel Tesoro, o si toglie per i punti.
    Hoard,
    Scrap,
    /// Law 14.2.5: dichiara il Saccheggio.
    Loot,
    /// Il Signore della Guerra è fra i guerrieri mossi, o fra quelli tolti.
    Warlord,
    /// Law 14.7.3: tira il dado della folla.
    RollMob,
    /// No a una proposta di fazione.
    Decline,
    /// Law 14.7: gli umori delle Centurie.
    Bitter,
    Grandiose,
    Jubilant,
    Lavish,
    Relentless,
    Rowdy,
    Stubborn,
    Wrathful,
    /// Law 15.5.2: le azioni del Seguito dei Custodi (col primo movimento, `Move`). Quando si
    /// sceglie una colonna: `Move`, `Delve`, `Recover`.
    Delve,
    LateMove,
    Recover,
    /// Law 15.6.2: aggiungi carte al Seguito, o spostane una.
    Gather,
    Shift,
}

impl Button {
    /// Tutti i tipi di bottone, nell'ordine delle varianti (= indice nello spazio delle azioni).
    pub const ALL: [Button; 79] = [
        Button::EndDaylight,
        Button::ResolveDecree,
        Button::TaxCollector,
        Button::EndBirdsong,
        Button::RoyalClaim,
        Button::StandAndDeliver,
        Button::ActivateDominance,
        Button::TakeDominance,
        Button::Craft,
        Button::Battle,
        Button::March,
        Button::Recruit,
        Button::Build,
        Button::Overwork,
        Button::SpendBird,
        Button::OpenPath,
        Button::Codebreakers,
        Button::Mobilize,
        Button::Train,
        Button::EndOperations,
        Button::Move,
        Button::Organize,
        Button::Explore,
        Button::Repair,
        Button::Strike,
        Button::Aid,
        Button::Quest,
        Button::QuestScore,
        Button::QuestDraw,
        Button::Special,
        Button::Crusade,
        Button::CrusadeMove,
        Button::Convert,
        Button::Sanctify,
        Button::Score,
        Button::Sacrifice,
        Button::EndServices,
        Button::BuyCard,
        Button::BuyRiverboats,
        Button::BuyMercenaries,
        Button::DrawCard,
        Button::TradePost,
        Button::Export,
        Button::TakeFerry,
        Button::Swim,
        Button::Dig,
        Button::Sway,
        Button::Foremole,
        Button::Captain,
        Button::Marshal,
        Button::Brigadier,
        Button::Banker,
        Button::Mayor,
        Button::DuchessOfMud,
        Button::BaronOfDirt,
        Button::EarlOfStone,
        Button::Plot,
        Button::Trick,
        Button::Expose,
        Button::Advance,
        Button::Hoard,
        Button::Scrap,
        Button::Loot,
        Button::Warlord,
        Button::RollMob,
        Button::Decline,
        Button::Bitter,
        Button::Grandiose,
        Button::Jubilant,
        Button::Lavish,
        Button::Relentless,
        Button::Rowdy,
        Button::Stubborn,
        Button::Wrathful,
        Button::Delve,
        Button::LateMove,
        Button::Recover,
        Button::Gather,
        Button::Shift,
    ];
    pub const COUNT: usize = Button::ALL.len();
    /// Bottoni delle fazioni base: nello spazio delle azioni gli altri vanno in coda, dopo le
    /// carte (`encoding.rs`).
    pub const BASE_COUNT: usize = 30;
}

/// Risposta alla domanda in attesa.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    /// Indice del bottone scelto.
    Button(usize),
    /// Radura scelta.
    Clearing(usize),
    Number(u32),
    Player(usize),
    Leader(Leader),
    Column(DecreeAction),
    Suit(Suit),
    Piece(Piece),
    Card(CardId),
    Character(Character),
    Item(Item, ItemState),
    Quest(QuestId),
    /// Rinuncia a una scelta facoltativa.
    Pass,
}

/// Evento casuale (PLAN.md §3): l'esito si estrae col RNG o si inietta da un log dell'oracolo.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub enum Chance {
    Shuffle {
        cards: usize,
    },
    /// Law 4.3.3: i due dadi di battaglia (facce 0-3).
    BattleDice,
    /// Una carta a caso dalla mano di un giocatore (`cards` carte), es. Imboscata ai viandanti.
    RandomCard {
        cards: usize,
    },
    /// Law A.1: i segnalini seme mescolati, uno per radura (`ChanceOutcome::Permutation`:
    /// la radura i riceve il segnalino perm[i] di `SUIT_MARKERS`).
    SuitMarkers {
        clearings: usize,
    },
    /// Law 9.3.3: il mazzo delle missioni mescolato (`ChanceOutcome::Permutation`: posizione i ←
    /// missione perm[i]).
    Quests {
        cards: usize,
    },
    /// Law 9.3.4: gli oggetti "R" sotto le rovine, uno per rovina; con due Vagabondi due serie,
    /// due per rovina (9.7.1). `ChanceOutcome::Permutation`: l'oggetto j, in ordine di radura,
    /// è `vagabond::RUIN_ITEMS[perm[j] % 4]`.
    RuinItems {
        items: usize,
    },
    /// Law 9.7.1: quale dei due Vagabondi prepara per primo (`ChanceOutcome::Index`: 0 = quello
    /// col seggio più basso).
    FirstVagabond,
    /// Law 14.4.1: il dado della folla (`ChanceOutcome::Index`: volpe, coniglio, topo).
    MobDie,
    /// Law 15.3.1: le reliquie mescolate, quattro per tipo (`ChanceOutcome::Permutation`: la
    /// foresta i riceve la reliquia perm[i]; le altre aspettano `RelicForests`).
    Relics {
        relics: usize,
    },
    /// Law 15.3.4: le foreste lontane mescolate (`ChanceOutcome::Permutation`): ricevono le
    /// reliquie rimaste un giro dopo l'altro.
    RelicForests {
        forests: usize,
    },
    /// Law 15.5.2.IIa: il valore di una reliquia coperta (`ChanceOutcome::Index`), fra quelli non
    /// ancora visti del suo tipo, in ordine crescente.
    RelicValue {
        relics: usize,
    },
}

/// I 12 segnalini seme: 4 volpi, 4 conigli, 4 topi.
pub const SUIT_MARKERS: [Suit; 12] = [
    Suit::Fox,
    Suit::Fox,
    Suit::Fox,
    Suit::Fox,
    Suit::Rabbit,
    Suit::Rabbit,
    Suit::Rabbit,
    Suit::Rabbit,
    Suit::Mouse,
    Suit::Mouse,
    Suit::Mouse,
    Suit::Mouse,
];

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ChanceOutcome {
    /// Nuovo mazzo: posizione i ← carta che era in posizione perm[i].
    Permutation(Vec<usize>),
    Dice([u8; 2]),
    /// Posizione nella mano della carta presa a caso.
    Index(usize),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum Step {
    // Law 4.2: un movimento = radura di partenza, radura di arrivo, numero di guerrieri.
    // `optional`: il giocatore può rinunciare (es. il secondo movimento della Marcia).
    MoveOrigin {
        player: usize,
        optional: bool,
    },
    MoveDestination {
        player: usize,
        from: usize,
    },
    MoveCount {
        player: usize,
        from: usize,
        to: usize,
    },
    // Law 4.3: radura → difensore → imboscata → sventa → dadi.
    // La avviano le azioni di fazione (T3.3+); fino ad allora solo i test.
    #[cfg_attr(not(test), allow(dead_code))]
    BattleClearing {
        attacker: usize,
    },
    BattleDefender {
        attacker: usize,
        clearing: usize,
    },
    BattleAmbush {
        attacker: usize,
        defender: usize,
        clearing: usize,
    },
    BattleFoil {
        attacker: usize,
        defender: usize,
        clearing: usize,
    },
    BattleRoll {
        attacker: usize,
        defender: usize,
        clearing: usize,
    },
    /// Law 4.3.4: effetti dopo il tiro, prima l'attaccante poi il difensore.
    BattleEffects {
        attacker: usize,
        defender: usize,
        clearing: usize,
        rolled: [u8; 2],
        defender_turn: bool,
        mods: BattleMods,
    },
    /// Law 4.3.6: `taker` toglie ancora `left` edifici o segnalini, a sua scelta.
    RemovePieces {
        dealer: usize,
        taker: usize,
        clearing: usize,
        left: u8,
    },
    // Law 4.1: fabbrica carte finché il giocatore non passa. Lo avviano le fazioni (T3.3+).
    #[cfg_attr(not(test), allow(dead_code))]
    Craft {
        player: usize,
        /// La prima carta dopo il bottone non si può rifiutare: il bottone c'è solo se si può
        /// fabbricare, e rifiutare riporterebbe al menu senza cambiare nulla (un ciclo infinito
        /// per l'agente).
        first: bool,
    },
    /// Law 4.1.1: restano `left` icone del costo di `card` da pagare, prima i semi precisi poi
    /// quelli di seme qualsiasi, un pezzo per domanda.
    CraftPay {
        player: usize,
        card: CardId,
        left: u8,
    },
    /// Pesca `n` carte una alla volta (Law 2.1: a mazzo vuoto si rimescolano gli scarti).
    Draw {
        player: usize,
        n: u8,
    },
    /// Law 6.6 (e la Sera di ogni fazione): scarta a scelta finché la mano supera cinque carte.
    DiscardDown {
        player: usize,
    },
    ActivateDominance {
        player: usize,
    },
    TakeDominance {
        player: usize,
    },
    SpendForDominance {
        player: usize,
        target: CardId,
    },
    /// Law 6.3.2: dove mettere il Mastio.
    MarquiseKeep {
        player: usize,
    },
    /// Law 6.3.4: dove mettere l'edificio iniziale `marquise::STARTING_BUILDINGS[index]`.
    MarquiseStartingBuilding {
        player: usize,
        keep: usize,
        index: u8,
    },
    /// Piazza un pezzo per segheria (legno, Law 6.4) o per reclutatore (guerriero, Law 6.5.3).
    /// Se la riserva non basta per tutti, `left` pezzi dove sceglie il giocatore.
    MarquisePlace {
        player: usize,
        what: marquise::Placement,
        left: u8,
        placed: [u8; MAX_CLEARINGS],
    },
    /// Law 6.5: spendi un uccello per un'azione in più.
    SpendBird {
        player: usize,
    },
    /// Law 6.2.3: Ospedali da campo, facoltativi, per `warriors` guerrieri tolti da `clearing`.
    FieldHospital {
        player: usize,
        clearing: usize,
        warriors: u8,
    },
    /// Law 6.5.4: radura, poi tipo di edificio, poi (se conta) da dove togliere il legno.
    MarquiseBuildClearing {
        player: usize,
    },
    MarquiseBuildKind {
        player: usize,
        clearing: usize,
    },
    MarquisePayWood {
        player: usize,
        clearing: usize,
        left: u8,
    },
    /// Law 6.5.5: carta da spendere, poi radura con segheria del suo seme.
    OverworkCard {
        player: usize,
    },
    OverworkClearing {
        player: usize,
        card: CardId,
    },
    /// Law A.1: semi casuali, prima di tutto il resto del setup.
    SuitMarkers,
    ShuffleDeck,
    DealStartingHands,
    /// Law 7.3.2: angolo iniziale dell'Eyrie (si chiede solo se c'è scelta, come nel gioco).
    EyrieCorner {
        player: usize,
    },
    /// Law 7.3.3: scelta del leader.
    EyrieLeader {
        player: usize,
    },
    /// Law 7.4.2: carta da aggiungere al Decreto (la prima obbligatoria, la seconda no;
    /// al massimo un uccello).
    DecreeAdd {
        player: usize,
        first: bool,
        bird_added: bool,
    },
    DecreeAddColumn {
        player: usize,
        card: CardId,
        first: bool,
    },
    /// Law 7.5.2: risoluzione di una colonna del Decreto; `used` conta le carte già risolte
    /// per seme (indice = `Suit as usize`).
    DecreeResolve {
        player: usize,
        column: DecreeAction,
        used: [u8; 4],
        /// Già offerte le abilità del Giorno prima della prossima carta (come nel gioco).
        offered: bool,
    },
    /// Esattore: radura da cui togliere il proprio guerriero.
    TaxCollector {
        player: usize,
    },
    /// Law M.4.3: una radura del sentiero chiuso da togliere...
    OpenPathFrom {
        player: usize,
    },
    /// ...l'altra radura...
    OpenPathTo {
        player: usize,
        from: usize,
    },
    /// ...e la carta da spendere.
    OpenPathCard {
        player: usize,
        from: usize,
        to: usize,
    },
    /// Decifratori: giocatore di cui guardare la mano.
    Codebreakers {
        player: usize,
    },
    /// Law 9.3.1: personaggio del Vagabondo.
    /// Law 9.7.1: estrazione di chi dei due Vagabondi prepara per primo.
    VagabondOrder {
        first: usize,
        second: usize,
    },
    VagabondCharacter {
        player: usize,
    },
    /// Law 9.3.2: foresta di partenza della pedina.
    VagabondForest {
        player: usize,
    },
    /// Law 9.3.3: mescola le missioni (evento casuale).
    ShuffleQuests,
    /// Law 9.3.4: oggetti sotto le rovine (evento casuale).
    RuinItems,
    /// Law 9.4.1: oggetti ancora da scoprire nel Refresh.
    /// `from`: posizione dell'ultimo oggetto scelto (`vagabond::slot_index`).
    VagabondRefresh {
        player: usize,
        left: u8,
        from: usize,
    },
    /// Law 9.4.2: lo Slip, facoltativo.
    VagabondSlip {
        player: usize,
    },
    /// Law 9.6.4: oggetti oltre il limite da togliere.
    VagabondCapacity {
        player: usize,
    },
    /// Law 9.5.1: radura di arrivo.
    VagabondMove {
        player: usize,
    },
    /// Law 9.5.7: oggetto danneggiato da riparare.
    VagabondRepair {
        player: usize,
    },
    /// Law 9.5.6: fazione da colpire.
    VagabondStrike {
        player: usize,
    },
    /// Law 9.5.6: pezzo da togliere a una fazione senza guerrieri nella radura.
    VagabondStrikePiece {
        player: usize,
        target: usize,
    },
    /// Law 9.5.4: fazione da aiutare...
    VagabondAid {
        player: usize,
    },
    /// ...carta del seme della radura da darle...
    VagabondAidCard {
        player: usize,
        target: usize,
    },
    /// ...oggetto da esaurire...
    VagabondAidExhaust {
        player: usize,
        target: usize,
    },
    /// ...e oggetto fabbricato da prendere, se si vuole.
    VagabondAidTake {
        player: usize,
        target: usize,
    },
    /// Law 9.2.9.IIb: Alleati che seguono la pedina...
    VagabondAllyMove {
        player: usize,
        from: usize,
        to: usize,
    },
    /// ...e quanti guerrieri.
    VagabondAllyCount {
        player: usize,
        ally: usize,
        from: usize,
        to: usize,
    },
    /// Law 9.2.9.IIc: Alleato con cui attaccare.
    VagabondBattleAlly {
        player: usize,
        defender: usize,
        clearing: usize,
    },
    /// Law 9.2.9.IId: colpi da prendere con guerrieri dell'Alleato...
    VagabondAllyHits {
        player: usize,
        left: u8,
    },
    /// ...e a fine battaglia l'eventuale Ostilità.
    VagabondAllyCheck {
        player: usize,
    },
    /// Law 9.2.8: scegli con chi formare la coalizione.
    VagabondCoalition {
        player: usize,
    },
    /// Law V.1.2: a chi rubare.
    VagabondSteal {
        player: usize,
    },
    /// Law V.2.2: quale carta prendere dagli scarti.
    VagabondDayLabor {
        player: usize,
    },
    /// Law V.7.2: con quale oggetto scoperto improvvisare quello mancante.
    VagabondImprovise {
        player: usize,
        quest: QuestId,
    },
    /// Law V.5.2: il difensore arruola l'Arbitro o passa.
    VagabondEnlist {
        defender: usize,
        arbiter: usize,
    },
    /// Law V.8.2: dove planare.
    VagabondGlide {
        player: usize,
    },
    /// Law V.4.2: chi il Vagrant costringe ad attaccare nella sua radura (anche sé stesso).
    VagabondInstigate {
        player: usize,
    },
    /// Law 9.7.3: con due Vagabondi, quale oggetto prendere dalla rovina esplorata (o nessuno).
    VagabondExplore {
        player: usize,
    },
    /// Law V.4.2: chi deve difendersi (anche il Vagrant).
    VagabondInstigateDefender {
        player: usize,
        attacker: usize,
    },
    /// Law V.9.2: dopo il tiro, il Ronin può esaurire una S per un colpo in più (poi gli effetti
    /// di battaglia proseguono come da `BattleEffects`).
    VagabondSwiftStrike {
        attacker: usize,
        defender: usize,
        clearing: usize,
        rolled: [u8; 2],
        defender_turn: bool,
        mods: BattleMods,
    },
    /// Law 9.2.7: colpi ancora da subire danneggiando oggetti integri.
    VagabondDamage {
        player: usize,
        left: u8,
    },
    /// Law 9.5.5: missione da completare...
    VagabondQuest {
        player: usize,
    },
    /// ...e ricompensa.
    VagabondQuestReward {
        player: usize,
        quest: QuestId,
    },
    /// Favore (Law 4.1.2): radure del seme ancora da svuotare (bit per radura).
    Favor {
        player: usize,
        left: u32,
    },
    /// Law 7.5.2: radura in cui fare l'azione della colonna, del seme della carta.
    DecreeTarget {
        player: usize,
        action: DecreeAction,
        suit: Suit,
    },
    /// Law 1.4.2: effetti a inizio fase (carte permanenti).
    BirdsongStart,
    DaylightStart,
    EveningStart,
    /// Abilità attivabili nell'Alba (prima, fra e dopo i passi di fazione, come nel gioco).
    BirdsongCards {
        player: usize,
    },
    /// Imboscata ai viandanti: a chi prendere la carta.
    StandAndDeliver {
        player: usize,
    },
    /// La carta presa a caso (nodo di caso `RandomCard`).
    StealCard {
        player: usize,
        from: usize,
        /// Imboscata ai viandanti: la vittima segna un punto (il Furto del Ladro no).
        scores: bool,
    },
    /// Covo di comando: a inizio Giorno, battaglia facoltativa.
    CommandWarren {
        player: usize,
    },
    /// Banca della tana: chi pesca con te (con più di un avversario).
    BetterBurrowBank {
        player: usize,
    },
    /// Law 7.4.3: nuovo posatoio se non ce n'è nessuno sulla mappa.
    EyrieNewRoost {
        player: usize,
    },
    /// Come `Draw`, ma le carte vanno nei Sostenitori dell'Alleanza (Law 8.3.4, 8.2.6).
    SupporterDraw {
        player: usize,
        n: u8,
    },
    /// Law 8.4.1: Rivolta, facoltativa e ripetibile: radura...
    AllianceRevolt {
        player: usize,
    },
    /// ...poi, pagati i sostenitori, l'effetto (automatico).
    Revolt {
        player: usize,
        clearing: usize,
    },
    /// Law 8.4.2: Diffondere la Simpatia, facoltativa e ripetibile: radura...
    AllianceSpread {
        player: usize,
    },
    /// ...poi, pagati i sostenitori, il segnalino (automatico).
    Sympathize {
        player: usize,
        clearing: usize,
    },
    /// Law 8.4.1.II, 8.4.2.II: spendi ancora `left` sostenitori del seme della radura.
    SpendSupporters {
        player: usize,
        clearing: usize,
        left: u8,
    },
    /// Law 8.5.2: carta della mano da aggiungere ai Sostenitori.
    Mobilize {
        player: usize,
    },
    /// Law 8.5.3: carta da spendere per un ufficiale.
    Train {
        player: usize,
    },
    /// Law 8.6.1: Operazioni Militari, ne restano `left`.
    MilitaryOperations {
        player: usize,
        left: u8,
    },
    /// Law 8.6.1.III: radura con una Base in cui reclutare.
    AllianceRecruit {
        player: usize,
    },
    /// Law 8.6.1.IV: radura da organizzare.
    Organize {
        player: usize,
    },
    /// Law 8.6.2: pesca della Sera, contata a operazioni finite (automatico).
    AllianceDraw {
        player: usize,
    },
    /// Law 8.2.6: Oltraggio, `player` dà a `alliance` una carta del seme della radura.
    Outrage {
        player: usize,
        alliance: usize,
        clearing: usize,
    },
    /// Law 8.2.4: senza Basi, l'Alleanza scarta sostenitori fino a cinque.
    DiscardSupporters {
        player: usize,
    },
    /// Scarta una carta a caso della mano, se ce n'è (es. Law 10.2.5: evento casuale).
    DiscardRandom {
        player: usize,
    },
    /// Law M.3.5, 11.2.2: chi può nuotare e prendere il Traghetto sceglie. `n`: guerrieri, 0 per
    /// la pedina del Vagabondo.
    Crossing {
        player: usize,
        from: usize,
        to: usize,
        n: u8,
    },
    /// Law 10: Culto delle Lucertole.
    Lizard {
        player: usize,
        step: LizardStep,
    },
    /// Law 11: Compagnia del Fiume; `player` è chi decide, anche il compratore di un servizio.
    Riverfolk {
        player: usize,
        step: RiverfolkStep,
    },
    /// Law 12: Ducato Sotterraneo.
    Duchy {
        player: usize,
        step: DuchyStep,
    },
    /// Law 13: Congiura dei Corvi; `player` è chi decide, anche chi tenta un'Esposizione.
    Corvid {
        player: usize,
        step: CorvidStep,
    },
    /// Law 14: Signore delle Centurie.
    Hundreds {
        player: usize,
        step: HundredsStep,
    },
    /// Law 14.4.1, 14.7.3: il dado della folla, se la folla può allargarsi.
    MobDie {
        player: usize,
    },
    /// Law 15: Custodi di Ferro; `player` è chi decide, anche chi toglie una reliquia (15.2.5).
    Keepers {
        player: usize,
        step: KeepersStep,
    },
    /// Law 5.1.7: setup delle fazioni in ordine di lettera.
    SetupFactions,
    Turn,
    Birdsong,
    Daylight,
    Evening,
    EndTurn,
}

/// Quello che chi decide deve vedere di un passo di fazione (`encoding.rs`).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct StepInfo {
    /// Indice del passo dentro la sua fazione.
    pub(crate) kind: usize,
    /// Radure a cui si riferisce la domanda.
    pub(crate) focus: [Option<usize>; 2],
    pub(crate) card: Option<CardId>,
    pub(crate) suit: Option<Suit>,
    /// Quanti ne restano (pezzi, carte, azioni).
    pub(crate) left: u8,
    /// L'altro giocatore coinvolto.
    pub(crate) other: Option<usize>,
}

impl Step {
    /// Parametri dei passi delle fazioni di espansione.
    pub(crate) fn info(&self) -> Option<StepInfo> {
        match self {
            Step::Lizard { step, .. } => Some(step.info()),
            Step::Riverfolk { step, .. } => Some(step.info()),
            Step::Duchy { step, .. } => Some(step.info()),
            Step::Corvid { step, .. } => Some(step.info()),
            Step::Hundreds { step, .. } => Some(step.info()),
            Step::Keepers { step, .. } => Some(step.info()),
            _ => None,
        }
    }

    /// La carta già scelta a cui il passo si riferisce.
    pub(crate) fn card_mut(&mut self) -> Option<&mut CardId> {
        match self {
            Step::CraftPay { card, .. }
            | Step::OverworkClearing { card, .. }
            | Step::DecreeAddColumn { card, .. }
            | Step::SpendForDominance { target: card, .. }
            | Step::Riverfolk {
                step:
                    RiverfolkStep::CraftOrExport { card }
                    | RiverfolkStep::CraftTrack { card, .. }
                    | RiverfolkStep::CraftFund { card, .. },
                ..
            }
            | Step::Corvid {
                step: CorvidStep::ExposeGuess { card, .. },
                ..
            }
            | Step::Hundreds {
                step: HundredsStep::Trade { card },
                ..
            }
            | Step::Keepers {
                step: KeepersStep::GatherColumn { card },
                ..
            } => Some(card),
            _ => None,
        }
    }

    /// Tipi di passo (per le osservazioni, `encoding.rs`).
    pub(crate) const KINDS: usize = Self::KEEPERS + KeepersStep::KINDS;
    /// Primo indice dei passi di ogni fazione di espansione. Gli indici sono i nomi delle voci
    /// `step:N` dell'osservazione: si aggiungono solo in coda.
    const LIZARD: usize = 107;
    const RIVERFOLK: usize = Self::LIZARD + LizardStep::KINDS;
    const DUCHY: usize = Self::RIVERFOLK + RiverfolkStep::KINDS;
    const CORVID: usize = Self::DUCHY + DuchyStep::KINDS;
    const HUNDREDS: usize = Self::CORVID + CorvidStep::KINDS;
    const MOB_DIE: usize = Self::HUNDREDS + HundredsStep::KINDS;
    const KEEPERS: usize = Self::MOB_DIE + 1;

    /// Indice del tipo di passo e radure a cui si riferisce (es. la partenza di un movimento):
    /// dicono all'agente che cosa sta scegliendo.
    pub(crate) fn kind(&self) -> (usize, [Option<usize>; 2]) {
        match self {
            Step::MoveOrigin { .. } => (0, [None, None]),
            Step::MoveDestination { from, .. } => (1, [Some(*from), None]),
            Step::MoveCount { from, to, .. } => (2, [Some(*from), Some(*to)]),
            Step::BattleClearing { .. } => (3, [None, None]),
            Step::BattleDefender { clearing, .. } => (4, [Some(*clearing), None]),
            Step::BattleAmbush { clearing, .. } => (5, [Some(*clearing), None]),
            Step::BattleFoil { clearing, .. } => (6, [Some(*clearing), None]),
            Step::BattleRoll { clearing, .. } => (7, [Some(*clearing), None]),
            Step::BattleEffects { clearing, .. } => (8, [Some(*clearing), None]),
            Step::RemovePieces { clearing, .. } => (9, [Some(*clearing), None]),
            Step::Craft { .. } => (10, [None, None]),
            Step::CraftPay { .. } => (11, [None, None]),
            Step::Draw { .. } => (12, [None, None]),
            Step::DiscardDown { .. } => (13, [None, None]),
            Step::ActivateDominance { .. } => (14, [None, None]),
            Step::TakeDominance { .. } => (15, [None, None]),
            Step::SpendForDominance { .. } => (16, [None, None]),
            Step::MarquiseKeep { .. } => (17, [None, None]),
            Step::MarquiseStartingBuilding { keep, .. } => (18, [Some(*keep), None]),
            Step::MarquisePlace { .. } => (19, [None, None]),
            Step::SpendBird { .. } => (20, [None, None]),
            Step::FieldHospital { clearing, .. } => (21, [Some(*clearing), None]),
            Step::MarquiseBuildClearing { .. } => (22, [None, None]),
            Step::MarquiseBuildKind { clearing, .. } => (23, [Some(*clearing), None]),
            Step::MarquisePayWood { clearing, .. } => (24, [Some(*clearing), None]),
            Step::OverworkCard { .. } => (25, [None, None]),
            Step::OverworkClearing { .. } => (26, [None, None]),
            Step::ShuffleDeck => (27, [None, None]),
            Step::SuitMarkers => (51, [None, None]),
            Step::DealStartingHands => (28, [None, None]),
            Step::EyrieCorner { .. } => (29, [None, None]),
            Step::EyrieLeader { .. } => (30, [None, None]),
            Step::DecreeAdd { .. } => (31, [None, None]),
            Step::DecreeAddColumn { .. } => (32, [None, None]),
            Step::DecreeResolve { .. } => (33, [None, None]),
            Step::TaxCollector { .. } => (34, [None, None]),
            Step::DecreeTarget { .. } => (35, [None, None]),
            Step::BirdsongStart => (36, [None, None]),
            Step::DaylightStart => (37, [None, None]),
            Step::EveningStart => (38, [None, None]),
            Step::BirdsongCards { .. } => (39, [None, None]),
            Step::StandAndDeliver { .. } => (40, [None, None]),
            // `from` è un giocatore, non una radura
            Step::StealCard { .. } => (41, [None, None]),
            Step::CommandWarren { .. } => (42, [None, None]),
            Step::BetterBurrowBank { .. } => (43, [None, None]),
            Step::EyrieNewRoost { .. } => (44, [None, None]),
            Step::SetupFactions => (45, [None, None]),
            Step::Turn => (46, [None, None]),
            Step::Birdsong => (47, [None, None]),
            Step::Daylight => (48, [None, None]),
            Step::Evening => (49, [None, None]),
            Step::EndTurn => (50, [None, None]),
            Step::OpenPathFrom { .. } => (52, [None, None]),
            Step::OpenPathTo { from, .. } => (53, [Some(*from), None]),
            Step::OpenPathCard { from, to, .. } => (54, [Some(*from), Some(*to)]),
            Step::Codebreakers { .. } => (55, [None, None]),
            Step::SupporterDraw { .. } => (56, [None, None]),
            Step::AllianceRevolt { .. } => (57, [None, None]),
            Step::Revolt { clearing, .. } => (58, [Some(*clearing), None]),
            Step::AllianceSpread { .. } => (59, [None, None]),
            Step::Sympathize { clearing, .. } => (60, [Some(*clearing), None]),
            Step::SpendSupporters { clearing, .. } => (61, [Some(*clearing), None]),
            Step::Mobilize { .. } => (62, [None, None]),
            Step::Train { .. } => (63, [None, None]),
            Step::MilitaryOperations { .. } => (64, [None, None]),
            Step::AllianceRecruit { .. } => (65, [None, None]),
            Step::Organize { .. } => (66, [None, None]),
            Step::AllianceDraw { .. } => (67, [None, None]),
            Step::Outrage { clearing, .. } => (68, [Some(*clearing), None]),
            Step::DiscardSupporters { .. } => (69, [None, None]),
            Step::Favor { .. } => (70, [None, None]),
            Step::VagabondCharacter { .. } => (71, [None, None]),
            Step::VagabondForest { .. } => (72, [None, None]),
            Step::ShuffleQuests => (73, [None, None]),
            Step::RuinItems => (74, [None, None]),
            Step::VagabondRefresh { .. } => (75, [None, None]),
            Step::VagabondSlip { .. } => (76, [None, None]),
            Step::VagabondCapacity { .. } => (77, [None, None]),
            Step::VagabondMove { .. } => (78, [None, None]),
            Step::VagabondRepair { .. } => (79, [None, None]),
            Step::VagabondStrike { .. } => (80, [None, None]),
            Step::VagabondStrikePiece { .. } => (81, [None, None]),
            Step::VagabondAid { .. } => (82, [None, None]),
            Step::VagabondAidCard { .. } => (83, [None, None]),
            Step::VagabondAidExhaust { .. } => (84, [None, None]),
            Step::VagabondAidTake { .. } => (85, [None, None]),
            Step::VagabondQuest { .. } => (86, [None, None]),
            Step::VagabondQuestReward { .. } => (87, [None, None]),
            Step::VagabondDamage { .. } => (88, [None, None]),
            Step::VagabondAllyMove { .. } => (89, [None, None]),
            Step::VagabondAllyCount { .. } => (90, [None, None]),
            Step::VagabondBattleAlly { clearing, .. } => (91, [Some(*clearing), None]),
            Step::VagabondAllyHits { .. } => (92, [None, None]),
            Step::VagabondAllyCheck { .. } => (93, [None, None]),
            Step::VagabondCoalition { .. } => (94, [None, None]),
            Step::VagabondSteal { .. } => (95, [None, None]),
            Step::VagabondDayLabor { .. } => (96, [None, None]),
            Step::VagabondGlide { .. } => (97, [None, None]),
            Step::VagabondSwiftStrike { clearing, .. } => (98, [Some(*clearing), None]),
            Step::VagabondImprovise { .. } => (99, [None, None]),
            Step::VagabondEnlist { .. } => (100, [None, None]),
            Step::VagabondInstigate { .. } => (101, [None, None]),
            Step::VagabondInstigateDefender { .. } => (102, [None, None]),
            Step::VagabondOrder { .. } => (103, [None, None]),
            Step::VagabondExplore { .. } => (104, [None, None]),
            Step::DiscardRandom { .. } => (105, [None, None]),
            Step::Crossing { from, to, .. } => (106, [Some(*from), Some(*to)]),
            Step::Lizard { step, .. } => {
                let info = step.info();
                (Self::LIZARD + info.kind, info.focus)
            }
            Step::Riverfolk { step, .. } => {
                let info = step.info();
                (Self::RIVERFOLK + info.kind, info.focus)
            }
            Step::Duchy { step, .. } => {
                let info = step.info();
                (Self::DUCHY + info.kind, info.focus)
            }
            Step::Corvid { step, .. } => {
                let info = step.info();
                (Self::CORVID + info.kind, info.focus)
            }
            Step::Hundreds { step, .. } => {
                let info = step.info();
                (Self::HUNDREDS + info.kind, info.focus)
            }
            Step::MobDie { .. } => (Self::MOB_DIE, [None, None]),
            Step::Keepers { step, .. } => {
                let info = step.info();
                (Self::KEEPERS + info.kind, info.focus)
            }
        }
    }
}

/// Contatori del turno in corso, azzerati all'inizio di ogni turno.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct TurnState {
    /// Azioni del Giorno rimaste (Marquise: 3, Law 6.5).
    pub(crate) actions: u8,
    /// Presa almeno un'azione: il crafting non si può più fare (Law 6.5).
    pub(crate) acted: bool,
    pub(crate) crafted: bool,
    /// Law 6.5.3: Reclutamento una volta per turno.
    pub(crate) recruited: bool,
    /// Law 7.8.4: il punto del Despota vale una volta per battaglia (azzerato a ogni battaglia).
    pub(crate) despot_scored: bool,
    /// Esattore già usato in questo Giorno.
    pub(crate) tax_collected: bool,
    /// Imboscata ai viandanti già usata in questa Alba.
    pub(crate) stood_and_delivered: bool,
    /// Law M.4.3: sentiero chiuso già tolto in questo turno.
    pub(crate) opened_path: bool,
    /// Law M.3.5: Traghetto già usato in questo turno.
    pub(crate) ferry_used: bool,
    /// Law 9.2.9.Ia: Aiuti del Vagabondo a ogni fazione in questo turno, verso il prossimo spazio.
    pub(crate) aided: [u8; MAX_PLAYERS],
    /// Law 9.2.9.IIc–d: Alleato i cui guerrieri il Vagabondo tratta come propri in questa
    /// battaglia, e colpi presi con i suoi guerrieri e con gli oggetti.
    pub(crate) battle_ally: Option<usize>,
    pub(crate) ally_hits: u8,
    pub(crate) item_hits: u8,
    /// Decifratori già usati in questo Giorno.
    pub(crate) codebroken: bool,
    /// Law V.7.2: Improvvisare già usato in questo turno.
    pub(crate) improvised: bool,
    /// Law V.5.2: in questa battaglia l'Arbitro è già stato offerto al difensore, e se arruolato.
    pub(crate) arbiter_offered: bool,
    pub(crate) arbiter: Option<usize>,
    /// Law V.4.2: il Vagrant che ha istigato la battaglia in corso.
    pub(crate) instigator: Option<usize>,
    /// Finita l'Alba.
    pub(crate) daylight: bool,
    /// Law 11.2.7.II–III: servizi della Compagnia comprati in questo turno...
    pub(crate) riverboats: bool,
    pub(crate) mercenaries: bool,
    /// ...e se nella battaglia in corso i mercenari combattono (non contro la Compagnia).
    pub(crate) hired: bool,
    /// Law M.3.5: l'ultimo movimento della pedina è stato col Traghetto.
    pub(crate) pawn_ferried: bool,
    /// Battaglia in corso: Saccheggio dichiarato (Law 14.2.5), Bitter già offerto (14.7.1) e chi ha
    /// già ignorato il primo colpo (14.7.7).
    pub(crate) looting: bool,
    pub(crate) bitter_offered: bool,
    pub(crate) hit_ignored: [bool; MAX_PLAYERS],
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub(crate) struct Player {
    pub(crate) faction: Faction,
    pub(crate) hand: Vec<CardId>,
    /// Carte della mano viste da altri, con la maschera dei seggi che le conoscono
    /// (`knowledge.rs`); solo carte ancora in mano.
    pub(crate) known: Vec<(CardId, u8)>,
    pub(crate) vp: u32,
    /// Law 4.1.3: carte con effetto permanente fabbricate (area di gioco).
    pub(crate) crafted: Vec<CardId>,
    /// Law 4.1.2: oggetti fabbricati.
    pub(crate) items: Vec<Item>,
    /// Law 3.3.1: carta Dominio attivata (nell'area di gioco).
    pub(crate) dominance: Option<CardId>,
    /// Radura d'angolo iniziale (Law 6.3.2, 7.3.2, 10.3.2...), per chi parte da un angolo.
    pub(crate) corner: Option<usize>,
    pub(crate) state: FactionState,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GameState {
    pub(crate) map: Arc<Map>,
    pub(crate) cards: Arc<CardDb>,
    rng: Rng,
    pub(crate) players: Vec<Player>,
    /// Pezzi sulla mappa, uno per radura (stesso indice di `map.clearings`).
    pub(crate) board: Vec<ClearingState>,
    /// La cima del mazzo è l'indice 0.
    pub(crate) deck: Vec<CardId>,
    pub(crate) discard: Vec<CardId>,
    /// Oggetti ancora nella riserva, indicizzati da `Item as usize`.
    pub(crate) item_supply: [u8; Item::COUNT],
    /// Law 3.3.3: carte Dominio scartate, vicino alla mappa, che si possono prendere.
    pub(crate) available_dominance: Vec<CardId>,
    /// Law 9.3.3: mazzo delle missioni (cima all'indice 0) e missioni scoperte.
    pub(crate) quest_deck: Vec<QuestId>,
    pub(crate) quests: Vec<QuestId>,
    pub(crate) winner: Option<usize>,
    pub(crate) current: usize,
    pub(crate) turn_state: TurnState,
    turn: u32,
    pub(crate) stack: Vec<Step>,
    /// Sempre valorizzato: ogni pila produce prima o poi un input richiesto.
    pub(crate) pending: Pending,
    /// Solo per replay e specchio del gioco digitale (T4.10): l'Arbitro arruolato prende il punto
    /// ma le sue S non si aggiungono ai colpi massimi del difensore, come vuole la Law V.5.2.
    pub(crate) digital_arbiter: bool,
    /// Solo per replay e specchio del gioco digitale (T4.7): a mazzo vuoto gli scarti si
    /// rimescolano alla pescata successiva, non subito come vuole la Law 2.1.
    pub(crate) delayed_refill: bool,
    /// Solo per replay, specchio e training da benchmark (T4.10): punti Simpatia del gioco
    /// digitale invece di quelli della plancia (Law 8.4.2.III), vedi `sympathy_vp`.
    pub(crate) digital_sympathy_vp: bool,
    /// Solo per una partita seguita al tavolo (`table.rs`, T6.2): l'unico giocatore di cui si
    /// conosce la mano. Agli altri si chiede anche quando con le carte ipotizzate qui la risposta
    /// è una sola, perché al tavolo potrebbero averne altre.
    pub(crate) table_viewer: Option<usize>,
}

impl Player {
    fn new(faction: Faction) -> Self {
        Self {
            faction,
            hand: Vec::new(),
            known: Vec::new(),
            vp: 0,
            crafted: Vec::new(),
            items: Vec::new(),
            dominance: None,
            corner: None,
            state: FactionState::new(faction),
        }
    }
}

/// Law 3.3.1.II: ogni mappa ha quattro angoli.
const CORNERS: usize = 4;
/// Law 5.1.3: carte della mano iniziale.
const STARTING_HAND: u8 = 3;
/// Limite di mano a fine Sera (Law 6.6 e le sezioni Sera delle altre fazioni).
pub(crate) const HAND_LIMIT: usize = 5;

impl GameState {
    pub fn new(map: Arc<Map>, cards: Arc<CardDb>, config: Config) -> Result<Self, EngineError> {
        let n = config.factions.len();
        if !(2..=MAX_PLAYERS).contains(&n)
            || map.clearings.len() > MAX_CLEARINGS
            || map.forests.len() > MAX_FORESTS
        {
            return Err(EngineError::InvalidConfig);
        }
        // Law 5.1.1: una fazione per giocatore (Generic è solo per i test); Law 9.7: fino a
        // due Vagabondi
        let f = &config.factions;
        let repeated = |i: usize| match f[i] {
            Faction::Generic => false,
            Faction::Vagabond => f[..i].iter().filter(|&&g| g == Faction::Vagabond).count() > 1,
            _ => f[..i].contains(&f[i]),
        };
        if (0..n).any(repeated) {
            return Err(EngineError::InvalidConfig);
        }
        // Law 5: con cinque o più fazioni che partono da un angolo serve l'Advanced Setup
        if f.iter().filter(|f| f.starts_in_corner()).count() > CORNERS {
            return Err(EngineError::InvalidConfig);
        }
        // Law 5.1.3: con due giocatori si tolgono le carte Dominio
        let random_suits = config.random_suits || map.clearings.iter().any(|c| c.suit.is_none());
        if random_suits && map.clearings.len() != SUIT_MARKERS.len() {
            return Err(EngineError::InvalidConfig);
        }
        let deck = (0..cards.cards.len())
            .filter(|&i| n > 2 || !cards.cards[i].dominance)
            .map(|i| i as CardId)
            .collect();
        let board = map
            .clearings
            .iter()
            .map(|c| ClearingState {
                ruin: c.ruin,
                ..Default::default()
            })
            .collect();
        let mut state = Self {
            map,
            cards,
            rng: Rng::new(config.seed),
            players: config.factions.iter().map(|&f| Player::new(f)).collect(),
            board,
            deck,
            discard: Vec::new(),
            item_supply: ITEM_SUPPLY,
            available_dominance: Vec::new(),
            quest_deck: Vec::new(),
            quests: Vec::new(),
            winner: None,
            current: 0,
            turn_state: TurnState::default(),
            turn: 1,
            // in ordine inverso: la cima della pila è l'ultimo elemento
            stack: vec![
                Step::Turn,
                Step::SetupFactions,
                Step::DealStartingHands,
                Step::ShuffleDeck,
            ],
            // segnaposto, sostituito subito da advance()
            pending: Pending::Chance(Chance::Shuffle { cards: 0 }),
            digital_arbiter: false,
            delayed_refill: false,
            digital_sympathy_vp: false,
            table_viewer: None,
        };
        if random_suits {
            state.stack.push(Step::SuitMarkers);
        }
        state.pending = state.advance();
        Ok(state)
    }

    pub fn pending(&self) -> &Pending {
        &self.pending
    }

    pub fn map(&self) -> &Map {
        &self.map
    }

    pub fn card_db(&self) -> &CardDb {
        &self.cards
    }

    /// Law 2.5, con i Signori della Foresta (7.2.2), i Pellegrini (10.2.4) e i mercenari.
    pub fn ruler(&self, clearing: usize) -> Option<usize> {
        let c = &self.board[clearing];
        // Law 10.2.4: dove c'è un giardino governa il Culto, anche sui Signori della Foresta
        let garden = c.buildings.iter().find(|b| b.kind == BuildingKind::Garden);
        if let Some(garden) = garden {
            return Some(garden.owner);
        }
        // Law 11.2.7.III: i mercenari contano per chi li ha comprati
        if let Some((buyer, company)) = self.mercenaries() {
            let mut hired = c.clone();
            hired.warriors[buyer] += std::mem::take(&mut hired.warriors[company]);
            return hired.ruler(self.lords_of_the_forest());
        }
        c.ruler(self.lords_of_the_forest())
    }

    pub fn board(&self) -> &[ClearingState] {
        &self.board
    }

    pub fn deck(&self) -> &[CardId] {
        &self.deck
    }

    pub fn hand(&self, player: usize) -> &[CardId] {
        &self.players[player].hand
    }

    /// Riparte il generatore della partita da `seed` (mondi diversi nella ricerca, T4.5).
    pub(crate) fn reseed(&mut self, seed: u64) {
        self.rng = Rng::new(seed);
    }

    pub fn discard(&self) -> &[CardId] {
        &self.discard
    }

    pub fn vp(&self, player: usize) -> u32 {
        self.players[player].vp
    }

    pub fn crafted(&self, player: usize) -> &[CardId] {
        &self.players[player].crafted
    }

    pub fn items(&self, player: usize) -> &[Item] {
        &self.players[player].items
    }

    pub fn item_supply(&self) -> &[u8; Item::COUNT] {
        &self.item_supply
    }

    pub fn active_dominance(&self, player: usize) -> Option<CardId> {
        self.players[player].dominance
    }

    pub fn available_dominance(&self) -> &[CardId] {
        &self.available_dominance
    }

    pub fn num_players(&self) -> usize {
        self.players.len()
    }

    pub fn current_player(&self) -> usize {
        self.current
    }

    /// Giro di tavolo corrente, da 1.
    pub fn turn(&self) -> u32 {
        self.turn
    }

    /// Opzioni legali della decisione in attesa (vuote se si aspetta un evento casuale).
    pub fn legal_actions(&self) -> Vec<Action> {
        match self.pending() {
            Pending::Decision { question, .. } => question.answers(),
            Pending::Chance(_) | Pending::GameOver { .. } => Vec::new(),
        }
    }

    pub fn apply(&mut self, action: Action) -> Result<(), EngineError> {
        if !matches!(self.pending(), Pending::Decision { .. }) {
            return Err(EngineError::NoPendingDecision);
        }
        if !self.legal_actions().contains(&action) {
            return Err(EngineError::IllegalAction);
        }
        let step = self.stack.pop();
        match (step, action) {
            // Law 1.4.1: finito il Giorno si passa alla Sera (passo successivo nella pila)
            (Some(Step::Daylight), Action::Button(i)) => {
                let player = self.current;
                let button = self.daylight_buttons(player)[i];
                if !matches!(button, Button::EndDaylight | Button::ResolveDecree)
                    && !self.ends_daylight(player, button)
                {
                    // finita l'azione si torna al menu del Giorno
                    self.stack.push(Step::Daylight);
                }
                if !self.expansion_daylight(player, button) {
                    self.base_daylight(player, button);
                }
            }
            (Some(Step::ActivateDominance { player }), Action::Card(card)) => {
                self.players[player].hand.retain(|&c| c != card);
                self.players[player].dominance = Some(card);
                if self.players[player].faction == Faction::Vagabond {
                    self.stack.push(Step::VagabondCoalition { player });
                }
            }
            (Some(Step::VagabondCoalition { player }), Action::Player(partner)) => {
                self.form_coalition(player, partner);
            }
            (Some(Step::TakeDominance { player }), Action::Card(target)) => {
                self.stack.push(Step::SpendForDominance { player, target });
            }
            (Some(Step::SpendForDominance { player, target }), Action::Card(card)) => {
                self.play_card(player, card);
                self.available_dominance.retain(|&c| c != target);
                self.players[player].hand.push(target);
                // Law 3.3.4: la carta era scoperta, la conoscono tutti
                self.reveal(player, &[target], u8::MAX);
            }
            (Some(Step::MoveOrigin { .. }), Action::Pass) => {}
            (
                Some(Step::BattleEffects {
                    attacker,
                    defender,
                    clearing,
                    rolled,
                    defender_turn,
                    mut mods,
                }),
                action,
            ) if matches!(action, Action::Card(_) | Action::Pass) => {
                if let Action::Card(card) = action {
                    let player = if defender_turn { defender } else { attacker };
                    self.use_battle_effect(player, defender, card, !defender_turn, &mut mods);
                    self.stack.push(Step::BattleEffects {
                        attacker,
                        defender,
                        clearing,
                        rolled,
                        defender_turn,
                        mods,
                    });
                } else {
                    self.next_battle_effects(
                        attacker,
                        defender,
                        clearing,
                        rolled,
                        defender_turn,
                        mods,
                    );
                }
            }
            (
                Some(Step::FieldHospital {
                    player, warriors, ..
                }),
                Action::Card(card),
            ) => {
                self.field_hospital(player, card, warriors);
            }
            (Some(Step::FieldHospital { .. }), Action::Pass) => {}
            (Some(Step::MarquiseBuildClearing { player }), Action::Clearing(clearing)) => {
                self.stack
                    .push(Step::MarquiseBuildKind { player, clearing });
            }
            (
                Some(Step::MarquiseBuildKind { player, clearing }),
                Action::Piece(Piece::Building(kind)),
            ) => self.build(player, clearing, kind),
            (
                Some(Step::MarquisePayWood {
                    player,
                    clearing,
                    left,
                }),
                Action::Clearing(source),
            ) => {
                self.remove_wood(player, source);
                if left > 1 {
                    self.stack.push(Step::MarquisePayWood {
                        player,
                        clearing,
                        left: left - 1,
                    });
                }
            }
            (Some(Step::OverworkCard { player }), Action::Card(card)) => {
                // come nel gioco: la carta si scarta prima di scegliere la radura
                self.play_card(player, card);
                self.stack.push(Step::OverworkClearing { player, card });
            }
            (Some(Step::OverworkClearing { player, .. }), Action::Clearing(c)) => {
                self.place_one(player, marquise::Placement::Wood, c);
            }
            (Some(Step::SpendBird { player }), Action::Card(card)) => {
                self.play_card(player, card);
                self.turn_state.actions += 1;
            }
            (
                Some(Step::MarquisePlace {
                    player,
                    what,
                    left,
                    mut placed,
                }),
                Action::Clearing(c),
            ) => {
                self.place_one(player, what, c);
                placed[c] += 1;
                if left > 1 {
                    self.stack.push(Step::MarquisePlace {
                        player,
                        what,
                        left: left - 1,
                        placed,
                    });
                }
            }
            (Some(Step::MoveOrigin { player, .. }), Action::Clearing(from)) => {
                self.stack.push(Step::MoveDestination { player, from });
            }
            (Some(Step::MoveDestination { player, from }), Action::Clearing(to)) => {
                self.stack.push(Step::MoveCount { player, from, to });
            }
            (Some(Step::MoveCount { player, from, to }), Action::Number(n)) => {
                self.crusade_arrives(to);
                let n = n as u8;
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
            (
                Some(Step::Crossing {
                    player,
                    from,
                    to,
                    n,
                }),
                Action::Button(i),
            ) => {
                let ferry = i == 0;
                if n == 0 {
                    self.place_pawn(player, to, ferry);
                } else {
                    if ferry {
                        self.use_ferry(player, to);
                    }
                    self.move_warriors(player, from, to, n);
                }
            }
            (Some(Step::Lizard { player, step }), action) => {
                self.lizard_apply(player, step, action);
            }
            (Some(Step::Riverfolk { player, step }), action) => {
                self.riverfolk_apply(player, step, action);
            }
            (Some(Step::Duchy { player, step }), action) => {
                self.duchy_apply(player, step, action);
            }
            (Some(Step::Corvid { player, step }), action) => {
                self.corvid_apply(player, step, action);
            }
            (Some(Step::Hundreds { player, step }), action) => {
                self.hundreds_apply(player, step, action);
            }
            (Some(Step::Keepers { player, step }), action) => {
                self.keepers_apply(player, step, action);
            }
            (Some(Step::BattleClearing { attacker }), Action::Clearing(clearing)) => {
                self.stack.push(Step::BattleDefender { attacker, clearing });
            }
            (Some(Step::BattleDefender { attacker, clearing }), Action::Player(defender)) => {
                self.begin_battle(attacker, defender, clearing, None);
            }
            (Some(Step::VagabondInstigate { player }), Action::Player(attacker)) => {
                self.stack
                    .push(Step::VagabondInstigateDefender { player, attacker });
            }
            (
                Some(Step::VagabondInstigateDefender { player, attacker }),
                Action::Player(defender),
            ) => {
                let clearing = self.pawn(player);
                self.begin_battle(attacker, defender, clearing, Some(player));
            }
            // Law 4.3.1: il difensore gioca un'imboscata (scartata subito: è giocata)
            (
                Some(Step::BattleAmbush {
                    attacker,
                    defender,
                    clearing,
                }),
                Action::Card(card),
            ) => {
                self.play_card(defender, card);
                self.stack.push(Step::BattleFoil {
                    attacker,
                    defender,
                    clearing,
                });
            }
            (
                Some(Step::BattleAmbush {
                    attacker,
                    defender,
                    clearing,
                }),
                Action::Pass,
            ) => {
                self.stack.push(Step::BattleRoll {
                    attacker,
                    defender,
                    clearing,
                });
            }
            // Law 4.3.1.I: l'attaccante sventa l'imboscata, si salta 4.3.1.II
            (
                Some(Step::BattleFoil {
                    attacker,
                    defender,
                    clearing,
                }),
                Action::Card(card),
            ) => {
                self.play_card(attacker, card);
                self.stack.push(Step::BattleRoll {
                    attacker,
                    defender,
                    clearing,
                });
            }
            (
                Some(Step::BattleFoil {
                    attacker,
                    defender,
                    clearing,
                }),
                Action::Pass,
            ) => {
                self.resolve_ambush(attacker, defender, clearing);
            }
            (Some(Step::Craft { player, .. }), Action::Card(card)) => {
                // dopo questa carta se ne può fabbricare un'altra
                self.stack.push(Step::Craft {
                    player,
                    first: false,
                });
                self.start_craft(player, card);
            }
            (Some(Step::Craft { .. }), Action::Pass) => {}
            (Some(Step::EyrieCorner { player }), Action::Clearing(c)) => {
                self.place_eyrie_start(player, c);
                self.stack.push(Step::EyrieLeader { player });
            }
            (Some(Step::VagabondCharacter { player }), Action::Character(c)) => {
                self.choose_character(player, c);
                self.stack.push(Step::VagabondForest { player });
            }
            (Some(Step::VagabondRefresh { player, left, .. }), Action::Item(item, state)) => {
                self.vagabond_mut(player).flip_up(item, state);
                self.stack.push(Step::VagabondRefresh {
                    player,
                    left: left - 1,
                    from: vagabond::slot_index(item, state),
                });
            }
            (Some(Step::VagabondSlip { player }), Action::Clearing(node)) => {
                self.move_pawn(player, node);
            }
            (Some(Step::VagabondMove { player }), Action::Clearing(to)) => {
                for _ in 0..self.boots_to_enter(player, to) {
                    self.vagabond_mut(player).exhaust(Item::Boot);
                }
                self.move_pawn(player, to);
            }
            (Some(Step::VagabondAllyMove { player, from, to }), Action::Player(ally)) => {
                self.stack.push(Step::VagabondAllyCount {
                    player,
                    ally,
                    from,
                    to,
                });
            }
            (Some(Step::VagabondAllyCount { ally, from, to, .. }), Action::Number(n)) => {
                if n > 0 {
                    self.move_allies(ally, from, to, n as u8);
                }
            }
            (Some(Step::VagabondBattleAlly { .. }), Action::Player(ally)) => {
                self.turn_state.battle_ally = Some(ally);
            }
            (Some(Step::VagabondBattleAlly { .. }), Action::Pass) => {}
            (Some(Step::VagabondAllyHits { player, left }), Action::Number(n)) => {
                let n = n as u8;
                if n > 0 {
                    let c = self.pawn(player);
                    let Some(ally) = self.turn_state.battle_ally else {
                        unreachable!("colpi all'Alleato senza Alleato");
                    };
                    self.board[c].warriors[ally] -= n;
                    self.warlord_hit(ally, c, 0);
                    self.turn_state.ally_hits += n;
                    self.warriors_removed(ally, c, n);
                }
                if left > n {
                    self.stack.push(Step::VagabondDamage {
                        player,
                        left: left - n,
                    });
                }
            }
            (Some(Step::VagabondDamage { player, left }), Action::Item(item, state)) => {
                self.vagabond_mut(player).damage(item, state);
                self.turn_state.item_hits += 1;
                if left > 1 {
                    self.stack.push(Step::VagabondDamage {
                        player,
                        left: left - 1,
                    });
                }
            }
            (Some(Step::VagabondQuest { player }), Action::Quest(quest)) => {
                self.start_quest(player, quest);
            }
            (Some(Step::VagabondImprovise { player, quest }), Action::Item(item, _)) => {
                self.complete_quest(player, quest, Some(item));
                self.stack.push(Step::VagabondQuestReward { player, quest });
            }
            (Some(Step::VagabondQuestReward { player, quest }), Action::Button(i)) => {
                self.quest_reward(player, quest, i == 0);
            }
            (Some(Step::VagabondAid { player }), Action::Player(target)) => {
                self.stack.push(Step::VagabondAidCard { player, target });
            }
            (Some(Step::VagabondAidCard { player, target }), Action::Card(card)) => {
                self.give_aid_card(player, target, card);
                self.stack.push(Step::VagabondAidExhaust { player, target });
            }
            (Some(Step::VagabondAidExhaust { player, target }), Action::Item(item, _)) => {
                self.vagabond_mut(player).exhaust(item);
                self.count_aid(player, target);
                self.stack.push(Step::VagabondAidTake { player, target });
            }
            (Some(Step::VagabondAidTake { player, target }), Action::Item(item, _)) => {
                self.take_aid_item(player, target, item);
            }
            (Some(Step::VagabondAidTake { .. }), Action::Pass) => {}
            (Some(Step::VagabondExplore { player }), Action::Item(item, state)) => {
                self.take_ruin_item(player, item, state);
            }
            (Some(Step::VagabondExplore { .. }), Action::Pass) => {}
            (Some(Step::VagabondStrike { player }), Action::Player(target)) => {
                self.strike(player, target);
            }
            (Some(Step::VagabondStrikePiece { player, target }), Action::Piece(piece)) => {
                let c = self.pawn(player);
                self.remove_piece(player, target, c, piece);
            }
            (Some(Step::VagabondRepair { player }), Action::Item(item, state)) => {
                self.vagabond_mut(player).repair(item, state);
            }
            (Some(Step::VagabondSlip { .. }), Action::Pass) => {}
            (Some(Step::VagabondCapacity { player }), Action::Item(item, state)) => {
                self.vagabond_mut(player).remove_item(item, state);
                self.stack.push(Step::VagabondCapacity { player });
            }
            (Some(Step::VagabondForest { player }), Action::Clearing(forest)) => {
                self.vagabond_mut(player).pawn = Some(forest);
                // Law 9.3.3 poi 9.3.4: in pila in ordine inverso; con due Vagabondi una volta
                // sola, al primo (9.7.1–9.7.2)
                if self.quests.is_empty() && self.quest_deck.is_empty() {
                    self.stack.extend([Step::RuinItems, Step::ShuffleQuests]);
                }
            }
            (Some(Step::DecreeAdd { player, first, .. }), Action::Card(card)) => {
                self.stack.push(Step::DecreeAddColumn {
                    player,
                    card,
                    first,
                })
            }
            (Some(Step::DecreeAdd { .. }), Action::Pass) => {}
            (
                Some(Step::DecreeAddColumn {
                    player,
                    card,
                    first,
                }),
                Action::Column(column),
            ) => {
                self.players[player].hand.retain(|&c| c != card);
                self.eyrie_mut(player).decree[column as usize].push(DecreeCard::Card(card));
                if first {
                    let bird_added = self.cards.cards[usize::from(card)].suit == Suit::Bird;
                    self.stack.push(Step::DecreeAdd {
                        player,
                        first: false,
                        bird_added,
                    });
                }
            }
            (
                Some(Step::DecreeResolve {
                    player,
                    column,
                    used,
                    ..
                }),
                Action::Button(i),
            ) => match self.decree_menu(player, column, used)[i] {
                Button::ResolveDecree => self.stack.push(Step::DecreeResolve {
                    player,
                    column,
                    used,
                    offered: true,
                }),
                Button::TaxCollector => self.stack.extend([
                    Step::DecreeResolve {
                        player,
                        column,
                        used,
                        offered: false,
                    },
                    Step::TaxCollector { player },
                ]),
                Button::OpenPath => self.stack.extend([
                    Step::DecreeResolve {
                        player,
                        column,
                        used,
                        offered: false,
                    },
                    Step::OpenPathFrom { player },
                ]),
                Button::Expose => {
                    self.stack.push(Step::DecreeResolve {
                        player,
                        column,
                        used,
                        offered: false,
                    });
                    self.start_exposure(player);
                }
                Button::Codebreakers => self.stack.extend([
                    Step::DecreeResolve {
                        player,
                        column,
                        used,
                        offered: false,
                    },
                    Step::Codebreakers { player },
                ]),
                Button::ActivateDominance => self.stack.extend([
                    Step::DecreeResolve {
                        player,
                        column,
                        used,
                        offered: false,
                    },
                    Step::ActivateDominance { player },
                ]),
                Button::TakeDominance => self.stack.extend([
                    Step::DecreeResolve {
                        player,
                        column,
                        used,
                        offered: false,
                    },
                    Step::TakeDominance { player },
                ]),
                // fine del Giorno
                _ => {}
            },
            (Some(Step::CommandWarren { player }), Action::Clearing(clearing)) => {
                self.stack.push(Step::BattleDefender {
                    attacker: player,
                    clearing,
                });
            }
            (Some(Step::CommandWarren { .. }), Action::Pass) => {}
            (Some(Step::BirdsongCards { player }), Action::Button(i)) => {
                let button = self.birdsong_menu(player)[i];
                if button != Button::EndBirdsong {
                    self.stack.push(Step::BirdsongCards { player });
                }
                self.use_birdsong_card(player, button);
            }
            (Some(Step::StandAndDeliver { player }), Action::Player(from)) => {
                self.stack.push(Step::StealCard {
                    player,
                    from,
                    scores: true,
                });
            }
            (Some(Step::VagabondSteal { player }), Action::Player(from)) => {
                self.stack.push(Step::StealCard {
                    player,
                    from,
                    scores: false,
                });
            }
            (Some(Step::VagabondEnlist { arbiter, .. }), action) => {
                if action == Action::Player(arbiter) {
                    self.turn_state.arbiter = Some(arbiter);
                    self.score(arbiter, 1);
                }
            }
            (Some(Step::VagabondGlide { player }), Action::Clearing(c)) => {
                // Law V.8.2: la F si esaurisce qui, con la scelta della radura
                self.vagabond_mut(player).exhaust(Item::Torch);
                self.vagabond_mut(player).pawn = Some(c);
            }
            (
                Some(Step::VagabondSwiftStrike {
                    attacker,
                    defender,
                    clearing,
                    rolled,
                    defender_turn,
                    mut mods,
                }),
                action,
            ) => {
                if let Action::Item(item, _) = action {
                    let player = if defender_turn { defender } else { attacker };
                    self.vagabond_mut(player).exhaust(item);
                    mods.swift_strike[usize::from(defender_turn)] = true;
                }
                self.after_battle_effects(
                    attacker,
                    defender,
                    clearing,
                    rolled,
                    defender_turn,
                    mods,
                );
            }
            (Some(Step::VagabondDayLabor { player }), Action::Card(card)) => {
                self.discard.retain(|&c| c != card);
                self.players[player].hand.push(card);
                // la carta era scoperta negli scarti
                self.reveal(player, &[card], u8::MAX);
            }
            (Some(Step::BetterBurrowBank { player }), Action::Player(other)) => {
                self.burrow_bank_draw(player, other);
            }
            (Some(Step::TaxCollector { player }), Action::Clearing(c)) => {
                self.tax_collector(player, c);
            }
            (Some(Step::OpenPathFrom { player }), Action::Clearing(from)) => {
                self.stack.push(Step::OpenPathTo { player, from });
            }
            (Some(Step::Favor { player, left }), Action::Clearing(c)) => {
                self.favor_clearing(player, left, c);
            }
            (Some(Step::OpenPathTo { player, from }), Action::Clearing(to)) => {
                self.stack.push(Step::OpenPathCard { player, from, to });
            }
            (Some(Step::OpenPathCard { player, from, to }), Action::Card(card)) => {
                self.open_path(player, from, to, card);
            }
            (Some(Step::Codebreakers { player }), Action::Player(other)) => {
                self.turn_state.codebroken = true;
                let hand = self.players[other].hand.clone();
                self.reveal(other, &hand, 1 << player);
            }
            (
                Some(Step::DecreeResolve {
                    player,
                    column,
                    mut used,
                    ..
                }),
                Action::Suit(suit),
            ) => {
                used[suit as usize] += 1;
                self.stack.extend([
                    Step::DecreeResolve {
                        player,
                        column,
                        used,
                        offered: false,
                    },
                    Step::DecreeTarget {
                        player,
                        action: column,
                        suit,
                    },
                ]);
            }
            (Some(Step::DecreeTarget { player, action, .. }), Action::Clearing(c)) => {
                self.decree_action(player, action, c);
            }
            (Some(Step::EyrieNewRoost { player }), Action::Clearing(c)) => {
                self.place_new_roost(player, c);
            }
            (Some(Step::EyrieLeader { player }), Action::Leader(leader)) => {
                self.choose_leader(player, leader);
            }
            (Some(Step::MarquiseKeep { player }), Action::Clearing(keep)) => {
                self.place_keep(player, keep);
                self.stack.push(Step::MarquiseStartingBuilding {
                    player,
                    keep,
                    index: 0,
                });
            }
            (
                Some(Step::MarquiseStartingBuilding {
                    player,
                    keep,
                    index,
                }),
                Action::Clearing(c),
            ) => {
                let kind = marquise::STARTING_BUILDINGS[usize::from(index)];
                self.place_building(player, kind, c);
                if usize::from(index) + 1 < marquise::STARTING_BUILDINGS.len() {
                    self.stack.push(Step::MarquiseStartingBuilding {
                        player,
                        keep,
                        index: index + 1,
                    });
                }
            }
            (
                Some(Step::RemovePieces {
                    dealer,
                    taker,
                    clearing,
                    left,
                }),
                Action::Piece(piece),
            ) => {
                self.battle_remove_piece(dealer, taker, clearing, piece);
                if left > 1 {
                    self.stack.push(Step::RemovePieces {
                        dealer,
                        taker,
                        clearing,
                        left: left - 1,
                    });
                }
            }
            (Some(Step::AllianceRevolt { player }), Action::Clearing(clearing)) => {
                self.stack.extend([
                    Step::AllianceRevolt { player },
                    Step::Revolt { player, clearing },
                    Step::SpendSupporters {
                        player,
                        clearing,
                        left: alliance::REVOLT_COST,
                    },
                ]);
            }
            (Some(Step::AllianceSpread { player }), Action::Clearing(clearing)) => {
                let left = self.spread_cost(player, clearing);
                self.stack.extend([
                    Step::AllianceSpread { player },
                    Step::Sympathize { player, clearing },
                    Step::SpendSupporters {
                        player,
                        clearing,
                        left,
                    },
                ]);
            }
            (Some(Step::AllianceRevolt { .. } | Step::AllianceSpread { .. }), Action::Pass) => {}
            (
                Some(Step::SpendSupporters {
                    player,
                    clearing,
                    left,
                }),
                Action::Card(card),
            ) => {
                self.spend_supporter(player, card);
                if left > 1 {
                    self.stack.push(Step::SpendSupporters {
                        player,
                        clearing,
                        left: left - 1,
                    });
                }
            }
            (Some(Step::MilitaryOperations { player, left }), Action::Button(i)) => {
                let button = self.military_operations(player)[i];
                if button != Button::EndOperations {
                    // Law 13.2.4: l'Esposizione non è un'Operazione
                    let left = left - u8::from(button != Button::Expose);
                    self.stack.push(Step::MilitaryOperations { player, left });
                }
                match button {
                    Button::EndOperations => {}
                    Button::Move => self.stack.push(Step::MoveOrigin {
                        player,
                        optional: false,
                    }),
                    Button::Battle => self.stack.push(Step::BattleClearing { attacker: player }),
                    Button::Recruit => self.stack.push(Step::AllianceRecruit { player }),
                    Button::Organize => self.stack.push(Step::Organize { player }),
                    Button::Expose => self.start_exposure(player),
                    _ => unreachable!("bottone fuori dalle Operazioni Militari"),
                }
            }
            (Some(Step::AllianceRecruit { player }), Action::Clearing(c)) => {
                self.board[c].warriors[player] += 1;
            }
            (Some(Step::Organize { player }), Action::Clearing(c)) => self.organize(player, c),
            (
                Some(Step::Outrage {
                    player, alliance, ..
                }),
                Action::Card(card),
            ) => self.give_supporter(player, alliance, card),
            (Some(Step::DiscardSupporters { player }), Action::Card(card)) => {
                self.spend_supporter(player, card);
                self.stack.push(Step::DiscardSupporters { player });
            }
            (Some(Step::Mobilize { player }), Action::Card(card)) => self.mobilize(player, card),
            (Some(Step::Train { player }), Action::Card(card)) => self.train(player, card),
            (Some(Step::DiscardDown { player }), Action::Card(card)) => {
                self.play_card(player, card);
                self.stack.push(Step::DiscardDown { player });
            }
            (Some(Step::CraftPay { player, card, left }), Action::Clearing(c)) => {
                self.pay_crafter(player, card, left, c);
            }
            _ => unreachable!("decisione in attesa senza il passo che l'ha chiesta"),
        }
        self.pending = self.advance();
        self.forget_lost_cards();
        Ok(())
    }

    /// Azione del Giorno comune a tutti o di una fazione base, scelta dal menu.
    fn base_daylight(&mut self, player: usize, button: Button) {
        // Law 9.5.2: il Vagabondo esaurisce una S invece di spendere un'azione
        if button == Button::Battle && self.players[player].faction == Faction::Vagabond {
            self.vagabond_mut(player).exhaust(Item::Sword);
        } else if matches!(
            button,
            Button::Battle | Button::March | Button::Recruit | Button::Build | Button::Overwork
        ) {
            self.turn_state.actions -= 1;
            self.turn_state.acted = true;
        }
        match button {
            Button::EndDaylight => {}
            Button::ResolveDecree => self.stack.push(Step::DecreeResolve {
                player,
                column: DecreeAction::Recruit,
                used: [0; 4],
                offered: true,
            }),
            Button::TaxCollector => self.stack.push(Step::TaxCollector { player }),
            Button::EndBirdsong | Button::RoyalClaim | Button::StandAndDeliver => {
                unreachable!("bottone dell'Alba nel menu del Giorno")
            }
            Button::Move => self.stack.push(Step::VagabondMove { player }),
            Button::Explore => self.explore(player),
            Button::Strike => self.stack.push(Step::VagabondStrike { player }),
            Button::Aid => self.stack.push(Step::VagabondAid { player }),
            Button::Quest => self.stack.push(Step::VagabondQuest { player }),
            Button::QuestScore | Button::QuestDraw => {
                unreachable!("ricompensa della Missione nel menu del Giorno")
            }
            Button::Repair => {
                self.vagabond_mut(player).exhaust(Item::Hammer);
                self.stack.push(Step::VagabondRepair { player });
            }
            Button::Special => self.special_action(player),
            Button::EndOperations | Button::Organize => {
                unreachable!("bottone della Sera dell'Alleanza nel menu del Giorno")
            }
            Button::ActivateDominance => {
                self.stack.push(Step::ActivateDominance { player });
            }
            Button::TakeDominance => self.stack.push(Step::TakeDominance { player }),
            Button::OpenPath => self.stack.push(Step::OpenPathFrom { player }),
            Button::Codebreakers => self.stack.push(Step::Codebreakers { player }),
            Button::Expose => self.start_exposure(player),
            Button::Mobilize => self.stack.push(Step::Mobilize { player }),
            Button::Train => self.stack.push(Step::Train { player }),
            Button::Craft => {
                self.turn_state.crafted = true;
                self.stack.push(Step::Craft {
                    player,
                    first: true,
                });
            }
            Button::Battle => self.stack.push(Step::BattleClearing { attacker: player }),
            Button::March => {
                // il secondo movimento è facoltativo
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
            Button::Recruit => {
                self.turn_state.recruited = true;
                self.start_placement(player, marquise::Placement::Warrior);
            }
            Button::SpendBird => self.stack.push(Step::SpendBird { player }),
            Button::Build => self.stack.push(Step::MarquiseBuildClearing { player }),
            Button::Overwork => self.stack.push(Step::OverworkCard { player }),
            other => unreachable!("{other:?} non è un'azione del Giorno di questa fazione"),
        }
    }

    /// Estrae l'esito dell'evento casuale in attesa con il RNG della partita.
    pub fn sample_chance(&mut self) -> Result<ChanceOutcome, EngineError> {
        match self.pending() {
            Pending::Chance(Chance::Shuffle { cards }) => {
                let n = *cards;
                Ok(ChanceOutcome::Permutation(self.rng.permutation(n)))
            }
            Pending::Chance(Chance::BattleDice) => Ok(ChanceOutcome::Dice([
                self.rng.below(4) as u8,
                self.rng.below(4) as u8,
            ])),
            Pending::Chance(Chance::RandomCard { cards: n } | Chance::RelicValue { relics: n }) => {
                let n = *n as u64;
                Ok(ChanceOutcome::Index(self.rng.below(n) as usize))
            }
            Pending::Chance(Chance::FirstVagabond) => {
                Ok(ChanceOutcome::Index(self.rng.below(2) as usize))
            }
            Pending::Chance(Chance::MobDie) => {
                let sides = MOB_DIE.len() as u64;
                Ok(ChanceOutcome::Index(self.rng.below(sides) as usize))
            }
            Pending::Chance(
                Chance::SuitMarkers { clearings: n }
                | Chance::Quests { cards: n }
                | Chance::RuinItems { items: n }
                | Chance::Relics { relics: n }
                | Chance::RelicForests { forests: n },
            ) => {
                let n = *n;
                Ok(ChanceOutcome::Permutation(self.rng.permutation(n)))
            }
            Pending::Decision { .. } | Pending::GameOver { .. } => {
                Err(EngineError::NoPendingChance)
            }
        }
    }

    /// Applica l'esito dell'evento casuale in attesa (estratto o iniettato da un log).
    pub fn resolve_chance(&mut self, outcome: ChanceOutcome) -> Result<(), EngineError> {
        let Pending::Chance(chance) = self.pending() else {
            return Err(EngineError::NoPendingChance);
        };
        match (chance, outcome) {
            (Chance::Shuffle { cards }, ChanceOutcome::Permutation(perm))
                if is_permutation(&perm, *cards) =>
            {
                self.deck = perm.iter().map(|&i| self.deck[i]).collect();
                self.stack.pop();
            }
            (Chance::BattleDice, ChanceOutcome::Dice(dice)) if dice.iter().all(|&d| d <= 3) => {
                let Some(Step::BattleRoll {
                    attacker,
                    defender,
                    clearing,
                }) = self.stack.pop()
                else {
                    unreachable!("dadi in attesa senza il passo BattleRoll");
                };
                self.resolve_roll(attacker, defender, clearing, dice);
            }
            (Chance::RandomCard { cards }, ChanceOutcome::Index(i)) if i < *cards => {
                match self.stack.pop() {
                    Some(Step::StealCard {
                        player,
                        from,
                        scores,
                    }) => self.steal_card(player, from, i, scores),
                    Some(Step::DiscardRandom { player }) => {
                        let card = self.players[player].hand.remove(i);
                        self.discard_card(card);
                    }
                    _ => unreachable!("carta a caso in attesa senza il passo che la chiede"),
                }
            }
            (Chance::SuitMarkers { clearings }, ChanceOutcome::Permutation(perm))
                if is_permutation(&perm, *clearings) =>
            {
                let map = Arc::make_mut(&mut self.map);
                for (clearing, &marker) in map.clearings.iter_mut().zip(&perm) {
                    clearing.suit = Some(SUIT_MARKERS[marker]);
                }
                self.stack.pop();
            }
            (Chance::Quests { cards }, ChanceOutcome::Permutation(perm))
                if is_permutation(&perm, *cards) =>
            {
                self.deal_quests(&perm);
                self.stack.pop();
            }
            (Chance::RuinItems { items }, ChanceOutcome::Permutation(perm))
                if is_permutation(&perm, *items) =>
            {
                self.place_ruin_items(&perm);
                self.stack.pop();
            }
            (
                Chance::Relics { relics: n } | Chance::RelicForests { forests: n },
                ChanceOutcome::Permutation(perm),
            ) if is_permutation(&perm, *n) => {
                let Some(Step::Keepers { player, step }) = self.stack.pop() else {
                    unreachable!("reliquie sparse senza il loro passo");
                };
                self.relics_scattered(player, step, &perm);
            }
            (Chance::RelicValue { relics }, ChanceOutcome::Index(i)) if i < *relics => {
                let Some(Step::Keepers { player, step }) = self.stack.pop() else {
                    unreachable!("reliquia scoperta senza il suo passo");
                };
                self.relic_unearthed(player, step, i);
            }
            (Chance::MobDie, ChanceOutcome::Index(i)) if i < MOB_DIE.len() => {
                let Some(Step::MobDie { player }) = self.stack.pop() else {
                    unreachable!("dado della folla senza il suo passo");
                };
                self.mob_rolled(player, MOB_DIE[i]);
            }
            (Chance::FirstVagabond, ChanceOutcome::Index(i)) if i < 2 => {
                let Some(Step::VagabondOrder { first, second }) = self.stack.pop() else {
                    unreachable!("ordine dei Vagabondi fuori dal suo passo");
                };
                let (a, b) = if i == 0 {
                    (first, second)
                } else {
                    (second, first)
                };
                self.stack.extend([
                    Step::VagabondCharacter { player: b },
                    Step::VagabondCharacter { player: a },
                ]);
            }
            _ => return Err(EngineError::InvalidOutcome),
        }
        self.pending = self.advance();
        self.forget_lost_cards();
        Ok(())
    }

    /// Esegue i passi automatici e restituisce il prossimo input richiesto. Il passo che lo
    /// chiede resta in cima alla pila.
    pub(crate) fn advance(&mut self) -> Pending {
        loop {
            // Law 3.1: la vittoria è immediata, anche a metà di un'azione
            if let Some(winner) = self.winner.or_else(|| self.points_winner()) {
                self.winner = Some(winner);
                return Pending::GameOver {
                    winners: self.winners(winner),
                };
            }
            let Some(&step) = self.stack.last() else {
                unreachable!("pila vuota: ogni turno ne prepara un altro");
            };
            match step {
                Step::MoveOrigin { player, optional } => {
                    let origins = self.move_origins(player);
                    if origins.is_empty() {
                        // facoltativo e senza movimenti legali: niente da chiedere
                        self.stack.pop();
                    } else {
                        let question = if optional {
                            Question::OptionalClearing(origins)
                        } else {
                            Question::Clearing(origins)
                        };
                        return Pending::Decision { player, question };
                    }
                }
                Step::MarquisePlace {
                    player,
                    what,
                    placed,
                    ..
                } => {
                    return Pending::Decision {
                        player,
                        question: Question::Clearing(self.placement_options(player, what, &placed)),
                    };
                }
                Step::MarquiseBuildClearing { player } => {
                    return Pending::Decision {
                        player,
                        question: Question::Clearing(self.build_clearings(player)),
                    };
                }
                Step::MarquiseBuildKind { player, clearing } => {
                    let kinds = self.buildable_kinds(player, clearing);
                    return Pending::Decision {
                        player,
                        question: Question::Piece(kinds.into_iter().map(Piece::Building).collect()),
                    };
                }
                Step::MarquisePayWood {
                    player,
                    clearing,
                    left,
                } => {
                    let choices = self.wood_payment_choices(player, clearing, left);
                    if choices.is_empty() {
                        self.stack.pop();
                        self.pay_wood_auto(player, clearing, left);
                    } else {
                        return Pending::Decision {
                            player,
                            question: Question::Clearing(choices),
                        };
                    }
                }
                Step::OverworkCard { player } => {
                    return Pending::Decision {
                        player,
                        question: Question::Card {
                            cards: self.overwork_cards(player),
                            optional: false,
                        },
                    };
                }
                Step::OverworkClearing { player, card } => {
                    return Pending::Decision {
                        player,
                        question: Question::Clearing(self.overwork_clearings(player, card)),
                    };
                }
                Step::FieldHospital {
                    player, clearing, ..
                } => {
                    let cards = self.matching_cards(player, clearing);
                    // Law 6.2.3: serve il Mastio sulla mappa (può essere caduto nella battaglia);
                    // Law V.6.2: e non nella Terra bruciata (Mastio del partner di coalizione)
                    let keep_open = self
                        .keep_clearing(player)
                        .is_some_and(|k| self.can_place(player, k));
                    if cards.is_empty() || !keep_open {
                        self.stack.pop();
                    } else {
                        return Pending::Decision {
                            player,
                            question: Question::Card {
                                cards,
                                optional: true,
                            },
                        };
                    }
                }
                Step::SpendBird { player } => {
                    return Pending::Decision {
                        player,
                        question: Question::Card {
                            cards: self.bird_cards(player),
                            optional: false,
                        },
                    };
                }
                Step::MoveDestination { player, from } => {
                    return Pending::Decision {
                        player,
                        question: Question::Clearing(self.move_destinations(player, from)),
                    };
                }
                Step::MoveCount { player, from, .. } => {
                    // Law 4.2: qualsiasi numero, più di zero, dei propri guerrieri
                    let max = u32::from(self.warriors_at(player, from));
                    return Pending::Decision {
                        player,
                        question: Question::Number { min: 1, max },
                    };
                }
                Step::BattleClearing { attacker } => {
                    return Pending::Decision {
                        player: attacker,
                        question: Question::Clearing(self.battle_clearings(attacker)),
                    };
                }
                Step::BattleDefender { attacker, clearing } => {
                    return Pending::Decision {
                        player: attacker,
                        question: Question::Player(self.battle_defenders(attacker, clearing)),
                    };
                }
                Step::BattleAmbush {
                    attacker,
                    defender,
                    clearing,
                } => {
                    // Esploratori: l'attaccante non subisce imboscate
                    let cards = if self.ignores_ambushes(attacker) {
                        Vec::new()
                    } else {
                        self.matching_ambushes(defender, clearing)
                    };
                    if cards.is_empty() {
                        self.stack.pop();
                        self.stack.push(Step::BattleRoll {
                            attacker,
                            defender,
                            clearing,
                        });
                    } else {
                        // Law 4.3.1: il difensore può giocare un'imboscata
                        return Pending::Decision {
                            player: defender,
                            question: Question::Card {
                                cards,
                                optional: true,
                            },
                        };
                    }
                }
                Step::BattleFoil {
                    attacker,
                    defender,
                    clearing,
                } => {
                    let cards = self.matching_ambushes(attacker, clearing);
                    if cards.is_empty() {
                        self.stack.pop();
                        self.resolve_ambush(attacker, defender, clearing);
                    } else {
                        // Law 4.3.1.I: l'attaccante può sventare con un'altra imboscata
                        return Pending::Decision {
                            player: attacker,
                            question: Question::Card {
                                cards,
                                optional: true,
                            },
                        };
                    }
                }
                Step::BattleRoll {
                    attacker,
                    defender,
                    clearing,
                } => {
                    // Law V.5.2: prima del tiro il difensore può arruolare l'Arbitro
                    let arbiter = self.arbiter_for(attacker, defender, clearing);
                    if let (false, Some(arbiter)) = (self.turn_state.arbiter_offered, arbiter) {
                        self.turn_state.arbiter_offered = true;
                        self.stack.push(Step::VagabondEnlist { defender, arbiter });
                        continue;
                    }
                    if self.offer_bitter([attacker, defender], clearing) {
                        continue;
                    }
                    return Pending::Chance(Chance::BattleDice);
                }
                Step::VagabondEnlist { defender, arbiter } => {
                    return Pending::Decision {
                        player: defender,
                        question: Question::OptionalPlayer(vec![arbiter]),
                    };
                }
                Step::BattleEffects {
                    attacker,
                    defender,
                    clearing,
                    rolled,
                    defender_turn,
                    mods,
                } => {
                    let player = if defender_turn { defender } else { attacker };
                    let cards = self.battle_effect_cards(player, !defender_turn, mods);
                    if cards.is_empty() {
                        self.stack.pop();
                        self.next_battle_effects(
                            attacker,
                            defender,
                            clearing,
                            rolled,
                            defender_turn,
                            mods,
                        );
                    } else {
                        return Pending::Decision {
                            player,
                            question: Question::Card {
                                cards,
                                optional: true,
                            },
                        };
                    }
                }
                Step::RemovePieces {
                    dealer,
                    taker,
                    clearing,
                    left,
                } => {
                    let choices = self.removal_choices(taker, clearing, left);
                    if choices.is_empty() {
                        self.stack.pop();
                        self.remove_pieces_auto(dealer, taker, clearing, left);
                    } else {
                        return Pending::Decision {
                            player: taker,
                            question: Question::Piece(choices),
                        };
                    }
                }
                Step::Craft { player, first } => {
                    let cards = self.craftable(player);
                    if cards.is_empty() {
                        self.stack.pop();
                    } else {
                        return Pending::Decision {
                            player,
                            question: Question::Card {
                                cards,
                                optional: !first,
                            },
                        };
                    }
                }
                Step::CraftPay { player, card, left } => {
                    let suit = self.craft_icon(card, left);
                    let options = self.crafter_clearings(player, suit);
                    // un seme preciso pagabile in una sola radura non si chiede
                    if suit != Suit::Bird && options.len() == 1 {
                        self.stack.pop();
                        self.pay_crafter(player, card, left, options[0]);
                    } else {
                        return Pending::Decision {
                            player,
                            question: Question::Clearing(options),
                        };
                    }
                }
                Step::SuitMarkers => {
                    return Pending::Chance(Chance::SuitMarkers {
                        clearings: self.map.clearings.len(),
                    });
                }
                Step::ShuffleDeck => {
                    return Pending::Chance(Chance::Shuffle {
                        cards: self.deck.len(),
                    });
                }
                Step::ShuffleQuests => {
                    return Pending::Chance(Chance::Quests {
                        cards: vagabond::quests().len(),
                    });
                }
                Step::RuinItems => {
                    // Law 14.3.3: una serie anche per le Centurie senza Vagabondi
                    return Pending::Chance(Chance::RuinItems {
                        items: self.ruins() * self.vagabonds().len().max(1),
                    });
                }
                Step::VagabondOrder { .. } => return Pending::Chance(Chance::FirstVagabond),
                Step::VagabondCharacter { player } => {
                    return Pending::Decision {
                        player,
                        question: Question::Character(self.free_characters()),
                    };
                }
                Step::VagabondRefresh { player, left, from } => {
                    let options = self.vagabond(player).refresh_slots(from);
                    let total: u8 = options.iter().map(|&(_, _, n)| n).sum();
                    if left == 0 || total <= left || options.len() == 1 {
                        // Law 9.4.1: nessuna scelta, si scoprono fino a `left` oggetti
                        self.stack.pop();
                        let v = self.vagabond_mut(player);
                        let mut left = left;
                        for (item, state, n) in options {
                            for _ in 0..n.min(left) {
                                v.flip_up(item, state);
                            }
                            left -= n.min(left);
                        }
                    } else {
                        return Pending::Decision {
                            player,
                            question: Question::Item(vagabond::VagabondState::refresh_choices(
                                &options, left,
                            )),
                        };
                    }
                }
                Step::VagabondMove { player } => {
                    return Pending::Decision {
                        player,
                        question: Question::Clearing(self.vagabond_moves(player)),
                    };
                }
                Step::VagabondStrike { player } => {
                    let targets = self.strike_targets(player);
                    if let [target] = targets[..] {
                        self.stack.pop();
                        self.strike(player, target);
                    } else {
                        return Pending::Decision {
                            player,
                            question: Question::Player(targets),
                        };
                    }
                }
                Step::VagabondAllyMove { player, from, to } => {
                    let allies = self.allies_to_move(player, from, to);
                    match allies[..] {
                        [] => {
                            self.stack.pop();
                        }
                        [ally] => {
                            self.stack.pop();
                            self.stack.push(Step::VagabondAllyCount {
                                player,
                                ally,
                                from,
                                to,
                            });
                        }
                        _ => {
                            return Pending::Decision {
                                player,
                                question: Question::Player(allies),
                            }
                        }
                    }
                }
                Step::VagabondAllyCount {
                    player, ally, from, ..
                } => {
                    return Pending::Decision {
                        player,
                        question: Question::Number {
                            min: 0,
                            max: u32::from(self.common_warriors(ally, from)),
                        },
                    };
                }
                Step::VagabondBattleAlly {
                    player,
                    defender,
                    clearing,
                } => {
                    return Pending::Decision {
                        player,
                        question: Question::OptionalPlayer(
                            self.allies_here(player, clearing, defender),
                        ),
                    };
                }
                Step::VagabondAllyHits { player, left } => {
                    let Some(ally) = self.turn_state.battle_ally else {
                        unreachable!("colpi all'Alleato senza Alleato");
                    };
                    let warriors = self.board[self.pawn(player)].warriors[ally];
                    return Pending::Decision {
                        player,
                        question: Question::Number {
                            min: 0,
                            max: u32::from(left.min(warriors)),
                        },
                    };
                }
                Step::VagabondAllyCheck { player } => {
                    self.stack.pop();
                    self.ally_check(player);
                }
                Step::VagabondSteal { player } => {
                    return Pending::Decision {
                        player,
                        question: Question::Player(self.steal_targets(player)),
                    };
                }
                Step::VagabondImprovise { player, quest } => {
                    let (_, spare) = self.quest_shortfall(player, quest);
                    return Pending::Decision {
                        player,
                        question: Question::Item(
                            spare.into_iter().map(|i| (i, ItemState::READY)).collect(),
                        ),
                    };
                }
                Step::VagabondGlide { player } => {
                    return Pending::Decision {
                        player,
                        question: Question::Clearing(self.glide_targets(player)),
                    };
                }
                Step::VagabondInstigate { player } => {
                    return Pending::Decision {
                        player,
                        question: Question::Player(self.instigate_attackers(player)),
                    };
                }
                Step::VagabondInstigateDefender { player, attacker } => {
                    let clearing = self.pawn(player);
                    return Pending::Decision {
                        player,
                        question: Question::Player(self.battle_defenders(attacker, clearing)),
                    };
                }
                Step::VagabondSwiftStrike {
                    attacker,
                    defender,
                    defender_turn,
                    ..
                } => {
                    return Pending::Decision {
                        player: if defender_turn { defender } else { attacker },
                        question: Question::OptionalItem(vec![(Item::Sword, ItemState::READY)]),
                    };
                }
                Step::VagabondDayLabor { player } => {
                    return Pending::Decision {
                        player,
                        question: Question::Card {
                            cards: self.day_labor_cards(player),
                            optional: false,
                        },
                    };
                }
                Step::VagabondCoalition { player } => {
                    return Pending::Decision {
                        player,
                        question: Question::Player(self.coalition_partners(player)),
                    };
                }
                Step::VagabondDamage { player, left } => {
                    let options = self.vagabond(player).undamaged_slots();
                    let total: u8 = options.iter().map(|&(_, _, n)| n).sum();
                    if total <= left || options.len() == 1 {
                        // nessuna scelta; oltre gli oggetti integri i colpi si ignorano (9.2.7)
                        self.stack.pop();
                        let v = self.vagabond_mut(player);
                        let mut left = left;
                        let mut damaged = 0;
                        for (item, state, n) in options {
                            for _ in 0..n.min(left) {
                                v.damage(item, state);
                                damaged += 1;
                            }
                            left -= n.min(left);
                        }
                        self.turn_state.item_hits += damaged;
                    } else {
                        return Pending::Decision {
                            player,
                            question: Question::Item(
                                options.iter().map(|&(i, s, _)| (i, s)).collect(),
                            ),
                        };
                    }
                }
                Step::VagabondQuest { player } => {
                    let options = self.completable_quests(player);
                    if let [quest] = options[..] {
                        self.stack.pop();
                        self.start_quest(player, quest);
                    } else {
                        return Pending::Decision {
                            player,
                            question: Question::Quest(options),
                        };
                    }
                }
                Step::VagabondQuestReward { player, .. } => {
                    return Pending::Decision {
                        player,
                        question: Question::Buttons(vec![Button::QuestScore, Button::QuestDraw]),
                    };
                }
                Step::VagabondAid { player } => {
                    let targets = self.factions_here(player);
                    if let [target] = targets[..] {
                        self.stack.pop();
                        self.stack.push(Step::VagabondAidCard { player, target });
                    } else {
                        return Pending::Decision {
                            player,
                            question: Question::Player(targets),
                        };
                    }
                }
                Step::VagabondAidCard { player, target } => {
                    let cards = self.matching_cards(player, self.pawn(player));
                    if let ([card], false) = (&cards[..], self.guessed_hand(player)) {
                        let card = *card;
                        self.stack.pop();
                        self.give_aid_card(player, target, card);
                        self.stack.push(Step::VagabondAidExhaust { player, target });
                    } else {
                        return Pending::Decision {
                            player,
                            question: Question::Card {
                                cards,
                                optional: false,
                            },
                        };
                    }
                }
                Step::VagabondAidExhaust { player, target } => {
                    let items = self.vagabond(player).ready_slots();
                    if let [(item, _, _)] = items[..] {
                        self.stack.pop();
                        self.vagabond_mut(player).exhaust(item);
                        self.count_aid(player, target);
                        self.stack.push(Step::VagabondAidTake { player, target });
                    } else {
                        return Pending::Decision {
                            player,
                            question: Question::Item(
                                items.iter().map(|&(i, s, _)| (i, s)).collect(),
                            ),
                        };
                    }
                }
                Step::VagabondExplore { player } => {
                    let items = self.explore_options(player);
                    if items.is_empty() {
                        self.stack.pop();
                    } else {
                        return Pending::Decision {
                            player,
                            question: Question::OptionalItem(items),
                        };
                    }
                }
                Step::VagabondAidTake { player, target } => {
                    let items = self.aid_items(target);
                    if items.is_empty() {
                        self.stack.pop();
                    } else {
                        return Pending::Decision {
                            player,
                            question: Question::OptionalItem(items),
                        };
                    }
                }
                Step::VagabondStrikePiece { player, target } => {
                    return Pending::Decision {
                        player,
                        question: Question::Piece(self.strike_pieces(player, target)),
                    };
                }
                Step::VagabondRepair { player } => {
                    let options = self.vagabond(player).damaged_slots();
                    if let [(item, state, _)] = options[..] {
                        self.stack.pop();
                        self.vagabond_mut(player).repair(item, state);
                    } else {
                        return Pending::Decision {
                            player,
                            question: Question::Item(
                                options.iter().map(|&(i, s, _)| (i, s)).collect(),
                            ),
                        };
                    }
                }
                Step::VagabondSlip { player } => {
                    return Pending::Decision {
                        player,
                        question: Question::OptionalClearing(self.slip_options(player)),
                    };
                }
                Step::VagabondCapacity { player } => {
                    let v = self.vagabond(player);
                    let options = v.carried_slots();
                    let carried: usize = options.iter().map(|&(_, _, n)| usize::from(n)).sum();
                    let over = carried.saturating_sub(v.item_limit());
                    if over == 0 {
                        self.stack.pop();
                    } else if options.len() == 1 {
                        // un solo tipo di oggetto: si tolgono quelli di troppo senza chiedere
                        self.stack.pop();
                        let (item, state, _) = options[0];
                        for _ in 0..over {
                            self.vagabond_mut(player).remove_item(item, state);
                        }
                    } else {
                        return Pending::Decision {
                            player,
                            question: Question::Item(
                                options.iter().map(|&(i, s, _)| (i, s)).collect(),
                            ),
                        };
                    }
                }
                Step::VagabondForest { player } => {
                    return Pending::Decision {
                        player,
                        question: Question::Clearing(self.forest_nodes()),
                    };
                }
                Step::DealStartingHands => {
                    self.stack.pop();
                    // Law 5.1.3: ogni giocatore pesca tre carte (il giocatore 0 per primo)
                    for player in (0..self.players.len()).rev() {
                        self.stack.push(Step::Draw {
                            player,
                            n: STARTING_HAND,
                        });
                    }
                }
                Step::SetupFactions => {
                    self.stack.pop();
                    let mut order: Vec<(char, usize)> = (0..self.players.len())
                        .filter_map(|p| Some((self.players[p].faction.setup_letter()?, p)))
                        .collect();
                    order.sort_unstable();
                    // in pila in ordine inverso: la prima lettera in cima
                    let vagabonds = self.vagabonds();
                    for &(_, player) in order.iter().rev() {
                        if let [first, second] = vagabonds[..] {
                            // Law 9.7.1: l'ordine dei due Vagabondi è casuale
                            if player == second {
                                continue;
                            }
                            if player == first {
                                self.stack.push(Step::VagabondOrder { first, second });
                                continue;
                            }
                        }
                        self.stack.push(match self.players[player].faction {
                            Faction::Marquise => Step::MarquiseKeep { player },
                            Faction::Eyrie => Step::EyrieCorner { player },
                            // Law 8.3.4: tre carte coperte nei Sostenitori
                            Faction::Alliance => Step::SupporterDraw {
                                player,
                                n: alliance::STARTING_SUPPORTERS,
                            },
                            Faction::Vagabond => Step::VagabondCharacter { player },
                            Faction::Lizard => Step::Lizard {
                                player,
                                step: LizardStep::Corner,
                            },
                            Faction::Riverfolk => Step::Riverfolk {
                                player,
                                step: RiverfolkStep::Setup {
                                    left: riverfolk::STARTING_WARRIORS,
                                },
                            },
                            Faction::Duchy => Step::Duchy {
                                player,
                                step: DuchyStep::Corner,
                            },
                            Faction::Corvid => Step::Corvid {
                                player,
                                step: CorvidStep::Scatter { suit: Suit::Fox },
                            },
                            Faction::Hundreds => Step::Hundreds {
                                player,
                                step: HundredsStep::Corner,
                            },
                            Faction::Keepers => Step::Keepers {
                                player,
                                step: KeepersStep::ScatterRelics,
                            },
                            Faction::Generic => unreachable!("Generic non ha setup"),
                        });
                    }
                }
                Step::EyrieCorner { player } => {
                    let options = self.corner_options(player);
                    if let [only] = options.as_slice() {
                        self.stack.pop();
                        self.place_eyrie_start(player, *only);
                        self.stack.push(Step::EyrieLeader { player });
                    } else {
                        return Pending::Decision {
                            player,
                            question: Question::Clearing(options),
                        };
                    }
                }
                Step::DecreeAdd {
                    player,
                    first,
                    bird_added,
                } => {
                    let cards = self.decree_add_options(player, bird_added);
                    if cards.is_empty() {
                        self.stack.pop();
                    } else {
                        return Pending::Decision {
                            player,
                            question: Question::Card {
                                cards,
                                optional: !first,
                            },
                        };
                    }
                }
                Step::DecreeAddColumn { player, .. } => {
                    return Pending::Decision {
                        player,
                        question: Question::Column(DECREE_COLUMNS.to_vec()),
                    };
                }
                Step::DecreeResolve {
                    player,
                    column,
                    used,
                    offered,
                } => {
                    let remaining = self.decree_remaining(player, column, used);
                    let finished = remaining.iter().all(|&n| n == 0);
                    if finished && column.next().is_some() {
                        // colonna finita: si passa alla successiva
                        self.stack.pop();
                        self.stack.push(Step::DecreeResolve {
                            player,
                            column: column.next().unwrap_or(column),
                            used: [0; 4],
                            offered,
                        });
                    } else if !offered && self.decree_menu(player, column, used).len() > 1 {
                        // il gioco offre le abilità del Giorno prima di ogni carta, prima del
                        // Tumulto e a Decreto finito
                        return Pending::Decision {
                            player,
                            question: Question::Buttons(self.decree_menu(player, column, used)),
                        };
                    } else if finished {
                        self.stack.pop();
                    } else {
                        let suits = self.decree_suits(player, column, remaining);
                        if suits.is_empty() {
                            // Law 7.7: una carta non si può risolvere
                            self.stack.pop();
                            self.turmoil(player);
                        } else {
                            return Pending::Decision {
                                player,
                                question: Question::Suit(suits),
                            };
                        }
                    }
                }
                Step::TaxCollector { player } => {
                    return Pending::Decision {
                        player,
                        question: Question::Clearing(self.own_warrior_clearings(player)),
                    };
                }
                Step::OpenPathFrom { player } => {
                    return Pending::Decision {
                        player,
                        question: Question::Clearing(self.closed_path_ends(player, None)),
                    };
                }
                Step::OpenPathTo { player, from } => {
                    return Pending::Decision {
                        player,
                        question: Question::Clearing(self.closed_path_ends(player, Some(from))),
                    };
                }
                Step::Favor { player, left } => {
                    let options = self.favor_options(player, left);
                    if let [c] = options[..] {
                        self.stack.pop();
                        self.favor_clearing(player, left, c);
                    } else if options.is_empty() {
                        self.stack.pop();
                    } else {
                        return Pending::Decision {
                            player,
                            question: Question::Clearing(options),
                        };
                    }
                }
                Step::Codebreakers { player } => {
                    return Pending::Decision {
                        player,
                        question: Question::Player(self.others(player)),
                    };
                }
                Step::OpenPathCard { player, .. } => {
                    return Pending::Decision {
                        player,
                        question: Question::Card {
                            cards: self.players[player].hand.clone(),
                            optional: false,
                        },
                    };
                }
                Step::DecreeTarget {
                    player,
                    action,
                    suit,
                } => {
                    return Pending::Decision {
                        player,
                        question: Question::Clearing(self.decree_targets(player, action, suit)),
                    };
                }
                Step::EyrieNewRoost { player } => {
                    let options = self.new_roost_options(player);
                    if options.is_empty() {
                        self.stack.pop();
                    } else {
                        return Pending::Decision {
                            player,
                            question: Question::Clearing(options),
                        };
                    }
                }
                Step::EyrieLeader { player } => {
                    return Pending::Decision {
                        player,
                        question: Question::Leader(self.eyrie(player).available.clone()),
                    };
                }
                Step::MarquiseKeep { player } => {
                    return Pending::Decision {
                        player,
                        question: Question::Clearing(self.keep_options()),
                    };
                }
                Step::MarquiseStartingBuilding { player, keep, .. } => {
                    return Pending::Decision {
                        player,
                        question: Question::Clearing(self.starting_building_options(keep)),
                    };
                }
                Step::Draw { player, n } => {
                    if n == 0 || (self.deck.is_empty() && self.discard.is_empty()) {
                        // mazzo e scarti vuoti: la Law non prevede altro, non si pesca
                        self.stack.pop();
                    } else if self.deck.is_empty() {
                        self.reshuffle();
                    } else {
                        self.draw_one(player);
                        self.stack.pop();
                        self.stack.push(Step::Draw { player, n: n - 1 });
                        if self.deck.is_empty() && !self.discard.is_empty() && !self.delayed_refill
                        {
                            // Law 2.1: il rimescolamento è immediato
                            self.reshuffle();
                        }
                    }
                }
                Step::SupporterDraw { player, n } => {
                    if n == 0 || (self.deck.is_empty() && self.discard.is_empty()) {
                        self.stack.pop();
                    } else if self.deck.is_empty() {
                        self.reshuffle();
                    } else {
                        let card = self.deck.remove(0);
                        self.stack.pop();
                        self.stack.push(Step::SupporterDraw { player, n: n - 1 });
                        self.gain_supporter(player, card);
                        if self.deck.is_empty() && !self.discard.is_empty() && !self.delayed_refill
                        {
                            // Law 2.1: il rimescolamento è immediato
                            self.reshuffle();
                        }
                    }
                }
                Step::MilitaryOperations { player, left } => {
                    let menu = self.military_operations(player);
                    if left == 0 || menu.len() == 1 {
                        self.stack.pop();
                    } else {
                        return Pending::Decision {
                            player,
                            question: Question::Buttons(menu),
                        };
                    }
                }
                Step::Outrage {
                    player,
                    alliance,
                    clearing,
                } => {
                    let cards = self.outrage_choices(player, clearing);
                    if cards.is_empty() {
                        self.stack.pop();
                        self.outrage_auto(player, alliance, clearing);
                    } else {
                        return Pending::Decision {
                            player,
                            question: Question::Card {
                                cards,
                                optional: false,
                            },
                        };
                    }
                }
                Step::DiscardSupporters { player } => {
                    let cards = self.excess_supporters(player);
                    if cards.is_empty() {
                        self.stack.pop();
                        self.discard_supporters_auto(player);
                    } else {
                        return Pending::Decision {
                            player,
                            question: Question::Card {
                                cards,
                                optional: false,
                            },
                        };
                    }
                }
                Step::AllianceDraw { player } => {
                    self.stack.pop();
                    let n = self.alliance_evening_draw(player);
                    self.stack.push(Step::Draw { player, n });
                }
                Step::AllianceRecruit { player } => {
                    return Pending::Decision {
                        player,
                        question: Question::Clearing(self.alliance_recruit_options(player)),
                    };
                }
                Step::Organize { player } => {
                    return Pending::Decision {
                        player,
                        question: Question::Clearing(self.organize_options(player)),
                    };
                }
                Step::Mobilize { player } => {
                    return Pending::Decision {
                        player,
                        question: Question::Card {
                            cards: self.players[player].hand.clone(),
                            optional: false,
                        },
                    };
                }
                Step::Train { player } => {
                    return Pending::Decision {
                        player,
                        question: Question::Card {
                            cards: self.train_cards(player),
                            optional: false,
                        },
                    };
                }
                Step::AllianceRevolt { player } => {
                    let options = self.revolt_options(player);
                    if options.is_empty() {
                        self.stack.pop();
                    } else {
                        return Pending::Decision {
                            player,
                            question: Question::OptionalClearing(options),
                        };
                    }
                }
                Step::AllianceSpread { player } => {
                    let options = self.spread_options(player);
                    if options.is_empty() {
                        self.stack.pop();
                    } else {
                        return Pending::Decision {
                            player,
                            question: Question::OptionalClearing(options),
                        };
                    }
                }
                Step::Revolt { player, clearing } => {
                    self.stack.pop();
                    self.revolt(player, clearing);
                }
                Step::Sympathize { player, clearing } => {
                    self.stack.pop();
                    self.place_sympathy(player, clearing);
                }
                Step::SpendSupporters {
                    player,
                    clearing,
                    left,
                } => {
                    let cards = self.supporter_choices(player, clearing, left);
                    if cards.is_empty() {
                        self.stack.pop();
                        self.spend_supporters_auto(player, clearing, left);
                    } else {
                        return Pending::Decision {
                            player,
                            question: Question::Card {
                                cards,
                                optional: false,
                            },
                        };
                    }
                }
                Step::DiscardDown { player } => {
                    if self.players[player].hand.len() <= HAND_LIMIT {
                        self.stack.pop();
                    } else {
                        return Pending::Decision {
                            player,
                            question: Question::Card {
                                cards: self.players[player].hand.clone(),
                                optional: false,
                            },
                        };
                    }
                }
                Step::Turn => {
                    self.stack.pop();
                    // Law 4.1.1: i pezzi di crafting si riattivano a ogni turno
                    for c in &mut self.board {
                        c.crafters_used = [0; MAX_PLAYERS];
                    }
                    self.turn_state = TurnState {
                        actions: self.players[self.current].faction.daylight_actions(),
                        ..TurnState::default()
                    };
                    // Law 1.4.1: Alba, Giorno, Sera (in pila in ordine inverso); Law 1.4.2: gli
                    // effetti "a inizio" di una fase vengono prima di tutto il resto
                    self.stack.extend([
                        Step::EndTurn,
                        Step::Evening,
                        Step::EveningStart,
                        Step::Daylight,
                        Step::DaylightStart,
                        Step::Birdsong,
                        Step::BirdsongStart,
                    ]);
                }
                Step::BirdsongStart => {
                    self.stack.pop();
                    // Law 3.3.1: il Dominio si controlla all'inizio dell'Alba. Law 1.1.3: con
                    // gli altri effetti "a inizio Alba" l'ordine lo sceglie chi è di turno, e
                    // vincere prima non gli toglie nulla (come nel gioco digitale)
                    if self.dominance_win(self.current) {
                        self.winner = Some(self.current);
                    } else {
                        // Law 11.2.6: i servizi della Compagnia dopo gli altri effetti "a inizio
                        // Alba" (in pila in ordine inverso)
                        self.offer_services(self.current);
                        self.birdsong_start(self.current);
                    }
                }
                Step::DaylightStart => {
                    self.stack.pop();
                    self.turn_state.daylight = true;
                    self.daylight_start(self.current);
                }
                Step::EveningStart => {
                    self.stack.pop();
                    self.evening_start(self.current);
                }
                Step::CommandWarren { player } => {
                    let options = self.battle_clearings(player);
                    if options.is_empty() {
                        self.stack.pop();
                    } else {
                        return Pending::Decision {
                            player,
                            question: Question::OptionalClearing(options),
                        };
                    }
                }
                Step::BirdsongCards { player } => {
                    let menu = self.birdsong_menu(player);
                    if menu.len() == 1 {
                        self.stack.pop();
                    } else {
                        return Pending::Decision {
                            player,
                            question: Question::Buttons(menu),
                        };
                    }
                }
                Step::StandAndDeliver { player } => {
                    return Pending::Decision {
                        player,
                        question: Question::Player(self.stand_and_deliver_targets(player)),
                    };
                }
                Step::StealCard { from, .. } => {
                    return Pending::Chance(Chance::RandomCard {
                        cards: self.players[from].hand.len(),
                    });
                }
                Step::DiscardRandom { player } => {
                    let cards = self.players[player].hand.len();
                    if cards == 0 {
                        self.stack.pop();
                    } else {
                        return Pending::Chance(Chance::RandomCard { cards });
                    }
                }
                Step::Lizard { player, step } => {
                    let question = self.lizard_question(player, step);
                    if let Some(decision) = self.ask(player, question) {
                        return decision;
                    }
                }
                Step::Riverfolk { player, step } => {
                    let question = self.riverfolk_question(player, step);
                    if let Some(decision) = self.ask(player, question) {
                        return decision;
                    }
                }
                Step::Duchy { player, step } => {
                    let question = self.duchy_question(player, step);
                    if let Some(decision) = self.ask(player, question) {
                        return decision;
                    }
                }
                Step::Corvid { player, step } => {
                    let question = self.corvid_question(player, step);
                    if let Some(decision) = self.ask(player, question) {
                        return decision;
                    }
                }
                Step::Hundreds { player, step } => {
                    let question = self.hundreds_question(player, step);
                    if let Some(decision) = self.ask(player, question) {
                        return decision;
                    }
                }
                Step::Keepers { player, step } => {
                    if let Some(chance) = self.keepers_chance(player, step) {
                        return Pending::Chance(chance);
                    }
                    let question = self.keepers_question(player, step);
                    if let Some(decision) = self.ask(player, question) {
                        return decision;
                    }
                }
                Step::MobDie { player } => {
                    if self.mobs_can_spread(player) {
                        return Pending::Chance(Chance::MobDie);
                    }
                    self.stack.pop();
                }
                Step::Crossing { player, .. } => {
                    return Pending::Decision {
                        player,
                        question: Question::Buttons(vec![Button::TakeFerry, Button::Swim]),
                    };
                }
                Step::BetterBurrowBank { player } => {
                    return Pending::Decision {
                        player,
                        question: Question::Player(self.others(player)),
                    };
                }
                Step::Birdsong => {
                    self.stack.pop();
                    let player = self.current;
                    // le abilità dell'Alba si offrono anche dopo i passi di fazione
                    self.stack.push(Step::BirdsongCards { player });
                    if self.players[player].faction == Faction::Marquise {
                        // Law 6.4: un legno per segheria
                        self.start_placement(player, marquise::Placement::Wood);
                    }
                    self.expansion_birdsong(player);
                    if self.players[player].faction == Faction::Alliance {
                        // Law 8.4: prima le Rivolte, poi Diffondere la Simpatia
                        self.stack.extend([
                            Step::AllianceSpread { player },
                            Step::BirdsongCards { player },
                            Step::AllianceRevolt { player },
                        ]);
                    }
                    if self.players[player].faction == Faction::Vagabond {
                        // Law 9.4: Refresh, poi Slip (in pila in ordine inverso)
                        let left = self.vagabond(player).refresh_budget();
                        self.stack.extend([
                            Step::VagabondSlip { player },
                            Step::BirdsongCards { player },
                            Step::VagabondRefresh {
                                player,
                                left,
                                from: 0,
                            },
                        ]);
                    }
                    if self.players[player].faction == Faction::Eyrie {
                        // Law 7.4: Emergenza, Decreto, nuovo posatoio (in pila in ordine inverso)
                        self.stack.extend([
                            Step::EyrieNewRoost { player },
                            Step::BirdsongCards { player },
                            Step::DecreeAdd {
                                player,
                                first: true,
                                bird_added: false,
                            },
                        ]);
                        if self.players[player].hand.is_empty() {
                            self.stack.extend([
                                Step::BirdsongCards { player },
                                Step::Draw { player, n: 1 },
                            ]);
                        }
                    }
                    // le carte "in Alba" si usano quando si vuole (Law 1.1.3: sceglie chi è di
                    // turno; Law 1.4.1 fissa solo "all'inizio di"): prima, fra e dopo i passi di
                    // fazione, come nel gioco (oracolo 6e0999a1). Fra i passi non si interrompe
                    // un'azione (Law 1.4.2)
                    self.stack.push(Step::BirdsongCards { player });
                }
                Step::Evening => {
                    self.stack.pop();
                    let player = self.current;
                    let base = self.stack.len();
                    if self.players[player].faction == Faction::Marquise {
                        // Law 6.6: pesca 1 più i bonus scoperti, poi scarta fino a cinque
                        let n = self.marquise_evening_draw();
                        self.stack
                            .extend([Step::DiscardDown { player }, Step::Draw { player, n }]);
                    }
                    if self.players[player].faction == Faction::Eyrie {
                        // Law 7.6: punti del tracciato dei posatoi, pesca, scarto fino a cinque
                        let vp = self.roost_vp(player);
                        self.score(player, vp);
                        let n = self.eyrie_evening_draw(player);
                        self.stack
                            .extend([Step::DiscardDown { player }, Step::Draw { player, n }]);
                    }
                    if self.players[player].faction == Faction::Vagabond {
                        // Law 9.6: Riposo nella foresta, pesca una più una per X sul
                        // tracciato, scarto fino a cinque, limite degli oggetti
                        let v = self.vagabond_mut(player);
                        if v.pawn.is_some_and(|node| node >= MAX_CLEARINGS) {
                            v.rest();
                        }
                        let n = 1 + v.on_track(Item::Goldstack);
                        self.stack.extend([
                            Step::VagabondCapacity { player },
                            Step::DiscardDown { player },
                            Step::Draw { player, n },
                        ]);
                    }
                    self.expansion_evening(player);
                    if self.players[player].faction == Faction::Alliance {
                        // Law 8.6: Operazioni Militari, poi pesca e scarto fino a cinque. La
                        // pesca si conta dopo le operazioni (le Basi possono cambiare)
                        let left = self.officers(player);
                        self.stack.extend([
                            Step::DiscardDown { player },
                            Step::AllianceDraw { player },
                            Step::MilitaryOperations { player, left },
                        ]);
                    }
                    self.offer_last_exposure(player, base);
                }
                Step::Daylight => {
                    return Pending::Decision {
                        player: self.current,
                        question: Question::Buttons(self.daylight_buttons(self.current)),
                    };
                }
                Step::ActivateDominance { player } => {
                    return Pending::Decision {
                        player,
                        question: Question::Card {
                            cards: self.dominance_in_hand(player),
                            optional: false,
                        },
                    };
                }
                Step::TakeDominance { player } => {
                    return Pending::Decision {
                        player,
                        question: Question::Card {
                            cards: self.takeable_dominance(player),
                            optional: false,
                        },
                    };
                }
                Step::SpendForDominance { player, target } => {
                    return Pending::Decision {
                        player,
                        question: Question::Card {
                            cards: self.spendable_for(player, target),
                            optional: false,
                        },
                    };
                }
                Step::EndTurn => {
                    self.stack.pop();
                    self.pass_point(self.current);
                    self.current = (self.current + 1) % self.players.len();
                    if self.current == 0 {
                        self.turn += 1;
                    }
                    self.stack.push(Step::Turn);
                }
            }
        }
    }

    /// Decisione di un passo di fazione. Con una sola risposta possibile non si chiede: si
    /// applica subito, e la rete non impara da scelte obbligate.
    fn ask(&mut self, player: usize, question: Option<Question>) -> Option<Pending> {
        let question = question?;
        let answers = question.answers();
        // con altre carte in mano potrebbe avere altre risposte
        let open = self.guessed_hand(player) && answers[..] != [Action::Pass];
        if let ([only], false) = (&answers[..], open) {
            let only = *only;
            let step = self.stack.pop();
            match step {
                Some(Step::Lizard { player, step }) => self.lizard_apply(player, step, only),
                Some(Step::Riverfolk { player, step }) => self.riverfolk_apply(player, step, only),
                Some(Step::Duchy { player, step }) => self.duchy_apply(player, step, only),
                Some(Step::Corvid { player, step }) => self.corvid_apply(player, step, only),
                Some(Step::Hundreds { player, step }) => self.hundreds_apply(player, step, only),
                Some(Step::Keepers { player, step }) => self.keepers_apply(player, step, only),
                _ => unreachable!("domanda di fazione senza il passo che la chiede"),
            }
            return None;
        }
        Some(Pending::Decision { player, question })
    }

    /// La mano di `player` è un'ipotesi (`table_viewer`)?
    pub(crate) fn guessed_hand(&self, player: usize) -> bool {
        self.table_viewer.is_some_and(|viewer| viewer != player)
    }

    /// Una carta giocata va dalla mano agli scarti; una carta Dominio invece resta
    /// disponibile vicino alla mappa (Law 3.3.3).
    pub(crate) fn play_card(&mut self, player: usize, card: CardId) {
        self.players[player].hand.retain(|&c| c != card);
        self.discard_card(card);
    }

    /// Dopo il lato dell'attaccante tocca al difensore; poi si contano i colpi.
    fn next_battle_effects(
        &mut self,
        attacker: usize,
        defender: usize,
        clearing: usize,
        rolled: [u8; 2],
        defender_turn: bool,
        mods: BattleMods,
    ) {
        // Law V.9.2: finiti i suoi effetti, il Ronin può aggiungere il Colpo rapido
        let player = if defender_turn { defender } else { attacker };
        if self.can_swift_strike(player) {
            self.stack.push(Step::VagabondSwiftStrike {
                attacker,
                defender,
                clearing,
                rolled,
                defender_turn,
                mods,
            });
        } else {
            self.after_battle_effects(attacker, defender, clearing, rolled, defender_turn, mods);
        }
    }

    fn after_battle_effects(
        &mut self,
        attacker: usize,
        defender: usize,
        clearing: usize,
        rolled: [u8; 2],
        defender_turn: bool,
        mods: BattleMods,
    ) {
        if defender_turn {
            self.finish_battle(attacker, defender, clearing, rolled, mods);
        } else {
            self.stack.push(Step::BattleEffects {
                attacker,
                defender,
                clearing,
                rolled,
                defender_turn: true,
                mods,
            });
        }
    }

    /// Carta spesa o scartata. Law 10.2.6: con il Culto delle Lucertole in gioco va nelle Anime
    /// Perdute, anche se è un Dominio.
    pub(crate) fn discard_card(&mut self, card: CardId) {
        match self.seat_of(Faction::Lizard) {
            Some(cult) => self.lizard_mut(cult).lost_souls.push(card),
            None => self.put_on_discard_pile(card),
        }
    }

    /// Law 3.3.3: una carta Dominio scartata diventa disponibile invece di andare negli scarti.
    pub(crate) fn put_on_discard_pile(&mut self, card: CardId) {
        if self.cards.cards[usize::from(card)].dominance {
            self.available_dominance.push(card);
        } else {
            self.discard.push(card);
        }
    }

    /// Pesca la carta in cima al mazzo (non vuoto).
    fn draw_one(&mut self, player: usize) {
        let card = self.deck.remove(0);
        self.players[player].hand.push(card);
    }

    /// Law 2.1: gli scarti diventano il mazzo, da mescolare (evento casuale `Shuffle`).
    /// L'ordine prima della permutazione è quello degli scarti, dal più vecchio.
    pub(crate) fn reshuffle(&mut self) {
        self.deck = std::mem::take(&mut self.discard);
        self.stack.push(Step::ShuffleDeck);
    }
}

fn is_permutation(perm: &[usize], n: usize) -> bool {
    let mut seen = vec![false; n];
    perm.len() == n
        && perm
            .iter()
            .all(|&i| i < n && !std::mem::replace(&mut seen[i], true))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::game;

    #[test]
    fn empty_deck_reshuffles_the_discard_pile_mid_draw() {
        // Law 2.1
        let mut g = game(2);
        let moved: Vec<CardId> = g.deck.drain(1..).collect();
        g.discard.extend(&moved);
        g.start(Step::Draw { player: 0, n: 2 });
        // pescata l'ultima carta, gli scarti diventano il mazzo e si mescolano subito
        assert!(g.discard.is_empty());
        assert_eq!(
            g.pending(),
            &Pending::Chance(Chance::Shuffle { cards: moved.len() })
        );
        let identity = (0..moved.len()).collect();
        g.resolve_chance(ChanceOutcome::Permutation(identity))
            .unwrap();
        assert_eq!(g.hand(0).len(), 5);
        assert_eq!(g.hand(0)[4], moved[0]);
        assert_eq!(g.deck(), &moved[1..]);
        assert_eq!(g.legal_actions(), vec![Action::Button(0)]);
    }

    #[test]
    fn a_delayed_refill_shuffles_the_discard_pile_at_the_next_draw() {
        // come il gioco digitale (T4.7), non come la Law 2.1: a mazzo vuoto si aspetta la
        // pescata successiva, e nel nuovo mazzo entrano anche le carte scartate nel frattempo
        let mut g = game(2);
        g.delayed_refill = true;
        let mut moved: Vec<CardId> = g.deck.drain(1..).collect();
        g.discard.extend(&moved);
        g.start(Step::Draw { player: 0, n: 1 });
        assert!(g.deck.is_empty());
        assert_eq!(g.discard, moved);
        assert_eq!(g.legal_actions(), vec![Action::Button(0)]);
        let late = g.hand(0)[0];
        g.players[0].hand.retain(|&c| c != late);
        g.discard.push(late);
        moved.push(late);
        g.start(Step::Draw { player: 0, n: 1 });
        assert!(g.discard.is_empty());
        assert_eq!(
            g.pending(),
            &Pending::Chance(Chance::Shuffle { cards: moved.len() })
        );
        let identity = (0..moved.len()).collect();
        g.resolve_chance(ChanceOutcome::Permutation(identity))
            .unwrap();
        assert_eq!(*g.hand(0).last().unwrap(), moved[0]);
        assert_eq!(g.deck(), &moved[1..]);
    }

    #[test]
    fn nothing_to_draw_when_deck_and_discard_are_empty() {
        let mut g = game(2);
        g.deck.clear();
        g.start(Step::Draw { player: 0, n: 2 });
        assert_eq!(g.hand(0).len(), 3);
        assert_eq!(g.legal_actions(), vec![Action::Button(0)]);
    }

    #[test]
    fn discard_down_to_five_cards_of_your_choice() {
        // Law 6.6
        let mut g = game(2);
        g.start(Step::DiscardDown { player: 0 });
        // tre carte: nessuna domanda
        assert_eq!(g.legal_actions(), vec![Action::Button(0)]);
        g.start(Step::Draw { player: 0, n: 4 });
        g.start(Step::DiscardDown { player: 0 });
        let hand = g.hand(0).to_vec();
        // obbligatorio: niente Pass
        assert_eq!(
            g.legal_actions(),
            hand.iter().map(|&c| Action::Card(c)).collect::<Vec<_>>()
        );
        g.apply(Action::Card(hand[6])).unwrap();
        g.apply(Action::Card(hand[0])).unwrap();
        assert_eq!(g.hand(0), &hand[1..6]);
        assert_eq!(g.discard(), &[hand[6], hand[0]]);
        assert_eq!(g.legal_actions(), vec![Action::Button(0)]);
    }
}
