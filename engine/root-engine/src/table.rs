//! Partita seguita a un tavolo vero (PLAN.md T6.2). Chi assiste `viewer` non vede le mani altrui,
//! il mazzo, i Sostenitori e i complotti coperti; il motore invece ha bisogno di uno stato
//! completo. `Table` tiene una partita plausibile e la corregge quando una carta si scopre.
//!
//! Dopo un evento il motore va avanti da solo finché non serve una decisione, e la strada può
//! dipendere da carte che qui sono inventate: con un'altra mano il difensore avrebbe potuto
//! giocare un'imboscata. Perciò l'evento si ripete in tanti mondi che `viewer` non distingue
//! (`variations`); i modi diversi in cui il tavolo può apparire sono i punti (`Point`), con dentro
//! tutte le risposte possibili in almeno un mondo. Chi rinuncia a una scelta facoltativa al tavolo
//! non dice niente: il punto dopo la rinuncia è sempre fra quelli proposti.

use std::collections::BTreeMap;

use crate::cards::CardId;
use crate::correct::Correction;
use crate::encoding::Observation;
use crate::factions::corvid::{CorvidStep, PLOTS};
use crate::factions::hundreds::HundredsStep;
use crate::factions::Faction;
use crate::map::Suit;
use crate::rng::Rng;
use crate::rules::knowledge::{bit, cards_in, CardSet, Zone};
use crate::state::{
    Action, Button, Chance, ChanceOutcome, EngineError, GameState, Pending, Question, Step,
};

/// Mondi a caso provati a ogni evento, oltre a quelli scelti (`Table::variations`).
const SAMPLES: usize = 32;
/// E quando quello che è successo non si trova: circa un decimo di secondo.
const MANY_SAMPLES: usize = 20_000;

/// Quello che è appena successo al tavolo.
#[derive(Clone, Debug)]
enum Event {
    /// Niente: si parte da qui.
    Start,
    /// Indice nello spazio delle azioni, uguale in ogni mondo.
    Action(usize),
    Chance(ChanceOutcome),
}

/// Come appare la partita a `viewer`, senza il tipo delle carte ancora da riconoscere.
#[derive(Clone, Debug, PartialEq)]
struct Appearance {
    seen: Observation,
    unknown: Vec<Zone>,
    /// I passi in corso, senza le carte: dicono quello che `seen` riassume, per esempio quante
    /// carte restano da pescare dopo aver rimescolato.
    steps: Vec<Step>,
}

/// Un modo in cui il tavolo può apparire dopo l'ultimo evento.
#[derive(Clone, Debug)]
pub struct Point {
    /// Una partita che a `viewer` appare così; le carte nascoste sono inventate.
    pub state: GameState,
    /// Carte appena scoperte di cui il tavolo deve ancora dire il tipo.
    pub unknown: Vec<(Zone, CardId)>,
    /// Da qui si va avanti solo con un evento: nessuno può rinunciare in silenzio.
    pub last: bool,
    /// Per ogni risposta possibile, una partita uguale a `state` per `viewer` in cui è legale.
    answers: BTreeMap<usize, GameState>,
    appearance: Appearance,
    /// Il mondo prima dell'evento.
    world: GameState,
}

impl Point {
    /// Risposte possibili alla domanda in attesa, come indici nello spazio delle azioni.
    pub fn answers(&self) -> Vec<usize> {
        self.answers.keys().copied().collect()
    }

    /// La partita da dare a reti e ricerca, senza le domande in più che si fanno al tavolo.
    pub fn game(&self) -> GameState {
        let mut game = self.state.clone();
        game.table_viewer = None;
        game.pending = game.advance();
        game
    }
}

#[derive(Clone, Debug)]
pub struct Table {
    viewer: usize,
    /// La partita prima dell'ultimo evento.
    origin: GameState,
    event: Event,
    /// Che cosa al tavolo è diverso, e di quale giocatore: vale in ogni punto dopo l'evento.
    corrections: Vec<(usize, Correction)>,
    /// Carte nascoste in `origin` di cui l'evento o il tavolo hanno già detto il tipo.
    fixed: CardSet,
    /// Quelle che il tavolo ha riconosciuto dopo l'evento: in ogni punto sono già scoperte.
    named: CardSet,
    /// Mondi a caso da provare per questo evento.
    samples: usize,
    points: Vec<Point>,
}

impl Table {
    /// Segue la partita `game`, appena creata, dal posto di `viewer`.
    pub fn new(mut game: GameState, viewer: usize) -> Result<Self, EngineError> {
        if viewer >= game.num_players() || game.cards.cards.len() > CardSet::BITS as usize {
            return Err(EngineError::InvalidConfig);
        }
        game.table_viewer = Some(viewer);
        let mut table = Self {
            viewer,
            origin: game,
            event: Event::Start,
            corrections: Vec::new(),
            fixed: 0,
            named: 0,
            samples: SAMPLES,
            points: Vec::new(),
        };
        table.explore()?;
        Ok(table)
    }

    pub fn viewer(&self) -> usize {
        self.viewer
    }

    pub fn points(&self) -> &[Point] {
        &self.points
    }

    /// Al tavolo è successo qualcosa che non è fra i punti: si cerca più a fondo.
    pub fn explore_more(&mut self) -> Result<(), EngineError> {
        self.samples = MANY_SAMPLES;
        self.explore()
    }

    /// Se `correct` ha senso adesso: almeno un punto non è a metà di una mossa.
    pub fn can_correct(&self) -> bool {
        self.points.iter().any(|p| p.state.is_between_moves())
    }

    /// Al tavolo c'è qualcosa di diverso, per esempio perché si è sbagliata una regola: si mette
    /// com'è, in ogni punto. Errore, senza cambiare niente, se non può essere così.
    pub fn correct(&mut self, player: usize, correction: Correction) -> Result<(), EngineError> {
        self.corrections.push((player, correction));
        let done = self.explore();
        if done.is_err() {
            self.corrections.pop();
        }
        done
    }

    /// Risponde alla domanda del punto `point`: `index` è una delle sue risposte.
    pub fn act(&mut self, point: usize, index: usize) -> Result<(), EngineError> {
        let answers = &self.ready_point(point)?.answers;
        let state = answers.get(&index).ok_or(EngineError::IllegalAction)?;
        let mut state = state.clone();
        if matches!(state.pending, Pending::Chance(_)) {
            let (card, i) = state.taken_card(index, self.viewer)?;
            return self.start_from(state, Event::Chance(ChanceOutcome::Index(i)), bit(card));
        }
        let card = match state.answer(index, self.viewer, 0) {
            Some(Action::Card(card)) => bit(card),
            Some(_) => 0,
            None => return Err(EngineError::IllegalAction),
        };
        self.start_from(state, Event::Action(index), card)
    }

    /// L'esito dell'evento casuale che aspetta il punto `point`.
    pub fn chance(&mut self, point: usize, outcome: ChanceOutcome) -> Result<(), EngineError> {
        let state = self.ready_point(point)?.state.clone();
        state.clone().resolve_chance(outcome.clone())?;
        self.start_from(state, Event::Chance(outcome), 0)
    }

    /// Il mazzo si rimescola: l'ordine non lo sa nessuno.
    pub fn shuffle(&mut self, point: usize) -> Result<(), EngineError> {
        let mut state = self.ready_point(point)?.state.clone();
        let outcome = state.sample_chance()?;
        self.start_from(state, Event::Chance(outcome), 0)
    }

    /// Le carte che può essere la carta scoperta `i` del punto `point`, una per tipo. Può mancarne
    /// qualcuna che dipende da più mani insieme: `identify` la accetta lo stesso.
    pub fn candidates(&self, point: usize, i: usize) -> Result<Vec<CardId>, EngineError> {
        let p = self.point(point)?;
        let free: Vec<CardId> = cards_in(self.free()).collect();
        let mut kinds = self.origin.kinds_of(&free);
        kinds.retain(|&card| self.identified(p, i, card).is_some());
        Ok(kinds)
    }

    /// Fra le carte scoperte del punto `point`, nella zona della `i`, ce n'è una del tipo di `card`.
    /// Restano tutti i punti in cui può essere così.
    pub fn identify(&mut self, point: usize, i: usize, card: CardId) -> Result<(), EngineError> {
        let p = self.point(point)?;
        let kind = self.origin.kind_of(card);
        let card = cards_in(self.free()).find(|&c| self.origin.kind_of(c) == kind);
        let card = card.ok_or(EngineError::InvalidOutcome)?;
        let found = self.identified(p, i, card);
        let found = found.or_else(|| self.sampled(p, i, card));
        self.origin = found.ok_or(EngineError::InvalidOutcome)?;
        self.fixed |= bit(card);
        self.named |= bit(card);
        self.explore()
    }

    fn point(&self, point: usize) -> Result<&Point, EngineError> {
        self.points.get(point).ok_or(EngineError::InvalidOutcome)
    }

    /// Un punto di cui si conoscono tutte le carte scoperte.
    fn ready_point(&self, point: usize) -> Result<&Point, EngineError> {
        let p = self.point(point)?;
        if p.unknown.is_empty() {
            Ok(p)
        } else {
            Err(EngineError::InvalidOutcome)
        }
    }

    fn start_from(
        &mut self,
        origin: GameState,
        event: Event,
        fixed: CardSet,
    ) -> Result<(), EngineError> {
        self.origin = origin;
        self.event = event;
        self.corrections.clear();
        self.fixed = fixed;
        self.named = 0;
        self.samples = SAMPLES;
        self.explore()
    }

    /// Le carte nascoste prima dell'evento che possono ancora essere scambiate fra loro.
    fn free(&self) -> CardSet {
        self.origin.unnamed_cards(self.viewer) & !self.fixed
    }

    /// Un mondo in cui l'evento porta al punto `p` e fra le carte scoperte nella zona della `i` c'è
    /// `card`. `None` se non può esserci: una carta spesa per una radura di volpe non è un topo.
    fn identified(&self, p: &Point, i: usize, card: CardId) -> Option<GameState> {
        let goal = self.goal(p, i, card)?;
        let zone = p.unknown[i].0;
        let mut guesses = p.unknown.iter().filter(|(z, _)| *z == zone);
        guesses.find_map(|&(_, guess)| {
            let world = p.world.relabeled(&[guess], &[card]);
            if self.reaches(&world, card, &goal) {
                return Some(world);
            }
            // `card` può venire da dove si era messa una carta già riconosciuta, e quella da qui
            let mut swapped = cards_in(self.fixed).map(|other| world.relabeled(&[card], &[other]));
            if let Some(world) = swapped.find(|world| self.reaches(world, card, &goal)) {
                return Some(world);
            }
            // lo scambio ha tolto `card` da un'altra pila, e con quel che resta la strada è cambiata
            let others = self.variations(&world, &p.state, self.free() & !bit(card));
            let mut others = others.into_iter();
            others.find(|world| self.reaches(world, card, &goal))
        })
    }

    /// Come `identified`, fra mondi a caso: può dipendere da più mani insieme, e anche da dov'erano
    /// le carte già riconosciute. Metà sono del tutto a caso; con molte carte riconosciute è più
    /// facile che bastino pochi scambi dal mondo che spiega le altre.
    fn sampled(&self, p: &Point, i: usize, card: CardId) -> Option<GameState> {
        let goal = self.goal(p, i, card)?;
        let hidden = self.origin.unnamed_cards(self.viewer);
        let slots: Vec<CardId> = cards_in(hidden).collect();
        let near = p.world.relabeled(&[p.unknown[i].1], &[card]);
        let mut rng = Rng::new(0);
        (0..MANY_SAMPLES)
            .map(|k| {
                if k % 2 == 0 {
                    return self.origin.random_world(self.viewer, hidden, &mut rng);
                }
                let mut world = near.clone();
                let mut moved = card;
                for _ in 0..1 + rng.below(3) {
                    world.relabel(&[moved], &[slots[rng.below(slots.len() as u64) as usize]]);
                    moved = slots[rng.below(slots.len() as u64) as usize];
                }
                world
            })
            .find(|world| self.reaches(world, card, &goal))
    }

    /// Come appare il punto `p` quando la carta scoperta `i` è `card`.
    fn goal(&self, p: &Point, i: usize, card: CardId) -> Option<Appearance> {
        let &(_, guess) = p.unknown.get(i)?;
        let state = p.state.relabeled(&[guess], &[card]);
        Some(state.appearance(self.viewer, self.free() & !bit(card)))
    }

    /// L'evento porta `world` a `goal`, in cui `card` è già riconosciuta?
    fn reaches(&self, world: &GameState, card: CardId, goal: &Appearance) -> bool {
        let free = self.free() & !bit(card);
        let path = self.path(world, &self.event, self.fixed | bit(card));
        let mut path = path.into_iter().flatten();
        path.any(|g| g.appearance(self.viewer, free) == *goal)
    }

    /// La partita dopo `event`, una voce per ogni punto in cui il tavolo può dire qualcosa. `None`
    /// se in questo mondo l'evento non è possibile.
    fn path(&self, world: &GameState, event: &Event, fixed: CardSet) -> Option<Vec<GameState>> {
        let mut g = world.clone();
        if !g.ask_again() {
            return None;
        }
        match event {
            Event::Start => {}
            Event::Action(index) => {
                let action = g.answer(*index, self.viewer, fixed)?;
                g.apply(action).ok()?;
            }
            Event::Chance(outcome) => g.resolve_chance(outcome.clone()).ok()?,
        }
        let mut path = self.declines(g, fixed)?;
        for &(player, correction) in &self.corrections {
            // non si sa in quale punto si era: dopo una rinuncia ci può essere stato altro, per
            // esempio dei punti segnati, prima o dopo che il tavolo fosse com'è
            let free = self.origin.unnamed_cards(self.viewer) & !fixed;
            let mut corrected: Vec<GameState> = Vec::new();
            for g in path {
                for mut g in g.corrected(player, correction, free) {
                    g.ask_again();
                    for g in self.declines(g, fixed).into_iter().flatten() {
                        if !corrected.contains(&g) {
                            corrected.push(g);
                        }
                    }
                }
            }
            path = corrected;
        }
        Some(path)
    }

    /// `g` quando il tavolo può dire qualcosa, e poi dopo ogni rinuncia silenziosa. `None` se si
    /// chiede una cosa che chi decide non ha.
    fn declines(&self, mut g: GameState, fixed: CardSet) -> Option<Vec<GameState>> {
        let mut path = Vec::new();
        loop {
            let stuck = !g.go_on(self.viewer, fixed)
                || matches!(g.pending, Pending::Decision { .. }) && g.legal_actions().is_empty();
            if stuck {
                return None;
            }
            let decline = g.silent_decline(self.viewer);
            path.push(g.clone());
            match decline {
                Some(action) => g.apply(action).ok()?,
                None => return Some(path),
            }
        }
    }

    /// Ricostruisce i punti dai mondi possibili, `samples` dei quali a caso: le condizioni che
    /// guardano più pile insieme non stanno fra le variazioni.
    fn explore(&mut self) -> Result<(), EngineError> {
        let free = self.free();
        let mut points: Vec<Point> = Vec::new();
        // un mondo che porta altrove è un altro punto di partenza: possono contare due mani
        // insieme (con una Base distrutta, i Sostenitori scartati e l'Oltraggio)
        let mut starts = Vec::new();
        if let Some(after) = self.add_points(&mut points, &self.origin, free) {
            starts.push((self.origin.clone(), after));
        }
        while let Some((world, after)) = starts.pop() {
            for other in self.variations(&world, &after, free) {
                if let Some(after) = self.add_points(&mut points, &other, free) {
                    starts.push((other, after));
                }
            }
        }
        let mut rng = Rng::new(0);
        for _ in 0..self.samples {
            let world = self.origin.random_world(self.viewer, free, &mut rng);
            self.add_points(&mut points, &world, free);
        }
        if points.is_empty() {
            return Err(EngineError::InvalidOutcome);
        }
        self.points = points;
        // rimescolare il mazzo non dice niente a nessuno: si va avanti da soli
        if let [only] = &self.points[..] {
            let shuffle = matches!(only.state.pending, Pending::Chance(Chance::Shuffle { .. }));
            if shuffle && only.unknown.is_empty() {
                return self.shuffle(0);
            }
        }
        Ok(())
    }

    /// Aggiunge i punti a cui l'evento porta in `world`. Restituisce l'ultimo se è nuovo.
    fn add_points(
        &self,
        points: &mut Vec<Point>,
        world: &GameState,
        free: CardSet,
    ) -> Option<GameState> {
        let path = self.path(world, &self.event, self.fixed)?;
        let end = path.len().checked_sub(1)?;
        let mut new_end = None;
        for (i, state) in path.into_iter().enumerate() {
            let appearance = state.appearance(self.viewer, free);
            let too_early = self.named & state.hidden_cards(self.viewer) != 0;
            if too_early || points.iter().any(|p| p.appearance == appearance) {
                continue;
            }
            let new = free & !state.hidden_cards(self.viewer);
            let unknown = state.zones_of(new);
            if i == end {
                new_end = Some(state.clone());
            }
            points.push(Point {
                // finché non si sa quali carte sono, la domanda può cambiare
                answers: match unknown[..] {
                    [] => state.possible_answers(self.viewer),
                    _ => BTreeMap::new(),
                },
                unknown,
                last: state.silent_decline(self.viewer).is_none(),
                state,
                appearance,
                world: world.clone(),
            });
        }
        new_end
    }

    /// Mondi che `viewer` non distingue da `origin`; `after` è dove porta l'evento da lì. Non
    /// servono tutti: ogni condizione delle regole guarda una mano (o una pila) sola, quindi per
    /// ognuna bastano tutti i tipi di carta almeno una volta e, per ogni seme, tutti i numeri di
    /// carte che vanno bene.
    fn variations(&self, origin: &GameState, after: &GameState, free: CardSet) -> Vec<GameState> {
        // le carte pescate durante l'evento
        let drawn = origin.deck.len() - after.deck.len().min(origin.deck.len());
        let mut worlds = origin.with_other_cards(&origin.deck[..drawn], free);
        for p in 0..origin.num_players() {
            worlds.extend(origin.with_other_hands(origin, p, free));
            // chi decide dopo l'evento conta insieme le carte che aveva e quelle appena arrivate
            let same =
                after.hand(p) == origin.hand(p) && after.supporters(p) == origin.supporters(p);
            if !same {
                worlds.extend(origin.with_other_hands(after, p, free));
            }
        }
        worlds.extend(origin.other_plots(self.viewer));
        if after.quests != origin.quests {
            worlds.extend(origin.other_quests());
        }
        if after.ruin_items_left() != origin.ruin_items_left() {
            worlds.extend(origin.other_ruin_items());
        }
        worlds
    }
}

impl GameState {
    /// Le carte che `viewer` non vede, tolte quelle ancora in mano ma già dichiarate (una carta del
    /// Decreto di cui si deve ancora dire la colonna).
    fn unnamed_cards(&self, viewer: usize) -> CardSet {
        let hidden = self.hidden_cards(viewer);
        if self.shown_in_secret(viewer) {
            return hidden;
        }
        let mut steps = self.stack.clone();
        let named = steps.iter_mut().filter_map(Step::card_mut);
        hidden & !named.fold(0, |set, c| set | bit(*c))
    }

    /// Law 13.2.4: la carta mostrata per esporre un complotto la vedono solo i Corvi.
    fn shown_in_secret(&self, viewer: usize) -> bool {
        matches!(
            self.stack.last(),
            Some(&Step::Corvid { player, step: CorvidStep::ExposeGuess { .. } })
                if !self.sees_hand(viewer, player)
                    && self.players[viewer].faction != Faction::Corvid
        )
    }

    /// Scambia carte nascoste ovunque siano, in modo che al posto di `slots[i]` ci sia `cards[i]`.
    fn relabel(&mut self, slots: &[CardId], cards: &[CardId]) {
        let mut to: Vec<CardId> = (0..self.cards.cards.len() as CardId).collect();
        for (&slot, &card) in slots.iter().zip(cards) {
            if let Some(other) = to.iter().position(|&c| c == card) {
                to.swap(usize::from(slot), other);
            }
        }
        self.map_cards(&mut |_, c| Some(to[usize::from(c)]));
        for card in self.stack.iter_mut().filter_map(Step::card_mut) {
            *card = to[usize::from(*card)];
        }
        // Law 3.3.3: fra gli scarti e i Domini disponibili ognuna va al suo posto
        let mut discarded = std::mem::take(&mut self.discard);
        discarded.append(&mut self.available_dominance);
        for card in discarded {
            self.put_on_discard_pile(card);
        }
    }

    /// Ricalcola la domanda in attesa dopo aver scambiato le carte nascoste. `false` se con queste
    /// carte la domanda non c'è più.
    fn ask_again(&mut self) -> bool {
        let before = (self.stack.len(), self.stack.last().copied());
        self.pending = self.advance();
        self.forget_lost_cards();
        before == (self.stack.len(), self.stack.last().copied())
    }

    /// Le carte di `set` che `viewer` vede o sa di chi sono, con la zona, in ordine di zona.
    fn zones_of(&self, set: CardSet) -> Vec<(Zone, CardId)> {
        let mut found = Vec::new();
        self.clone().map_cards(&mut |zone, c| {
            match zone {
                _ if set & bit(c) == 0 => {}
                Zone::Deck | Zone::Known(_) => {}
                // Law 3.3.3: una carta scartata può essere un Dominio, e allora sta lì vicino
                Zone::Available => found.push((Zone::Discard, c)),
                _ => found.push((zone, c)),
            }
            Some(c)
        });
        found.sort_unstable();
        found
    }

    /// Come appare la partita a `viewer`, tolte le carte di `free` che adesso vede: sono appena
    /// state scoperte e il loro tipo è ancora inventato.
    fn appearance(&self, viewer: usize, free: CardSet) -> Appearance {
        let mut steps = self.stack.clone();
        for card in steps.iter_mut().filter_map(Step::card_mut) {
            *card = 0;
        }
        let new = free & !self.hidden_cards(viewer);
        let secret = self.shown_in_secret(viewer);
        if new == 0 && !secret {
            return Appearance {
                seen: self.observe(viewer),
                unknown: Vec::new(),
                steps,
            };
        }
        let mut g = self.clone();
        let unknown = g.zones_of(new).into_iter().map(|(zone, _)| zone).collect();
        g.map_cards(&mut |_, c| (new & bit(c) == 0).then_some(c));
        if secret {
            g.stack.clone_from(&steps);
        }
        Appearance {
            seen: g.observe(viewer),
            unknown,
            steps,
        }
    }

    /// La partita con altre carte di `free` al posto di quelle che `player` ha in mano, o fra i
    /// Sostenitori, in `at`.
    fn with_other_hands(&self, at: &GameState, player: usize, free: CardSet) -> Vec<GameState> {
        let mut worlds = self.with_other_cards(at.hand(player), free);
        worlds.extend(self.with_other_cards(at.supporters(player), free));
        if self.players[player].faction == Faction::Duchy {
            worlds.extend(self.with_cards_to_sway(at.hand(player), free));
        }
        worlds
    }

    /// La partita con altre carte di `free` al posto di quelle di `pile` che sono in `free`: tutti
    /// i tipi di carta almeno una volta e, per ogni seme, da nessuna a tutte le carte che vanno
    /// bene per quel seme.
    fn with_other_cards(&self, pile: &[CardId], free: CardSet) -> Vec<GameState> {
        let (pile, cards) = self.replaceable(pile, free);
        let n = pile.len();
        if n == 0 {
            return Vec::new();
        }
        let mut hands: Vec<Vec<CardId>> =
            self.kinds_of(&cards).chunks(n).map(<[_]>::to_vec).collect();
        for suit in [Suit::Fox, Suit::Rabbit, Suit::Mouse] {
            // Law 2.1.1: gli uccelli sono jolly
            let fits = |&c: &CardId| [suit, Suit::Bird].contains(&self.suit_of(c));
            let (mut good, bad): (Vec<CardId>, Vec<CardId>) = cards.iter().copied().partition(fits);
            // gli uccelli in fondo: così c'è anche la mano che non va bene per gli altri due semi
            good.sort_by_key(|&c| self.suit_of(c) == Suit::Bird);
            for k in 0..=n {
                if k <= good.len() && n - k <= bad.len() {
                    hands.push([&good[..k], &bad[..n - k]].concat());
                }
            }
        }
        let hands = hands.into_iter();
        hands.map(|hand| self.relabeled(&pile, &hand)).collect()
    }

    /// Law 12.5.3: per convincere un ministro servono più carte insieme, anche di semi diversi:
    /// ogni tipo di carta con tutti gli uccelli che ci sono, poi un seme per volta.
    fn with_cards_to_sway(&self, hand: &[CardId], free: CardSet) -> Vec<GameState> {
        let (pile, cards) = self.replaceable(hand, free);
        let mut seen = [0; 4];
        let mut rest: Vec<(usize, CardId)> = cards
            .iter()
            .map(|&c| {
                let suit = self.suit_of(c);
                seen[suit as usize] += 1;
                let turn = if suit == Suit::Bird {
                    0
                } else {
                    seen[suit as usize]
                };
                (turn, c)
            })
            .collect();
        rest.sort_by_key(|&(turn, _)| turn);
        let kinds = self.kinds_of(&cards).into_iter();
        kinds
            .map(|first| {
                let rest = rest.iter().map(|&(_, c)| c).filter(|&c| c != first);
                let hand: Vec<CardId> = std::iter::once(first)
                    .chain(rest)
                    .take(pile.len())
                    .collect();
                self.relabeled(&pile, &hand)
            })
            .collect()
    }

    /// Le carte di `pile` che sono in `free` e quelle che possono prenderne il posto: prima quelle
    /// del mazzo, perché prenderle dalle altre mani cambierebbe anche quelle.
    fn replaceable(&self, pile: &[CardId], free: CardSet) -> (Vec<CardId>, Vec<CardId>) {
        let pile = pile.iter().copied();
        let pile: Vec<CardId> = pile.filter(|&c| free & bit(c) != 0).collect();
        let mut cards: Vec<CardId> = cards_in(free).collect();
        cards.sort_by_key(|c| !self.deck.contains(c) && !pile.contains(c));
        (pile, cards)
    }

    /// La prima carta di ogni tipo fra `cards`, in ordine di tipo.
    pub(crate) fn kinds_of(&self, cards: &[CardId]) -> Vec<CardId> {
        let mut kinds = cards.to_vec();
        kinds.sort_by_key(|&c| self.kind_of(c));
        kinds.dedup_by_key(|c| self.kind_of(*c));
        kinds
    }

    pub(crate) fn relabeled(&self, slots: &[CardId], cards: &[CardId]) -> GameState {
        let mut world = self.clone();
        world.relabel(slots, cards);
        world
    }

    /// Le carte di `pool` rimescolate fra loro, e i complotti che `viewer` non vede (Law 13.2.2).
    /// Cambia anche l'ordine di ogni mano: di una carta data di nascosto si ipotizza la prima
    /// adatta (`unseen_answer`), che così può essere una di cui `viewer` sa o una qualsiasi.
    fn random_world(&self, viewer: usize, pool: CardSet, rng: &mut Rng) -> GameState {
        let slots: Vec<CardId> = cards_in(pool).collect();
        let order = rng.permutation(slots.len()).into_iter();
        let mut world = self.relabeled(&slots, &order.map(|i| slots[i]).collect::<Vec<_>>());
        for player in &mut world.players {
            let order = rng.permutation(player.hand.len()).into_iter();
            player.hand = order.map(|i| player.hand[i]).collect();
        }
        if let Some(corvid) = self.seat_of(Faction::Corvid).filter(|&c| c != viewer) {
            world.shuffle_plots(corvid, rng);
        }
        world
    }

    /// Law 13.2.2: ogni complotto coperto con ognuno degli altri tipi che può essere.
    fn other_plots(&self, viewer: usize) -> Vec<GameState> {
        let Some(corvid) = self.seat_of(Faction::Corvid).filter(|&c| c != viewer) else {
            return Vec::new();
        };
        let state = self.corvid(corvid);
        let allowed = |c: usize, plot: crate::factions::corvid::Plot| {
            state.ruled_out[c] & 1 << plot as u8 == 0
        };
        let mut worlds = Vec::new();
        for c in 0..self.board.len() {
            let Some(now) = state.hidden[c] else {
                continue;
            };
            for plot in PLOTS {
                if plot == now || !allowed(c, plot) {
                    continue;
                }
                let mut world = self.clone();
                let hidden = &mut world.corvid_mut(corvid).hidden;
                hidden[c] = Some(plot);
                if !self.spare_plots(corvid).contains(&plot) {
                    // il tipo è tutto sulla mappa: si scambia con un altro complotto coperto
                    let swap = (0..self.board.len())
                        .find(|&d| state.hidden[d] == Some(plot) && allowed(d, now));
                    let Some(d) = swap else {
                        continue;
                    };
                    hidden[d] = Some(now);
                }
                worlds.push(world);
            }
        }
        worlds
    }

    /// Law 9.5.5: ogni missione coperta in cima al mazzo.
    fn other_quests(&self) -> Vec<GameState> {
        let tops = 1..self.quest_deck.len();
        tops.map(|i| {
            let mut world = self.clone();
            world.quest_deck.swap(0, i);
            world
        })
        .collect()
    }

    fn ruin_items_left(&self) -> usize {
        self.board.iter().map(|c| c.ruin_items.len()).sum()
    }

    /// Law 9.3.4: ogni scambio fra due oggetti sotto le rovine.
    fn other_ruin_items(&self) -> Vec<GameState> {
        let places: Vec<(usize, usize)> = (0..self.board.len())
            .flat_map(|c| (0..self.board[c].ruin_items.len()).map(move |i| (c, i)))
            .collect();
        let mut worlds = Vec::new();
        for (k, &(c, i)) in places.iter().enumerate() {
            for &(d, j) in &places[k + 1..] {
                let (a, b) = (self.board[c].ruin_items[i], self.board[d].ruin_items[j]);
                if a != b {
                    let mut world = self.clone();
                    world.board[c].ruin_items[i] = b;
                    world.board[d].ruin_items[j] = a;
                    worlds.push(world);
                }
            }
        }
        worlds
    }

    /// L'azione con questo indice. Di due copie uguali si gioca quella di `chosen` o, se non c'è,
    /// quella che si sapeva dov'era: per chi lo sapeva è quella che se n'è andata.
    fn answer(&self, index: usize, viewer: usize, chosen: CardSet) -> Option<Action> {
        let (hidden, known) = (self.hidden_cards(viewer), self.known_to_others());
        self.legal_actions()
            .into_iter()
            .filter(|&a| self.encode_action(a) == Some(index))
            .min_by_key(|a| match a {
                Action::Card(c) if chosen & bit(*c) != 0 => 0,
                Action::Card(c) if hidden & bit(*c) != 0 => 3,
                Action::Card(c) if known & bit(*c) == 0 => 2,
                _ => 1,
            })
    }

    /// Le carte in mano a qualcuno che un altro giocatore ha visto.
    pub(crate) fn known_to_others(&self) -> CardSet {
        let known = self.players.iter().flat_map(|p| &p.known);
        let known = known.filter(|(_, mask)| *mask != 0);
        known.fold(0, |set, &(card, _)| set | bit(card))
    }

    /// Le risposte possibili alla domanda in attesa, ognuna con una partita in cui è legale: chi
    /// decide può avere carte diverse da quelle ipotizzate qui.
    fn possible_answers(&self, viewer: usize) -> BTreeMap<usize, GameState> {
        let mut worlds = vec![self.clone()];
        if let Pending::Decision { player, .. } = self.pending {
            if player != viewer {
                let free = self.unnamed_cards(viewer);
                worlds.extend(self.with_other_hands(self, player, free));
                // Law 9.7.3: chi sceglie vede gli oggetti della rovina, gli altri no
                if matches!(
                    self.stack.last(),
                    Some(
                        Step::VagabondExplore { .. }
                            | Step::Hundreds {
                                step: HundredsStep::RazeItem { .. },
                                ..
                            }
                    )
                ) {
                    worlds.extend(self.other_ruin_items());
                }
            }
        }
        let mut answers = BTreeMap::new();
        for mut world in worlds {
            if world.ask_again() {
                for index in world.table_answers(viewer) {
                    answers.entry(index).or_insert_with(|| world.clone());
                }
            }
        }
        answers
    }

    /// Le risposte alla domanda in attesa in questo mondo, in ordine: anche il tipo della carta
    /// presa a caso, se `viewer` la vede.
    fn table_answers(&self, viewer: usize) -> Vec<usize> {
        let mut answers: Vec<usize> = match self.pending {
            Pending::Chance(Chance::RandomCard { .. }) => {
                let hidden = self.hidden_cards(viewer);
                let hand = self.random_hand().iter().fold(0, |set, &c| set | bit(c));
                let any = if hand & hidden == 0 { 0 } else { hidden };
                let cards = cards_in(hand & !hidden | any);
                cards.map(|c| self.card_action(c)).collect()
            }
            _ => {
                let legal = self.legal_actions().into_iter();
                legal.filter_map(|a| self.encode_action(a)).collect()
            }
        };
        answers.sort_unstable();
        answers.dedup();
        answers
    }

    /// La mano da cui si prende la carta a caso in attesa.
    fn random_hand(&self) -> &[CardId] {
        match self.stack.last() {
            Some(Step::StealCard { from, .. }) => self.hand(*from),
            Some(Step::DiscardRandom { player }) => self.hand(*player),
            _ => &[],
        }
    }

    /// La carta a caso è del tipo `index`: la carta e la sua posizione nella mano. Se `viewer` non
    /// la conosceva la si mette lì ora.
    fn taken_card(&mut self, index: usize, viewer: usize) -> Result<(CardId, usize), EngineError> {
        let hidden = self.hidden_cards(viewer);
        let hand = self.random_hand().to_vec();
        let known = |&c: &CardId| hidden & bit(c) == 0 && self.card_action(c) == index;
        if let Some(i) = hand.iter().position(known) {
            return Ok((hand[i], i));
        }
        let i = hand.iter().position(|&c| hidden & bit(c) != 0);
        let card = cards_in(hidden).find(|&c| self.card_action(c) == index);
        let (Some(i), Some(card)) = (i, card) else {
            return Err(EngineError::InvalidOutcome);
        };
        self.relabel(&[hand[i]], &[card]);
        Ok((card, i))
    }

    /// Manda avanti quello che succede senza che `viewer` ne veda i dettagli: qui si inventano,
    /// tranne le carte di `fixed`, che al tavolo si sono viste. `false` se il mondo è impossibile:
    /// si chiede una carta che chi decide non ha.
    fn go_on(&mut self, viewer: usize, fixed: CardSet) -> bool {
        loop {
            let done = match &self.pending {
                Pending::Chance(Chance::RuinItems { .. }) => {
                    let outcome = self.sample_chance();
                    outcome.and_then(|outcome| self.resolve_chance(outcome))
                }
                Pending::Chance(Chance::RandomCard { .. }) if !self.sees_random_card(viewer) => {
                    // può essere una qualsiasi: di quella mano non si è più sicuri di niente
                    if let Some(&Step::StealCard { from, .. }) = self.stack.last() {
                        let hand = self.hand(from).to_vec();
                        self.doubt(viewer, from, &hand);
                    }
                    self.resolve_chance(ChanceOutcome::Index(0))
                }
                Pending::Decision { player, .. } if *player != viewer => {
                    let legal = self.legal_actions();
                    if legal.is_empty() {
                        return false;
                    }
                    match self.unseen_answer(viewer, legal, fixed) {
                        Some(action) => self.apply(action),
                        None => return true,
                    }
                }
                _ => return true,
            };
            if done.is_err() {
                unreachable!("risposta non legale a {:?}", self.pending);
            }
        }
    }

    /// Law 11.2.3: la mano della Compagnia è scoperta, quindi si vede ogni carta che ci entra o
    /// ne esce.
    fn sees_hand(&self, viewer: usize, player: usize) -> bool {
        player == viewer || self.players[player].faction == Faction::Riverfolk
    }

    fn sees_random_card(&self, viewer: usize) -> bool {
        match self.stack.last() {
            Some(&Step::StealCard { player, from, .. }) => {
                self.sees_hand(viewer, player) || self.sees_hand(viewer, from)
            }
            // va negli scarti
            _ => true,
        }
    }

    /// `viewer` non sa più se `owner` ha ancora queste carte.
    fn doubt(&mut self, viewer: usize, owner: usize, cards: &[CardId]) {
        for (card, mask) in &mut self.players[owner].known {
            if cards.contains(card) {
                *mask &= !(1 << viewer);
            }
        }
    }

    /// La risposta, fra le `legal`, a una domanda altrui di cui al tavolo `viewer` non vede la
    /// scelta, o che non vale la pena di chiedere.
    fn unseen_answer(
        &mut self,
        viewer: usize,
        legal: Vec<Action>,
        fixed: CardSet,
    ) -> Option<Action> {
        // Law 8.2.3.I: la carta che non sta fra i Sostenitori va negli scarti, e lì si vede
        let discarded = |g: &GameState, alliance: usize| g.supporters_full(alliance);
        let secret = |g: &mut GameState, giver: usize| {
            let cards = legal.iter().filter_map(|a| match a {
                Action::Card(c) => Some(*c),
                _ => None,
            });
            let cards: Vec<CardId> = cards.collect();
            g.doubt(viewer, giver, &cards);
            Some(legal[0])
        };
        match *self.stack.last()? {
            // una carta che passa da una mano a un'altra, o fra i Sostenitori, la vedono i due
            // giocatori e basta
            Step::Outrage {
                player, alliance, ..
            } if !self.sees_hand(viewer, player)
                && alliance != viewer
                && !discarded(self, alliance) =>
            {
                secret(self, player)
            }
            Step::VagabondAidCard { player, target } if !self.sees_hand(viewer, target) => {
                secret(self, player)
            }
            Step::Mobilize { player } if !discarded(self, player) => secret(self, player),
            Step::Corvid {
                player,
                step: CorvidStep::ExposeCard { .. },
            } if !self.sees_hand(viewer, player)
                && self.players[viewer].faction != Faction::Corvid =>
            {
                secret(self, player)
            }
            // Law 13.2.2: il tipo del complotto è coperto
            Step::Corvid {
                step: CorvidStep::PlotKind { .. },
                ..
            } => Some(legal[0]),
            // i Sostenitori spesi si vedono negli scarti, e si riconoscono lì
            Step::SpendSupporters { .. } | Step::DiscardSupporters { .. } => {
                let seen = |a: &&Action| matches!(a, Action::Card(c) if fixed & bit(*c) != 0);
                legal.iter().find(seen).or(legal.first()).copied()
            }
            // con quali pezzi si paga non lo dice nessuno: dove ne restano di più
            Step::CraftPay { player, .. } => legal.into_iter().max_by_key(|a| match *a {
                Action::Clearing(c) => {
                    let suit = self.map.clearings[c].suit.unwrap_or(Suit::Bird);
                    (self.spare_of_suit(player, suit), std::cmp::Reverse(c))
                }
                _ => (0, std::cmp::Reverse(0)),
            }),
            _ => None,
        }
    }

    /// La rinuncia di un altro giocatore, che al tavolo si capisce solo da quello che succede
    /// dopo.
    fn silent_decline(&self, viewer: usize) -> Option<Action> {
        let Pending::Decision { player, question } = &self.pending else {
            return None;
        };
        if *player == viewer {
            return None;
        }
        // se il Signore della Guerra si muove o cade lo si vede: va detto
        let warlord = matches!(
            self.stack.last(),
            Some(Step::Hundreds {
                step: HundredsStep::WarlordMoves { .. } | HundredsStep::WarlordFalls { .. },
                ..
            })
        );
        match question {
            Question::Buttons(_) if warlord => None,
            Question::Buttons(buttons) => {
                let moves_on = |b: &Button| {
                    matches!(
                        b,
                        Button::EndBirdsong
                            | Button::EndServices
                            | Button::ResolveDecree
                            | Button::Decline
                    )
                };
                buttons.iter().position(moves_on).map(Action::Button)
            }
            _ => {
                let pass = Action::Pass;
                self.legal_actions().contains(&pass).then_some(pass)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::MAX_NODES;
    use crate::board::{Building, BuildingKind, Piece, Token, TokenKind};
    use crate::factions::vagabond::{ItemState, ITEMS};
    use crate::testutil::{bare_table, card, give, new_game_on};

    const FACTIONS: [Faction; 10] = [
        Faction::Marquise,
        Faction::Eyrie,
        Faction::Alliance,
        Faction::Vagabond,
        Faction::Lizard,
        Faction::Riverfolk,
        Faction::Duchy,
        Faction::Corvid,
        Faction::Hundreds,
        Faction::Keepers,
    ];

    /// Una partita vera giocata a caso, e il tavolo che la segue sapendo solo quello che vede
    /// `viewer`.
    struct Blind {
        viewer: usize,
        real: GameState,
        /// La partita vera prima dell'ultimo evento, e le carte che ha scoperto già dette.
        before: GameState,
        told: CardSet,
        table: Table,
        rng: Rng,
        /// Quante volte su 100 al tavolo cambia qualcosa che le regole non prevedono.
        mistakes: u64,
    }

    impl Blind {
        /// `guess` è lo stesso tavolo di `real` con un altro mazzo.
        fn new(
            mut real: GameState,
            guess: GameState,
            viewer: usize,
            seed: u64,
            mistakes: u64,
        ) -> Self {
            real.table_viewer = Some(viewer);
            Self {
                viewer,
                before: real.clone(),
                real,
                told: 0,
                table: Table::new(guess, viewer).unwrap(),
                rng: Rng::new(seed ^ 0x51f0),
                mistakes,
            }
        }

        /// Un evento della partita vera, raccontato al tavolo. `false` a partita finita.
        fn event(&mut self) -> bool {
            let action = loop {
                assert!(self.real.go_on(self.viewer, 0));
                if self.rng.below(100) < self.mistakes && self.mistake() {
                    continue;
                }
                let Pending::Decision { .. } = self.real.pending else {
                    break None;
                };
                let legal = self.real.legal_actions();
                let action = legal[self.rng.below(legal.len() as u64) as usize];
                if self.real.silent_decline(self.viewer) != Some(action) {
                    break Some(action);
                }
                // al tavolo non dice niente nessuno
                self.real.apply(action).unwrap();
            };
            let point = self.locate();
            if let Pending::GameOver { .. } = self.real.pending {
                return false;
            }
            match action {
                Some(action) => self.act(point.unwrap(), action),
                None => self.chance(point),
            }
            true
        }

        /// Una correzione a caso, uguale per la partita vera e per il tavolo che la segue. `false` se
        /// nella partita vera non può essere così.
        fn mistake(&mut self) -> bool {
            let rng = &mut self.rng;
            let mut below = |n: usize| rng.below(n as u64) as usize;
            let player = below(self.real.num_players());
            let clearing = below(self.real.board.len());
            let supporters = below(3) == 0;
            let mut lost = None;
            let correction = match below(9) {
                0 => Correction::Points(below(30) as u32),
                1 | 2 => Correction::Warriors {
                    clearing: Some(clearing),
                    count: below(5) as u8,
                },
                3 => Correction::Warriors {
                    clearing: None,
                    count: below(5) as u8,
                },
                4 => Correction::Pieces {
                    piece: PIECES[below(PIECES.len())],
                    clearing,
                    count: below(3),
                },
                5 => Correction::Pawn((below(4) > 0).then(|| below(MAX_NODES))),
                6 => Correction::Items {
                    item: ITEMS[below(ITEMS.len())],
                    state: ItemState::STATES[below(4)],
                    count: below(3) as u8,
                },
                7 => Correction::Draw { supporters },
                _ => {
                    let pile = self.real.pile(player, supporters);
                    let Some(&card) = pile.get(below(pile.len().max(1))) else {
                        return false;
                    };
                    let hidden = self.real.hidden_cards(self.viewer);
                    let new = self.before.unnamed_cards(self.viewer) & !self.told;
                    if new & !hidden & bit(card) != 0 {
                        // `viewer` l'ha appena pescata: va prima nominata
                        return false;
                    }
                    let (known, discarded) = (hidden & bit(card) == 0, below(2) == 0);
                    lost = (!known).then_some((card, discarded));
                    Correction::Lose {
                        supporters,
                        card: known.then_some(card),
                        discarded,
                    }
                }
            };
            let real = self.real.corrected(player, correction, CardSet::MAX);
            let Some(mut real) = real.into_iter().next() else {
                return false;
            };
            if let Some((card, discarded)) = lost {
                // proprio quella, anche se il tavolo che segue non sa quale
                real = self.real.clone();
                real.take_away(player, supporters, card, discarded);
            }
            real.ask_again();
            let answerable = |g: &GameState| {
                !matches!(g.pending, Pending::Decision { .. }) || !g.legal_actions().is_empty()
            };
            if !real.go_on(self.viewer, 0) || !answerable(&real) {
                return false;
            }
            println!("  corretto {player}: {correction:?}");
            let done = self.table.correct(player, correction);
            assert!(done.is_ok(), "{player} {correction:?}: non può essere così");
            self.real = real;
            true
        }

        /// Quello che di una situazione vede chi guarda il tavolo: chi decide e che cosa gli si
        /// chiede (se non c'è prima una carta da riconoscere) e i pezzi, ma non a che punto dell'Alba
        /// un avversario usa una carta.
        fn look(&self, g: &GameState, a: &Appearance) -> impl PartialEq {
            let decider = match g.pending {
                Pending::Decision { player, .. } => Some(player),
                _ => None,
            };
            let step = g.stack.last().map(|step| step.kind().0);
            let asked = a.unknown.is_empty().then_some((decider, step));
            let names = g.global_feature_names();
            let hidden = |name: &str| name.starts_with("step") || name.starts_with("question");
            let seen = names.iter().zip(&a.seen.global);
            let seen = seen.filter(|(name, _)| !hidden(name)).map(|(_, &x)| x);
            let clearings = a.seen.clearings.clone();
            (
                asked,
                a.unknown.clone(),
                seen.collect::<Vec<f32>>(),
                clearings,
            )
        }

        /// I punti che sembrano uguali al punto `i`: la pagina li mostra come uno solo e prende il
        /// primo che va bene. Dopo una correzione può non essere quello giusto (D30 in
        /// `docs/decisioni.md`), e al tavolo si corregge di nuovo: qui si guarda solo quello vero.
        fn alike(&self, i: usize) -> Vec<usize> {
            if !self.table.corrections.is_empty() {
                return vec![i];
            }
            let points = self.table.points();
            let look = |i: usize| self.look(&points[i].state, &points[i].appearance);
            (0..points.len()).filter(|&j| look(j) == look(i)).collect()
        }

        fn act(&mut self, point: usize, action: Action) {
            let index = self.real.encode_action(action).unwrap();
            let answers = self.table.points()[point].answers();
            let name = &self.real.action_names()[index];
            assert!(answers.contains(&index), "{name} non è fra le risposte");
            if matches!(self.real.pending, Pending::Decision { player, .. } if player == self.viewer)
            {
                assert_eq!(
                    answers,
                    self.real.table_answers(self.viewer),
                    "mosse legali"
                );
            }
            // chi sta alla pagina non distingue i punti che sembrano uguali: vale il primo
            let mut points = self.alike(point).into_iter();
            let has = |&i: &usize| self.table.points()[i].answers().contains(&index);
            let point = points.find(has).unwrap();
            self.table.act(point, index).unwrap();
            // di due copie uguali, quella che il tavolo crede giocata
            let action = self.real.answer(index, self.viewer, 0).unwrap();
            let card = match action {
                Action::Card(c) => bit(c),
                _ => 0,
            };
            self.advance(card, |real| real.apply(action));
        }

        fn chance(&mut self, point: Option<usize>) {
            let mut outcome = self.real.sample_chance().unwrap();
            let mut card = 0;
            match (&self.real.pending, point) {
                // il tavolo ha già rimescolato da solo
                (_, None) => {}
                (Pending::Chance(Chance::Shuffle { .. }), Some(i)) => {
                    self.table.shuffle(i).unwrap();
                }
                (Pending::Chance(Chance::RandomCard { .. }), Some(i)) => {
                    let ChanceOutcome::Index(k) = &mut outcome else {
                        unreachable!();
                    };
                    let hand = self.real.random_hand();
                    let index = self.real.card_action(hand[*k]);
                    self.table.act(i, index).unwrap();
                    // di due copie uguali, quella che `viewer` conosce
                    let hidden = self.real.hidden_cards(self.viewer);
                    let copies =
                        (0..hand.len()).filter(|&j| self.real.card_action(hand[j]) == index);
                    *k = copies.min_by_key(|&j| hidden & bit(hand[j]) != 0).unwrap();
                    card = bit(hand[*k]);
                }
                (_, Some(i)) => self.table.chance(i, outcome.clone()).unwrap(),
            }
            self.advance(card, |real| real.resolve_chance(outcome));
        }

        fn advance(
            &mut self,
            told: CardSet,
            event: impl FnOnce(&mut GameState) -> Result<(), EngineError>,
        ) {
            self.before = self.real.clone();
            self.told = told;
            event(&mut self.real).unwrap();
        }

        /// Il punto del tavolo che appare come la partita vera, dopo aver detto quali carte si
        /// sono scoperte. `None` se il tavolo ha già rimescolato il mazzo e qui non ancora.
        fn locate(&mut self) -> Option<usize> {
            let shuffles =
                |g: &GameState| matches!(g.pending, Pending::Chance(Chance::Shuffle { .. }));
            let mut searched = false;
            loop {
                let points = self.table.points();
                let shuffled = matches!(
                    self.table.event,
                    Event::Chance(ChanceOutcome::Permutation(_))
                );
                let already = shuffled && !points.iter().any(|p| shuffles(&p.state));
                if shuffles(&self.real) && already {
                    return None;
                }
                let new = self.before.unnamed_cards(self.viewer) & !self.told;
                let seen = self.real.appearance(self.viewer, new);
                let mut found = points.iter().position(|p| p.appearance == seen);
                let mine = matches!(self.real.pending, Pending::Decision { player, .. } if player == self.viewer);
                if !mine {
                    let look = self.look(&self.real, &seen);
                    let alike = |p: &Point| self.look(&p.state, &p.appearance) == look;
                    found = found.or_else(|| points.iter().position(alike));
                }
                let Some(i) = found else {
                    assert!(!searched, "{}", self.not_found(&seen));
                    println!("  cercato a fondo dopo {:?}", self.table.event);
                    self.table.explore_more().unwrap();
                    searched = true;
                    continue;
                };
                let Some(&(zone, _)) = points[i].unknown.first() else {
                    assert_eq!(all_cards(&points[i].state), all_cards(&self.real));
                    assert_eq!(self.hidden(&points[i].state), self.hidden(&self.real));
                    return Some(i);
                };
                let new = new & !self.real.hidden_cards(self.viewer);
                let mut cards = self.real.zones_of(new).into_iter();
                let (_, card) = cards.find(|&(z, _)| z == zone).unwrap();
                let mut points = self.alike(i).into_iter();
                assert!(points.any(|i| self.table.identify(i, 0, card).is_ok()));
                self.told |= bit(card);
            }
        }

        /// I tipi delle carte nascoste, in ordine: un'informazione che al tavolo hanno tutti.
        fn hidden(&self, g: &GameState) -> Vec<usize> {
            let hidden = cards_in(g.hidden_cards(self.viewer));
            let mut kinds: Vec<usize> = hidden.map(|c| g.kind_of(c)).collect();
            kinds.sort_unstable();
            kinds
        }

        fn not_found(&self, seen: &Appearance) -> String {
            let mut text = format!(
                "nessun punto è come la partita vera dopo {:?}: {:?} {:?}",
                self.table.event, self.real.pending, seen.unknown
            );
            let names = self.real.global_feature_names();
            for p in self.table.points() {
                text += &format!("\n- {:?} {:?}", p.state.pending, p.appearance.unknown);
                let both = p.appearance.seen.global.iter().zip(&seen.seen.global);
                for (name, (here, there)) in names.iter().zip(both).filter(|(_, (a, b))| a != b) {
                    text += &format!("\n    {name}: {here} invece di {there}");
                }
            }
            text
        }
    }

    const PIECES: [Piece; 14] = [
        Piece::Building(BuildingKind::Sawmill),
        Piece::Token(TokenKind::Keep),
        Piece::Token(TokenKind::Wood),
        Piece::Building(BuildingKind::Roost),
        Piece::Building(BuildingKind::Base(Suit::Fox)),
        Piece::Token(TokenKind::Sympathy),
        Piece::Building(BuildingKind::Garden),
        Piece::Token(TokenKind::TradePost),
        Piece::Building(BuildingKind::Citadel),
        Piece::Token(TokenKind::Tunnel),
        Piece::Token(TokenKind::Plot),
        Piece::Building(BuildingKind::Stronghold),
        Piece::Token(TokenKind::Mob),
        // questi non si correggono
        Piece::Token(TokenKind::Bomb),
    ];

    /// Tutte le carte in gioco, in ordine: nessuna si perde o si sdoppia.
    fn all_cards(g: &GameState) -> Vec<CardId> {
        let mut cards = Vec::new();
        g.clone().map_cards(&mut |zone, c| {
            if !matches!(zone, Zone::Known(_)) {
                cards.push(c);
            }
            Some(c)
        });
        cards.sort_unstable();
        cards
    }

    /// Una partita a caso, con giocatori, mappa e posto che cambiano col seed: il tavolo deve avere
    /// sempre le informazioni e le mosse legali di `viewer` nella partita vera. Comincia dopo
    /// `skip` risposte e dura al massimo `events` eventi; `mistakes` volte su 100 il tavolo cambia
    /// da sé e si corregge a mano.
    fn follow(pool: &[Faction], seed: u64, skip: usize, events: usize, mistakes: u64) {
        let mut rng = Rng::new(seed ^ 0x77);
        let n = 2 + rng.below(4).min(pool.len() as u64 - 2) as usize;
        let order = rng.permutation(pool.len()).into_iter();
        let factions: Vec<Faction> = order.take(n).map(|i| pool[i]).collect();
        let viewer = rng.below(n as u64) as usize;
        let map = ["fall", "winter", "lake", "mountain"][seed as usize % 4];
        println!("seed {seed}, {map}, {factions:?}, posto {viewer}");
        let Ok(mut real) = new_game_on(map, &factions, seed) else {
            // Law 5: cinque fazioni che partono da un angolo
            return;
        };
        let mut answered = 0;
        while answered < skip {
            match &real.pending {
                Pending::GameOver { .. } => return,
                Pending::Chance(_) => {
                    let outcome = real.sample_chance().unwrap();
                    real.resolve_chance(outcome).unwrap();
                }
                Pending::Decision { player, .. } => {
                    // si comincia da una domanda a `viewer`: le altre dipendono da carte nascoste
                    answered += usize::from(answered + 1 < skip || *player == viewer);
                    if answered < skip {
                        let legal = real.legal_actions();
                        let action = legal[rng.below(legal.len() as u64) as usize];
                        real.apply(action).unwrap();
                    }
                }
            }
        }
        let guess = match skip {
            // stesso tavolo, altro mazzo
            0 => new_game_on(map, &factions, seed + 1_000_000).unwrap(),
            _ => real.determinize(viewer, seed),
        };
        let mut blind = Blind::new(real, guess, viewer, seed, mistakes);
        for _ in 0..events {
            if !blind.event() {
                return;
            }
        }
    }

    /// Un pezzo di partita dall'inizio e uno da metà per ogni seed.
    fn follow_some(pool: &[Faction], seeds: std::ops::Range<u64>) {
        for seed in seeds {
            follow(pool, seed, 0, 40, 0);
            follow(pool, seed, 200 + 100 * (seed as usize % 5), 40, 0);
        }
    }

    #[test]
    fn a_table_follows_the_base_factions() {
        follow_some(&FACTIONS[..4], 0..4);
    }

    #[test]
    fn a_table_follows_every_faction() {
        follow_some(&FACTIONS, 100..104);
    }

    #[test]
    fn a_table_follows_every_faction_again() {
        follow_some(&FACTIONS, 200..204);
    }

    #[test]
    fn a_table_follows_after_corrections_by_hand() {
        for seed in 300..306 {
            follow(&FACTIONS, seed, 0, 60, 10);
            follow(&FACTIONS, seed, 200 + 100 * (seed as usize % 5), 60, 10);
        }
    }

    /// Partite intere: `FIRST=0 GAMES=600 cargo test --release -- --ignored whole_games`. Con
    /// `MISTAKES=5` cinque volte su 100 il tavolo cambia da sé e si corregge a mano.
    #[test]
    #[ignore = "minuti di calcolo: da lanciare in release"]
    fn a_table_follows_whole_games() {
        let var = |name: &str| std::env::var(name).ok().and_then(|v| v.parse().ok());
        let (first, games) = (var("FIRST").unwrap_or(0), var("GAMES").unwrap_or(60));
        let mistakes = var("MISTAKES").unwrap_or(0);
        std::thread::scope(|scope| {
            for thread in 0..6 {
                scope.spawn(move || {
                    for seed in (first..first + games).filter(|s| s % 6 == thread) {
                        follow(&FACTIONS, seed, 0, usize::MAX, mistakes);
                    }
                });
            }
        });
    }

    /// L'indice dell'azione che si chiama `name`.
    fn index(table: &Table, name: &str) -> usize {
        let names = table.points()[0].state.action_names();
        names.iter().position(|n| n == name).unwrap()
    }

    fn answers(table: &Table, point: usize) -> Vec<String> {
        let names = table.points()[point].state.action_names();
        let answers = table.points()[point].answers().into_iter();
        answers.map(|i| names[i].clone()).collect()
    }

    /// Turno della Marquise (seggio 0) sulla mappa Autunno, con guerrieri nella radura 0 (volpe);
    /// l'Eyrie è il seggio 1 e l'Alleanza il 2.
    fn marquise_turn() -> GameState {
        let mut g = bare_table(&FACTIONS[..3], 0);
        g.board[0].warriors[0] = 3;
        for kind in ["fox_anvil", "mouse_sword"] {
            give(&mut g, 1, kind);
        }
        g
    }

    #[test]
    fn a_declined_ambush_shows_only_when_the_dice_are_rolled() {
        // Law 4.3.1: l'Eyrie ha due carte qualsiasi, quindi forse un'imboscata
        let mut g = marquise_turn();
        g.board[0].warriors[1] = 2;
        g.start(Step::BattleDefender {
            attacker: 0,
            clearing: 0,
        });
        let mut table = Table::new(g, 2).unwrap();
        table.act(0, index(&table, "player:1")).unwrap();
        let rolls = |p: &Point| p.state.pending == Pending::Chance(Chance::BattleDice);
        let (roll, ambush) = match table.points() {
            [first, _] if rolls(first) => (0, 1),
            [_, second] if rolls(second) => (1, 0),
            points => panic!("{} punti", points.len()),
        };
        assert_eq!(
            answers(&table, ambush),
            ["pass", "card:bird_ambush", "card:fox_ambush"]
        );
        assert!(!table.points()[ambush].last && table.points()[roll].last);
        table.chance(roll, ChanceOutcome::Dice([1, 0])).unwrap();
        assert_eq!(table.points()[0].state.warriors_at(1, 0), 1);
    }

    #[test]
    fn who_draws_a_card_says_which_one() {
        // Law 6.6: si assiste la Marquise, che a fine turno pesca una carta
        let mut g = marquise_turn();
        g.refresh();
        let mut table = Table::new(g, 0).unwrap();
        table.act(0, index(&table, "button:EndDaylight")).unwrap();
        let (zone, _) = table.points()[0].unknown[0];
        assert_eq!(zone, Zone::Hand(0));
        // prima di dirla non si va avanti
        let shuffle = table.clone().shuffle(0);
        assert_eq!(shuffle, Err(EngineError::InvalidOutcome));
        let state = &table.points()[0].state;
        let hidden: Vec<CardId> = cards_in(table.origin.hidden_cards(0)).collect();
        let kinds = state.kinds_of(&hidden).len();
        assert_eq!(table.candidates(0, 0).unwrap().len(), kinds);
        let crown = card(state, "bird_royalclaim");
        table.identify(0, 0, crown).unwrap();
        let point = &table.points()[0];
        assert_eq!(point.state.hand(0), [crown]);
        assert!(point.unknown.is_empty());
    }

    #[test]
    fn a_card_given_to_another_player_stays_secret() {
        // Law 8.2.6: la Marquise entra in una radura con la Simpatia; si assiste l'Eyrie
        let mut g = marquise_turn();
        g.board[4].tokens.push(Token {
            owner: 2,
            kind: TokenKind::Sympathy,
        });
        let suit = g.map.clearings[4].suit;
        let known = give(&mut g, 0, "bird_crossbow");
        g.reveal(0, &[known], 1 << 1);
        g.start(Step::MoveCount {
            player: 0,
            from: 0,
            to: 4,
        });
        let mut table = Table::new(g, 1).unwrap();
        table.act(0, index(&table, "number:1")).unwrap();
        // un uccello va bene per ogni seme: forse ha dato proprio quello che si conosceva
        assert!(suit.is_some());
        for point in table.points() {
            assert!(point.unknown.is_empty());
            assert_eq!(point.state.supporters(2).len(), 1);
            assert!(!point.state.knows(1, 0, known));
        }
    }

    #[test]
    fn a_spent_card_must_fit_the_clearing() {
        // Law 8.4.2: l'Alleanza spende un sostenitore per la Simpatia nella radura 0 (volpe)
        let mut g = marquise_turn();
        for kind in ["bird_sappers", "mouse_crossbow", "fox_roottea"] {
            let supporter = give(&mut g, 2, kind);
            g.players[2].hand.clear();
            g.alliance_mut(2).supporters.push(supporter);
        }
        g.start(Step::AllianceSpread { player: 2 });
        let mut table = Table::new(g, 0).unwrap();
        table.act(0, index(&table, "clearing:0")).unwrap();
        assert_eq!(table.points()[0].unknown[0].0, Zone::Discard);
        let cards = table.candidates(0, 0).unwrap();
        assert!(!cards.is_empty());
        let state = &table.points()[0].state;
        let fits = |&c: &CardId| [Suit::Fox, Suit::Bird].contains(&state.suit_of(c));
        assert!(cards.iter().all(fits));
        let mouse = card(state, "mouse_crossbow");
        let wrong = table.identify(0, 0, mouse);
        assert_eq!(wrong, Err(EngineError::InvalidOutcome));
    }

    #[test]
    fn a_card_already_named_can_change_place() {
        // l'Alleanza spende un Sostenitore di volpe (Law 8.4.2) e l'Eyrie scarta una carta di
        // troppo: due carte negli scarti, e non si sa quale è di chi
        let mut g = marquise_turn();
        let supporter = give(&mut g, 2, "fox_roottea");
        g.players[2].hand.clear();
        g.alliance_mut(2).supporters.push(supporter);
        g.start(Step::AllianceSpread { player: 2 });
        let mut table = Table::new(g, 0).unwrap();
        table.act(0, index(&table, "clearing:5")).unwrap();
        let thrown = Correction::Lose {
            supporters: false,
            card: None,
            discarded: true,
        };
        table.correct(1, thrown).unwrap();
        let state = table.points()[0].state.clone();
        let (fox, mouse) = ("fox_taxcollector", "mouse_investments");
        for kinds in [[fox, mouse], [mouse, fox]] {
            // il topo può essere solo dell'Eyrie, anche se la volpe si è nominata prima
            let mut table = table.clone();
            for kind in kinds {
                let offered = table.candidates(0, 0).unwrap();
                let is_kind = |&c: &CardId| state.cards.cards[usize::from(c)].kind == kind;
                assert!(offered.iter().any(is_kind), "{kind}");
                table.identify(0, 0, card(&state, kind)).unwrap();
            }
            assert!(table.points()[0].unknown.is_empty());
        }
    }

    #[test]
    fn a_hand_may_fit_only_one_suit() {
        // Law 8.2.6: con due Oltraggi di fila in radure di seme diverso l'Eyrie può non avere carte
        // adatte né per l'uno né per l'altro
        let mut g = marquise_turn();
        for kind in ["bird_sappers", "bunny_cobbler", "mouse_ambush"] {
            give(&mut g, 1, kind);
        }
        let worlds = g.with_other_hands(&g, 1, g.unnamed_cards(0));
        for suit in [Suit::Fox, Suit::Rabbit, Suit::Mouse] {
            let only = |w: &GameState| w.hand(1).iter().all(|&c| w.suit_of(c) == suit);
            assert!(worlds.iter().any(only), "{suit:?}");
        }
    }

    #[test]
    fn the_card_given_in_secret_may_be_the_known_one_or_not() {
        // di una carta data di nascosto si ipotizza la prima adatta in mano: non sempre la stessa
        let mut g = marquise_turn();
        let known = give(&mut g, 0, "bird_crossbow");
        g.reveal(0, &[known], 1 << 1);
        give(&mut g, 0, "bird_sappers");
        let mut rng = Rng::new(0);
        let mut first = |_| g.random_world(1, g.unnamed_cards(1), &mut rng).hand(0)[0] == known;
        let first: Vec<bool> = (0..20).map(&mut first).collect();
        assert!(first.contains(&true) && first.contains(&false));
    }

    #[test]
    fn of_two_equal_cards_the_known_one_leaves() {
        // Law 8.5.2: l'Alleanza mette fra i Sostenitori una delle due, e l'Eyrie ne aveva vista una
        for seen in 0..2 {
            let mut g = marquise_turn();
            let cards = [0; 2].map(|_| give(&mut g, 2, "fox_taxcollector"));
            g.reveal(2, &cards[seen..=seen], 1 << 1);
            g.start(Step::Mobilize { player: 2 });
            let index = g.card_action(cards[0]);
            assert_eq!(g.answer(index, 2, 0), Some(Action::Card(cards[seen])));
        }
    }

    #[test]
    fn what_cannot_have_happened_is_refused_and_changes_nothing() {
        let mut g = marquise_turn();
        g.board[0].warriors[1] = 2;
        g.start(Step::BattleRoll {
            attacker: 0,
            defender: 1,
            clearing: 0,
        });
        let mut table = Table::new(g, 2).unwrap();
        let before = table.points()[0].appearance.clone();
        let illegal = Err(EngineError::IllegalAction);
        assert_eq!(table.act(0, index(&table, "pass")), illegal);
        let invalid = Err(EngineError::InvalidOutcome);
        assert_eq!(table.chance(0, ChanceOutcome::Dice([4, 0])), invalid);
        assert_eq!(table.chance(1, ChanceOutcome::Dice([1, 0])), invalid);
        assert_eq!(table.points()[0].appearance, before);
        assert!(Table::new(table.origin.clone(), 3).is_err());
    }

    #[test]
    fn a_card_that_depends_on_two_hands_is_found() {
        // La Marquise toglie Simpatia e unica Base dalla radura 9 (topo); si assiste l'Eyrie.
        // Law 8.2.3.I e 8.2.4: vanno via i Sostenitori topo e uccello, e gli altri fino a cinque.
        // Law 8.2.6: senza carte adatte in mano alla Marquise, l'Alleanza pesca
        let mut g = marquise_turn();
        g.board[9].warriors[0] = 3;
        g.board[9].buildings.push(Building {
            owner: 2,
            kind: BuildingKind::Base(Suit::Mouse),
        });
        g.board[9].tokens.push(Token {
            owner: 2,
            kind: TokenKind::Sympathy,
        });
        let anvil = give(&mut g, 0, "fox_anvil");
        give(&mut g, 0, "bunny_cobbler");
        let supporters = [
            "mouse_sword",
            "bird_sappers",
            "fox_roottea",
            "fox_ambush",
            "bunny_bakesale",
            "bunny_roottea",
        ];
        for kind in supporters {
            let card = give(&mut g, 2, kind);
            g.alliance_mut(2).supporters.push(card);
        }
        g.players[2].hand.clear();
        g.start(Step::BattleRoll {
            attacker: 0,
            defender: 2,
            clearing: 9,
        });
        let mut table = Table::new(g, 1).unwrap();
        table.chance(0, ChanceOutcome::Dice([3, 3])).unwrap();
        // due carte scartate, e la Marquise le sue le ha ancora
        let kept = |p: &Point| p.unknown.len() == 2 && p.state.hand(0).len() == 2;
        let i = table.points().iter().position(kept).unwrap();
        // l'incudine qui è in mano alla Marquise: se è fra gli scarti nessuna delle sue carte andava
        // bene per l'Oltraggio, e intanto i Sostenitori adatti erano meno di due
        assert!(!table.candidates(i, 0).unwrap().contains(&anvil));
        table.identify(i, 0, anvil).unwrap();
        assert!(table.points()[0].state.discard.contains(&anvil));
    }
}
