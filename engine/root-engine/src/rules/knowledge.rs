//! Carte note (PLAN.md T3.6): quali carte in mano a un giocatore sono state viste da altri.
//! Law 1.2.1: le mani sono nascoste, salvo quando una regola o una carta le rivela (Decifratori,
//! Imboscata ai viandanti, un Dominio preso scoperto).

use serde::Serialize;

use crate::cards::CardId;
use crate::factions::eyrie::DecreeCard;
use crate::factions::keepers::RetinueCard;
use crate::factions::{Faction, FactionState};
use crate::rng::Rng;
use crate::state::GameState;

/// Insieme di carte fisiche, un bit per `CardId` (i mazzi di Root ne hanno 54).
pub(crate) type CardSet = u64;

pub(crate) fn bit(card: CardId) -> CardSet {
    1 << card
}

/// Le carte dell'insieme, in ordine crescente.
pub(crate) fn cards_in(set: CardSet) -> impl Iterator<Item = CardId> {
    (0..CardSet::BITS as CardId).filter(move |&c| set & bit(c) != 0)
}

/// Dove sta una carta.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize)]
pub enum Zone {
    Deck,
    Hand(usize),
    /// Le carte di quella mano viste da qualcun altro (`Player::known`), che sono anche in `Hand`.
    Known(usize),
    /// Law 8.2.3.
    Supporters(usize),
    Discard,
    /// Law 3.3.3: Domini disponibili vicino alla mappa.
    Available,
    Crafted(usize),
    Dominance(usize),
    /// Law 7.4.2: colonna del Decreto.
    Decree(usize),
    /// Law 10.2.6.
    LostSouls,
    /// Law 10.5, 12.5: carte mostrate da Lucertole e Ducato, fuori dalla mano fino alla Sera.
    Shown(usize),
    /// Law 15.5.2: colonna del Seguito.
    Retinue(usize),
}

impl GameState {
    /// Passa a `f` ogni carta con la sua zona: `Some` la sostituisce, `None` la toglie.
    pub(crate) fn map_cards(&mut self, f: &mut impl FnMut(Zone, CardId) -> Option<CardId>) {
        fn put(card: &mut CardId, new: Option<CardId>) -> bool {
            new.map(|new| *card = new).is_some()
        }
        self.deck.retain_mut(|c| put(c, f(Zone::Deck, *c)));
        self.discard.retain_mut(|c| put(c, f(Zone::Discard, *c)));
        self.available_dominance
            .retain_mut(|c| put(c, f(Zone::Available, *c)));
        for (p, player) in self.players.iter_mut().enumerate() {
            player.hand.retain_mut(|c| put(c, f(Zone::Hand(p), *c)));
            player
                .known
                .retain_mut(|(c, _)| put(c, f(Zone::Known(p), *c)));
            player
                .crafted
                .retain_mut(|c| put(c, f(Zone::Crafted(p), *c)));
            player.dominance = player.dominance.and_then(|c| f(Zone::Dominance(p), c));
            match &mut player.state {
                FactionState::Eyrie(e) => {
                    for (i, column) in e.decree.iter_mut().enumerate() {
                        column.retain_mut(|c| match c {
                            DecreeCard::Card(id) => put(id, f(Zone::Decree(i), *id)),
                            DecreeCard::Vizier => true,
                        });
                    }
                }
                FactionState::Alliance(a) => a
                    .supporters
                    .retain_mut(|c| put(c, f(Zone::Supporters(p), *c))),
                FactionState::Lizard(l) => {
                    l.lost_souls.retain_mut(|c| put(c, f(Zone::LostSouls, *c)));
                    l.revealed.retain_mut(|c| put(c, f(Zone::Shown(p), *c)));
                }
                FactionState::Duchy(d) => {
                    d.revealed.retain_mut(|c| put(c, f(Zone::Shown(p), *c)));
                }
                FactionState::Keepers(k) => {
                    for (i, column) in k.retinue.iter_mut().enumerate() {
                        column.retain_mut(|c| match c {
                            RetinueCard::Card(id) => put(id, f(Zone::Retinue(i), *id)),
                            RetinueCard::Faithful => true,
                        });
                    }
                }
                FactionState::Board
                | FactionState::Vagabond(_)
                | FactionState::Riverfolk(_)
                | FactionState::Corvid(_)
                | FactionState::Hundreds(_) => {}
            }
        }
    }

    /// `viewer` ha visto questa carta nella mano di `owner`?
    pub(crate) fn knows(&self, viewer: usize, owner: usize, card: CardId) -> bool {
        let known = &self.players[owner].known;
        known
            .iter()
            .any(|&(c, mask)| c == card && mask & (1 << viewer) != 0)
    }

    /// Le carte che `viewer` non sa dove sono: il mazzo, quelle non note delle mani altrui
    /// (Law 1.2.1) e i Sostenitori delle Alleanze avversarie (Law 8.2.3, coperti).
    pub(crate) fn hidden_cards(&self, viewer: usize) -> CardSet {
        let mut hidden = self.deck.iter().fold(0, |set, &c| set | bit(c));
        for (p, player) in self.players.iter().enumerate() {
            if p == viewer {
                continue;
            }
            for &c in &player.hand {
                if !self.knows(viewer, p, c) {
                    hidden |= bit(c);
                }
            }
            for &c in self.supporters(p) {
                hidden |= bit(c);
            }
        }
        hidden
    }

    /// Le carte `cards` in mano a `owner` diventano note ai seggi della maschera `observers`.
    pub(crate) fn reveal(&mut self, owner: usize, cards: &[CardId], observers: u8) {
        let observers = observers & !(1 << owner);
        let known = &mut self.players[owner].known;
        for &card in cards {
            match known.iter_mut().find(|(c, _)| *c == card) {
                Some((_, mask)) => *mask |= observers,
                None => known.push((card, observers)),
            }
        }
    }

    /// Carte in mano a `owner` che `observer` conosce.
    #[cfg(test)]
    pub(crate) fn known_by(&self, owner: usize, observer: usize) -> Vec<CardId> {
        let known = self.players[owner].known.iter();
        known
            .filter(|(_, mask)| mask & (1 << observer) != 0)
            .map(|&(c, _)| c)
            .collect()
    }

    /// Una carta uscita dalla mano (giocata, scartata, rubata...) non è più nota lì. Le carte
    /// sono fisiche (`CardId` unici): se torna in mano, nessuno sa più dov'è finita.
    pub(crate) fn forget_lost_cards(&mut self) {
        for p in &mut self.players {
            let hand = &p.hand;
            p.known.retain(|(c, _)| hand.contains(c));
        }
        // Law 11.2.3: la mano della Compagnia è scoperta
        if let Some(company) = self.seat_of(Faction::Riverfolk) {
            let p = &mut self.players[company];
            p.known = p.hand.iter().map(|&c| (c, !(1 << company))).collect();
        }
    }

    /// Un mondo possibile per `viewer`, per la ricerca al tavolo (T4.5). Law 1.2.1: le mani sono
    /// nascoste, quindi restano al loro posto solo le carte che `viewer` vede (la sua mano, i
    /// suoi Sostenitori, le carte altrui che gli sono note); mazzo, carte non note delle mani
    /// altrui e Sostenitori delle Alleanze avversarie (Law 8.2.3, coperti) si rimescolano fra
    /// loro conservando le dimensioni. Law 9.3.3–9.3.4: l'ordine delle missioni e gli oggetti
    /// sotto le rovine non li conosce nessuno e si rimescolano anche loro. Il generatore riparte
    /// da `seed`, così dadi e pescate future cambiano da un mondo all'altro. Le carte nascoste
    /// si ordinano prima di mescolarle: il mondo dipende solo da quello che `viewer` sa, quindi
    /// la ricerca non può sbirciare la disposizione vera.
    ///
    /// Limite noto: una carta data da `viewer` ai Sostenitori di un'Alleanza (Oltraggio) non è
    /// tracciata fra le note e finisce nel rimescolamento.
    pub fn determinize(&self, viewer: usize, seed: u64) -> GameState {
        let mut g = self.clone();
        let mut rng = Rng::new(seed);
        let others: Vec<usize> = (0..g.players.len()).filter(|&p| p != viewer).collect();
        let hidden_supporters = |g: &GameState, p: usize| g.players[p].faction == Faction::Alliance;

        let pool: Vec<CardId> = cards_in(g.hidden_cards(viewer)).collect();
        let mut shuffled = rng.permutation(pool.len()).into_iter().map(|i| pool[i]);

        for &p in &others {
            for i in 0..g.players[p].hand.len() {
                let card = g.players[p].hand[i];
                if !g.knows(viewer, p, card) {
                    g.players[p].hand[i] = shuffled.next().unwrap_or(card);
                }
            }
            if hidden_supporters(&g, p) {
                for s in &mut g.alliance_mut(p).supporters {
                    *s = shuffled.next().unwrap_or(*s);
                }
            }
        }
        for d in &mut g.deck {
            *d = shuffled.next().unwrap_or(*d);
        }

        let mut quests = g.quest_deck.clone();
        quests.sort_unstable();
        g.quest_deck = rng
            .permutation(quests.len())
            .into_iter()
            .map(|i| quests[i])
            .collect();

        let mut items: Vec<_> = g.board.iter().flat_map(|c| c.ruin_items.clone()).collect();
        items.sort_unstable_by_key(|&i| i as usize);
        let mut items = rng.permutation(items.len()).into_iter().map(|i| items[i]);
        for c in &mut g.board {
            for item in &mut c.ruin_items {
                *item = items.next().unwrap_or(*item);
            }
        }

        // Law 13.2.2: il tipo dei complotti coperti lo sanno solo i Corvi
        if let Some(corvid) = g.seat_of(Faction::Corvid).filter(|&c| c != viewer) {
            g.shuffle_plots(corvid, &mut rng);
        }

        // delle mani altrui resta noto solo quello che vede `viewer`
        for &p in &others {
            g.players[p]
                .known
                .retain(|&(_, mask)| mask & (1 << viewer) != 0);
        }
        g.forget_lost_cards();
        g.reseed(rng.next_u64());
        g
    }
}

#[cfg(test)]
mod tests {
    use crate::rules::effects::tests::craft_for;
    use crate::rules::effects::CODEBREAKERS;
    use std::sync::Arc;

    use crate::cards::{CardDb, CardId, Item};
    use crate::factions::Faction;
    use crate::map::Map;
    use crate::state::{
        Action, Button, Chance, ChanceOutcome, Config, GameState, Pending, Question, Step,
    };
    use crate::testutil::{clear_hand, game, give};

    fn buttons(g: &crate::state::GameState) -> Vec<Button> {
        match g.pending() {
            Pending::Decision {
                question: Question::Buttons(b),
                ..
            } => b.clone(),
            other => panic!("attesi bottoni, trovato {other:?}"),
        }
    }

    fn press(g: &mut crate::state::GameState, button: Button) {
        let i = buttons(g).iter().position(|&b| b == button).unwrap();
        g.apply(Action::Button(i)).unwrap();
    }

    #[test]
    fn codebreakers_shows_another_hand_once_per_daylight() {
        // Decifratori: una volta nel Giorno guardi la mano di un altro giocatore
        let mut g = game(2);
        craft_for(&mut g, 0, CODEBREAKERS);
        clear_hand(&mut g, 1);
        let anvil = give(&mut g, 1, "fox_anvil");
        let sword = give(&mut g, 1, "mouse_sword");
        g.refresh();
        let (mine, theirs) = (g.observe(0), g.observe(1));
        press(&mut g, Button::Codebreakers);
        assert_eq!(g.legal_actions(), vec![Action::Player(1)]);
        g.apply(Action::Player(1)).unwrap();
        let mut seen = g.known_by(1, 0);
        seen.sort_unstable();
        assert_eq!(seen, {
            let mut v = vec![anvil, sword];
            v.sort_unstable();
            v
        });
        assert!(g.known_by(0, 1).is_empty());
        // chi guarda vede le carte, chi è guardato sa che le ha viste
        assert_ne!(g.observe(0).global, mine.global);
        assert_ne!(g.observe(1).global, theirs.global);
        assert!(!buttons(&g).contains(&Button::Codebreakers));
    }

    #[test]
    fn a_card_is_forgotten_when_it_leaves_the_hand() {
        let mut g = game(2);
        clear_hand(&mut g, 1);
        let anvil = give(&mut g, 1, "fox_anvil");
        let sword = give(&mut g, 1, "mouse_sword");
        g.reveal(1, &[anvil, sword], 0b01);
        g.play_card(1, anvil);
        g.forget_lost_cards();
        assert_eq!(g.known_by(1, 0), vec![sword]);
    }

    #[test]
    fn the_victim_of_stand_and_deliver_knows_the_stolen_card() {
        let mut g = game(2);
        craft_for(&mut g, 0, crate::rules::effects::STAND_AND_DELIVER);
        clear_hand(&mut g, 1);
        give(&mut g, 1, "fox_anvil");
        let sword = give(&mut g, 1, "mouse_sword");
        g.start(Step::Birdsong);
        g.apply(Action::Button(1)).unwrap();
        g.resolve_chance(ChanceOutcome::Index(1)).unwrap();
        assert_eq!(g.known_by(0, 1), vec![sword]);
    }

    #[test]
    fn a_dominance_card_taken_from_the_table_is_known_by_everyone() {
        // Law 3.3.4: le carte Dominio disponibili sono scoperte
        let mut g = game(3);
        clear_hand(&mut g, 0);
        let dom = give(&mut g, 0, "fox_dominance");
        g.play_card(0, dom);
        give(&mut g, 0, "fox_anvil");
        g.refresh();
        press(&mut g, Button::TakeDominance);
        g.apply(Action::Card(dom)).unwrap();
        let anvil = g.hand(0).iter().copied().find(|&c| c != dom).unwrap();
        g.apply(Action::Card(anvil)).unwrap();
        assert_eq!((g.known_by(0, 1), g.known_by(0, 2)), (vec![dom], vec![dom]));
    }

    /// Marquise, Eyrie, Alleanza e Vagabondo dopo la preparazione casuale (mani, Sostenitori,
    /// missioni e oggetti delle rovine già distribuiti).
    fn four_factions() -> GameState {
        let path = format!("{}/../../data/maps/fall.json", env!("CARGO_MANIFEST_DIR"));
        let map = Map::from_json(&std::fs::read_to_string(path).unwrap()).unwrap();
        let cards = CardDb::from_json(include_str!("../../../../data/cards/base.json")).unwrap();
        let factions = vec![
            Faction::Marquise,
            Faction::Eyrie,
            Faction::Alliance,
            Faction::Vagabond,
        ];
        let config = Config {
            factions,
            seed: 7,
            random_suits: false,
        };
        let mut g = GameState::new(Arc::new(map), Arc::new(cards), config).unwrap();
        // preparazione giocata con la prima azione legale finché Sostenitori e rovine sono pronti
        let ready = |g: &GameState| {
            g.supporters(2).len() == 3
                && g.board.iter().map(|c| c.ruin_items.len()).sum::<usize>() == 4
                && !matches!(g.pending(), Pending::Chance(_))
        };
        while !ready(&g) {
            if matches!(g.pending(), Pending::Chance(_)) {
                let outcome = g.sample_chance().unwrap();
                g.resolve_chance(outcome).unwrap();
            } else {
                g.apply(g.legal_actions()[0]).unwrap();
            }
        }
        g
    }

    fn sorted<T: Ord + Clone>(v: &[T]) -> Vec<T> {
        let mut v = v.to_vec();
        v.sort_unstable();
        v
    }

    fn hidden_cards(g: &GameState, viewer: usize) -> Vec<CardId> {
        let mut cards = g.deck().to_vec();
        for p in (0..4).filter(|&p| p != viewer) {
            cards.extend(
                g.hand(p)
                    .iter()
                    .filter(|c| !g.known_by(p, viewer).contains(c)),
            );
            cards.extend(g.supporters(p));
        }
        sorted(&cards)
    }

    #[test]
    fn determinize_reshuffles_only_what_the_viewer_cannot_see() {
        let mut g = four_factions();
        assert_eq!(
            g.supporters(2).len(),
            3,
            "Law 8.3.3: tre Sostenitori iniziali"
        );
        let seen = g.hand(1)[0];
        g.reveal(1, &[seen], 1 << 0);
        let d = g.determinize(0, 42);
        // Law 1.2.1: la propria mano e le carte altrui note non si toccano
        assert_eq!(d.hand(0), g.hand(0));
        assert_eq!(d.hand(1)[0], seen);
        assert_eq!(d.known_by(1, 0), vec![seen]);
        // stesse carte nascoste, stesse dimensioni, tutto il resto pubblico identico
        assert_eq!(hidden_cards(&d, 0), hidden_cards(&g, 0));
        for p in 0..4 {
            assert_eq!(d.hand(p).len(), g.hand(p).len());
        }
        assert_eq!(d.supporters(2).len(), 3);
        assert_eq!(d.deck().len(), g.deck().len());
        assert_eq!(d.discard(), g.discard());
        assert_ne!(
            (d.deck(), d.hand(1), d.hand(2)),
            (g.deck(), g.hand(1), g.hand(2))
        );
        assert_eq!(g.determinize(0, 42), d);
        // niente da sbirciare: da un altro mondo dello stesso viewer si ottiene lo stesso mondo
        assert_eq!(g.determinize(0, 5).determinize(0, 42), d);
        assert_eq!(g.determinize(3, 9).determinize(3, 1), g.determinize(3, 1));
    }

    #[test]
    fn determinize_keeps_the_alliance_viewer_supporters() {
        // Law 8.2.3: l'Alleanza conosce i propri Sostenitori
        let g = four_factions();
        let d = g.determinize(2, 3);
        assert_eq!(d.supporters(2), g.supporters(2));
        assert_eq!(d.hand(2), g.hand(2));
    }

    #[test]
    fn determinize_moves_ruin_items_and_quests_but_not_their_counts() {
        // Law 9.3.3–9.3.4: nessuno sa quale oggetto c'è sotto quale rovina
        let g = four_factions();
        let items = |g: &GameState| {
            let per_ruin: Vec<usize> = g.board.iter().map(|c| c.ruin_items.len()).collect();
            let all: Vec<_> = g.board.iter().flat_map(|c| c.ruin_items.clone()).collect();
            (per_ruin, all)
        };
        let (counts, all) = items(&g);
        assert!(all.len() == 4, "quattro oggetti sotto le rovine");
        let worlds: Vec<GameState> = (0..20).map(|s| g.determinize(3, s)).collect();
        for d in &worlds {
            let (c, a) = items(d);
            assert_eq!(c, counts);
            let ids = |v: &[Item]| sorted(&v.iter().map(|&i| i as usize).collect::<Vec<_>>());
            assert_eq!(ids(&a), ids(&all));
            assert_eq!(sorted(&d.quest_deck), sorted(&g.quest_deck));
        }
        assert!(worlds.iter().any(|d| items(d).1 != all));
        assert!(worlds.iter().any(|d| d.quest_deck != g.quest_deck));
    }

    #[test]
    fn determinize_reseeds_the_future_chance_events() {
        let g = four_factions();
        let dice = |mut g: GameState| {
            g.pending = Pending::Chance(Chance::BattleDice);
            (0..8)
                .map(|_| g.sample_chance().unwrap())
                .collect::<Vec<_>>()
        };
        assert_ne!(dice(g.determinize(0, 1)), dice(g.determinize(0, 2)));
        assert_ne!(dice(g.determinize(0, 1)), dice(g.clone()));
    }
}
