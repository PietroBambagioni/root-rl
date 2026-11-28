//! T3.1: scheletro del motore. Mappa e mazzo da JSON, nodi di caso, turno vuoto, clone.

use std::sync::Arc;

use root_engine::{
    Action, Button, CardDb, Chance, ChanceOutcome, Config, EngineError, Faction, GameState, Map,
    Pending, Question, Suit,
};

fn data(path: &str) -> String {
    let full = format!("{}/../../data/{}", env!("CARGO_MANIFEST_DIR"), path);
    std::fs::read_to_string(&full).unwrap_or_else(|e| panic!("{full}: {e}"))
}

fn fall() -> Arc<Map> {
    Arc::new(Map::from_json(&data("maps/fall.json")).unwrap())
}

fn base_deck() -> Arc<CardDb> {
    Arc::new(CardDb::from_json(&data("cards/base.json")).unwrap())
}

fn config(players: usize, seed: u64) -> Config {
    Config {
        factions: vec![Faction::Generic; players],
        seed,
        random_suits: false,
    }
}

fn new_game(players: usize, seed: u64) -> GameState {
    GameState::new(fall(), base_deck(), config(players, seed)).unwrap()
}

/// Risolve il nodo di caso in attesa con il RNG dello stato.
fn roll(g: &mut GameState) {
    let outcome = g.sample_chance().unwrap();
    g.resolve_chance(outcome).unwrap();
}

fn end_daylight() -> Action {
    Action::Button(0)
}

#[test]
fn fall_map_loads() {
    let m = fall();
    assert_eq!(m.clearings.len(), 12);
    assert_eq!(m.clearings[0].suit, Some(Suit::Fox));
    assert!(m.clearings[0].corner);
    let paths: usize = m.adjacent.iter().map(Vec::len).sum::<usize>() / 2;
    assert_eq!(paths, 18);
    // Law 2.2.1: l'adiacenza tramite sentiero è simmetrica
    for (a, near) in m.adjacent.iter().enumerate() {
        for &b in near {
            assert!(m.adjacent[b].contains(&a), "{a}-{b} non simmetrico");
        }
    }
}

#[test]
fn base_deck_has_54_cards() {
    assert_eq!(base_deck().cards.len(), 54);
}

#[test]
fn two_players_remove_dominance_cards() {
    // Law 5.1.3: con due giocatori si tolgono le quattro carte Dominio
    let g = new_game(2, 1);
    assert_eq!(g.pending(), &Pending::Chance(Chance::Shuffle { cards: 50 }));
    let g = new_game(3, 1);
    assert_eq!(g.pending(), &Pending::Chance(Chance::Shuffle { cards: 54 }));
}

#[test]
fn player_count_out_of_range_is_rejected() {
    for players in [1, 6] {
        let err = GameState::new(fall(), base_deck(), config(players, 1)).unwrap_err();
        assert_eq!(err, EngineError::InvalidConfig);
    }
}

#[test]
fn duplicate_factions_are_rejected() {
    // Law 5.1.1: una fazione per giocatore (Generic solo per i test)
    let config = Config {
        factions: vec![Faction::Eyrie, Faction::Marquise, Faction::Eyrie],
        seed: 1,
        random_suits: false,
    };
    let err = GameState::new(fall(), base_deck(), config).unwrap_err();
    assert_eq!(err, EngineError::InvalidConfig);
}

#[test]
fn injected_shuffle_sets_deck_order_then_deals_three() {
    // Law 5.1.3: si mescola il mazzo, poi ogni giocatore pesca tre carte
    let mut g = new_game(2, 1);
    let before: Vec<_> = g.deck().to_vec();
    let reversed: Vec<usize> = (0..50).rev().collect();
    g.resolve_chance(ChanceOutcome::Permutation(reversed))
        .unwrap();
    let mut expected = before.clone();
    expected.reverse();
    // la cima del mazzo è l'inizio della lista: il primo giocatore pesca le prime tre
    assert_eq!(g.hand(0), &expected[0..3]);
    assert_eq!(g.hand(1), &expected[3..6]);
    assert_eq!(g.deck(), &expected[6..]);
}

#[test]
fn invalid_shuffle_outcome_is_rejected() {
    let mut g = new_game(2, 1);
    let not_a_permutation = vec![0; 50];
    let err = g
        .resolve_chance(ChanceOutcome::Permutation(not_a_permutation))
        .unwrap_err();
    assert_eq!(err, EngineError::InvalidOutcome);
    assert!(matches!(g.pending(), Pending::Chance(_)));
}

#[test]
fn empty_game_walks_through_turns() {
    // Law 1.4.1: Alba, Giorno, Sera; poi tocca al giocatore successivo
    let mut g = new_game(2, 7);
    roll(&mut g);
    let daylight = |player| Pending::Decision {
        player,
        question: Question::Buttons(vec![Button::EndDaylight]),
    };
    assert_eq!(g.pending(), &daylight(0));
    assert_eq!(g.legal_actions(), vec![end_daylight()]);
    assert_eq!(g.turn(), 1);
    g.apply(end_daylight()).unwrap();
    assert_eq!(g.pending(), &daylight(1));
    g.apply(end_daylight()).unwrap();
    assert_eq!(g.pending(), &daylight(0));
    assert_eq!(g.turn(), 2);
}

#[test]
fn actions_and_outcomes_only_when_expected() {
    let mut g = new_game(2, 7);
    assert_eq!(
        g.apply(end_daylight()).unwrap_err(),
        EngineError::NoPendingDecision
    );
    roll(&mut g);
    assert_eq!(
        g.apply(Action::Button(1)).unwrap_err(),
        EngineError::IllegalAction
    );
    assert_eq!(g.sample_chance().unwrap_err(), EngineError::NoPendingChance);
}

#[test]
fn same_seed_same_game_different_seed_different_game() {
    let (mut a, mut b, mut c) = (new_game(4, 42), new_game(4, 42), new_game(4, 43));
    roll(&mut a);
    roll(&mut b);
    roll(&mut c);
    assert_eq!(a.deck(), b.deck());
    assert_eq!(a.hand(3), b.hand(3));
    assert_ne!(a.deck(), c.deck());
}

#[test]
fn clone_is_independent() {
    let mut g = new_game(2, 5);
    roll(&mut g);
    let snapshot = g.clone();
    g.apply(end_daylight()).unwrap();
    assert_ne!(g.pending(), snapshot.pending());
    assert_eq!(snapshot.legal_actions(), vec![end_daylight()]);
}

#[test]
fn all_four_maps_load() {
    // Winter ha i semi casuali (assegnati dal setup); Mountain ha sentieri chiusi, che non
    // contano per l'adiacenza finché non vengono aperti
    for (name, paths, fixed_suits) in [
        ("fall", 18, true),
        ("winter", 16, false),
        ("lake", 17, true),
        ("mountain", 15, true),
    ] {
        let m = Map::from_json(&data(&format!("maps/{name}.json"))).unwrap();
        assert_eq!(m.clearings.len(), 12, "{name}");
        let n: usize = m.adjacent.iter().map(Vec::len).sum::<usize>() / 2;
        assert_eq!(n, paths, "{name}");
        assert_eq!(
            m.clearings.iter().all(|c| c.suit.is_some()),
            fixed_suits,
            "{name}"
        );
        // Law 3.3.1.II: due coppie di angoli opposti che coprono i quattro angoli
        let mut paired: Vec<usize> = m.opposite_corners.iter().flatten().copied().collect();
        paired.sort_unstable();
        let corners: Vec<usize> = (0..12).filter(|&c| m.clearings[c].corner).collect();
        assert_eq!(paired, corners, "{name}");
    }
}

fn suit_counts(g: &GameState) -> [usize; 3] {
    let mut counts = [0; 3];
    for c in &g.map().clearings {
        counts[c.suit.expect("ogni radura ha un seme") as usize] += 1;
    }
    counts
}

#[test]
fn random_suits_come_from_the_shuffled_markers() {
    // Law A.1: 12 segnalini (4 per seme) mescolati, uno per radura, prima del resto del setup
    let config = Config {
        random_suits: true,
        ..config(2, 7)
    };
    let mut g = GameState::new(fall(), base_deck(), config).unwrap();
    assert_eq!(
        g.pending(),
        &Pending::Chance(Chance::SuitMarkers { clearings: 12 })
    );
    let perm: Vec<usize> = (0..12).rev().collect();
    g.resolve_chance(ChanceOutcome::Permutation(perm)).unwrap();
    // la radura 0 riceve l'ultimo segnalino (un topo), la 11 il primo (una volpe)
    assert_eq!(g.map().clearings[0].suit, Some(Suit::Mouse));
    assert_eq!(g.map().clearings[11].suit, Some(Suit::Fox));
    assert_eq!(suit_counts(&g), [4, 4, 4]);
    // poi il setup di sempre: il mescolamento del mazzo
    assert!(matches!(
        g.pending(),
        Pending::Chance(Chance::Shuffle { .. })
    ));
    // la mappa condivisa non cambia
    assert_eq!(fall().clearings[0].suit, Some(Suit::Fox));
}

#[test]
fn random_suits_differ_between_seeds_and_printed_ones_stay_otherwise() {
    let suits = |seed: u64| {
        let config = Config {
            random_suits: true,
            ..config(2, seed)
        };
        let mut g = GameState::new(fall(), base_deck(), config).unwrap();
        roll(&mut g);
        assert_eq!(suit_counts(&g), [4, 4, 4]);
        g.map().clearings.iter().map(|c| c.suit).collect::<Vec<_>>()
    };
    assert_ne!(suits(1), suits(2));
    let g = new_game(2, 1);
    assert!(matches!(
        g.pending(),
        Pending::Chance(Chance::Shuffle { .. })
    ));
    assert_eq!(g.map(), &*fall());
}

#[test]
fn maps_without_printed_suits_always_use_the_markers() {
    // Law A.1: sull'Inverno non ci sono semi stampati
    let winter = Arc::new(Map::from_json(&data("maps/winter.json")).unwrap());
    let mut g = GameState::new(winter, base_deck(), config(2, 3)).unwrap();
    assert_eq!(
        g.pending(),
        &Pending::Chance(Chance::SuitMarkers { clearings: 12 })
    );
    assert_eq!(
        g.resolve_chance(ChanceOutcome::Permutation(vec![0; 12])),
        Err(EngineError::InvalidOutcome)
    );
    roll(&mut g);
    assert_eq!(suit_counts(&g), [4, 4, 4]);
}
