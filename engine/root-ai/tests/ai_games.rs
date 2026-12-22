//! Test di integrazione e qualità per il crate `root-ai`.

use std::sync::Arc;

use root_ai::cards;
use root_ai::combat::{predict_battle, BattleOverrides};
use root_ai::{AiDifficulty, TuberAi};
use root_engine::{CardDb, Config, Faction, GameState, Map, Pending, Rng};

fn load_map(name: &str) -> Arc<Map> {
    let path = format!("{}/../../data/maps/{name}.json", env!("CARGO_MANIFEST_DIR"));
    Arc::new(Map::from_json(&std::fs::read_to_string(path).unwrap()).unwrap())
}

fn load_cards() -> Arc<CardDb> {
    let path = format!("{}/../../data/cards/base.json", env!("CARGO_MANIFEST_DIR"));
    Arc::new(CardDb::from_json(&std::fs::read_to_string(path).unwrap()).unwrap())
}

fn resolve_all_chances(g: &mut GameState) {
    while matches!(g.pending(), Pending::Chance(_)) {
        let out = g.sample_chance().unwrap();
        g.resolve_chance(out).unwrap();
    }
}

fn play_ai_game(
    map_name: &str,
    factions: Vec<Faction>,
    difficulties: &[Option<AiDifficulty>], // None = Random
    seed: u64,
    random_suits: bool,
    max_decisions: usize,
) -> (Option<Vec<usize>>, usize, Vec<u32>) {
    let map = load_map(map_name);
    let cards = load_cards();
    let cfg = Config {
        factions: factions.clone(),
        seed,
        random_suits,
    };
    let mut g = GameState::new(map, cards, cfg).unwrap();
    resolve_all_chances(&mut g);

    let mut ais: Vec<Option<TuberAi>> = difficulties
        .iter()
        .enumerate()
        .map(|(i, d)| {
            d.map(|diff| TuberAi::new(diff, seed.wrapping_mul(31).wrapping_add(i as u64 + 1)))
        })
        .collect();
    let mut rand_rng = Rng::new(seed ^ 0xA5A5_5A5A);

    let mut decisions = 0;
    while decisions < max_decisions {
        match g.pending() {
            Pending::GameOver { winners } => {
                let vps = (0..g.num_players()).map(|p| g.vp(p)).collect();
                return (Some(winners.clone()), decisions, vps);
            }
            Pending::Chance(_) => resolve_all_chances(&mut g),
            Pending::Decision { player, .. } => {
                let p = *player;
                let action = if let Some(ai) = &mut ais[p] {
                    ai.choose_action(&g).expect("azione legale dall'IA")
                } else {
                    let legal = g.legal_actions();
                    let idx = rand_rng.below(legal.len() as u64) as usize;
                    legal[idx]
                };
                g.apply(action).unwrap();
                resolve_all_chances(&mut g);
                decisions += 1;
            }
        }
    }
    let vps = (0..g.num_players()).map(|p| g.vp(p)).collect();
    (None, decisions, vps)
}

#[test]
fn constants_match_difficulty_profiles() {
    let h = AiDifficulty::Hard.constants();
    let m = AiDifficulty::Medium.constants();
    let e = AiDifficulty::Easy.constants();

    assert_eq!(h.random_decision_chance, 0.0);
    assert_eq!(m.random_decision_chance, 0.05);
    assert_eq!(e.random_decision_chance, 0.10);

    assert_eq!(
        (
            h.enemy_token_scalar,
            m.enemy_token_scalar,
            e.enemy_token_scalar
        ),
        (10, 3, 1)
    );
    assert_eq!(
        (
            h.intervene_with_turns_to_win,
            m.intervene_with_turns_to_win,
            e.intervene_with_turns_to_win
        ),
        (3.5, 2.0, 0.0)
    );
    assert_eq!(
        (
            h.woodland_revolt_threshold,
            m.woodland_revolt_threshold,
            e.woodland_revolt_threshold
        ),
        (0, 1, 2)
    );
    assert_eq!(
        (
            h.eyrie_invisibly_random_decision_chance,
            m.eyrie_invisibly_random_decision_chance,
            e.eyrie_invisibly_random_decision_chance
        ),
        (0.0, 0.08, 0.30)
    );
    assert_eq!(AiDifficulty::parse("hard"), Some(AiDifficulty::Hard));
    assert_eq!(AiDifficulty::parse("normal"), Some(AiDifficulty::Medium));
    assert_eq!(AiDifficulty::parse("novice"), Some(AiDifficulty::Easy));
    assert_eq!(AiDifficulty::parse("invalid"), None);
}

#[test]
fn predict_battle_exact_expectations() {
    let map = load_map("fall");
    let cards = load_cards();
    let cfg = Config {
        factions: vec![Faction::Marquise, Faction::Alliance],
        seed: 7,
        random_suits: false,
    };
    let g = GameState::new(map, cards, cfg).unwrap();

    // 3 guerrieri vs 0 guerrieri + 2 segnalini: media di max(d1, d2) su 16 esiti = 34/16 = 2.125
    // Indifeso: min(2, att_roll + 1) -> solo (0,0) dà 1, gli altri 15 danno 2 => 31/16 = 1.9375
    let pred_undef = predict_battle(
        &g,
        0,
        0,
        1,
        BattleOverrides {
            att_warriors: Some(3),
            def_warriors: Some(0),
            att_tokens: Some(0),
            def_tokens: Some(2),
            att_extra_hits: Some(0),
            def_extra_hits: Some(0),
        },
    );
    // Difensore è Alleanza -> Guerriglia: att_roll = min(d1, d2), limitato a def_w + def_assets = 2
    // su (3,3) il tiro 3 è limitato a 2 => somma = 13/16; indifeso min(2, min(d1,d2)+1) => 25/16
    assert!((pred_undef.expected_hits - 13.0 / 16.0).abs() < 1e-9);
    assert!((pred_undef.expected_removed_enemy_tokens - 25.0 / 16.0).abs() < 1e-9);
    assert_eq!(pred_undef.expected_damages, 0.0);

    // Alleanza attacca Marchesa: nessuna Guerriglia, att_roll = max(d1, d2) = 34/16, def_roll = 14/16
    let pred_std = predict_battle(
        &g,
        0,
        1,
        0,
        BattleOverrides {
            att_warriors: Some(3),
            def_warriors: Some(3),
            att_tokens: Some(0),
            def_tokens: Some(0),
            att_extra_hits: Some(0),
            def_extra_hits: Some(0),
        },
    );
    assert!((pred_std.expected_hits - 34.0 / 16.0).abs() < 1e-9);
    assert!((pred_std.expected_damages - 14.0 / 16.0).abs() < 1e-9);
}

#[test]
fn card_values_match_extracted_table() {
    let cards_db = load_cards();
    let find = |kind: &str| {
        cards_db
            .cards
            .iter()
            .find(|c| c.kind == kind)
            .expect("carta presente nel mazzo base")
    };
    assert_eq!(cards::base_card_value(find("bird_ambush")), (101, 0));
    assert_eq!(cards::base_card_value(find("bird_brutaltactics")), (75, 75));
    assert_eq!(cards::base_card_value(find("bird_royalclaim")), (95, -95));
    assert_eq!(cards::base_card_value(find("mouse_codebreakers")), (0, 0));
    assert_eq!(cards::base_card_value(find("fox_anvil")), (70, -60));
}

#[test]
fn deterministic_with_same_seed() {
    let factions = vec![
        Faction::Marquise,
        Faction::Eyrie,
        Faction::Alliance,
        Faction::Vagabond,
    ];
    let diffs = [
        Some(AiDifficulty::Hard),
        Some(AiDifficulty::Medium),
        Some(AiDifficulty::Easy),
        Some(AiDifficulty::Hard),
    ];
    let r1 = play_ai_game("fall", factions.clone(), &diffs, 42, true, 2500);
    let r2 = play_ai_game("fall", factions, &diffs, 42, true, 2500);
    assert_eq!(r1, r2);
}

#[test]
fn plays_clean_games_on_all_maps_and_factions() {
    let maps = ["fall", "winter", "lake", "mountain"];
    let factions = vec![
        Faction::Marquise,
        Faction::Eyrie,
        Faction::Alliance,
        Faction::Vagabond,
    ];
    let diffs = [
        Some(AiDifficulty::Hard),
        Some(AiDifficulty::Hard),
        Some(AiDifficulty::Hard),
        Some(AiDifficulty::Hard),
    ];
    let mut finished = 0;
    for (i, map) in maps.iter().enumerate() {
        let (winners, _decs, _vps) =
            play_ai_game(map, factions.clone(), &diffs, 100 + i as u64, false, 4000);
        if winners.is_some() {
            finished += 1;
        }
    }
    assert_eq!(
        finished, 4,
        "tutte e 4 le mappe devono arrivare a fine partita"
    );

    // Anche con due Vagabondi (Law 9.7)
    let two_vb = vec![
        Faction::Marquise,
        Faction::Eyrie,
        Faction::Vagabond,
        Faction::Vagabond,
    ];
    let (winners, _, _) = play_ai_game("fall", two_vb, &diffs, 555, true, 4000);
    assert!(winners.is_some(), "partita con due Vagabondi completata");
}

#[test]
fn base_ais_play_clean_games_against_every_expansion() {
    // Le domande nuove poste alle fazioni base (servizi della Compagnia, Esposizione, reliquie da
    // rimettere nelle foreste) non devono bloccare le loro IA. Le espansioni giocano a caso.
    let expansions = [
        Faction::Lizard,
        Faction::Riverfolk,
        Faction::Duchy,
        Faction::Corvid,
        Faction::Hundreds,
        Faction::Keepers,
    ];
    let base = [
        Faction::Marquise,
        Faction::Eyrie,
        Faction::Alliance,
        Faction::Vagabond,
    ];
    let hard = Some(AiDifficulty::Hard);
    for (i, expansion) in expansions.into_iter().enumerate() {
        for (j, map) in ["fall", "winter", "lake", "mountain"]
            .into_iter()
            .enumerate()
        {
            let mut factions = vec![expansion, expansions[(i + j) % 6]];
            factions.extend(base.iter().cycle().skip(j).take(3));
            factions.dedup();
            let diffs = [hard; 5];
            let seed = 900 + (10 * i + j) as u64;
            let (winners, decisions, vps) =
                play_ai_game(map, factions.clone(), &diffs, seed, false, 6000);
            assert!(
                winners.is_some(),
                "{factions:?} su {map}: {decisions} decisioni, punti {vps:?}"
            );
        }
    }
}

#[test]
fn hard_ai_crushes_random_both_seats() {
    let games = 20;
    let mut marquise_wins = 0;
    let mut eyrie_wins = 0;
    for seed in 1..=games {
        let (w1, _, _) = play_ai_game(
            "fall",
            vec![Faction::Marquise, Faction::Eyrie],
            &[Some(AiDifficulty::Hard), None],
            seed,
            true,
            3000,
        );
        if w1.as_ref().is_some_and(|w| w.contains(&0)) {
            marquise_wins += 1;
        }
        let (w2, _, _) = play_ai_game(
            "fall",
            vec![Faction::Marquise, Faction::Eyrie],
            &[None, Some(AiDifficulty::Hard)],
            seed + 1000,
            true,
            3000,
        );
        if w2.as_ref().is_some_and(|w| w.contains(&1)) {
            eyrie_wins += 1;
        }
    }
    assert!(
        marquise_wins >= 18,
        "Marquise Hard deve battere Random >= 90%: {marquise_wins}/{games}"
    );
    assert!(
        eyrie_wins >= 18,
        "Eyrie Hard deve battere Random >= 90%: {eyrie_wins}/{games}"
    );
}

#[test]
fn hard_ai_beats_three_randoms_on_all_four_factions() {
    let factions = vec![
        Faction::Marquise,
        Faction::Eyrie,
        Faction::Alliance,
        Faction::Vagabond,
    ];
    let games = 12;
    for seat in 0..4 {
        let mut diffs = [None; 4];
        diffs[seat] = Some(AiDifficulty::Hard);
        let mut wins = 0;
        for seed in 1..=games {
            let (w, _, _) = play_ai_game(
                "fall",
                factions.clone(),
                &diffs,
                seed + (seat as u64) * 100,
                true,
                4000,
            );
            if w.as_ref().is_some_and(|ws| ws.contains(&seat)) {
                wins += 1;
            }
        }
        assert!(
            wins >= 9,
            "fazione {:?} Hard deve battere 3 Random >= 75%: {wins}/{games}",
            factions[seat]
        );
    }
}
