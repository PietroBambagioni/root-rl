//! Valutazione esatta delle battaglie (`BattlePredictions`, `BattleEvaluation`)
//! ed effetti di battaglia (`Armorers`, `BrutalTactics`, `Sappers`).

use root_engine::{
    BattleMods, BuildingKind, CardId, Faction, GameState, Leader, Relationship, TokenKind,
};

use crate::constants::AiConstants;
use crate::profile::{self, round_ties_even};

/// Aspettativa esatta su tutti i 16 esiti `(d1, d2) in 0..=3 x 0..=3`.
#[derive(Clone, Copy, Debug, Default)]
pub struct BattlePredictions {
    pub expected_hits: f64,
    pub expected_removed_enemy_tokens: f64,
    pub expected_damages: f64,
    pub expected_lost_tokens: f64,
}

/// Override opzionali per simulare battaglie ipotetiche (es. dopo un movimento).
#[derive(Clone, Copy, Debug, Default)]
pub struct BattleOverrides {
    pub att_warriors: Option<i32>,
    pub def_warriors: Option<i32>,
    pub att_tokens: Option<i32>,
    pub def_tokens: Option<i32>,
    pub att_extra_hits: Option<i32>,
    pub def_extra_hits: Option<i32>,
}

/// Pezzi combattenti di `player` nella radura (per il Vagabondo: spade integre).
pub fn battle_piece_count(state: &GameState, player: usize, clearing: usize) -> i32 {
    if state.faction(player) == Faction::Vagabond {
        // BattlePredictions.GetBattlePieceCount: se fuori radura (simulazione movimento), usa comunque le spade integre
        i32::from(state.vagabond_undamaged_swords(player))
    } else {
        i32::from(state.board()[clearing].warriors[player])
    }
}

/// Edifici + segnalini (pezzi non guerrieri) di `player` nella radura.
pub fn asset_count(state: &GameState, player: usize, clearing: usize) -> i32 {
    let cs = &state.board()[clearing];
    (cs.buildings_of(player) + cs.tokens_of(player)) as i32
}

/// Colpi extra di fazione in battaglia nel gioco base (solo Comandante delle Aquile in attacco).
fn extra_hits(state: &GameState, player: usize, attacking: bool, warriors: i32) -> i32 {
    if attacking
        && warriors > 0
        && state.faction(player) == Faction::Eyrie
        && state.leader(player) == Some(Leader::Commander)
    {
        1
    } else {
        0
    }
}

/// `BattlePredictions.PredictBattle`: media esatta sui 16 esiti dei dadi `0..=3 x 0..=3`.
pub fn predict_battle(
    state: &GameState,
    clearing: usize,
    attacker: usize,
    defender: usize,
    overrides: BattleOverrides,
) -> BattlePredictions {
    let att_w = overrides
        .att_warriors
        .unwrap_or_else(|| battle_piece_count(state, attacker, clearing));
    let def_w = overrides
        .def_warriors
        .unwrap_or_else(|| battle_piece_count(state, defender, clearing));
    let att_assets = overrides
        .att_tokens
        .unwrap_or_else(|| asset_count(state, attacker, clearing));
    let def_assets = overrides
        .def_tokens
        .unwrap_or_else(|| asset_count(state, defender, clearing));

    let att_extra = overrides
        .att_extra_hits
        .unwrap_or_else(|| extra_hits(state, attacker, true, att_w));
    let def_extra = overrides
        .def_extra_hits
        .unwrap_or_else(|| extra_hits(state, defender, false, def_w));

    // Law 8.2.2: Guerriglia dell'Alleanza (il difensore prende il dado più alto)
    let defender_takes_high = state.faction(defender) == Faction::Alliance;

    let (mut sum_hits, mut sum_removed, mut sum_dmg, mut sum_lost) = (0i32, 0i32, 0i32, 0i32);
    for d1 in 0..=3i32 {
        for d2 in 0..=3i32 {
            let (att_roll, def_roll) = if defender_takes_high {
                (d1.min(d2), d1.max(d2))
            } else {
                (d1.max(d2), d1.min(d2))
            };
            // Come in tuber-canis: extra_hits è sommato al tetto prima del min con il dado
            let att_cap = (att_w + att_extra).max(0);
            let def_cap = (def_w + def_extra).max(0);
            let att_hits_raw = att_cap.min(att_roll);
            let def_hits_raw = def_cap.min(def_roll);

            let hits = att_hits_raw.min(def_w + def_assets);
            let removed = if def_w == 0 && att_w > 0 {
                // Indifeso: att_roll + 1 limitato agli asset difensivi
                def_assets.min(att_roll + 1)
            } else {
                (att_hits_raw - def_w).min(def_assets).max(0)
            };

            let dmg = def_hits_raw.min(att_w + att_assets);
            let lost = (dmg - att_w).max(0);

            sum_hits += hits;
            sum_removed += removed;
            sum_dmg += dmg;
            sum_lost += lost;
        }
    }

    BattlePredictions {
        expected_hits: f64::from(sum_hits) / 16.0,
        expected_removed_enemy_tokens: f64::from(sum_removed) / 16.0,
        expected_damages: f64::from(sum_dmg) / 16.0,
        expected_lost_tokens: f64::from(sum_lost) / 16.0,
    }
}

/// `BattleEvaluation.FactionTokenValue`: peso medio degli edifici/segnalini di `target` in `clearing`.
pub fn faction_token_value(state: &GameState, clearing: usize, target: usize) -> f64 {
    let cs = &state.board()[clearing];
    let mut sum = 0.0;
    let mut count = 0usize;
    for b in &cs.buildings {
        if b.owner == target {
            sum += match b.kind {
                BuildingKind::Base(_) => 4.0,
                _ => 2.0,
            };
            count += 1;
        }
    }
    for t in &cs.tokens {
        if t.owner == target {
            sum += match t.kind {
                TokenKind::Sympathy => 1.0,
                _ => 2.0,
            };
            count += 1;
        }
    }
    if count == 0 {
        0.0
    } else {
        sum / (count as f64)
    }
}

/// Contesto extra di fazione per `AdditionalBattleScoreModifiers`.
#[derive(Clone, Copy, Debug, Default)]
pub struct BattleEvalContext {
    /// Piano di attacco Marchesa: `(clearing, defender)` se le marce sono già completate.
    pub marquise_plan_attack: Option<(usize, usize)>,
    /// Aquile: turmoil previsto in questo turno.
    pub eyrie_turmoil_predicted: bool,
}

/// `BattleEvaluation.ValueForBattle`: calcola il punteggio della battaglia e le predizioni.
#[allow(clippy::too_many_arguments)]
pub fn value_for_battle(
    state: &GameState,
    viewer: usize,
    clearing: usize,
    attacker: usize,
    defender: usize,
    overrides: BattleOverrides,
    c: &AiConstants,
    ctx: BattleEvalContext,
) -> (i32, BattlePredictions) {
    if viewer == defender || !state.are_enemies(viewer, defender) {
        return (-1, BattlePredictions::default());
    }

    let pred = predict_battle(state, clearing, attacker, defender, overrides);
    let att_w = overrides
        .att_warriors
        .unwrap_or_else(|| battle_piece_count(state, attacker, clearing));
    let def_w = overrides
        .def_warriors
        .unwrap_or_else(|| battle_piece_count(state, defender, clearing));
    let att_assets = overrides
        .att_tokens
        .unwrap_or_else(|| asset_count(state, attacker, clearing));
    let def_assets = overrides
        .def_tokens
        .unwrap_or_else(|| asset_count(state, defender, clearing));

    let h = pred.expected_hits;
    let r = pred.expected_removed_enemy_tokens;
    let d = pred.expected_damages;
    let l = pred.expected_lost_tokens;

    let mut score = 0.0f64;

    // 1. Attrito (differenza colpi)
    let attrition_factor = if r <= 0.01 && def_assets > 0 && att_w >= def_w {
        f64::from(def_assets)
    } else {
        f64::from(c.combat_warrior_difference_factor)
    };
    score += attrition_factor * (h - d);

    // 2. Rimozione edifici/segnalini nemici
    score += faction_token_value(state, clearing, defender) * f64::from(c.enemy_token_scalar) * r;

    // 3. Perdita propri edifici/segnalini
    if attacker == viewer {
        score += -2.0 * f64::from(c.enemy_token_scalar) * l;
    }

    // 4. Variazione valore del governo nella radura
    let mut post_diff = [0i32; root_engine::MAX_PLAYERS];
    post_diff[attacker] = -round_ties_even(d);
    post_diff[defender] = -round_ties_even(h);
    let before_ruler = profile::ruler_with_diff(state, clearing, None);
    let after_ruler = profile::ruler_with_diff(state, clearing, Some(&post_diff));
    let before_val = profile::having_rule_value(state, viewer, clearing, None, c);
    let after_val = profile::having_rule_value(state, viewer, clearing, Some(&post_diff), c);
    let rule_scalar = if after_ruler != before_ruler
        && after_ruler != Some(attacker)
        && before_ruler != Some(attacker)
    {
        0.01
    } else {
        1.0
    };
    score += f64::from(after_val - before_val) * rule_scalar;

    // 5. Penalità difensore/attaccante indifeso
    if (att_w - round_ties_even(d)).max(0) == 0 && att_assets > 0 && l <= 0.01 {
        score += -0.25 * f64::from(att_assets) * f64::from(c.enemy_token_scalar);
    }

    // 6. Buff Dominio (sottratto come in tuber-canis)
    score -= f64::from(profile::valuable_move_target_for_dominance_buff(
        state, viewer, clearing,
    ));

    // 7. Pressione sul leader in VP
    score += f64::from(state.vp(defender)) * f64::from(c.combat_intervention_factor);

    // 8. Modificatori specifici del difensore
    match state.faction(defender) {
        Faction::Alliance => {
            let suit = state.map().clearings[clearing].suit;
            let unbuilt_base = suit.is_some_and(|s| state.alliance_has_unbuilt_base(defender, s));
            let has_symp = state.alliance_is_sympathetic(defender, clearing);
            if unbuilt_base && has_symp && r > (1.0 / 3.0) {
                let revolt_val = revolt_threat_value(state, viewer, clearing);
                let revolt_bonus =
                    if revolt_val >= 4.0 { 15 } else { 0 } + round_ties_even(2.0 * revolt_val);
                score += f64::from(revolt_bonus);
            }
            if has_symp && r > 0.0 {
                score -=
                    f64::from(profile::outrage_penalty(state, viewer, clearing, defender, c) / 2);
            }
        }
        Faction::Vagabond => {
            let max_vp = (0..state.num_players())
                .map(|p| state.vp(p))
                .max()
                .unwrap_or(0);
            let is_leader = state.vp(defender) == max_vp;
            let all_items: usize = state
                .vagabond_items(defender)
                .iter()
                .map(|&(_, _, n)| usize::from(n))
                .sum();
            let damaged: usize = state
                .vagabond_items(defender)
                .iter()
                .filter(|&&(_, st, _)| st.damaged)
                .map(|&(_, _, n)| usize::from(n))
                .sum();
            if state.vp(defender) < 20 || !is_leader || damaged >= all_items / 2 {
                score -= 1000.0;
            }
            if viewer == defender || !state.are_enemies(viewer, defender) {
                score -= 1000.0;
            }
        }
        _ => {}
    }

    // 9. Modificatori specifici dell'attaccante (`AdditionalBattleScoreModifiers`)
    score += additional_battle_modifiers(state, viewer, clearing, defender, pred, c, ctx);

    (round_ties_even(score), pred)
}

fn revolt_threat_value(state: &GameState, viewer: usize, clearing: usize) -> f64 {
    let cs = &state.board()[clearing];
    let mut val = 0.2 * f64::from(cs.warriors[viewer]);
    for b in &cs.buildings {
        if b.owner == viewer {
            val += match b.kind {
                BuildingKind::Sawmill => 3.0,
                BuildingKind::Recruiter => 2.5,
                _ => 2.0,
            };
        }
    }
    for t in &cs.tokens {
        if t.owner == viewer {
            val += 1.5;
        }
    }
    if state.faction(viewer) == Faction::Vagabond && state.vagabond_pawn(viewer) == Some(clearing) {
        let ready: usize = state
            .vagabond_items(viewer)
            .iter()
            .filter(|&&(_, st, _)| !st.exhausted && !st.damaged)
            .map(|&(_, _, n)| usize::from(n))
            .sum();
        val += (2.0 * (ready as f64)).min(5.1);
    }
    val
}

fn additional_battle_modifiers(
    state: &GameState,
    viewer: usize,
    clearing: usize,
    defender: usize,
    pred: BattlePredictions,
    c: &AiConstants,
    ctx: BattleEvalContext,
) -> f64 {
    match state.faction(viewer) {
        Faction::Marquise => {
            let mut m = 0.0;
            if ctx.marquise_plan_attack == Some((clearing, defender)) {
                m += 15.0;
            }
            let min_def = profile::clearing_minimum_defenders(state, viewer, clearing, c);
            let my_w = i32::from(state.board()[clearing].warriors[viewer]);
            if my_w >= min_def {
                let shortfall = min_def - my_w + round_ties_even(pred.expected_damages);
                if shortfall > 0 {
                    m += -1.5 * f64::from(shortfall);
                }
            }
            m
        }
        Faction::Eyrie => {
            let my_w = f64::from(battle_piece_count(state, viewer, clearing));
            if my_w - pred.expected_damages <= 0.75 {
                let builds = crate::eyrie::possible_build_nodes(state, viewer);
                let is_only_build = builds.len() == 1 && builds[0] == clearing;
                let has_roost = state.board()[clearing]
                    .buildings
                    .iter()
                    .any(|b| b.owner == viewer && b.kind == BuildingKind::Roost);
                let is_winning_roost = has_roost
                    && crate::eyrie::expect_to_win_eot(state, viewer, ctx.eyrie_turmoil_predicted);
                if is_only_build || is_winning_roost {
                    return c.eyrie_battle_dangerous_penalty;
                }
            }
            0.0
        }
        Faction::Vagabond => {
            let mut m = 0.0;
            let rel = state.vagabond_relationship(viewer, defender);
            let hostile = rel == Relationship::Hostile;
            let allied = rel == Relationship::Track(3);
            let infamy_hits = (pred.expected_hits - if hostile { 0.0 } else { 1.0 }).max(0.0);
            if state.active_dominance(viewer).is_none() {
                m += 20.0 * infamy_hits;
            }
            if allied {
                m -= 30.0;
            }
            m
        }
        _ => 0.0,
    }
}

/// Valuta le carte effetto di battaglia post-tiro (`Armorers`, `BrutalTactics`, `Sappers`).
/// Restituisce `Some(card_id)` se conviene giocarla, `None` per passare.
#[allow(clippy::too_many_arguments)]
pub fn choose_battle_effect(
    state: &GameState,
    attacker: usize,
    defender: usize,
    clearing: usize,
    rolled: [u8; 2],
    defender_turn: bool,
    mods: BattleMods,
    legal_cards: &[CardId],
) -> Option<CardId> {
    let player = if defender_turn { defender } else { attacker };
    let att_w = battle_piece_count(state, attacker, clearing);
    let def_w = battle_piece_count(state, defender, clearing);
    let att_assets = asset_count(state, attacker, clearing);
    let def_assets = asset_count(state, defender, clearing);

    let (att_roll, def_roll) = if state.faction(defender) == Faction::Alliance {
        (
            i32::from(rolled[0].min(rolled[1])),
            i32::from(rolled[0].max(rolled[1])),
        )
    } else {
        (
            i32::from(rolled[0].max(rolled[1])),
            i32::from(rolled[0].min(rolled[1])),
        )
    };

    let att_rolled_hits = att_roll.min(att_w);
    let def_rolled_hits = def_roll.min(def_w);
    let att_extra = extra_hits(state, attacker, true, att_w)
        + i32::from(mods.brutal)
        + i32::from(def_w == 0)
        + i32::from(mods.swift_strike[0]);
    let def_extra = i32::from(mods.sappers) + i32::from(mods.swift_strike[1]);
    let total_att_hits = if mods.defender_armorers {
        0
    } else {
        att_rolled_hits
    } + att_extra;
    let total_def_hits = if mods.attacker_armorers {
        0
    } else {
        def_rolled_hits
    } + def_extra;

    let mut best: Option<(i32, CardId)> = None;
    for &card_id in legal_cards {
        let kind = state.card_db().cards[usize::from(card_id)].kind.as_str();
        let score = match kind {
            "bird_armorers" => {
                let incoming_rolled = if defender_turn {
                    att_rolled_hits
                } else {
                    def_rolled_hits
                };
                let my_pieces = battle_piece_count(state, player, clearing)
                    + asset_count(state, player, clearing);
                if incoming_rolled >= 2 && my_pieces >= 2 {
                    50
                } else {
                    0
                }
            }
            "bird_brutaltactics" => {
                if def_w + def_assets > total_att_hits && total_att_hits >= def_w {
                    45
                } else {
                    0
                }
            }
            "bird_sappers" => {
                let over_att = total_def_hits.min(def_w) - att_w;
                if (over_att > 0 && att_assets >= over_att)
                    || (def_assets - total_att_hits) > att_assets
                {
                    45
                } else {
                    0
                }
            }
            _ => 0,
        };
        if score > 0 && best.is_none_or(|(s, _)| score > s) {
            best = Some((score, card_id));
        }
    }
    best.map(|(_, id)| id)
}
