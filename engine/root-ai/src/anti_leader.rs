//! Logica anti-leader (`AntiLeaderUtils` + i 4 interventi delle fazioni base).

use root_engine::{BuildingKind, DecreeAction, Faction, GameState, Suit, TokenKind};

use crate::combat::{self, BattleOverrides};
use crate::constants::AiConstants;
use crate::profile::{self, round_ties_even};
use crate::vagabond;

const EXPECTED_TURN_GAP: f64 = 0.5;

/// `AntiLeaderUtils.ExpectedPointsPerTurn`.
pub fn expected_points_per_turn(state: &GameState, player: usize) -> f64 {
    let royal_claim_bonus = || -> i32 {
        if state.has_crafted_card(player, "bird_royalclaim") {
            (0..state.board().len())
                .filter(|&c| state.ruler(c) == Some(player))
                .count() as i32
        } else {
            0
        }
    };

    match state.faction(player) {
        Faction::Marquise => {
            let max_build_vp = [
                BuildingKind::Sawmill,
                BuildingKind::Workshop,
                BuildingKind::Recruiter,
            ]
            .into_iter()
            .filter(|&k| {
                state
                    .marquise_build_clearings_for(player)
                    .into_iter()
                    .any(|cl| state.marquise_buildable_kinds_in(player, cl).contains(&k))
            })
            .filter_map(|k| state.marquise_build_vp(player, k))
            .max()
            .unwrap_or(1) as i32;
            f64::from(max_build_vp + royal_claim_bonus())
        }
        Faction::Eyrie => {
            let decree = state.decree(player);
            let total_decree: usize = decree.iter().map(Vec::len).sum();
            let bird_penalty = if total_decree >= 8 {
                decree
                    .iter()
                    .flatten()
                    .filter(|&&dc| state.eyrie_decree_card_suit(dc) == Suit::Bird)
                    .count() as i32
            } else {
                0
            };
            f64::from(
                state.eyrie_roost_vp_for(player) as i32 + 1 - bird_penalty + royal_claim_bonus(),
            )
        }
        Faction::Alliance => {
            let avail = state.alliance_spread_clearings(player);
            if avail.is_empty() {
                return f64::from(royal_claim_bonus());
            }
            let sups = state.supporters(player);
            let bird_sup = sups
                .iter()
                .filter(|&&cid| state.card_db().cards[usize::from(cid)].suit == Suit::Bird)
                .count();
            let max_non_bird = [Suit::Fox, Suit::Rabbit, Suit::Mouse]
                .into_iter()
                .map(|s| {
                    sups.iter()
                        .filter(|&&cid| state.card_db().cards[usize::from(cid)].suit == s)
                        .count()
                })
                .max()
                .unwrap_or(0);
            let min_cost = avail
                .iter()
                .map(|&cl| state.alliance_sympathy_cost(player, cl))
                .min()
                .unwrap_or(1)
                .max(1);
            ((state.hand(player).len() + bird_sup + max_non_bird) as f64) / f64::from(min_cost)
        }
        Faction::Vagabond => {
            let unexhausted: usize = state
                .vagabond_items(player)
                .iter()
                .filter(|&&(_, st, _)| !st.exhausted && !st.damaged)
                .map(|&(_, _, n)| usize::from(n))
                .sum();
            (unexhausted as f64) / 3.5 + f64::from(royal_claim_bonus())
        }
        // Generic e le fazioni di espansione, di cui non c'è il profilo
        _ => 1.0,
    }
}

/// `AntiLeaderUtils.ExpectedTurnsToWin`.
pub fn expected_turns_to_win(state: &GameState, player: usize) -> f64 {
    let ppt = expected_points_per_turn(state, player);
    if ppt <= 0.0 {
        return f64::INFINITY;
    }
    f64::from(profile::points_to_win(state, player)) / ppt
}

/// `AntiLeaderUtils.MayInterveneAgainstPlayer`.
pub fn may_intervene_against_player(state: &GameState, source: usize, target: usize) -> bool {
    if !state.are_enemies(source, target) {
        return false;
    }
    match state.faction(target) {
        Faction::Marquise => {
            let buildings = state.buildings_count(target, BuildingKind::Sawmill)
                + state.buildings_count(target, BuildingKind::Workshop)
                + state.buildings_count(target, BuildingKind::Recruiter);
            let wood: usize = (0..state.board().len())
                .map(|c| usize::from(state.marquise_wood_in(target, c)))
                .sum();
            buildings + wood > 2
        }
        Faction::Eyrie => {
            let roost_suits: Vec<Option<Suit>> = (0..state.board().len())
                .filter(|&c| {
                    state.board()[c]
                        .buildings
                        .iter()
                        .any(|b| b.owner == target && b.kind == BuildingKind::Roost)
                })
                .map(|c| state.map().clearings[c].suit)
                .collect();
            state.decree(target)[DecreeAction::Recruit as usize]
                .iter()
                .map(|&dc| state.eyrie_decree_card_suit(dc))
                .any(|s| s != Suit::Bird && roost_suits.contains(&Some(s)))
        }
        Faction::Alliance => {
            let active_pieces: usize = (0..state.board().len())
                .map(|c| {
                    let cs = &state.board()[c];
                    usize::from(cs.warriors[target])
                        + cs.buildings_of(target)
                        + cs.tokens_of(target)
                })
                .sum();
            usize::from(state.officers(target))
                + state.alliance_warrior_supply_for(target)
                + active_pieces
                >= 8
        }
        Faction::Vagabond => {
            let items = state.vagabond_items(target);
            let all: usize = items.iter().map(|&(_, _, n)| usize::from(n)).sum();
            let damaged: usize = items
                .iter()
                .filter(|&&(_, st, _)| st.damaged)
                .map(|&(_, _, n)| usize::from(n))
                .sum();
            let unexhausted: usize = items
                .iter()
                .filter(|&&(_, st, _)| !st.exhausted && !st.damaged)
                .map(|&(_, _, n)| usize::from(n))
                .sum();
            unexhausted > 3 && (0.5 * all as f64) > (damaged as f64)
        }
        _ => false,
    }
}

/// Intervento anti-leader consigliato: bersaglio `(target_player, target_clearing, score)`.
#[derive(Clone, Copy, Debug)]
pub struct InterventionPlan {
    pub target: usize,
    pub clearing: usize,
    pub score: f64,
    pub can_attack_now: bool,
}

/// Trova il miglior intervento anti-leader contro un avversario vicino alla vittoria.
pub fn best_intervention(
    state: &GameState,
    source: usize,
    c: &AiConstants,
) -> Option<InterventionPlan> {
    if c.intervene_with_turns_to_win <= 0.0 {
        return None;
    }
    let my_turns = expected_turns_to_win(state, source);
    let mut best: Option<InterventionPlan> = None;

    for target in 0..state.num_players() {
        if target == source || !may_intervene_against_player(state, source, target) {
            continue;
        }
        let t_turns = expected_turns_to_win(state, target);
        if t_turns >= f64::from(c.intervene_with_turns_to_win)
            || my_turns <= t_turns + EXPECTED_TURN_GAP
        {
            continue;
        }
        let plan = match state.faction(target) {
            Faction::Marquise => eval_attack_marquise(state, source, target),
            Faction::Eyrie => eval_attack_eyrie_roosts(state, source, target),
            Faction::Alliance => eval_attack_alliance_bases(state, source, target),
            Faction::Vagabond => eval_attack_vagabond(state, source, target),
            _ => None,
        };
        if let Some(p) = plan {
            if p.score > f64::from(c.min_value_for_intervention)
                && best.is_none_or(|b| p.score > b.score)
            {
                best = Some(p);
            }
        }
    }
    best
}

fn max_neighbor_warriors(state: &GameState, source: usize, clearing: usize) -> i32 {
    if state.faction(source) == Faction::Vagabond {
        let Some(pawn) = state.vagabond_pawn(source) else {
            return 0;
        };
        if state.vagabond_move_destinations(source).contains(&clearing) {
            return i32::from(state.vagabond_undamaged_swords(source));
        }
        if pawn == clearing {
            return i32::from(state.vagabond_undamaged_swords(source));
        }
        return 0;
    }
    state.map().adjacent[clearing]
        .iter()
        .filter(|&&n| {
            state.board()[n].warriors[source] > 0
                && state.may_move_between_clearings(source, n, clearing)
        })
        .map(|&n| i32::from(state.board()[n].warriors[source]))
        .max()
        .unwrap_or(0)
}

fn eval_attack_marquise(
    state: &GameState,
    source: usize,
    target: usize,
) -> Option<InterventionPlan> {
    let mut best: Option<InterventionPlan> = None;
    for cl in 0..state.board().len() {
        let cs = &state.board()[cl];
        let wood_and_sawmills = cs
            .tokens
            .iter()
            .filter(|t| t.owner == target && t.kind == TokenKind::Wood)
            .count() as i32
            + cs.buildings
                .iter()
                .filter(|b| b.owner == target && b.kind == BuildingKind::Sawmill)
                .count() as i32;
        if wood_and_sawmills == 0 {
            continue;
        }
        let direct = combat::battle_piece_count(state, source, cl);
        let att_w = if direct > 0 {
            direct
        } else {
            max_neighbor_warriors(state, source, cl)
        };
        if att_w <= 0 {
            continue;
        }
        let pred = combat::predict_battle(
            state,
            cl,
            source,
            target,
            BattleOverrides {
                att_warriors: Some(att_w),
                ..Default::default()
            },
        );
        let removed = round_ties_even(pred.expected_removed_enemy_tokens);
        let val = f64::from(removed.min(wood_and_sawmills).max(0))
            * 1.5
            * if direct > 0 { 1.0 } else { 0.5 };
        if val > 0.0 && best.is_none_or(|b| val > b.score) {
            best = Some(InterventionPlan {
                target,
                clearing: cl,
                score: val,
                can_attack_now: direct > 0,
            });
        }
    }
    best
}

fn eval_attack_eyrie_roosts(
    state: &GameState,
    source: usize,
    target: usize,
) -> Option<InterventionPlan> {
    let decree = state.decree(target);
    let recruit_suits: Vec<Suit> = decree[DecreeAction::Recruit as usize]
        .iter()
        .map(|&dc| state.eyrie_decree_card_suit(dc))
        .filter(|&s| s != Suit::Bird)
        .collect();
    if recruit_suits.is_empty() {
        return None;
    }
    let roost_clearings: Vec<usize> = (0..state.board().len())
        .filter(|&c| {
            state.board()[c]
                .buildings
                .iter()
                .any(|b| b.owner == target && b.kind == BuildingKind::Roost)
        })
        .collect();

    let mut min_surplus = i32::MAX;
    let mut suit_surplus = [i32::MAX; 3];
    for (idx, suit) in [Suit::Fox, Suit::Rabbit, Suit::Mouse]
        .into_iter()
        .enumerate()
    {
        let req = recruit_suits.iter().filter(|&&s| s == suit).count() as i32;
        if req == 0 {
            continue;
        }
        let have = roost_clearings
            .iter()
            .filter(|&&c| state.map().clearings[c].suit == Some(suit))
            .count() as i32;
        let surp = have - req;
        suit_surplus[idx] = surp;
        min_surplus = min_surplus.min(surp);
    }

    let total_decree: usize = decree.iter().map(Vec::len).sum();
    let bird_decree = decree
        .iter()
        .flatten()
        .filter(|&&dc| state.eyrie_decree_card_suit(dc) == Suit::Bird)
        .count();

    let mut best: Option<InterventionPlan> = None;
    for cl in roost_clearings {
        let suit_idx = match state.map().clearings[cl].suit {
            Some(Suit::Fox) => 0,
            Some(Suit::Rabbit) => 1,
            Some(Suit::Mouse) => 2,
            _ => continue,
        };
        if suit_surplus[suit_idx] != min_surplus {
            continue;
        }
        let direct = combat::battle_piece_count(state, source, cl);
        let att_w = if direct > 0 {
            direct
        } else {
            max_neighbor_warriors(state, source, cl)
        };
        if att_w <= 0 {
            continue;
        }
        let pred = combat::predict_battle(
            state,
            cl,
            source,
            target,
            BattleOverrides {
                att_warriors: Some(att_w),
                ..Default::default()
            },
        );
        let p = pred.expected_removed_enemy_tokens.clamp(0.0, 1.0);
        let val = ((total_decree as f64) - (2.0 / 3.0) + 2.0 + (bird_decree as f64))
            * p
            * if direct > 0 { 1.0 } else { 0.5 };
        if val > 0.0 && best.is_none_or(|b| val > b.score) {
            best = Some(InterventionPlan {
                target,
                clearing: cl,
                score: val,
                can_attack_now: direct > 0,
            });
        }
    }
    best
}

fn eval_attack_alliance_bases(
    state: &GameState,
    source: usize,
    target: usize,
) -> Option<InterventionPlan> {
    let mut best: Option<InterventionPlan> = None;
    for cl in 0..state.board().len() {
        let has_base = state.board()[cl]
            .buildings
            .iter()
            .any(|b| b.owner == target && matches!(b.kind, BuildingKind::Base(_)));
        if !has_base {
            continue;
        }
        let direct = combat::battle_piece_count(state, source, cl);
        let att_w = if direct > 0 {
            direct
        } else {
            max_neighbor_warriors(state, source, cl)
        };
        if att_w <= 0 {
            continue;
        }
        let pred = combat::predict_battle(
            state,
            cl,
            source,
            target,
            BattleOverrides {
                att_warriors: Some(att_w),
                ..Default::default()
            },
        );
        let hits = round_ties_even(pred.expected_hits);
        let tokens = state.board()[cl].tokens_of(target) as i32;
        let removed_bases =
            (round_ties_even(pred.expected_removed_enemy_tokens) - tokens).clamp(0, 1);
        let mut val = f64::from(removed_bases) * 5.0 + f64::from(hits) * 0.5;
        if direct == 0 {
            val *= 0.5;
        }
        if state.alliance_is_sympathetic(target, cl) {
            val -= 2.0;
        }
        if val > 0.0 && best.is_none_or(|b| val > b.score) {
            best = Some(InterventionPlan {
                target,
                clearing: cl,
                score: val,
                can_attack_now: direct > 0,
            });
        }
    }
    best
}

fn eval_attack_vagabond(
    state: &GameState,
    source: usize,
    target: usize,
) -> Option<InterventionPlan> {
    let cl = state.vagabond_pawn(target)?;
    if cl >= root_engine::MAX_CLEARINGS {
        return None;
    }
    let direct = combat::battle_piece_count(state, source, cl);
    let att_w = if direct > 0 {
        direct
    } else {
        max_neighbor_warriors(state, source, cl)
    };
    if att_w <= 0 {
        return None;
    }
    let pred = combat::predict_battle(
        state,
        cl,
        source,
        target,
        BattleOverrides {
            att_warriors: Some(att_w),
            ..Default::default()
        },
    );
    let mut rem_hits = round_ties_even(pred.expected_hits).max(0) as usize;
    let mut groups = [0usize; root_engine::Item::COUNT];
    for (item, st, cnt) in state.vagabond_items(target) {
        if !st.damaged {
            groups[item as usize] += usize::from(cnt);
        }
    }
    let mut order: Vec<(root_engine::Item, usize, i32)> = [
        root_engine::Item::Boot,
        root_engine::Item::Sack,
        root_engine::Item::Crossbow,
        root_engine::Item::Hammer,
        root_engine::Item::Sword,
        root_engine::Item::Teapot,
        root_engine::Item::Goldstack,
        root_engine::Item::Torch,
    ]
    .into_iter()
    .filter(|&it| groups[it as usize] > 0)
    .map(|it| {
        (
            it,
            groups[it as usize],
            vagabond::score_to_exhaust_item(state, target, it),
        )
    })
    .collect();
    order.sort_by_key(|&(_, _, s)| s);

    let mut total = 0.0;
    for (_, cnt, _) in order {
        if rem_hits == 0 {
            break;
        }
        let taken = cnt.min(rem_hits);
        rem_hits -= taken;
        if taken >= cnt {
            total += (cnt as f64) * 1.5;
        }
    }
    if direct == 0 {
        total *= 0.5;
    }
    (total > 0.0).then_some(InterventionPlan {
        target,
        clearing: cl,
        score: total,
        can_attack_now: direct > 0,
    })
}
