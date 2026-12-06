//! Profilo IA della Marchesa de Cat (`MarquiseDeCatAIProfile` + `MarchAndAttackPlan` + valutatori).

use root_engine::{
    Action, BuildingKind, Button, CardId, Faction, GameState, Piece, Rng, Suit, TokenKind,
    MAX_PLAYERS,
};

use crate::anti_leader;
use crate::cards;
use crate::combat::{self, BattleEvalContext, BattleOverrides};
use crate::constants::{AiConstants, AiDifficulty};
use crate::profile::{self, round_ties_even};
use crate::shared;

#[derive(Clone, Copy, Debug)]
pub struct MarchOrders {
    pub origin: usize,
    pub dest: usize,
    pub final_amount: i32,
}

impl MarchOrders {
    pub fn orders_met(&self, state: &GameState, player: usize) -> bool {
        i32::from(state.board()[self.dest].warriors[player]) >= self.final_amount
            || state.board()[self.origin].warriors[player] == 0
    }
}

#[derive(Clone, Copy, Debug)]
pub struct MarchAndAttackPlan {
    pub turn: u32,
    pub first_march: Option<MarchOrders>,
    pub second_march: Option<MarchOrders>,
    pub attack: Option<(usize, usize)>,
    pub score: f64,
}

impl MarchAndAttackPlan {
    pub fn march_orders_met(&self, state: &GameState, player: usize) -> bool {
        self.first_march.is_none_or(|m| m.orders_met(state, player))
            && self
                .second_march
                .is_none_or(|m| m.orders_met(state, player))
    }

    pub fn active_march(&self, state: &GameState, player: usize) -> Option<MarchOrders> {
        if let Some(m) = self.first_march {
            if !m.orders_met(state, player) {
                return Some(m);
            }
        }
        if let Some(m) = self.second_march {
            if !m.orders_met(state, player) {
                return Some(m);
            }
        }
        None
    }

    fn combine_with(self, other: Self) -> Self {
        let can_combine = self.turn == other.turn
            && self.first_march.is_some()
            && other.first_march.is_some()
            && self.second_march.is_none()
            && other.second_march.is_none()
            && (self.attack.is_none() || other.attack.is_none());
        if !can_combine {
            return self;
        }
        let (Some(m1), Some(m2)) = (self.first_march, other.first_march) else {
            return self;
        };
        if m1.origin == m2.origin || m1.dest == m2.dest {
            return self;
        }
        Self {
            turn: self.turn,
            first_march: Some(m1),
            second_march: Some(m2),
            attack: self.attack.or(other.attack),
            score: self.score.max(other.score),
        }
    }
}

/// Stato per-turno della Marchesa (`cached_plan` e flag `have_marched`).
#[derive(Clone, Debug, Default)]
pub struct MarquiseAiState {
    pub cached_plan: Option<MarchAndAttackPlan>,
    pub have_marched_turn: u32,
    pub have_marched: bool,
}

impl MarquiseAiState {
    pub fn sync_turn(&mut self, turn: u32) {
        if self.have_marched_turn != turn {
            self.have_marched_turn = turn;
            self.have_marched = false;
            self.cached_plan = None;
        }
    }

    pub fn battle_ctx(&self, state: &GameState, player: usize) -> BattleEvalContext {
        let marquise_plan_attack = self
            .cached_plan
            .filter(|p| p.turn == state.turn() && p.march_orders_met(state, player))
            .and_then(|p| p.attack);
        BattleEvalContext {
            marquise_plan_attack,
            eyrie_turmoil_predicted: false,
        }
    }
}

// --- Setup ---

/// `MarquiseStartingClearingEvaluator`: nel gioco base i 4 angoli pareggiano a 0 (scelta uniforme).
pub fn choose_keep(legal_clearings: &[usize], rng: &mut Rng) -> Action {
    let idx = rng.below(legal_clearings.len() as u64) as usize;
    Action::Clearing(legal_clearings[idx])
}

fn can_craft_single_suit(state: &GameState, player: usize, suit: Option<Suit>) -> bool {
    let Some(s) = suit else {
        return false;
    };
    state.hand(player).iter().any(|&cid| {
        state.card_db().cards[usize::from(cid)]
            .craft
            .as_ref()
            .is_some_and(|cr| cr.cost.len() == 1 && cr.cost[0] == s)
    })
}

/// `MarquisePlaceStartingSawmill/Workshop/RecruiterEvaluator`.
pub fn choose_starting_building(
    state: &GameState,
    player: usize,
    keep: usize,
    index: u8,
    legal_clearings: &[usize],
    rng: &mut Rng,
) -> Action {
    match index {
        // 0 = Sawmill
        0 => profile::choose_best(legal_clearings, rng, |cl| {
            let suit = state.map().clearings[cl].suit;
            let base = if cl == keep && !can_craft_single_suit(state, player, suit) {
                21
            } else {
                1
            };
            let hand_match = if state
                .hand(player)
                .iter()
                .any(|&cid| Some(state.card_db().cards[usize::from(cid)].suit) == suit)
            {
                10
            } else {
                0
            };
            base + hand_match
        })
        .map_or_else(|| Action::Clearing(legal_clearings[0]), Action::Clearing),
        // 1 = Workshop
        1 => profile::choose_best(legal_clearings, rng, |cl| {
            let suit = state.map().clearings[cl].suit;
            if can_craft_single_suit(state, player, suit) {
                30
            } else {
                1
            }
        })
        .map_or_else(|| Action::Clearing(legal_clearings[0]), Action::Clearing),
        // 2 = Recruiter: scelta uniforme casuale
        _ => {
            let idx = rng.below(legal_clearings.len() as u64) as usize;
            Action::Clearing(legal_clearings[idx])
        }
    }
}

// --- Helper strategici ---

fn supply_value(state: &GameState, player: usize, cl: usize) -> f32 {
    let wood = f32::from(state.marquise_wood_in(player, cl));
    let sawmills = state.board()[cl]
        .buildings
        .iter()
        .filter(|b| b.owner == player && b.kind == BuildingKind::Sawmill)
        .count() as f32;
    (10.0 * wood + 3.0 * sawmills).min(25.0)
}

/// `MarquiseDeCatAIProfile.AdditionalValueForBeingRuler`.
pub fn additional_value_for_being_ruler(state: &GameState, player: usize, clearing: usize) -> f32 {
    let mut val = 0.0f32;
    let is_supply = state.marquise_wood_in(player, clearing) > 0
        || state.board()[clearing]
            .buildings
            .iter()
            .any(|b| b.owner == player && b.kind == BuildingKind::Sawmill);
    if is_supply {
        val += 2.0 * supply_value(state, player, clearing);
    } else {
        // Verifica se governare `clearing` riconnette due radure di approvvigionamento scollegate
        let supply_nodes: Vec<usize> = (0..state.board().len())
            .filter(|&cl| {
                cl != clearing
                    && (state.marquise_wood_in(player, cl) > 0
                        || state.board()[cl]
                            .buildings
                            .iter()
                            .any(|b| b.owner == player && b.kind == BuildingKind::Sawmill))
            })
            .collect();
        let mut best_reconnect = 0.0f32;
        for &a in &supply_nodes {
            let comp_a = state.marquise_ruled_component(player, a);
            let a_reaches_c = comp_a
                .iter()
                .any(|&x| state.map().adjacent[x].contains(&clearing));
            if !a_reaches_c {
                continue;
            }
            for &b in &supply_nodes {
                if a == b || comp_a.contains(&b) {
                    continue;
                }
                let comp_b = state.marquise_ruled_component(player, b);
                let b_reaches_c = comp_b
                    .iter()
                    .any(|&x| state.map().adjacent[x].contains(&clearing));
                if b_reaches_c {
                    best_reconnect = best_reconnect.max(supply_value(state, player, a));
                }
            }
        }
        val += best_reconnect;
    }
    val += 2.5 * (state.free_slots_in(clearing) as f32);
    val
}

pub fn available_build_spots(state: &GameState, player: usize) -> i32 {
    (0..state.board().len())
        .filter(|&cl| state.ruler(cl) == Some(player))
        .map(|cl| state.free_slots_in(cl) as i32)
        .sum()
}

fn total_wood_on_board(state: &GameState, player: usize) -> i32 {
    (0..state.board().len())
        .map(|cl| i32::from(state.marquise_wood_in(player, cl)))
        .sum()
}

pub fn expansion_pressure_score(state: &GameState, player: usize, c: &AiConstants) -> f64 {
    let spots = available_build_spots(state, player);
    let wood_on_board = total_wood_on_board(state, player);
    let mut unbuilt_count = 0i32;
    let mut total_wood_needed = 0i32;
    let mut free_builds = 0i32;
    for kind in [
        BuildingKind::Sawmill,
        BuildingKind::Workshop,
        BuildingKind::Recruiter,
    ] {
        let on_map = state.buildings_count(player, kind);
        let costs = [0i32, 1, 2, 3, 3, 4];
        if on_map < costs.len() && costs[on_map] == 0 {
            free_builds += 1;
        }
        for &cost in costs.iter().skip(on_map) {
            unbuilt_count += 1;
            total_wood_needed += cost;
        }
    }
    if unbuilt_count == 0 {
        return 0.0;
    }
    let avg_cost_int = total_wood_needed / unbuilt_count;
    let immediate_builds = free_builds
        + if avg_cost_int > 0 {
            wood_on_board / avg_cost_int
        } else {
            0
        };
    let coeff = f64::from(c.marquise_expansion_pressure_coefficient);
    if immediate_builds > spots || spots == 0 {
        let base =
            1.5f64
                .powi(immediate_builds - spots)
                .max(if spots == 0 { 1.33333 } else { 0.0 });
        base * coeff
    } else {
        let avg_cost = f64::from(total_wood_needed) / f64::from(unbuilt_count);
        let sawmills = state.buildings_count(player, BuildingKind::Sawmill) as f64;
        let builds_per_turn = if avg_cost > 0.0 {
            sawmills / avg_cost
        } else {
            0.0
        };
        let turns_left = if builds_per_turn > 0.0 {
            f64::from(spots - immediate_builds) / builds_per_turn
        } else {
            1000.0
        };
        coeff - turns_left * 5.0
    }
}

fn asset_vulnerability_value(piece: Piece) -> i32 {
    match piece {
        Piece::Token(TokenKind::Keep) => 60,
        Piece::Building(BuildingKind::Sawmill) => 30,
        Piece::Building(BuildingKind::Recruiter) => 20,
        Piece::Building(BuildingKind::Workshop) => 10,
        Piece::Token(TokenKind::Wood) => 10,
        _ => 0,
    }
}

pub fn vulnerable_clearings(
    state: &GameState,
    player: usize,
    c: &AiConstants,
) -> Vec<(usize, f64)> {
    let mut out = Vec::new();
    for cl in 0..state.board().len() {
        if profile::is_well_protected(state, player, cl, c) {
            continue;
        }
        let min_def = profile::clearing_minimum_defenders(state, player, cl, c);
        let my_w = i32::from(state.board()[cl].warriors[player]);
        let deficit = f64::from((min_def - my_w).max(0));
        let cs = &state.board()[cl];
        let asset_val: f64 = cs
            .buildings
            .iter()
            .filter(|b| b.owner == player)
            .map(|b| f64::from(asset_vulnerability_value(Piece::Building(b.kind))))
            .sum::<f64>()
            + cs.tokens
                .iter()
                .filter(|t| t.owner == player)
                .map(|t| f64::from(asset_vulnerability_value(Piece::Token(t.kind))))
                .sum::<f64>();
        if asset_val <= 0.0 {
            continue;
        }
        let base_vuln = deficit * asset_val;
        let max_enemy_threat = (0..state.num_players())
            .filter(|&e| {
                state.are_enemies(player, e) && combat::battle_piece_count(state, e, cl) > 0
            })
            .map(|e| {
                combat::predict_battle(state, cl, e, player, BattleOverrides::default())
                    .expected_removed_enemy_tokens
                    * asset_val
            })
            .fold(0.0f64, f64::max);
        out.push((cl, base_vuln + max_enemy_threat));
    }
    out
}

pub fn martial_law_consideration(state: &GameState, player: usize, cl: usize, delta: i32) -> bool {
    if profile::sympathy_owner(state, cl).is_some() {
        return false;
    }
    let adj_symp = state.map().adjacent[cl]
        .iter()
        .any(|&n| profile::sympathy_owner(state, n).is_some());
    if !adj_symp {
        return false;
    }
    let cur = i32::from(state.board()[cl].warriors[player]);
    (cur >= 3 && cur + delta < 3) || (cur < 3 && cur + delta >= 3)
}

pub fn node_valuation_for_move(
    state: &GameState,
    player: usize,
    origin: usize,
    dest: usize,
    warriors: i32,
    warriors_to_stay: i32,
    c: &AiConstants,
) -> f32 {
    let w = (warriors - warriors_to_stay).max(0);
    if w <= 0 {
        return 0.0;
    }
    let mut val = 0.25 * (w as f32);
    let mut diff_orig = [0i32; MAX_PLAYERS];
    diff_orig[player] = -w;
    let mut diff_dest = [0i32; MAX_PLAYERS];
    diff_dest[player] = w;
    val += -profile::having_rule_value(state, player, origin, None, c)
        - profile::having_rule_value(state, player, dest, None, c)
        + profile::having_rule_value(state, player, origin, Some(&diff_orig), c)
        + profile::having_rule_value(state, player, dest, Some(&diff_dest), c);
    val += 20.0 * (profile::dominance_challenge_clearing_scalar(state, player, dest) as f32)
        + (profile::valuable_move_target_for_dominance_buff(state, player, origin) as f32);
    if let Some(ally_p) = profile::sympathy_owner(state, dest) {
        val -= profile::outrage_penalty(state, player, dest, ally_p, c) as f32;
    }
    if martial_law_consideration(state, player, origin, w) {
        val -= 1.0;
    }
    if martial_law_consideration(state, player, dest, w) {
        val += 1.0;
    }
    val
}

pub fn valuation_for_move(
    state: &GameState,
    player: usize,
    origin: usize,
    dest: usize,
    c: &AiConstants,
) -> f32 {
    profile::base_valuation_for_move(state, player, dest, c)
        + node_valuation_for_move(
            state,
            player,
            origin,
            dest,
            i32::from(state.board()[origin].warriors[player]),
            profile::clearing_minimum_defenders(state, player, origin, c),
            c,
        )
}

// --- Pianificazione MarchAndAttackPlan ---

fn plan_best_combat_march_to(
    state: &GameState,
    player: usize,
    target: usize,
    required_warriors: i32,
    warriors_to_stay: impl Fn(usize) -> i32,
    c: &AiConstants,
) -> Option<(MarchOrders, Option<MarchOrders>)> {
    if required_warriors <= 0 {
        return None;
    }
    let cur_at_target = i32::from(state.board()[target].warriors[player]);
    let mut best: Option<(usize, i32, f32, MarchOrders, Option<MarchOrders>)> = None;

    let mut consider = |m1: MarchOrders, m2: Option<MarchOrders>, moved: i32, score: f32| {
        if score <= 0.0 {
            return;
        }
        let move_count = if m2.is_some() { 2 } else { 1 };
        let better = match best {
            None => true,
            Some((bc, bm, bs, _, _)) => {
                (move_count < bc)
                    || (move_count == bc && moved < bm)
                    || (move_count == bc && moved == bm && score > bs)
            }
        };
        if better {
            best = Some((move_count, moved, score, m1, m2));
        }
    };

    // 1. Mosse a 1 passo: dist1 -> target
    let mut dist1: Vec<(usize, i32, i32)> = Vec::new(); // (node, avail, stay)
    for &n in &state.map().adjacent[target] {
        let w = i32::from(state.board()[n].warriors[player]);
        if w > 0 && state.may_move_between_clearings(player, n, target) {
            let stay = warriors_to_stay(n);
            dist1.push((n, w, stay));
            if w >= required_warriors {
                let deficit = (stay - (w - required_warriors)).max(0);
                let val = node_valuation_for_move(state, player, n, target, w, stay, c)
                    - 5.0 * (deficit as f32);
                consider(
                    MarchOrders {
                        origin: n,
                        dest: target,
                        final_amount: cur_at_target + required_warriors,
                    },
                    None,
                    required_warriors,
                    val,
                );
            }
        }
    }

    // 2. Mosse convergenti a 2 sorgenti: dist1_a -> target + dist1_b -> target
    for i in 0..dist1.len() {
        for j in (i + 1)..dist1.len() {
            let (na, wa, sa) = dist1[i];
            let (nb, wb, sb) = dist1[j];
            if wa + wb < required_warriors {
                continue;
            }
            let take_a = (wa - sa).max(1).min(wa).min(required_warriors - 1);
            let take_b = (required_warriors - take_a).min(wb);
            if take_a + take_b < required_warriors {
                continue;
            }
            let def_a = (sa - (wa - take_a)).max(0);
            let def_b = (sb - (wb - take_b)).max(0);
            let score = node_valuation_for_move(state, player, na, target, wa, sa, c)
                + node_valuation_for_move(state, player, nb, target, wb, sb, c)
                - 5.0 * ((def_a + def_b) as f32);
            consider(
                MarchOrders {
                    origin: na,
                    dest: target,
                    final_amount: cur_at_target + take_a,
                },
                Some(MarchOrders {
                    origin: nb,
                    dest: target,
                    final_amount: cur_at_target + take_a + take_b,
                }),
                take_a + take_b,
                score,
            );
        }
    }

    // 3. Catene a 2 passi: dist2 -> dist1 -> target
    for &mid in &state.map().adjacent[target] {
        let mid_w = i32::from(state.board()[mid].warriors[player]);
        let mid_stay = warriors_to_stay(mid);
        for &src in &state.map().adjacent[mid] {
            if src == target {
                continue;
            }
            let src_w = i32::from(state.board()[src].warriors[player]);
            if src_w <= 0 || !state.may_move_between_clearings(player, src, mid) {
                continue;
            }
            // Dopo l'arrivo di src -> mid, mid deve poter muovere verso target
            let can_chain = state.ruler(target) == Some(player)
                || state.ruler(mid) == Some(player)
                || profile::warriors_needed_for_rule(state, player, mid, src_w).is_some();
            if !can_chain || src_w + mid_w < required_warriors {
                continue;
            }
            let src_stay = warriors_to_stay(src);
            let move1 = required_warriors.min(src_w);
            let move2 = required_warriors.min(mid_w + move1);
            if move2 < required_warriors {
                continue;
            }
            let def1 = (src_stay - (src_w - move1)).max(0);
            let def2 = (mid_stay - (mid_w + move1 - move2)).max(0);
            let score = node_valuation_for_move(state, player, src, mid, src_w, src_stay, c)
                + node_valuation_for_move(state, player, mid, target, mid_w + move1, mid_stay, c)
                - 5.0 * ((def1 + def2) as f32);
            consider(
                MarchOrders {
                    origin: src,
                    dest: mid,
                    final_amount: mid_w + move1,
                },
                Some(MarchOrders {
                    origin: mid,
                    dest: target,
                    final_amount: cur_at_target + move2,
                }),
                move1 + move2,
                score,
            );
        }
    }

    best.map(|(_, _, _, m1, m2)| (m1, m2))
}

fn best_battle_at_with_warriors(
    state: &GameState,
    player: usize,
    cl: usize,
    warriors: i32,
    c: &AiConstants,
) -> Option<(usize, i32)> {
    (0..state.num_players())
        .filter(|&e| {
            state.are_enemies(player, e)
                && (state.board()[cl].warriors[e] > 0
                    || state.board()[cl].buildings_of(e) + state.board()[cl].tokens_of(e) > 0
                    || state.vagabond_pawn(e) == Some(cl))
        })
        .map(|e| {
            let s = combat::value_for_battle(
                state,
                player,
                cl,
                player,
                e,
                BattleOverrides {
                    att_warriors: Some(warriors),
                    ..Default::default()
                },
                c,
                BattleEvalContext::default(),
            )
            .0;
            (e, s)
        })
        .max_by_key(|&(_, s)| s)
}

struct PlanCandidate {
    clearing: usize,
    score: f64,
    need: i32,
    attack: Option<(usize, usize)>,
}

fn compute_cached_plan(
    state: &GameState,
    player: usize,
    c: &AiConstants,
) -> Option<MarchAndAttackPlan> {
    let turn = state.turn();
    let mut plans: Vec<MarchAndAttackPlan> = Vec::new();
    let default_stay = |n: usize| profile::clearing_minimum_defenders(state, player, n, c);

    // 1. Restoration: radure con legno/segheria non governate dalla Marchesa
    let mut rest_targets: Vec<PlanCandidate> = Vec::new();
    for cl in 0..state.board().len() {
        let is_supply = state.marquise_wood_in(player, cl) > 0
            || state.board()[cl]
                .buildings
                .iter()
                .any(|b| b.owner == player && b.kind == BuildingKind::Sawmill);
        if !is_supply || state.ruler(cl) == Some(player) {
            continue;
        }
        let Some(need) = profile::warriors_needed_for_rule(state, player, cl, 10) else {
            continue;
        };
        let need = need.max(1);
        let mut diff = [0i32; MAX_PLAYERS];
        diff[player] = need;
        let rule_val = f64::from(profile::having_rule_value(
            state,
            player,
            cl,
            Some(&diff),
            c,
        ));
        let my_w = i32::from(state.board()[cl].warriors[player]);
        let best_bat = best_battle_at_with_warriors(state, player, cl, my_w + need, c);
        let (bat_bonus, attack) = match best_bat {
            Some((e, s)) if s > 0 => (f64::from(s), Some((cl, e))),
            _ => (0.0, None),
        };
        rest_targets.push(PlanCandidate {
            clearing: cl,
            score: rule_val + bat_bonus,
            need,
            attack,
        });
    }
    rest_targets.sort_by(|a, b| b.score.total_cmp(&a.score));
    for cand in rest_targets {
        if let Some((m1, m2)) =
            plan_best_combat_march_to(state, player, cand.clearing, cand.need, default_stay, c)
        {
            plans.push(MarchAndAttackPlan {
                turn,
                first_march: Some(m1),
                second_march: m2,
                attack: cand.attack,
                score: cand.score,
            });
            break;
        }
    }

    // 2. Protection: radure vulnerabili
    let mut vulns = vulnerable_clearings(state, player, c);
    vulns.sort_by(|a, b| b.1.total_cmp(&a.1));
    for (cl, vscore) in vulns {
        let need = (profile::clearing_minimum_defenders(state, player, cl, c)
            - i32::from(state.board()[cl].warriors[player]))
        .max(1);
        let stay_fn = |n: usize| {
            let base = profile::clearing_minimum_defenders(state, player, n, c);
            if vscore > 200.0 {
                (base - 2).max(0)
            } else {
                base
            }
        };
        if let Some((m1, m2)) = plan_best_combat_march_to(state, player, cl, need, stay_fn, c) {
            let my_w = i32::from(state.board()[cl].warriors[player]);
            let attack = best_battle_at_with_warriors(state, player, cl, my_w + need, c)
                .filter(|&(_, s)| s > 0)
                .map(|(e, _)| (cl, e));
            plans.push(MarchAndAttackPlan {
                turn,
                first_march: Some(m1),
                second_march: m2,
                attack,
                score: vscore,
            });
            break;
        }
    }

    // 3. Expansion: nuove radure costruibili
    let exp_pressure = expansion_pressure_score(state, player, c);
    if exp_pressure > 0.0 {
        let avail_spots = available_build_spots(state, player);
        let mut exp_cands: Vec<PlanCandidate> = Vec::new();
        for cl in 0..state.board().len() {
            if state.ruler(cl) == Some(player) || state.map().clearings[cl].slots == 0 {
                continue;
            }
            let open = state.free_slots_in(cl) as i32;
            let ruler = state.ruler(cl);
            let (ruler_w, ruler_b) = ruler.map_or((0, 0), |r| {
                (
                    i32::from(state.board()[cl].warriors[r]),
                    state.board()[cl].buildings_of(r) as i32,
                )
            });
            let my_assets = state.board()[cl].buildings_of(player) as i32;
            let my_w = i32::from(state.board()[cl].warriors[player]);
            let base_score = f64::from(
                open.max(0) * 200 - (ruler_w + ruler_b - my_assets)
                    + ruler_b * if avail_spots == 0 { 250 } else { 50 },
            );
            if open > 0 {
                let need = (ruler_w + ruler_b - my_assets - my_w + 1).max(1);
                exp_cands.push(PlanCandidate {
                    clearing: cl,
                    need,
                    score: base_score,
                    attack: None,
                });
            } else if let Some(r) = ruler {
                if state.are_enemies(player, r) {
                    let need = (ruler_w + 2 - my_w).max(1);
                    exp_cands.push(PlanCandidate {
                        clearing: cl,
                        need,
                        score: base_score,
                        attack: Some((cl, r)),
                    });
                }
            }
        }
        exp_cands.sort_by(|a, b| {
            a.need
                .cmp(&b.need)
                .then_with(|| b.score.total_cmp(&a.score))
        });
        let stay_fn = |n: usize| {
            let base = profile::clearing_minimum_defenders(state, player, n, c);
            if avail_spots == 0 {
                (base - 2).max(0)
            } else {
                base
            }
        };
        for cand in exp_cands {
            if let Some((m1, m2)) =
                plan_best_combat_march_to(state, player, cand.clearing, cand.need, stay_fn, c)
            {
                plans.push(MarchAndAttackPlan {
                    turn,
                    first_march: Some(m1),
                    second_march: m2,
                    attack: cand.attack,
                    score: exp_pressure,
                });
                break;
            }
        }
    }

    // 4. Removal: distruzione edifici/segnalini nemici raggiungibili
    let mut rem_cands: Vec<(usize, usize, i32, f64)> = Vec::new();
    for cl in 0..state.board().len() {
        let my_w = i32::from(state.board()[cl].warriors[player]);
        for e in 0..state.num_players() {
            if !state.are_enemies(player, e) {
                continue;
            }
            if state.board()[cl].buildings_of(e) + state.board()[cl].tokens_of(e) == 0 {
                continue;
            }
            let target_w = if state.board()[cl].warriors[e] > 0 {
                3
            } else {
                2
            };
            let need = (target_w - my_w).max(1);
            let bval = combat::value_for_battle(
                state,
                player,
                cl,
                player,
                e,
                BattleOverrides {
                    att_warriors: Some(my_w + need),
                    ..Default::default()
                },
                c,
                BattleEvalContext::default(),
            )
            .0 - 100;
            if bval > 0 {
                rem_cands.push((cl, e, need, f64::from(bval)));
            }
        }
    }
    rem_cands.sort_by(|a, b| b.3.total_cmp(&a.3));
    for (cl, e, need, sc) in rem_cands {
        if let Some((m1, m2)) = plan_best_combat_march_to(state, player, cl, need, default_stay, c)
        {
            plans.push(MarchAndAttackPlan {
                turn,
                first_march: Some(m1),
                second_march: m2,
                attack: Some((cl, e)),
                score: sc,
            });
            break;
        }
    }

    // Intervento anti-leader: se un avversario sta per vincere e possiamo raggiungerlo, aggiungiamo un piano dedicato
    if let Some(inter) = anti_leader::best_intervention(state, player, c) {
        if !inter.can_attack_now {
            let need = (3 - i32::from(state.board()[inter.clearing].warriors[player])).max(1);
            if let Some((m1, m2)) =
                plan_best_combat_march_to(state, player, inter.clearing, need, default_stay, c)
            {
                plans.push(MarchAndAttackPlan {
                    turn,
                    first_march: Some(m1),
                    second_march: m2,
                    attack: Some((inter.clearing, inter.target)),
                    score: inter.score * 25.0,
                });
            }
        }
    }

    plans.retain(|p| p.score > 0.0);
    plans.sort_by(|a, b| b.score.total_cmp(&a.score));
    match plans.len() {
        0 => None,
        1 => Some(plans[0]),
        _ => Some(plans[0].combine_with(plans[1])),
    }
}

// --- Giorno (`MarquiseChoicePhaseEvaluator`) ---

pub fn choose_daylight_button(
    state: &GameState,
    player: usize,
    buttons: &[Button],
    ai_state: &mut MarquiseAiState,
    difficulty: AiDifficulty,
    c: &AiConstants,
    rng: &mut Rng,
) -> Action {
    ai_state.sync_turn(state.turn());
    let need_refresh = match ai_state.cached_plan {
        None => true,
        Some(p) => {
            p.turn != state.turn() || (p.march_orders_met(state, player) && p.attack.is_none())
        }
    };
    if need_refresh {
        ai_state.cached_plan = compute_cached_plan(state, player, c);
    }

    let bctx = ai_state.battle_ctx(state, player);

    // 1. Scorciatoia di vittoria immediata per VP
    let to_win = profile::points_to_win(state, player);
    if to_win > 0 {
        if let Some(idx) = find_winning_button(state, player, buttons, to_win) {
            return finalize_daylight_choice(buttons, idx, ai_state);
        }
    }

    // 1b. Law 6.5.1: nel gioco digitale la Marchesa fabbrica prima delle azioni del Giorno
    if let Some(idx) = buttons.iter().position(|&b| b == Button::Craft) {
        let best_craft = state
            .craftable_cards(player)
            .into_iter()
            .map(|cid| round_ties_even(f64::from(cards::get_craft_score(state, player, cid, c))))
            .max()
            .unwrap_or(0);
        if best_craft > 0 {
            return finalize_daylight_choice(buttons, idx, ai_state);
        }
    }

    // 2. Miglior battaglia attuale
    let (best_battle_rank, best_battle_clearing) = best_current_battle(state, player, c, bctx);
    let attack_from_battle = if best_battle_rank >= c.marquise_attack_threshold
        && best_battle_clearing.is_some_and(|cl| {
            state.ruler(cl) == Some(player)
                || state.map().adjacent[cl]
                    .iter()
                    .any(|&n| state.ruler(n) == Some(player))
        }) {
        c.marquise_battle_weight_attack
    } else {
        0
    };
    let defend_weight = if best_battle_rank >= c.marquise_defense_threshold {
        c.marquise_defend_weight
    } else {
        0
    };

    let move_weight = if ai_state.have_marched {
        c.marquise_have_marched
    } else if let Some(plan) = ai_state.cached_plan {
        if !plan.march_orders_met(state, player) {
            -round_ties_even(plan.score)
        } else {
            0
        }
    } else {
        0
    };

    // GetBuildWeight
    let wood_supply = state.marquise_wood_supply(player);
    let has_spots = available_build_spots(state, player) > 0;
    let has_wood_on_board = wood_supply < 8;
    let (build_w, overwork_w, build_battle_w) = match (has_spots, has_wood_on_board) {
        (true, true) => (c.marquise_build_weight, 0, 0),
        (true, false) => (0, c.marquise_overwork_weight, 0),
        (false, true) => (0, 0, c.marquise_battle_weight_attack),
        (false, false) => (
            0,
            c.marquise_overwork_weight,
            c.marquise_battle_weight_attack,
        ),
    };
    let attack_weight = if build_battle_w > 0 {
        c.marquise_battle_weight_attack
    } else {
        attack_from_battle
    };

    // RecruitWeightScore
    let recruit_weight_score =
        compute_recruit_weight(state, player, attack_weight, defend_weight, ai_state, c);

    // BattleWeightScore
    let has_recruited = state.turn_recruited()
        || (state.marquise_warrior_supply(player) > 0
            && state.buildings_count(player, BuildingKind::Recruiter) > 0
            && !buttons.contains(&Button::Recruit));
    let recruit_arg = if has_recruited {
        c.marquise_have_recruited
    } else if best_battle_rank > recruit_weight_score {
        0
    } else {
        -4 * c.marquise_have_recruited
    };
    let mut battle_weight_score = if best_battle_rank < c.marquise_battle_rank_threshold {
        0
    } else {
        attack_weight * move_weight + best_battle_rank + recruit_arg
    };
    // Boost anti-leader se possiamo attaccare subito il leader
    if let Some(inter) = anti_leader::best_intervention(state, player, c) {
        if inter.can_attack_now && buttons.contains(&Button::Battle) {
            battle_weight_score = battle_weight_score.max(round_ties_even(inter.score * 25.0));
        }
    }

    let wood_on_board = total_wood_on_board(state, player);
    let cheapest_cost = cheapest_build_cost(state, player).unwrap_or(4);

    // Pesi di tutti i bottoni nel menu del Giorno
    let mut weights: Vec<(usize, i32)> = Vec::new();
    for (idx, &btn) in buttons.iter().enumerate() {
        let w = match btn {
            Button::Battle => battle_weight_score,
            Button::Recruit => recruit_weight_score,
            Button::March => {
                if !ai_state.have_marched || ai_state.cached_plan.is_some() {
                    march_ability_rank(state, player, ai_state, c)
                } else {
                    0
                }
            }
            Button::Overwork => overwork_w + wood_supply as i32,
            Button::Build => {
                let base = build_w + wood_on_board + cheapest_cost;
                if cheapest_cost == 0 {
                    base.max(c.marquise_build_weight)
                } else {
                    base
                }
            }
            Button::SpendBird => compute_spend_bird_weight(
                state,
                player,
                buttons,
                battle_weight_score,
                recruit_weight_score,
                overwork_w,
                ai_state,
                difficulty,
                c,
            ),
            Button::Craft => state
                .craftable_cards(player)
                .into_iter()
                .map(|cid| {
                    round_ties_even(f64::from(cards::get_craft_score(state, player, cid, c)))
                })
                .max()
                .unwrap_or(0),
            Button::TaxCollector => shared::eval_tax_collector(state, player, c),
            Button::OpenPath => shared::eval_open_path(state, player, c),
            Button::ActivateDominance => shared::eval_activate_dominance(state, player),
            Button::TakeDominance | Button::Codebreakers | Button::EndDaylight => 0,
            _ => 0,
        };
        if w > 0 {
            weights.push((idx, w));
        }
    }

    if weights.is_empty() {
        let end_idx = buttons
            .iter()
            .position(|&b| b == Button::EndDaylight)
            .unwrap_or(0);
        return finalize_daylight_choice(buttons, end_idx, ai_state);
    }

    profile::shuffle(rng, &mut weights);
    let chosen_idx = weights
        .into_iter()
        .max_by_key(|&(_, w)| w)
        .map_or(0, |(idx, _)| idx);
    finalize_daylight_choice(buttons, chosen_idx, ai_state)
}

fn finalize_daylight_choice(
    buttons: &[Button],
    idx: usize,
    ai_state: &mut MarquiseAiState,
) -> Action {
    let chosen = buttons[idx];
    if chosen == Button::March {
        ai_state.have_marched = true;
    } else if chosen != Button::SpendBird {
        ai_state.cached_plan = None;
    }
    Action::Button(idx)
}

fn find_winning_button(
    state: &GameState,
    player: usize,
    buttons: &[Button],
    to_win: i32,
) -> Option<usize> {
    for (idx, &b) in buttons.iter().enumerate() {
        let possible_vp = match b {
            Button::Build => [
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
            .unwrap_or(0) as i32,
            Button::Craft => state
                .craftable_cards(player)
                .into_iter()
                .map(|cid| {
                    let card = &state.card_db().cards[usize::from(cid)];
                    cards::crafting_vp(state, player, card)
                })
                .max()
                .unwrap_or(0),
            Button::OpenPath => 1,
            _ => 0,
        };
        if possible_vp >= to_win {
            return Some(idx);
        }
    }
    None
}

fn best_current_battle(
    state: &GameState,
    player: usize,
    c: &AiConstants,
    ctx: BattleEvalContext,
) -> (i32, Option<usize>) {
    let mut best = (i32::MIN, None);
    for cl in state.battle_clearings_for(player) {
        for def in state.battle_defenders_in(player, cl) {
            let s = combat::value_for_battle(
                state,
                player,
                cl,
                player,
                def,
                BattleOverrides::default(),
                c,
                ctx,
            )
            .0;
            if s > best.0 {
                best = (s, Some(cl));
            }
        }
    }
    if best.1.is_none() {
        (0, None)
    } else {
        best
    }
}

fn compute_recruit_weight(
    state: &GameState,
    player: usize,
    attack_weight: i32,
    defend_weight: i32,
    ai_state: &MarquiseAiState,
    c: &AiConstants,
) -> i32 {
    let warrior_supply = state.marquise_warrior_supply(player);
    if warrior_supply == 0 {
        return 0;
    }
    let ruled_count = (0..state.board().len())
        .filter(|&cl| state.ruler(cl) == Some(player))
        .count() as f64;
    let warriors_on_board: usize = (0..state.board().len())
        .map(|cl| usize::from(state.board()[cl].warriors[player]))
        .sum();
    let active_recruiters = state.buildings_count(player, BuildingKind::Recruiter);
    let recruit_amt = active_recruiters.min(warrior_supply) as f64;
    let tier = match warriors_on_board {
        25 => 0.0,
        20..=24 => 2.0,
        10..=19 => 4.0,
        _ => 6.0,
    };

    let has_alliance = (0..state.num_players()).any(|p| state.faction(p) == Faction::Alliance);
    let has_recruiter_in = |cl: usize| {
        state.board()[cl]
            .buildings
            .iter()
            .any(|b| b.owner == player && b.kind == BuildingKind::Recruiter)
    };
    let martial_law_bonus = if has_alliance {
        5 * (0..state.board().len())
            .filter(|&cl| has_recruiter_in(cl) && martial_law_consideration(state, player, cl, 1))
            .count() as i32
    } else {
        0
    };

    let plan_bonus = if !ai_state.have_marched
        && state.turn_actions() >= 3
        && ai_state.cached_plan.is_some_and(|p| {
            !p.march_orders_met(state, player)
                && (p.first_march.is_some_and(|m| has_recruiter_in(m.origin))
                    || p.second_march.is_some_and(|m| has_recruiter_in(m.origin)))
        }) {
        ai_state
            .cached_plan
            .map_or(0, |p| round_ties_even(p.score * 0.15 + 1.0))
    } else {
        0
    };

    let vuln_bonus = round_ties_even(
        vulnerable_clearings(state, player, c)
            .into_iter()
            .filter(|&(cl, _)| has_recruiter_in(cl))
            .map(|(_, s)| s * 0.1)
            .sum::<f64>(),
    );

    let base_recruit =
        round_ties_even(ruled_count / (warriors_on_board.max(1) as f64) * recruit_amt * tier);
    let total = attack_weight.max(defend_weight) + base_recruit + vuln_bonus + martial_law_bonus;
    total.max(plan_bonus).max(2)
}

fn march_ability_rank(
    state: &GameState,
    player: usize,
    ai_state: &MarquiseAiState,
    c: &AiConstants,
) -> i32 {
    let origins = state.move_origins_for(player);
    if origins.is_empty() {
        return 0;
    }
    if let Some(plan) = ai_state.cached_plan {
        if let Some(active) = plan.active_march(state, player) {
            if origins.contains(&active.origin) {
                return round_ties_even(plan.score * 0.15);
            }
        }
    }
    let first_dest = ai_state
        .cached_plan
        .and_then(|p| p.first_march.map(|m| m.dest));
    origins
        .into_iter()
        .map(|o| {
            if first_dest == Some(o) {
                return 0;
            }
            state
                .move_destinations_from(player, o)
                .into_iter()
                .map(|d| {
                    round_ties_even(f64::from(valuation_for_move(state, player, o, d, c)) * 0.15)
                })
                .max()
                .unwrap_or(0)
        })
        .max()
        .unwrap_or(0)
}

fn cheapest_build_cost(state: &GameState, player: usize) -> Option<i32> {
    [
        BuildingKind::Sawmill,
        BuildingKind::Workshop,
        BuildingKind::Recruiter,
    ]
    .into_iter()
    .filter_map(|k| state.marquise_build_cost(player, k).map(i32::from))
    .min()
}

#[allow(clippy::too_many_arguments)]
fn compute_spend_bird_weight(
    state: &GameState,
    player: usize,
    buttons: &[Button],
    battle_w: i32,
    recruit_w: i32,
    overwork_w: i32,
    ai_state: &MarquiseAiState,
    difficulty: AiDifficulty,
    c: &AiConstants,
) -> i32 {
    if difficulty == AiDifficulty::Easy && state.turn_actions() != 0 {
        return 0;
    }
    let mut costs: Vec<i32> = [
        BuildingKind::Workshop,
        BuildingKind::Sawmill,
        BuildingKind::Recruiter,
    ]
    .into_iter()
    .filter_map(|k| state.marquise_build_cost(player, k).map(i32::from))
    .collect();
    costs.sort_unstable();
    let mut wood = total_wood_on_board(state, player);
    let mut spots = state.marquise_build_clearings_for(player).len() as i32;
    let mut ideal = 0i32;
    for cost in costs {
        if spots > 0 && wood >= cost {
            ideal += 1;
            wood -= cost;
            spots -= 1;
        }
    }
    if buttons.contains(&Button::Battle) && battle_w > 0 {
        ideal += 1;
    }
    if buttons.contains(&Button::March)
        && (!ai_state.have_marched || ai_state.cached_plan.is_some())
    {
        ideal += 1;
    }
    if buttons.contains(&Button::Recruit) && recruit_w > 10 {
        ideal += 1;
    }
    if buttons.contains(&Button::Overwork) && overwork_w > 0 {
        ideal += 1;
    }

    let cheapest_bird_val = state
        .hand(player)
        .iter()
        .copied()
        .filter(|&cid| state.card_db().cards[usize::from(cid)].suit == Suit::Bird)
        .map(|cid| cards::card_value(state, player, cid, c))
        .min()
        .unwrap_or(100);
    let card_cost = -(cheapest_bird_val as f64) / 100.0;
    let has_alliance = (0..state.num_players()).any(|p| state.faction(p) == Faction::Alliance);
    if !has_alliance && card_cost < -1.0 {
        -10
    } else {
        // Formula esatta da tuber-canis (`(ideal - remaining) - card_cost`, con card_cost negativo)
        round_ties_even((f64::from(ideal - i32::from(state.turn_actions())) - card_cost) * 40.0)
    }
}

// --- Sotto-decisioni Marchesa ---

/// `BuildAbility.Evaluate`: sceglie la radura dove costruire.
pub fn choose_build_clearing(
    state: &GameState,
    player: usize,
    legal_clearings: &[usize],
    rng: &mut Rng,
) -> Action {
    profile::choose_best(legal_clearings, rng, |cl| {
        let enemy_pieces = profile::all_enemy_pieces(state, player, cl);
        let adj_enemy_w = profile::all_adjacent_enemy_warriors(state, player, cl);
        let my_w = i32::from(state.board()[cl].warriors[player]);
        let adj_ruled = state.map().adjacent[cl]
            .iter()
            .filter(|&&n| state.ruler(n) == Some(player))
            .count() as i32;
        let safety = if enemy_pieces == 0 { 20 } else { 10 };
        safety - (enemy_pieces + adj_enemy_w) + 3 * my_w + adj_ruled
    })
    .map_or_else(|| Action::Clearing(legal_clearings[0]), Action::Clearing)
}

/// `MarquiseChooseBuildingEvaluator` + `OrderBuildingChoices`.
pub fn choose_build_kind(
    state: &GameState,
    player: usize,
    clearing: usize,
    legal_pieces: &[Piece],
    rng: &mut Rng,
) -> Action {
    let adj_ruled = state.map().adjacent[clearing]
        .iter()
        .filter(|&&n| state.ruler(n) == Some(player))
        .count() as i32;
    let dist = state
        .marquise_keep_clearing(player)
        .and_then(|k| profile::clearing_distance(state, clearing, k))
        .map_or(0, |d| (d as i32) + 1);

    let mut cands: Vec<Piece> = legal_pieces.to_vec();
    profile::shuffle(rng, &mut cands);
    cands.sort_by(|&a, &b| {
        let key = |p: Piece| -> (i32, u8, i32) {
            let Piece::Building(kind) = p else {
                return (i32::MIN, 0, i32::MAX);
            };
            let primary = match kind {
                BuildingKind::Sawmill => (if dist > 0 { 10 / dist } else { 0 }) + adj_ruled,
                BuildingKind::Workshop => dist * dist - adj_ruled + 5,
                BuildingKind::Recruiter => {
                    let coast = if state.map().coastal.contains(&clearing) {
                        5
                    } else {
                        0
                    };
                    adj_ruled + dist * dist + coast
                }
                _ => 0,
            };
            let draw = state.marquise_build_draw_rate(player, kind);
            let cost = i32::from(state.marquise_build_cost(player, kind).unwrap_or(99));
            (primary, draw, -cost)
        };
        key(b).cmp(&key(a))
    });
    Action::Piece(cands[0])
}

/// `OverworkAbility`: sceglie la carta di minor `CardValue`.
pub fn choose_overwork_card(
    state: &GameState,
    player: usize,
    legal_cards: &[CardId],
    c: &AiConstants,
    rng: &mut Rng,
) -> Action {
    profile::choose_worst(legal_cards, rng, |cid| {
        cards::card_value(state, player, cid, c)
    })
    .map_or_else(|| Action::Card(legal_cards[0]), Action::Card)
}

/// `MarquiseOverworkEvaluator`: sceglie la radura con `FriendlyClearingValue` più alto.
pub fn choose_overwork_clearing(
    state: &GameState,
    player: usize,
    legal_clearings: &[usize],
    c: &AiConstants,
    rng: &mut Rng,
) -> Action {
    profile::choose_best(legal_clearings, rng, |cl| {
        profile::friendly_clearing_value(state, player, cl, c)
    })
    .map_or_else(|| Action::Clearing(legal_clearings[0]), Action::Clearing)
}

/// `MarquiseMoveFromEvaluator`: segue `cached_plan` se attivo, altrimenti massimizza `valuation_for_move`.
pub fn choose_move_origin(
    state: &GameState,
    player: usize,
    legal_clearings: &[usize],
    optional: bool,
    ai_state: &MarquiseAiState,
    c: &AiConstants,
    rng: &mut Rng,
) -> Action {
    if let Some(plan) = ai_state.cached_plan {
        if let Some(active) = plan.active_march(state, player) {
            if legal_clearings.contains(&active.origin) {
                return Action::Clearing(active.origin);
            }
        }
    }
    let best = profile::choose_best_f64(legal_clearings, rng, |orig| {
        state
            .move_destinations_from(player, orig)
            .into_iter()
            .map(|dest| f64::from(valuation_for_move(state, player, orig, dest, c)))
            .fold(f64::NEG_INFINITY, f64::max)
    });
    match best {
        Some((orig, score)) if !optional || score > 0.0 => Action::Clearing(orig),
        _ if optional => Action::Pass,
        _ => Action::Clearing(legal_clearings[0]),
    }
}

/// `MarquiseMoveDestinationEvaluator`.
pub fn choose_move_destination(
    state: &GameState,
    player: usize,
    from: usize,
    legal_clearings: &[usize],
    ai_state: &MarquiseAiState,
    c: &AiConstants,
    rng: &mut Rng,
) -> Action {
    if let Some(plan) = ai_state.cached_plan {
        if let Some(active) = plan.active_march(state, player) {
            if active.origin == from && legal_clearings.contains(&active.dest) {
                return Action::Clearing(active.dest);
            }
        }
    }
    profile::choose_best(legal_clearings, rng, |dest| {
        round_ties_even(f64::from(valuation_for_move(state, player, from, dest, c)))
    })
    .map_or_else(|| Action::Clearing(legal_clearings[0]), Action::Clearing)
}

/// `MarquiseDeCatAIProfile.GetWarriorsToMove`.
pub fn choose_move_count(
    state: &GameState,
    player: usize,
    from: usize,
    to: usize,
    min: u32,
    max: u32,
    ai_state: &mut MarquiseAiState,
) -> Action {
    let max_i = max as i32;
    let min_i = min as i32;
    if let Some(plan) = ai_state.cached_plan {
        if !plan.march_orders_met(state, player) {
            if let Some(m) = plan.first_march {
                if m.origin == from && m.dest == to {
                    let amt = (m.final_amount - i32::from(state.board()[to].warriors[player]))
                        .clamp(min_i, max_i);
                    return Action::Number(amt as u32);
                }
            }
            if let Some(m) = plan.second_march {
                if m.origin == from && m.dest == to {
                    let amt = (m.final_amount - i32::from(state.board()[to].warriors[player]))
                        .clamp(min_i, max_i);
                    if plan.attack.is_none() {
                        ai_state.cached_plan = None;
                    }
                    return Action::Number(amt as u32);
                }
            }
            return Action::Number(min);
        }
    }

    let threat_nearby = std::iter::once(from)
        .chain(state.map().adjacent[from].iter().copied())
        .any(|n| {
            let enemy_ruled = state.ruler(n).is_some_and(|r| r != player);
            let has_vb = (0..state.num_players()).any(|p| state.vagabond_pawn(p) == Some(n));
            enemy_ruled || has_vb
        });
    let my_assets =
        state.board()[from].buildings_of(player) + state.board()[from].tokens_of(player);
    let dom = profile::dominance_challenge_clearing_scalar(state, player, to);
    let movable = if dom > 0.1 {
        max_i
    } else if my_assets > 0 && threat_nearby {
        (max_i - 1).max(1)
    } else if max_i >= 6 && martial_law_consideration(state, player, from, -max_i) {
        max_i - 3
    } else {
        max_i
    };

    let needed = profile::warriors_needed_for_rule(state, player, to, max_i).unwrap_or(max_i + 1);
    let chosen = if state.free_slots_in(to) > 0
        && movable > needed
        && profile::highest_enemy_warriors(state, player, to) > 0
    {
        needed.clamp(1, movable)
    } else {
        (movable / 2).max(1)
    };
    Action::Number(chosen.clamp(min_i, max_i) as u32)
}

/// `MarquiseFieldHospitalEvaluator`: spende la carta peggiore se `warriors >= 2` o il Mastio è poco difeso.
pub fn choose_field_hospital(
    state: &GameState,
    player: usize,
    warriors: u8,
    legal_cards: &[CardId],
    c: &AiConstants,
    rng: &mut Rng,
) -> Action {
    let keep_vulnerable = state
        .marquise_keep_clearing(player)
        .is_some_and(|k| !profile::is_well_protected(state, player, k, c));
    if warriors >= 2 || keep_vulnerable {
        profile::choose_worst(legal_cards, rng, |cid| {
            cards::card_value(state, player, cid, c)
        })
        .map_or(Action::Pass, Action::Card)
    } else {
        Action::Pass
    }
}

/// `SpendBird`: spende la carta Uccello con `CardValue` più basso.
pub fn choose_spend_bird(
    state: &GameState,
    player: usize,
    legal_cards: &[CardId],
    c: &AiConstants,
    rng: &mut Rng,
) -> Action {
    profile::choose_worst(legal_cards, rng, |cid| {
        cards::card_value(state, player, cid, c)
    })
    .map_or_else(|| Action::Card(legal_cards[0]), Action::Card)
}
