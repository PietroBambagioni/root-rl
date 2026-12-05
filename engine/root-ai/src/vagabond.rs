//! Profilo IA del Vagabondo (`VagabondAIProfile` + tabelle oggetti + valutatori).

use root_engine::{
    Action, BattleMods, BuildingKind, Button, CardId, Character, CraftEffect, Faction, GameState,
    Item, ItemState, Piece, QuestId, Relationship, Rng, Suit, MAX_CLEARINGS,
};

use crate::cards;
use crate::combat::{self, BattleEvalContext, BattleOverrides};
use crate::constants::AiConstants;
use crate::profile::{self, round_ties_even};
use crate::shared;

// --- Helper su personaggi e oggetti ---

pub fn is_aggressive_character(state: &GameState, player: usize) -> bool {
    if state.active_dominance(player).is_some() {
        return true;
    }
    matches!(
        state.vagabond_character(player),
        Some(
            Character::Ranger
                | Character::Arbiter
                | Character::Ronin
                | Character::Harrier
                | Character::Scoundrel
        )
    )
}

fn effective_additional_draws(state: &GameState, player: usize) -> i32 {
    let base = i32::from(state.vagabond_on_track(player, Item::Goldstack));
    let char_bonus = matches!(
        state.vagabond_character(player),
        Some(Character::Tinker | Character::Thief)
    );
    base + i32::from(char_bonus)
}

fn total_items(state: &GameState, player: usize) -> i32 {
    state
        .vagabond_items(player)
        .iter()
        .map(|&(_, _, n)| i32::from(n))
        .sum()
}

fn item_type_total(state: &GameState, player: usize, item: Item) -> i32 {
    state
        .vagabond_items(player)
        .iter()
        .filter(|&&(it, _, _)| it == item)
        .map(|&(_, _, n)| i32::from(n))
        .sum()
}

fn damaged_count(state: &GameState, player: usize) -> i32 {
    state
        .vagabond_items(player)
        .iter()
        .filter(|&&(_, st, _)| st.damaged)
        .map(|&(_, _, n)| i32::from(n))
        .sum()
}

fn exhausted_or_damaged_count(state: &GameState, player: usize) -> i32 {
    state
        .vagabond_items(player)
        .iter()
        .filter(|&&(_, st, _)| st.exhausted || st.damaged)
        .map(|&(_, _, n)| i32::from(n))
        .sum()
}

fn unexhausted_undamaged_total(state: &GameState, player: usize) -> i32 {
    state
        .vagabond_items(player)
        .iter()
        .filter(|&&(_, st, _)| !st.exhausted && !st.damaged)
        .map(|&(_, _, n)| i32::from(n))
        .sum()
}

fn open_item_slots(state: &GameState, player: usize) -> i32 {
    state.vagabond_item_limit(player) as i32 - state.vagabond_carried_count(player) as i32
}

fn can_tap_sack(state: &GameState, player: usize) -> bool {
    open_item_slots(state, player) >= 2
}

fn can_exhaust_teapot_for_free(state: &GameState, player: usize) -> bool {
    let teas = i32::from(state.vagabond_ready_count(player, Item::Teapot));
    let undamaged = total_items(state, player) - damaged_count(state, player);
    teas <= 0 || 2 * teas >= undamaged
}

fn has_ruin_with_potential_items(state: &GameState, player: usize, cl: usize) -> bool {
    if cl >= MAX_CLEARINGS {
        return false;
    }
    let cs = &state.board()[cl];
    if !cs.ruin || cs.ruin_items.is_empty() {
        return false;
    }
    // Verifica se c'è un oggetto sotto la rovina di cui il Vagabondo non ha già una copia "R"
    let owned_ruin: Vec<Item> = state
        .vagabond_items(player)
        .into_iter()
        .filter(|&(_, st, _)| st.ruin)
        .map(|(it, _, _)| it)
        .collect();
    cs.ruin_items.iter().any(|it| !owned_ruin.contains(it))
}

fn is_explorable(state: &GameState, player: usize) -> bool {
    let Some(pawn) = state.vagabond_pawn(player) else {
        return false;
    };
    if pawn < MAX_CLEARINGS && has_ruin_with_potential_items(state, player, pawn) {
        return true;
    }
    let boots = state.vagabond_ready_count(player, Item::Boot);
    let neighbors: &[usize] = if pawn < MAX_CLEARINGS {
        &state.map().adjacent[pawn]
    } else {
        &state.map().forests[pawn - MAX_CLEARINGS].clearings
    };
    neighbors.iter().any(|&n| {
        has_ruin_with_potential_items(state, player, n)
            && boots >= state.vagabond_boots_to_enter(player, n)
    })
}

fn can_use_special_now(state: &GameState, player: usize) -> bool {
    if state.vagabond_ready_count(player, Item::Torch) == 0 {
        return false;
    }
    let Some(pawn) = state.vagabond_pawn(player) else {
        return false;
    };
    if pawn >= MAX_CLEARINGS {
        return false;
    }
    match state.vagabond_character(player) {
        Some(Character::Thief) => (0..state.num_players()).any(|p| {
            p != player
                && !state.hand(p).is_empty()
                && (state.board()[pawn].warriors[p] > 0
                    || state.board()[pawn].buildings_of(p) + state.board()[pawn].tokens_of(p) > 0)
        }),
        Some(Character::Tinker) => {
            let suit = state.map().clearings[pawn].suit;
            state
                .discard()
                .iter()
                .any(|&cid| Some(state.card_db().cards[usize::from(cid)].suit) == suit)
        }
        Some(Character::Ranger) => damaged_count(state, player) >= 3,
        Some(Character::Harrier) => true,
        Some(Character::Vagrant) => state.battle_defenders_in(player, pawn).len() >= 2,
        Some(Character::Scoundrel) => true,
        _ => false,
    }
}

fn can_craft_with_extra_hammers(state: &GameState, player: usize, extra: u8) -> usize {
    let Some(pawn) = state.vagabond_pawn(player) else {
        return 0;
    };
    if pawn >= MAX_CLEARINGS {
        return 0;
    }
    let Some(suit) = state.map().clearings[pawn].suit else {
        return 0;
    };
    let hammers = usize::from(state.vagabond_ready_count(player, Item::Hammer) + extra);
    state
        .hand(player)
        .iter()
        .filter(|&&cid| {
            let card = &state.card_db().cards[usize::from(cid)];
            let Some(cr) = &card.craft else {
                return false;
            };
            let allowed = match cr.effect {
                CraftEffect::Item(it) => state.item_supply()[it as usize] > 0,
                CraftEffect::Persistent => !state.has_crafted_card(player, &card.kind),
                CraftEffect::Immediate => true,
            };
            allowed
                && cr.cost.len() <= hammers
                && cr.cost.iter().all(|&s| s == Suit::Bird || s == suit)
        })
        .count()
}

// --- Tabelle priorità oggetti ---

/// `VagabondAIProfile.AcquireItemValue`: valore di acquisizione di un oggetto (Aid, Craft, Rovine).
pub fn acquire_item_value(state: &GameState, player: usize, item: Item) -> i32 {
    match item {
        Item::Sack => {
            if item_type_total(state, player, Item::Sack) >= 3 {
                1
            } else if open_item_slots(state, player) < 2 {
                11
            } else {
                6
            }
        }
        Item::Boot => {
            if state.vagabond_character(player) == Some(Character::Harrier) {
                2
            } else {
                (3 - item_type_total(state, player, Item::Boot)).max(2)
            }
        }
        Item::Crossbow => {
            if is_aggressive_character(state, player) {
                10
            } else {
                9
            }
        }
        Item::Hammer => {
            let bonus = if can_craft_with_extra_hammers(state, player, 1)
                > can_craft_with_extra_hammers(state, player, 0)
            {
                5
            } else {
                0
            };
            9 + bonus
        }
        Item::Sword => {
            if is_aggressive_character(state, player) {
                10
            } else {
                8
            }
        }
        Item::Teapot => {
            let teas = item_type_total(state, player, Item::Teapot);
            if teas >= 3 {
                1
            } else {
                total_items(state, player) - teas + 1
            }
        }
        Item::Torch => 2,
        Item::Goldstack => {
            if item_type_total(state, player, Item::Goldstack) >= 3 {
                1
            } else {
                (5 - effective_additional_draws(state, player) - state.hand(player).len() as i32)
                    .max(2)
            }
        }
    }
}

/// `VagabondAIProfile.ScoreToExhaustItem` (più basso = esaurito prima).
pub fn score_to_exhaust_item(state: &GameState, player: usize, item: Item) -> i32 {
    if item != Item::Sack && item != Item::Hammer && state.vagabond_ready_count(player, item) >= 3 {
        return 0;
    }
    let in_hostile_clearing = state.vagabond_pawn(player).is_some_and(|cl| {
        cl < MAX_CLEARINGS
            && (0..state.num_players()).any(|p| {
                state.vagabond_relationship(player, p) == Relationship::Hostile
                    && state.board()[cl].warriors[p] > 0
            })
    });
    match item {
        Item::Sack => {
            if can_tap_sack(state, player) {
                1
            } else {
                8
            }
        }
        Item::Boot | Item::Crossbow => 2,
        Item::Hammer => {
            if !state.craftable_cards(player).is_empty() {
                8
            } else {
                6
            }
        }
        Item::Sword => {
            if is_aggressive_character(state, player) {
                4
            } else if in_hostile_clearing {
                2
            } else {
                0
            }
        }
        Item::Teapot => {
            if can_exhaust_teapot_for_free(state, player) {
                0
            } else {
                2
            }
        }
        Item::Torch => {
            if is_explorable(state, player) || can_use_special_now(state, player) {
                6
            } else {
                2
            }
        }
        Item::Goldstack => {
            if effective_additional_draws(state, player) + state.hand(player).len() as i32 > 5 {
                1
            } else {
                4
            }
        }
    }
}

/// `VagabondAIProfile.ScoreToDamageItem` (più basso = danneggiato prima).
pub fn score_to_damage_item(state: &GameState, player: usize, item: Item, st: ItemState) -> i32 {
    if st.exhausted {
        return 0;
    }
    if item != Item::Sack && item != Item::Hammer && state.vagabond_ready_count(player, item) >= 3 {
        return 0;
    }
    let in_hostile_clearing = state.vagabond_pawn(player).is_some_and(|cl| {
        cl < MAX_CLEARINGS
            && (0..state.num_players()).any(|p| {
                state.vagabond_relationship(player, p) == Relationship::Hostile
                    && state.board()[cl].warriors[p] > 0
            })
    });
    match item {
        Item::Goldstack => 0,
        Item::Sword => {
            if is_aggressive_character(state, player) {
                2
            } else if in_hostile_clearing {
                1
            } else {
                0
            }
        }
        Item::Boot | Item::Crossbow | Item::Teapot => 1,
        Item::Torch => {
            if is_explorable(state, player) || can_use_special_now(state, player) {
                3
            } else {
                1
            }
        }
        Item::Hammer => 4,
        Item::Sack => {
            if can_tap_sack(state, player) {
                1
            } else {
                5
            }
        }
    }
}

/// `VagabondAIProfile.GetDiscardValue` (più alto = scartato per primo quando si supera la capacità).
fn get_discard_value(state: &GameState, player: usize, item: Item) -> i32 {
    if item != Item::Sack && item != Item::Hammer && state.vagabond_ready_count(player, item) >= 3 {
        return 5;
    }
    let any_hostile = (0..state.num_players())
        .any(|p| state.vagabond_relationship(player, p) == Relationship::Hostile);
    match item {
        Item::Boot | Item::Goldstack => 5,
        Item::Sword => {
            if is_aggressive_character(state, player) {
                3
            } else if any_hostile {
                4
            } else {
                5
            }
        }
        Item::Crossbow => {
            if is_aggressive_character(state, player) {
                3
            } else {
                4
            }
        }
        Item::Sack => {
            if can_tap_sack(state, player) {
                4
            } else {
                1
            }
        }
        Item::Teapot => 3,
        Item::Hammer => {
            if !state.craftable_cards(player).is_empty() {
                1
            } else {
                2
            }
        }
        Item::Torch => {
            let leader_vp = state.vp(profile::player_in_the_lead(state)) as i32;
            (leader_vp / 5) - 2
        }
    }
}

/// `VagabondAIProfile.GetRefreshValue` / `GetRepairValue`.
pub fn get_refresh_or_repair_value(state: &GameState, player: usize, item: Item) -> i32 {
    match item {
        Item::Sack => match open_item_slots(state, player) {
            ..=1 => 4,
            2 => 3,
            _ => 2,
        },
        Item::Boot => 2,
        Item::Crossbow | Item::Sword => {
            if is_aggressive_character(state, player) {
                4
            } else {
                3
            }
        }
        Item::Hammer => {
            if can_craft_with_extra_hammers(state, player, 1) > 0
                || damaged_count(state, player) >= 2
            {
                3
            } else {
                2
            }
        }
        Item::Teapot => (exhausted_or_damaged_count(state, player) + 1) / 2 + 1,
        Item::Torch => {
            if is_explorable(state, player) || can_use_special_now(state, player) {
                5
            } else {
                2
            }
        }
        Item::Goldstack => {
            if state.hand(player).len() <= 1 {
                3
            } else {
                2
            }
        }
    }
}

/// `ItemValue(t)` usato per `VagabondQuestItemEvaluator` e `VagabondImproviseItemEvaluator`.
fn quest_item_value(state: &GameState, player: usize, item: Item) -> i32 {
    let cap = state.vagabond_item_limit(player) as i32;
    let satchel = state.vagabond_carried_count(player) as i32;
    let in_quest = state
        .open_quests()
        .iter()
        .any(|&qid| GameState::quest_info(qid).1.contains(&item));
    let ready = i32::from(state.vagabond_ready_count(player, item));
    let adj = i32::from(in_quest) - (ready - 1);
    adj + match item {
        Item::Sack => 7 + if satchel >= cap { 3 } else { 0 } - (cap - satchel).max(0),
        Item::Boot => 2,
        Item::Crossbow | Item::Sword => 3,
        Item::Hammer => 4,
        Item::Teapot => {
            if satchel >= cap {
                9
            } else {
                6
            }
        }
        Item::Torch => 9,
        Item::Goldstack => 8 + if satchel >= cap { 3 } else { 0 } - state.hand(player).len() as i32,
    }
}

// --- Setup ---

/// `VagabondChooseVagabondEvaluator`: selezione pesata fra i 9 personaggi.
pub fn choose_character(state: &GameState, legal_chars: &[Character], rng: &mut Rng) -> Action {
    let militant = (0..state.num_players())
        .filter(|&p| matches!(state.faction(p), Faction::Marquise | Faction::Eyrie))
        .count() as f64;
    let has_marquise = (0..state.num_players()).any(|p| state.faction(p) == Faction::Marquise);

    let weighted: Vec<(Character, f64)> = legal_chars
        .iter()
        .copied()
        .map(|ch| {
            let w = match ch {
                Character::Thief => 26.0,
                Character::Ronin => 23.0,
                Character::Ranger => 18.0,
                Character::Adventurer => 15.0,
                Character::Tinker => 14.0,
                Character::Arbiter => (12.0 * militant - 8.0).max(1.0),
                Character::Harrier => 4.0 * militant + if has_marquise { 10.0 } else { 0.0 },
                Character::Vagrant => (7.0 * militant - 7.0).max(1.0),
                Character::Scoundrel => (3.0 * militant - 3.0).max(1.0),
            };
            (ch, w)
        })
        .collect();
    let chosen = profile::weighted_random(&weighted, rng).unwrap_or(legal_chars[0]);
    Action::Character(chosen)
}

/// `VagabondStartingLocationEvaluator`: conta le radure adiacenti con rovine (0 se c'è già una pedina).
pub fn choose_starting_forest(state: &GameState, legal_nodes: &[usize], rng: &mut Rng) -> Action {
    profile::choose_best(legal_nodes, rng, |node| {
        let has_pawn = (0..state.num_players()).any(|p| state.vagabond_pawn(p) == Some(node));
        if has_pawn || node < MAX_CLEARINGS {
            return 0;
        }
        let forest = &state.map().forests[node - MAX_CLEARINGS];
        forest
            .clearings
            .iter()
            .filter(|&&cl| state.board()[cl].ruin)
            .count() as i32
    })
    .map_or_else(|| Action::Clearing(legal_nodes[0]), Action::Clearing)
}

// --- Alba: Refresh e Slip ---

/// `VagabondRefreshEvaluator`: `-1` se danneggiato, altrimenti `GetRefreshValue`.
pub fn choose_refresh(
    state: &GameState,
    player: usize,
    legal_items: &[(Item, ItemState)],
    rng: &mut Rng,
) -> Action {
    profile::choose_best(legal_items, rng, |(it, st)| {
        if st.damaged {
            -1
        } else {
            get_refresh_or_repair_value(state, player, it)
        }
    })
    .map_or_else(
        || Action::Item(legal_items[0].0, legal_items[0].1),
        |(i, s)| Action::Item(i, s),
    )
}

fn should_use_forest_to_repair(state: &GameState, player: usize) -> bool {
    !(state.vagabond_character(player) == Some(Character::Ranger)
        && damaged_count(state, player) <= 3
        && state.vagabond_ready_count(player, Item::Torch) > 0)
}

fn should_rest(state: &GameState, player: usize) -> bool {
    damaged_count(state, player) > 2 && should_use_forest_to_repair(state, player)
}

fn get_value_for_rest(state: &GameState, player: usize) -> i32 {
    if should_rest(state, player) {
        return 100;
    }
    let fresh_hammers = i32::from(state.vagabond_ready_count(player, Item::Hammer));
    let is_ranger = state.vagabond_character(player) == Some(Character::Ranger);
    let has_torch = state.vagabond_ready_count(player, Item::Torch) > 0;
    let repair_cap = fresh_hammers + if is_ranger && has_torch { 3 } else { 0 };
    let dmg = damaged_count(state, player);
    let use_hideout = if is_ranger && has_torch && (dmg >= 2 || dmg > fresh_hammers) {
        1
    } else {
        0
    };
    let after_hideout = (dmg - 3 * use_hideout).max(0);
    let hammer_rep = after_hideout.min(repair_cap);
    let unrepaired = (after_hideout - hammer_rep).max(0);
    50 * unrepaired
}

/// `VagabondSlipEvaluator`: sceglie lo spostamento gratuito migliore se `> 0`, altrimenti passa.
pub fn choose_slip(
    state: &GameState,
    player: usize,
    legal_nodes: &[usize],
    c: &AiConstants,
    rng: &mut Rng,
) -> Action {
    let Some(current) = state.vagabond_pawn(player) else {
        return Action::Pass;
    };
    let best = profile::choose_best(legal_nodes, rng, |target| {
        if target < MAX_CLEARINGS {
            round_ties_even(f64::from(valuation_for_move(
                state, player, current, target, false, c,
            ))) + 1
        } else {
            let rest_val = get_value_for_rest(state, player);
            let forest = &state.map().forests[target - MAX_CLEARINGS];
            let across_best = forest
                .clearings
                .iter()
                .copied()
                .filter(|&adj| adj != current && !legal_nodes.contains(&adj))
                .map(|adj| valuation_for_move(state, player, current, adj, false, c) as i32)
                .max();
            match across_best {
                None => rest_val,
                Some(a) if a <= rest_val => rest_val + a,
                Some(a) => a,
            }
        }
    });
    if let Some(target) = best {
        let score = if target < MAX_CLEARINGS {
            round_ties_even(f64::from(valuation_for_move(
                state, player, current, target, false, c,
            ))) + 1
        } else {
            get_value_for_rest(state, player).max(1)
        };
        if score > 0 {
            return Action::Clearing(target);
        }
    }
    Action::Pass
}

// --- Sabotaggio, Missioni, Aiuto e Valutazione Movimento ---

fn should_sabotage_player(state: &GameState, player: usize, target: usize) -> bool {
    if !state.are_enemies(player, target) {
        return false;
    }
    if state.vagabond_relationship(player, target) == Relationship::Hostile
        || state.active_dominance(player).is_some()
    {
        return true;
    }
    let mut vps: Vec<u32> = (0..state.num_players()).map(|p| state.vp(p)).collect();
    vps.sort_unstable_by(|a, b| b.cmp(a));
    let half = (state.num_players() / 2).max(1);
    let cutoff = vps.get(half - 1).copied().unwrap_or(0);
    let top_half_late = state.vp(target) >= cutoff && state.vp(target) > 18;

    match state.faction(target) {
        Faction::Marquise => {
            let b = state.buildings_count(target, BuildingKind::Sawmill)
                + state.buildings_count(target, BuildingKind::Workshop)
                + state.buildings_count(target, BuildingKind::Recruiter);
            top_half_late || b >= 7
        }
        Faction::Eyrie => {
            let ruled = (0..state.board().len())
                .filter(|&cl| state.ruler(cl) == Some(target))
                .count();
            top_half_late || ruled >= 5
        }
        Faction::Alliance => {
            let ruled = (0..state.board().len())
                .filter(|&cl| state.ruler(cl) == Some(target))
                .count();
            let resources = state.hand(target).len()
                + state.supporters(target).len()
                + state.alliance_sympathy_count(target)
                + usize::from(state.officers(target));
            top_half_late || ruled >= 4 || resources > 4
        }
        _ => top_half_late,
    }
}

/// Infamia attesa in battaglia (usa la logica corretta di `AdditionalBattleScoreModifiers`:
/// -1 se NON ancora Ostile, perché il 1° guerriero rende Ostili senza segnare Infamia).
fn expected_infamy(state: &GameState, player: usize, target: usize, cl: usize) -> f64 {
    if state.active_dominance(player).is_some() {
        return 0.0;
    }
    let pred = combat::predict_battle(state, cl, player, target, BattleOverrides::default());
    let hostile = state.vagabond_relationship(player, target) == Relationship::Hostile;
    (pred.expected_hits - if hostile { 0.0 } else { 1.0 }).max(0.0)
}

fn strike_value_for_faction(
    state: &GameState,
    player: usize,
    target: usize,
    cl: usize,
    c: &AiConstants,
) -> i32 {
    let cs = &state.board()[cl];
    if state.active_dominance(player).is_some() {
        return if cs.warriors[target] > 0 || cs.buildings_of(target) + cs.tokens_of(target) > 0 {
            15
        } else {
            0
        };
    }
    if cs.warriors[target] > 0 {
        cards::get_value_for_vp(state, player, 1, c)
    } else if cs.buildings_of(target) + cs.tokens_of(target) > 0 {
        cards::get_value_for_vp(state, player, 2, c)
    } else {
        0
    }
}

fn willing_to_fight(state: &GameState, player: usize, target: usize, cl: usize) -> bool {
    if !state.are_enemies(player, target) {
        return false;
    }
    let cs = &state.board()[cl];
    let has_assets = cs.buildings_of(target) + cs.tokens_of(target) > 0;
    if cs.warriors[target] == 0 && has_assets {
        return true;
    }
    if !(should_sabotage_player(state, player, target) || is_aggressive_character(state, player)) {
        return false;
    }
    if state.active_dominance(player).is_none() {
        expected_infamy(state, player, target, cl) > 0.0
            && profile::vagabond_rel_zone(state, player, target) < 3
    } else {
        cs.warriors[target] > 0 || has_assets
    }
}

fn willing_to_strike(
    state: &GameState,
    player: usize,
    target: usize,
    cl: usize,
    c: &AiConstants,
) -> bool {
    if !state.are_enemies(player, target) {
        return false;
    }
    let cs = &state.board()[cl];
    let has_assets = cs.buildings_of(target) + cs.tokens_of(target) > 0;
    if cs.warriors[target] == 0 && has_assets {
        return true;
    }
    if !(should_sabotage_player(state, player, target) || is_aggressive_character(state, player)) {
        return false;
    }
    if state.active_dominance(player).is_none() {
        strike_value_for_faction(state, player, target, cl, c) > 0
            && profile::vagabond_rel_zone(state, player, target) < 3
    } else {
        cs.warriors[target] > 0 || has_assets
    }
}

fn quest_next_vp(state: &GameState, player: usize, qid: QuestId) -> i32 {
    let suit = GameState::quest_info(qid).0;
    let done = state
        .vagabond_completed_quests(player)
        .iter()
        .filter(|&&q| GameState::quest_info(q).0 == suit)
        .count() as i32;
    done + 1
}

fn quest_value(state: &GameState, player: usize, qid: QuestId, c: &AiConstants) -> i32 {
    let hand_len = state.hand(player).len() as i32;
    let card_val = if hand_len == 0 {
        15
    } else {
        5 * (5 - effective_additional_draws(state, player) - hand_len).clamp(0, 2)
    };
    let vp_val = cards::get_value_for_vp(state, player, quest_next_vp(state, player, qid), c);
    vp_val.max(card_val)
}

fn aid_threshold_and_vp(rel: Relationship) -> Option<(u8, i32)> {
    match rel {
        Relationship::Track(0) => Some((1, 1)),
        Relationship::Track(1) => Some((2, 2)),
        Relationship::Track(2) => Some((3, 2)),
        Relationship::Track(_) | Relationship::Hostile => None,
    }
}

fn aid_value_for_target(
    state: &GameState,
    player: usize,
    cl: usize,
    other: usize,
    c: &AiConstants,
) -> i32 {
    if other == player || state.faction(other) == Faction::Vagabond {
        return 0;
    }
    let suit = state.map().clearings[cl].suit;
    let matching_cards: Vec<CardId> = state
        .hand(player)
        .iter()
        .copied()
        .filter(|&cid| profile::suit_matches(state.card_db().cards[usize::from(cid)].suit, suit))
        .collect();
    if matching_cards.is_empty() {
        return 0;
    }
    let unexhausted = unexhausted_undamaged_total(state, player).max(0) as usize;
    let max_aids = matching_cards.len().min(unexhausted) as u8;
    if max_aids == 0 {
        return 0;
    }
    let rel = state.vagabond_relationship(player, other);
    let mut score = 0i32;
    if let Some((thresh, next_vp)) = aid_threshold_and_vp(rel) {
        if state.turn_aided(other) + max_aids >= thresh {
            score += cards::get_value_for_vp(state, player, next_vp, c);
        }
    }
    if rel == Relationship::Track(3) {
        score += cards::get_value_for_vp(state, player, 2, c);
    }
    if let Some(best_item_val) = state
        .items(other)
        .iter()
        .map(|&it| 2 * acquire_item_value(state, player, it))
        .max()
    {
        score += best_item_val;
    }
    score
}

fn value_of_being_in_location(
    state: &GameState,
    player: usize,
    loc: usize,
    ignore_torch: bool,
    c: &AiConstants,
) -> f32 {
    if loc >= MAX_CLEARINGS {
        return get_value_for_rest(state, player) as f32;
    }
    let mut total = 0.0f32;
    let suit = state.map().clearings[loc].suit;

    // 1. Torcia: Explore o abilità speciale
    if state.vagabond_ready_count(player, Item::Torch) > 0 {
        let explore_val = if has_ruin_with_potential_items(state, player, loc) {
            let owned_ruin: Vec<Item> = state
                .vagabond_items(player)
                .into_iter()
                .filter(|&(_, st, _)| st.ruin)
                .map(|(it, _, _)| it)
                .collect();
            let rem_items: Vec<Item> = state.board()[loc]
                .ruin_items
                .iter()
                .copied()
                .filter(|it| !owned_ruin.contains(it))
                .collect();
            let avg = if rem_items.is_empty() {
                0.0
            } else {
                rem_items
                    .iter()
                    .map(|&it| acquire_item_value(state, player, it) as f32)
                    .sum::<f32>()
                    / (rem_items.len() as f32)
            };
            let v = cards::get_value_for_vp(state, player, 1, c) as f32 + 41.0 + avg;
            if ignore_torch {
                v * 0.5
            } else {
                v
            }
        } else {
            0.0
        };

        let special_val = if ignore_torch {
            0.0
        } else {
            match state.vagabond_character(player) {
                Some(Character::Thief) => {
                    let leader = profile::player_in_the_lead(state);
                    (0..state.num_players())
                        .filter(|&p| {
                            p != player
                                && state.are_enemies(player, p)
                                && !state.hand(p).is_empty()
                                && (state.board()[loc].warriors[p] > 0
                                    || state.board()[loc].buildings_of(p)
                                        + state.board()[loc].tokens_of(p)
                                        > 0)
                        })
                        .map(|p| {
                            (c.vagabond_move_to_steal
                                + if p == leader {
                                    c.vagabond_move_to_steal_from_leader_bonus
                                } else {
                                    0
                                }) as f32
                        })
                        .fold(0.0f32, f32::max)
                }
                Some(Character::Tinker) => state
                    .discard()
                    .iter()
                    .copied()
                    .filter(|&cid| Some(state.card_db().cards[usize::from(cid)].suit) == suit)
                    .map(|cid| cards::card_value(state, player, cid, c) as f32)
                    .fold(0.0f32, f32::max),
                Some(Character::Vagrant) => best_instigate_score(state, player, loc, c) as f32,
                _ => 0.0,
            }
        };
        total += explore_val.max(special_val);
    }

    // 2. Missioni completabili nella radura
    let best_quest = state
        .open_quests()
        .iter()
        .copied()
        .filter(|&qid| Some(GameState::quest_info(qid).0) == suit)
        .filter_map(|qid| {
            let (miss, _) = state.vagabond_quest_shortfall(player, qid);
            let can_imp = state.vagabond_character(player) == Some(Character::Adventurer)
                && !state.turn_improvised();
            if miss == 0 || (miss == 1 && can_imp) {
                let uses_torch = GameState::quest_info(qid).1.contains(&Item::Torch);
                let qv = quest_value(state, player, qid, c) as f32;
                Some(if uses_torch && ignore_torch {
                    qv * 0.5
                } else {
                    qv
                })
            } else {
                None
            }
        })
        .fold(0.0f32, f32::max);
    total += best_quest;

    // 3. Valore Aiuto nella radura
    let best_aid = (0..state.num_players())
        .filter(|&p| {
            p != player
                && state.faction(p) != Faction::Vagabond
                && (state.board()[loc].warriors[p] > 0
                    || state.board()[loc].buildings_of(p) + state.board()[loc].tokens_of(p) > 0)
        })
        .map(|p| aid_value_for_target(state, player, loc, p, c))
        .max()
        .unwrap_or(0);
    total += best_aid as f32;

    // 4. Valore Crafting nella radura
    let hammers = usize::from(state.vagabond_ready_count(player, Item::Hammer));
    if hammers > 0 {
        let best_craft = state
            .hand(player)
            .iter()
            .filter_map(|&cid| {
                let card = &state.card_db().cards[usize::from(cid)];
                let cr = card.craft.as_ref()?;
                if cr.cost.len() > hammers
                    || !cr.cost.iter().all(|&s| s == Suit::Bird || Some(s) == suit)
                {
                    return None;
                }
                let cv = cards::card_value(state, player, cid, c);
                let is_item = matches!(cr.effect, CraftEffect::Item(_));
                if is_item && state.active_dominance(player).is_none() {
                    Some((cv * 3) as f32)
                } else {
                    Some(cv as f32)
                }
            })
            .fold(0.0f32, f32::max);
        total += best_craft;
    }

    // 5. Battaglia / Infamia
    let swords = i32::from(state.vagabond_ready_count(player, Item::Sword));
    if swords > 0 {
        let best_bat = (0..state.num_players())
            .filter(|&p| {
                willing_to_fight(state, player, p, loc)
                    && (state.board()[loc].warriors[p] > 0
                        || state.board()[loc].buildings_of(p) + state.board()[loc].tokens_of(p) > 0)
            })
            .map(|p| {
                combat::value_for_battle(
                    state,
                    player,
                    loc,
                    player,
                    p,
                    BattleOverrides::default(),
                    c,
                    BattleEvalContext::default(),
                )
                .0
            })
            .max()
            .unwrap_or(0);
        total += (swords * best_bat.max(0)) as f32;
    }

    // 6. Colpo (Crossbow)
    let xbows = i32::from(state.vagabond_ready_count(player, Item::Crossbow));
    if xbows > 0 {
        let best_strike = (0..state.num_players())
            .filter(|&p| willing_to_strike(state, player, p, loc, c))
            .map(|p| strike_value_for_faction(state, player, p, loc, c))
            .max()
            .unwrap_or(0);
        total += (xbows * best_strike.max(0)) as f32;
    }

    // 7. Rovine adiacenti
    let adj_ruins = state.map().adjacent[loc]
        .iter()
        .filter(|&&n| has_ruin_with_potential_items(state, player, n))
        .count() as f32;
    total += adj_ruins;

    // 8. Combattimenti adiacenti (se personaggio aggressivo)
    if is_aggressive_character(state, player) {
        let adj_fights = state.map().adjacent[loc]
            .iter()
            .filter(|&&n| {
                (0..state.num_players()).any(|p| {
                    willing_to_fight(state, player, p, n)
                        || willing_to_strike(state, player, p, n, c)
                })
            })
            .count() as f32;
        total += adj_fights;
    }

    total
}

fn dist_to_nearest(state: &GameState, from: usize, pred: impl Fn(usize) -> bool) -> i32 {
    if from >= MAX_CLEARINGS {
        let forest = &state.map().forests[from - MAX_CLEARINGS];
        return forest
            .clearings
            .iter()
            .filter_map(|&cl| {
                (0..state.board().len())
                    .filter(|&g| pred(g))
                    .filter_map(|g| profile::clearing_distance(state, cl, g))
                    .min()
                    .map(|d| d as i32 + 1)
            })
            .min()
            .unwrap_or(6);
    }
    (0..state.board().len())
        .filter(|&g| pred(g))
        .filter_map(|g| profile::clearing_distance(state, from, g))
        .min()
        .map_or(6, |d| d as i32)
}

fn has_completable_quest_at(state: &GameState, player: usize, cl: usize) -> bool {
    if cl >= MAX_CLEARINGS {
        return false;
    }
    let suit = state.map().clearings[cl].suit;
    state.open_quests().iter().any(|&qid| {
        Some(GameState::quest_info(qid).0) == suit
            && state.vagabond_quest_shortfall(player, qid).0 == 0
    })
}

/// `VagabondAIProfile.ValuationForMove`.
pub fn valuation_for_move(
    state: &GameState,
    player: usize,
    origin: usize,
    dest: usize,
    ignore_torch: bool,
    c: &AiConstants,
) -> f32 {
    let mut s = value_of_being_in_location(state, player, dest, ignore_torch, c)
        - value_of_being_in_location(state, player, origin, ignore_torch, c);

    if !has_ruin_with_potential_items(state, player, origin)
        && !has_ruin_with_potential_items(state, player, dest)
    {
        let d_o = dist_to_nearest(state, origin, |cl| {
            has_ruin_with_potential_items(state, player, cl)
        });
        let d_d = dist_to_nearest(state, dest, |cl| {
            has_ruin_with_potential_items(state, player, cl)
        });
        s += ((d_o - d_d) * c.vagabond_move_closer_to_ruin) as f32;
    }

    if !has_completable_quest_at(state, player, origin)
        && !has_completable_quest_at(state, player, dest)
    {
        let d_o = dist_to_nearest(state, origin, |cl| {
            has_completable_quest_at(state, player, cl)
        });
        let d_d = dist_to_nearest(state, dest, |cl| {
            has_completable_quest_at(state, player, cl)
        });
        s += ((d_o - d_d) * c.vagabond_move_closer_to_quest) as f32;
    }

    s
}

// --- Giorno (`VagabondDaylightChoiceEvaluator`) ---

fn score_strike_target(state: &GameState, player: usize, target: usize, c: &AiConstants) -> i32 {
    let Some(cl) = state.vagabond_pawn(player) else {
        return 0;
    };
    if cl >= MAX_CLEARINGS || !state.are_enemies(player, target) {
        return 0;
    }
    let cs = &state.board()[cl];
    let has_w = cs.warriors[target] > 0;
    let has_assets = cs.buildings_of(target) + cs.tokens_of(target) > 0;
    let mut score = 0i32;
    let hostile = state.vagabond_relationship(player, target) == Relationship::Hostile;
    if hostile {
        score += c.vagabond_strike_hostile_buff;
    }
    score += round_ties_even(
        f64::from(c.vagabond_strike_valuable_location_buff)
            * profile::dominance_challenge_clearing_scalar(state, player, cl),
    );
    let fresh_sword = state.vagabond_ready_count(player, Item::Sword) > 0;
    if has_w
        && should_sabotage_player(state, player, target)
        && fresh_sword
        && cs.warriors[target] <= 1
        && has_assets
    {
        score += c.vagabond_strike_removes_token + 1;
    } else if !has_w && has_assets {
        let partner_here = state
            .vagabond_coalition(player)
            .is_some_and(|p| cs.warriors[p] > 0);
        if partner_here {
            score -= 100;
        } else {
            score += c.vagabond_strike_removes_token;
            if state.faction(target) == Faction::Alliance {
                score += 1 + i32::from(cs.buildings_of(target) > 0);
            }
        }
    } else if hostile {
        score += profile::progress_towards_victory(state, target) / 2;
    }
    if is_aggressive_character(state, player) && score > 0 {
        score += 10;
    }
    score
}

fn best_instigate_score(state: &GameState, player: usize, cl: usize, c: &AiConstants) -> i32 {
    let mut best = 0i32;
    let present: Vec<usize> = (0..state.num_players())
        .filter(|&p| {
            state.board()[cl].warriors[p] > 0
                || state.board()[cl].buildings_of(p) + state.board()[cl].tokens_of(p) > 0
                || state.vagabond_pawn(p) == Some(cl)
        })
        .collect();
    for &att in &present {
        if combat::battle_piece_count(state, att, cl) == 0 {
            continue;
        }
        for &def in &present {
            if att == def {
                continue;
            }
            let (base, pred) = combat::value_for_battle(
                state,
                player,
                cl,
                att,
                def,
                BattleOverrides::default(),
                c,
                BattleEvalContext::default(),
            );
            let extra = if att != player && state.active_dominance(player).is_none() {
                let hostile = state.vagabond_relationship(player, att) == Relationship::Hostile;
                round_ties_even(
                    20.0 * (pred.expected_damages - if hostile { 0.0 } else { 1.0 }).max(0.0),
                )
            } else {
                0
            };
            best = best.max(base + extra);
        }
    }
    best
}

fn eval_special_button(state: &GameState, player: usize, c: &AiConstants) -> i32 {
    let Some(cl) = state.vagabond_pawn(player) else {
        return 0;
    };
    if cl >= MAX_CLEARINGS {
        return 0;
    }
    match state.vagabond_character(player) {
        Some(Character::Thief) => (0..state.num_players())
            .filter(|&p| {
                p != player
                    && state.are_enemies(player, p)
                    && !state.hand(p).is_empty()
                    && (state.board()[cl].warriors[p] > 0
                        || state.board()[cl].buildings_of(p) + state.board()[cl].tokens_of(p) > 0)
            })
            .map(|p| state.hand(p).len() as i32)
            .max()
            .unwrap_or(0),
        Some(Character::Tinker) => {
            let suit = state.map().clearings[cl].suit;
            state
                .discard()
                .iter()
                .copied()
                .filter(|&cid| Some(state.card_db().cards[usize::from(cid)].suit) == suit)
                .map(|cid| {
                    let own = cards::card_value(state, player, cid, c) / 10;
                    let partner = state
                        .vagabond_coalition(player)
                        .map_or(0, |p| cards::card_value(state, p, cid, c) / 10);
                    own.max(partner)
                })
                .max()
                .unwrap_or(0)
        }
        Some(Character::Ranger) => {
            let dmg = damaged_count(state, player);
            if dmg >= 3 {
                20 * dmg.min(3)
            } else {
                0
            }
        }
        Some(Character::Vagrant) => best_instigate_score(state, player, cl, c),
        Some(Character::Scoundrel) => {
            if has_ruin_with_potential_items(state, player, cl) {
                return 0;
            }
            let vp_val = cards::get_value_for_vp(
                state,
                player,
                profile::all_enemy_scoring_pieces(state, player, cl),
                c,
            );
            if vp_val >= 1000 {
                return vp_val;
            }
            let base = vp_val
                + 5 * (state.map().adjacent[cl].len() as i32
                    + profile::all_enemy_warriors(state, player, cl));
            let rem_ruins = (0..state.board().len())
                .filter(|&x| has_ruin_with_potential_items(state, player, x))
                .count() as i32;
            let leader_vp = state.vp(profile::player_in_the_lead(state));
            let pen = if leader_vp <= 5 {
                15
            } else if leader_vp <= 24 {
                10
            } else {
                0
            };
            base - (rem_ruins + 2) * pen
        }
        Some(Character::Harrier) => (0..state.board().len())
            .filter(|&dest| dest != cl && !state.board()[dest].scorched)
            .map(|dest| {
                round_ties_even(f64::from(valuation_for_move(
                    state, player, cl, dest, true, c,
                )))
            })
            .max()
            .unwrap_or(0),
        _ => 0,
    }
}

pub fn choose_daylight_button(
    state: &GameState,
    player: usize,
    buttons: &[Button],
    c: &AiConstants,
    rng: &mut Rng,
) -> Action {
    let Some(pawn) = state.vagabond_pawn(player) else {
        return Action::Button(0);
    };

    // 1. Se siamo in foresta e dobbiamo riposare, chiudi subito il Giorno per riparare in Sera
    if pawn >= MAX_CLEARINGS && should_rest(state, player) {
        if let Some(idx) = buttons.iter().position(|&b| b == Button::EndDaylight) {
            return Action::Button(idx);
        }
    }

    // 2. Scorciatoia di vittoria immediata
    let to_win = profile::points_to_win(state, player);
    if to_win > 0 {
        for (idx, &btn) in buttons.iter().enumerate() {
            let win = match btn {
                Button::Quest => state
                    .vagabond_completable_quests(player)
                    .into_iter()
                    .any(|q| quest_next_vp(state, player, q) >= to_win),
                Button::Craft => state.craftable_cards(player).into_iter().any(|cid| {
                    cards::crafting_vp(state, player, &state.card_db().cards[usize::from(cid)])
                        >= to_win
                }),
                Button::Aid => state.vagabond_aid_targets(player).into_iter().any(|t| {
                    let rel = state.vagabond_relationship(player, t);
                    (rel == Relationship::Track(3) && 2 >= to_win)
                        || aid_threshold_and_vp(rel)
                            .is_some_and(|(th, vp)| state.turn_aided(t) + 1 >= th && vp >= to_win)
                }),
                _ => false,
            };
            if win {
                return Action::Button(idx);
            }
        }
    }

    // 3. Valuta ogni bottone disponibile
    let mut scored: Vec<(usize, Button, i32)> = Vec::new();
    for (idx, &btn) in buttons.iter().enumerate() {
        let s = match btn {
            Button::Explore => {
                if has_ruin_with_potential_items(state, player, pawn) {
                    c.vagabond_explore
                } else {
                    0
                }
            }
            Button::Move => state
                .vagabond_move_destinations(player)
                .into_iter()
                .map(|d| {
                    round_ties_even(f64::from(valuation_for_move(
                        state, player, pawn, d, false, c,
                    )))
                })
                .max()
                .unwrap_or(0),
            Button::Craft => state
                .craftable_cards(player)
                .into_iter()
                .map(|cid| {
                    round_ties_even(f64::from(cards::get_craft_score(state, player, cid, c)))
                })
                .max()
                .unwrap_or(0),
            Button::Aid => state
                .vagabond_aid_targets(player)
                .into_iter()
                .map(|t| aid_value_for_target(state, player, pawn, t, c))
                .max()
                .unwrap_or(0),
            Button::Quest => state
                .vagabond_completable_quests(player)
                .into_iter()
                .map(|q| {
                    let mut qv = quest_value(state, player, q, c);
                    if state.vagabond_quest_shortfall(player, q).0 == 1 {
                        let cheapest = state
                            .vagabond_items(player)
                            .into_iter()
                            .filter(|&(_, st, _)| !st.exhausted && !st.damaged)
                            .map(|(it, _, _)| quest_item_value(state, player, it))
                            .min()
                            .unwrap_or(0);
                        qv -= cheapest;
                    }
                    qv
                })
                .max()
                .unwrap_or(0),
            Button::Repair => state
                .vagabond_items(player)
                .into_iter()
                .filter(|&(_, st, _)| st.damaged)
                .map(|(it, st, _)| {
                    get_refresh_or_repair_value(state, player, it)
                        + if !st.exhausted { 30 } else { 0 }
                })
                .max()
                .unwrap_or(0),
            Button::Battle => state
                .battle_defenders_in(player, pawn)
                .into_iter()
                .filter(|&def| willing_to_fight(state, player, def, pawn))
                .map(|def| {
                    combat::value_for_battle(
                        state,
                        player,
                        pawn,
                        player,
                        def,
                        BattleOverrides::default(),
                        c,
                        BattleEvalContext::default(),
                    )
                    .0
                })
                .max()
                .unwrap_or(0),
            Button::Strike => (0..state.num_players())
                .filter(|&p| willing_to_strike(state, player, p, pawn, c))
                .map(|p| score_strike_target(state, player, p, c))
                .max()
                .unwrap_or(0),
            Button::Special => eval_special_button(state, player, c),
            Button::ActivateDominance => shared::eval_activate_dominance(state, player),
            Button::OpenPath => shared::eval_open_path(state, player, c),
            Button::TaxCollector => shared::eval_tax_collector(state, player, c),
            Button::EndDaylight | Button::TakeDominance | Button::Codebreakers => 0,
            _ => 0,
        };
        if s > 0 {
            scored.push((idx, btn, s));
        }
    }

    if scored.is_empty() {
        let end_idx = buttons
            .iter()
            .position(|&b| b == Button::EndDaylight)
            .unwrap_or(0);
        return Action::Button(end_idx);
    }

    profile::shuffle(rng, &mut scored);
    scored.sort_by_key(|a| std::cmp::Reverse(a.2));
    let mut best = scored[0];

    // Override `do-local-action-before-moving` di `VagabondDaylightChoiceEvaluator`
    if scored.len() >= 2 {
        let second = scored[1];
        let is_glide = best.1 == Button::Special
            && state.vagabond_character(player) == Some(Character::Harrier);
        if best.1 == Button::Move || is_glide {
            if (second.1 == Button::Explore && !is_glide) || second.1 == Button::Craft {
                best = second;
            } else if second.1 == Button::Aid {
                let best_dest =
                    state
                        .vagabond_move_destinations(player)
                        .into_iter()
                        .max_by(|&a, &b| {
                            valuation_for_move(state, player, pawn, a, false, c)
                                .total_cmp(&valuation_for_move(state, player, pawn, b, false, c))
                        });
                let cur_aid = state
                    .vagabond_aid_targets(player)
                    .into_iter()
                    .map(|t| aid_value_for_target(state, player, pawn, t, c))
                    .max()
                    .unwrap_or(0);
                let dest_aid = best_dest.map_or(0, |d| {
                    (0..state.num_players())
                        .filter(|&p| {
                            p != player
                                && state.faction(p) != Faction::Vagabond
                                && (state.board()[d].warriors[p] > 0
                                    || state.board()[d].buildings_of(p)
                                        + state.board()[d].tokens_of(p)
                                        > 0)
                        })
                        .map(|p| aid_value_for_target(state, player, d, p, c))
                        .max()
                        .unwrap_or(0)
                });
                if cur_aid >= dest_aid {
                    best = second;
                }
            }
        }
    }

    Action::Button(best.0)
}

// --- Sotto-decisioni Vagabondo ---

pub fn choose_move_destination(
    state: &GameState,
    player: usize,
    legal_nodes: &[usize],
    ignore_torch: bool,
    c: &AiConstants,
    rng: &mut Rng,
) -> Action {
    let origin = state.vagabond_pawn(player).unwrap_or(0);
    profile::choose_best_f64(legal_nodes, rng, |dest| {
        f64::from(valuation_for_move(
            state,
            player,
            origin,
            dest,
            ignore_torch,
            c,
        ))
    })
    .map_or_else(
        || Action::Clearing(legal_nodes[0]),
        |(d, _)| Action::Clearing(d),
    )
}

pub fn choose_repair(
    state: &GameState,
    player: usize,
    legal_items: &[(Item, ItemState)],
    rng: &mut Rng,
) -> Action {
    profile::choose_best(legal_items, rng, |(it, st)| {
        get_refresh_or_repair_value(state, player, it) + if !st.exhausted { 30 } else { 0 }
    })
    .map_or_else(
        || Action::Item(legal_items[0].0, legal_items[0].1),
        |(i, s)| Action::Item(i, s),
    )
}

pub fn choose_damage(
    state: &GameState,
    player: usize,
    legal_items: &[(Item, ItemState)],
    rng: &mut Rng,
) -> Action {
    profile::choose_worst(legal_items, rng, |(it, st)| {
        score_to_damage_item(state, player, it, st)
    })
    .map_or_else(
        || Action::Item(legal_items[0].0, legal_items[0].1),
        |(i, s)| Action::Item(i, s),
    )
}

pub fn choose_capacity_discard(
    state: &GameState,
    player: usize,
    legal_items: &[(Item, ItemState)],
    rng: &mut Rng,
) -> Action {
    profile::choose_best(legal_items, rng, |(it, _)| {
        get_discard_value(state, player, it)
    })
    .map_or_else(
        || Action::Item(legal_items[0].0, legal_items[0].1),
        |(i, s)| Action::Item(i, s),
    )
}

pub fn choose_explore_item(
    state: &GameState,
    player: usize,
    legal_items: &[(Item, ItemState)],
    rng: &mut Rng,
) -> Action {
    profile::choose_best(legal_items, rng, |(it, _)| {
        acquire_item_value(state, player, it)
    })
    .map_or(Action::Pass, |(i, s)| Action::Item(i, s))
}

pub fn choose_aid_target(
    state: &GameState,
    player: usize,
    legal_players: &[usize],
    c: &AiConstants,
    rng: &mut Rng,
) -> Action {
    let cl = state.vagabond_pawn(player).unwrap_or(0);
    profile::choose_best(legal_players, rng, |t| {
        aid_value_for_target(state, player, cl, t, c)
    })
    .map_or_else(|| Action::Player(legal_players[0]), Action::Player)
}

/// `VagabondAidChooseCardEvaluator` (versione corretta del segno: minimizza valore per nemico, massimizza per partner di coalizione).
pub fn choose_aid_card(
    state: &GameState,
    player: usize,
    target: usize,
    legal_cards: &[CardId],
    c: &AiConstants,
    rng: &mut Rng,
) -> Action {
    let in_coalition = state.vagabond_coalition(player) == Some(target);
    profile::choose_worst(legal_cards, rng, |cid| {
        let v_self = cards::card_value(state, player, cid, c);
        let v_other = cards::card_value(state, target, cid, c).max(0);
        let is_bird = state.card_db().cards[usize::from(cid)].suit == Suit::Bird;
        let can_craft = state.craftable_cards(player).contains(&cid);
        let craft_mod = if can_craft { 10 } else { 0 };
        if in_coalition {
            v_self - 2 * v_other - if is_bird { 20 } else { 0 } + craft_mod
        } else {
            v_self + v_other / 2 + if is_bird { 20 } else { 0 } + craft_mod
        }
    })
    .map_or_else(|| Action::Card(legal_cards[0]), Action::Card)
}

pub fn choose_aid_exhaust(
    state: &GameState,
    player: usize,
    legal_items: &[(Item, ItemState)],
    rng: &mut Rng,
) -> Action {
    profile::choose_worst(legal_items, rng, |(it, _)| {
        score_to_exhaust_item(state, player, it)
    })
    .map_or_else(
        || Action::Item(legal_items[0].0, legal_items[0].1),
        |(i, s)| Action::Item(i, s),
    )
}

pub fn choose_aid_take(
    state: &GameState,
    player: usize,
    legal_items: &[(Item, ItemState)],
    rng: &mut Rng,
) -> Action {
    profile::choose_best(legal_items, rng, |(it, _)| {
        acquire_item_value(state, player, it)
    })
    .map_or(Action::Pass, |(i, s)| Action::Item(i, s))
}

pub fn choose_quest(
    state: &GameState,
    player: usize,
    legal_quests: &[QuestId],
    c: &AiConstants,
    rng: &mut Rng,
) -> Action {
    profile::choose_best(legal_quests, rng, |qid| quest_value(state, player, qid, c))
        .map_or_else(|| Action::Quest(legal_quests[0]), Action::Quest)
}

pub fn choose_quest_reward(
    state: &GameState,
    player: usize,
    quest: QuestId,
    buttons: &[Button],
    c: &AiConstants,
) -> Action {
    let want_vp = if state.active_dominance(player).is_some() {
        false
    } else {
        let vp_val = cards::get_value_for_vp(state, player, quest_next_vp(state, player, quest), c);
        let hand_len = state.hand(player).len() as i32;
        let card_val = if hand_len == 0 {
            15
        } else {
            5 * (5 - effective_additional_draws(state, player) - hand_len).clamp(0, 2)
        };
        vp_val > card_val
    };
    let target_btn = if want_vp {
        Button::QuestScore
    } else {
        Button::QuestDraw
    };
    let idx = buttons.iter().position(|&b| b == target_btn).unwrap_or(0);
    Action::Button(idx)
}

pub fn choose_improvise_item(
    state: &GameState,
    player: usize,
    legal_items: &[(Item, ItemState)],
    rng: &mut Rng,
) -> Action {
    profile::choose_worst(legal_items, rng, |(it, _)| {
        quest_item_value(state, player, it)
    })
    .map_or_else(
        || Action::Item(legal_items[0].0, legal_items[0].1),
        |(i, s)| Action::Item(i, s),
    )
}

pub fn choose_strike_target(
    state: &GameState,
    player: usize,
    legal_players: &[usize],
    c: &AiConstants,
    rng: &mut Rng,
) -> Action {
    profile::choose_best(legal_players, rng, |t| {
        score_strike_target(state, player, t, c)
    })
    .map_or_else(|| Action::Player(legal_players[0]), Action::Player)
}

pub fn choose_strike_piece(
    state: &GameState,
    target: usize,
    legal_pieces: &[Piece],
    rng: &mut Rng,
) -> Action {
    let faction = state.faction(target);
    profile::choose_best(legal_pieces, rng, |p| {
        profile::discard_piece_value(faction, p)
    })
    .map_or_else(|| Action::Piece(legal_pieces[0]), Action::Piece)
}

/// `ChooseCoalitionEvaluator`: Eyrie (50) > Alliance (49) > Marquise (48) > Vagabond (1).
pub fn choose_coalition_partner(
    state: &GameState,
    legal_players: &[usize],
    rng: &mut Rng,
) -> Action {
    profile::choose_best(legal_players, rng, |p| match state.faction(p) {
        Faction::Eyrie => 50,
        Faction::Alliance => 49,
        Faction::Marquise => 48,
        _ => 1,
    })
    .map_or_else(|| Action::Player(legal_players[0]), Action::Player)
}

/// `VagabondDamageWithAlliesEvaluator`: alterna danni tra oggetti e guerrieri dell'Alleato.
pub fn choose_ally_hits(state: &GameState, min: u32, max: u32, left: u8) -> Action {
    let mut ally_hits = state.turn_ally_hits();
    let mut item_hits = state.turn_item_hits();
    let mut pick_ally = 0u32;
    for _ in 0..left {
        if item_hits > ally_hits && pick_ally < max {
            pick_ally += 1;
            ally_hits += 1;
        } else {
            item_hits += 1;
        }
    }
    Action::Number(pick_ally.clamp(min, max))
}

/// `VagabondSteal`: ruba all'avversario con più carte in mano.
pub fn choose_steal_target(
    state: &GameState,
    player: usize,
    legal_players: &[usize],
    rng: &mut Rng,
) -> Action {
    profile::choose_best(legal_players, rng, |p| {
        if !state.are_enemies(player, p) {
            -1
        } else {
            state.hand(p).len() as i32
        }
    })
    .map_or_else(|| Action::Player(legal_players[0]), Action::Player)
}

/// `TinkerAbility` (Day Labor): prende dagli scarti la carta col maggior `CardValue`.
pub fn choose_day_labor(
    state: &GameState,
    player: usize,
    legal_cards: &[CardId],
    c: &AiConstants,
    rng: &mut Rng,
) -> Action {
    profile::choose_best(legal_cards, rng, |cid| {
        let own = cards::card_value(state, player, cid, c);
        let partner = state
            .vagabond_coalition(player)
            .map_or(0, |p| cards::card_value(state, p, cid, c));
        own.max(partner)
    })
    .map_or_else(|| Action::Card(legal_cards[0]), Action::Card)
}

pub fn choose_instigate_attacker(
    state: &GameState,
    player: usize,
    legal_players: &[usize],
    c: &AiConstants,
    rng: &mut Rng,
) -> Action {
    let cl = state.vagabond_pawn(player).unwrap_or(0);
    profile::choose_best(legal_players, rng, |att| {
        (0..state.num_players())
            .filter(|&def| {
                def != att
                    && (state.board()[cl].warriors[def] > 0
                        || state.board()[cl].buildings_of(def) + state.board()[cl].tokens_of(def)
                            > 0
                        || state.vagabond_pawn(def) == Some(cl))
            })
            .map(|def| {
                combat::value_for_battle(
                    state,
                    player,
                    cl,
                    att,
                    def,
                    BattleOverrides::default(),
                    c,
                    BattleEvalContext::default(),
                )
                .0
            })
            .max()
            .unwrap_or(-1000)
    })
    .map_or_else(|| Action::Player(legal_players[0]), Action::Player)
}

pub fn choose_instigate_defender(
    state: &GameState,
    player: usize,
    attacker: usize,
    legal_players: &[usize],
    c: &AiConstants,
    rng: &mut Rng,
) -> Action {
    let cl = state.vagabond_pawn(player).unwrap_or(0);
    profile::choose_best(legal_players, rng, |def| {
        combat::value_for_battle(
            state,
            player,
            cl,
            attacker,
            def,
            BattleOverrides::default(),
            c,
            BattleEvalContext::default(),
        )
        .0
    })
    .map_or_else(|| Action::Player(legal_players[0]), Action::Player)
}

/// `EnlistArbiterEvaluator`: il difensore arruola l'Arbitro se aumenta i colpi inflitti e l'Arbitro è a >= 5 VP dalla vittoria.
pub fn choose_enlist_arbiter(
    state: &GameState,
    defender: usize,
    arbiter: usize,
    legal_players: &[usize],
) -> Action {
    let Some(cl) = state.vagabond_pawn(arbiter) else {
        return Action::Pass;
    };
    if cl >= MAX_CLEARINGS || profile::points_to_win(state, arbiter) < 5 {
        return Action::Pass;
    }
    let def_w = combat::battle_piece_count(state, defender, cl);
    let swords = i32::from(state.vagabond_undamaged_swords(arbiter));
    // Se l'Arbitro aggiunge almeno una spada sotto il tetto di 3 colpi, conviene arruolarlo
    if (def_w + swords).min(3) > def_w.min(3) && legal_players.contains(&arbiter) {
        Action::Player(arbiter)
    } else {
        Action::Pass
    }
}

/// `VagabondActivatePromptEvaluator` per il Colpo Rapido del Ronin (`Step::VagabondSwiftStrike`).
#[allow(clippy::too_many_arguments)]
pub fn choose_swift_strike(
    state: &GameState,
    attacker: usize,
    defender: usize,
    clearing: usize,
    rolled: [u8; 2],
    defender_turn: bool,
    mods: BattleMods,
    legal_items: &[(Item, ItemState)],
) -> Action {
    let player = if defender_turn { defender } else { attacker };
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

    let activate = if defender_turn {
        let def_w = combat::battle_piece_count(state, defender, clearing);
        let hits = if mods.attacker_armorers {
            0
        } else {
            def_roll.min(def_w)
        } + i32::from(mods.sappers);
        let enemy_pieces = combat::battle_piece_count(state, attacker, clearing)
            + combat::asset_count(state, attacker, clearing);
        let exhausted: usize = state
            .vagabond_items(player)
            .iter()
            .filter(|&&(_, st, _)| st.exhausted)
            .map(|&(_, _, n)| usize::from(n))
            .sum();
        hits < enemy_pieces && exhausted <= usize::from(state.vagabond_refresh_budget(player)) + 2
    } else {
        let att_w = combat::battle_piece_count(state, attacker, clearing);
        let def_w = combat::battle_piece_count(state, defender, clearing);
        let def_assets = combat::asset_count(state, defender, clearing);
        let hits = if mods.defender_armorers {
            0
        } else {
            att_roll.min(att_w)
        } + i32::from(mods.brutal)
            + i32::from(def_w == 0);
        let rem_w = (def_w - hits).max(0);
        let fresh_swords = state.vagabond_ready_count(player, Item::Sword);
        let asset = rem_w == 0 && (hits - def_w) < def_assets;
        let last = rem_w == 1 && fresh_swords >= 2;
        let other_vb = state.faction(defender) == Faction::Vagabond
            && state.vp(defender) > state.vp(player)
            && (total_items(state, defender) - damaged_count(state, defender)) > hits;
        let infamy =
            state.vagabond_relationship(player, defender) == Relationship::Hostile && hits < def_w;
        let save = fresh_swords <= 2 && state.battle_defenders_in(player, clearing).len() > 1;
        (asset || last || other_vb || infamy) && !save
    };

    if activate {
        legal_items
            .first()
            .map_or(Action::Pass, |&(i, s)| Action::Item(i, s))
    } else {
        Action::Pass
    }
}
