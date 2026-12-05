//! Valutazione delle carte del mazzo base (`CardValue`, `AvoidHatedCardValue`, `GetCraftScore`).
//!
//! Valori base e modificatori per fazione estratti dai costruttori dei 42 archetipi in
//! `tuber/canis/archetypes/CardArchetypes/` e da `AIProfile` / `VagabondAIProfile`.

use root_engine::{Card, CardId, CraftEffect, Faction, GameState, Leader};

use crate::constants::AiConstants;
use crate::vagabond;

/// Valore base (`TuberAttributes.CardValue`) e modificatore per il Vagabondo
/// (`TuberAttributes.PerFactionCardValue[Vagabond]`) delle 42 carte del mazzo base.
pub fn base_card_value(card: &Card) -> (i32, i32) {
    match card.kind.as_str() {
        "bird_ambush" => (101, 0),
        "fox_ambush" | "bunny_ambush" | "mouse_ambush" => (100, 0),
        "fox_favorofthefoxes" | "bunny_favoroftherabbits" | "mouse_favorofthemice" => (100, 0),
        "bird_royalclaim" => (95, -95),
        "bunny_bakesale" | "mouse_investments" | "fox_protectionracket" => (90, -80),
        "mouse_scoutingparty" => (85, 0),
        "bird_armorers" => (80, -10),
        "bunny_commandwarren" => (80, 0),
        "bird_brutaltactics" => (75, 75),
        "fox_anvil" | "bird_armstrader" | "fox_foxfolksteel" | "mouse_sword" | "bunny_roottea"
        | "fox_roottea" | "mouse_roottea" => (70, -60),
        "bunny_cobbler" => (70, 0),
        "bird_sappers" => (65, 0),
        "bunny_avisittofriends"
        | "bird_birdybindle"
        | "bird_crossbow"
        | "mouse_crossbow"
        | "fox_gentlyusedknapsack"
        | "mouse_mouseinasack"
        | "bunny_smugglerstrail"
        | "fox_travelgear"
        | "mouse_travelgear"
        | "bird_woodlandrunners" => (60, -50),
        "bunny_betterburrowbank" | "fox_standanddeliver" => (50, 0),
        "fox_taxcollector" => (45, -45),
        "bird_dominance" | "fox_dominance" | "bunny_dominance" | "mouse_dominance" => (40, 0),
        "mouse_codebreakers" => (0, 0),
        _ => {
            // Fallback per eventuali carte non riconosciute (es. test sintetici)
            if card.ambush {
                (100, 0)
            } else if card.dominance {
                (40, 0)
            } else if let Some(c) = &card.craft {
                (50 + c.vp as i32 * 10, 0)
            } else {
                (50, 0)
            }
        }
    }
}

/// `AIProfile.GetValueForVictoryPoints(amt)`: punti convertiti in peso, con bonus +1000 se vince.
pub fn get_value_for_vp(state: &GameState, player: usize, amt: i32, c: &AiConstants) -> i32 {
    if state.active_dominance(player).is_some() {
        return 0;
    }
    let base = amt * c.victory_point_value;
    let to_win = 30i32.saturating_sub(state.vp(player) as i32);
    if amt > 0 && amt >= to_win {
        base + 1000
    } else {
        base
    }
}

/// Punti ottenuti fabbricando `card` (include Disdain for Trade delle Aquile, Law 7.2.3).
pub fn crafting_vp(state: &GameState, player: usize, card: &Card) -> i32 {
    let Some(craft) = &card.craft else {
        return 0;
    };
    let vp = craft.vp as i32;
    if vp == 0 {
        return 0;
    }
    if state.faction(player) == Faction::Eyrie && state.leader(player) != Some(Leader::Builder) {
        1
    } else {
        vp
    }
}

/// Verifica se l'oggetto di una carta oggetto è ancora nella riserva.
pub fn craftable_item_exists(state: &GameState, card: &Card) -> bool {
    match card.craft.as_ref().map(|c| c.effect) {
        Some(CraftEffect::Item(item)) => state.item_supply()[item as usize] > 0,
        _ => false,
    }
}

/// `AIProfile.CardValue(card)` (con override `VagabondAIProfile.CardValue`).
pub fn card_value(state: &GameState, player: usize, card_id: CardId, c: &AiConstants) -> i32 {
    let card = &state.card_db().cards[usize::from(card_id)];
    let (base, vb_mod) = base_card_value(card);
    if state.faction(player) != Faction::Vagabond {
        return base;
    }
    let mut val = base + vb_mod;
    // VagabondAIProfile.CardValue: bonus +100 su Dominio se ultimo posto in >= 4 giocatori
    if card.dominance
        && state.active_dominance(player).is_none()
        && state.num_players() >= 4
        && is_last_place(state, player)
    {
        val += 100;
    }
    if let Some(craft) = &card.craft {
        if let CraftEffect::Item(item) = craft.effect {
            if state.item_supply()[item as usize] > 0 {
                if state.active_dominance(player).is_none() {
                    val += get_value_for_vp(state, player, craft.vp as i32, c);
                }
                val += 10 * vagabond::acquire_item_value(state, player, item) + 10;
            }
        }
    }
    val
}

/// `AIProfile.AvoidHatedCardValue(card)`: nel gioco base coincide con `card_value`.
pub fn avoid_hated_card_value(
    state: &GameState,
    player: usize,
    card_id: CardId,
    c: &AiConstants,
) -> i32 {
    card_value(state, player, card_id, c)
}

/// `AIProfile.GetCraftScore(card)` (con override `VagabondAIProfile.GetCraftScore`).
pub fn get_craft_score(state: &GameState, player: usize, card_id: CardId, c: &AiConstants) -> f32 {
    let card = &state.card_db().cards[usize::from(card_id)];
    let printed_vp = card.craft.as_ref().map_or(0, |cr| cr.vp as i32);
    let vp = if craftable_item_exists(state, card) {
        crafting_vp(state, player, card)
    } else {
        0
    };
    let vp_score = get_value_for_vp(state, player, vp, c) as f32;
    let cv = card_value(state, player, card_id, c);
    let non_vp = (cv - printed_vp * c.victory_point_value).max(0) as f32 / 7.5;
    let mut total = vp_score + non_vp;
    // VagabondAIProfile.GetCraftScore aggiunge AcquireItemValue per l'oggetto fabbricato
    if state.faction(player) == Faction::Vagabond {
        if let Some(CraftEffect::Item(item)) = card.craft.as_ref().map(|cr| cr.effect) {
            total += vagabond::acquire_item_value(state, player, item) as f32;
        }
    }
    total
}

fn is_last_place(state: &GameState, player: usize) -> bool {
    let my_vp = state.vp(player);
    (0..state.num_players())
        .filter(|&p| p != player && state.active_dominance(p).is_none())
        .all(|p| state.vp(p) >= my_vp)
}
