//! Accessori in sola lettura su `GameState` per crate esterni (es. `root-ai`).
//! Non modifica alcuna regola né stato di gioco.

use crate::board::{BuildingKind, MAX_PLAYERS};
use crate::cards::{CardId, Item};
use crate::factions::alliance::{MARTIAL_LAW_WARRIORS, SYMPATHY, SYMPATHY_VP};
use crate::factions::eyrie::{DecreeAction, Leader, ROOSTS};
use crate::factions::marquise::{
    Placement, BUILD_COST, RECRUITER_DRAW, RECRUITER_VP, SAWMILL_VP, WORKSHOP_VP,
};
use crate::factions::vagabond::{self, Character, ItemState, QuestId, Relationship, ITEMS};
use crate::factions::Faction;
use crate::map::Suit;
use crate::state::{GameState, Step};

impl GameState {
    pub fn faction(&self, player: usize) -> Faction {
        self.players[player].faction
    }

    /// Passo attualmente in cima alla pila (quello che ha prodotto `Pending::Decision`).
    pub fn current_step(&self) -> Option<Step> {
        self.stack.last().copied()
    }

    /// Law G.8: `a` e `b` sono nemici (non se stessi e non in coalizione).
    pub fn are_enemies(&self, a: usize, b: usize) -> bool {
        self.is_enemy(a, b)
    }

    pub fn free_slots_in(&self, clearing: usize) -> usize {
        self.free_slots(clearing)
    }

    pub fn can_place_in(&self, player: usize, clearing: usize) -> bool {
        self.can_place(player, clearing)
    }

    pub fn craftable_cards(&self, player: usize) -> Vec<CardId> {
        self.craftable(player)
    }

    pub fn has_crafted_card(&self, player: usize, kind: &str) -> bool {
        self.crafted_card(player, kind).is_some()
    }

    pub fn spare_crafters_of_suit(&self, player: usize, suit: Suit) -> u32 {
        self.spare_of_suit(player, suit)
    }

    pub fn can_pay_craft_cost(&self, player: usize, cost: &[Suit]) -> bool {
        self.can_pay(player, cost)
    }

    pub fn battle_clearings_for(&self, attacker: usize) -> Vec<usize> {
        self.battle_clearings(attacker)
    }

    pub fn battle_defenders_in(&self, attacker: usize, clearing: usize) -> Vec<usize> {
        self.battle_defenders(attacker, clearing)
    }

    pub fn move_destinations_from(&self, player: usize, from: usize) -> Vec<usize> {
        self.move_destinations(player, from)
    }

    pub fn move_origins_for(&self, player: usize) -> Vec<usize> {
        self.move_origins(player)
    }

    pub fn may_move_between_clearings(&self, player: usize, from: usize, to: usize) -> bool {
        self.may_move_between(player, from, to)
    }

    pub fn buildings_count(&self, player: usize, kind: BuildingKind) -> usize {
        self.buildings_on_map(player, kind)
    }

    pub fn marquise_keep_clearing(&self, player: usize) -> Option<usize> {
        self.keep_clearing(player)
    }

    pub fn marquise_wood_in(&self, player: usize, clearing: usize) -> u8 {
        self.wood_in(player, clearing)
    }

    pub fn marquise_ruled_component(&self, player: usize, start: usize) -> Vec<usize> {
        self.ruled_component(player, start)
    }

    pub fn marquise_wood_supply(&self, player: usize) -> usize {
        self.supply(player, Placement::Wood)
    }

    pub fn marquise_warrior_supply(&self, player: usize) -> usize {
        self.supply(player, Placement::Warrior)
    }

    pub fn marquise_build_cost(&self, player: usize, kind: BuildingKind) -> Option<u8> {
        let on_map = self.buildings_on_map(player, kind);
        BUILD_COST.get(on_map).copied()
    }

    pub fn marquise_build_vp(&self, player: usize, kind: BuildingKind) -> Option<u32> {
        let on_map = self.buildings_on_map(player, kind);
        let table = match kind {
            BuildingKind::Sawmill => &SAWMILL_VP,
            BuildingKind::Workshop => &WORKSHOP_VP,
            BuildingKind::Recruiter => &RECRUITER_VP,
            _ => return None,
        };
        table.get(on_map).map(|&v| u32::from(v))
    }

    pub fn marquise_build_draw_rate(&self, player: usize, kind: BuildingKind) -> u8 {
        if kind != BuildingKind::Recruiter {
            return 0;
        }
        let on_map = self.buildings_on_map(player, kind);
        RECRUITER_DRAW.get(on_map).copied().unwrap_or(0)
    }

    pub fn marquise_build_clearings_for(&self, player: usize) -> Vec<usize> {
        self.build_clearings(player)
    }

    pub fn marquise_buildable_kinds_in(&self, player: usize, clearing: usize) -> Vec<BuildingKind> {
        self.buildable_kinds(player, clearing)
    }

    pub fn marquise_draw_count(&self, player: usize) -> usize {
        let recruiters = self.buildings_on_map(player, BuildingKind::Recruiter);
        1 + usize::from(RECRUITER_DRAW.iter().take(recruiters).sum::<u8>())
    }

    pub fn eyrie_warrior_supply_for(&self, player: usize) -> usize {
        self.eyrie_warrior_supply(player)
    }

    pub fn eyrie_roost_supply_for(&self, player: usize) -> usize {
        ROOSTS.saturating_sub(self.roosts_on_map(player))
    }

    pub fn eyrie_roost_vp_for(&self, player: usize) -> u32 {
        self.roost_vp(player)
    }

    pub fn eyrie_draw_count(&self, player: usize) -> usize {
        usize::from(self.eyrie_evening_draw(player))
    }

    pub fn eyrie_available_leaders(&self, player: usize) -> &[Leader] {
        self.players[player]
            .state
            .eyrie()
            .map_or(&[], |e| &e.available)
    }

    pub fn eyrie_decree_card_suit(&self, card: crate::factions::eyrie::DecreeCard) -> Suit {
        self.decree_card_suit(card)
    }

    pub fn eyrie_decree_targets_for(
        &self,
        player: usize,
        action: DecreeAction,
        suit: Suit,
    ) -> Vec<usize> {
        self.decree_targets(player, action, suit)
    }

    pub fn alliance_bases_count(&self, player: usize) -> usize {
        self.bases_on_map(player)
    }

    pub fn alliance_sympathy_count(&self, player: usize) -> usize {
        self.sympathy_on_map(player)
    }

    pub fn alliance_sympathy_cost(&self, player: usize, clearing: usize) -> u8 {
        self.spread_cost(player, clearing)
    }

    pub fn alliance_next_sympathy_vp(&self, player: usize) -> u32 {
        let on_map = self.sympathy_on_map(player);
        if on_map < SYMPATHY {
            SYMPATHY_VP[on_map]
        } else {
            0
        }
    }

    pub fn alliance_warrior_supply_for(&self, player: usize) -> usize {
        self.alliance_warrior_supply(player)
    }

    pub fn alliance_has_unbuilt_base(&self, player: usize, suit: Suit) -> bool {
        if suit == Suit::Bird {
            return false;
        }
        let base = BuildingKind::Base(suit);
        !self
            .board
            .iter()
            .flat_map(|c| &c.buildings)
            .any(|b| b.owner == player && b.kind == base)
    }

    pub fn alliance_martial_law(&self, player: usize, clearing: usize) -> bool {
        (0..MAX_PLAYERS)
            .any(|p| p != player && self.board[clearing].warriors[p] >= MARTIAL_LAW_WARRIORS)
    }

    pub fn alliance_is_sympathetic(&self, player: usize, clearing: usize) -> bool {
        self.sympathetic(player, clearing)
    }

    pub fn alliance_spread_clearings(&self, player: usize) -> Vec<usize> {
        self.spread_options(player)
    }

    pub fn alliance_draw_count(&self, player: usize) -> usize {
        usize::from(self.alliance_evening_draw(player))
    }

    pub fn vagabond_character(&self, player: usize) -> Option<Character> {
        self.players[player]
            .state
            .vagabond()
            .and_then(|v| v.character)
    }

    pub fn vagabond_pawn(&self, player: usize) -> Option<usize> {
        self.players[player].state.vagabond().and_then(|v| v.pawn)
    }

    pub fn vagabond_relationship(&self, player: usize, other: usize) -> Relationship {
        self.players[player]
            .state
            .vagabond()
            .map_or(Relationship::Track(0), |v| v.relationships[other])
    }

    pub fn vagabond_coalition(&self, player: usize) -> Option<usize> {
        self.players[player]
            .state
            .vagabond()
            .and_then(|v| v.coalition)
    }

    pub fn vagabond_items(&self, player: usize) -> Vec<(Item, ItemState, u8)> {
        let Some(v) = self.players[player].state.vagabond() else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for &item in &ITEMS {
            for &st in &ItemState::STATES {
                let n = v.item_count(item, st);
                if n > 0 {
                    out.push((item, st, n));
                }
            }
        }
        out
    }

    pub fn vagabond_ready_count(&self, player: usize, item: Item) -> u8 {
        self.players[player]
            .state
            .vagabond()
            .map_or(0, |v| v.ready(item))
    }

    pub fn vagabond_on_track(&self, player: usize, item: Item) -> u8 {
        self.players[player]
            .state
            .vagabond()
            .map_or(0, |v| v.on_track(item))
    }

    pub fn vagabond_undamaged_swords(&self, player: usize) -> u8 {
        self.players[player]
            .state
            .vagabond()
            .map_or(0, |v| v.undamaged_swords())
    }

    pub fn vagabond_item_limit(&self, player: usize) -> usize {
        self.players[player]
            .state
            .vagabond()
            .map_or(0, |v| v.item_limit())
    }

    pub fn vagabond_carried_count(&self, player: usize) -> usize {
        self.players[player].state.vagabond().map_or(0, |v| {
            v.carried_slots()
                .iter()
                .map(|&(_, _, n)| usize::from(n))
                .sum()
        })
    }

    pub fn vagabond_refresh_budget(&self, player: usize) -> u8 {
        self.players[player]
            .state
            .vagabond()
            .map_or(0, |v| v.refresh_budget())
    }

    pub fn vagabond_completed_quests(&self, player: usize) -> &[QuestId] {
        self.players[player]
            .state
            .vagabond()
            .map_or(&[], |v| &v.completed)
    }

    pub fn vagabond_move_destinations(&self, player: usize) -> Vec<usize> {
        self.vagabond_moves(player)
    }

    pub fn vagabond_slip_destinations(&self, player: usize) -> Vec<usize> {
        self.slip_options(player)
    }

    pub fn vagabond_aid_targets(&self, player: usize) -> Vec<usize> {
        let Some(c) = self.vagabond_pawn(player) else {
            return Vec::new();
        };
        if c >= crate::board::MAX_CLEARINGS {
            return Vec::new();
        }
        self.factions_here(player)
    }

    pub fn vagabond_draw_count(&self, player: usize) -> usize {
        1 + usize::from(self.vagabond_on_track(player, Item::Goldstack))
    }

    pub fn vagabond_completable_quests(&self, player: usize) -> Vec<QuestId> {
        self.completable_quests(player)
    }

    pub fn vagabond_quest_shortfall(&self, player: usize, quest: QuestId) -> (usize, Vec<Item>) {
        self.quest_shortfall(player, quest)
    }

    pub fn vagabond_boots_to_enter(&self, player: usize, clearing: usize) -> u8 {
        self.boots_to_enter(player, clearing)
    }

    pub fn open_quests(&self) -> &[QuestId] {
        &self.quests
    }

    pub fn quest_info(id: QuestId) -> (Suit, [Item; 2]) {
        let q = &vagabond::quests()[usize::from(id)];
        (q.suit, q.items)
    }

    pub fn turn_actions(&self) -> u8 {
        self.turn_state.actions
    }

    pub fn turn_acted(&self) -> bool {
        self.turn_state.acted
    }

    pub fn turn_recruited(&self) -> bool {
        self.turn_state.recruited
    }

    pub fn turn_aided(&self, target: usize) -> u8 {
        self.turn_state.aided[target]
    }

    pub fn turn_ally_hits(&self) -> u8 {
        self.turn_state.ally_hits
    }

    pub fn turn_item_hits(&self) -> u8 {
        self.turn_state.item_hits
    }

    pub fn turn_battle_ally(&self) -> Option<usize> {
        self.turn_state.battle_ally
    }

    pub fn turn_improvised(&self) -> bool {
        self.turn_state.improvised
    }

    pub fn turn_instigator(&self) -> Option<usize> {
        self.turn_state.instigator
    }
}
