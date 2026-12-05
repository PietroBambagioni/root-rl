//! Costanti e livelli di difficoltà dell'IA `tuber-canis`.
//!
//! Valori estratti dal dump ISIL di `AIConstantsRef` (Hard), `AINormalConstantsRef` (Medium)
//! e `AINoviceConstantsRef` (Easy) per le regole comuni e le 4 fazioni base.

/// Livello di difficoltà dell'IA (`aiLevel` 0 = Easy, 1 = Medium, 2 = Hard).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AiDifficulty {
    /// Profilo Novice (`AINoviceConstantsRef`, `aiLevel = 0`).
    Easy,
    /// Profilo Normal (`AINormalConstantsRef`, `aiLevel = 1`).
    Medium,
    /// Profilo Hard (`AIHardConstantsRef` / default `AIConstantsRef`, `aiLevel = 2`).
    Hard,
}

impl AiDifficulty {
    /// Converte una stringa (`"easy"`, `"medium"`, `"hard"` o `"novice"`, `"normal"`) in difficoltà.
    pub fn parse(name: &str) -> Option<Self> {
        match name.to_ascii_lowercase().as_str() {
            "easy" | "novice" | "0" => Some(Self::Easy),
            "medium" | "normal" | "1" => Some(Self::Medium),
            "hard" | "2" => Some(Self::Hard),
            _ => None,
        }
    }

    pub fn constants(self) -> &'static AiConstants {
        match self {
            Self::Easy => &EASY_CONSTANTS,
            Self::Medium => &MEDIUM_CONSTANTS,
            Self::Hard => &HARD_CONSTANTS,
        }
    }
}

/// Tabella completa delle costanti `AIConstantsRef` per regole comuni e 4 fazioni base.
#[derive(Clone, Copy, Debug)]
pub struct AiConstants {
    // --- Comuni (`AIProfile`, `BattleEvaluation`, `AntiLeaderUtils`) ---
    pub victory_point_value: i32,
    pub random_decision_chance: f32,
    pub enemy_token_scalar: i32,
    pub combat_warrior_difference_factor: f32,
    pub combat_intervention_factor: f32,
    pub base_outrage_penalty: i32,
    pub revolt_token_removal_scalar: i32,
    pub adjacent_enemy_warriors_clearing_value: f32,
    pub player_token_clearing_value: i32,
    pub enemy_warriors_clearing_value: i32,
    pub adjacent_warriors_battle_score: f32,
    pub move_to_valuable_location_buff: i32,
    pub intervene_with_turns_to_win: f32,
    pub min_value_for_intervention: f32,
    pub vulnerable_asset_threshold: f32,
    pub undefended_piece_value: i32,
    pub rule_pass_clearing_value: f32,
    pub rule_coast_clearing_value: f32,
    pub activated_daylight_threshold: i32,
    pub low_card_value_threshold: i32,
    pub early_game_stage_threshold: i32,
    pub middle_game_stage_threshold: i32,
    pub climax_threshold: i32,

    // --- Marchesa (`MarquiseDeCatAIProfile`) ---
    pub marquise_attack_threshold: i32,
    pub marquise_battle_rank_threshold: i32,
    pub marquise_battle_weight_attack: i32,
    pub marquise_defense_threshold: i32,
    pub marquise_defend_weight: i32,
    pub marquise_build_weight: i32,
    pub marquise_overwork_weight: i32,
    pub marquise_have_recruited: i32,
    pub marquise_have_marched: i32,
    pub marquise_expansion_pressure_coefficient: f32,
    pub marquise_move_destination_battle_value_mod: f32,

    // --- Aquile (`EyrieDynastiesAIProfile`) ---
    pub eyrie_invisibly_random_decision_chance: f32,
    pub eyrie_visibly_random_decision_chance: f32,
    pub eyrie_leader_despot_chance: f32,
    pub eyrie_rule_for_build_decree: f32,
    pub eyrie_defenders_for_roost_protection: i32,
    pub eyrie_decree_empty_move_bonus: i32,
    pub eyrie_decree_empty_build_bird_bonus: i32,
    pub eyrie_decree_empty_battle_bird_bonus: i32,
    pub eyrie_decree_non_bird_recruit_bonus: i32,
    pub eyrie_decree_non_bird_move_bonus: i32,
    pub eyrie_decree_low_roost_supply_threshold: usize,
    pub eyrie_decree_low_roost_supply_build_penalty: i32,
    pub eyrie_decree_high_roost_supply_threshold: usize,
    pub eyrie_decree_high_roost_supply_build_bonus: i32,
    pub eyrie_decree_will_win_avoid_battle_penalty: i32,
    pub eyrie_decree_recruit_for_move_bonus: i32,
    pub eyrie_decree_move_for_recruit_bonus: i32,
    pub eyrie_decree_value_threshold: i32,
    pub eyrie_move_origin_protected_bonus: i32,
    pub eyrie_move_origin_buildable_penalty: i32,
    pub eyrie_move_destination_avoid_sympathy: i32,
    pub eyrie_move_destination_avoid_harmful_sympathy: i32,
    pub eyrie_move_destination_avoid_backtracking: i32,
    pub eyrie_move_destination_buildable: i32,
    pub eyrie_move_destination_avoid_move_turmoil: i32,
    pub eyrie_move_destination_avoid_battle_turmoil: i32,
    pub eyrie_move_destination_avoid_build_turmoil: i32,
    pub eyrie_move_destination_new_craft: i32,
    pub eyrie_move_destination_battle_value_mod: f32,
    pub eyrie_battle_dangerous_penalty: f64,

    // --- Alleanza dei Boschi (`WoodlandAllianceAIProfile`) ---
    pub activated_birdsong_threshold: i32,
    pub woodland_revolt_threshold: i32,
    pub woodland_revolt_piece_removed_threshold: i32,
    pub woodland_battle_threshold: i32,
    pub woodland_move_to_threshold: i32,
    pub woodland_base_min_defenders: i32,
    pub woodland_attack_threshold: i32,
    pub woodland_get_a_move_on_threshold: i32,

    // --- Vagabondo (`VagabondAIProfile`) ---
    pub vagabond_move_closer_to_ruin: i32,
    pub vagabond_move_to_steal: i32,
    pub vagabond_move_to_steal_from_leader_bonus: i32,
    pub vagabond_move_closer_to_quest: i32,
    pub vagabond_explore: i32,
    pub vagabond_strike_hostile_buff: i32,
    pub vagabond_strike_valuable_location_buff: i32,
    pub vagabond_strike_removes_token: i32,
}

/// Costanti `AIHardConstantsRef` (default di `AIConstantsRef`).
pub const HARD_CONSTANTS: AiConstants = AiConstants {
    victory_point_value: 10,
    random_decision_chance: 0.0,
    enemy_token_scalar: 10,
    combat_warrior_difference_factor: 0.1,
    combat_intervention_factor: 0.075,
    base_outrage_penalty: 5,
    revolt_token_removal_scalar: 5,
    adjacent_enemy_warriors_clearing_value: 0.5,
    player_token_clearing_value: 4,
    enemy_warriors_clearing_value: 2,
    adjacent_warriors_battle_score: 0.5,
    move_to_valuable_location_buff: 20,
    intervene_with_turns_to_win: 3.5,
    min_value_for_intervention: 1.0,
    vulnerable_asset_threshold: 8.0,
    undefended_piece_value: 10,
    rule_pass_clearing_value: 6.0,
    rule_coast_clearing_value: 6.0,
    activated_daylight_threshold: 1,
    low_card_value_threshold: 65,
    early_game_stage_threshold: 8,
    middle_game_stage_threshold: 18,
    climax_threshold: 25,

    marquise_attack_threshold: 35,
    marquise_battle_rank_threshold: 8,
    marquise_battle_weight_attack: 15,
    marquise_defense_threshold: 10,
    marquise_defend_weight: 15,
    marquise_build_weight: 30,
    marquise_overwork_weight: 15,
    marquise_have_recruited: 5,
    marquise_have_marched: 1,
    marquise_expansion_pressure_coefficient: 15.0,
    marquise_move_destination_battle_value_mod: 0.5,

    eyrie_invisibly_random_decision_chance: 0.0,
    eyrie_visibly_random_decision_chance: 0.0,
    eyrie_leader_despot_chance: 0.75,
    eyrie_rule_for_build_decree: 20.0,
    eyrie_defenders_for_roost_protection: 1,
    eyrie_decree_empty_move_bonus: 5,
    eyrie_decree_empty_build_bird_bonus: 4,
    eyrie_decree_empty_battle_bird_bonus: 3,
    eyrie_decree_non_bird_recruit_bonus: 1,
    eyrie_decree_non_bird_move_bonus: 1,
    eyrie_decree_low_roost_supply_threshold: 4,
    eyrie_decree_low_roost_supply_build_penalty: -2,
    eyrie_decree_high_roost_supply_threshold: 5,
    eyrie_decree_high_roost_supply_build_bonus: 2,
    eyrie_decree_will_win_avoid_battle_penalty: -5,
    eyrie_decree_recruit_for_move_bonus: 1,
    eyrie_decree_move_for_recruit_bonus: 1,
    eyrie_decree_value_threshold: 2,
    eyrie_move_origin_protected_bonus: 1,
    eyrie_move_origin_buildable_penalty: -4,
    eyrie_move_destination_avoid_sympathy: -1,
    eyrie_move_destination_avoid_harmful_sympathy: -2,
    eyrie_move_destination_avoid_backtracking: -4,
    eyrie_move_destination_buildable: 2,
    eyrie_move_destination_avoid_move_turmoil: 5,
    eyrie_move_destination_avoid_battle_turmoil: 5,
    eyrie_move_destination_avoid_build_turmoil: 5,
    eyrie_move_destination_new_craft: 3,
    eyrie_move_destination_battle_value_mod: 0.25,
    eyrie_battle_dangerous_penalty: -1.0,

    activated_birdsong_threshold: 3,
    woodland_revolt_threshold: 0,
    woodland_revolt_piece_removed_threshold: 0,
    woodland_battle_threshold: 7,
    woodland_move_to_threshold: 0,
    woodland_base_min_defenders: 2,
    woodland_attack_threshold: 10,
    woodland_get_a_move_on_threshold: 10,

    vagabond_move_closer_to_ruin: 10,
    vagabond_move_to_steal: 25,
    vagabond_move_to_steal_from_leader_bonus: 5,
    vagabond_move_closer_to_quest: 9,
    vagabond_explore: 50,
    vagabond_strike_hostile_buff: 25,
    vagabond_strike_valuable_location_buff: 10,
    vagabond_strike_removes_token: 75,
};

/// Costanti `AINormalConstantsRef` (Medium).
pub const MEDIUM_CONSTANTS: AiConstants = AiConstants {
    random_decision_chance: 0.05,
    enemy_token_scalar: 3,
    combat_warrior_difference_factor: 0.3333,
    combat_intervention_factor: 0.05,
    base_outrage_penalty: 2,
    revolt_token_removal_scalar: 7,
    adjacent_enemy_warriors_clearing_value: 0.2,
    player_token_clearing_value: 2,
    enemy_warriors_clearing_value: 1,
    adjacent_warriors_battle_score: 0.4,
    intervene_with_turns_to_win: 2.0,
    min_value_for_intervention: 2.0,
    vulnerable_asset_threshold: 10.0,
    rule_pass_clearing_value: 3.0,
    rule_coast_clearing_value: 3.0,
    activated_daylight_threshold: 2,

    marquise_attack_threshold: 30,
    marquise_battle_rank_threshold: 5,
    marquise_defense_threshold: 15,
    marquise_defend_weight: 13,
    marquise_build_weight: 20,
    marquise_overwork_weight: 10,
    marquise_have_recruited: 4,
    marquise_expansion_pressure_coefficient: 7.5,

    eyrie_invisibly_random_decision_chance: 0.08,
    eyrie_visibly_random_decision_chance: 0.03,

    activated_birdsong_threshold: 4,
    woodland_revolt_threshold: 1,
    woodland_revolt_piece_removed_threshold: 2,
    woodland_battle_threshold: 6,
    woodland_move_to_threshold: 1,
    woodland_base_min_defenders: 1,
    woodland_attack_threshold: 12,
    woodland_get_a_move_on_threshold: 12,

    vagabond_move_closer_to_ruin: 16,
    vagabond_move_closer_to_quest: 15,
    vagabond_explore: 40,
    vagabond_strike_hostile_buff: 20,
    vagabond_strike_valuable_location_buff: 15,
    vagabond_strike_removes_token: 50,

    ..HARD_CONSTANTS
};

/// Costanti `AINoviceConstantsRef` (Easy).
pub const EASY_CONSTANTS: AiConstants = AiConstants {
    random_decision_chance: 0.10,
    enemy_token_scalar: 1,
    combat_warrior_difference_factor: 0.6666,
    combat_intervention_factor: 0.0,
    base_outrage_penalty: 1,
    revolt_token_removal_scalar: 10,
    adjacent_enemy_warriors_clearing_value: 0.0,
    adjacent_warriors_battle_score: 0.3,
    intervene_with_turns_to_win: 0.0,
    min_value_for_intervention: 5.0,
    vulnerable_asset_threshold: 12.0,
    activated_daylight_threshold: 3,

    marquise_attack_threshold: 25,
    marquise_battle_rank_threshold: 0,
    marquise_defense_threshold: 20,
    marquise_defend_weight: 11,
    marquise_build_weight: 20,
    marquise_overwork_weight: 5,
    marquise_have_recruited: 2,
    marquise_have_marched: 0,

    eyrie_invisibly_random_decision_chance: 0.30,
    eyrie_visibly_random_decision_chance: 0.10,

    activated_birdsong_threshold: 5,
    woodland_revolt_threshold: 2,
    woodland_revolt_piece_removed_threshold: 4,
    woodland_battle_threshold: 4,
    woodland_move_to_threshold: 2,
    woodland_base_min_defenders: 1,
    woodland_attack_threshold: 14,
    woodland_get_a_move_on_threshold: 14,

    vagabond_move_closer_to_ruin: 20,
    vagabond_move_closer_to_quest: 20,
    vagabond_explore: 30,
    vagabond_strike_hostile_buff: 15,
    vagabond_strike_valuable_location_buff: 20,
    vagabond_strike_removes_token: 25,

    ..HARD_CONSTANTS
};
