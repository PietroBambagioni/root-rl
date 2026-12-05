//! Profilo IA delle Dinastie dell'Eyrie (`EyrieDynastiesAIProfile` + valutatori).

use root_engine::{
    Action, BuildingKind, Button, CardId, DecreeAction, Faction, GameState, Leader, Rng, Suit,
    DECREE_COLUMNS,
};

use crate::cards;
use crate::combat::{self, BattleEvalContext, BattleOverrides};
use crate::constants::AiConstants;
use crate::profile::{self, round_ties_even, GameStage};
use crate::shared;

/// Stato per-turno delle Aquile (`TurmoilPredicted` e origini mosse in questo turno).
#[derive(Clone, Debug, Default)]
pub struct EyrieAiState {
    pub last_turn: u32,
    pub turmoil_predicted: bool,
    pub move_sources_this_turn: Vec<usize>,
    /// Colonna scelta insieme alla carta nel passo `DecreeAdd`, da riutilizzare in `DecreeAddColumn`.
    pub planned_decree_column: Option<(CardId, DecreeAction)>,
}

impl EyrieAiState {
    pub fn sync_turn(&mut self, turn: u32) {
        if self.last_turn != turn {
            self.last_turn = turn;
            self.turmoil_predicted = false;
            self.move_sources_this_turn.clear();
            self.planned_decree_column = None;
        }
    }

    pub fn battle_ctx(&self) -> BattleEvalContext {
        BattleEvalContext {
            marquise_plan_attack: None,
            eyrie_turmoil_predicted: self.turmoil_predicted,
        }
    }
}

// --- Setup & Leader ---

/// `EyrieStartingClearingEvaluator`: `10 * matching_cards + 5 * has_matching_ambush - adj_enemy_warriors`.
pub fn choose_starting_corner(
    state: &GameState,
    player: usize,
    legal_clearings: &[usize],
    rng: &mut Rng,
) -> Action {
    profile::choose_best(legal_clearings, rng, |cl| {
        let suit = state.map().clearings[cl].suit;
        let matching = state
            .hand(player)
            .iter()
            .filter(|&&cid| Some(state.card_db().cards[usize::from(cid)].suit) == suit)
            .count() as i32;
        let has_ambush = state.hand(player).iter().any(|&cid| {
            let card = &state.card_db().cards[usize::from(cid)];
            card.ambush && Some(card.suit) == suit
        });
        let adj_enemy = profile::all_adjacent_enemy_warriors(state, player, cl);
        10 * matching + if has_ambush { 5 } else { 0 } - adj_enemy
    })
    .map_or_else(|| Action::Clearing(legal_clearings[0]), Action::Clearing)
}

fn leader_viziers(leader: Leader) -> [DecreeAction; 2] {
    match leader {
        Leader::Builder => [DecreeAction::Recruit, DecreeAction::Move],
        Leader::Charismatic => [DecreeAction::Recruit, DecreeAction::Battle],
        Leader::Commander => [DecreeAction::Move, DecreeAction::Battle],
        Leader::Despot => [DecreeAction::Move, DecreeAction::Build],
    }
}

/// `EyrieSetupLeaderEvaluator` (usato sia al setup sia dopo un Tumulto).
pub fn choose_leader(
    state: &GameState,
    player: usize,
    legal_leaders: &[Leader],
    c: &AiConstants,
    rng: &mut Rng,
) -> Action {
    // Nel setup il turno è 1 e tutti e 4 i leader sono disponibili
    let is_setup = state.turn() == 1 && legal_leaders.len() == 4 && state.leader(player).is_none();
    let forced = if is_setup {
        let has_marquise = (0..state.num_players()).any(|p| state.faction(p) == Faction::Marquise);
        let starting_suit = (0..state.board().len())
            .find(|&cl| {
                state.board()[cl]
                    .buildings
                    .iter()
                    .any(|b| b.owner == player && b.kind == BuildingKind::Roost)
            })
            .and_then(|cl| state.map().clearings[cl].suit);
        let has_bird_or_match = state.hand(player).iter().any(|&cid| {
            let s = state.card_db().cards[usize::from(cid)].suit;
            s == Suit::Bird || Some(s) == starting_suit
        });
        if has_marquise && has_bird_or_match {
            if profile::next_f64(rng) <= 0.5 {
                Some(Leader::Charismatic)
            } else {
                Some(Leader::Despot)
            }
        } else {
            Some(Leader::Despot)
        }
    } else {
        None
    };

    let force_despot = profile::next_f64(rng) < f64::from(c.eyrie_leader_despot_chance);
    profile::choose_best(legal_leaders, rng, |leader| {
        if forced == Some(leader) {
            100
        } else {
            value_of_leader(state, player, leader, force_despot)
        }
    })
    .map_or_else(|| Action::Leader(legal_leaders[0]), Action::Leader)
}

fn value_of_leader(state: &GameState, player: usize, leader: Leader, force_despot: bool) -> i32 {
    let mut score = 0i32;
    for col in leader_viziers(leader) {
        match col {
            DecreeAction::Recruit => {
                let needed = if leader == Leader::Charismatic { 2 } else { 1 };
                let supply = state.eyrie_warrior_supply_for(player);
                if supply < needed {
                    score -= 100;
                } else {
                    score += (supply / 2) as i32;
                }
            }
            DecreeAction::Move => {
                let can_move_with_hand = state.hand(player).iter().any(|&cid| {
                    let s = state.card_db().cards[usize::from(cid)].suit;
                    can_satisfy_move(state, player, Some(s))
                });
                if can_move_with_hand {
                    score -= 10;
                }
            }
            DecreeAction::Battle => {
                let mut reachable = vec![false; state.board().len()];
                for cl in 0..state.board().len() {
                    if state.board()[cl].warriors[player] > 0 {
                        reachable[cl] = true;
                        for dest in state.move_destinations_from(player, cl) {
                            reachable[dest] = true;
                        }
                    }
                }
                let battle_nodes = (0..state.board().len())
                    .filter(|&cl| {
                        reachable[cl] && !state.battle_defenders_in(player, cl).is_empty()
                    })
                    .count() as i32;
                if battle_nodes == 0 {
                    score -= 100;
                } else {
                    score += battle_nodes;
                }
            }
            DecreeAction::Build => {
                if state.eyrie_roost_supply_for(player) == 0 {
                    score -= 100;
                } else {
                    score += possible_build_nodes(state, player).len() as i32;
                }
            }
        }
    }
    if leader == Leader::Despot && force_despot {
        score += 100;
    }
    score
}

// --- Controlli soddisfazione Decreto e previsione Tumulto ---

fn suit_idx(s: Suit) -> usize {
    match s {
        Suit::Fox => 0,
        Suit::Rabbit => 1,
        Suit::Mouse => 2,
        Suit::Bird => 3,
    }
}

/// `EnumExtensions.NumSatisfiedBy`: quanti slot di `costs` sono soddisfatti da `supplied`.
pub fn num_satisfied_by(costs: [usize; 4], supplied: &[Suit]) -> usize {
    let mut rem = costs;
    let mut wild_supplied = 0usize;
    for &s in supplied {
        if s == Suit::Bird {
            wild_supplied += 1;
            continue;
        }
        let i = suit_idx(s);
        if rem[i] > 0 {
            rem[i] -= 1;
        } else if rem[3] > 0 {
            rem[3] -= 1;
        }
    }
    let total: usize = costs.iter().sum();
    let left: usize = rem.iter().sum();
    total.min(total - left + wild_supplied)
}

fn decree_suit_counts(
    state: &GameState,
    player: usize,
    col: DecreeAction,
    extra: Option<Suit>,
) -> [usize; 4] {
    let mut counts = [0usize; 4];
    for &dc in &state.decree(player)[col as usize] {
        counts[suit_idx(state.eyrie_decree_card_suit(dc))] += 1;
    }
    if let Some(s) = extra {
        counts[suit_idx(s)] += 1;
    }
    counts
}

pub fn possible_build_nodes(state: &GameState, player: usize) -> Vec<usize> {
    (0..state.board().len())
        .filter(|&cl| {
            state.ruler(cl) == Some(player)
                && state.free_slots_in(cl) > 0
                && state.can_place_in(player, cl)
                && !state.board()[cl]
                    .buildings
                    .iter()
                    .any(|b| b.owner == player && b.kind == BuildingKind::Roost)
        })
        .collect()
}

pub fn can_satisfy_recruit(state: &GameState, player: usize, extra: Option<Suit>) -> bool {
    let total_cards =
        state.decree(player)[DecreeAction::Recruit as usize].len() + usize::from(extra.is_some());
    let per = if state.leader(player) == Some(Leader::Charismatic) {
        2
    } else {
        1
    };
    if total_cards * per > state.eyrie_warrior_supply_for(player) {
        return false;
    }
    let roost_suits: Vec<Suit> = (0..state.board().len())
        .filter(|&cl| {
            state.board()[cl]
                .buildings
                .iter()
                .any(|b| b.owner == player && b.kind == BuildingKind::Roost)
        })
        .filter_map(|cl| state.map().clearings[cl].suit)
        .collect();
    let req = decree_suit_counts(state, player, DecreeAction::Recruit, extra);
    for (idx, suit) in [Suit::Fox, Suit::Rabbit, Suit::Mouse, Suit::Bird]
        .into_iter()
        .enumerate()
    {
        if req[idx] > 0
            && !roost_suits
                .iter()
                .any(|&rs| profile::suit_matches(suit, Some(rs)))
        {
            return false;
        }
    }
    true
}

pub fn can_satisfy_move(state: &GameState, player: usize, extra: Option<Suit>) -> bool {
    let costs = decree_suit_counts(state, player, DecreeAction::Move, extra);
    let mut supplied = Vec::new();
    for cl in 0..state.board().len() {
        let w = usize::from(state.board()[cl].warriors[player]);
        if w > 0 && !state.move_destinations_from(player, cl).is_empty() {
            if let Some(s) = state.map().clearings[cl].suit {
                supplied.extend(std::iter::repeat_n(s, w));
            }
        }
    }
    num_satisfied_by(costs, &supplied) >= costs.iter().sum::<usize>()
}

pub fn can_satisfy_battle(state: &GameState, player: usize, extra: Option<Suit>) -> bool {
    let costs = decree_suit_counts(state, player, DecreeAction::Battle, extra);
    let mut supplied = Vec::new();
    for cl in state.battle_clearings_for(player) {
        if let Some(s) = state.map().clearings[cl].suit {
            let targets = state.battle_defenders_in(player, cl).len();
            supplied.extend(std::iter::repeat_n(s, targets));
        }
    }
    num_satisfied_by(costs, &supplied) >= costs.iter().sum::<usize>()
}

pub fn can_satisfy_build(state: &GameState, player: usize, extra: Option<Suit>) -> bool {
    let total_cards =
        state.decree(player)[DecreeAction::Build as usize].len() + usize::from(extra.is_some());
    if total_cards > state.eyrie_roost_supply_for(player) {
        return false;
    }
    let costs = decree_suit_counts(state, player, DecreeAction::Build, extra);
    let supplied: Vec<Suit> = possible_build_nodes(state, player)
        .into_iter()
        .filter_map(|cl| state.map().clearings[cl].suit)
        .collect();
    num_satisfied_by(costs, &supplied) >= costs.iter().sum::<usize>()
}

pub fn expect_to_turmoil_this_turn(state: &GameState, player: usize) -> bool {
    !(can_satisfy_recruit(state, player, None)
        && can_satisfy_move(state, player, None)
        && can_satisfy_battle(state, player, None)
        && can_satisfy_build(state, player, None))
}

pub fn expect_to_win_eot(state: &GameState, player: usize, turmoil_predicted: bool) -> bool {
    if state.active_dominance(player).is_some() {
        return false;
    }
    let roost_vp = state.eyrie_roost_vp_for(player) as i32;
    let delta = if turmoil_predicted {
        let bird_cards = state
            .decree(player)
            .iter()
            .flatten()
            .filter(|&&dc| state.eyrie_decree_card_suit(dc) == Suit::Bird)
            .count() as i32;
        roost_vp - bird_cards
    } else {
        roost_vp
    };
    state.vp(player) as i32 + delta >= 30
}

// --- Alba: aggiunta al Decreto (`EyrieDecreeEvaluator`) ---

pub fn choose_decree_add(
    state: &GameState,
    player: usize,
    first: bool,
    legal_cards: &[CardId],
    ai_state: &mut EyrieAiState,
    c: &AiConstants,
    rng: &mut Rng,
) -> Action {
    ai_state.sync_turn(state.turn());
    ai_state.turmoil_predicted = expect_to_turmoil_this_turn(state, player);

    let total_decree: usize = state.decree(player).iter().map(Vec::len).sum();
    if !first && (expect_to_win_eot(state, player, ai_state.turmoil_predicted) || total_decree >= 5)
    {
        ai_state.planned_decree_column = None;
        return Action::Pass;
    }

    let per_recruit = if state.leader(player) == Some(Leader::Charismatic) {
        2
    } else {
        1
    };
    let eff_recruit =
        (state.decree(player)[DecreeAction::Recruit as usize].len() * per_recruit) as i32;
    let max_col = [
        eff_recruit,
        state.decree(player)[DecreeAction::Move as usize].len() as i32,
        state.decree(player)[DecreeAction::Battle as usize].len() as i32,
        state.decree(player)[DecreeAction::Build as usize].len() as i32,
    ]
    .into_iter()
    .max()
    .unwrap_or(0);

    let recruit_suits: Vec<Suit> = state.decree(player)[DecreeAction::Recruit as usize]
        .iter()
        .map(|&dc| state.eyrie_decree_card_suit(dc))
        .collect();
    let move_suits: Vec<Suit> = state.decree(player)[DecreeAction::Move as usize]
        .iter()
        .map(|&dc| state.eyrie_decree_card_suit(dc))
        .collect();

    let mut candidates: Vec<(CardId, DecreeAction, f64)> = Vec::new();
    for &cid in legal_cards {
        let suit = state.card_db().cards[usize::from(cid)].suit;
        let craft_score = cards::get_craft_score(state, player, cid, c);

        for col in DECREE_COLUMNS {
            let ok = match col {
                DecreeAction::Recruit => can_satisfy_recruit(state, player, Some(suit)),
                DecreeAction::Move => can_satisfy_move(state, player, Some(suit)),
                DecreeAction::Battle => can_satisfy_battle(state, player, Some(suit)),
                DecreeAction::Build => can_satisfy_build(state, player, Some(suit)),
            };
            if !ok {
                continue;
            }
            let mut dscore = 0i32;

            // 1. Bonus colonne vuote
            if state.decree(player)[col as usize].is_empty() {
                if col == DecreeAction::Move {
                    dscore += c.eyrie_decree_empty_move_bonus;
                }
                if col == DecreeAction::Battle && suit == Suit::Bird {
                    dscore += c.eyrie_decree_empty_battle_bird_bonus;
                }
                if col == DecreeAction::Build && suit == Suit::Bird {
                    dscore += c.eyrie_decree_empty_build_bird_bonus;
                }
            }

            // 2. Bilanciamento quadratico delle colonne
            let col_count = if col == DecreeAction::Recruit {
                eff_recruit
            } else {
                state.decree(player)[col as usize].len() as i32
            };
            let diff = max_col - col_count;
            dscore += diff * diff;

            // 3. Bonus carte non-Uccello su Recruit/Move e sinergia
            if suit != Suit::Bird {
                if col == DecreeAction::Recruit {
                    dscore += c.eyrie_decree_non_bird_recruit_bonus;
                    if move_suits.contains(&suit) && !recruit_suits.contains(&suit) {
                        dscore += c.eyrie_decree_recruit_for_move_bonus;
                    }
                }
                if col == DecreeAction::Move {
                    dscore += c.eyrie_decree_non_bird_move_bonus;
                    if recruit_suits.contains(&suit) && !move_suits.contains(&suit) {
                        dscore += c.eyrie_decree_move_for_recruit_bonus;
                    }
                }
            }

            // 4. Evita battaglie se sta per vincere a fine turno
            if col == DecreeAction::Battle
                && expect_to_win_eot(state, player, ai_state.turmoil_predicted)
            {
                dscore += c.eyrie_decree_will_win_avoid_battle_penalty;
            }

            // 5. Riserva posatoi per Build
            if col == DecreeAction::Build {
                let supply = state.eyrie_roost_supply_for(player);
                if supply < c.eyrie_decree_low_roost_supply_threshold {
                    dscore += c.eyrie_decree_low_roost_supply_build_penalty;
                } else if supply > c.eyrie_decree_high_roost_supply_threshold
                    && profile::get_game_stage(state, c) >= GameStage::Middle
                {
                    dscore += c.eyrie_decree_high_roost_supply_build_bonus;
                }
            }

            if !first && dscore < c.eyrie_decree_value_threshold {
                continue;
            }

            let final_score = f64::from(100.0f32 - craft_score) + f64::from(dscore.max(0) * 1000);
            candidates.push((cid, col, final_score));
        }
    }

    profile::shuffle(rng, &mut candidates);
    if let Some(&(cid, col, sc)) = candidates.iter().max_by(|a, b| a.2.total_cmp(&b.2)) {
        if sc > 0.0 {
            ai_state.planned_decree_column = Some((cid, col));
            return Action::Card(cid);
        }
    }

    if !first {
        ai_state.planned_decree_column = None;
        return Action::Pass;
    }

    // Fallback 1a carta obbligatoria (tumulto inevitabile): non-Uccello con minor CraftScore in Move
    let mut cards: Vec<CardId> = legal_cards.to_vec();
    profile::shuffle(rng, &mut cards);
    cards.sort_by(|&a, &b| {
        let bird_a = state.card_db().cards[usize::from(a)].suit == Suit::Bird;
        let bird_b = state.card_db().cards[usize::from(b)].suit == Suit::Bird;
        bird_a.cmp(&bird_b).then_with(|| {
            cards::get_craft_score(state, player, a, c)
                .total_cmp(&cards::get_craft_score(state, player, b, c))
        })
    });
    let chosen = cards[0];
    ai_state.planned_decree_column = Some((chosen, DecreeAction::Move));
    Action::Card(chosen)
}

pub fn choose_decree_column(
    card: CardId,
    legal_columns: &[DecreeAction],
    ai_state: &mut EyrieAiState,
) -> Action {
    if let Some((planned_card, col)) = ai_state.planned_decree_column.take() {
        if planned_card == card && legal_columns.contains(&col) {
            return Action::Column(col);
        }
    }
    if legal_columns.contains(&DecreeAction::Move) {
        Action::Column(DecreeAction::Move)
    } else {
        Action::Column(legal_columns[0])
    }
}

// --- Giorno: crafting e risoluzione del Decreto ---

pub fn choose_daylight_button(
    state: &GameState,
    player: usize,
    buttons: &[Button],
    ai_state: &mut EyrieAiState,
    c: &AiConstants,
) -> Action {
    ai_state.sync_turn(state.turn());
    ai_state.turmoil_predicted = expect_to_turmoil_this_turn(state, player);

    // 1. Crafting (se esiste una carta fabbricabile con punteggio > 0)
    if let Some(idx) = buttons.iter().position(|&b| b == Button::Craft) {
        let best_craft = state
            .craftable_cards(player)
            .into_iter()
            .map(|cid| cards::get_craft_score(state, player, cid, c))
            .fold(0.0f32, f32::max);
        if best_craft > 0.0 {
            return Action::Button(idx);
        }
    }
    // 2. Abilità opzionali del Giorno
    if let Some(idx) = buttons.iter().position(|&b| b == Button::ActivateDominance) {
        if shared::eval_activate_dominance(state, player) > 0 {
            return Action::Button(idx);
        }
    }
    if let Some(idx) = buttons.iter().position(|&b| b == Button::TaxCollector) {
        if shared::eval_tax_collector(state, player, c) > 0 {
            return Action::Button(idx);
        }
    }
    if let Some(idx) = buttons.iter().position(|&b| b == Button::OpenPath) {
        if shared::eval_open_path(state, player, c) > 0 {
            return Action::Button(idx);
        }
    }
    // 3. Risolvi il Decreto
    let resolve_idx = buttons
        .iter()
        .position(|&b| b == Button::ResolveDecree)
        .unwrap_or(0);
    Action::Button(resolve_idx)
}

/// Menu opzionale fra le carte del Decreto (`Step::DecreeResolve` con `Question::Buttons`).
pub fn choose_decree_between_buttons(
    state: &GameState,
    player: usize,
    buttons: &[Button],
    c: &AiConstants,
) -> Action {
    if let Some(idx) = buttons.iter().position(|&b| b == Button::ActivateDominance) {
        if shared::eval_activate_dominance(state, player) > 0 {
            return Action::Button(idx);
        }
    }
    if let Some(idx) = buttons.iter().position(|&b| b == Button::TaxCollector) {
        if shared::eval_tax_collector(state, player, c) > 0 {
            return Action::Button(idx);
        }
    }
    if let Some(idx) = buttons.iter().position(|&b| b == Button::OpenPath) {
        if shared::eval_open_path(state, player, c) > 0 {
            return Action::Button(idx);
        }
    }
    let idx = buttons
        .iter()
        .position(|&b| b == Button::ResolveDecree)
        .unwrap_or(0);
    Action::Button(idx)
}

/// Scelta del prossimo seme del Decreto da risolvere (`Step::DecreeResolve` con `Question::Suit`).
/// Segue `GetBestDecreeCardForSuitChoice`: sceglie il seme con il bersaglio migliore, preferendo
/// sempre semi non-Uccello prima di Uccello a parità di bersaglio.
#[allow(clippy::too_many_arguments)]
pub fn choose_decree_suit(
    state: &GameState,
    player: usize,
    column: DecreeAction,
    used: [u8; 4],
    legal_suits: &[Suit],
    ai_state: &EyrieAiState,
    c: &AiConstants,
    rng: &mut Rng,
) -> Action {
    // Calcola il miglior bersaglio per ciascun seme legale; se un bersaglio è soddisfatto anche da
    // un seme specifico presente in `legal_suits`, preferiamo consumare quello prima di Bird.
    let best_for_suit = |suit: Suit| -> f64 {
        let targets = state.eyrie_decree_targets_for(player, column, suit);
        if targets.is_empty() {
            return -10_000.0;
        }
        let best_t = match column {
            DecreeAction::Recruit => targets
                .into_iter()
                .map(|cl| f64::from(score_recruit(state, player, cl)))
                .fold(f64::NEG_INFINITY, f64::max),
            DecreeAction::Move => targets
                .into_iter()
                .flat_map(|orig| {
                    state
                        .move_destinations_from(player, orig)
                        .into_iter()
                        .map(move |dest| {
                            f64::from(valuation_for_move(
                                state, player, orig, dest, used, ai_state, c,
                            ))
                        })
                })
                .fold(f64::NEG_INFINITY, f64::max),
            DecreeAction::Battle => targets
                .into_iter()
                .flat_map(|cl| {
                    state
                        .battle_defenders_in(player, cl)
                        .into_iter()
                        .map(move |def| {
                            f64::from(
                                combat::value_for_battle(
                                    state,
                                    player,
                                    cl,
                                    player,
                                    def,
                                    BattleOverrides::default(),
                                    c,
                                    ai_state.battle_ctx(),
                                )
                                .0,
                            )
                        })
                })
                .fold(f64::NEG_INFINITY, f64::max),
            DecreeAction::Build => targets
                .into_iter()
                .map(|cl| f64::from(1000 + profile::friendly_clearing_value(state, player, cl, c)))
                .fold(f64::NEG_INFINITY, f64::max),
        };
        // A parità di punteggio, spende prima una carta di seme specifico rispetto a Bird
        let non_bird_tie = if suit == Suit::Bird { 0.0 } else { 0.01 };
        best_t + non_bird_tie
    };

    profile::choose_best_f64(legal_suits, rng, best_for_suit)
        .map_or_else(|| Action::Suit(legal_suits[0]), |(s, _)| Action::Suit(s))
}

/// `EyrieRecruitEvalutor`: `-w + 10 * adj_non_eyrie + 60 * underdefended`.
fn score_recruit(state: &GameState, player: usize, cl: usize) -> i32 {
    let my_w = i32::from(state.board()[cl].warriors[player]);
    let adj_other = state.map().adjacent[cl]
        .iter()
        .filter(|&&n| state.ruler(n) != Some(player))
        .count() as i32;
    let underdefended = my_w < 1;
    -my_w + 10 * adj_other + if underdefended { 60 } else { 0 }
}

/// `Step::DecreeTarget`: sceglie la radura per Recruit, Move (origine), Battle o Build.
#[allow(clippy::too_many_arguments)]
pub fn choose_decree_target(
    state: &GameState,
    player: usize,
    action: DecreeAction,
    legal_clearings: &[usize],
    ai_state: &mut EyrieAiState,
    c: &AiConstants,
    rng: &mut Rng,
) -> Action {
    let used = [0u8; 4];
    let chosen = match action {
        DecreeAction::Recruit => {
            profile::choose_best(legal_clearings, rng, |cl| score_recruit(state, player, cl))
        }
        DecreeAction::Move => profile::choose_best_f64(legal_clearings, rng, |orig| {
            state
                .move_destinations_from(player, orig)
                .into_iter()
                .map(|dest| {
                    f64::from(valuation_for_move(
                        state, player, orig, dest, used, ai_state, c,
                    ))
                })
                .fold(f64::NEG_INFINITY, f64::max)
        })
        .map(|(cl, _)| {
            if !ai_state.move_sources_this_turn.contains(&cl) {
                ai_state.move_sources_this_turn.push(cl);
            }
            cl
        }),
        DecreeAction::Battle => profile::choose_best(legal_clearings, rng, |cl| {
            state
                .battle_defenders_in(player, cl)
                .into_iter()
                .map(|def| {
                    combat::value_for_battle(
                        state,
                        player,
                        cl,
                        player,
                        def,
                        BattleOverrides::default(),
                        c,
                        ai_state.battle_ctx(),
                    )
                    .0
                })
                .max()
                .unwrap_or(-1000)
        }),
        DecreeAction::Build => profile::choose_best(legal_clearings, rng, |cl| {
            1000 + profile::friendly_clearing_value(state, player, cl, c)
        }),
    };
    Action::Clearing(chosen.unwrap_or(legal_clearings[0]))
}

// --- Lookahead tumulto e valutazione movimento delle Aquile ---

fn remaining_decree_suits(
    state: &GameState,
    player: usize,
    col: DecreeAction,
    used: [u8; 4],
) -> Vec<Suit> {
    let mut counts = decree_suit_counts(state, player, col, None);
    for (i, &u) in used.iter().enumerate() {
        counts[i] = counts[i].saturating_sub(usize::from(u));
    }
    let mut out = Vec::new();
    for (idx, suit) in [Suit::Fox, Suit::Rabbit, Suit::Mouse, Suit::Bird]
        .into_iter()
        .enumerate()
    {
        out.extend(std::iter::repeat_n(suit, counts[idx]));
    }
    out
}

fn will_move_decree_turmoil(state: &GameState, player: usize, used_move: [u8; 4]) -> Vec<Suit> {
    let mut missing = Vec::new();
    for suit in remaining_decree_suits(state, player, DecreeAction::Move, used_move) {
        if suit == Suit::Bird {
            continue;
        }
        let has_matching = (0..state.board().len()).any(|cl| {
            state.board()[cl].warriors[player] > 0
                && profile::suit_matches(suit, state.map().clearings[cl].suit)
        });
        if !has_matching {
            missing.push(suit);
        }
    }
    missing
}

fn will_battle_decree_turmoil(state: &GameState, player: usize) -> Vec<Suit> {
    let mut w_counts: Vec<(usize, i32)> = state
        .battle_clearings_for(player)
        .into_iter()
        .map(|cl| (cl, i32::from(state.board()[cl].warriors[player])))
        .collect();
    let mut suits = remaining_decree_suits(state, player, DecreeAction::Battle, [0; 4]);
    suits.sort_by_key(|&s| match s {
        Suit::Rabbit => 0,
        Suit::Fox => 1,
        Suit::Mouse => 2,
        Suit::Bird => 3,
    });

    let mut missing = Vec::new();
    for suit in suits {
        if let Some(pos) = w_counts.iter().position(|&(cl, w)| {
            w > 0 && profile::suit_matches(suit, state.map().clearings[cl].suit)
        }) {
            let cl = w_counts[pos].0;
            let min_loss = state
                .battle_defenders_in(player, cl)
                .into_iter()
                .map(|def| {
                    combat::predict_battle(state, cl, player, def, BattleOverrides::default())
                        .expected_damages
                })
                .fold(f64::INFINITY, f64::min);
            if min_loss.is_finite() {
                w_counts[pos].1 -= round_ties_even(min_loss);
            }
        } else {
            missing.push(suit);
        }
    }
    missing
}

fn will_build_decree_turmoil(state: &GameState, player: usize) -> Vec<Suit> {
    let mut buildable = possible_build_nodes(state, player);
    let mut missing = Vec::new();
    let mut bird_count = 0usize;
    for &dc in &state.decree(player)[DecreeAction::Build as usize] {
        let suit = state.eyrie_decree_card_suit(dc);
        if suit == Suit::Bird {
            bird_count += 1;
        } else if let Some(pos) = buildable
            .iter()
            .position(|&cl| profile::suit_matches(suit, state.map().clearings[cl].suit))
        {
            buildable.remove(pos);
        } else {
            missing.push(suit);
        }
    }
    for _ in 0..bird_count.saturating_sub(buildable.len()) {
        missing.push(Suit::Bird);
    }
    missing
}

/// `EyrieDynastiesAIProfile.AdditionalValueForBeingRuler`.
pub fn additional_value_for_being_ruler(
    state: &GameState,
    player: usize,
    clearing: usize,
    c: &AiConstants,
) -> f32 {
    let has_roost = state.board()[clearing]
        .buildings
        .iter()
        .any(|b| b.owner == player && b.kind == BuildingKind::Roost);
    if !has_roost && state.free_slots_in(clearing) > 0 && state.can_place_in(player, clearing) {
        let build_costs = decree_suit_counts(state, player, DecreeAction::Build, None);
        let current_suits: Vec<Suit> = possible_build_nodes(state, player)
            .into_iter()
            .filter_map(|cl| state.map().clearings[cl].suit)
            .collect();
        let before = num_satisfied_by(build_costs, &current_suits);
        let mut with_cl = current_suits;
        if let Some(s) = state.map().clearings[clearing].suit {
            with_cl.push(s);
        }
        let after = num_satisfied_by(build_costs, &with_cl);
        if after > before {
            return c.eyrie_rule_for_build_decree;
        }
    }
    0.0
}

/// `EyrieDynastiesAIProfile.GetWarriorsToMove`.
pub fn get_warriors_to_move(state: &GameState, player: usize, dest: usize, max: i32) -> i32 {
    let has_roost = state.board()[dest]
        .buildings
        .iter()
        .any(|b| b.owner == player && b.kind == BuildingKind::Roost);
    let mut needed_for_rule = 0i32;
    if !has_roost
        && state.free_slots_in(dest) > 0
        && state.can_place_in(player, dest)
        && will_build_decree_turmoil(state, player)
            .iter()
            .any(|&s| profile::suit_matches(s, state.map().clearings[dest].suit))
    {
        needed_for_rule = profile::warriors_needed_for_rule(state, player, dest, max).unwrap_or(0);
    }
    let leave_behind = (max / 2).min(max - needed_for_rule);
    (max - leave_behind).clamp(1, max)
}

/// `EyrieDynastiesAIProfile.ValuationForMove`.
#[allow(clippy::too_many_arguments)]
pub fn valuation_for_move(
    state: &GameState,
    player: usize,
    origin: usize,
    dest: usize,
    used_move: [u8; 4],
    ai_state: &EyrieAiState,
    c: &AiConstants,
) -> f32 {
    let mut score = profile::base_valuation_for_move(state, player, dest, c);

    // 1. Guerrieri e posatoio all'origine
    let origin_w = i32::from(state.board()[origin].warriors[player]);
    score += origin_w as f32;
    let origin_has_roost = state.board()[origin]
        .buildings
        .iter()
        .any(|b| b.owner == player && b.kind == BuildingKind::Roost);
    if origin_has_roost && origin_w >= 3 {
        score += c.eyrie_move_origin_protected_bonus as f32;
    }
    if !origin_has_roost && state.free_slots_in(origin) > 0 && state.can_place_in(player, origin) {
        score += c.eyrie_move_origin_buildable_penalty as f32;
    }

    let moving_w = get_warriors_to_move(state, player, dest, origin_w);

    // 2. Guerrieri nemici a destinazione (saltato se Comandante)
    if state.leader(player) != Some(Leader::Commander) {
        let hi_enemy = profile::highest_enemy_warriors(state, player, dest);
        score += (1 - hi_enemy).min(0) as f32;
    }

    // 3. Difensori propri a destinazione
    let dest_has_roost = state.board()[dest]
        .buildings
        .iter()
        .any(|b| b.owner == player && b.kind == BuildingKind::Roost);
    let min_def = if dest_has_roost {
        c.eyrie_defenders_for_roost_protection
    } else {
        0
    };
    let dest_w = i32::from(state.board()[dest].warriors[player]);
    score += (min_def - dest_w + 1).min(0) as f32;

    // 4. Evita Simpatia (in aggiunta alla penalità di Oltraggio base)
    if profile::sympathy_owner(state, dest).is_some() {
        let dest_suit = state.map().clearings[dest].suit;
        let has_cheap = state.hand(player).iter().any(|&cid| {
            profile::suit_matches(state.card_db().cards[usize::from(cid)].suit, dest_suit)
                && cards::card_value(state, player, cid, c) <= c.low_card_value_threshold
        });
        score += if has_cheap {
            c.eyrie_move_destination_avoid_sympathy as f32
        } else {
            c.eyrie_move_destination_avoid_harmful_sympathy as f32
        };
    }

    // 5. Evita backtracking
    if ai_state.move_sources_this_turn.contains(&dest) {
        score += c.eyrie_move_destination_avoid_backtracking as f32;
    }

    // 6. Destinazione costruibile
    let dest_buildable =
        !dest_has_roost && state.free_slots_in(dest) > 0 && state.can_place_in(player, dest);
    if dest_buildable {
        score += c.eyrie_move_destination_buildable as f32;
    }

    // 7. Evita Tumulto su Move / Battle / Build
    let dest_suit = state.map().clearings[dest].suit;
    if will_move_decree_turmoil(state, player, used_move)
        .iter()
        .any(|&s| profile::suit_matches(s, dest_suit))
    {
        score += c.eyrie_move_destination_avoid_move_turmoil as f32;
    }
    let has_battle_targets = !state.battle_defenders_in(player, dest).is_empty();
    if has_battle_targets
        && will_battle_decree_turmoil(state, player)
            .iter()
            .any(|&s| profile::suit_matches(s, dest_suit))
    {
        score += c.eyrie_move_destination_avoid_battle_turmoil as f32;
    }
    let can_rule = profile::warriors_needed_for_rule(state, player, dest, moving_w).is_some();
    if dest_buildable
        && can_rule
        && will_build_decree_turmoil(state, player)
            .iter()
            .any(|&s| profile::suit_matches(s, dest_suit))
    {
        score += c.eyrie_move_destination_avoid_build_turmoil as f32;
    }

    // 8. Valore del governo a destinazione
    if can_rule {
        let mut diff = [0i32; root_engine::MAX_PLAYERS];
        diff[player] = moving_w;
        score += profile::having_rule_value(state, player, dest, Some(&diff), c);
    }

    // 9. Nuovo seme di crafting (solo con leader Costruttore!)
    if state.leader(player) == Some(Leader::Builder) {
        if let Some(ds) = dest_suit {
            let has_new_craft = state.hand(player).iter().any(|&cid| {
                let Some(cr) = &state.card_db().cards[usize::from(cid)].craft else {
                    return false;
                };
                if state.can_pay_craft_cost(player, &cr.cost) {
                    return false;
                }
                let need_ds = cr.cost.iter().filter(|&&s| s == ds).count() as u32;
                let have_ds = state.spare_crafters_of_suit(player, ds);
                need_ds > have_ds
            });
            if has_new_craft {
                score += c.eyrie_move_destination_new_craft as f32;
            }
        }
    }

    // 10. Valore di battaglia a destinazione (se c'è una carta Battaglia compatibile nel Decreto)
    let has_battle_card = state.decree(player)[DecreeAction::Battle as usize]
        .iter()
        .any(|&dc| profile::suit_matches(state.eyrie_decree_card_suit(dc), dest_suit));
    if has_battle_card && has_battle_targets {
        let best_bat = state
            .battle_defenders_in(player, dest)
            .into_iter()
            .map(|def| {
                combat::value_for_battle(
                    state,
                    player,
                    dest,
                    player,
                    def,
                    BattleOverrides {
                        att_warriors: Some(dest_w + 3),
                        ..Default::default()
                    },
                    c,
                    ai_state.battle_ctx(),
                )
                .0
            })
            .max()
            .unwrap_or(0);
        score += ((best_bat as f32) * c.eyrie_move_destination_battle_value_mod) as i32 as f32;
    }

    score
}

pub fn choose_move_destination(
    state: &GameState,
    player: usize,
    from: usize,
    legal_clearings: &[usize],
    ai_state: &EyrieAiState,
    c: &AiConstants,
    rng: &mut Rng,
) -> Action {
    profile::choose_best_f64(legal_clearings, rng, |dest| {
        f64::from(valuation_for_move(
            state, player, from, dest, [0; 4], ai_state, c,
        ))
    })
    .map_or_else(
        || Action::Clearing(legal_clearings[0]),
        |(d, _)| Action::Clearing(d),
    )
}

pub fn choose_move_count(
    state: &GameState,
    player: usize,
    to: usize,
    min: u32,
    max: u32,
) -> Action {
    let n = get_warriors_to_move(state, player, to, max as i32).clamp(min as i32, max as i32);
    Action::Number(n as u32)
}

/// `EyrieDrawThenDiscardEvaluator`: tiene carte Uccello e carte dei semi dei propri posatoi.
pub fn choose_discard(
    state: &GameState,
    player: usize,
    legal_cards: &[CardId],
    c: &AiConstants,
    rng: &mut Rng,
) -> Action {
    let roost_suits: Vec<Option<Suit>> = (0..state.board().len())
        .filter(|&cl| {
            state.board()[cl]
                .buildings
                .iter()
                .any(|b| b.owner == player && b.kind == BuildingKind::Roost)
        })
        .map(|cl| state.map().clearings[cl].suit)
        .collect();
    profile::choose_worst(legal_cards, rng, |cid| {
        let s = state.card_db().cards[usize::from(cid)].suit;
        let matching_roosts = roost_suits
            .iter()
            .filter(|&&rs| profile::suit_matches(s, rs))
            .count() as i32;
        2 * cards::card_value(state, player, cid, c) + 1000 * matching_roosts
    })
    .map_or_else(|| Action::Card(legal_cards[0]), Action::Card)
}

/// `EyrieDynastiesAIProfile.MakeChoice`: scelta casuale su Easy/Medium solo se l'Eyrie è solido.
pub fn should_randomize(
    state: &GameState,
    player: usize,
    invisible: bool,
    forbidden: bool,
    c: &AiConstants,
    rng: &mut Rng,
) -> bool {
    if forbidden {
        return false;
    }
    let ruled = (0..state.board().len())
        .filter(|&cl| state.ruler(cl) == Some(player))
        .count();
    let roosts = state.buildings_count(player, BuildingKind::Roost);
    if ruled < 3 || roosts < 2 {
        return false;
    }
    let chance = if invisible {
        c.eyrie_invisibly_random_decision_chance
    } else {
        c.eyrie_visibly_random_decision_chance
    };
    chance > 0.0 && profile::next_f64(rng) < f64::from(chance)
}
