//! Profilo IA dell'Alleanza dei Boschi (`WoodlandAllianceAIProfile` + valutatori).

use root_engine::{Action, BuildingKind, Button, CardId, GameState, Rng, Suit, TokenKind};

use crate::cards;
use crate::combat::{self, BattleEvalContext, BattleOverrides};
use crate::constants::AiConstants;
use crate::profile::{self, round_ties_even};
use crate::shared;

// --- Alba: Rivolta, Diffusione Simpatia e spesa Sostenitori ---

/// `WoodlandAllianceRevoltEvaluator`.
pub fn choose_revolt(
    state: &GameState,
    player: usize,
    legal_clearings: &[usize],
    c: &AiConstants,
    rng: &mut Rng,
) -> Action {
    let has_no_bases = state.alliance_bases_count(player) == 0;
    let max_enemy_vp = (0..state.num_players())
        .filter(|&p| state.are_enemies(player, p))
        .map(|p| state.vp(p) as i32)
        .max()
        .unwrap_or(0);

    let eligible: Vec<usize> = legal_clearings
        .iter()
        .copied()
        .filter(|&cl| {
            let scoring = profile::all_enemy_scoring_pieces(state, player, cl);
            let total = profile::all_enemy_pieces(state, player, cl);
            scoring >= c.woodland_revolt_threshold
                || total >= c.woodland_revolt_piece_removed_threshold
                || (has_no_bases && max_enemy_vp >= c.woodland_get_a_move_on_threshold)
        })
        .collect();

    if eligible.is_empty() {
        return Action::Pass;
    }

    profile::choose_best(&eligible, rng, |cl| {
        profile::all_enemy_scoring_pieces(state, player, cl)
            + profile::valuable_move_target_for_dominance_buff(state, player, cl)
    })
    .map_or(Action::Pass, Action::Clearing)
}

/// `WoodlandAllianceAIProfile.PlaceSympathyValue`.
pub fn place_sympathy_value(state: &GameState, player: usize, cl: usize) -> i32 {
    let mut sum = 0i32;
    if state.alliance_martial_law(player, cl) {
        sum -= 50;
    }
    if let Some(suit) = state.map().clearings[cl].suit {
        if state.alliance_has_unbuilt_base(player, suit) {
            sum += 5;
        }
    }
    let adj_keep = state.map().adjacent[cl].iter().any(|&n| {
        state.board()[n]
            .tokens
            .iter()
            .any(|t| t.kind == TokenKind::Keep)
    });
    if adj_keep {
        sum -= 5;
    }
    let mut seen_suits = [false; 3];
    for cl_idx in std::iter::once(cl).chain(state.map().adjacent[cl].iter().copied()) {
        match state.map().clearings[cl_idx].suit {
            Some(Suit::Fox) => seen_suits[0] = true,
            Some(Suit::Rabbit) => seen_suits[1] = true,
            Some(Suit::Mouse) => seen_suits[2] = true,
            _ => {}
        }
    }
    let distinct_suits = seen_suits.into_iter().filter(|&b| b).count() as i32;
    sum += 2 * distinct_suits;
    sum += profile::all_enemy_scoring_pieces(state, player, cl);
    sum += profile::valuable_move_target_for_dominance_buff(state, player, cl);
    if state.map().coastal.contains(&cl) {
        sum += 5;
    }
    if state.map().tower == Some(cl) && state.ruler(cl) != Some(player) {
        sum += 5;
    }
    sum
}

/// `WoodlandAllianceSympathyEvaluator`: diffonde sempre Simpatia nella radura col punteggio più alto (`1000 + place_sympathy_value > 0`).
pub fn choose_spread(
    state: &GameState,
    player: usize,
    legal_clearings: &[usize],
    rng: &mut Rng,
) -> Action {
    let best = profile::choose_best(legal_clearings, rng, |cl| {
        1000 + place_sympathy_value(state, player, cl)
    });
    match best {
        Some(cl) if 1000 + place_sympathy_value(state, player, cl) > 0 => Action::Clearing(cl),
        _ => Action::Pass,
    }
}

/// Spesa dei Sostenitori (`SpreadSympathy` e `Revolt`): spende sempre carte di seme specifico prima degli Uccelli.
pub fn choose_spend_supporter(state: &GameState, legal_cards: &[CardId], rng: &mut Rng) -> Action {
    profile::choose_worst(legal_cards, rng, |cid| {
        i32::from(state.card_db().cards[usize::from(cid)].suit == Suit::Bird)
    })
    .map_or_else(|| Action::Card(legal_cards[0]), Action::Card)
}

/// Scarto sostenitori in eccesso (senza Basi): tiene prima Uccelli e semi di Basi non costruite.
pub fn choose_discard_supporter(
    state: &GameState,
    player: usize,
    legal_cards: &[CardId],
    rng: &mut Rng,
) -> Action {
    profile::choose_worst(legal_cards, rng, |cid| {
        let suit = state.card_db().cards[usize::from(cid)].suit;
        if suit == Suit::Bird {
            100
        } else if state.alliance_has_unbuilt_base(player, suit) {
            50
        } else {
            10
        }
    })
    .map_or_else(|| Action::Card(legal_cards[0]), Action::Card)
}

// --- Giorno (`WoodlandAllianceDaylightEvaluator`) ---

/// Priorità sequenziale rigorosa: Craft -> Train -> Mobilize -> altre abilità Giorno -> EndDaylight.
pub fn choose_daylight_button(
    state: &GameState,
    player: usize,
    buttons: &[Button],
    c: &AiConstants,
) -> Action {
    // 1. Craft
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

    // 2. Train (solo se officers < bases + 2)
    if let Some(idx) = buttons.iter().position(|&b| b == Button::Train) {
        let bases = state.alliance_bases_count(player);
        let officers = usize::from(state.officers(player));
        if officers < bases + 2 {
            return Action::Button(idx);
        }
    }

    // 3. Mobilize
    if let Some(idx) = buttons.iter().position(|&b| b == Button::Mobilize) {
        if should_mobilize(state, player, c) {
            return Action::Button(idx);
        }
    }

    // 4. Altre abilità del Giorno (> ActivatedDaylightThreshold)
    for (idx, &b) in buttons.iter().enumerate() {
        let score = match b {
            Button::ActivateDominance => shared::eval_activate_dominance(state, player),
            Button::TaxCollector => shared::eval_tax_collector(state, player, c),
            Button::OpenPath => shared::eval_open_path(state, player, c),
            _ => 0,
        };
        if score > c.activated_daylight_threshold {
            return Action::Button(idx);
        }
    }

    // 5. EndDaylight
    let end_idx = buttons
        .iter()
        .position(|&b| b == Button::EndDaylight)
        .unwrap_or(0);
    Action::Button(end_idx)
}

fn should_mobilize(state: &GameState, player: usize, c: &AiConstants) -> bool {
    let hand = state.hand(player);
    if hand.is_empty() {
        return false;
    }
    if state.alliance_bases_count(player) == 0 {
        hand.iter()
            .any(|&cid| cards::card_value(state, player, cid, c) < 90)
    } else {
        let min_val = hand
            .iter()
            .map(|&cid| cards::card_value(state, player, cid, c))
            .min()
            .unwrap_or(100);
        let projected_hand = hand.len() + state.alliance_draw_count(player);
        min_val <= c.low_card_value_threshold || projected_hand > 5
    }
}

/// `TrainAbility.Evaluate`: addestra spendendo la carta idonea col minor `CardValue`.
pub fn choose_train_card(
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

/// `MobilizeAbility.Evaluate`: se senza basi `< 90` ordinata per `(CardValue, is_bird)`, altrimenti min `CardValue`.
pub fn choose_mobilize_card(
    state: &GameState,
    player: usize,
    legal_cards: &[CardId],
    c: &AiConstants,
    rng: &mut Rng,
) -> Action {
    if state.alliance_bases_count(player) == 0 {
        let mut cands: Vec<CardId> = legal_cards
            .iter()
            .copied()
            .filter(|&cid| cards::card_value(state, player, cid, c) < 90)
            .collect();
        if cands.is_empty() {
            cands = legal_cards.to_vec();
        }
        profile::shuffle(rng, &mut cands);
        cands.sort_by_key(|&cid| {
            (
                cards::card_value(state, player, cid, c),
                i32::from(state.card_db().cards[usize::from(cid)].suit == Suit::Bird),
            )
        });
        Action::Card(cands[0])
    } else {
        profile::choose_worst(legal_cards, rng, |cid| {
            cards::card_value(state, player, cid, c)
        })
        .map_or_else(|| Action::Card(legal_cards[0]), Action::Card)
    }
}

// --- Sera: Operazioni Militari (`WoodlandAllianceEveningEvaluator`) ---

pub fn threat_level(state: &GameState, player: usize, loc: usize, friendly_diff: i32) -> i32 {
    let friendly = i32::from(state.board()[loc].warriors[player]) + friendly_diff;
    let adj_threat: i32 = state.map().adjacent[loc]
        .iter()
        .map(|&n| profile::all_enemy_warriors(state, player, n) / 2)
        .sum();
    let raw = profile::all_enemy_warriors(state, player, loc) + adj_threat;
    if friendly <= 0 {
        raw + 10
    } else {
        raw / friendly
    }
}

fn has_base_in(state: &GameState, player: usize, cl: usize) -> bool {
    state.board()[cl]
        .buildings
        .iter()
        .any(|b| b.owner == player && matches!(b.kind, BuildingKind::Base(_)))
}

fn value_of_clearing(state: &GameState, player: usize, cl: usize) -> i32 {
    let keep_owner = state.board()[cl]
        .tokens
        .iter()
        .find(|t| t.kind == TokenKind::Keep)
        .map(|t| t.owner);
    let base = if let Some(ko) = keep_owner {
        if state.board()[cl].warriors[ko] > 0 {
            -2
        } else {
            profile::all_enemy_pieces(state, player, cl)
        }
    } else {
        profile::all_enemy_pieces(state, player, cl)
    };
    base + if state.alliance_is_sympathetic(player, cl) {
        0
    } else {
        2
    }
}

/// Protezione dal Mastio: nel binario originale c'era un'inversione logica su `all(!= Keep)`;
/// qui usiamo la condizione intesa (il Mastio è protetto se presente con abbastanza gatti).
fn is_protected_keep(state: &GameState, player: usize, source: usize, dest: usize) -> bool {
    let Some(ko) = state.board()[dest]
        .tokens
        .iter()
        .find(|t| t.kind == TokenKind::Keep)
        .map(|t| t.owner)
    else {
        return false;
    };
    let my_w = i32::from(state.board()[source].warriors[player]);
    let keep_w = i32::from(state.board()[dest].warriors[ko]);
    (my_w - 1) < 2 * keep_w
}

/// `WoodlandAllianceAIProfile.ValuationForMove`.
/// Nota: nel binario originale `abandon_base`/`protected_keep` avevano il segno invertito (`+10`/`+5`);
/// qui applichiamo le penalità intese (`-10`/`-5`) così l'Alleanza non abbandona le proprie Basi.
pub fn valuation_for_move(
    state: &GameState,
    player: usize,
    origin: usize,
    dest: usize,
    c: &AiConstants,
) -> f32 {
    let mut s = profile::base_valuation_for_move(state, player, dest, c);
    s += value_of_clearing(state, player, dest) as f32;
    s -= value_of_clearing(state, player, origin) as f32;
    let abandon_base = has_base_in(state, player, origin)
        && i32::from(state.board()[origin].warriors[player])
            <= profile::clearing_minimum_defenders(state, player, origin, c);
    let prot_keep = is_protected_keep(state, player, origin, dest);
    if abandon_base || prot_keep {
        s -= 10.0;
    }
    if abandon_base && prot_keep {
        s -= 5.0;
    }
    s
}

fn is_valuable_move(
    state: &GameState,
    player: usize,
    origin: usize,
    dest: usize,
    c: &AiConstants,
) -> bool {
    valuation_for_move(state, player, origin, dest, c) > c.woodland_move_to_threshold as f32
}

fn score_organize_clearing(state: &GameState, player: usize, cl: usize, c: &AiConstants) -> i32 {
    let max_enemy_val = (0..state.num_players())
        .filter(|&p| state.are_enemies(player, p))
        .filter(|&p| {
            let cs = &state.board()[cl];
            cs.warriors[p] > 0 || cs.buildings_of(p) + cs.tokens_of(p) > 0
        })
        .map(|p| profile::enemy_clearing_value(state, cl, p, c))
        .max()
        .unwrap_or(0);
    let base_bonus = state.map().clearings[cl]
        .suit
        .filter(|&s| state.alliance_has_unbuilt_base(player, s))
        .map_or(0, |_| 10);
    max_enemy_val + base_bonus
}

/// `WoodlandAllianceEveningEvaluator`: sceglie tra Move, Battle, Recruit, Organize, EndOperations.
pub fn choose_evening_button(
    state: &GameState,
    player: usize,
    buttons: &[Button],
    c: &AiConstants,
    rng: &mut Rng,
) -> Action {
    // 1. Scorciatoia di vittoria immediata (Organize che porta a >= 30 VP)
    let to_win = profile::points_to_win(state, player);
    if to_win > 0 {
        if let Some(idx) = buttons.iter().position(|&b| b == Button::Organize) {
            if state.alliance_next_sympathy_vp(player) as i32 >= to_win {
                return Action::Button(idx);
            }
        }
    }

    let mut weighted: Vec<(usize, f64)> = Vec::new();
    for (idx, &btn) in buttons.iter().enumerate() {
        let w: i32 = match btn {
            Button::Battle => {
                let mut best_score = i32::MIN;
                let mut best_diff = -1.0f64;
                for cl in state.battle_clearings_for(player) {
                    for def in state.battle_defenders_in(player, cl) {
                        let (s, pred) = combat::value_for_battle(
                            state,
                            player,
                            cl,
                            player,
                            def,
                            BattleOverrides::default(),
                            c,
                            BattleEvalContext::default(),
                        );
                        if s > best_score {
                            best_score = s;
                            best_diff = pred.expected_hits - pred.expected_damages;
                        }
                    }
                }
                if best_score >= c.woodland_battle_threshold && best_diff > 0.0 {
                    25
                } else {
                    0
                }
            }
            Button::Organize => {
                let next_vp = state.alliance_next_sympathy_vp(player) as i32;
                let best_org = (0..state.board().len())
                    .filter(|&cl| {
                        state.board()[cl].warriors[player] > 0
                            && !state.alliance_is_sympathetic(player, cl)
                            && state.can_place_in(player, cl)
                    })
                    .map(|cl| score_organize_clearing(state, player, cl, c))
                    .max()
                    .unwrap_or(0);
                best_org + 3 * next_vp
            }
            Button::Recruit => {
                let deficit: i32 = (0..state.board().len())
                    .filter(|&cl| has_base_in(state, player, cl))
                    .map(|cl| {
                        (c.woodland_base_min_defenders
                            - i32::from(state.board()[cl].warriors[player]))
                        .max(0)
                    })
                    .sum();
                if deficit > 0 {
                    25 + deficit
                } else {
                    1
                }
            }
            Button::Move => {
                let mut min_double_threat = i32::MAX;
                let mut has_good_move = false;
                for cl in state.move_origins_for(player) {
                    let is_base = has_base_in(state, player, cl);
                    if is_base {
                        min_double_threat =
                            min_double_threat.min(2 * threat_level(state, player, cl, -1));
                    }
                    let has_excess = i32::from(state.board()[cl].warriors[player])
                        > c.woodland_base_min_defenders;
                    if (!is_base || has_excess)
                        && state
                            .move_destinations_from(player, cl)
                            .into_iter()
                            .any(|dest| {
                                is_valuable_move(state, player, cl, dest, c)
                                    && !is_protected_keep(state, player, cl, dest)
                            })
                    {
                        has_good_move = true;
                    }
                }
                if has_good_move {
                    let threat_pen = if min_double_threat == i32::MAX {
                        0
                    } else {
                        min_double_threat
                    };
                    (20 - threat_pen).max(0)
                } else {
                    0
                }
            }
            Button::EndOperations => 0,
            _ => 0,
        };
        if w > 0 {
            weighted.push((idx, f64::from(w)));
        }
    }

    if weighted.is_empty() {
        let end_idx = buttons
            .iter()
            .position(|&b| b == Button::EndOperations)
            .unwrap_or(0);
        return Action::Button(end_idx);
    }

    let chosen = profile::weighted_random(&weighted, rng).unwrap_or(weighted[0].0);
    Action::Button(chosen)
}

/// `WoodlandAllianceRecruitAbility.Evaluate`: `ThreatLevel(c, +1) - wa_warriors(c)`.
pub fn choose_recruit_clearing(
    state: &GameState,
    player: usize,
    legal_clearings: &[usize],
    rng: &mut Rng,
) -> Action {
    profile::choose_best(legal_clearings, rng, |cl| {
        threat_level(state, player, cl, 1) - i32::from(state.board()[cl].warriors[player])
    })
    .map_or_else(|| Action::Clearing(legal_clearings[0]), Action::Clearing)
}

/// `OrganizeAbility.Evaluate`.
pub fn choose_organize_clearing(
    state: &GameState,
    player: usize,
    legal_clearings: &[usize],
    c: &AiConstants,
    rng: &mut Rng,
) -> Action {
    profile::choose_best(legal_clearings, rng, |cl| {
        score_organize_clearing(state, player, cl, c)
    })
    .map_or_else(|| Action::Clearing(legal_clearings[0]), Action::Clearing)
}

pub fn choose_move_origin(
    state: &GameState,
    player: usize,
    legal_clearings: &[usize],
    c: &AiConstants,
    rng: &mut Rng,
) -> Action {
    profile::choose_best(legal_clearings, rng, |orig| {
        state
            .move_destinations_from(player, orig)
            .into_iter()
            .map(|dest| {
                round_ties_even(f64::from(valuation_for_move(state, player, orig, dest, c)))
            })
            .max()
            .unwrap_or(-1000)
    })
    .map_or_else(|| Action::Clearing(legal_clearings[0]), Action::Clearing)
}

pub fn choose_move_destination(
    state: &GameState,
    player: usize,
    from: usize,
    legal_clearings: &[usize],
    c: &AiConstants,
    rng: &mut Rng,
) -> Action {
    profile::choose_best(legal_clearings, rng, |dest| {
        round_ties_even(f64::from(valuation_for_move(state, player, from, dest, c)))
    })
    .map_or_else(|| Action::Clearing(legal_clearings[0]), Action::Clearing)
}

/// `WoodlandAllianceAIProfile.GetWarriorsToMove`.
pub fn choose_move_count(
    state: &GameState,
    player: usize,
    from: usize,
    to: usize,
    min: u32,
    max: u32,
    c: &AiConstants,
) -> Action {
    let max_enemy_val = (0..state.num_players())
        .filter(|&p| state.are_enemies(player, p))
        .filter(|&p| {
            let cs = &state.board()[to];
            cs.warriors[p] > 0 || cs.buildings_of(p) + cs.tokens_of(p) > 0
        })
        .map(|p| profile::enemy_clearing_value(state, to, p, c))
        .max()
        .unwrap_or(100);
    let desired = if max_enemy_val > c.woodland_attack_threshold {
        1
    } else if has_base_in(state, player, from) {
        max.saturating_sub(1).max(1)
    } else {
        max
    };
    Action::Number(desired.clamp(min, max))
}
