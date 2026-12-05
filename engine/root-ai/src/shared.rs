//! Valutatori condivisi (`tuber/canis/ai/evaluators/*.cs`) usati da più fazioni:
//! imboscata, contro-imboscata, carte migliori/peggiori, scarto, rimozione pezzi,
//! scelta difensore, crafting, abilità delle carte del mazzo base, Dominio, sentieri chiusi.

use root_engine::{Action, Button, CardId, Faction, GameState, Piece, Rng, Suit};

use crate::cards;
use crate::combat::{self, BattleEvalContext, BattleOverrides};
use crate::constants::AiConstants;
use crate::profile::{self, round_ties_even};

/// `ChooseAmbushEvaluator`: il difensore gioca imboscata solo se ha >= 2 pezzi e l'attaccante >= 2.
pub fn choose_ambush(
    state: &GameState,
    attacker: usize,
    defender: usize,
    clearing: usize,
    legal_cards: &[CardId],
    rng: &mut Rng,
) -> Action {
    let def_pieces = combat::battle_piece_count(state, defender, clearing)
        + combat::asset_count(state, defender, clearing);
    let att_pieces = combat::battle_piece_count(state, attacker, clearing);
    if def_pieces < 2 || att_pieces < 2 {
        return Action::Pass;
    }
    // Preferisce imboscata di seme rispetto a Uccello (`ChooseWorst` su is_bird)
    profile::choose_worst(legal_cards, rng, |cid| {
        i32::from(state.card_db().cards[usize::from(cid)].suit == Suit::Bird)
    })
    .map_or(Action::Pass, Action::Card)
}

/// `ChooseAmbushEvaluator` lato attaccante (sventa imboscata): gioca sempre, seme prima di Uccello.
pub fn choose_foil_ambush(state: &GameState, legal_cards: &[CardId], rng: &mut Rng) -> Action {
    profile::choose_worst(legal_cards, rng, |cid| {
        i32::from(state.card_db().cards[usize::from(cid)].suit == Suit::Bird)
    })
    .map_or(Action::Pass, Action::Card)
}

/// `DrawThenDiscardEvaluator`: scarta la carta con valore più basso (`AvoidHatedCardValue`).
pub fn choose_discard(
    state: &GameState,
    player: usize,
    legal_cards: &[CardId],
    c: &AiConstants,
    rng: &mut Rng,
) -> Action {
    if state.faction(player) == Faction::Eyrie {
        return crate::eyrie::choose_discard(state, player, legal_cards, c, rng);
    }
    profile::choose_worst(legal_cards, rng, |cid| {
        cards::avoid_hated_card_value(state, player, cid, c)
    })
    .map_or_else(|| Action::Card(legal_cards[0]), Action::Card)
}

/// `RemovePiecesEvaluator`: toglie il pezzo con `DiscardPieceValue` più basso.
pub fn choose_remove_piece(
    state: &GameState,
    taker: usize,
    legal_pieces: &[Piece],
    rng: &mut Rng,
) -> Action {
    let faction = state.faction(taker);
    profile::choose_worst(legal_pieces, rng, |p| {
        profile::discard_piece_value(faction, p)
    })
    .map_or_else(|| Action::Piece(legal_pieces[0]), Action::Piece)
}

/// `BattleChooseDefenderEvaluator`: sceglie il difensore con `ValueForBattle` più alto.
pub fn choose_battle_defender(
    state: &GameState,
    attacker: usize,
    clearing: usize,
    legal_defenders: &[usize],
    c: &AiConstants,
    ctx: BattleEvalContext,
    rng: &mut Rng,
) -> Action {
    profile::choose_best(legal_defenders, rng, |def| {
        combat::value_for_battle(
            state,
            attacker,
            clearing,
            attacker,
            def,
            BattleOverrides::default(),
            c,
            ctx,
        )
        .0
    })
    .map_or_else(|| Action::Player(legal_defenders[0]), Action::Player)
}

/// Scelta della radura di battaglia (`BattleClearing`): massimizza il miglior `ValueForBattle`.
pub fn choose_battle_clearing(
    state: &GameState,
    attacker: usize,
    legal_clearings: &[usize],
    c: &AiConstants,
    ctx: BattleEvalContext,
    rng: &mut Rng,
) -> Action {
    profile::choose_best(legal_clearings, rng, |cl| {
        state
            .battle_defenders_in(attacker, cl)
            .into_iter()
            .map(|def| {
                combat::value_for_battle(
                    state,
                    attacker,
                    cl,
                    attacker,
                    def,
                    BattleOverrides::default(),
                    c,
                    ctx,
                )
                .0
            })
            .max()
            .unwrap_or(-1000)
    })
    .map_or_else(|| Action::Clearing(legal_clearings[0]), Action::Clearing)
}

/// Scelta carta da fabbricare (`Step::Craft`): massimizza `GetCraftScore` (passa se `<= 0` e facoltativo).
pub fn choose_craft_card(
    state: &GameState,
    player: usize,
    legal_cards: &[CardId],
    optional: bool,
    c: &AiConstants,
    rng: &mut Rng,
) -> Action {
    let best = profile::choose_best_f64(legal_cards, rng, |cid| {
        f64::from(cards::get_craft_score(state, player, cid, c))
    });
    match best {
        Some((cid, score)) if !optional || score > 0.0 => Action::Card(cid),
        _ if optional => Action::Pass,
        _ => Action::Card(legal_cards[0]),
    }
}

/// Scelta della radura da attivare per un'icona del crafting (`Step::CraftPay`):
/// consuma prima il seme meno richiesto dalle altre carte fabbricabili in mano.
pub fn choose_craft_pay_any(
    state: &GameState,
    player: usize,
    legal_clearings: &[usize],
    rng: &mut Rng,
) -> Action {
    profile::choose_best(legal_clearings, rng, |cl| {
        let Some(suit) = state.map().clearings[cl].suit else {
            return 0;
        };
        let spare = state.spare_crafters_of_suit(player, suit) as i32;
        let needed_by_hand: i32 = state
            .hand(player)
            .iter()
            .filter_map(|&cid| state.card_db().cards[usize::from(cid)].craft.as_ref())
            .map(|cr| cr.cost.iter().filter(|&&s| s == suit).count() as i32)
            .sum();
        spare * 2 - needed_by_hand
    })
    .map_or_else(|| Action::Clearing(legal_clearings[0]), Action::Clearing)
}

/// Valutazione `RoyalClaimAbility`: `round(2.5 * ruled^2)` se `>= 15` o se vince subito.
pub fn eval_royal_claim(state: &GameState, player: usize) -> i32 {
    if state.active_dominance(player).is_some() {
        return 0;
    }
    let ruled = (0..state.board().len())
        .filter(|&cl| state.ruler(cl) == Some(player))
        .count() as i32;
    let score = round_ties_even(2.5 * f64::from(ruled * ruled));
    if state.vp(player) as i32 + ruled >= 30 {
        1000
    } else if score >= 15 {
        score
    } else {
        0
    }
}

/// Valutazione `StandAndDeliverAbility`: `(best_target, score)`.
pub fn eval_stand_and_deliver(state: &GameState, player: usize) -> (Option<usize>, i32) {
    let draw_count = match state.faction(player) {
        Faction::Marquise => state.marquise_draw_count(player),
        Faction::Eyrie => state.eyrie_draw_count(player),
        Faction::Alliance => state.alliance_draw_count(player),
        Faction::Vagabond => state.vagabond_draw_count(player),
        Faction::Generic => 1,
    };
    let projected = state.hand(player).len() as i32 + draw_count as i32 + 1;
    let need_bonus = if projected < 5 { 25 } else { 0 };

    let mut best: (Option<usize>, i32) = (None, i32::MIN);
    for other in 0..state.num_players() {
        if other == player || state.hand(other).is_empty() {
            continue;
        }
        let can_score = state.active_dominance(other).is_none();
        let vp_term = if !state.are_enemies(player, other) {
            if can_score {
                state.vp(other) as i32
            } else {
                -(state.vp(other) as i32)
            }
        } else if can_score {
            -(state.vp(other) as i32)
        } else {
            0
        };
        let score = need_bonus + vp_term;
        if score > best.1 {
            best = (Some(other), score);
        }
    }
    best
}

/// Valutazione menu `BirdsongCards` (`ChooseBestAbilityEvaluator`): `RoyalClaim` / `StandAndDeliver` / `EndBirdsong`.
pub fn choose_birdsong_cards(
    state: &GameState,
    player: usize,
    buttons: &[Button],
    c: &AiConstants,
) -> Action {
    let mut best: Option<(usize, i32)> = None;
    for (i, &b) in buttons.iter().enumerate() {
        let score = match b {
            Button::RoyalClaim => eval_royal_claim(state, player),
            Button::StandAndDeliver => eval_stand_and_deliver(state, player).1,
            Button::EndBirdsong => continue,
            _ => 0,
        };
        if score >= c.activated_birdsong_threshold && best.is_none_or(|(_, s)| score > s) {
            best = Some((i, score));
        }
    }
    if let Some((idx, _)) = best {
        Action::Button(idx)
    } else {
        let end_idx = buttons
            .iter()
            .position(|&b| b == Button::EndBirdsong)
            .unwrap_or(0);
        Action::Button(end_idx)
    }
}

/// Valutazione `TaxCollector` nel Giorno: conviene se la mano è sotto 5 e c'è un guerriero in eccesso.
pub fn eval_tax_collector(state: &GameState, player: usize, c: &AiConstants) -> i32 {
    if state.hand(player).len() >= 5 {
        return 0;
    }
    let has_spare = (0..state.board().len()).any(|cl| {
        i32::from(state.board()[cl].warriors[player])
            > profile::clearing_minimum_defenders(state, player, cl, c)
    });
    if has_spare {
        15
    } else {
        0
    }
}

/// Scelta radura da cui togliere un guerriero per `TaxCollector`.
pub fn choose_tax_collector_clearing(
    state: &GameState,
    player: usize,
    legal_clearings: &[usize],
    c: &AiConstants,
    rng: &mut Rng,
) -> Action {
    profile::choose_best(legal_clearings, rng, |cl| {
        let w = i32::from(state.board()[cl].warriors[player]);
        let min_d = profile::clearing_minimum_defenders(state, player, cl, c);
        (w - min_d) * 10 - profile::all_enemy_warriors(state, player, cl)
    })
    .map_or_else(|| Action::Clearing(legal_clearings[0]), Action::Clearing)
}

/// Valutazione `OpenPath` sulla Montagna (Law M.4.3): +1 VP per una carta di basso valore.
pub fn eval_open_path(state: &GameState, player: usize, c: &AiConstants) -> i32 {
    if state.active_dominance(player).is_some() {
        return 0;
    }
    if state.vp(player) + 1 >= 30 {
        return 1000;
    }
    let min_card = state
        .hand(player)
        .iter()
        .map(|&cid| cards::card_value(state, player, cid, c))
        .min()
        .unwrap_or(100);
    if min_card <= c.low_card_value_threshold && state.hand(player).len() >= 3 {
        12
    } else {
        0
    }
}

/// Valutazione attivazione Dominio (solo quando la condizione è quasi già raggiunta o per coalizione Vagabondo).
pub fn eval_activate_dominance(state: &GameState, player: usize) -> i32 {
    if state.faction(player) == Faction::Vagabond {
        // Il Vagabondo forma coalizione se è all'ultimo posto in >= 4 giocatori e qualcuno è avanti
        let max_vp = (0..state.num_players())
            .map(|p| state.vp(p))
            .max()
            .unwrap_or(0);
        let min_vp = (0..state.num_players())
            .filter(|&p| state.active_dominance(p).is_none())
            .map(|p| state.vp(p))
            .min()
            .unwrap_or(0);
        if state.num_players() >= 4 && state.vp(player) == min_vp && max_vp >= state.vp(player) + 8
        {
            return 25;
        }
        return 0;
    }
    // Fazioni normali: attiva Dominio solo se governa già la condizione di vittoria (o ci manca 0 radure)
    for &cid in state.hand(player) {
        let card = &state.card_db().cards[usize::from(cid)];
        if !card.dominance {
            continue;
        }
        let already_meets =
            match card.suit {
                Suit::Bird => state.map().opposite_corners.iter().any(|&[a, b]| {
                    state.ruler(a) == Some(player) && state.ruler(b) == Some(player)
                }),
                suit => {
                    (0..state.board().len())
                        .filter(|&cl| {
                            state.map().clearings[cl].suit == Some(suit)
                                && state.ruler(cl) == Some(player)
                        })
                        .count()
                        >= 3
                }
            };
        if already_meets && state.vp(player) < 22 {
            return 35;
        }
    }
    0
}

/// Scelta carta Dominio da attivare (`Step::ActivateDominance`).
pub fn choose_dominance_to_activate(
    state: &GameState,
    player: usize,
    legal_cards: &[CardId],
    rng: &mut Rng,
) -> Action {
    profile::choose_best(legal_cards, rng, |cid| {
        let suit = state.card_db().cards[usize::from(cid)].suit;
        match suit {
            Suit::Bird => {
                state
                    .map()
                    .opposite_corners
                    .iter()
                    .map(|&[a, b]| {
                        i32::from(state.ruler(a) == Some(player))
                            + i32::from(state.ruler(b) == Some(player))
                    })
                    .max()
                    .unwrap_or(0)
                    * 15
            }
            s => {
                (0..state.board().len())
                    .filter(|&cl| {
                        state.map().clearings[cl].suit == Some(s) && state.ruler(cl) == Some(player)
                    })
                    .count() as i32
                    * 10
            }
        }
    })
    .map_or_else(|| Action::Card(legal_cards[0]), Action::Card)
}

/// `BetterBurrowBank`: sceglie l'avversario più indietro in punti (o il partner di coalizione).
pub fn choose_better_burrow_bank_target(
    state: &GameState,
    player: usize,
    legal_players: &[usize],
    rng: &mut Rng,
) -> Action {
    profile::choose_best(legal_players, rng, |p| {
        if !state.are_enemies(player, p) {
            1000
        } else {
            -(state.vp(p) as i32)
        }
    })
    .map_or_else(|| Action::Player(legal_players[0]), Action::Player)
}

/// `CommandWarren`: accetta la battaglia gratuita se il miglior punteggio è `> 0`.
pub fn choose_command_warren(
    state: &GameState,
    player: usize,
    legal_clearings: &[usize],
    c: &AiConstants,
    ctx: BattleEvalContext,
    rng: &mut Rng,
) -> Action {
    let best = profile::choose_best(legal_clearings, rng, |cl| {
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
                    ctx,
                )
                .0
            })
            .max()
            .unwrap_or(-1000)
    });
    if let Some(cl) = best {
        let score = state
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
                    ctx,
                )
                .0
            })
            .max()
            .unwrap_or(-1000);
        if score > 0 {
            return Action::Clearing(cl);
        }
    }
    Action::Pass
}

/// `WoodlandAllianceOutrageEvaluator` (usato dall'avversario che deve dare una carta all'Alleanza).
pub fn choose_outrage_card(
    state: &GameState,
    player: usize,
    legal_cards: &[CardId],
    c: &AiConstants,
    rng: &mut Rng,
) -> Action {
    profile::choose_worst(legal_cards, rng, |cid| {
        let is_bird = state.card_db().cards[usize::from(cid)].suit == Suit::Bird;
        cards::card_value(state, player, cid, c) + if is_bird { 100 } else { 0 }
    })
    .map_or_else(|| Action::Card(legal_cards[0]), Action::Card)
}
