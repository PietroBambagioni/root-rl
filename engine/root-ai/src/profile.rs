//! Metodi condivisi di `AIProfile` (`tuber/canis/entities/ai/AIProfile.cs`) e utilità RNG/tie-break.

use root_engine::{
    BuildingKind, Faction, GameState, Piece, Relationship, Rng, Suit, TokenKind, MAX_PLAYERS,
};

use crate::cards;
use crate::constants::AiConstants;

/// Fase della partita (`GameStage`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum GameStage {
    Early = 0,
    Middle = 1,
    Late = 2,
}

/// Arrotondamento bancario (half-to-even), come `Convert.ToInt32(double)` / `Decimal.Round` in C#.
pub fn round_ties_even(x: f64) -> i32 {
    x.round_ties_even() as i32
}

/// Uniforme in `[0.0, 1.0)` dal RNG deterministico del motore.
pub fn next_f64(rng: &mut Rng) -> f64 {
    ((rng.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

/// Mescolata deterministica Fisher-Yates (come `ListUtil.Shuffle`).
pub fn shuffle<T>(rng: &mut Rng, items: &mut [T]) {
    for i in (1..items.len()).rev() {
        let j = rng.below(i as u64 + 1) as usize;
        items.swap(i, j);
    }
}

/// Sceglie l'elemento con punteggio massimo (parità rotta uniformemente a caso con `rng`).
pub fn choose_best<T: Copy>(
    items: &[T],
    rng: &mut Rng,
    mut score_fn: impl FnMut(T) -> i32,
) -> Option<T> {
    if items.is_empty() {
        return None;
    }
    let mut scored: Vec<(T, i32)> = items.iter().copied().map(|x| (x, score_fn(x))).collect();
    shuffle(rng, &mut scored);
    scored.into_iter().max_by_key(|&(_, s)| s).map(|(x, _)| x)
}

/// Sceglie l'elemento con punteggio massimo in `f64` (parità rotta a caso).
pub fn choose_best_f64<T: Copy>(
    items: &[T],
    rng: &mut Rng,
    mut score_fn: impl FnMut(T) -> f64,
) -> Option<(T, f64)> {
    if items.is_empty() {
        return None;
    }
    let mut scored: Vec<(T, f64)> = items.iter().copied().map(|x| (x, score_fn(x))).collect();
    shuffle(rng, &mut scored);
    scored.into_iter().max_by(|a, b| a.1.total_cmp(&b.1))
}

/// Sceglie l'elemento con punteggio minimo (parità rotta uniformemente a caso con `rng`).
pub fn choose_worst<T: Copy>(
    items: &[T],
    rng: &mut Rng,
    mut score_fn: impl FnMut(T) -> i32,
) -> Option<T> {
    if items.is_empty() {
        return None;
    }
    let mut scored: Vec<(T, i32)> = items.iter().copied().map(|x| (x, score_fn(x))).collect();
    shuffle(rng, &mut scored);
    scored.into_iter().min_by_key(|&(_, s)| s).map(|(x, _)| x)
}

/// Estrazione pesata proporzionale ai pesi positivi (`WeightedRandom`).
pub fn weighted_random<T: Copy>(items: &[(T, f64)], rng: &mut Rng) -> Option<T> {
    let total: f64 = items
        .iter()
        .filter(|&&(_, w)| w > 0.0)
        .map(|&(_, w)| w)
        .sum();
    if total <= 0.0 {
        return items.first().map(|&(x, _)| x);
    }
    let mut roll = next_f64(rng) * total;
    for &(item, w) in items {
        if w <= 0.0 {
            continue;
        }
        roll -= w;
        if roll <= 0.0 {
            return Some(item);
        }
    }
    items.iter().rev().find(|&&(_, w)| w > 0.0).map(|&(x, _)| x)
}

/// Confronto fra semi con Uccello jolly (`EnumExtensions.IsEqualOrWild`).
pub fn suit_matches(card_or_req: Suit, target: Option<Suit>) -> bool {
    card_or_req == Suit::Bird || Some(card_or_req) == target
}

/// Seme della carta Dominio attiva di `player`, se presente.
pub fn active_dominance_suit(state: &GameState, player: usize) -> Option<Suit> {
    state
        .active_dominance(player)
        .map(|cid| state.card_db().cards[usize::from(cid)].suit)
}

/// Governo della radura applicando un delta ipotetico di guerrieri (`with_warrior_diff`).
pub fn ruler_with_diff(
    state: &GameState,
    clearing: usize,
    diff: Option<&[i32; MAX_PLAYERS]>,
) -> Option<usize> {
    let cs = &state.board()[clearing];
    let n = state.num_players();
    let lords = (0..n).find(|&p| state.faction(p) == Faction::Eyrie);
    let strength = |p: usize| -> i32 {
        let d = diff.map_or(0, |a| a[p]);
        let w = (i32::from(cs.warriors[p]) + d).max(0);
        w + cs.buildings_of(p) as i32
    };
    let top = (0..n).map(strength).max().unwrap_or(0);
    if top <= 0 {
        return None;
    }
    let tied: Vec<usize> = (0..n).filter(|&p| strength(p) == top).collect();
    match tied.as_slice() {
        [only] => Some(*only),
        _ => lords.filter(|l| tied.contains(l)),
    }
}

/// Guerrieri necessari a `player` per ottenere il governo di `clearing` (max `cap`).
pub fn warriors_needed_for_rule(
    state: &GameState,
    player: usize,
    clearing: usize,
    cap: i32,
) -> Option<i32> {
    let cs = &state.board()[clearing];
    let my_str = i32::from(cs.warriors[player]) + cs.buildings_of(player) as i32;
    let max_other = (0..state.num_players())
        .filter(|&p| p != player)
        .map(|p| i32::from(cs.warriors[p]) + cs.buildings_of(p) as i32)
        .max()
        .unwrap_or(0);
    let need = if state.faction(player) == Faction::Eyrie {
        // Signori della Foresta (Law 7.2.2): basta pareggiare (e almeno 1 pezzo)
        (max_other.max(1) - my_str).max(0)
    } else {
        (max_other + 1 - my_str).max(0)
    };
    (need <= cap).then_some(need)
}

/// `AIProfile.ProgressTowardsVictory(player)`: VP + progresso specifico di fazione.
pub fn progress_towards_victory(state: &GameState, player: usize) -> i32 {
    let base = state.vp(player) as i32;
    let extra = match state.faction(player) {
        Faction::Marquise => {
            let s = state
                .marquise_build_vp(player, BuildingKind::Sawmill)
                .unwrap_or(0) as i32;
            let r = state
                .marquise_build_vp(player, BuildingKind::Recruiter)
                .unwrap_or(0) as i32;
            let w = state
                .marquise_build_vp(player, BuildingKind::Workshop)
                .unwrap_or(0) as i32;
            s + r + w - 2
        }
        Faction::Eyrie => {
            state.eyrie_roost_vp_for(player) as i32 + (state.hand(player).len() as i32 / 2)
        }
        Faction::Alliance => {
            let cards = (state.hand(player).len() + state.supporters(player).len()) as i32 / 2;
            cards
                + i32::from(state.officers(player))
                + state.alliance_next_sympathy_vp(player) as i32
        }
        Faction::Vagabond => {
            let n = state.num_players().max(1) as i32;
            let rel_sum: i32 = (0..state.num_players())
                .map(|other| {
                    let z = vagabond_rel_zone(state, player, other);
                    if z == 0 {
                        2
                    } else {
                        z
                    }
                })
                .sum();
            let all_items: i32 = state
                .vagabond_items(player)
                .iter()
                .map(|&(_, _, cnt)| i32::from(cnt))
                .sum();
            let max_suit_quests = [Suit::Fox, Suit::Rabbit, Suit::Mouse]
                .into_iter()
                .map(|s| {
                    state
                        .vagabond_completed_quests(player)
                        .iter()
                        .filter(|&&qid| GameState::quest_info(qid).0 == s)
                        .count() as i32
                })
                .max()
                .unwrap_or(0);
            (rel_sum / n) + ((all_items - 4) / 2) + (max_suit_quests - 1)
        }
        Faction::Generic => 0,
    };
    base + extra
}

/// Zona relazione del Vagabondo: `0 = Hostile`, `1 = Indifferent`, `2 = +1`, `3 = +2`, `4 = Allied`.
pub fn vagabond_rel_zone(state: &GameState, vb: usize, other: usize) -> i32 {
    match state.vagabond_relationship(vb, other) {
        Relationship::Hostile => 0,
        Relationship::Track(t) => i32::from(t) + 1,
    }
}

pub fn get_game_stage(state: &GameState, c: &AiConstants) -> GameStage {
    let max_prog = (0..state.num_players())
        .map(|p| progress_towards_victory(state, p))
        .max()
        .unwrap_or(0);
    if max_prog > c.middle_game_stage_threshold {
        GameStage::Late
    } else if max_prog > c.early_game_stage_threshold {
        GameStage::Middle
    } else {
        GameStage::Early
    }
}

pub fn is_climax(state: &GameState, c: &AiConstants) -> bool {
    let max_prog = (0..state.num_players())
        .map(|p| progress_towards_victory(state, p))
        .max()
        .unwrap_or(0);
    max_prog >= c.climax_threshold
}

pub fn player_in_the_lead(state: &GameState) -> usize {
    (0..state.num_players())
        .max_by_key(|&p| state.vp(p))
        .unwrap_or(0)
}

pub fn points_to_win(state: &GameState, player: usize) -> i32 {
    if state.active_dominance(player).is_some() {
        return 0;
    }
    (30i32 - state.vp(player) as i32).max(0)
}

/// Tutti i guerrieri nemici nella radura.
pub fn all_enemy_warriors(state: &GameState, player: usize, clearing: usize) -> i32 {
    let cs = &state.board()[clearing];
    (0..state.num_players())
        .filter(|&p| state.are_enemies(player, p))
        .map(|p| i32::from(cs.warriors[p]))
        .sum()
}

/// Tutti i guerrieri nemici nelle radure adiacenti.
pub fn all_adjacent_enemy_warriors(state: &GameState, player: usize, clearing: usize) -> i32 {
    state.map().adjacent[clearing]
        .iter()
        .map(|&n| all_enemy_warriors(state, player, n))
        .sum()
}

/// Guerrieri nemici di una specifica fazione nelle radure adiacenti.
pub fn adjacent_enemy_warriors(state: &GameState, clearing: usize, enemy: usize) -> i32 {
    state.map().adjacent[clearing]
        .iter()
        .map(|&n| i32::from(state.board()[n].warriors[enemy]))
        .sum()
}

/// Massimo numero di guerrieri di una singola fazione nemica nella radura.
pub fn highest_enemy_warriors(state: &GameState, player: usize, clearing: usize) -> i32 {
    let cs = &state.board()[clearing];
    (0..state.num_players())
        .filter(|&p| state.are_enemies(player, p))
        .map(|p| i32::from(cs.warriors[p]))
        .max()
        .unwrap_or(0)
}

/// Tutti gli edifici + segnalini nemici nella radura (pezzi che danno punti se rimossi).
pub fn all_enemy_scoring_pieces(state: &GameState, player: usize, clearing: usize) -> i32 {
    let cs = &state.board()[clearing];
    (0..state.num_players())
        .filter(|&p| state.are_enemies(player, p))
        .map(|p| (cs.buildings_of(p) + cs.tokens_of(p)) as i32)
        .sum()
}

/// Tutti i pezzi nemici nella radura (guerrieri + edifici + segnalini).
pub fn all_enemy_pieces(state: &GameState, player: usize, clearing: usize) -> i32 {
    all_enemy_warriors(state, player, clearing) + all_enemy_scoring_pieces(state, player, clearing)
}

/// `AIProfile.EnemyTokenScore`.
pub fn enemy_token_score(state: &GameState, clearing: usize, enemy: usize, c: &AiConstants) -> i32 {
    let cs = &state.board()[clearing];
    let ew = i32::from(cs.warriors[enemy]);
    if ew >= 3 {
        0
    } else {
        (3 - ew) * c.enemy_token_scalar * (cs.buildings_of(enemy) + cs.tokens_of(enemy)) as i32
    }
}

/// `AIProfile.EnemyClearingValue`.
pub fn enemy_clearing_value(
    state: &GameState,
    clearing: usize,
    enemy: usize,
    c: &AiConstants,
) -> i32 {
    let tok = enemy_token_score(state, clearing, enemy, c);
    let adj = (f64::from(adjacent_enemy_warriors(state, clearing, enemy))
        * f64::from(c.adjacent_enemy_warriors_clearing_value))
    .ceil() as i32;
    tok + adj
}

/// `AIProfile.FriendlyClearingValue`.
pub fn friendly_clearing_value(
    state: &GameState,
    player: usize,
    clearing: usize,
    c: &AiConstants,
) -> i32 {
    let cs = &state.board()[clearing];
    let my_assets = (cs.buildings_of(player) + cs.tokens_of(player)) as i32;
    my_assets * c.player_token_clearing_value
        - all_enemy_warriors(state, player, clearing) * c.enemy_warriors_clearing_value
        - all_adjacent_enemy_warriors(state, player, clearing)
        + i32::from(cs.warriors[player])
}

/// `AIProfile.OutragePenalty`.
pub fn outrage_penalty(
    state: &GameState,
    player: usize,
    clearing: usize,
    alliance_player: usize,
    c: &AiConstants,
) -> i32 {
    if state.faction(alliance_player) != Faction::Alliance
        || player == alliance_player
        || !state.alliance_is_sympathetic(alliance_player, clearing)
    {
        return 0;
    }
    let suit = state.map().clearings[clearing].suit;
    let matching_min = state
        .hand(player)
        .iter()
        .copied()
        .filter(|&cid| suit_matches(state.card_db().cards[usize::from(cid)].suit, suit))
        .map(|cid| cards::card_value(state, player, cid, c))
        .min()
        .unwrap_or(0);
    let low_hand = if state.hand(player).len() <= 1 { 2 } else { 0 };
    (matching_min / 10) + c.base_outrage_penalty + low_hand
}

/// Trova l'eventuale giocatore Alleanza che ha Simpatia in `clearing`.
pub fn sympathy_owner(state: &GameState, clearing: usize) -> Option<usize> {
    state.board()[clearing]
        .tokens
        .iter()
        .find(|t| t.kind == TokenKind::Sympathy)
        .map(|t| t.owner)
}

/// Difensori minimi per proteggere gli asset in `clearing` (`ClearingMinimumDefenders`).
pub fn clearing_minimum_defenders(
    state: &GameState,
    player: usize,
    clearing: usize,
    c: &AiConstants,
) -> i32 {
    let cs = &state.board()[clearing];
    let base: i32 = match state.faction(player) {
        Faction::Marquise => {
            let b: i32 = cs
                .buildings
                .iter()
                .filter(|b| b.owner == player)
                .map(|b| match b.kind {
                    BuildingKind::Sawmill | BuildingKind::Recruiter => 2,
                    BuildingKind::Workshop => 1,
                    _ => 0,
                })
                .sum();
            let t: i32 = cs
                .tokens
                .iter()
                .filter(|t| t.owner == player)
                .map(|t| match t.kind {
                    TokenKind::Keep => 2,
                    TokenKind::Wood => 1,
                    _ => 0,
                })
                .sum();
            let sum = b + t;
            let enemy_threat = highest_enemy_warriors(state, player, clearing) > 0
                || all_adjacent_enemy_warriors(state, player, clearing) > 0;
            let cap = if enemy_threat { 3 } else { 2 };
            sum.min(cap)
        }
        Faction::Eyrie => {
            let roosts = cs
                .buildings
                .iter()
                .filter(|b| b.owner == player && b.kind == BuildingKind::Roost)
                .count() as i32;
            roosts * c.eyrie_defenders_for_roost_protection
        }
        Faction::Alliance => {
            let bases = cs
                .buildings
                .iter()
                .filter(|b| b.owner == player && matches!(b.kind, BuildingKind::Base(_)))
                .count() as i32;
            bases * c.woodland_base_min_defenders
        }
        _ => 0,
    };
    base
}

/// `AIProfile.IsWellProtected`.
pub fn is_well_protected(
    state: &GameState,
    player: usize,
    clearing: usize,
    c: &AiConstants,
) -> bool {
    i32::from(state.board()[clearing].warriors[player])
        >= clearing_minimum_defenders(state, player, clearing, c)
}

/// `AIProfile.DiscardPieceValue` (più basso = rimosso prima).
pub fn discard_piece_value(faction: Faction, piece: Piece) -> i32 {
    match faction {
        Faction::Marquise => match piece {
            Piece::Token(TokenKind::Wood) => 0,
            Piece::Building(BuildingKind::Recruiter) => 1,
            Piece::Building(BuildingKind::Sawmill) => 2,
            Piece::Building(BuildingKind::Workshop) => 3,
            Piece::Token(TokenKind::Keep) => 100,
            _ => 0,
        },
        Faction::Alliance => match piece {
            Piece::Building(BuildingKind::Base(_)) => 3,
            Piece::Token(TokenKind::Sympathy) => 0,
            _ => 0,
        },
        _ => 0,
    }
}

/// Valore del governo di `clearing` per `player` (`AIProfile.HavingRuleValue`), senza ricorsione infinita.
pub fn having_rule_value(
    state: &GameState,
    player: usize,
    clearing: usize,
    diff: Option<&[i32; MAX_PLAYERS]>,
    c: &AiConstants,
) -> f32 {
    having_rule_value_inner(state, player, clearing, diff, c, true)
}

fn having_rule_value_inner(
    state: &GameState,
    player: usize,
    clearing: usize,
    diff: Option<&[i32; MAX_PLAYERS]>,
    c: &AiConstants,
    recurse: bool,
) -> f32 {
    let ruler = ruler_with_diff(state, clearing, diff);
    if ruler == Some(player) {
        let mut s = 0.0f32;
        if state.map().tower == Some(clearing) {
            s += c.rule_pass_clearing_value;
        }
        if state.map().coastal.contains(&clearing) {
            s += c.rule_coast_clearing_value;
        }
        let req_neighbors = state.map().adjacent[clearing].len();
        s += 0.5 * (req_neighbors as f32);
        s += additional_value_for_being_ruler(state, player, clearing, c);
        s
    } else if let Some(r_player) = ruler {
        if !recurse {
            return 0.0;
        }
        let opp = -having_rule_value_inner(state, r_player, clearing, diff, c, false);
        let has_other_diff =
            diff.is_some_and(|d| (0..state.num_players()).any(|p| p != player && d[p] != 0));
        if has_other_diff {
            if diff.is_some_and(|d| d[r_player] != 0) {
                opp
            } else {
                0.0
            }
        } else {
            opp / (state.num_players().max(1) as f32)
        }
    } else {
        0.0
    }
}

fn additional_value_for_being_ruler(
    state: &GameState,
    player: usize,
    clearing: usize,
    c: &AiConstants,
) -> f32 {
    match state.faction(player) {
        Faction::Marquise => {
            crate::marquise::additional_value_for_being_ruler(state, player, clearing)
        }
        Faction::Eyrie => {
            crate::eyrie::additional_value_for_being_ruler(state, player, clearing, c)
        }
        _ => 0.0,
    }
}

/// `AIProfile.DominanceChallengeClearingScalar`.
pub fn dominance_challenge_clearing_scalar(state: &GameState, player: usize, dest: usize) -> f64 {
    const VALUABLE: f64 = 1.0;
    const POSSIBLY: f64 = 0.05;

    let Some(dest_suit) = state.map().clearings[dest].suit else {
        return 0.0;
    };
    let is_corner = state.map().clearings[dest].corner;
    let matches_dom =
        |dom_suit: Suit| -> bool { dom_suit == dest_suit || (dom_suit == Suit::Bird && is_corner) };

    let mut val = 0.0f64;

    // 1. Proprio Dominio attivo
    if let Some(my_dom) = active_dominance_suit(state, player) {
        if matches_dom(my_dom) {
            val = val.max(VALUABLE);
        }
    }

    // 2. Dominio attivo o potenziale degli avversari
    let leader = player_in_the_lead(state);
    for opp in 0..state.num_players() {
        if opp == player || !state.are_enemies(player, opp) {
            continue;
        }
        let opp_dom = active_dominance_suit(state, opp);
        let bird_away = if let Some(other_corner) = state.map().opposite_corner(dest) {
            let ruled = i32::from(state.ruler(dest) == Some(opp))
                + i32::from(state.ruler(other_corner) == Some(opp));
            2 - ruled
        } else {
            99
        };
        let suit_ruled = (0..state.board().len())
            .filter(|&cl| {
                state.map().clearings[cl].suit == Some(dest_suit) && state.ruler(cl) == Some(opp)
            })
            .count() as i32;
        let suit_away = 3 - suit_ruled;

        let nodes_away = match opp_dom {
            Some(Suit::Bird) => bird_away,
            None => bird_away.min(suit_away),
            Some(_) => suit_away,
        };
        if let Some(d_suit) = opp_dom {
            if matches_dom(d_suit) && nodes_away <= 1 {
                val = val.max(VALUABLE);
            }
        } else if nodes_away <= 0 && (10..=20).contains(&state.vp(opp)) && opp != leader {
            val = val.max(POSSIBLY);
        }
    }
    val
}

/// `AIProfile.ValuableMoveTargetForDominanceBuff`.
pub fn valuable_move_target_for_dominance_buff(
    state: &GameState,
    player: usize,
    source: usize,
) -> i32 {
    let best_neighbor = state
        .move_destinations_from(player, source)
        .into_iter()
        .map(|n| dominance_challenge_clearing_scalar(state, player, n))
        .fold(0.0f64, f64::max);
    round_ties_even(best_neighbor * 10.0)
        - round_ties_even(dominance_challenge_clearing_scalar(state, player, source) * 25.0)
}

/// `AIProfile.ValuationForMove` di base (senza override di fazione).
pub fn base_valuation_for_move(
    state: &GameState,
    player: usize,
    dest: usize,
    c: &AiConstants,
) -> f32 {
    if state.faction(player) == Faction::Vagabond {
        return 0.0;
    }
    let mut s = round_ties_even(
        dominance_challenge_clearing_scalar(state, player, dest)
            * f64::from(c.move_to_valuable_location_buff),
    ) as f32;
    if let Some(ally_p) = sympathy_owner(state, dest) {
        s -= outrage_penalty(state, player, dest, ally_p, c) as f32;
    }
    s
}

/// Distanza minima in archi sul grafo delle radure (`BFS`).
pub fn clearing_distance(state: &GameState, start: usize, goal: usize) -> Option<usize> {
    if start == goal {
        return Some(0);
    }
    let n = state.board().len();
    let mut dist = vec![usize::MAX; n];
    let mut queue = std::collections::VecDeque::new();
    dist[start] = 0;
    queue.push_back(start);
    while let Some(u) = queue.pop_front() {
        let d = dist[u] + 1;
        for &v in &state.map().adjacent[u] {
            if dist[v] == usize::MAX {
                if v == goal {
                    return Some(d);
                }
                dist[v] = d;
                queue.push_back(v);
            }
        }
    }
    None
}
