"""Test delle baseline Random e Greedy e dell'arena con win-rate per seggio ed Elo (T4.1).

Criterio "fatto quando" (PLAN.md T4.1):
- Greedy batte Random > 90% su entrambi i seggi (Marquise e Eyrie) su >= 200 partite per seggio.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import root_rs

from rl.arena import compute_elo, evaluate_pair, run_arena
from rl.baselines import _action_rank, greedy_bot, random_bot
from rl.layout import base_layout

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"


def _make_game(seed: int = 0) -> root_rs.Game:
    map_json = (DATA / "maps" / "fall.json").read_text()
    cards_json = (DATA / "cards" / "base.json").read_text()
    game = root_rs.Game(map_json, cards_json, ["marquise", "eyrie"], seed, False)
    game.resolve_chances()
    return game


def test_greedy_priority_from_action_names_matches_the_old_indices() -> None:
    # priorità di T4.1, quando era scritta con gli indici dello spazio delle azioni
    old = ([5, 9, 13, 14, 12, 15, 2] + [71, 72, 73, 74, 75, 76] + [0] + [62, 60, 61, 59]
           + [66, 64, 63, 65] + [4, 1, 3, 6, 7, 8, 11, 10]
           + list(range(16, 59)) + list(range(67, 71)) + list(range(77, 119)))
    game = _make_game()
    # le azioni aggiunte dopo T4.1 non cambiano l'ordine fra quelle di allora
    added = {"button:OpenPath", "button:Codebreakers", "button:Mobilize", "button:Train",
             "button:EndOperations", "button:Move", "button:Organize", "button:Explore", "button:Repair", "button:Strike", "button:Aid", "button:Quest", "button:QuestScore", "button:QuestDraw", "button:Special",
             "piece:Base(Fox)", "piece:Base(Rabbit)", "piece:Base(Mouse)", "piece:Sympathy"}
    base = set(base_layout()["actions"])  # senza le fazioni di espansione
    kept = [i for i, n in enumerate(game.action_names) if n in base and n not in added and not n.startswith(("forest:", "character:", "item:", "quest:"))]
    assert len(kept) == len(old) == 119
    expected = np.empty(len(old), dtype=np.int32)
    expected[old] = np.arange(len(old))
    assert np.array_equal(np.argsort(_action_rank(game)[kept]), np.argsort(expected))


def test_random_and_greedy_return_legal_actions_without_mutating_game() -> None:
    """random_bot e greedy_bot restituiscono azioni legali e non modificano lo stato della partita."""
    game = _make_game(seed=7)
    rng = np.random.default_rng(7)

    for _ in range(30):
        if game.winner is not None:
            break
        mask_before = game.action_mask().copy()
        decider_before = game.decider
        turn_before = game.turn
        vp_before = [game.vp(p) for p in range(game.num_players)]

        a_rand = random_bot(game, rng)
        a_greedy = greedy_bot(game, rng)

        legal = set(int(x) for x in np.flatnonzero(mask_before))
        assert a_rand in legal
        assert a_greedy in legal

        # Lo stato originale non deve essere stato alterato da greedy_bot
        assert np.array_equal(game.action_mask(), mask_before)
        assert game.decider == decider_before
        assert game.turn == turn_before
        assert [game.vp(p) for p in range(game.num_players)] == vp_before

        game.step(a_greedy)
        game.resolve_chances()


def test_greedy_tie_breaking_uses_rng() -> None:
    """Al primo passo del setup (4 angoli tutti a 0 VP), greedy_bot sceglie a caso con rng."""
    game = _make_game(seed=0)
    chosen = {greedy_bot(game, np.random.default_rng(s)) for s in range(20)}
    assert len(chosen) > 1, "A parità di punteggio greedy_bot deve usare rng per scegliere tra le azioni"


def test_greedy_beats_random_over_90_percent_on_both_seats() -> None:
    """Criterio T4.1: Greedy batte Random > 90% su entrambi i seggi (>= 200 partite per seggio)."""
    result = evaluate_pair(
        bot_a=greedy_bot,
        bot_b=random_bot,
        games_per_seat=200,
        seed=1000,
    )
    assert result.games_per_seat == 200
    assert result.win_rate_seat0 > 0.90, (
        f"Greedy come Marquise (seggio 0): win-rate {result.win_rate_seat0:.3f} <= 0.90"
    )
    assert result.win_rate_seat1 > 0.90, (
        f"Greedy come Eyrie (seggio 1): win-rate {result.win_rate_seat1:.3f} <= 0.90"
    )

    elos = compute_elo({"greedy":bot_a_score(result), "random": 1.0 - bot_a_score(result)})
    assert elos["greedy"] > elos["random"] + 200.0

    # Verifica anche run_arena completo con calcolo Elo
    arena = run_arena(games_per_seat=50, seed=500)
    assert arena["elo"]["greedy"] > arena["elo"]["random"] + 200.0


def bot_a_score(result) -> float:
    return 0.5 * (result.win_rate_seat0 + result.win_rate_seat1)
