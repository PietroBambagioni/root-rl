"""Test del binding Python `root_rs.TuberAi` (Easy / Medium / Hard)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import root_rs

DATA = Path(__file__).resolve().parent.parent / "data"


def _load(map_name: str = "fall") -> tuple[str, str]:
    map_json = (DATA / "maps" / f"{map_name}.json").read_text()
    cards_json = (DATA / "cards" / "base.json").read_text()
    return map_json, cards_json


def test_tuber_ai_levels_and_validation() -> None:
    for level in ("easy", "medium", "hard"):
        ai = root_rs.TuberAi(level, seed=7)
        assert ai.level == level
    assert root_rs.TuberAi("novice").level == "easy"
    assert root_rs.TuberAi("normal").level == "medium"
    with pytest.raises(ValueError):
        root_rs.TuberAi("impossible")


def test_tuber_ai_plays_full_four_player_game_deterministically() -> None:
    map_json, cards_json = _load("fall")
    factions = ["marquise", "eyrie", "alliance", "vagabond"]

    def run_once() -> tuple[list[int], int]:
        g = root_rs.Game(map_json, cards_json, factions, seed=123, random_suits=True)
        g.resolve_chances()
        ais = [
            root_rs.TuberAi("hard", seed=10),
            root_rs.TuberAi("medium", seed=20),
            root_rs.TuberAi("easy", seed=30),
            root_rs.TuberAi("hard", seed=40),
        ]
        steps = 0
        while g.winner is None and steps < 4000:
            p = g.decider
            assert p is not None
            act = ais[p].choose_action(g)
            assert act is not None
            assert g.action_mask()[act] == 1
            g.step(act)
            g.resolve_chances()
            steps += 1
        return g.winners, steps

    w1, s1 = run_once()
    w2, s2 = run_once()
    assert w1 == w2 and s1 == s2
    assert len(w1) >= 1


def test_tuber_ai_is_callable_as_arena_bot_and_game_ai_action() -> None:
    map_json, cards_json = _load("fall")
    g = root_rs.Game(map_json, cards_json, ["marquise", "eyrie"], seed=9, random_suits=False)
    g.resolve_chances()
    rng = np.random.default_rng(0)
    bot = root_rs.TuberAi("hard", seed=9)

    act_callable = bot(g, rng)
    act_stateless = g.ai_action("hard", seed=9)
    assert act_stateless is not None
    assert g.action_mask()[act_callable] == 1
    assert g.action_mask()[act_stateless] == 1
