"""Velocità del motore Rust visto da Python (T3.5: obiettivo ≥ 30k passi/s per core).

Misura partite con azioni legali casuali, sia sull'oggetto `root_rs.Game` (maschera + passo) sia
sull'env PettingZoo completo (anche le osservazioni). Uso: uv run python tools/training/bench_env.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import root_rs

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from rl.env import DATA, RootEnv  # noqa: E402

GAMES = 200


def bench_game() -> float:
    map_json = (DATA / "maps/fall.json").read_text()
    cards_json = (DATA / "cards/base.json").read_text()
    rng = np.random.default_rng(0)
    steps, start = 0, time.perf_counter()
    for seed in range(GAMES):
        g = root_rs.Game(map_json, cards_json, ["marquise", "eyrie"], seed)
        g.resolve_chances()
        while g.winner is None and steps < 10_000_000:
            g.step(int(rng.choice(np.flatnonzero(g.action_mask()))))
            g.resolve_chances()
            steps += 1
    return steps / (time.perf_counter() - start)


def bench_env() -> float:
    env, rng = RootEnv(), np.random.default_rng(0)
    steps, start = 0, time.perf_counter()
    for seed in range(GAMES):
        env.reset(seed=seed)
        for _ in env.agent_iter():
            obs, _, terminated, truncated, _ = env.last()
            if terminated or truncated:
                env.step(None)
                continue
            env.step(int(rng.choice(np.flatnonzero(obs["action_mask"]))))
            steps += 1
    return steps / (time.perf_counter() - start)


if __name__ == "__main__":
    print(f"root_rs.Game: {bench_game():,.0f} passi/s")
    print(f"RootEnv (con osservazioni): {bench_env():,.0f} passi/s")
