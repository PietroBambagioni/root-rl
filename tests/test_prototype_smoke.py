"""Smoke test del prototipo Python (prototype/engine.py).

Il prototipo è congelato: serve solo come riferimento finché il motore Rust non lo sostituisce.
Questi test verificano che partite con mosse casuali finiscano senza errori e rispettino
gli invarianti di base dei pezzi.
"""
import numpy as np
import pytest

from engine import NUM_CLEARINGS, RootEnv

N_GAMES = 200
MAX_STEPS = 5_000


def play_random_game(env: RootEnv, seed: int) -> list[int]:
    """Gioca una partita con azioni legali casuali. Ritorna la sequenza di azioni."""
    env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    actions: list[int] = []
    for _ in range(MAX_STEPS):
        agent = env.agent_selection
        if env.terminations[agent] or env.truncations[agent]:
            return actions
        mask = env.observe(agent)["action_mask"]
        assert mask.sum() > 0, "maschera vuota in uno stato non terminale"
        check_invariants(env)
        action = int(rng.choice(np.flatnonzero(mask)))
        env.step(action)
        actions.append(action)
    pytest.fail(f"partita con seed {seed} non terminata entro {MAX_STEPS} step")


def check_invariants(env: RootEnv) -> None:
    assert (env.cat_warriors >= 0).all() and env.cat_warriors.sum() <= 25
    assert (env.eyrie_warriors >= 0).all() and env.eyrie_warriors.sum() <= 20
    assert (env.cat_wood >= 0).all() and env.cat_wood.sum() <= 8
    assert all(env._empty_slots(c) >= 0 for c in range(NUM_CLEARINGS))
    for hand in env.hands.values():
        assert (hand >= 0).all()


def test_random_games_terminate_without_errors():
    env = RootEnv()
    for seed in range(N_GAMES):
        play_random_game(env, seed)
        assert any(env.terminations.values()) or any(env.truncations.values())


def test_same_seed_same_game():
    a = play_random_game(RootEnv(), seed=42)
    b = play_random_game(RootEnv(), seed=42)
    assert a == b
