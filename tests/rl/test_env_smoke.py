"""Smoke test dell'env sul motore Rust (T3.5), equivalente a `test_prototype_smoke.py`."""
import numpy as np
import pytest
from pettingzoo.test import api_test

from rl.env import RootEnv

N_GAMES = 200


def play_random_game(env: RootEnv, seed: int) -> list[int]:
    """Partita con azioni legali casuali; ritorna le azioni."""
    env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    actions: list[int] = []
    for agent in env.agent_iter():
        obs, _, terminated, truncated, _ = env.last()
        if terminated or truncated:
            env.step(None)
            continue
        legal = np.flatnonzero(obs["action_mask"])
        assert legal.size > 0, f"maschera vuota: {env.game.describe_pending()}"
        action = int(rng.choice(legal))
        env.step(action)
        actions.append(action)
    return actions


def test_pettingzoo_api():
    api_test(RootEnv(), num_cycles=1_000)


def test_random_games_finish_without_errors():
    env = RootEnv()
    finished = 0
    for seed in range(N_GAMES):
        play_random_game(env, seed)
        finished += env.game.winner is not None
    # con mosse casuali la maggior parte arriva comunque a 30 punti (come `random_games.rs`)
    assert finished > N_GAMES // 2


def test_same_seed_same_game():
    assert play_random_game(RootEnv(), 42) == play_random_game(RootEnv(), 42)


def test_rewards_go_to_the_winner():
    env = RootEnv()
    env.reset(seed=1)
    rng = np.random.default_rng(1)
    final = {}
    for agent in env.agent_iter():
        obs, reward, terminated, truncated, _ = env.last()
        if terminated or truncated:
            final[agent] = reward
            env.step(None)
            continue
        env.step(int(rng.choice(np.flatnonzero(obs["action_mask"]))))
    winner = env.game.winner
    if winner is None:
        pytest.skip("partita troncata")
    assert final[f"player_{winner}"] == 1.0 and sum(final.values()) == 0.0


def test_random_suits_change_the_observed_clearings():
    # Law A.1: semi dai segnalini mescolati; le prime 3 colonne delle radure sono il seme
    def suits(seed: int, random_suits: bool) -> np.ndarray:
        env = RootEnv(random_suits=random_suits)
        env.reset(seed=seed)
        return env.observe(env.agent_selection)["clearings"][:, :3]

    assert (suits(1, True).sum(axis=0) == 4).all()
    assert not np.array_equal(suits(1, True), suits(2, True))
    assert np.array_equal(suits(1, False), suits(2, False))


def test_three_factions_with_the_alliance():
    # T3.7: l'env accetta l'Alleanza (Law 8) come terza fazione
    env = RootEnv(factions=("marquise", "eyrie", "alliance"))
    api_test(env, num_cycles=1_000)
    finished = 0
    for seed in range(20):
        play_random_game(env, seed)
        finished += env.game.winner is not None
    assert finished > 10


def test_three_and_four_factions_with_the_vagabond():
    # T3.8: l'env accetta il Vagabondo (Law 9); a 4 giocatori la coalizione dà più vincitori
    for factions in (("marquise", "eyrie", "vagabond"), ("marquise", "eyrie", "alliance", "vagabond")):
        env = RootEnv(factions=factions)
        api_test(env, num_cycles=1_000)
        finished = 0
        for seed in range(10):
            play_random_game(env, seed)
            finished += env.game.winner is not None
            assert env.game.winner is None or env.game.winner in env.game.winners
        assert finished > 5


@pytest.mark.parametrize("faction", ["lizard", "riverfolk", "duchy", "corvid", "hundreds", "keepers"])
def test_expansion_factions_play_through_the_env(faction: str):
    # T3.9–T3.11: da sole e a un tavolo pieno
    for factions in (("marquise", faction), (faction, "eyrie", "alliance", "vagabond")):
        env = RootEnv(factions=factions)
        api_test(env, num_cycles=500)
        for seed in range(5):
            play_random_game(env, seed)


def test_adjacency_follows_opened_paths():
    """Law M.4.3: aprire un sentiero della Montagna cambia l'adiacenza che vede l'agente."""
    env = RootEnv(map_name="mountain")
    env.reset(seed=0)
    start = env.game.adjacency().copy()
    rng = np.random.default_rng(0)
    for agent in env.agent_iter():
        obs, _, terminated, truncated, _ = env.last()
        np.testing.assert_array_equal(obs["adjacency"], env.game.adjacency())
        if terminated or truncated:
            env.step(None)
            continue
        env.step(int(rng.choice(np.flatnonzero(obs["action_mask"]))))
    assert not np.array_equal(start, env.game.adjacency())
