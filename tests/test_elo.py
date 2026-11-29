"""Curva Elo dei checkpoint (T4.3): stima di massima verosimiglianza, partite bilanciate, torneo."""
import json

import numpy as np

from rl.baselines import greedy_bot, random_bot
from rl.elo import fit_elo, match, run_elo, spearman
from rl.ppo import Config, train


def test_fit_elo_recovers_known_ratings():
    true = np.array([0.0, 200.0, 400.0, 350.0])
    results = []
    for a in range(4):
        for b in range(a + 1, 4):
            p = 1 / (1 + 10 ** ((true[b] - true[a]) / 400))
            results.append((a, b, 10_000 * p, 10_000))
    assert np.allclose(fit_elo(4, results), true, atol=5)


def test_a_clean_sweep_gives_a_finite_rating():
    elo = fit_elo(2, [(1, 0, 20.0, 20)])
    assert elo[0] == 0 and 300 < elo[1] < 1000


def test_spearman_measures_monotonic_growth():
    x = np.arange(5)
    assert np.isclose(spearman(x, x ** 2), 1.0) and np.isclose(spearman(x, -x), -1.0)


def test_greedy_beats_random_in_balanced_matches():
    cfg = Config(factions="marquise,eyrie")
    score = match(greedy_bot, random_bot, 8, cfg, seed=0)
    assert len(score) == 2 and all(0 <= s <= 4 for s in score) and sum(score) >= 6


def test_tournament_on_a_run(tmp_path):
    cfg = Config(factions="marquise,eyrie", envs=4, steps=32, iterations=3, minibatches=2, hidden=16,
                 eval_games=1, save_every=1,
                 max_decisions=300)
    train(cfg, tmp_path)
    out = run_elo(tmp_path, games=4)
    assert out["players"] == ["random", "greedy", "it00001", "it00002", "it00003"]
    assert out["elo"][0] == 0 and out["iterations"] == [1, 2, 3]
    # ogni checkpoint contro Random, Greedy e i due precedenti
    pairs = {(a, b) for a, b, _ in out["results"]}
    assert ("it00003", "it00001") in pairs and ("it00003", "greedy") in pairs and len(pairs) == 2 + 3 + 4
    assert json.loads((tmp_path / "elo.json").read_text()) == out
    # per fazione: un Elo da Marquise e uno da Eyrie per giocatore, ancora Random da Marquise
    assert len(out["elo_by_faction"]) == 5 and out["elo_by_faction"][0][0] == 0
    assert len(out["spearman_by_faction"]) == 2


def test_faction_ratings_absorb_the_faction_advantage():
    # A e B identici, ma la fazione 0 vince il 75% delle partite: l'Elo da fazione 0 è più alto,
    # quello complessivo resta pari
    results = [(0, 3, 750.0, 1000), (2, 1, 750.0, 1000)]  # giocatore = 2 * bot + fazione
    elo = fit_elo(4, results)
    assert np.isclose(elo[0] - elo[3], 191, atol=5) and np.isclose(elo[2] - elo[1], 191, atol=5)
