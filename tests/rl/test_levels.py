"""Livelli di forza ed Elo a tavoli misti da 4 (PLAN T4.5, `rl/levels.py`)."""
from __future__ import annotations

import itertools
import math
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import root_rs

from rl.levels import (
    PlayerSpec,
    elo_from_games,
    elo_report,
    faction_elo_from_games,
    faction_elo_report,
    load_player,
    pairs_from_winners,
    play_tables,
    schedule,
)

DATA = Path(__file__).resolve().parents[2] / "data"
FACTIONS = ["marquise", "eyrie", "alliance", "vagabond"]


def test_the_winner_beats_each_loser_and_a_coalition_has_two_winners() -> None:
    # players[p] = giocatore del pool al seggio p
    assert sorted(pairs_from_winners((5, 2, 7, 0), [1])) == [(2, 0), (2, 5), (2, 7)]
    # Law 9.2.8: in Coalizione vincono il Vagabondo e il partner, nessun confronto fra loro
    assert sorted(pairs_from_winners((5, 2, 7, 0), [0, 3])) == [(0, 2), (0, 7), (5, 2), (5, 7)]
    assert pairs_from_winners((5, 2, 7, 0), []) == []  # troncata: nessuna informazione


def test_with_four_players_factions_and_vagabond_characters_are_balanced() -> None:
    tables = schedule(pool=4, games=36, seed=10)
    assert [t.game for t in tables] == list(range(36)) and len({t.seed for t in tables}) == 36
    faction_of: Counter[tuple[int, int]] = Counter()
    vagabond: Counter[tuple[int, int]] = Counter()
    for t in tables:
        assert sorted(t.players) == [0, 1, 2, 3] and sorted(t.order) == [0, 1, 2, 3]
        for seat, player in enumerate(t.players):
            faction_of[player, t.order[seat]] += 1
            if t.order[seat] == FACTIONS.index("vagabond"):
                vagabond[player, t.character] += 1
    assert set(faction_of.values()) == {9} and len(faction_of) == 16
    assert set(vagabond.values()) == {1} and len(vagabond) == 36  # ogni personaggio una volta a testa
    assert len({t.order for t in tables}) > 1  # ordine di turno casuale (Law 5.1.1)
    assert schedule(pool=4, games=36, seed=10) == tables


def test_every_two_players_meet_with_every_pair_of_factions() -> None:
    # con le sole rotazioni cicliche due giocatori della stessa quaterna avevano sempre la stessa
    # distanza di fazione (4 coppie ordinate su 12): l'Elo dipendeva dall'ordine del pool
    for pool, games in ((4, 24), (5, 120)):
        seen: Counter[tuple[int, int, int, int]] = Counter()
        for t in schedule(pool=pool, games=games, seed=3):
            faction = {player: t.order[seat] for seat, player in enumerate(t.players)}
            for a, b in itertools.permutations(t.players, 2):
                seen[a, b, faction[a], faction[b]] += 1
        pairs = {(a, b) for a, b, _, _ in seen}
        assert len(pairs) == pool * (pool - 1) and len(seen) == 12 * len(pairs)  # 12 coppie di fazioni
        # ogni quaterna fa le 24 assegnazioni: 2 per coppia di fazioni, in ogni quaterna con a e b
        assert set(seen.values()) == {2 * math.comb(pool - 2, 2)}


def test_with_more_than_four_players_every_foursome_plays_every_faction() -> None:
    tables = schedule(pool=5, games=40, seed=0)
    seen: Counter[tuple[tuple[int, ...], int, int]] = Counter()
    for t in tables:
        for seat, player in enumerate(t.players):
            seen[tuple(sorted(t.players)), player, t.order[seat]] += 1
    assert len({k[0] for k in seen}) == 5  # le 5 quaterne possibili
    assert set(seen.values()) == {2}  # 40 partite = 2 giri di 5 quaterne × 4 assegnazioni


def _plackett_luce_games(ratings: np.ndarray, games: int, seed: int) -> list[tuple[tuple[int, ...], list[int]]]:
    """Partite simulate: P(vince i) ∝ 10^(Elo_i / 400), tavoli dalla `schedule`."""
    rng = np.random.default_rng(seed)
    out = []
    for t in schedule(pool=len(ratings), games=games, seed=seed):
        w = 10 ** (ratings[list(t.players)] / 400)
        out.append((t.players, [int(rng.choice(4, p=w / w.sum()))]))
    return out


def test_elo_recovers_plackett_luce_ratings_with_a_bootstrap_interval() -> None:
    # scala stretta: un'ancora che vince di rado (~2% a 600 punti di distanza) rende incerto
    # l'Elo di tutti rispetto a lei, non le differenze fra gli altri
    truth = np.array([0.0, 150.0, 300.0, 450.0])
    games = _plackett_luce_games(truth, 4000, seed=1)
    elo = elo_from_games(4, games, anchor=0)
    assert np.allclose(elo, truth, atol=60)
    rep = elo_report(["ancora", "a", "b", "c"], games, anchor=0, samples=100, seed=0)
    assert rep["elo"]["ancora"] == 0.0
    for name, true in zip(["a", "b", "c"], truth[1:]):
        lo, hi = rep["ci95"][name]
        # tre intervalli al 95% ne mancano uno per caso in circa un seme su sette: il valore vero
        # deve stare nell'intervallo al 99% (stessa forma, ampiezza × 2,576 / 1,96)
        widen = (hi - lo) * (2.576 / 1.96 - 1.0) / 2.0
        assert lo <= rep["elo"][name] <= hi and lo - widen < true < hi + widen
    assert rep["wins"]["c"]["a"] > rep["wins"]["a"]["c"] > 0


def _plackett_luce_faction_games(ratings: np.ndarray, effects: np.ndarray, games: int,
                                 seed: int) -> list[tuple[tuple[int, ...], tuple[int, ...], list[int]]]:
    """Partite simulate con un effetto per fazione: P(vince il seggio s) ∝ 10^((Elo + effetto) / 400)."""
    rng = np.random.default_rng(seed)
    out = []
    for t in schedule(pool=len(ratings), games=games, seed=seed):
        w = 10 ** ((ratings[list(t.players)] + effects[list(t.order)]) / 400)
        out.append((t.players, t.order, [int(rng.choice(4, p=w / w.sum()))]))
    return out


def test_faction_elo_recovers_player_ratings_and_faction_effects() -> None:
    # effetti come quelli misurati (Alleanza circa +130, Vagabondo circa −200), a somma zero
    truth = np.array([0.0, 150.0, 300.0, 450.0])
    effects = np.array([40.0, 30.0, 130.0, -200.0])
    games = _plackett_luce_faction_games(truth, effects, 4000, seed=2)
    elo, fx = faction_elo_from_games(4, games, anchor=0)
    assert np.allclose(elo, truth, atol=60) and np.allclose(fx, effects, atol=40)
    rep = faction_elo_report(["ancora", "a", "b", "c"], FACTIONS, games, anchor=0, samples=100, seed=0)
    assert rep["elo"]["ancora"] == 0.0 and abs(sum(rep["factions"].values())) < 1e-6
    for name, true in zip(["a", "b", "c"], truth[1:]):
        lo, hi = rep["ci95"][name]
        widen = (hi - lo) * (2.576 / 1.96 - 1.0) / 2.0  # intervallo al 99%, come per Bradley–Terry
        assert lo <= rep["elo"][name] <= hi and lo - widen < true < hi + widen
    d, lo, hi = rep["diff"]["c - a"]
    assert lo <= d <= hi and np.isclose(d, rep["elo"]["c"] - rep["elo"]["a"])
    assert all(lo <= rep["factions"][f] <= hi for f, (lo, hi) in rep["factions_ci95"].items())


def test_faction_elo_counts_a_coalition_as_half_a_win_for_each_winner() -> None:
    # Law 9.2.8: due Coalizioni vinte dai seggi 0 e 2 valgono quanto una vittoria del seggio 0 e una del
    # seggio 2; le partite troncate (nessun vincitore) non contano
    tables = [(t.players, t.order) for t in schedule(pool=5, games=40, seed=3)]
    coalition = [(p, o, [0, 2]) for p, o in tables for _ in range(2)]
    alone = [(p, o, [w]) for p, o in tables for w in (0, 2)] + [(tables[0][0], tables[0][1], [])]
    for a, b in zip(faction_elo_from_games(5, coalition, anchor=1), faction_elo_from_games(5, alone, anchor=1)):
        assert np.allclose(a, b)


def test_player_spec_validation() -> None:
    PlayerSpec("ancora", tuber="hard")
    PlayerSpec("rete", checkpoint="x.pt", temperature=0.5)
    with pytest.raises(ValueError):
        PlayerSpec("niente")  # serve un checkpoint o un livello di TuberAi
    with pytest.raises(ValueError):
        PlayerSpec("tutti e due", tuber="hard", checkpoint="x.pt")
    with pytest.raises(ValueError):
        PlayerSpec("t", tuber="impossibile")
    with pytest.raises(ValueError):
        PlayerSpec("t", checkpoint="x.pt", temperature=-1.0)
    with pytest.raises(ValueError):
        PlayerSpec("t", checkpoint="x.pt", temperature=1.0, search={"rollouts": 2})  # ricerca solo greedy
    with pytest.raises(ValueError):
        PlayerSpec("t", tuber="hard", search={"rollouts": 2})


def _tiny_checkpoint(tmp_path: Path) -> Path:
    import torch

    from rl.ppo import Config, SelfPlay, make_model

    cfg = Config(envs=1, hidden=16, factions=",".join(FACTIONS), random_suits=True)
    model = make_model(SelfPlay(cfg).games[0], cfg)
    torch.save({"model": model.state_dict(), "config": asdict(cfg), "iteration": 0}, tmp_path / "net.pt")
    return tmp_path / "net.pt"


def _midgame() -> root_rs.Game:
    g = root_rs.Game((DATA / "maps/fall.json").read_text(), (DATA / "cards/base.json").read_text(), FACTIONS,
                     seed=3, random_suits=True)
    g.resolve_chances()
    ais = [root_rs.TuberAi("hard", seed=p) for p in range(4)]
    for _ in range(120):
        g.step(ais[g.decider].choose_action(g))
        g.resolve_chances()
    while int(g.action_mask().sum()) < 3:
        g.step(ais[g.decider].choose_action(g))
        g.resolve_chances()
    return g


def test_a_network_with_temperature_plays_legal_seeded_moves(tmp_path: Path) -> None:
    ckpt = str(_tiny_checkpoint(tmp_path))
    g = _midgame()
    greedy = load_player(PlayerSpec("greedy", checkpoint=ckpt))
    hot = load_player(PlayerSpec("hot", checkpoint=ckpt, temperature=5.0))
    assert greedy(0)(g) == greedy(1)(g)  # l'azione più probabile non dipende dal seed
    moves = [hot(seed)(g) for seed in range(30)]
    assert all(g.action_mask()[a] for a in moves) and len(set(moves)) > 1
    assert [hot(seed)(g) for seed in range(30)] == moves


def test_mixed_tables_are_deterministic_and_record_the_winners(tmp_path: Path) -> None:
    ckpt = str(_tiny_checkpoint(tmp_path))
    specs = [
        PlayerSpec("tuber_easy", tuber="easy"),
        PlayerSpec("tuber_hard", tuber="hard"),
        PlayerSpec("rete", checkpoint=ckpt),
        PlayerSpec("rete_ricerca", checkpoint=ckpt, search={"rollouts": 2, "top_k": 2, "viewer_policy": "net",
                                                             "depth": 1}),
    ]
    tables = schedule(pool=4, games=4, seed=5)
    records = play_tables(specs, tables, max_decisions=400, workers=1)
    assert [r["game"] for r in records] == [0, 1, 2, 3]
    for r, t in zip(records, tables):
        assert r["players"] == list(t.players) and r["order"] == list(t.order)
        assert r["truncated"] == (not r["winners"]) and set(r["winners"]) <= {0, 1, 2, 3}  # seggi
        assert r["decisions"] <= 400

    def strip(rs: list[dict]) -> list[dict]:
        return [{k: v for k, v in r.items() if k != "seconds"} for r in rs]

    assert strip(play_tables(specs, tables, max_decisions=400, workers=1)) == strip(records)
