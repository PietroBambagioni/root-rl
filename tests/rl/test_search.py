"""Ricerca al tavolo con rollout determinizzati (PLAN T4.5, `rl/search.py`)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import root_rs

from rl.search import SearchConfig, search_action

DATA = Path(__file__).resolve().parents[2] / "data"
FACTIONS = ["marquise", "eyrie", "alliance", "vagabond"]


class FakeGame:
    """Maschera e valori dei rollout fissati; registra le candidate passate ai rollout."""

    def __init__(self, mask: list[int], values: dict[int, float]) -> None:
        self.mask = np.array(mask, dtype=np.uint8)
        self.values = values
        self.calls: list[list[int]] = []

    def action_mask(self) -> np.ndarray:
        return self.mask

    def rollout_values(self, candidates: list[int], *_: Any) -> list[float]:
        self.calls.append(candidates)
        return [self.values[c] for c in candidates]


def test_search_picks_the_best_rollout_among_the_network_top_k() -> None:
    game = FakeGame([1, 1, 0, 1, 1], {0: 0.1, 1: 0.2, 3: 0.6, 4: 0.9})
    logits = np.array([3.0, 2.0, 9.0, 1.0, 0.5])  # 2 non è legale
    action = search_action(game, logits, SearchConfig(top_k=3), seed=0)
    assert game.calls == [[0, 1, 3]]  # la 4 è fuori dalle prime tre della rete
    assert action == 3


def test_search_ties_follow_the_network_and_a_single_move_needs_no_rollouts() -> None:
    game = FakeGame([1, 1, 1], {0: 0.5, 1: 0.5, 2: 0.5})
    assert search_action(game, np.array([0.0, 2.0, 1.0]), SearchConfig(), seed=0) == 1
    forced = FakeGame([0, 1, 0], {})
    assert search_action(forced, np.zeros(3), SearchConfig(), seed=0) == 1
    assert forced.calls == []
    top1 = FakeGame([1, 1], {})
    assert search_action(top1, np.array([0.0, 1.0]), SearchConfig(top_k=1), seed=0) == 1
    assert top1.calls == []


def test_search_overrides_the_network_only_beyond_the_margin() -> None:
    # con 32 rollout uno scarto di un paio di mondi è rumore: la mossa della rete resta
    logits = np.array([3.0, 2.0, 1.0])
    close = FakeGame([1, 1, 1], {0: 0.50, 1: 0.58, 2: 0.40})
    assert search_action(close, logits, SearchConfig(top_k=3), seed=0) == 0
    clear = FakeGame([1, 1, 1], {0: 0.50, 1: 0.65, 2: 0.40})
    assert search_action(clear, logits, SearchConfig(top_k=3), seed=0) == 1
    assert search_action(close, logits, SearchConfig(top_k=3, margin=0.0), seed=0) == 1


def _midgame(decisions: int) -> root_rs.Game:
    map_json = (DATA / "maps/fall.json").read_text()
    cards_json = (DATA / "cards/base.json").read_text()
    g = root_rs.Game(map_json, cards_json, FACTIONS, seed=3, random_suits=True)
    g.resolve_chances()
    ais = [root_rs.TuberAi("hard", seed=p) for p in range(4)]
    for _ in range(decisions):
        g.step(ais[g.decider].choose_action(g))
        g.resolve_chances()
    while int(g.action_mask().sum()) < 3:
        g.step(ais[g.decider].choose_action(g))
        g.resolve_chances()
    return g


def test_rollout_values_on_a_real_game_are_reproducible_win_shares() -> None:
    g = _midgame(150)
    cands = [int(i) for i in np.flatnonzero(g.action_mask())][:3]
    values = g.rollout_values(cands, 6, "hard", 1, 2)
    assert len(values) == 3 and all(0.0 <= v <= 1.0 for v in values)
    assert g.rollout_values(cands, 6, "hard", 1, 1) == values
    action = search_action(g, np.zeros(len(g.action_mask())), SearchConfig(rollouts=6), seed=1)
    assert g.action_mask()[action]


class CountingGame:
    """Partita vera che conta le chiamate ai rollout."""

    def __init__(self, game: root_rs.Game) -> None:
        self.game = game
        self.rollout_calls = 0

    def __getattr__(self, name: str) -> Any:
        return getattr(self.game, name)

    def rollout_values(self, *args: Any) -> list[float]:
        self.rollout_calls += 1
        return self.game.rollout_values(*args)


def test_search_policy_is_a_function_of_the_state_and_caches_it(tmp_path: Path) -> None:
    # il ponte rifà il piano dallo stesso stato finché lo specchio non avanza: stessa mossa,
    # senza rifare i rollout
    from dataclasses import asdict

    import torch

    from rl.ppo import Config, SelfPlay, make_model
    from rl.search import make_search_policy_fn

    cfg = Config(envs=1, hidden=16, factions=",".join(FACTIONS), random_suits=True)
    model = make_model(SelfPlay(cfg).games[0], cfg)
    torch.save({"model": model.state_dict(), "config": asdict(cfg), "iteration": 0}, tmp_path / "net.pt")
    search = SearchConfig(rollouts=4, top_k=3)
    policy = make_search_policy_fn(tmp_path / "net.pt", search, threads=1)
    game = CountingGame(_midgame(150))
    action = policy(game)
    assert game.action_mask()[action]
    clone = CountingGame(game.game.clone())
    assert policy(game) == policy(clone) == action
    assert game.rollout_calls == 1 and clone.rollout_calls == 0
    assert make_search_policy_fn(tmp_path / "net.pt", search, threads=1)(game.game.clone()) == action


def test_state_key_depends_on_the_paths_between_clearings() -> None:
    # l'osservazione conta i sentieri chiusi per radura ma non dice quali: senza l'adiacenza due
    # stati con sentieri diversi (Montagna, mappe diverse nella stessa cache) avrebbero la stessa chiave
    from rl.search import state_key

    g = _midgame(40)
    seat = g.decider
    obs, mask, adj = g.observe(seat), g.action_mask(), g.adjacency()
    other = adj.copy()
    other.flat[1] = 1.0 - other.flat[1]
    assert state_key(seat, obs, mask, adj) == state_key(seat, obs, mask, adj.copy())
    assert state_key(seat, obs, mask, adj) != state_key(seat, obs, mask, other)


def test_rollout_values_reject_illegal_candidates_and_bad_levels() -> None:
    g = _midgame(10)
    illegal = int(np.flatnonzero(g.action_mask() == 0)[0])
    with pytest.raises(ValueError):
        g.rollout_values([illegal], 2)
    with pytest.raises(ValueError):
        g.rollout_values([int(np.flatnonzero(g.action_mask())[0])], 2, "impossible")


def test_crn_paired_filter_accepts_consistent_gain_and_rejects_noisy_swing() -> None:
    class MatrixGame:
        def __init__(self, mat: list[list[float]]) -> None:
            self.mat = mat

        def action_mask(self) -> np.ndarray:
            return np.array([1, 1], dtype=np.uint8)

        def rollout_matrix(self, *_: Any) -> list[list[float]]:
            return self.mat

    logits = np.array([2.0, 1.0])
    # 16 mondi: +3/-0 (media diff = +0.1875, std bassa -> z > 1.8) => cambia mossa
    clean = MatrixGame([[0.0, 1.0]] * 3 + [[0.0, 0.0]] * 13)
    assert search_action(clean, logits, SearchConfig(rollouts=16, top_k=2, margin=0.1, crn_z=1.5), seed=0) == 1
    # 16 mondi: +9/-6 (stessa media diff = +0.1875, alta varianza -> z ≈ 0.76) => resta sulla rete
    noisy = MatrixGame([[0.0, 1.0]] * 9 + [[1.0, 0.0]] * 6 + [[0.0, 0.0]])
    assert search_action(noisy, logits, SearchConfig(rollouts=16, top_k=2, margin=0.1, crn_z=1.5), seed=0) == 0


def test_asymmetric_viewer_level_rollouts_work_and_are_deterministic() -> None:
    g = _midgame(80)
    cands = [int(i) for i in np.flatnonzero(g.action_mask())][:2]
    v1 = g.rollout_values(cands, 4, "easy", 7, 2, 5000, "hard")
    v2 = g.rollout_values(cands, 4, "easy", 7, 1, 5000, "hard")
    assert v1 == v2 and len(v1) == 2
    mat = g.rollout_matrix(cands, 4, "easy", 7, 2, 5000, "hard")
    assert len(mat) == 4 and np.allclose(np.mean(mat, axis=0), v1)


def test_search_passes_both_levels_to_the_rollouts() -> None:
    # gli avversari giocano a `level` (le IA del tavolo), il seggio di chi decide a `viewer_level`
    levels: list[tuple[str, str | None]] = []

    class LevelGame(FakeGame):
        def rollout_values(self, candidates: list[int], *args: Any) -> list[float]:
            levels.append((args[1], args[5] if len(args) > 5 else None))
            return super().rollout_values(candidates)

    game = LevelGame([1, 1], {0: 0.5, 1: 0.5})
    search_action(game, np.zeros(2), SearchConfig(level="easy", viewer_level="hard"), seed=0)
    search_action(game, np.zeros(2), SearchConfig(level="easy"), seed=0)
    assert levels == [("easy", "hard"), ("easy", None)]


def test_rollouts_play_the_opponents_at_another_level_than_the_viewer() -> None:
    g = _midgame(150)
    cands = [int(i) for i in np.flatnonzero(g.action_mask())][:3]
    hard = g.rollout_values(cands, 6, "hard", 1, 2)
    assert g.rollout_values(cands, 6, "hard", 1, 2, 5000, "hard") == hard
    easy = g.rollout_values(cands, 6, "easy", 1, 2, 5000, "hard")
    assert all(0.0 <= v <= 1.0 for v in easy) and easy != hard
    with pytest.raises(ValueError):
        g.rollout_values(cands, 2, "hard", 1, 1, 5000, "impossible")


# --- Rollout guidati dalla rete (T4.5, opzioni A/B) ---


def _drive_with_tuber(batch: Any, cands: list[int], seed: int) -> None:
    """Il nostro seggio giocato da `TuberAi` Hard seminate come in `rollout_matrix`."""
    ais = [root_rs.TuberAi("hard", root_rs.rollout_ai_seed(seed, s // len(cands), batch.viewer))
           for s in range(len(batch))]
    while True:
        batch.advance()
        waiting = batch.waiting()
        if not waiting:
            return
        batch.apply(waiting, [ais[s].choose_action(batch.game(s)) for s in waiting])


def test_rollout_batch_driven_by_the_same_tuber_ai_matches_rollout_matrix() -> None:
    g = _midgame(150)
    cands = [int(i) for i in np.flatnonzero(g.action_mask())][:3]
    batch = g.rollout_batch(cands, 4, "hard", 9, 2)
    assert len(batch) == 12 and batch.viewer == g.decider
    _drive_with_tuber(batch, cands, 9)
    assert batch.values() == g.rollout_matrix(cands, 4, "hard", 9, 2)


def test_rollout_batch_with_depth_stops_at_our_next_decisions() -> None:
    g = _midgame(150)
    cands = [int(i) for i in np.flatnonzero(g.action_mask())][:2]
    batch = g.rollout_batch(cands, 4, "hard", 9, 2, 5000, None, 1)
    _drive_with_tuber(batch, cands, 9)
    leaves = batch.leaves()
    assert leaves and all(batch.game(s).decider == batch.viewer for s in leaves)
    assert all(v is None for s in leaves for v in [batch.values()[s // 2][s % 2]])
    batch.playout_leaves()
    assert not batch.leaves() and all(0.0 <= v <= 1.0 for row in batch.values() for v in row)


def test_rollout_batch_rejects_bad_slots_and_actions() -> None:
    g = _midgame(150)
    cands = [int(i) for i in np.flatnonzero(g.action_mask())][:2]
    batch = g.rollout_batch(cands, 2, "hard", 1, 1)
    with pytest.raises(ValueError):
        batch.apply([0], [cands[0]])  # nessuno slot aspetta prima di advance
    batch.advance()
    slot = batch.waiting()[0]
    with pytest.raises(ValueError):
        batch.apply([slot], [])
    with pytest.raises(IndexError):
        batch.game(len(batch))
    with pytest.raises(ValueError):
        g.rollout_batch(cands, 2, "impossible")


def test_rollout_batch_with_caller_opponents_matches_rollout_matrix() -> None:
    # anche gli avversari guidati da fuori: con le stesse TuberAi, gli stessi rollout
    g = _midgame(150)
    cands = [int(i) for i in np.flatnonzero(g.action_mask())][:3]
    batch = g.rollout_batch(cands, 4, "hard", 9, 2, 5000, None, None, True)
    ais = [[root_rs.TuberAi("hard", root_rs.rollout_ai_seed(9, s // len(cands), p)) for p in range(4)]
           for s in range(len(batch))]
    seats: set[int] = set()
    while True:
        batch.advance()
        waiting = batch.waiting()
        if not waiting:
            break
        games = [batch.game(s) for s in waiting]
        seats |= {gm.decider for gm in games}
        batch.apply(waiting, [ais[s][gm.decider].choose_action(gm) for s, gm in zip(waiting, games)])
    assert seats == {0, 1, 2, 3}
    assert batch.values() == g.rollout_matrix(cands, 4, "hard", 9, 2)


def test_rollout_batch_from_a_later_world_repeats_those_rows_of_the_full_batch() -> None:
    # mondi a stadi (D11 in docs/decisioni.md): il lotto dei mondi 4..6 rigioca quelle righe del
    # lotto intero; le decisioni con una sola azione legale le applica il lotto, non il chiamante
    g = _midgame(150)
    cands = [int(i) for i in np.flatnonzero(g.action_mask())][:3]

    def drive(batch: Any, n_cands: int, first_world: int) -> list[list[float | None]]:
        ais = [[root_rs.TuberAi("hard", root_rs.rollout_ai_seed(9, first_world + s // n_cands, p))
                for p in range(4)] for s in range(len(batch))]
        while True:
            batch.advance()
            waiting = batch.waiting()
            if not waiting:
                return batch.values()
            games = [batch.game(s) for s in waiting]
            assert all(np.count_nonzero(gm.action_mask()) >= 2 for gm in games)
            batch.apply(waiting, [ais[s][gm.decider].choose_action(gm) for s, gm in zip(waiting, games)])

    full = drive(g.rollout_batch(cands, 6, "hard", 9, 2, 5000, None, None, True), 3, 0)
    part = drive(g.rollout_batch(cands[1:], 2, "hard", 9, 2, 5000, None, None, True, first_world=4), 2, 4)
    assert part == [row[1:] for row in full[4:6]]


def test_win_share_from_the_value_head() -> None:
    # G = +1 al vincitore, −1/(N−1) agli sconfitti: E[G] = V + Φ → p = ((N−1)·E[G] + 1)/N
    from rl.search import win_share

    assert np.allclose(win_share(np.array([1.0, -1 / 3, 0.0, 5.0, -5.0]), 4), [1.0, 0.0, 0.25, 1.0, 0.0])
    assert np.allclose(win_share(np.array([0.0]), 3), [1 / 3])


def test_search_config_rejects_bad_net_settings() -> None:
    with pytest.raises(ValueError):
        SearchConfig(viewer_policy="random")
    with pytest.raises(ValueError):
        SearchConfig(viewer_policy="net", depth=-1)
    with pytest.raises(ValueError):
        SearchConfig(viewer_policy="net", depth=1, lam=1.5)
    with pytest.raises(ValueError):
        SearchConfig(viewer_policy="tuber", depth=1)  # la profondità vale solo con la rete
    with pytest.raises(ValueError):
        SearchConfig(viewer_policy="net", opponent_policy="random")
    with pytest.raises(ValueError):
        SearchConfig(viewer_policy="tuber", opponent_policy="net")  # avversari-rete solo con la rete
    with pytest.raises(ValueError):
        SearchConfig(viewer_policy="net", depth=1, lam=0.5, opponent_policy="net")  # miscela λ: TuberAi
    with pytest.raises(ValueError):
        SearchConfig(viewer_policy="net", prune_z=-1.0)
    with pytest.raises(ValueError):
        SearchConfig(viewer_policy="tuber", prune_z=2.0)  # mondi a stadi solo con la rete
    with pytest.raises(ValueError):
        search_action(_midgame(150), np.zeros(3), SearchConfig(viewer_policy="net"), seed=0)  # serve la rete


@pytest.mark.parametrize("depth,lam,opponents,prune_z", [(0, 1.0, "tuber", 0.0), (1, 1.0, "tuber", 0.0),
                                                         (1, 0.5, "tuber", 0.0), (1, 1.0, "net", 0.0),
                                                         (1, 1.0, "net", 2.0)])
def test_search_with_the_network_in_our_seat_is_legal_and_deterministic(tmp_path: Path, depth: int, lam: float,
                                                                         opponents: str, prune_z: float) -> None:
    from dataclasses import asdict

    import torch

    from rl.ppo import Config, SelfPlay, make_model
    from rl.search import make_search_policy_fn

    cfg = Config(envs=1, hidden=16, factions=",".join(FACTIONS), random_suits=True)
    model = make_model(SelfPlay(cfg).games[0], cfg)
    torch.save({"model": model.state_dict(), "config": asdict(cfg), "iteration": 0}, tmp_path / "net.pt")
    search = SearchConfig(rollouts=2, top_k=2, viewer_policy="net", depth=depth, lam=lam, opponent_policy=opponents,
                          prune_z=prune_z)
    g = _midgame(150)
    action = make_search_policy_fn(tmp_path / "net.pt", search, threads=1)(g)
    assert g.action_mask()[action]
    assert make_search_policy_fn(tmp_path / "net.pt", search, threads=1)(g.clone()) == action


def test_staged_worlds_drop_the_alternatives_that_cannot_beat_the_margin(monkeypatch: pytest.MonkeyPatch) -> None:
    # mondi a stadi (D11 in docs/decisioni.md): 8 → 16 → 32 mondi; dopo ogni stadio esce
    # l'alternativa con media + 2·errore standard dello scarto appaiato con la mossa della rete <= margine
    from rl import search

    order = [1, 3, 2, 0]  # ordine della rete: colonna j della matrice = azione order[j]
    logits = np.array([0.0, 3.0, 1.0, 2.0])
    swing = np.r_[np.tile([0.5, -0.5], 4), np.full(8, -0.5), np.zeros(16)]  # alla pari su 8 mondi, sotto su 16
    mat = np.column_stack([np.full(32, 0.5), np.full(32, 0.1), np.full(32, 0.9), 0.5 + swing])
    calls: list[tuple[list[int], int, int | None]] = []

    def fake(_game: Any, cands: list[int], cfg: SearchConfig, *_: Any, first_world: int = 0,
             rollouts: int | None = None) -> np.ndarray:
        calls.append((cands, first_world, rollouts))
        n = cfg.rollouts if rollouts is None else rollouts
        return mat[first_world:first_world + n][:, [order.index(c) for c in cands]]

    monkeypatch.setattr(search, "net_rollout_matrix", fake)
    cfg = SearchConfig(rollouts=32, top_k=4, viewer_policy="net", margin=0.02, prune_z=2.0)
    game = FakeGame([1, 1, 1, 1], {})
    assert search_action(game, logits, cfg, seed=0, net=object()) == 2
    assert calls == [([1, 3, 2, 0], 0, 8), ([1, 2, 0], 8, 8), ([1, 2], 16, 16)]
    # se escono tutte le alternative resta la mossa della rete, senza giocare i mondi restanti
    mat[:, 2] = 0.1
    calls.clear()
    assert search_action(game, logits, cfg, seed=0, net=object()) == 1
    assert calls == [([1, 3, 2, 0], 0, 8), ([1, 0], 8, 8)]


def test_net_rollout_matrix_from_a_later_world_repeats_those_rows_of_the_full_matrix() -> None:
    import torch

    from rl.ppo import Config, SelfPlay, make_model
    from rl.search import NetEvaluator, net_rollout_matrix

    torch.manual_seed(0)
    cfg = Config(envs=1, hidden=16, factions=",".join(FACTIONS), random_suits=True)
    net = NetEvaluator(make_model(SelfPlay(cfg).games[0], cfg).eval(), cfg.shaping)
    search = SearchConfig(rollouts=6, top_k=3, viewer_policy="net", depth=1, opponent_policy="net")
    g = _midgame(150)
    cands = [int(i) for i in np.flatnonzero(g.action_mask())][:3]
    full = net_rollout_matrix(g, cands, search, 7, net)
    part = net_rollout_matrix(g, cands[1:], search, 7, net, first_world=4, rollouts=2)
    np.testing.assert_allclose(part, full[4:, 1:], rtol=0.0, atol=1e-6)
