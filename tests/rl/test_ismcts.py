"""Ricerca ad albero sul nostro turno (PLAN T4.5, opzione C, `rl/ismcts.py`)."""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import root_rs

from rl.ismcts import PRIOR_MIX, MctsConfig, Node, expand, ismcts_search, make_mcts_policy_fn
from rl.search import NetEvaluator

DATA = Path(__file__).resolve().parents[2] / "data"
FACTIONS = ["marquise", "eyrie", "alliance", "vagabond"]


def _midgame(decisions: int) -> root_rs.Game:
    g = root_rs.Game((DATA / "maps/fall.json").read_text(), (DATA / "cards/base.json").read_text(), FACTIONS,
                     seed=3, random_suits=True)
    g.resolve_chances()
    ais = [root_rs.TuberAi("hard", seed=p) for p in range(4)]
    for _ in range(decisions):
        g.step(ais[g.decider].choose_action(g))
        g.resolve_chances()
    while int(g.action_mask().sum()) < 3:
        g.step(ais[g.decider].choose_action(g))
        g.resolve_chances()
    return g


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory: pytest.TempPathFactory) -> Path:
    import torch

    from rl.ppo import Config, SelfPlay, make_model

    cfg = Config(envs=1, hidden=16, factions=",".join(FACTIONS), random_suits=True)
    model = make_model(SelfPlay(cfg).games[0], cfg)
    path = tmp_path_factory.mktemp("ismcts") / "net.pt"
    torch.save({"model": model.state_dict(), "config": asdict(cfg), "iteration": 0}, path)
    return path


@pytest.fixture(scope="module")
def net(checkpoint: Path) -> NetEvaluator:
    from rl.ppo import load

    model, cfg = load(checkpoint)
    model.eval()
    return NetEvaluator(model, cfg.shaping)


def test_puct_follows_the_prior_until_the_values_disagree() -> None:
    node = Node(np.array([3, 7, 9]), np.array([0.7, 0.2, 0.1]), value=0.5)
    mask = np.ones(10, dtype=np.uint8)
    assert node.actions[node.select(mask, 1.0)] == 3  # nessuna visita: vince il prior
    node.n[:] = [10, 0, 0]
    node.w[:] = [1.0, 0.0, 0.0]  # la prima vale 0,1: si prova la seconda
    assert node.actions[node.select(mask, 1.0)] == 7
    mask[7] = 0
    assert node.actions[node.select(mask, 1.0)] == 9  # solo azioni legali in questo mondo
    mask[:] = 0
    assert node.select(mask, 1.0) == -1


def test_expanded_children_are_the_likeliest_legal_actions_with_a_floor_on_the_prior() -> None:
    logits = np.array([9.0, 30.0, 1.0, 0.0, 2.0, 25.0])  # la rete è quasi certa dell'azione 1
    mask = np.array([1, 1, 1, 0, 1, 0], dtype=np.uint8)
    node = expand(logits, mask, value=0.3, max_children=3)
    assert node.actions.tolist() == [1, 0, 4] and node.value == 0.3
    assert np.isclose(node.prior.sum(), 1.0) and node.prior.min() >= PRIOR_MIX / 3 - 1e-12
    assert node.prior[0] > 0.8


def test_config_validation() -> None:
    for bad in ({"simulations": 0}, {"batch": 0}, {"worlds": 0}, {"max_children": 0}, {"c_puct": 0.0},
                {"opponent_policy": "random"}):
        with pytest.raises(ValueError):
            MctsConfig(**bad)


@pytest.mark.parametrize("opponents", ["tuber", "net"])
def test_every_simulation_ends_on_a_legal_root_action(net: NetEvaluator, opponents: str) -> None:
    g = _midgame(150)
    cfg = MctsConfig(simulations=40, batch=16, worlds=8, threads=1, opponent_policy=opponents)
    action, root, stats = ismcts_search(g, net, cfg, seed=3)
    assert root.n.sum() == 40 and sum(stats.values()) == 40
    assert all(g.action_mask()[a] for a in root.actions) and action == root.actions[np.argmax(root.n)]
    assert stats["rollout"] + stats["terminal"] > 0  # qualche simulazione arriva a fine turno


def test_search_is_deterministic_and_ignores_the_hidden_information(net: NetEvaluator) -> None:
    g = _midgame(150)
    cfg = MctsConfig(simulations=32, batch=8, worlds=4, threads=1)
    action, root, _ = ismcts_search(g, net, cfg, seed=11)
    other_world = g.determinize(g.decider, 99)  # stesse informazioni per chi decide, mani altrui diverse
    for again in (g.clone(), other_world):
        a, r, _ = ismcts_search(again, net, cfg, seed=11)
        assert a == action and np.array_equal(r.n, root.n) and np.allclose(r.w, root.w)


def test_policy_fn_plays_legal_cached_moves(checkpoint: Path) -> None:
    g = _midgame(150)
    act = make_mcts_policy_fn(checkpoint, MctsConfig(simulations=16, batch=8, worlds=4, threads=1))
    action = act(g)
    assert g.action_mask()[action] and act(g.clone()) == action
