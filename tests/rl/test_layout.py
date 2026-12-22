"""Reti e campioni salvati con una codifica più piccola si adattano per nome (rl/layout.py)."""
from __future__ import annotations

import json
from dataclasses import asdict

import numpy as np
import pytest
import root_rs
import torch

from rl import layout
from rl.bc import _load_shard
from rl.env import DATA
from rl.layout import adapt_columns, adapt_state, base_layout, current_layout
from rl.ppo import FACTIONS, Config, Policy, PolicyV2, checkpoint, load, make_model, new_game


def _game(seed: int = 0) -> root_rs.Game:
    return new_game((DATA / "maps" / "fall.json").read_text(), (DATA / "cards" / "base.json").read_text(), seed)


def _older(names: list[str], rng: np.random.Generator) -> list[str]:
    """Una disposizione più vecchia: qualche voce non c'era ancora, le altre in un altro ordine."""
    return [names[i] for i in rng.permutation(len(names))[: len(names) - 7]]


def _older_state(state: dict[str, torch.Tensor], old: layout.Layout) -> dict[str, torch.Tensor]:
    new = current_layout()
    out = dict(state)
    for key, weight in state.items():
        for pattern, axis, part in layout._LAYERS:
            if pattern.search(key):
                out[key] = weight.index_select(axis, torch.tensor([new[part].index(n) for n in old[part]]))
    return out


def test_layout_has_one_unique_name_per_entry() -> None:
    game, names = _game(), current_layout()
    clearings, global_ = game.observe(0)
    assert len(names["clearings"]) == clearings.shape[1]
    assert len(names["global"]) == len(global_) == game.global_features
    assert len(names["actions"]) == game.action_space_size
    for part in names.values():
        assert len(set(part)) == len(part)


def test_the_base_layout_only_grows() -> None:
    # i nomi non spariscono, e le azioni si aggiungono in coda: gli indici salvati nelle partite
    # registrate e negli shard restano validi
    base, current = base_layout(), current_layout()
    for part in base:
        assert set(base[part]) <= set(current[part])
    assert current["actions"][: len(base["actions"])] == base["actions"]


@pytest.mark.parametrize("config", [
    Config(hidden=16),
    Config(hidden=16, faction_nets=True),
    Config(hidden=16, faction_heads=True),
    Config(hidden=16, arch="v2", gnn_rounds=2),
])
def test_an_older_network_plays_the_same_after_adapting(config: Config) -> None:
    rng = np.random.default_rng(0)
    old = {part: _older(names, rng) for part, names in current_layout().items()}
    game = _game()
    model = make_model(game, config)
    # la rete attesa ignora le voci che la disposizione vecchia non aveva
    expected = model.state_dict()
    for key, weight in expected.items():
        for pattern, axis, part in layout._LAYERS:
            if pattern.search(key):
                new = [i for i, n in enumerate(current_layout()[part]) if n not in set(old[part])]
                weight.index_fill_(axis, torch.tensor(new), 0.0)
    adapted = adapt_state(_older_state(expected, old), old)
    assert adapted.keys() == expected.keys()
    for key, weight in expected.items():
        assert torch.equal(adapted[key], weight), key


def test_adapted_columns_follow_their_names() -> None:
    names = current_layout()["global"]
    old = {"global": [names[5], names[2]]}
    out = adapt_columns(np.array([[7.0, 9.0]], dtype=np.float16), "global", old)
    assert out.dtype == np.float16 and out.shape == (1, len(names))
    assert out[0, 5] == 7.0 and out[0, 2] == 9.0 and out.sum() == 16.0


def test_a_name_missing_from_the_engine_is_an_error() -> None:
    n = len(current_layout()["actions"])
    with pytest.raises(ValueError, match="sparite dal motore: \\['button:Ballo'\\]"):
        adapt_columns(np.zeros((1, n + 1)), "actions", {"actions": [*current_layout()["actions"], "button:Ballo"]})


def test_checkpoints_carry_their_layout_and_reload(tmp_path) -> None:
    cfg = Config(hidden=16)
    model = make_model(_game(), cfg)
    ckpt = checkpoint(model, cfg, 3)
    assert ckpt["layout"] == current_layout() and ckpt["config"] == asdict(cfg) and ckpt["iteration"] == 3
    torch.save(ckpt, tmp_path / "x.pt")
    loaded, _ = load(tmp_path / "x.pt")
    for a, b in zip(model.parameters(), loaded.parameters()):
        assert torch.equal(a, b)


@pytest.mark.parametrize("arch", ["v1", "v2"])
def test_a_checkpoint_of_the_base_engine_loads(tmp_path, arch: str) -> None:
    # senza la chiave "layout", come i checkpoint di prima delle fazioni di espansione
    cfg = Config(hidden=16, arch=arch)
    base = base_layout()
    state = _older_state(make_model(_game(), cfg).state_dict(), base)
    torch.save({"model": state, "config": asdict(cfg), "iteration": 1}, tmp_path / "old.pt")
    loaded, _ = load(tmp_path / "old.pt")
    assert isinstance(loaded, PolicyV2 if arch == "v2" else Policy)
    action = loaded.logits[0] if arch == "v1" else loaded.logits
    key = "logits.0.bias" if arch == "v1" else "logits.bias"
    assert torch.equal(action.bias[: len(base["actions"])], state[key])


def test_a_shard_of_the_base_engine_loads(tmp_path) -> None:
    base, n = base_layout(), 3
    rng = np.random.default_rng(1)
    clearings = rng.random((n, root_rs.Game.MAX_NODES, len(base["clearings"]))).astype(np.float16)
    global_ = rng.random((n, len(base["global"]))).astype(np.float16)
    mask = np.ones((n, len(base["actions"])), np.uint8)
    np.savez(tmp_path / "s.npz", clearings=clearings, global_=global_, mask=mask,
             action=np.arange(n), faction=np.zeros(n, np.uint8))
    c, g, m, a, _ = _load_shard(tmp_path / "s.npz")
    now = current_layout()
    assert c.shape[-1] == len(now["clearings"]) and m.shape[-1] == len(now["actions"])
    where = now["global"].index(base["global"][-1])
    assert np.array_equal(g[:, where], global_[:, -1]) and np.array_equal(a, np.arange(n))
    assert m[:, : len(base["actions"])].all() and not m[:, len(base["actions"]):].any()


def test_base_layout_is_sorted_json() -> None:
    assert list(json.loads(layout.BASE_LAYOUT_PATH.read_text())) == ["clearings", "global", "actions"]
    assert len(FACTIONS) == 4
