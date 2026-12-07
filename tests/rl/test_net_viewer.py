"""Test per il visualizzatore 3D di neuroni, pesi e attivazioni della policy (tools/training/net_viewer.py)."""
from __future__ import annotations

import base64
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import root_rs
import torch

import tools.training.net_viewer as net_viewer
from rl.env import DATA
from rl.ppo import FACTIONS, FactionNets, make_policy, new_game, tensors
from tools.training.net_viewer import grid_slots, layer_activations, main as net_viewer_main


def _game() -> root_rs.Game:
    return new_game((DATA / "maps" / "fall.json").read_text(), (DATA / "cards" / "base.json").read_text(), 3)


def _payload(html: str) -> dict:
    tag = '<script type="application/json" id="net-data">'
    start = html.index(tag) + len(tag)
    return json.loads(html[start:html.index("</script>", start)])


def _decode(edge: dict) -> np.ndarray:
    return np.frombuffer(base64.b64decode(edge["w"]), dtype="<f4").reshape(edge["rows"], edge["cols"])


def _checkpoint(tmp_path: Path) -> tuple[torch.nn.Module, Path]:
    torch.manual_seed(0)
    model = make_policy(_game(), hidden=8)
    ckpt = tmp_path / "net.pt"
    torch.save({"model": model.state_dict(), "config": {}, "iteration": 7}, ckpt)
    return model, ckpt


def test_grid_slots_is_a_permutation_that_groups_similar_profiles() -> None:
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=40), rng.normal(size=40)
    profile = np.stack([a + 0.01 * rng.normal(size=40) for _ in range(8)] + [b + 0.01 * rng.normal(size=40) for _ in range(8)])
    slots = grid_slots(profile)
    assert sorted(slots) == list(range(16))
    cols = [s % 4 for s in slots]  # griglia 4×4: la prima componente separa i due gruppi in colonne diverse
    assert set(cols[:8]).isdisjoint(cols[8:])


def test_layer_activations_match_policy_forward() -> None:
    game = _game()
    model = make_policy(game, hidden=8)
    clearings, global_, mask, adj = tensors([game.observe(game.decider)], [game.action_mask()], [game.adjacency()])
    with torch.no_grad():
        acts = layer_activations(model, clearings, global_, adj)
        logits, value = model(clearings, global_, mask, adj)
    c, n = root_rs.Game.CLEARING_ACTIONS, root_rs.Game.MAX_NODES
    legal = mask[0]
    raw = torch.cat([acts["logits"][0, :c], acts["clearing_out"][0, :, 0], acts["logits"][0, c + n:]])
    torch.testing.assert_close(raw[legal], logits[0][legal])
    torch.testing.assert_close(acts["value"][:, 0], value)


def test_net_viewer_covers_every_weight_with_consistent_shapes(tmp_path: Path) -> None:
    model, ckpt = _checkpoint(tmp_path)
    out = tmp_path / "net.html"

    net_viewer_main([str(ckpt), "-o", str(out)])
    data = _payload(out.read_text(encoding="utf-8"))

    layers = {layer["id"]: layer for layer in data["layers"]}
    assert data["iteration"] == 7 and data["states"] is None
    for layer in data["layers"]:
        assert sorted(layer["slot"]) == list(range(layer["n"]))
    for edge in data["edges"]:
        assert edge["rows"] == layers[edge["dst"]]["n"] and edge["cols"] == layers[edge["src"]]["n"]

    # ogni peso addestrabile (matrici e bias, escluso il buffer `adj`) compare una e una sola volta
    shown = sum(e["rows"] * e["cols"] for e in data["edges"] if not e["fixed"])
    shown += sum(len(layer["bias"]) for layer in data["layers"] if layer["bias"] is not None)
    assert shown == sum(p.numel() for p in model.parameters())

    sd = model.state_dict()
    embed = next(e for e in data["edges"] if e["name"].startswith("embed"))
    np.testing.assert_array_equal(_decode(embed), sd["embed.weight"].numpy())
    from_glob = next(e for e in data["edges"] if e["src"] == "glob" and e["dst"] == "trunk1")
    np.testing.assert_array_equal(_decode(from_glob), sd["trunk.0.weight"].numpy()[:, 16:])
    assert layers["logits"]["labels"] == list(_game().action_names)


def test_net_viewer_replays_recorded_games_into_activations(tmp_path: Path) -> None:
    model, ckpt = _checkpoint(tmp_path)
    game, rng, steps = _game(), np.random.default_rng(1), []
    for _ in range(40):
        action = int(rng.choice(np.flatnonzero(game.action_mask())))
        steps.append({"action": action, "learner": game.decider == 0})
        game.step(action)
        game.resolve_chances()
    (tmp_path / "games").mkdir()
    record = {"map_name": "fall", "factions": list(FACTIONS), "seed": 3, "random_suits": False,
              "learner_seat": 0, "steps": steps}
    (tmp_path / "games" / "it00001_0.json").write_text(json.dumps(record))
    out = tmp_path / "net.html"

    net_viewer_main([str(ckpt), "-o", str(out), "--games", "1"])
    data = _payload(out.read_text(encoding="utf-8"))

    states = data["states"]
    assert len(states["list"]) == sum(s["learner"] for s in steps) > 0
    assert {s["faction"] for s in states["list"]} == {FACTIONS[0]}
    assert states["clearings"] == root_rs.Game.MAX_NODES
    stride = sum(L["n"] * (states["clearings"] if L["per_clearing"] else 1) for L in data["layers"])
    acts = np.frombuffer(base64.b64decode(states["acts"]), dtype="<f2").reshape(len(states["list"]), stride)
    offset = sum(L["n"] * (states["clearings"] if L["per_clearing"] else 1)
                 for L in data["layers"][:[L["id"] for L in data["layers"]].index("value")])
    np.testing.assert_allclose(acts[:, offset], [s["value"] for s in states["list"]], atol=1e-2)
    first = states["list"][0]
    # probabilità arrotondate a 4 decimali: la somma delle 5 migliori può superare 1 di 5 × 0,00005
    assert first["action"] in first["legal"] and 0 < sum(p for _, p in first["top"]) <= 1 + 5 * 5e-5


def test_net_viewer_replays_each_game_with_its_sympathy_vp_rule(monkeypatch: pytest.MonkeyPatch) -> None:
    # T4.10: una partita valutata con i punti Simpatia del gioco digitale si rigioca con la stessa
    # regola, o i punti mostrati e la fine a 30 punti cambiano; i record senza la chiave sono di
    # prima e seguono la Law 8.4.2.III
    seen: list[bool] = []

    def spy(*args: Any, **kwargs: Any) -> root_rs.Game:
        g = new_game(*args, **kwargs)
        seen.append(g.digital_sympathy_vp)
        return g

    monkeypatch.setattr(net_viewer, "new_game", spy)
    game = _game()
    record = {"map_name": "fall", "factions": list(FACTIONS), "seed": 3, "random_suits": False,
              "learner_seat": 0, "steps": [{"action": int(np.flatnonzero(game.action_mask())[0]), "learner": True}]}
    net_viewer.collect_states(make_policy(game, hidden=8), [record | {"digital_sympathy_vp": True}, record])
    assert seen == [True, False]


@pytest.mark.parametrize("build", [
    lambda: make_policy(_game(), hidden=8, heads=len(FACTIONS)),
    lambda: FactionNets([make_policy(_game(), hidden=8) for _ in FACTIONS]),
], ids=["faction_heads", "faction_nets"])
def test_net_viewer_rejects_checkpoints_with_more_than_one_head(
    tmp_path: Path, build: Callable[[], torch.nn.Module]
) -> None:
    ckpt = tmp_path / "net.pt"
    torch.save({"model": build().state_dict(), "config": {}, "iteration": 1}, ckpt)
    with pytest.raises(SystemExit, match="testa"):
        net_viewer_main([str(ckpt), "-o", str(tmp_path / "net.html")])
