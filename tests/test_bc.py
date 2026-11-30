"""Test per Behavioral Cloning e caricamento checkpoint compatibile con PPO (T4.8)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from rl.bc import BCConfig, train_bc
from rl.ppo import FACTIONS, evaluate, load, new_game, random_opponent


def _synthetic_shard(path: Path, samples: int = 128) -> None:
    """Genera uno shard sintetico con azioni legali deterministiche da partite del motore Rust."""
    from rl.env import DATA

    map_json = (DATA / "maps/fall.json").read_text()
    cards_json = (DATA / "cards/base.json").read_text()
    clearings, global_, masks, actions, factions = [], [], [], [], []
    seed = 0
    while len(actions) < samples:
        order = tuple((seed + i) % len(FACTIONS) for i in range(len(FACTIONS)))
        g = new_game(map_json, cards_json, seed, random_suits=True, order=order)
        seed += 1
        for _ in range(300):
            if g.winner is not None or len(actions) >= samples:
                break
            d = g.decider
            mask = g.action_mask()
            legal = np.flatnonzero(mask)
            act = int(legal[0])
            if len(legal) > 1:
                c, gl = g.observe(d)
                clearings.append(c.astype(np.float16))
                global_.append(gl.astype(np.float16))
                masks.append(mask.astype(np.uint8))
                actions.append(act)
                factions.append(order[d])
            g.step(act)
            g.resolve_chances()
    np.savez_compressed(
        path,
        clearings=np.stack(clearings),
        global_=np.stack(global_),
        mask=np.stack(masks),
        action=np.array(actions, dtype=np.int64),
        faction=np.array(factions, dtype=np.uint8),
    )


def test_bc_trains_improves_accuracy_and_loads_in_ppo(tmp_path: Path) -> None:
    shards_dir = tmp_path / "shards"
    shards_dir.mkdir()
    _synthetic_shard(shards_dir / "shard_00000.npz", samples=160)
    _synthetic_shard(shards_dir / "shard_00001.npz", samples=64)

    out_dir = tmp_path / "out"
    cfg = BCConfig(
        random_suits=True,
        hidden=32,
        epochs=6,
        batch_size=32,
        lr=3e-3,
        eval_games=0,
        eval_random_games=0,
        seed=0,
    )
    model, summary = train_bc(sorted(shards_dir.glob("shard_*.npz")), out_dir, cfg, run_eval=False)
    assert (out_dir / "bc_best.pt").exists()
    assert (out_dir / "bc_latest.pt").exists()
    assert summary["train_acc"] > 0.5  # type: ignore[operator]

    loaded, ppo_cfg = load(out_dir / "bc_best.pt")
    assert loaded.state_dict().keys() == model.state_dict().keys()
    # verifica che la policy caricata giochi una partita completa senza errori
    with torch.no_grad():
        rates = evaluate(loaded, ppo_cfg, random_opponent, games=1)
    assert len(rates) == len(FACTIONS)
