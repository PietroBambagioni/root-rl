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


def test_ppo_warmstart_critic_warmup_and_kl_anchor(tmp_path: Path) -> None:
    from rl.ppo import Config, SelfPlay, tensors, train, update

    shards_dir = tmp_path / "shards"
    shards_dir.mkdir()
    _synthetic_shard(shards_dir / "shard_00000.npz", samples=96)
    bc_dir = tmp_path / "bc"
    bc_model, _ = train_bc(
        sorted(shards_dir.glob("shard_*.npz")),
        bc_dir,
        BCConfig(random_suits=True, hidden=32, epochs=2, batch_size=32, eval_games=0, eval_random_games=0),
        run_eval=False,
    )

    # 1. critic_warmup (value_only=True) aggiorna solo `value`, lasciando i logit identici
    cfg = Config(random_suits=True, envs=2, steps=16, iterations=2, hidden=32, epochs=1, minibatches=2, eval_every=10, eval_games=1)
    play = SelfPlay(cfg)
    b = play.collect(bc_model)
    sample_c = torch.as_tensor(b["clearings"][:4])
    sample_g = torch.as_tensor(b["global"][:4])
    sample_m = torch.as_tensor(b["mask"][:4])
    sample_a = torch.as_tensor(b["adj_table"][b["adj_index"][:4]])
    with torch.no_grad():
        logits_before, val_before = bc_model(sample_c, sample_g, sample_m, sample_a)
    opt = torch.optim.Adam(bc_model.parameters(), lr=1e-2)
    update(bc_model, opt, b, cfg, value_only=True)
    with torch.no_grad():
        logits_after, val_after = bc_model(sample_c, sample_g, sample_m, sample_a)
    assert torch.equal(logits_before, logits_after)
    assert not torch.equal(val_before, val_after)

    # 2. train() end-to-end con init_from + critic_warmup + kl_coef + bc_opponent
    ppo_dir = tmp_path / "ppo_ws"
    ws_cfg = Config(
        random_suits=True,
        envs=2,
        steps=16,
        iterations=3,
        hidden=32,
        epochs=1,
        minibatches=2,
        eval_every=3,
        eval_games=1,
        record_games=0,
        init_from=str(bc_dir / "bc_best.pt"),
        critic_warmup=1,
        kl_coef=0.05,
        bc_opponent=True,
        threads=2,
    )
    train(ws_cfg, ppo_dir)
    assert (ppo_dir / "latest.pt").exists()


def test_bc_trains_and_loads_policy_v2(tmp_path: Path) -> None:
    from rl.ppo import PolicyV2

    shards_dir = tmp_path / "shards"
    shards_dir.mkdir()
    _synthetic_shard(shards_dir / "shard_00000.npz", samples=96)
    out_dir = tmp_path / "out_v2"
    cfg = BCConfig(
        arch="v2",
        gnn_rounds=4,
        random_suits=True,
        hidden=32,
        epochs=3,
        batch_size=32,
        lr=3e-3,
        eval_games=0,
        eval_random_games=0,
        seed=0,
    )
    model, summary = train_bc(sorted(shards_dir.glob("shard_*.npz")), out_dir, cfg, run_eval=False)
    assert isinstance(model, PolicyV2)
    assert (out_dir / "bc_best.pt").exists()
    assert summary["train_acc"] > 0.0  # type: ignore[operator]
    loaded, ppo_cfg = load(out_dir / "bc_best.pt")
    assert isinstance(loaded, PolicyV2)
    assert ppo_cfg.arch == "v2" and ppo_cfg.gnn_rounds == 4
    with torch.no_grad():
        rates = evaluate(loaded, ppo_cfg, random_opponent, games=1)
    assert len(rates) == len(FACTIONS)


def test_bc_rejects_mountain_dynamic_adjacency(tmp_path: Path) -> None:
    import pytest

    shard = tmp_path / "shard_00000.npz"
    _synthetic_shard(shard, samples=32)
    with pytest.raises(ValueError, match="sentieri chiusi|mountain"):
        train_bc([shard], tmp_path / "out_mtn", BCConfig(map_name="mountain", epochs=1), run_eval=False)
