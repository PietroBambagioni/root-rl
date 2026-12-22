"""Pre-allenamento per imitazione (Behavioral Cloning) dai log dell'oracolo (T4.8).

Converte partite `.jsonl` registrate dall'oracolo (modalità grafica o headless) in shard `.npz`
compressi con le coppie `(clearings, global_, mask, action, faction)` esportate da `replay.rs`,
e addestra la `Policy` di `rl/ppo.py` con cross-entropy sulle azioni legali mascherate.

I checkpoint salvati (`bc_best.pt`, `bc_latest.pt`) usano lo stesso formato di `rl/ppo.py`, così
si caricano direttamente con `rl.ppo.load` e servono sia come warm-start per PPO sia come
avversario fisso veloce nella league.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import root_rs
import torch
import torch.nn.functional as F

from rl.baselines import greedy_bot
from rl.env import DATA
from rl.layout import adapt_columns, current_layout
from rl.ppo import (FACTIONS, Config, Policy, PolicyV2, checkpoint, evaluate, make_model, model_state, new_game, playing,
                    random_opponent)

ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = ROOT / "tools" / "oracle"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))


@dataclass
class BCConfig:
    map_name: str = "fall"
    factions: str = ",".join(FACTIONS)
    random_suits: bool = True
    hidden: int = 128
    arch: str = "v1"
    gnn_rounds: int = 2
    epochs: int = 10
    batch_size: int = 512
    lr: float = 1e-3
    lr_end_frac: float = 0.05
    weight_decay: float = 1e-4
    val_frac: float = 0.05
    eval_games: int = 200
    eval_random_games: int = 100
    seed: int = 0
    threads: int = 0


def _convert_one(args: tuple[str, dict[str, str], str, bool, bool]) -> tuple[str, tuple[np.ndarray, ...] | None, str]:
    """Worker isolato per ProcessPoolExecutor: converte un .jsonl in campioni numpy float16."""
    log_str, maps_json, cards_json, skip_forced, keep_truncated = args
    import oracle_to_replay  # noqa: PLC0415

    log_path = Path(log_str)
    try:
        replay = oracle_to_replay.convert(log_path)
    except Exception as exc:  # noqa: BLE001
        return log_path.name, None, f"convert: {exc}"
    if replay.get("truncated") is not None and not keep_truncated:
        return log_path.name, None, f"truncated: {replay['truncated']['reason']}"
    map_name = replay["map"]
    if map_name not in maps_json:
        return log_path.name, None, f"mappa sconosciuta: {map_name}"
    try:
        clearings, global_, mask, action, faction, truncated = root_rs.replay_samples(
            json.dumps(replay), maps_json[map_name], cards_json, skip_forced
        )
    except Exception as exc:  # noqa: BLE001
        return log_path.name, None, f"replay: {exc}"
    if len(action) == 0:
        return log_path.name, None, "0 decisioni"
    tag = "truncated" if truncated else "ok"
    return (
        log_path.name,
        (
            clearings.astype(np.float16),
            global_.astype(np.float16),
            mask.astype(np.uint8),
            action.astype(np.int64),
            faction.astype(np.uint8),
        ),
        tag,
    )


def export_shard(
    log_paths: list[Path],
    out_shard: Path,
    workers: int = 8,
    skip_forced: bool = True,
    keep_truncated: bool = True,
) -> dict[str, int]:
    """Converte una lista di `.jsonl` in un unico shard `.npz` compresso (float16/uint8)."""
    maps_json = {p.stem: p.read_text() for p in (DATA / "maps").glob("*.json")}
    cards_json = (DATA / "cards" / "base.json").read_text()
    tasks = [(str(p), maps_json, cards_json, skip_forced, keep_truncated) for p in log_paths]

    clearings_list: list[np.ndarray] = []
    global_list: list[np.ndarray] = []
    mask_list: list[np.ndarray] = []
    action_list: list[np.ndarray] = []
    faction_list: list[np.ndarray] = []
    stats = {"total": len(log_paths), "ok": 0, "truncated": 0, "failed": 0, "samples": 0}

    with concurrent.futures.ProcessPoolExecutor(max_workers=max(1, workers)) as pool:
        for _name, arrays, status in pool.map(_convert_one, tasks, chunksize=2):
            if arrays is None:
                stats["failed"] += 1
                continue
            c, g, m, a, f = arrays
            clearings_list.append(c)
            global_list.append(g)
            mask_list.append(m)
            action_list.append(a)
            faction_list.append(f)
            stats["samples"] += len(a)
            if status == "truncated":
                stats["truncated"] += 1
            else:
                stats["ok"] += 1

    if action_list:
        out_shard.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_shard.with_suffix(".tmp.npz")
        np.savez_compressed(
            tmp,
            clearings=np.concatenate(clearings_list, axis=0),
            global_=np.concatenate(global_list, axis=0),
            mask=np.concatenate(mask_list, axis=0),
            action=np.concatenate(action_list, axis=0),
            faction=np.concatenate(faction_list, axis=0),
            layout=json.dumps(current_layout()),
        )
        tmp.replace(out_shard)
    return stats


def _load_shard(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    with np.load(path) as data:
        # le azioni si aggiungono in coda (encoding.rs): gli indici salvati restano validi
        layout = json.loads(str(data["layout"])) if "layout" in data else None
        return (
            adapt_columns(data["clearings"], "clearings", layout),
            adapt_columns(data["global_"], "global", layout),
            adapt_columns(data["mask"], "actions", layout),
            data["action"],
            data["faction"],
        )


def _eval_split(
    model: Policy | PolicyV2,
    shards: list[Path],
    adj: torch.Tensor,
    batch_size: int,
    internal_slice: slice | None = None,
) -> tuple[float, float, dict[str, float]]:
    model.eval()
    loss_sum = 0.0
    total = 0
    correct = 0
    fac_correct = np.zeros(len(FACTIONS), dtype=np.int64)
    fac_total = np.zeros(len(FACTIONS), dtype=np.int64)
    with torch.no_grad():
        for path in shards:
            c, g, m, a, f = _load_shard(path)
            if internal_slice is not None:
                c, g, m, a, f = c[internal_slice], g[internal_slice], m[internal_slice], a[internal_slice], f[internal_slice]
            n = len(a)
            for start in range(0, n, batch_size):
                end = min(start + batch_size, n)
                ct = torch.from_numpy(c[start:end].astype(np.float32))
                gt = torch.from_numpy(g[start:end].astype(np.float32))
                mt = torch.from_numpy(m[start:end]).bool()
                at = torch.from_numpy(a[start:end])
                logits, _ = model(ct, gt, mt, adj.expand(len(at), -1, -1, -1))
                loss_sum += float(F.cross_entropy(logits, at, reduction="sum").item())
                pred = logits.argmax(dim=-1).numpy()
                hit = pred == a[start:end]
                correct += int(hit.sum())
                total += end - start
                fb = f[start:end]
                for fi in range(len(FACTIONS)):
                    sel = fb == fi
                    fac_total[fi] += int(sel.sum())
                    fac_correct[fi] += int(hit[sel].sum())
    per_fac = {
        FACTIONS[i]: float(fac_correct[i] / fac_total[i]) if fac_total[i] > 0 else 0.0
        for i in range(len(FACTIONS))
    }
    return loss_sum / max(total, 1), correct / max(total, 1), per_fac


def train_bc(
    shards: list[Path],
    out_dir: Path,
    cfg: BCConfig,
    run_eval: bool = True,
) -> tuple[Policy | PolicyV2, dict[str, object]]:
    """Addestra `Policy` o `PolicyV2` in streaming sugli shard `.npz` con cross-entropy mascherata."""
    assert shards, "serve almeno uno shard .npz"
    if cfg.threads > 0:
        torch.set_num_threads(cfg.threads)
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    ppo_cfg = Config(
        map_name=cfg.map_name,
        factions=cfg.factions,
        random_suits=cfg.random_suits,
        hidden=cfg.hidden,
        arch=cfg.arch,
        gnn_rounds=cfg.gnn_rounds,
        seed=cfg.seed,
    )
    map_json = (DATA / "maps" / f"{cfg.map_name}.json").read_text()
    cards_json = (DATA / "cards" / "base.json").read_text()
    sample_game = new_game(map_json, cards_json, cfg.seed, cfg.random_suits, playing(ppo_cfg))
    raw_adj = sample_game.adjacency()
    # Law M.4.3: su mappe con sentieri chiusi (canale 2, es. Montagna) l'adiacenza cambia in partita,
    # ma gli shard BC non la salvano per campione: rifiuta invece di addestrare con grafo sbagliato.
    if raw_adj[2].any():
        raise ValueError(
            f"BC non supporta la mappa {cfg.map_name!r}: ha sentieri chiusi (Law M.4.3) che "
            "cambiano l'adiacenza durante la partita, mentre gli shard BC non salvano `adj` per campione"
        )
    model = make_model(sample_game, ppo_cfg)
    assert isinstance(model, (Policy, PolicyV2))
    # Su mappe senza sentieri chiusi (Autunno/Inverno/Lago) l'adiacenza resta costante in partita
    adj = torch.as_tensor(raw_adj, dtype=torch.float32).unsqueeze(0)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    shards = sorted(shards)
    if len(shards) >= 2:
        n_val = max(1, int(round(len(shards) * cfg.val_frac)))
        train_shards, val_shards = shards[:-n_val], shards[-n_val:]
        train_slice, val_slice = None, None
    else:
        c0, _, _, a0, _ = _load_shard(shards[0])
        cut = max(1, int(len(a0) * (1.0 - cfg.val_frac)))
        train_shards, val_shards = shards, shards
        train_slice, val_slice = slice(0, cut), slice(cut, len(a0))

    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "bc_metrics.jsonl"
    best_acc = -1.0
    last_summary: dict[str, object] = {}

    with metrics_path.open("w") as mf:
        for epoch in range(1, cfg.epochs + 1):
            t0 = time.perf_counter()
            # decadimento coseno del learning rate con pavimento `lr_end_frac`
            frac = (epoch - 1) / max(cfg.epochs - 1, 1)
            lr = cfg.lr * (cfg.lr_end_frac + 0.5 * (1.0 - cfg.lr_end_frac) * (1.0 + np.cos(np.pi * frac)))
            for group in opt.param_groups:
                group["lr"] = float(lr)

            model.train()
            order = rng.permutation(len(train_shards))
            tr_loss = 0.0
            tr_correct = 0
            tr_total = 0

            for idx in order:
                c, g, m, a, _f = _load_shard(train_shards[int(idx)])
                if train_slice is not None:
                    c, g, m, a = c[train_slice], g[train_slice], m[train_slice], a[train_slice]
                perm = rng.permutation(len(a))
                for start in range(0, len(a), cfg.batch_size):
                    bidx = perm[start : start + cfg.batch_size]
                    ct = torch.from_numpy(c[bidx].astype(np.float32))
                    gt = torch.from_numpy(g[bidx].astype(np.float32))
                    mt = torch.from_numpy(m[bidx]).bool()
                    at = torch.from_numpy(a[bidx])
                    logits, _ = model(ct, gt, mt, adj.expand(len(at), -1, -1, -1))
                    loss = F.cross_entropy(logits, at)
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    with torch.no_grad():
                        bs = len(bidx)
                        tr_loss += float(loss.item()) * bs
                        tr_correct += int((logits.argmax(dim=-1) == at).sum().item())
                        tr_total += bs

            val_loss, val_acc, val_by_fac = _eval_split(model, val_shards, adj, cfg.batch_size, val_slice)
            elapsed = time.perf_counter() - t0
            mean_fac_acc = float(np.mean([v for v in val_by_fac.values() if v > 0] or [val_acc]))
            row: dict[str, object] = {
                "epoch": epoch,
                "seconds": round(elapsed, 2),
                "lr": round(float(lr), 6),
                "train_samples": tr_total,
                "train_loss": round(tr_loss / max(tr_total, 1), 4),
                "train_acc": round(tr_correct / max(tr_total, 1), 4),
                "val_loss": round(val_loss, 4),
                "val_acc": round(val_acc, 4),
                "val_by_faction": {k: round(v, 4) for k, v in val_by_fac.items()},
            }
            ckpt = checkpoint(model, ppo_cfg, epoch)
            torch.save(ckpt, out_dir / "bc_latest.pt")
            if mean_fac_acc > best_acc:
                best_acc = mean_fac_acc
                torch.save(ckpt, out_dir / "bc_best.pt")

            mf.write(json.dumps(row) + "\n")
            mf.flush()
            last_summary = row
            fac_str = " ".join(f"{k[:3]}={v:.3f}" for k, v in val_by_fac.items())
            print(
                f"BC ep {epoch:2d}/{cfg.epochs} ({elapsed:5.1f}s) | "
                f"train loss {row['train_loss']:.4f} acc {row['train_acc']:.3f} | "
                f"val loss {val_loss:.4f} acc {val_acc:.3f} ({fac_str})",
                flush=True,
            )

    # Carica il miglior checkpoint per la valutazione finale
    best_ckpt = torch.load(out_dir / "bc_best.pt", weights_only=True)
    model.load_state_dict(model_state(best_ckpt))
    model.eval()
    if run_eval:
        if cfg.eval_random_games > 0:
            vs_rand = evaluate(model, ppo_cfg, random_opponent, games=cfg.eval_random_games)
            last_summary["vs_random"] = [round(r, 4) for r in vs_rand]
            print("BC vs Random:", {FACTIONS[i]: round(r, 3) for i, r in enumerate(vs_rand)}, flush=True)
        if cfg.eval_games > 0:
            vs_greedy = evaluate(model, ppo_cfg, greedy_bot, games=cfg.eval_games)
            last_summary["vs_greedy"] = [round(r, 4) for r in vs_greedy]
            last_summary["vs_greedy_mean"] = round(float(np.mean(vs_greedy)), 4)
            print(
                f"BC vs 3xGreedy ({cfg.eval_games} partite/fazione): "
                + ", ".join(f"{FACTIONS[i]}={r:.3f}" for i, r in enumerate(vs_greedy))
                + f" | media={np.mean(vs_greedy):.3f}",
                flush=True,
            )
        (out_dir / "bc_eval.json").write_text(json.dumps(last_summary, indent=2))
    return model, last_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Behavioral Cloning da shard .npz (T4.8)")
    parser.add_argument("--shards-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--arch", type=str, default="v1")
    parser.add_argument("--gnn-rounds", type=int, default=2)
    parser.add_argument("--eval-games", type=int, default=200)
    parser.add_argument("--eval-random-games", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--random-suits", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    shards = sorted(args.shards_dir.glob("shard_*.npz"))
    if not shards:
        raise SystemExit(f"nessuno shard_*.npz in {args.shards_dir}")
    cfg = BCConfig(
        random_suits=args.random_suits,
        hidden=args.hidden,
        arch=args.arch,
        gnn_rounds=args.gnn_rounds,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        eval_games=args.eval_games,
        eval_random_games=args.eval_random_games,
        seed=args.seed,
        threads=args.threads,
    )
    train_bc(shards, args.out, cfg)


if __name__ == "__main__":
    main()
