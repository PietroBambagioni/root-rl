"""Calibrazione della quota di vittoria stimata dalla testa di valore (T4.5, opzione B).

La ricerca con foglie (`rl/search.py`, `depth > 0`) valuta uno stato con `win_share(V + Φ)`. Qui
la rete gioca un seggio contro `TuberAi` (gli avversari dei rollout) e la stima alle sue decisioni
si confronta con l'esito della partita: Brier, skill rispetto alla frequenza di base (1 − B/B0) e
bin di affidabilità, in totale, per fazione, per livello degli avversari e per fase della partita.

Uso:
  uv run python tools/training/value_calibration.py --checkpoint checkpoints/t44_v2_h192_4maps_3000it/best.pt
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def calibration_report(pred: np.ndarray, outcome: np.ndarray, bins: int = 10) -> dict[str, Any]:
    """Brier, skill rispetto alla frequenza di base (1 − B/B0) e bin di affidabilità su [0, 1]."""
    brier = float(np.mean((pred - outcome) ** 2))
    base = float(np.mean((outcome.mean() - outcome) ** 2))
    edges = np.linspace(0.0, 1.0, bins + 1)
    idx = np.clip(np.digitize(pred, edges[1:-1]), 0, bins - 1)
    rows = [
        {"lo": float(edges[b]), "hi": float(edges[b + 1]), "n": int((idx == b).sum()),
         "mean_pred": float(pred[idx == b].mean()), "mean_outcome": float(outcome[idx == b].mean())}
        for b in range(bins) if (idx == b).any()
    ]
    return {"n": int(len(pred)), "brier": brier, "skill": 1.0 - brier / base if base > 0 else 0.0,
            "mean_pred": float(pred.mean()), "mean_outcome": float(outcome.mean()), "bins": rows}


def play(checkpoint: Path, games: int, seed: int, levels: list[str], map_name: str, every: int,
         max_decisions: int) -> list[dict[str, Any]]:
    """Partite rete (un seggio, azione più probabile) contro 3 `TuberAi`; fazione e seggio della
    rete ruotano, il livello degli avversari cambia ogni 16 partite. Una riga per stima campionata."""
    import root_rs
    import torch

    from rl.env import DATA
    from rl.ppo import FACTIONS, load, new_game, potential, tensors
    from rl.search import win_share

    model, cfg = load(checkpoint)
    model.eval()
    map_json = (DATA / "maps" / f"{map_name}.json").read_text()
    cards_json = (DATA / "cards" / "base.json").read_text()
    n = len(FACTIONS)
    rows: list[dict[str, Any]] = []
    for i in range(games):
        fac, shift, level = i % n, (i // n) % n, levels[(i // (n * n)) % len(levels)]
        order = [(s + shift) % n for s in range(n)]
        ours = order.index(fac)
        g = new_game(map_json, cards_json, seed + i, cfg.random_suits, order)
        ais = {p: root_rs.TuberAi(level, (seed + i) * n + p) for p in range(n) if p != ours}
        preds: list[tuple[int, float]] = []
        decisions = 0
        for _ in range(max_decisions):
            if g.winners:
                break
            d = g.decider
            if d is None:
                g.resolve_chances()
                continue
            if d == ours:
                with torch.no_grad():
                    logits, value = model(*tensors([g.observe(d)], [g.action_mask()], [g.adjacency()]))
                if decisions % every == 0:
                    est = win_share(np.array([float(value[0]) + potential(g, ours, cfg.shaping)]), n)
                    preds.append((g.turn, float(est[0])))
                decisions += 1
                action = int(logits.argmax())
            else:
                action = ais[d].choose_action(g)
            g.step(action)
            g.resolve_chances()
        winners = list(g.winners)
        outcome = (1.0 / len(winners) if ours in winners else 0.0) if winners else 1.0 / n
        rows += [{"game": i, "faction": FACTIONS[fac], "level": level, "turn": t, "pred": p, "outcome": outcome}
                 for t, p in preds]
    return rows


def phase(turn: int) -> str:
    return "turni 1-3" if turn <= 3 else ("turni 4-6" if turn <= 6 else "turni 7+")


def report(rows: list[dict[str, Any]], bins: int) -> dict[str, Any]:
    def sub(keep: list[dict[str, Any]]) -> dict[str, Any]:
        return calibration_report(np.array([r["pred"] for r in keep]), np.array([r["outcome"] for r in keep]), bins)

    out: dict[str, Any] = {"overall": sub(rows), "games": len({r["game"] for r in rows})}
    for key, fn in (("faction", lambda r: r["faction"]), ("level", lambda r: r["level"]),
                    ("phase", lambda r: phase(r["turn"]))):
        groups = sorted({fn(r) for r in rows})
        out[f"by_{key}"] = {gname: sub([r for r in rows if fn(r) == gname]) for gname in groups}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--games", type=int, default=384, help="multiplo di 16 (fazione × seggio)")
    parser.add_argument("--seed", type=int, default=77_000)
    parser.add_argument("--levels", default="easy,medium,hard", help="livelli di TuberAi per gli avversari")
    parser.add_argument("--map", dest="map_name", default="fall")
    parser.add_argument("--every", type=int, default=4, help="una stima ogni N decisioni della rete")
    parser.add_argument("--max-decisions", type=int, default=3_000)
    parser.add_argument("--bins", type=int, default=10)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    import torch

    torch.set_num_threads(args.threads)
    levels = [x.strip() for x in args.levels.split(",") if x.strip()]
    rows = play(args.checkpoint, args.games, args.seed, levels, args.map_name, args.every, args.max_decisions)
    out = report(rows, args.bins) | {"checkpoint": str(args.checkpoint), "seed": args.seed, "levels": levels,
                                     "map": args.map_name, "every": args.every}
    path = args.out or args.checkpoint.parent / f"value_calibration_{args.map_name}_{args.seed}.json"
    path.write_text(json.dumps(out, indent=1))

    def line(name: str, r: dict[str, Any]) -> str:
        return (f"{name:12s} n={r['n']:6d}  Brier {r['brier']:.4f}  skill {r['skill']:+.3f}  "
                f"stima media {r['mean_pred']:.3f}  esito medio {r['mean_outcome']:.3f}")

    print(f"{out['games']} partite, {args.checkpoint}")
    print(line("totale", out["overall"]))
    for key in ("by_faction", "by_level", "by_phase"):
        for name, r in out[key].items():
            print(line(name, r))
    print("affidabilità (totale):")
    for b in out["overall"]["bins"]:
        print(f"  [{b['lo']:.1f}, {b['hi']:.1f})  n={b['n']:6d}  stima {b['mean_pred']:.3f}  esito {b['mean_outcome']:.3f}")
    print(f"→ {path}")


if __name__ == "__main__":
    main()
