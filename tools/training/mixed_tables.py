"""Una rete ai tavoli misti (T4.11): quota di vittorie per fazione in 4 e in 5 giocatori, sulle 4 mappe.

Gli altri posti li giocano Greedy o un'altra rete (`--opponent`). Con `--versus` una seconda rete gioca gli
stessi posti negli stessi tavoli con gli stessi semi, e la differenza si misura partita per partita.

Uso (dalla radice del repo):
  uv run python tools/training/mixed_tables.py NUOVA.pt --out nuova.json
  uv run python tools/training/mixed_tables.py NUOVA.pt --versus VECCHIA.pt --opponent NUOVA.pt \
      --factions marquise,eyrie,alliance,vagabond
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from rl.baselines import greedy_bot  # noqa: E402
from rl.ppo import ALL_FACTIONS, Config, evaluate, load  # noqa: E402

MAPS = ("fall", "winter", "lake", "mountain")
# in un blocco i posti ruotano alla pari: 20 partite in 4 (5 per posto) e 20 in 5 (4 per posto)
BLOCK = 40


@lru_cache(maxsize=4)
def _net(path: str) -> torch.nn.Module:
    model, _ = load(Path(path))
    return model.eval()


def play_block(net: str, opponent: str, faction: str, map_name: str, seed: int, games: int = BLOCK) -> list[float]:
    """Esito di ogni partita del blocco: 1 vinta, 0 persa, la quota del tavolo se si interrompe."""
    torch.set_num_threads(1)
    cfg = Config(factions=",".join(ALL_FACTIONS), players="4,5", random_suits=True, random_vagabond_character=True,
                 record_games=games)
    recorded: list[dict] = []
    other = greedy_bot if opponent == "greedy" else _net(opponent)
    evaluate(_net(net), cfg, other, games=games, seed=seed, record=recorded,
             eval_factions=[ALL_FACTIONS.index(faction)], map_name=map_name)
    return [float(g["learner_seat"] in g["winners"]) if g["winner"] is not None else 1 / len(g["factions"])
            for g in recorded]


def paired(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Differenza media fra due reti sugli stessi tavoli, con il suo intervallo al 95%."""
    d = a - b
    return float(d.mean()), 1.96 * float(d.std(ddof=1)) / math.sqrt(len(d))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("net")
    p.add_argument("--versus", default=None)
    p.add_argument("--opponent", default="greedy", help="`greedy` o un checkpoint")
    p.add_argument("--factions", default=",".join(ALL_FACTIONS))
    p.add_argument("--games", type=int, default=120, help="partite per fazione e per mappa, multiplo di 40")
    p.add_argument("--seed", type=int, default=3 * 10**9, help="lontano dai semi con cui `train` sceglie `best.pt`")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()
    if args.games % BLOCK:
        p.error(f"--games deve essere un multiplo di {BLOCK}")
    nets = [args.net] + ([args.versus] if args.versus else [])
    factions = args.factions.split(",")
    jobs = [(net, args.opponent, f, m, args.seed + mi * 100_000 + k * BLOCK)
            for net in nets for f in factions for mi, m in enumerate(MAPS) for k in range(args.games // BLOCK)]
    scores: dict[str, dict[str, list[float]]] = {net: {f: [] for f in factions} for net in nets}
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        for (net, _, faction, _, _), result in zip(jobs, pool.map(play_block, *zip(*jobs))):
            scores[net][faction] += result
    for f in factions:
        a = np.array(scores[args.net][f])
        line = f"{f:10s} {100 * a.mean():5.1f}% ±{196 * a.std(ddof=1) / math.sqrt(len(a)):.1f}"
        if args.versus:
            b = np.array(scores[args.versus][f])
            diff, ci = paired(a, b)
            line += f"   altra {100 * b.mean():5.1f}%   differenza {100 * diff:+.1f} ±{100 * ci:.1f}"
        print(line, flush=True)
    if args.out:
        args.out.write_text(json.dumps({"args": {k: str(v) for k, v in vars(args).items()}, "scores": scores}))


if __name__ == "__main__":
    main()
