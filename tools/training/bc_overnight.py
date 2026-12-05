"""Pipeline overnight per Behavioral Cloning puro (T4.8): genera partite headless Hard in onde,
esporta subito gli shard `.npz` compressi tramite `replay.rs`, elimina i `.jsonl` grezzi per
tenere basso lo spazio su disco, e addestra checkpoint BC ai traguardi intermedi e a fine corsa.

Uso tipico (sotto `caffeinate -i` per evitare lo stop del Mac):
  caffeinate -i uv run python tools/training/bc_overnight.py \
      --bottles 8 --target-games 40000 --games-per-bottle 50 \
      --dataset extracted/bc_4p_hard --out checkpoints/bc_4p_hard
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rl.bc import BCConfig, export_shard, train_bc  # noqa: E402

CX = Path.home() / "Applications/CrossOver.app/Contents/SharedSupport/CrossOver/bin"
BOTTLES_DIR = Path.home() / "Library/Application Support/CrossOver/Bottles"


def _win_path(p: Path) -> str:
    return "Z:" + str(p.resolve()).replace("/", "\\")


def _sync_plugin(bottles: int) -> None:
    subprocess.run(["dotnet", "build", "oracle/RootOracle", "-c", "Release"], cwd=ROOT, check=True)
    src = BOTTLES_DIR / "root-oracle/drive_c/Root/BepInEx/plugins/RootOracle"
    for i in range(2, bottles + 1):
        bdir = BOTTLES_DIR / f"root-oracle-{i}"
        if not bdir.is_dir():
            raise SystemExit(f"manca la bottle {bdir.name}: esegui tools/oracle/clone_oracle_bottles.sh {bottles}")
        dst = bdir / "drive_c/Root/BepInEx/plugins/RootOracle"
        shutil.copytree(src, dst, dirs_exist_ok=True)


def _run_wave(
    bottles: int,
    games_per_bottle: int,
    templates: list[Path],
    wave_idx: int,
    raw_dir: Path,
    ai_level: int,
    random_suits: bool,
) -> list[Path]:
    raw_dir.mkdir(parents=True, exist_ok=True)
    procs: list[subprocess.Popen[bytes]] = []
    for i in range(1, bottles + 1):
        bottle = "root-oracle" if i == 1 else f"root-oracle-{i}"
        tmpl = templates[(wave_idx * bottles + (i - 1)) % len(templates)]
        env = os.environ.copy()
        env.update(
            {
                "ROOT_HEADLESS": "1",
                "ROOT_HEADLESS_GAMES": str(games_per_bottle),
                "ROOT_HEADLESS_AILEVEL": str(ai_level),
                "ROOT_HEADLESS_TEMPLATE": _win_path(tmpl),
                "ROOT_HEADLESS_OUT": _win_path(raw_dir),
                "ROOT_HEADLESS_RANDOM_SUITS": "true" if random_suits else "false",
                "ROOT_HEADLESS_LOG": "1",
            }
        )
        cmd = [
            str(CX / "wine"),
            "--bottle",
            bottle,
            "--cx-app",
            r"C:\Root\Root.exe",
            "-batchmode",
            "-nographics",
        ]
        procs.append(subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
        if i < bottles:
            time.sleep(2)
    for proc in procs:
        proc.wait()
    return sorted(raw_dir.glob("*.jsonl"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Generazione headless + BC overnight (T4.8)")
    parser.add_argument("--bottles", type=int, default=4)
    parser.add_argument("--target-games", type=int, default=40_000)
    parser.add_argument("--games-per-bottle", type=int, default=50)
    parser.add_argument("--ai-level", type=int, default=2)
    parser.add_argument("--random-suits", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--dataset", type=Path, default=ROOT / "extracted/bc_4p_hard")
    parser.add_argument("--out", type=Path, default=ROOT / "checkpoints/bc_4p_hard")
    parser.add_argument("--train-at", type=str, default="2000,5000,10000,20000,40000")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--eval-games", type=int, default=200)
    parser.add_argument("--hidden", type=int, default=128)
    args = parser.parse_args()

    templates = sorted((ROOT / "oracle/match_templates").glob("marquise_eyrie_alliance_vagabond_fall_*.json"))
    if not templates:
        raise SystemExit("nessun template a 4 giocatori trovato in oracle/match_templates/")

    shards_dir = args.dataset / "shards"
    raw_root = args.dataset / "raw_tmp"
    shards_dir.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)

    _sync_plugin(args.bottles)

    milestones = sorted({int(x) for x in args.train_at.split(",") if x.strip()})
    existing = sorted(shards_dir.glob("shard_*.npz"))
    wave_idx = len(existing)
    total_games = wave_idx * args.bottles * args.games_per_bottle
    total_samples = 0
    done_milestones = {m for m in milestones if (args.out / f"bc_{m}g").exists()}

    print(
        f"BC overnight avviato: bottles={args.bottles}, games_per_wave={args.bottles * args.games_per_bottle}, "
        f"target={args.target_games}, templates={len(templates)}, ai={args.ai_level}, "
        f"random_suits={args.random_suits}, shard esistenti={len(existing)}",
        flush=True,
    )

    t_start = time.perf_counter()
    while total_games < args.target_games:
        wave_t0 = time.perf_counter()
        remaining = args.target_games - total_games
        gpb = min(args.games_per_bottle, max(1, (remaining + args.bottles - 1) // args.bottles))
        raw_dir = raw_root / f"wave_{wave_idx:05d}"
        if raw_dir.exists():
            shutil.rmtree(raw_dir)

        logs = _run_wave(args.bottles, gpb, templates, wave_idx, raw_dir, args.ai_level, args.random_suits)
        gen_s = time.perf_counter() - wave_t0

        shard_path = shards_dir / f"shard_{wave_idx:05d}.npz"
        exp_t0 = time.perf_counter()
        stats = export_shard(logs, shard_path, workers=args.workers, skip_forced=True, keep_truncated=True)
        exp_s = time.perf_counter() - exp_t0
        shutil.rmtree(raw_dir, ignore_errors=True)

        good_games = stats["ok"] + stats["truncated"]
        total_games += good_games
        total_samples += stats["samples"]
        wave_idx += 1
        shard_mb = shard_path.stat().st_size / (1024 * 1024) if shard_path.exists() else 0.0
        elapsed_min = (time.perf_counter() - t_start) / 60.0
        print(
            f"Onda {wave_idx:4d} | gen {gen_s:5.1f}s + export {exp_s:5.1f}s | "
            f"ok={stats['ok']} trunc={stats['truncated']} err={stats['failed']} | "
            f"campioni={stats['samples']} ({shard_mb:.1f} MB) | "
            f"tot={total_games}/{args.target_games} partite, {total_samples:,} campioni ({elapsed_min:.1f} min)",
            flush=True,
        )

        # Addestramento ai traguardi intermedi così si vede la curva di scaling e si hanno checkpoint pronti
        shards = sorted(shards_dir.glob("shard_*.npz"))
        for m in milestones:
            if m not in done_milestones and total_games >= m and shards:
                done_milestones.add(m)
                m_out = args.out / f"bc_{m}g"
                print(f"\n=== Traguardo {m} partite ({len(shards)} shard): avvio training BC ===", flush=True)
                cfg = BCConfig(
                    random_suits=args.random_suits,
                    hidden=args.hidden,
                    epochs=args.epochs,
                    eval_games=args.eval_games,
                )
                train_bc(shards, m_out, cfg, run_eval=True)
                shutil.copy2(m_out / "bc_best.pt", args.out / "bc_latest.pt")

    # Training finale se il target non coincideva con un milestone già fatto
    shards = sorted(shards_dir.glob("shard_*.npz"))
    final_dir = args.out / "bc_final"
    if shards and not (total_games in done_milestones):
        print(f"\n=== Training BC finale ({total_games} partite, {len(shards)} shard) ===", flush=True)
        cfg = BCConfig(
            random_suits=args.random_suits,
            hidden=args.hidden,
            epochs=args.epochs,
            eval_games=max(args.eval_games, 400),
        )
        train_bc(shards, final_dir, cfg, run_eval=True)
        shutil.copy2(final_dir / "bc_best.pt", args.out / "bc_latest.pt")


if __name__ == "__main__":
    main()
