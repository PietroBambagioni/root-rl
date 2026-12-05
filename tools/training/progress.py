"""Avanzamento dei job lunghi (training PPO, benchmark contro l'oracolo, misure) in `checkpoints/`.

Convenzione: all'avvio il job scrive `progress.json` con il totale atteso (`start_progress`) e poi
appende una riga a `metrics.jsonl` per unità completata (iterazione, partita, log...). Da qui:
avanzamento, secondi per unità, ETA e ultimo risultato utile.

Uso:  uv run python tools/training/progress.py [--hours 24] [--root checkpoints]
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STALLED_AFTER = 15 * 60  # senza righe nuove da tanto: il job è probabilmente fermo


@dataclass
class Status:
    name: str
    done: int
    total: int
    unit: str
    seconds_per_unit: float | None
    eta_seconds: float | None
    last_update_seconds: float
    extra: str


def start_progress(out: Path, total: int, unit: str) -> None:
    """Da chiamare all'avvio del job, nella sua cartella di output."""
    (out / "progress.json").write_text(json.dumps({"total": total, "unit": unit}))


def _extra(rows: list[dict]) -> str:
    """Ultimo risultato utile: valutazioni contro Greedy (e TuberAi) per i training, vittorie per i
    benchmark."""
    greedy = [r["vs_greedy"] for r in rows if "vs_greedy" in r]
    if greedy:
        text = "vs greedy " + " ".join(f"{x:.2f}" for x in greedy[-1])
        tuber = [r["vs_tuber"] for r in rows if "vs_tuber" in r]
        if tuber:
            mean = sum(tuber[-1]) / len(tuber[-1])
            text += " | vs tuber " + " ".join(f"{x:.2f}" for x in tuber[-1]) + f" (media {mean:.2f})"
        return text
    won = [r["won"] for r in rows if "won" in r]
    if won:
        return f"vittorie {100 * sum(won) / len(won):.1f}%"
    return ""


def status(run: Path, now: float | None = None) -> Status:
    now = time.time() if now is None else now
    progress = run / "progress.json"
    meta = json.loads(progress.read_text())
    started = progress.stat().st_mtime
    metrics = run / "metrics.jsonl"
    rows = []
    last = started
    if metrics.exists():
        rows = [json.loads(line) for line in metrics.read_text().splitlines() if line.strip()]
        last = metrics.stat().st_mtime
    done, total = len(rows), int(meta["total"])
    per_unit = (last - started) / done if done else None
    eta = per_unit * max(total - done, 0) if per_unit is not None else None
    return Status(run.name, done, total, meta["unit"], per_unit, eta, now - last, _extra(rows))


def _duration(seconds: float) -> str:
    minutes = int(seconds // 60)
    return f"{minutes // 60}h{minutes % 60:02d}m" if minutes >= 60 else f"{minutes}m"


def format_line(s: Status) -> str:
    pct = 100 * s.done / s.total if s.total else 0.0
    parts = [f"{s.name}: {s.done}/{s.total} {s.unit} ({pct:.0f}%)"]
    if s.done >= s.total:
        parts.append("finito")
    else:
        if s.seconds_per_unit is not None:
            parts.append(f"{s.seconds_per_unit:.1f} s per unità")
        if s.eta_seconds is not None:
            parts.append(f"ETA {_duration(s.eta_seconds)}")
        if s.last_update_seconds > STALLED_AFTER:
            parts.append(f"fermo da {_duration(s.last_update_seconds)}")
    if s.extra:
        parts.append(s.extra)
    return " | ".join(parts)


def scan(root: Path, hours: float, now: float | None = None) -> list[Status]:
    """Job con `progress.json` aggiornati nelle ultime `hours` ore."""
    now = time.time() if now is None else now
    found = []
    for progress in sorted(root.glob("*/progress.json")):
        files = [progress, progress.parent / "metrics.jsonl"]
        newest = max(f.stat().st_mtime for f in files if f.exists())
        if now - newest <= hours * 3600:
            found.append(status(progress.parent, now))
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=ROOT / "checkpoints")
    parser.add_argument("--hours", type=float, default=24.0, help="job aggiornati nelle ultime N ore")
    args = parser.parse_args()
    runs = scan(args.root, args.hours)
    if not runs:
        print(f"nessun job aggiornato nelle ultime {args.hours:g} ore in {args.root}")
    for s in runs:
        print(format_line(s))


if __name__ == "__main__":
    main()
