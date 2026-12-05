"""Rigioca nel motore un corpus di log della mod e riassume errori e troncature (T4.7).

Ogni log passa per `oracle_to_replay.convert` e poi per la ricerca del replay del motore
(`root_rs.replay_samples`). Un errore è un log che il convertitore non sa leggere o un punto di
controllo che il motore non raggiunge; per capirlo si usano `replay_diff.py` e `mirror_probe.py`.

Uso: uv run python tools/oracle/replay_corpus.py extracted/oracle_logs_bridge [ALTRE_CARTELLE...]
     uv run python tools/oracle/replay_corpus.py --only ids.txt extracted/oracle_logs_bridge
Esce con codice 1 se almeno un log dà errore.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "tools" / "oracle") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools" / "oracle"))

import root_rs  # noqa: E402
from oracle_to_replay import convert  # noqa: E402

CARDS = ROOT / "data" / "cards" / "base.json"


@dataclass(frozen=True)
class Outcome:
    path: Path
    error: str | None  # None se il motore arriva in fondo al log
    truncation: str | None  # motivo per cui il convertitore ha troncato il log, se l'ha fatto


def replay_log(path: Path) -> Outcome:
    """Converte e rigioca un log; gli errori finiscono nel risultato invece di propagarsi."""
    try:
        rep = convert(path)
        map_json = (ROOT / "data" / "maps" / f"{rep['map']}.json").read_text()
    except Exception as e:  # noqa: BLE001 - un log illeggibile non deve fermare il corpus
        return Outcome(path, f"conversione: {type(e).__name__}: {e}", None)
    truncation = (rep.get("truncated") or {}).get("reason")
    try:
        root_rs.replay_samples(json.dumps(rep), map_json, CARDS.read_text())
    except ValueError as e:
        return Outcome(path, str(e), truncation)
    return Outcome(path, None, truncation)


def find_logs(dirs: list[Path], only: set[str] | None = None) -> list[Path]:
    """Log non vuoti sotto `dirs`; con `only`, solo quelli il cui nome inizia per uno degli ID."""
    logs = [p for d in dirs for p in sorted(d.rglob("*.jsonl")) if p.stat().st_size > 0]
    if only is not None:
        logs = [p for p in logs if any(p.stem.startswith(i) for i in only)]
    return logs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Rigioca un corpus di log della mod nel motore.")
    parser.add_argument("dirs", nargs="+", type=Path, help="cartelle con i log .jsonl (anche annidati)")
    parser.add_argument("--only", type=Path, help="file con gli ID dei log da rigiocare (bastano i prefissi)")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)
    only = set(args.only.read_text().split()) if args.only else None
    with ProcessPoolExecutor(args.workers) as pool:
        outcomes = list(pool.map(replay_log, find_logs(args.dirs, only)))
    errors = [(o.path, o.error) for o in outcomes if o.error is not None]
    print(f"{len(outcomes)} partite, {len(errors)} errori")
    for path, error in errors:
        first_line = error.partition("\n")[0]
        print(f"  {path}: {first_line}")
    for reason, n in Counter(o.truncation for o in outcomes if o.truncation).most_common():
        print(f"  troncate ({n}): {reason}")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
