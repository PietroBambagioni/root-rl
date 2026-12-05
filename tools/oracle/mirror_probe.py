"""Cosa permette il motore subito prima di un punto di controllo irraggiungibile (T4.7).

Porta lo specchio del motore (`root_rs.OracleMirror`) lungo i punti di controllo di un log della
mod fino al punto K-1 e, per ogni decisore candidato, stampa la domanda in sospeso, le azioni
legali e i punti vittoria. Le AZIONI (indici delle azioni legali) vengono giocate in ordine,
stampando lo stesso dopo ciascuna: serve a vedere dove porta la mossa che il gioco ha fatto.

Uso: uv run python tools/oracle/mirror_probe.py LOG.jsonl K [AZIONI...]
  K è l'indice (da 0) del punto di controllo nell'errore del replay.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "tools" / "oracle") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools" / "oracle"))

import root_rs  # noqa: E402
from oracle_to_replay import convert  # noqa: E402


def mirror_until(rep: dict[str, Any], point: int) -> tuple[Any, list[tuple[int, str]]]:
    """Specchio sincronizzato sui punti di controllo 0..point-1 del replay convertito, con le
    sincronizzazioni fallite come (indice del punto, errore)."""
    mirror = root_rs.OracleMirror(
        (ROOT / "data" / "maps" / f"{rep['map']}.json").read_text(),
        (ROOT / "data" / "cards" / "base.json").read_text(),
        rep["factions"],
        rep["suits"],
        rep["deck"],
        rep.get("quests"),
        rep.get("ruin_items"),
    )
    failures: list[tuple[int, str]] = []
    rolls = 0
    for i, cp in enumerate(rep["checkpoints"][:point]):
        state = cp["state"]
        # lo specchio tiene i dadi anche se la sincronizzazione fallisce
        dice, rolls = rep["dice"][rolls : state["rolls"]], state["rolls"]
        # come il replay del motore: tutti i rimescolamenti subito, si usano in ordine
        refills = rep["refills"] if i == 0 else []
        try:
            mirror.sync(json.dumps(state), dice, refills, [])
        except ValueError as e:
            failures.append((i, str(e)))
    return mirror, failures


def _show(game: Any, title: str) -> None:
    print(f"{title} | {game.describe_pending()[:300]}")
    print("   legali:", game.describe_legal()[:40])
    print("   pv:", [game.vp(p) for p in range(game.num_players)])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stato del motore prima di un punto di controllo di un log della mod.")
    parser.add_argument("log", type=Path)
    parser.add_argument("point", type=int, help="indice (da 0) del punto di controllo irraggiungibile")
    parser.add_argument("actions", type=int, nargs="*", help="indici di azioni legali da giocare in ordine")
    args = parser.parse_args(argv)
    rep = convert(args.log)
    cps = rep["checkpoints"]
    if not 1 <= args.point < len(cps):
        parser.error(f"il punto va da 1 a {len(cps) - 1}")
    mirror, failures = mirror_until(rep, args.point)
    for i, err in failures:
        lines = err.splitlines()
        # il dettaglio serve solo per l'ultimo punto, gli altri bastano in una riga
        for line in lines if i == args.point - 1 else lines[:1]:
            print(f"sync fallita al punto {i} (seq {cps[i]['seq']}): {line[:400]}")
    deciders = mirror.candidate_deciders()
    print(f"specchio al punto {args.point - 1} (seq {cps[args.point - 1]['seq']}): {len(deciders)} nodi candidati")
    # `state(decider)` dà il primo nodo che aspetta quel giocatore: un decisore basta una volta
    for decider in dict.fromkeys(deciders):
        game = mirror.state(decider)
        if game is None:
            continue
        _show(game, f"decisore {decider}")
        for action in args.actions:
            try:
                game.step(action)
            except ValueError as e:  # azione non legale per questo decisore
                print(f"  {e}")
                break
            game.resolve_chances()
            _show(game, f"  dopo {action}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
