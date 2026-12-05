"""Cosa cambia fra due punti di controllo di un log della mod, e i messaggi in mezzo (T4.7).

Quando il replay si ferma ("punto di controllo K/N irraggiungibile"), il motore non sa arrivare
al punto K dal punto K-1. Lo script stampa le differenze fra le due proiezioni (mazzo escluso) e
le richieste, le risposte e i messaggi del log fra i due punti, con nomi leggibili per radure,
carte, pezzi e giocatori.

Uso: uv run python tools/oracle/replay_diff.py LOG.jsonl K [--from-seq SEQ]
  K è l'indice (da 0) del punto di controllo nell'errore del replay.
  --from-seq fa partire i messaggi da SEQ invece che dal punto K-1.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "tools" / "oracle") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools" / "oracle"))

from oracle_replay import State, _state_value, apply_in_place, flatten  # noqa: E402
from oracle_to_replay import FACTIONS, convert  # noqa: E402

# Attributi delle entità (docs/save_format.md)
NODE_TYPE, NODE_INDEX, CARD = 500000, 500002, 10020
PIECE_KIND, PIECE_TYPE, TOKEN_TYPE, FACTION = 500009, 500008, 500010, 500011
# Messaggi senza informazioni utili qui
SILENT = {"EntityAdded", "EntityIntroduced", "AttributeRemoved", "EntityDestroyed"}


def flat_items(value: Any, prefix: str = "") -> Iterator[tuple[str, Any]]:
    """Foglie (percorso, valore) di una proiezione. Dizionari e liste di oggetti si aprono; le
    liste di valori semplici e quelle di coppie [nome, giocatore] restano intere."""
    if isinstance(value, dict):
        for k, v in value.items():
            yield from flat_items(v, f"{prefix}.{k}" if prefix else str(k))
    elif (
        isinstance(value, list)
        and any(isinstance(x, (dict, list)) for x in value)
        and not all(isinstance(x, list) and len(x) == 2 and isinstance(x[0], str) for x in value)
    ):
        for i, v in enumerate(value):
            yield from flat_items(v, f"{prefix}[{i}]")
    else:
        yield prefix, value


def projection_delta(prev: dict[str, Any], cur: dict[str, Any]) -> list[tuple[str, Any, Any]]:
    """Campi diversi fra due proiezioni come (percorso, prima, dopo), mazzo escluso."""
    a, b = dict(flat_items(prev)), dict(flat_items(cur))
    return [
        (k, a.get(k), b.get(k))
        for k in sorted(a.keys() | b.keys())
        if a.get(k) != b.get(k) and not k.startswith("deck")
    ]


def label(state: State, root: str, eid: str) -> str:
    """Nome leggibile di un'entità: radura, carta, pezzo, giocatore, o nome con proprietario."""
    e = state.get(eid)
    if e is None:
        return eid[:8]
    a = e.attrs
    if a.get(NODE_TYPE) == "Clearing":
        return f"radura{a.get(NODE_INDEX)}"
    if CARD in a:
        return f"carta:{a[CARD]}"
    if a.get(PIECE_KIND):
        kind = a.get(PIECE_TYPE) or a.get(TOKEN_TYPE) or ""
        return f"{a[PIECE_KIND]}:{kind}:{str(a.get(FACTION) or '')[:8]}"
    if a.get(FACTION) in FACTIONS and e.parent == root:
        return f"giocatore:{a[FACTION]}"
    parent = state.get(e.parent) if e.parent else None
    owner = parent.attrs.get(FACTION) if parent is not None else None
    return f"{e.name}@{owner[:8]}" if owner in FACTIONS else e.name


def _request_line(state: State, root: str, seq: int, request: dict[str, Any]) -> str:
    v = request["value"]
    prompt = (v.get("prompt") or {}).get("id", "").split("tuber.canis.")[-1]
    targets = [
        f"{label(state, root, k)}->{[label(state, root, x) for t in (tis or []) for x in (t.get('validTargets') or [])][:6]}"
        for k, tis in (v.get("targetMap") or {}).items()
    ]
    buttons = [b.get("id", b) if isinstance(b, dict) else b for b in (v.get("buttons") or [])]
    return f"{seq} REQ {request['name']} {prompt} {targets} {buttons}"[:400]


def _response_line(state: State, root: str, seq: int, response: dict[str, Any]) -> str:
    sel = response["msg"]["value"].get("selection")
    if not isinstance(sel, dict):
        return f"{seq} RSP {sel}"
    entity = label(state, root, sel["entityID"]) if sel.get("entityID") else ""
    targets = [[label(state, root, x) for x in t.get("entityList", [])] for t in sel.get("targetResponses", [])]
    return f"{seq} RSP {entity} {targets}"[:300]


def _message_line(state: State, root: str, seq: int, msg: dict[str, Any]) -> str | None:
    name, v = msg["name"], msg.get("value", {})
    if name in SILENT:
        return None
    if name == "AttributeModified":
        value = json.dumps(v["attribute"]["value"])[:140]
        return f"{seq}   attr {label(state, root, v['entityID'])} {v['attribute']['name']}={value}"
    if name == "EntityMoved":
        src, dst = label(state, root, v.get("sourceID", "")), label(state, root, v["destinationID"])
        return f"{seq}   move {label(state, root, v['entityID'])}: {src} -> {dst}"
    if name in ("StartSequence", "StopSequence"):
        return f"{seq} {name} {v.get('name')}"
    return f"{seq}   {name} {json.dumps(v)[:160]}"


def log_lines(path: Path, lo: int, hi: int) -> Iterator[str]:
    """Una riga per richiesta, risposta e messaggio del log con seq fra `lo` e `hi`. I nomi
    vengono dallo stato del gioco ricostruito come in `oracle_to_replay.convert`."""
    state: State = {}
    root = ""
    for raw in path.read_text().splitlines():
        row = json.loads(raw)
        seq = int(row["seq"])
        if seq > hi:
            return
        if "request" in row or "response" in row:
            if seq >= lo:
                yield (
                    _request_line(state, root, seq, row["request"])
                    if "request" in row
                    else _response_line(state, root, seq, row["response"])
                )
            continue
        if "msg" not in row or row.get("to") != "":
            continue
        msg = row["msg"]["value"]["msg"] if row["msg"]["name"] == "SequenceMessage" else row["msg"]
        if msg["name"] == "SerializedGameState":
            if not state:
                state = flatten(_state_value(msg)["entities"])
                root = next(e for e, v in state.items() if v.parent is None)
            continue
        if not state:
            continue
        if seq >= lo and (line := _message_line(state, root, seq, msg)) is not None:
            yield line
        apply_in_place(state, [msg])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Differenze fra due punti di controllo di un log della mod.")
    parser.add_argument("log", type=Path)
    parser.add_argument("point", type=int, help="indice (da 0) del punto di controllo irraggiungibile")
    parser.add_argument("--from-seq", type=int, help="primo seq dei messaggi da stampare")
    args = parser.parse_args(argv)
    rep = convert(args.log)
    cps = rep["checkpoints"]
    if not 1 <= args.point < len(cps):
        parser.error(f"il punto va da 1 a {len(cps) - 1}")
    prev, cur = cps[args.point - 1], cps[args.point]
    print(f"punti {args.point - 1} (seq {prev['seq']}) -> {args.point} (seq {cur['seq']}) | fazioni {rep['factions']}")
    for key, before, after in projection_delta(prev["state"], cur["state"]):
        print(f"  Δ {key}: {before} -> {after}")
    lo = prev["seq"] if args.from_seq is None else args.from_seq
    for line in log_lines(args.log, lo, cur["seq"]):
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
