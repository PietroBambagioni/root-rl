"""Log dell'oracolo (T2.5b/c) → replay per il motore Rust (T3.3/T3.4, `replay.rs`).

Il motore non riproduce le domande del gioco una per una (protocolli diversi), quindi il replay
confronta lo **stato visibile**: a ogni richiesta di decisione dell'oracolo si registra una
proiezione dello stato (pezzi per radura, punti, mani, mazzo, scarti, oggetti, Decreto). Il
motore cerca le azioni che portano da una proiezione alla successiva; se non le trova, è una
differenza di regole.

Il caso: l'ordine iniziale del mazzo e l'ordine dopo ogni rimescolamento (sequenza `Refill`)
vengono dal log; i dadi li prova tutti il motore (sono pochi e la proiezione li distingue).

Uso: uv run python tools/oracle_to_replay.py <log.jsonl>... --out extracted/oracle_replays
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from oracle_replay import State, _state_value, apply_in_place, flatten

FACTIONS = {"MarquiseDeCat": "Marquise", "EyrieDynasties": "Eyrie"}
DECREE = ["RecruitDecree", "MoveDecree", "BattleDecree", "BuildDecree"]
VIZIER = "root.eyrie.loyalvizier"


def _children(s: State, eid: str, name: str | None = None) -> list[str]:
    return [c for c in s[eid].children if name is None or s[c].name == name]


def _child(s: State, eid: str, name: str) -> str:
    (c,) = _children(s, eid, name)
    return c


def _kind(s: State, eid: str) -> str:
    """Nome della carta come in `data/cards/base.json` (es. `fox_anvil`); Visir: `vizier`."""
    a = s[eid].attrs
    if a.get(10140, {}).get("id") == VIZIER:
        return "vizier"
    return a[10020]


def seats(s: State, root: str) -> list[str]:
    """Entità dei giocatori nell'ordine di turno (= ordine dei figli del tavolo)."""
    return [c for c in s[root].children if s[c].attrs.get(500011) in FACTIONS]


def project(s: State, root: str) -> dict[str, Any]:
    """Proiezione dello stato confrontabile con quella del motore (`replay.rs`, `Projection`)."""
    players = seats(s, root)
    seat = {s[p].attrs[500011]: i for i, p in enumerate(players)}
    board = []
    nodes = [c for c in _children(s, _child(s, root, "Board")) if s[c].attrs.get(500000) == "Clearing"]
    for node in sorted(nodes, key=lambda c: int(s[c].attrs[500002])):
        warriors = [0] * len(players)
        buildings, tokens, ruin = [], [], False
        for piece in s[node].children:
            a = s[piece].attrs
            kind = a.get(500009)
            if kind == "Warrior":
                warriors[seat[a[500011]]] += 1
            elif kind == "Building" and a.get(500008) == "Ruin":
                ruin = True
            elif kind == "Building":
                buildings.append([a[500008], seat[a[500011]]])
            elif kind == "Token":
                tokens.append([a[500010], seat[a[500011]]])
        board.append({"warriors": warriors, "buildings": sorted(buildings), "tokens": sorted(tokens), "ruin": ruin})

    def kinds(area: str, ordered: bool = False) -> list[str]:
        k = [_kind(s, c) for c in s[area].children]
        return k if ordered else sorted(k)

    def items(area: str) -> list[str]:
        return sorted(s[c].attrs[500005].lower() for c in s[area].children)

    eyrie = []
    for p in players:
        if s[p].attrs[500011] != "EyrieDynasties":
            eyrie.append(None)
            continue
        leader = _children(s, _child(s, p, "ActiveLeader"))
        eyrie.append({
            "leader": s[leader[0]].attrs[10020] if leader else None,
            "available": kinds(_child(s, p, "Deck")),
            "decree": [kinds(_child(s, p, col)) for col in DECREE],
        })
    return {
        "vp": [int(s[p].attrs.get(500017, 0)) for p in players],
        "hands": [kinds(_child(s, p, "Hand")) for p in players],
        "board": board,
        "deck": kinds(_child(s, root, "Deck"), ordered=True),
        "discard": kinds(_child(s, root, "Discard")),
        "items": items(_child(s, root, "ItemArea")),
        "player_items": [items(_child(s, p, "ItemArea")) for p in players],
        "persistent": [kinds(_child(s, p, "PersistentArea")) for p in players],
        "eyrie": eyrie,
    }


def convert(path: Path) -> dict[str, Any]:
    state: State | None = None
    root = ""
    refills: list[list[str]] = []
    checkpoints: list[dict[str, Any]] = []
    out: dict[str, Any] = {"game": path.stem, "winner": None}

    def checkpoint(seq: int) -> None:
        proj = project(state, root)
        if not checkpoints or checkpoints[-1]["state"] != proj:
            checkpoints.append({"seq": seq, "state": proj})

    for raw in path.read_text().splitlines():
        row = json.loads(raw)
        seq = int(row["seq"])
        if "request" in row and state is not None:
            checkpoint(seq)
            continue
        if "msg" not in row or row["to"] != "":
            continue
        msg = row["msg"]["value"]["msg"] if row["msg"]["name"] == "SequenceMessage" else row["msg"]
        if msg["name"] == "SerializedGameState":
            if state is None:
                state = flatten(_state_value(msg)["entities"])
                root = next(e for e, v in state.items() if v.parent is None)
                out["map"] = state[_child(state, root, "Board")].attrs[500189].lower()
                out["factions"] = [FACTIONS[state[p].attrs[500011]] for p in seats(state, root)]
                out["deck"] = project(state, root)["deck"]
            continue
        if msg["name"] == "GameResults":
            won = [r["faction"] for r in msg["value"]["results"] if r["didWin"]]
            out["winner"] = out["factions"].index(FACTIONS[won[0]]) if won else None
        apply_in_place(state, [msg])
        if msg["name"] == "StopSequence" and msg["value"]["name"].startswith("Refill"):
            refills.append(project(state, root)["deck"])
    if not checkpoints:
        raise ValueError(f"{path.name}: nessuna decisione nel log (serve la mod con T2.5c)")
    checkpoint(seq)  # stato finale
    out["refills"] = refills
    out["checkpoints"] = checkpoints
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("logs", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for log in args.logs:
        try:
            replay = convert(log)
        except ValueError as err:
            print(f"saltato: {err}")
            continue
        (args.out / f"{log.stem}.json").write_text(json.dumps(replay))
        print(f"{log.stem}: {replay['map']} {replay['factions']}, {len(replay['checkpoints'])} punti di controllo, {len(replay['refills'])} rimescolamenti")


if __name__ == "__main__":
    main()
