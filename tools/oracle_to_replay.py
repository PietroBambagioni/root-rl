"""Log dell'oracolo (T2.5b/c) → replay per il motore Rust (T3.3/T3.4, `replay.rs`).

Il motore non riproduce le domande del gioco una per una (protocolli diversi), quindi il replay
confronta lo **stato visibile**: a ogni richiesta di decisione dell'oracolo si registra una
proiezione dello stato (pezzi per radura, punti, mani, mazzo, scarti, oggetti, Decreto,
sostenitori e ufficiali). Il motore cerca le azioni che portano da una proiezione alla
successiva; se non le trova, è una differenza di regole.

Il caso: l'ordine iniziale del mazzo viene dal log; dopo un rimescolamento (sequenza `Refill`) il
gioco non manda l'ordine vero (le carte entrano nel mazzo in posizioni 0, 1, ... ma si pescano in
un altro ordine), quindi lo si ricostruisce dalle carte che escono dal mazzo dopo, più le restanti
in un ordine qualsiasi. I dadi li prova tutti il motore (sono pochi e la proiezione li distingue).

Dove il gioco si allontana dalla Law (e il motore segue la Law) il replay si tronca (`truncated`):
- rimescolamento alla pesca successiva invece che appena il mazzo è vuoto (Law 2.1), quando nel
  frattempo sono cambiati gli scarti: da lì le pescate non si possono più confrontare;
- "Cancel" dell'Eyrie sul numero di guerrieri di una carta Muovi del Decreto: per il gioco la carta
  è risolta senza muovere, per la Law 7.5.2 no.

Punti dell'Alleanza: il gioco digitale dà per la n-esima simpatia i punti della casella n-1 della
plancia (la prima vale 0), la Law 8.4.2.III quelli della casella scoperta (la prima vale 1). Il
convertitore aggiunge la differenza a ogni simpatia piazzata; se con questi punti l'Alleanza arriva
a 30 prima che nel gioco, la partita per la Law è sua (Law 3.1) e il replay si tronca lì.

Uso: uv run python tools/oracle_to_replay.py <log.jsonl>... --out extracted/oracle_replays
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from oracle_replay import State, _state_value, apply_in_place, flatten

FACTIONS = {"MarquiseDeCat": "Marquise", "EyrieDynasties": "Eyrie", "WoodlandAlliance": "Alliance"}
DECREE = ["RecruitDecree", "MoveDecree", "BattleDecree", "BuildDecree"]
VIZIER = "root.eyrie.loyalvizier"
NUMBER_TO_MOVE = "tuber.canis.actions.MovePiece.NumberToMove"
DECREE_MOVE = "EyrieDynastiesDaylightAction_Move"
# Law 8.4.2.III: punti delle caselle Simpatia (plancia) e quelli che dà il gioco digitale (dai
# log; la decima casella non si è mai vista)
SYMPATHY_VP_LAW = [1, 1, 1, 2, 2, 3, 4, 4, 4, 4]
SYMPATHY_VP_DIGITAL = [0, 1, 1, 1, 2, 2, 3, 4, 4]
WINNING_VP = 30


def sympathy_bonus(on_map: int) -> int | None:
    """Punti da aggiungere a quelli del gioco per una simpatia piazzata con `on_map` già sulla
    mappa; None se il gioco digitale non è noto per quella casella."""
    if on_map >= len(SYMPATHY_VP_DIGITAL):
        return None
    return SYMPATHY_VP_LAW[on_map] - SYMPATHY_VP_DIGITAL[on_map]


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


def suits(s: State, root: str) -> list[str]:
    """Seme di ogni radura (sull'Inverno lo assegna il gioco al setup)."""
    nodes = [c for c in _children(s, _child(s, root, "Board")) if s[c].attrs.get(500000) == "Clearing"]
    return [s[c].attrs[500001].lower() for c in sorted(nodes, key=lambda c: int(s[c].attrs[500002]))]


def project(s: State, root: str) -> dict[str, Any]:
    """Proiezione dello stato confrontabile con quella del motore (`replay.rs`, `Projection`)."""
    players = seats(s, root)
    seat = {s[p].attrs[500011]: i for i, p in enumerate(players)}
    board = []
    plan = _child(s, root, "Board")
    nodes = [c for c in _children(s, plan) if s[c].attrs.get(500000) == "Clearing"]
    index = {c: int(s[c].attrs[500002]) for c in nodes}
    # Law M.4.2: segnalini dei sentieri chiusi rimasti (le due radure in 500181; tolto il
    # segnalino, Law M.4.3, il gioco lascia l'entità con la lista vuota)
    markers = [s[c].attrs.get(500181) for c in _children(s, plan, "ClosedPath")]
    closed = sorted(sorted(index[n] for n in m) for m in markers if m)
    # Law M.3.5: il Traghetto è un pezzo nella radura
    ferry = next((index[c] for c in nodes if _children(s, c, "Ferry")), None)
    for node in sorted(nodes, key=lambda c: index[c]):
        warriors = [0] * len(players)
        buildings, tokens, ruin = [], [], False
        for piece in s[node].children:
            a = s[piece].attrs
            kind = a.get(500009)
            if kind == "Warrior":
                warriors[seat[a[500011]]] += 1
            elif kind == "Building" and a.get(500008) == "Ruin":
                ruin = True
            elif kind == "Building" and a.get(500008) == "Base":
                # Law 8.1.1: una base per seme; il motore la scrive `Base(<Seme>)`
                buildings.append([f"Base({a[500001]})", seat[a[500011]]])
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
    # Law 8.2.3: sostenitori; ufficiali = guerrieri nella pila degli ufficiali
    alliance = [
        {"supporters": kinds(_child(s, p, "Supporters")), "officers": len(_children(s, _child(s, p, "OfficerPile")))}
        if s[p].attrs[500011] == "WoodlandAlliance" else None
        for p in players
    ]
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
        "alliance": alliance,
        "closed_paths": closed,
        "ferry": ferry,
    }


def convert(path: Path) -> dict[str, Any]:
    state: State | None = None
    root = ""
    refills: list[list[str]] = []
    checkpoints: list[dict[str, Any]] = []
    out: dict[str, Any] = {"game": path.stem, "winner": None, "truncated": None}
    deck = discard = ""
    emptied: list[str] | None = None  # scarti quando il mazzo si è svuotato (Law 2.1)
    decree_move = cancel_counts = False
    bonus = 0  # punti della Law in più per l'Alleanza (vedi `sympathy_bonus`)
    drawn: list[str] = []  # carte uscite dal mazzo dopo l'ultimo rimescolamento

    def close_refill() -> None:
        """L'ultimo rimescolamento nell'ordine in cui le carte sono uscite, poi le altre."""
        if not refills:
            return
        rest = list(refills[-1])
        for c in drawn:
            rest.remove(c)
        refills[-1] = drawn + rest

    def checkpoint(seq: int) -> bool:
        """Registra lo stato; True se per la Law l'Alleanza ha appena vinto (Law 3.1)."""
        proj = project(state, root)
        if bonus:
            a = out["factions"].index("Alliance")
            proj["vp"][a] += bonus
            if proj["vp"][a] >= WINNING_VP > proj["vp"][a] - bonus:
                out["winner"] = a
                out["truncated"] = {"seq": seq, "reason": "l'Alleanza arriva a 30 con i punti Simpatia della Law"}
        if not checkpoints or checkpoints[-1]["state"] != proj:
            checkpoints.append({"seq": seq, "state": proj})
        return out["truncated"] is not None

    def on_map(owner: str) -> int:
        return sum(1 for e in state.values() if e.attrs.get(500010) == "Sympathy"
                   and e.attrs.get(500011) == owner and state[e.parent].attrs.get(500000) == "Clearing")

    for raw in path.read_text().splitlines():
        row = json.loads(raw)
        seq = int(row["seq"])
        if "request" in row and state is not None:
            if checkpoint(seq):
                break
            req = row["request"]["value"]
            prompt = (req.get("prompt") or {}).get("id", "")
            eyrie = any(a["name"] == 500011 and a["value"] == "EyrieDynasties" for a in req.get("attributes", []))
            if prompt != NUMBER_TO_MOVE and not prompt.endswith("SelectDestination"):
                decree_move = prompt.endswith(DECREE_MOVE)
            cancel_counts = prompt == NUMBER_TO_MOVE and eyrie and decree_move
            continue
        if "response" in row and cancel_counts:
            cancel_counts = False
            if row["response"]["msg"]["value"].get("selection") == 0:
                out["truncated"] = {"seq": seq, "reason": "Cancel dell'Eyrie su una carta Muovi del Decreto"}
                break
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
                out["suits"] = suits(state, root)
                out["deck"] = project(state, root)["deck"]
                deck, discard = _child(state, root, "Deck"), _child(state, root, "Discard")
            continue
        if msg["name"] == "GameResults":
            won = [r["faction"] for r in msg["value"]["results"] if r["didWin"]]
            out["winner"] = out["factions"].index(FACTIONS[won[0]]) if won else None
        if refills and msg["name"] == "EntityMoved" and msg["value"]["sourceID"] == deck:
            drawn.append(_kind(state, msg["value"]["entityID"]))
        if msg["name"] == "EntityMoved":
            piece = state[msg["value"]["entityID"]].attrs
            if piece.get(500010) == "Sympathy" and state[msg["value"]["destinationID"]].attrs.get(500000) == "Clearing":
                extra = sympathy_bonus(on_map(piece[500011]))
                if extra is None:
                    out["truncated"] = {"seq": seq, "reason": "decima simpatia: punti del gioco digitale non noti"}
                    break
                bonus += extra
        apply_in_place(state, [msg])
        if deck and emptied is None and not state[deck].children:
            emptied = sorted(_kind(state, c) for c in state[discard].children)
        if msg["name"] == "StopSequence" and msg["value"]["name"].startswith("Refill"):
            refill = project(state, root)["deck"]
            if emptied is not None and sorted(refill) != emptied:
                out["truncated"] = {"seq": seq, "reason": "rimescolamento con scarti diversi da quelli della Law 2.1"}
                break
            emptied = None
            close_refill()
            drawn = []
            refills.append(refill)
    if not checkpoints:
        raise ValueError(f"{path.name}: nessuna decisione nel log (serve la mod con T2.5c)")
    if out["truncated"] is None:
        checkpoint(seq)  # stato finale
    close_refill()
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
        cut = f", troncato a {replay['truncated']['seq']}: {replay['truncated']['reason']}" if replay["truncated"] else ""
        print(f"{log.stem}: {replay['map']} {replay['factions']}, {len(replay['checkpoints'])} punti di controllo, {len(replay['refills'])} rimescolamenti{cut}")


if __name__ == "__main__":
    main()
