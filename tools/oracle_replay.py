"""Oracolo, opzione A (T2.3): ricostruisce gli stati intermedi dai salvataggi del gioco.

Ogni salvataggio contiene:
- `currentState`: stato completo (albero di entità);
- `displayActions`: gli eventi avvenuti DOPO il salvataggio precedente (attributi modificati,
  pezzi spostati, entità aggiunte, inizio/fine delle azioni).
Applicando gli eventi del salvataggio N allo stato del salvataggio N-1 si ottiene lo stato N
(verificato: differenze solo negli attributi di interfaccia in BOOKKEEPING). Così si hanno
tutti gli stati intermedi, anche durante i turni delle IA.

Uso: uv run python tools/oracle_replay.py extracted/saves/Fall_*.json   (verifica la catena)
"""
from __future__ import annotations

import copy
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Attributi che non sono stato di gioco: selezioni in attesa dell'interfaccia, log, puntatori
# di undo. Vengono ignorati nel confronto.
BOOKKEEPING = {100085, 100086, 600002, 600003, 500220}


@dataclass
class Entity:
    name: str
    parent: str | None
    attrs: dict[int, Any] = field(default_factory=dict)
    children: list[str] = field(default_factory=list)


State = dict[str, Entity]  # entityID -> Entity


@dataclass
class Save:
    created_at: int
    turn: int
    state: State
    events: list[dict[str, Any]]  # ogni evento: {"name": tipo, "value": dati}


def flatten(root: dict[str, Any]) -> State:
    """Albero di entità del salvataggio → dizionario piatto per ID."""
    state: State = {}

    def walk(e: dict[str, Any], parent: str | None) -> None:
        state[e["entityID"]] = Entity(
            name=e["entityName"],
            parent=parent,
            attrs={a["name"]: a["value"] for a in e["attributes"]},
            children=[c["entityID"] for c in e.get("children", [])],
        )
        for c in e.get("children", []):
            walk(c, e["entityID"])

    walk(root, None)
    return state


def load_save(path: Path) -> Save:
    d = json.loads(path.read_text())
    player = next(iter(d["playerStates"].values()))
    return Save(
        created_at=d["createdAt"],
        turn=d["turnNumber"],
        state=flatten(d["currentState"]["value"]["entities"]),
        events=[a["value"]["msg"] for a in player["displayActions"]],
    )


def apply_events(state: State, events: list[dict[str, Any]]) -> State:
    """Applica gli eventi a una copia dello stato. Solleva KeyError se un evento cita
    un'entità sconosciuta (= manca un salvataggio nella catena)."""
    s = copy.deepcopy(state)
    for msg in events:
        kind, v = msg["name"], msg["value"]
        if kind == "AttributeModified":
            s[v["entityID"]].attrs[v["attribute"]["name"]] = v["attribute"]["value"]
        elif kind == "EntityMoved":
            e, dst = s[v["entityID"]], s[v["destinationID"]]
            if e.parent is not None and v["entityID"] in s[e.parent].children:
                s[e.parent].children.remove(v["entityID"])
            pos = min(max(v.get("positionInParent", 0), 0), len(dst.children))
            dst.children.insert(pos, v["entityID"])
            e.parent = v["destinationID"]
        elif kind == "EntityAdded":
            e = s.setdefault(v["entityID"], Entity(name="?", parent=None))
            e.parent = v["parentEntityID"]
            parent = s[v["parentEntityID"]]
            if v["entityID"] not in parent.children:
                parent.children.append(v["entityID"])
        elif kind == "EntityIntroduced":
            e = s.setdefault(v["entityID"], Entity(name=v["entityName"], parent=None))
            e.name = v["entityName"]
            e.attrs.update({a["name"]: a["value"] for a in v.get("attributeMap", [])})
        # StartSequence/StopSequence/EffectPlayed/Selection*/TutorialEvent: non cambiano lo stato
    return s


def diff(a: State, b: State) -> list[str]:
    """Differenze di stato di gioco tra due stati (ignora BOOKKEEPING e l'ordine dei figli)."""
    out = []
    for eid in sorted(set(a) | set(b)):
        x, y = a.get(eid), b.get(eid)
        if x is None or y is None:
            out.append(f"{(x or y).name} {eid}: presente in un solo stato")
            continue
        if x.parent != y.parent:
            out.append(f"{x.name} {eid}: genitore diverso")
        keys = (set(x.attrs) | set(y.attrs)) - BOOKKEEPING
        bad = sorted(k for k in keys if x.attrs.get(k) != y.attrs.get(k))
        if bad:
            out.append(f"{x.name} {eid}: attributi diversi {bad}")
    return out


def check_chain(paths: list[Path]) -> list[tuple[str, str, list[str]]]:
    """Per ogni coppia consecutiva della stessa partita: replay(prev, eventi di cur) == cur?"""
    saves = [(p, load_save(p)) for p in paths]
    results = []
    for (p0, s0), (p1, s1) in zip(saves, saves[1:]):
        if s0.created_at != s1.created_at:
            continue  # partite diverse
        try:
            problems = diff(apply_events(s0.state, s1.events), s1.state)
        except KeyError as err:
            problems = [f"evento su entità sconosciuta {err}: salvataggio mancante nella catena?"]
        results.append((p0.name, p1.name, problems))
    return results


def main() -> None:
    paths = sorted(Path(p) for p in sys.argv[1:])
    for a, b, problems in check_chain(paths):
        status = "OK" if not problems else f"{len(problems)} differenze: {problems[:3]}"
        print(f"{a} -> {b}: {status}")


if __name__ == "__main__":
    main()
