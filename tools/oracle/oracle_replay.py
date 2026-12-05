"""Oracolo, opzione A (T2.3): ricostruisce gli stati intermedi dai salvataggi del gioco.

Ogni salvataggio contiene:
- `currentState`: stato completo (albero di entità);
- `displayActions`: gli eventi avvenuti DOPO il salvataggio precedente (attributi modificati,
  pezzi spostati, entità aggiunte, inizio/fine delle azioni).
Applicando gli eventi del salvataggio N allo stato del salvataggio N-1 si ottiene lo stato N
(verificato: differenze solo negli attributi di interfaccia in BOOKKEEPING). Così si hanno
tutti gli stati intermedi, anche durante i turni delle IA.

Opzione B (T2.5b): i log della mod (BepInEx/oracle_logs/<gameID>.jsonl) contengono lo stato
iniziale, TUTTI i messaggi del motore e istantanee dello stato completo a ogni inizio turno.
`check_game_log` riparte dallo stato iniziale, applica i messaggi del flusso senza destinatario
(to == "") e confronta con ogni istantanea.

Uso: uv run python tools/oracle/oracle_replay.py extracted/saves/Fall_*.json   (verifica la catena)
     uv run python tools/oracle/oracle_replay.py --log <gameID>.jsonl ...     (verifica i log della mod)
"""
from __future__ import annotations

import argparse
import copy
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Attributi che non sono stato di gioco: selezioni in attesa dell'interfaccia, log, puntatori
# di undo. Vengono ignorati nel confronto.
# 190088: registrazioni per l'"annulla" dentro l'entità nascosta UndoStack; nessun messaggio la
# aggiorna e compare solo in alcune istantanee (T2.5b, es. a fine partita).
BOOKKEEPING = {100085, 100086, 600002, 600003, 500220, 190088}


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
    apply_in_place(s, events)
    return s


def apply_in_place(s: State, events: list[dict[str, Any]]) -> None:
    """Come `apply_events`, ma modifica lo stato dato (per scorrere un log lungo)."""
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


def _norm(value: Any) -> Any:
    """Le istantanee del gioco omettono gli attributi vuoti: lista vuota ≡ attributo assente."""
    return None if value == [] else value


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
        bad = sorted(k for k in keys if _norm(x.attrs.get(k)) != _norm(y.attrs.get(k)))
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


def _state_value(state_json: dict[str, Any]) -> dict[str, Any]:
    """SerializedGameState con o senza involucro {"name", "value"}."""
    return state_json if "entities" in state_json else state_json["value"]


def check_game_log(path: Path) -> list[tuple[int, list[str]]]:
    """Log della mod: replay dei messaggi senza destinatario, confronto a ogni istantanea.
    Restituisce (seq dell'istantanea, differenze) per ogni istantanea."""
    state: State | None = None
    pending: list[dict[str, Any]] = []  # messaggi non ancora applicati
    results = []
    for raw in path.read_text().splitlines():
        row = json.loads(raw)
        if "snapshot" in row:
            if state is None:
                raise ValueError(f"{path.name}: istantanea prima dello stato iniziale")
            state, pending = apply_events(state, pending), []
            snap = flatten(_state_value(row["snapshot"])["entities"])
            results.append((row["seq"], diff(state, snap)))
            continue
        if "msg" not in row or row["to"] != "":
            continue  # decisioni (T2.5c) e copie per i singoli giocatori (eventualmente offuscate)
        msg = row["msg"]["value"]["msg"] if row["msg"]["name"] == "SequenceMessage" else row["msg"]
        if msg["name"] == "SerializedGameState" and state is None:
            state = flatten(_state_value(msg)["entities"])
        else:
            pending.append(msg)
    return results


def _check_choice(req: dict[str, Any], resp: dict[str, Any]) -> str | None:
    """La risposta è tra le opzioni legali della richiesta? None se sì, altrimenti il motivo.

    Protocollo osservato (T2.5c): una risposta senza scelta (niente "selection" o lista vuota)
    = "passa", ammessa solo se la richiesta non è obbligatoria. Nei menu con più voci l'IA può
    indicare la voce con una selezione parziale e il motore completa l'azione (es. Recruit),
    quindi il minimo di bersagli non si verifica; si verificano voce, bersagli legali e massimo."""
    kind, q, r = req["name"], req["value"], resp["msg"]["value"]
    sel = r.get("selection")
    chosen_any = sel is not None and (
        kind != "SelectionWithTargetsRequired"
        or any(tr.get("entityList") for tr in sel["targetResponses"])
        or not all(q["targetMap"].get(sel["entityID"], [None]))  # voce senza bersagli: si sceglie l'entità
    )
    if not chosen_any:
        return "salto di una scelta obbligatoria" if q.get("forced", True) else None
    if kind == "SelectionWithTargetsRequired":
        infos = q["targetMap"].get(sel["entityID"])
        if infos is None:
            return f"voce {sel['entityID']} non tra quelle richieste"
        for info, tr in zip(infos, sel["targetResponses"]):
            chosen = tr.get("entityList", [])
            if not set(chosen) <= set(info["validTargets"]):
                return f"bersagli {chosen} non tra {info['validTargets']}"
            if len(chosen) > info.get("numberToSelect", len(chosen)):
                return f"{len(chosen)} bersagli, massimo {info['numberToSelect']}"
        return None
    if kind == "IntChoiceRequired":
        return None if q["min"] <= sel <= q["amount"] else f"{sel} fuori da {q['min']}..{q['amount']}"
    if kind == "ArchetypeCustomChoiceRequired":
        return None if 0 <= sel < len(q["buttons"]) else f"bottone {sel} su {len(q['buttons'])}"
    return f"tipo di richiesta sconosciuto {kind}"


def check_decisions(path: Path) -> tuple[int, list[str]]:
    """T2.5c: ogni risposta ha la sua richiesta (stesso counter) ed è tra le opzioni legali.
    Restituisce (numero di risposte, problemi)."""
    requests: dict[int, dict[str, Any]] = {}
    n, problems = 0, []
    for raw in path.read_text().splitlines():
        row = json.loads(raw)
        if "request" in row:
            requests[row["request"]["value"]["counter"]] = row["request"]
        elif "response" in row:
            n += 1
            counter = row["response"]["counter"]
            req = requests.pop(counter, None)
            if req is None:
                problems.append(f"risposta {counter} senza richiesta")
                continue
            why = _check_choice(req, row["response"])
            if why:
                problems.append(f"risposta {counter} ({req['name']}): {why}")
    return n, problems


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--log", action="store_true", help="i file sono log della mod (.jsonl)")
    args = parser.parse_args()
    if args.log:
        for path in args.paths:
            results = check_game_log(path)
            bad = [(seq, p) for seq, p in results if p]
            status = "OK" if not bad else f"{len(bad)} istantanee diverse, prima a seq {bad[0][0]}: {bad[0][1][:3]}"
            n, problems = check_decisions(path)
            if problems:
                status += f" | decisioni: {len(problems)} problemi su {n}: {problems[:2]}"
            elif n:
                status += f" | {n} decisioni OK"
            print(f"{path.name}: {len(results)} istantanee, {status}")
        return
    for a, b, problems in check_chain(sorted(args.paths)):
        status = "OK" if not problems else f"{len(problems)} differenze: {problems[:3]}"
        print(f"{a} -> {b}: {status}")


if __name__ == "__main__":
    main()
