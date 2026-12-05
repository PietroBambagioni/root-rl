"""Test del replayer dei salvataggi (tools/oracle/oracle_replay.py)."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "oracle"))
from oracle_replay import Entity, apply_events, check_chain, check_decisions, check_game_log, diff, load_save  # noqa: E402

SAVES = Path(__file__).resolve().parents[2] / "extracted/saves"
ORACLE_LOGS = Path(__file__).resolve().parents[2] / "extracted/oracle_logs"


def tiny_state():
    return {
        "board": Entity("Board", None, children=["c0", "c1"]),
        "c0": Entity("BoardNode_0", "board", children=["w1"]),
        "c1": Entity("BoardNode_1", "board"),
        "w1": Entity("Warrior", "c0", attrs={500047: "MarquiseDeCat"}),
    }


def ev(kind, **value):
    return {"name": kind, "value": value}


def test_move_add_modify():
    events = [
        ev("EntityMoved", entityID="w1", sourceID="c0", destinationID="c1", positionInParent=0),
        ev("EntityIntroduced", entityID="w2", entityName="Warrior", attributeMap=[]),
        ev("EntityAdded", entityID="w2", parentEntityID="c0", owningPlayerID="p"),
        ev("AttributeModified", entityID="c1", attribute={"name": 500047, "value": "MarquiseDeCat"}),
        ev("StartSequence", sequenceID="s", name="March", attributes=[]),
    ]
    s = apply_events(tiny_state(), events)
    assert s["w1"].parent == "c1" and s["c1"].children == ["w1"]
    assert s["c0"].children == ["w2"] and s["w2"].name == "Warrior"
    assert s["c1"].attrs[500047] == "MarquiseDeCat"


def test_original_state_untouched():
    original = tiny_state()
    apply_events(original, [ev("EntityMoved", entityID="w1", sourceID="c0", destinationID="c1")])
    assert original["w1"].parent == "c0"


def test_unknown_entity_raises():
    with pytest.raises(KeyError):
        apply_events(tiny_state(), [ev("AttributeModified", entityID="nope", attribute={"name": 1, "value": 2})])


def test_diff_ignores_bookkeeping():
    a, b = tiny_state(), tiny_state()
    b["board"].attrs[600002] = 999  # contatore del log: non è stato di gioco
    assert diff(a, b) == []
    b["w1"].parent = "c1"
    assert len(diff(a, b)) == 1


@pytest.mark.skipif(not SAVES.exists(), reason="salvataggi locali assenti (extracted/ non è nel repo)")
@pytest.mark.parametrize("game_map", ["Fall", "Lake", "Mountain", "Winter"])
def test_real_save_chains_replay_exactly(game_map):
    """Tratti con azioni delle IA (eventi StartSequence): il replay deve essere esatto.
    Le azioni dell'umano NON compaiono tra gli eventi (le esegue la sua interfaccia):
    in quei tratti si vede solo lo stato prima/dopo, quindi sono esclusi."""
    paths = sorted(SAVES.glob(f"{game_map}_suits-*_turn*_*.json"), key=lambda p: p.stem.rsplit("_", 1)[1])
    checked = 0
    for a, b, problems in check_chain(paths):
        if not any(e["name"] == "StartSequence" for e in load_save(SAVES / b).events):
            continue
        assert problems == [], f"{a} -> {b}: {problems[:3]}"
        checked += 1
    assert checked > 0, f"nessun tratto con azioni delle IA per {game_map}"


# --- T2.5b: log dei messaggi della mod (oracle_logs/<gameID>.jsonl) ---

def tree(attr_c1):
    """Stato serializzato come nel gioco: Board con due radure, un guerriero in c0."""
    return {"gameID": "g", "entities": {
        "entityID": "board", "entityName": "Board", "attributes": [], "children": [
            {"entityID": "c0", "entityName": "BoardNode_0", "attributes": [], "children": [
                {"entityID": "w1", "entityName": "Warrior", "attributes": [], "children": []}]},
            {"entityID": "c1", "entityName": "BoardNode_1", "attributes": [{"name": 500047, "value": attr_c1}],
             "children": []}]}}


def line(seq, to, msg):
    return json.dumps({"seq": seq, "to": to, "store": True,
                       "msg": {"name": "SequenceMessage", "value": {"msg": msg}}})


def write_log(tmp_path, snapshot_value):
    """Stato iniziale, una modifica, un messaggio per un giocatore (da ignorare), istantanea."""
    rows = [
        line(0, "", {"name": "SerializedGameState", "value": tree("x")}),
        line(1, "p1", ev("AttributeModified", entityID="c1", attribute={"name": 500047, "value": "solo-p1"})),
        json.dumps({"seq": 2, "request": {"Counter": 7}}),  # decisioni (T2.5c): non cambiano lo stato
        json.dumps({"seq": 2, "response": {"counter": 7, "msg": {}}}),
        line(2, "", ev("AttributeModified", entityID="c1", attribute={"name": 500047, "value": "y"})),
        json.dumps({"seq": 3, "snapshot": tree(snapshot_value)}),
        line(3, "", ev("StartSequence", sequenceID="s", name="PlayerTurn", attributes=[])),
    ]
    path = tmp_path / "g.jsonl"
    path.write_text("\n".join(rows) + "\n")
    return path


def test_game_log_matches_snapshot(tmp_path):
    results = check_game_log(write_log(tmp_path, "y"))
    assert results == [(3, [])]


def test_game_log_detects_mismatch(tmp_path):
    (seq, problems), = check_game_log(write_log(tmp_path, "z"))
    assert seq == 3 and problems == ["BoardNode_1 c1: attributi diversi [500047]"]


@pytest.mark.skipif(not ORACLE_LOGS.exists(), reason="log della mod assenti (extracted/ non è nel repo)")
def test_real_game_logs_replay_exactly():
    logs = sorted(ORACLE_LOGS.glob("*.jsonl"))
    assert logs, "nessun log in extracted/oracle_logs"
    for path in logs:
        results = check_game_log(path)
        assert results, f"{path.name}: nessuna istantanea"
        bad = [(seq, p[:3]) for seq, p in results if p]
        assert not bad, f"{path.name}: {bad[:3]}"


def test_diff_treats_empty_list_as_absent():
    # Le istantanee del gioco omettono gli attributi vuoti; il replay li ha come [] (T2.5b)
    a = {"p": Entity("Player", None, attrs={500121: []})}
    b = {"p": Entity("Player", None, attrs={})}
    assert diff(a, b) == []
    c = {"p": Entity("Player", None, attrs={500121: ["x"]})}
    assert diff(c, b) == ["Player p: attributi diversi [500121]"]


# --- T2.5c: decisioni (richiesta → risposta) ---

def decision_log(tmp_path, rows):
    path = tmp_path / "d.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return path


def req_targets(counter, valid, n=1, minimum=1):
    return {"seq": 0, "request": {"name": "SelectionWithTargetsRequired", "value": {"counter": counter, "targetMap": {
        "src": [{"validTargets": valid, "numberToSelect": n, "minimumToSelect": minimum}]}}}}


def resp_targets(counter, chosen):
    return {"seq": 0, "response": {"counter": counter, "msg": {"name": "SelectionWithTargets", "value": {
        "counter": counter, "selection": {"entityID": "src", "targetResponses": [
            {"entityList": chosen, "name": "EntityListTargetResponse"}]}}}}}


def req_int(counter, lo, hi):
    return {"seq": 0, "request": {"name": "IntChoiceRequired", "value": {"counter": counter, "min": lo, "amount": hi}}}


def req_buttons(counter, k):
    return {"seq": 0, "request": {"name": "ArchetypeCustomChoiceRequired",
                                  "value": {"counter": counter, "buttons": [[] for _ in range(k)]}}}


def resp_choice(counter, sel):
    return {"seq": 0, "response": {"counter": counter, "msg": {"name": "GameCustomChoice",
                                                               "value": {"counter": counter, "selection": sel}}}}


def test_decisions_valid(tmp_path):
    rows = [req_targets(1, ["a", "b"]), resp_targets(1, ["b"]), req_int(2, 1, 6), resp_choice(2, 6),
            req_buttons(3, 4), resp_choice(3, 3)]
    assert check_decisions(decision_log(tmp_path, rows)) == (3, [])


def test_decisions_detect_illegal_choices(tmp_path):
    rows = [req_targets(1, ["a", "b"]), resp_targets(1, ["z"]), req_int(2, 1, 6), resp_choice(2, 7),
            req_buttons(3, 4), resp_choice(3, 4), resp_choice(9, 0)]
    n, problems = check_decisions(decision_log(tmp_path, rows))
    assert n == 4 and len(problems) == 4
    assert problems[-1] == "risposta 9 senza richiesta"


def test_decisions_skip_only_when_not_forced(tmp_path):
    # Risposta senza "selection" = salta; ammessa solo se la richiesta non è obbligatoria
    skip = {"seq": 0, "response": {"counter": 1, "msg": {"name": "SelectionWithTargets", "value": {"counter": 1}}}}
    optional = req_targets(1, ["a"])
    optional["request"]["value"]["forced"] = False
    assert check_decisions(decision_log(tmp_path, [optional, skip])) == (1, [])
    forced = req_targets(1, ["a"])
    forced["request"]["value"]["forced"] = True
    n, problems = check_decisions(decision_log(tmp_path, [forced, skip]))
    assert problems == ["risposta 1 (SelectionWithTargetsRequired): salto di una scelta obbligatoria"]


def test_decisions_partial_menu_choice_and_empty_pass(tmp_path):
    # Nei menu l'IA indica la voce con una selezione parziale e il motore completa l'azione
    # (es. Recruit: 1 radura indicata, guerrieri in tutte le radure con reclutatore)
    partial = req_targets(1, ["a", "b"], n=2, minimum=2)
    # Lista vuota su una scelta facoltativa = passa (es. NoActions)
    optional = req_targets(2, [], n=1, minimum=1)
    optional["request"]["value"]["forced"] = False
    too_many = req_targets(3, ["a", "b"], n=1, minimum=1)
    rows = [partial, resp_targets(1, ["a"]), optional, resp_targets(2, []), too_many, resp_targets(3, ["a", "b"])]
    n, problems = check_decisions(decision_log(tmp_path, rows))
    assert n == 3 and problems == ["risposta 3 (SelectionWithTargetsRequired): 2 bersagli, massimo 1"]
