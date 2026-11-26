"""Test del replayer dei salvataggi (tools/oracle_replay.py)."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from oracle_replay import Entity, apply_events, check_chain, check_game_log, diff, load_save  # noqa: E402

SAVES = Path(__file__).resolve().parent.parent / "extracted/saves"
ORACLE_LOGS = Path(__file__).resolve().parent.parent / "extracted/oracle_logs"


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
