"""Test del replayer dei salvataggi (tools/oracle_replay.py)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from oracle_replay import Entity, apply_events, check_chain, diff, load_save  # noqa: E402

SAVES = Path(__file__).resolve().parent.parent / "extracted/saves"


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
