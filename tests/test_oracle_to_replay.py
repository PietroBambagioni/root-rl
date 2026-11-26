"""Test del convertitore log dell'oracolo → replay del motore (tools/oracle_to_replay.py)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from oracle_replay import Entity  # noqa: E402
from oracle_to_replay import convert, project  # noqa: E402

LOG = Path(__file__).resolve().parent.parent / "extracted/oracle_logs/a3fedc4c-23fe-461c-82f9-9d0df39efdd9.jsonl"


def tiny_table():
    """Tavolo con una radura, un giocatore Marquise e una carta in mano."""
    e = {
        "root": Entity("TuberPlaymat", None, children=["board", "deck", "disc", "items", "cat"]),
        "board": Entity("Board", "root", children=["c0"]),
        "c0": Entity("BoardNode_0", "board", {500000: "Clearing", 500002: "0"}, ["w", "saw", "wood", "ruin"]),
        "w": Entity("Warrior", "c0", {500009: "Warrior", 500011: "MarquiseDeCat"}),
        "saw": Entity("Sawmill", "c0", {500009: "Building", 500008: "Sawmill", 500011: "MarquiseDeCat"}),
        "wood": Entity("Wood", "c0", {500009: "Token", 500010: "Wood", 500011: "MarquiseDeCat"}),
        "ruin": Entity("Ruin", "c0", {500009: "Building", 500008: "Ruin"}),
        "deck": Entity("Deck", "root", children=["k2", "k1"]),
        "k1": Entity("Playable", "deck", {10020: "fox_anvil"}),
        "k2": Entity("Playable", "deck", {10020: "bird_ambush"}),
        "disc": Entity("Discard", "root"),
        "items": Entity("ItemArea", "root", children=["it"]),
        "it": Entity("TuberItem", "items", {500005: "GoldStack"}),
        "cat": Entity("MarquiseDeCatPlayer", "root", {500011: "MarquiseDeCat", 500017: 3},
                      ["hand", "pitems", "persist"]),
        "hand": Entity("Hand", "cat", children=["h"]),
        "h": Entity("Playable", "hand", {10020: "mouse_sword"}),
        "pitems": Entity("ItemArea", "cat"),
        "persist": Entity("PersistentArea", "cat"),
    }
    return e


def test_projection_of_a_tiny_table():
    p = project(tiny_table(), "root")
    assert p["vp"] == [3]
    assert p["hands"] == [["mouse_sword"]]
    assert p["board"] == [{"warriors": [1], "buildings": [["Sawmill", 0]], "tokens": [["Wood", 0]], "ruin": True}]
    assert p["deck"] == ["bird_ambush", "fox_anvil"]  # ordine di pesca, non ordinato
    assert p["items"] == ["goldstack"]
    assert p["eyrie"] == [None]


@pytest.mark.skipif(not LOG.exists(), reason="log dell'oracolo solo in locale")
def test_converts_a_logged_game():
    r = convert(LOG)
    assert r["map"] == "fall" and r["factions"] == ["Eyrie", "Marquise"]
    assert len(r["deck"]) == 50  # due giocatori: senza le carte Dominio
    assert r["winner"] == 0  # l'Eyrie a 32 punti
    assert len(r["checkpoints"]) > 100
    # punti di controllo consecutivi tutti diversi (i doppioni non servono alla ricerca)
    states = [c["state"] for c in r["checkpoints"]]
    assert all(a != b for a, b in zip(states, states[1:]))
