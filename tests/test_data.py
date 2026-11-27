"""Verifica dei dati estratti dai salvataggi (data/maps, data/cards) contro la Law of Root."""
import json
from collections import Counter, deque
from pathlib import Path

import pytest

DATA = Path(__file__).resolve().parent.parent / "data"
MAPS = sorted((DATA / "maps").glob("*.json"))


def load(path: Path):
    return json.loads(path.read_text())


def is_connected(n: int, edges: list[list[int]]) -> bool:
    adj = {i: set() for i in range(n)}
    for a, b in edges:
        adj[a].add(b)
        adj[b].add(a)
    seen, queue = {0}, deque([0])
    while queue:
        for nb in adj[queue.popleft()] - seen:
            seen.add(nb)
            queue.append(nb)
    return len(seen) == n


@pytest.mark.parametrize("path", MAPS, ids=[p.stem for p in MAPS])
def test_map_structure(path: Path):
    m = load(path)
    clearings = m["clearings"]
    assert [c["id"] for c in clearings] == list(range(12))
    assert sum(c["corner"] for c in clearings) == 4
    assert sum(c["ruin"] for c in clearings) == 4  # Law 5.1: 4 rovine nel setup
    assert all(1 <= c["slots"] <= 3 for c in clearings)
    assert all(0 <= a < b < 12 for a, b in m["paths"])
    assert is_connected(12, m["paths"])
    suits = [c["suit"] for c in clearings]
    if any(s is not None for s in suits):  # mappe con semi stampati
        assert Counter(suits) == {"fox": 4, "rabbit": 4, "mouse": 4}
    for f in m["forests"]:
        assert f["clearings"], "ogni foresta tocca almeno una radura"


def test_fall_map_matches_game():
    """Mappa Autunno: valori osservati nel gioco digitale (il prototipo ne aveva 20 e 20)."""
    m = load(DATA / "maps/fall.json")
    assert len(m["paths"]) == 18
    assert sum(c["slots"] for c in m["clearings"]) == 22
    assert m["rivers"] == [[1, 3], [3, 6], [6, 9], [9, 11]]
    assert len(m["forests"]) == 7


def test_mountain_closed_paths():
    """Law M.4.1: 6 sentieri chiusi al setup, la Torre nella radura centrale."""
    m = load(DATA / "maps/mountain.json")
    assert len(m["closed_paths"]) == 6
    assert not set(map(tuple, m["closed_paths"])) & set(map(tuple, m["paths"]))
    assert is_connected(12, m["paths"] + m["closed_paths"])
    assert sum("tower" in c["features"] for c in m["clearings"]) == 1


def test_base_deck():
    deck = load(DATA / "cards/base.json")
    assert sum(c["count"] for c in deck) == 54
    by_suit = Counter()
    for c in deck:
        by_suit[c["suit"]] += c["count"]
    assert by_suit == {"fox": 14, "rabbit": 13, "mouse": 13, "bird": 14}
    count_trait = lambda t: sum(c["count"] for c in deck if t in c["traits"])
    assert count_trait("AmbushCard") == 5     # Law 2.1.2
    assert count_trait("DominanceCard") == 4  # Law 2.1.3


def test_vagabond_quests():
    """Law 9.3.3, 9.5.5, C.1.4: 15 carte missione del Vagabondo, 5 per seme, 2 oggetti ciascuna."""
    quests = load(DATA / "cards/quests.json")
    assert len(quests) == 15
    assert len({q["id"] for q in quests}) == 15
    assert Counter(q["suit"] for q in quests) == {"fox": 5, "rabbit": 5, "mouse": 5}

    # I 7 oggetti della riserva (Item in cards.rs / base.json) più la Torcia del Vagabondo (Law 9.2.5.II)
    supply_items = {item for c in load(DATA / "cards/base.json") for item in c["items"]}
    valid_items = supply_items | {"torch"}
    assert valid_items == {"boot", "sack", "crossbow", "hammer", "sword", "teapot", "goldstack", "torch"}

    for q in quests:
        assert set(q.keys()) == {"id", "suit", "items", "rewards"}
        assert len(q["items"]) == 2
        assert all(item in valid_items for item in q["items"])
        assert q["rewards"] == {"draw_cards": 2, "vp_per_completed_in_suit": 1}

