"""Legge un salvataggio del gioco digitale ed esporta mappa e mazzo in JSON (T1.3).

Formato dei salvataggi: vedi PLAN.md §2.2. Ogni entità ha `attributes: [{name: <ID>, value}]`;
gli ID usati qui sono in ATTR. Si usa un salvataggio a inizio partita (turno 0):
lì il mazzo è completo e tutte le rovine sono sulla mappa.

Uso:
  uv run python tools/oracle/save_reader.py extracted/saves/Fall_suits-fixed_turn0_*.json
  → data/maps/fall.json, data/cards/base.json
  uv run python tools/oracle/save_reader.py extracted/saves/Winter_*.json --no-deck --random-suits
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]

# Angoli opposti (Law 3.3.1.II): i salvataggi non li contengono. Ricavati dall'oracolo:
# l'Eyrie parte nell'angolo diagonalmente opposto al Mastio (Law 7.3.1), osservato su
# 100 partite Autunno e una partita per Inverno, Lago e Montagna
# (extracted/oracle_runs/corner_check_20261126). Con quattro angoli una coppia dà anche l'altra.
OPPOSITE_CORNERS = {
    "fall": [[0, 8], [2, 11]],
    "winter": [[0, 11], [3, 8]],
    "lake": [[0, 11], [3, 9]],
    "mountain": [[0, 9], [2, 11]],
}

# ID degli attributi decodificati dai salvataggi (PLAN.md §2.2)
ATTR = {
    "node_type": 500000,   # "Clearing" | "Forest"
    "suit": 500001,
    "index": 500002,       # indice della radura (0..11) o della foresta (12..)
    "slots": 500003,       # slot edificabili (la rovina occupa uno di questi)
    "corner": 500004,
    "entity_kind": 500009,  # "Card" per le carte
    "neighbors": 500006,   # vicini via sentiero: radure e foreste
    "river": 500077,       # radure collegate via fiume/lago
    "has_ruin": 500114,
    "items": 500014,
    "craft_cost": 500016,
    "vp": 500017,
    "crafting_type": 500018,
    "traits": 500024,
    "map_name": 500189,
    "closed_path": 500181,  # ID delle 2 radure di un sentiero chiuso (Montagna, Law M.4.2)
    "card_image": 10020,   # chiave univoca della carta, es. "bunny_bakesale"
    "card_name": 10140,    # chiave di localizzazione, es. {"id": "root.cardname.bakesale"}
}

Entity = dict[str, Any]


def attrs(entity: Entity) -> dict[int, Any]:
    return {a["name"]: a["value"] for a in entity["attributes"]}


def load_root(save_path: Path) -> Entity:
    return json.loads(save_path.read_text())["currentState"]["value"]["entities"]


def child(entity: Entity, name: str) -> Entity:
    return next(c for c in entity["children"] if c["entityName"] == name)


def extract_map(root: Entity, random_suits: bool = False) -> dict[str, Any]:
    """random_suits=True: i semi del salvataggio sono casuali (es. Inverno) → suit = None,
    li assegna il motore al setup."""
    board = child(root, "Board")
    nodes = [c for c in board["children"] if c["entityName"].startswith("BoardNode")]
    index_of = {n["entityID"]: attrs(n)[ATTR["index"]] for n in nodes}
    clearing_ids = {n["entityID"] for n in nodes if attrs(n)[ATTR["node_type"]] == "Clearing"}

    clearings, forests = [], []
    paths, rivers = set(), set()
    for n in sorted(nodes, key=lambda n: index_of[n["entityID"]]):
        a = attrs(n)
        i = a[ATTR["index"]]
        near = a.get(ATTR["neighbors"], [])
        if a[ATTR["node_type"]] == "Clearing":
            for nb in near:
                if nb in clearing_ids:
                    paths.add(tuple(sorted((i, index_of[nb]))))
            for nb in a.get(ATTR["river"], []):
                rivers.add(tuple(sorted((i, index_of[nb]))))
            features = sorted(c["entityName"] for c in n.get("children", []) if c["entityName"] != "Ruin")
            clearings.append({
                "id": i,
                "suit": None if random_suits else a[ATTR["suit"]].lower(),
                "slots": a[ATTR["slots"]],
                "corner": bool(a.get(ATTR["corner"], False)),
                "ruin": bool(a.get(ATTR["has_ruin"], False)),
                "features": [f.lower() for f in features],  # es. ["ferry"] sulla mappa Lago
            })
        else:
            forests.append({
                "id": i,
                "clearings": sorted(index_of[x] for x in near if x in clearing_ids),
                "forests": sorted(index_of[x] for x in near if x not in clearing_ids),
            })

    # Sentieri chiusi: non sono tra i vicini finché non vengono riaperti (Law M.4.2)
    closed = sorted(sorted(index_of[x] for x in attrs(c)[ATTR["closed_path"]])
                    for c in board["children"] if c["entityName"] == "ClosedPath")

    name = attrs(board)[ATTR["map_name"]].lower()
    return {
        "name": name,
        "clearings": clearings,
        "paths": sorted(list(p) for p in paths),
        "closed_paths": closed,
        "rivers": sorted(list(r) for r in rivers),
        "forests": forests,
        "opposite_corners": OPPOSITE_CORNERS[name],
    }


def extract_deck(root: Entity) -> list[dict[str, Any]]:
    """Carte del mazzo condiviso, ovunque si trovino (mazzo, mani, scarti). Esclude le missioni."""
    found: list[dict[int, Any]] = []

    def walk(e: Entity, in_quests: bool) -> None:
        in_quests = in_quests or "Quest" in e["entityName"]
        a = attrs(e)
        if a.get(ATTR["entity_kind"]) == "Card" and not in_quests:
            found.append(a)
        for c in e.get("children", []):
            walk(c, in_quests)

    walk(root, False)

    def key(a: dict[int, Any]) -> str:
        return json.dumps({
            "id": a.get(ATTR["card_image"]),
            "name_key": (a.get(ATTR["card_name"]) or {}).get("id"),
            "suit": a.get(ATTR["suit"], "").lower(),
            "craft_cost": [s.lower() for s in a.get(ATTR["craft_cost"], [])],
            "items": [s.lower() for s in a.get(ATTR["items"], [])],
            "vp": a.get(ATTR["vp"], 0),
            "crafting_type": a.get(ATTR["crafting_type"]),
            "traits": a.get(ATTR["traits"], []),
        }, sort_keys=True)

    counts = Counter(key(a) for a in found)
    return [{**json.loads(k), "count": n} for k, n in sorted(counts.items())]


def extract_quests(root: Entity) -> list[dict[str, Any]]:
    """Carte missione del Vagabondo (Law 9.3.3, 9.5.5): solo dati fattuali (id, seme, i 2 oggetti
    richiesti e le ricompense di Law 9.5.5), senza testi delle carte né immagini."""
    found: list[dict[int, Any]] = []

    def walk(e: Entity, in_quests: bool) -> None:
        in_quests = in_quests or "Quest" in e["entityName"]
        a = attrs(e)
        if a.get(ATTR["entity_kind"]) == "Card" and in_quests:
            found.append(a)
        for c in e.get("children", []):
            walk(c, in_quests)

    walk(root, False)

    quests = [
        {
            "id": a[ATTR["card_image"]],
            "suit": a[ATTR["suit"]].lower(),
            "items": [s.lower() for s in a[ATTR["items"]]],
            # Law 9.5.5: 2 carte pescate oppure 1 VP per missione completata di quel seme (inclusa questa)
            "rewards": {
                "draw_cards": 2,
                "vp_per_completed_in_suit": 1,
            },
        }
        for a in found
    ]
    return sorted(quests, key=lambda q: (q["suit"], q["id"]))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("save", type=Path)
    parser.add_argument("--deck-name", default="base")
    parser.add_argument("--no-deck", action="store_true", help="esporta solo la mappa")
    parser.add_argument("--no-quests", action="store_true", help="non esportare le carte missione")
    parser.add_argument("--random-suits", action="store_true",
                        help="mappa senza semi stampati (Inverno): scrive suit = null")
    args = parser.parse_args()

    root = load_root(args.save)
    game_map = extract_map(root, random_suits=args.random_suits)
    out_map = ROOT / "data/maps" / f"{game_map['name']}.json"
    out_map.parent.mkdir(parents=True, exist_ok=True)
    out_map.write_text(json.dumps(game_map, indent=1) + "\n")
    print(f"mappa -> {out_map.relative_to(ROOT)}")

    if not args.no_deck:
        deck = extract_deck(root)
        out_deck = ROOT / "data/cards" / f"{args.deck_name}.json"
        out_deck.parent.mkdir(parents=True, exist_ok=True)
        out_deck.write_text(json.dumps(deck, indent=1) + "\n")
        print(f"mazzo ({sum(c['count'] for c in deck)} carte) -> {out_deck.relative_to(ROOT)}")

    if not args.no_quests:
        quests = extract_quests(root)
        if quests:
            out_quests = ROOT / "data/cards/quests.json"
            out_quests.parent.mkdir(parents=True, exist_ok=True)
            out_quests.write_text(json.dumps(quests, indent=1) + "\n")
            print(f"missioni ({len(quests)} carte) -> {out_quests.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
