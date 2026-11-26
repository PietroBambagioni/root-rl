"""Copia ogni salvataggio del gioco in extracted/saves/ prima che venga sovrascritto.

Il gioco tiene un solo salvataggio offline: creando una nuova partita il vecchio sparisce.
Questo script controlla la cartella savedgames ogni secondo e, a ogni file nuovo o modificato,
ne salva una copia chiamata <mappa>_suits-<random|fixed>_turn<N>_<orario>.json.
Il gioco salva dopo ogni azione: si ottiene uno snapshot dello stato per ogni passo.

Uso: uv run python tools/watch_saves.py [--bottle games]   (Ctrl+C per fermare)
"""
import argparse
import hashlib
import json
import shutil
import time
from datetime import datetime
from pathlib import Path

BOTTLES = Path.home() / "Library/Application Support/CrossOver/Bottles"
SAVES_SUBDIR = "drive_c/users/crossover/AppData/LocalLow/Dire Wolf Digital/Root/savedgames"
OUT_DIR = Path(__file__).resolve().parent.parent / "extracted/saves"


def describe(save: Path, meta_file: Path) -> str:
    """Nome descrittivo dai metadati: mappa, semi casuali, turno."""
    # I metadati possono essere aggiornati dopo il salvataggio: la mappa si legge dal salvataggio
    try:
        random_suits = json.loads(meta_file.read_text())["gamesMeta"][save.stem]["options"].get("RandomSuits", "?")
    except (KeyError, json.JSONDecodeError, OSError):
        random_suits = "?"
    try:
        data = json.loads(save.read_text())
        turn = data.get("turnNumber", "x")
        board = next(c for c in data["currentState"]["value"]["entities"]["children"] if c["entityName"] == "Board")
        game_map = next(a["value"] for a in board["attributes"] if a["name"] == 500189)  # nome della mappa
    except (json.JSONDecodeError, OSError, KeyError, StopIteration):
        game_map, turn = "unknown", "x"
    suits = "random" if str(random_suits).lower() == "true" else "fixed"
    return f"{game_map}_suits-{suits}_turn{turn}_{datetime.now():%H%M%S}.json"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bottle", default="games")
    args = parser.parse_args()
    src = BOTTLES / args.bottle / SAVES_SUBDIR
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    seen: dict[str, str] = {}
    last_prefix = ""  # il gioco salva dopo ogni azione: stampa solo se cambia mappa/semi/turno
    print(f"in ascolto su {src}", flush=True)
    while True:
        for save in src.glob("*.json"):
            try:
                digest = hashlib.sha1(save.read_bytes()).hexdigest()
            except OSError:
                continue  # file in scrittura: riprova al giro dopo
            if seen.get(save.name) == digest:
                continue
            seen[save.name] = digest
            name = describe(save, src / "_GameMetaData")
            shutil.copy2(save, OUT_DIR / name)
            prefix = name.rsplit("_", 1)[0]
            if prefix != last_prefix:
                print(f"copiato {name}", flush=True)
                last_prefix = prefix
        time.sleep(1)


if __name__ == "__main__":
    main()
