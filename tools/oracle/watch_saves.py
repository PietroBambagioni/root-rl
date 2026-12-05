"""Copia ogni salvataggio del gioco in extracted/saves/ prima che venga sovrascritto.

Il gioco tiene un solo salvataggio offline: creando una nuova partita il vecchio sparisce.
Questo script controlla la cartella savedgames ogni 0,2 s e, a ogni file nuovo o modificato,
ne salva una copia chiamata <mappa>_suits-<random|fixed>_turn<N>_<HHMMSSmmm>.json.
Il gioco salva a ogni decisione dell'umano; gli eventi intermedi (turni delle IA) sono nel
salvataggio successivo: vedi tools/oracle/oracle_replay.py.

Uso: uv run python tools/oracle/watch_saves.py [--bottle games]   (Ctrl+C per fermare)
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
OUT_DIR = Path(__file__).resolve().parents[2] / "extracted/saves"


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
    now = datetime.now()  # millisecondi nel nome: più salvataggi nello stesso secondo
    return f"{game_map}_suits-{suits}_turn{turn}_{now:%H%M%S}{now.microsecond // 1000:03d}.json"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bottle", default="games")
    args = parser.parse_args()
    src = BOTTLES / args.bottle / SAVES_SUBDIR
    # Una cartella per bottle: le catene di salvataggi di bottle diverse non vanno mescolate
    out_dir = OUT_DIR if args.bottle == "games" else OUT_DIR.with_name(f"saves_{args.bottle}")
    out_dir.mkdir(parents=True, exist_ok=True)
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
            shutil.copy2(save, out_dir / name)
            prefix = name.rsplit("_", 1)[0]
            if prefix != last_prefix:
                print(f"copiato {name}", flush=True)
                last_prefix = prefix
        # Polling rapido: ogni salvataggio perso spezza la catena dell'oracolo (tools/oracle/oracle_replay.py)
        time.sleep(0.2)


if __name__ == "__main__":
    main()
