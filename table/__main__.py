"""Assistente al tavolo: `uv run python -m table`, e `--lan` per aprirlo anche dal telefono (PLAN.md T6.2)."""
from __future__ import annotations

import argparse
import socket
import webbrowser
from pathlib import Path

from table.advice import CHECKPOINT, MIXED_CHECKPOINT, expert_for
from table.server import Room, access_key, make_server

SAVES = Path(__file__).resolve().parents[1] / "saves"


def lan_address() -> str:
    """L'indirizzo del Mac sulla rete di casa."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        probe.connect(("192.0.2.1", 9))  # non manda niente: sceglie solo la rete da usare
        return str(probe.getsockname()[0])


def main() -> None:
    parser = argparse.ArgumentParser(description="Segue una partita vera di Root e consiglia le mosse.")
    parser.add_argument("--lan", action="store_true", help="apre la pagina anche al telefono sulla stessa Wi-Fi")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT,
                        help="la rete che consiglia in 4 con le fazioni base")
    parser.add_argument("--mixed-checkpoint", type=Path, default=MIXED_CHECKPOINT,
                        help="la rete che consiglia agli altri tavoli")
    args = parser.parse_args()

    key = access_key(SAVES)
    room = Room(SAVES, lambda factions: expert_for(factions, args.checkpoint, args.mixed_checkpoint))
    server = make_server(room, key, "0.0.0.0" if args.lan else "127.0.0.1", args.port)
    address = f"http://127.0.0.1:{args.port}/?k={key}"
    print(f"Assistente al tavolo: {address}")
    if args.lan:
        print(f"Dal telefono:         http://{lan_address()}:{args.port}/?k={key}")
    print("Ctrl+C per chiudere. La partita si salva da sola.")
    webbrowser.open(address)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print()


if __name__ == "__main__":
    main()
