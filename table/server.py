"""La pagina del tavolo servita dal Mac (PLAN.md T6.2, D29 in `docs/decisioni.md`).

C'è un tavolo solo, ma la pagina può stare aperta su più schermi: ognuno chiede `GET /state?after=N` e la
risposta arriva appena c'è qualcosa di nuovo; quello che succede al tavolo arriva con una POST. Ogni
indirizzo vuole la chiave `k`, così né un altro sulla stessa rete né un altro sito aperto nel browser
possono leggere o toccare la partita.
"""
from __future__ import annotations

import json
import secrets
import sys
import threading
import time
import traceback
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

from table.advice import Expert, Move, my_question, plan
from table.fixes import node_fixes, seat_fixes
from table.session import Session, Setup
from table.words import FACTIONS, MAPS, bare, capital

PAGE = Path(__file__).with_name("page.html")
WAIT = 25.0  # secondi: dopo questo tempo la pagina rifà la domanda
MAX_BODY = 64 * 1024
MAX_PHOTO = 40 * 1024 * 1024
# dove si riconosce il tipo di un file; l'iPhone di solito converte le sue foto in JPEG, ma non sempre
PHOTO_KINDS = {"jpg": (0, b"\xff\xd8\xff"), "png": (0, b"\x89PNG"), "heic": (4, b"ftyp")}


@dataclass
class Advice:
    """Il consiglio per la situazione di adesso, che si allunga mentre l'Esperto pensa."""

    session: Session
    moves: list[Move] = field(default_factory=list)
    lines: list[str] = field(default_factory=list)
    thinking: bool = True
    error: str = ""
    note: str = ""


class Room:
    """Il tavolo aperto. Ogni cambiamento aumenta `version` e sveglia gli schermi in attesa."""

    def __init__(self, folder: Path, expert_for: Callable[[list[str]], Expert]) -> None:
        self.folder = folder
        self.changed = threading.Condition()
        self.version = 0
        self.session: Session | None = None
        self.advice: Advice | None = None
        threading.Thread(target=self._think, args=(expert_for,), daemon=True).start()

    # --- quello che chiede la pagina ------------------------------------------------------------

    def state(self, after: int) -> dict[str, Any]:
        """Lo stato, appena è più nuovo di `after`."""
        with self.changed:
            self.changed.wait_for(lambda: self.version > after, WAIT)
            view = self.session.view() if self.session else None
            return {"version": self.version, "table": view, "advice": self._advice_view()}

    def start(self) -> dict[str, Any]:
        """La schermata iniziale: che cosa si può scegliere e le partite salvate, dalla più recente."""
        saves = []
        for path in sorted(self.folder.glob("*.json"), reverse=True):
            saved = json.loads(path.read_text())
            saves.append({"name": path.name, **saved["setup"], "events": len(saved["events"])})
        return {"maps": MAPS, "factions": {f: capital(bare(name)) for f, name in FACTIONS.items()}, "saves": saves}

    def fixes(self, node: int | None, seat: int | None) -> dict[str, Any]:
        """Quello che si può correggere di una radura o di un giocatore."""
        with self.changed:
            if self.session is None:
                raise ValueError("nessuna partita aperta")
            return node_fixes(self.session, node) if node is not None else seat_fixes(self.session, seat or 0)

    def new(self, setup: dict[str, Any]) -> None:
        table = Setup(**setup)
        self.folder.mkdir(parents=True, exist_ok=True)
        path = self.folder / time.strftime("%Y-%m-%d_%H%M%S.json")
        with self.changed:
            self._open(Session(table, path))

    def resume(self, name: str) -> None:
        paths = {path.name: path for path in self.folder.glob("*.json")}
        if name not in paths:
            raise ValueError(f"partita salvata sconosciuta: {name!r}")
        session = Session.load(paths[name])
        with self.changed:
            self._open(session)

    def close(self) -> None:
        with self.changed:
            self._open(None)

    def play(self, at: int, events: list[dict[str, Any]]) -> None:
        """Quello che è successo al tavolo, in ordine."""
        with self.changed:
            session = self._session(at)
            try:
                for event in events:
                    session.apply(event)
                    self._follow(event)
            finally:
                self._tell()

    def undo(self, at: int) -> None:
        with self.changed:
            self._session(at).undo()
            self._advise()
            self._tell()

    def search_more(self, at: int) -> None:
        with self.changed:
            self._session(at).search_more()
            self._advise()
            self._tell()

    def photo(self, at: int, data: bytes) -> dict[str, int]:
        """Una foto del tavolo com'è adesso. Accanto c'è la posizione che l'assistente conosce, così nasce già
        annotata per il riconoscimento (T5.2)."""
        kind = next((kind for kind, (start, mark) in PHOTO_KINDS.items() if data.startswith(mark, start)), None)
        if kind is None:
            raise ValueError("questa non è una foto")
        with self.changed:
            session = self._session(at)
            games = [session.points[group[0]]["game"] for group in session.groups]
            if any(game["board"] != games[0]["board"] for game in games):
                raise ValueError("prima di' che cosa è successo, poi fai la foto")
            assert session.path is not None
            folder = session.path.with_suffix("")
            folder.mkdir(exist_ok=True)
            name = folder / f"{at:04d}_{len(list(folder.glob(f'{at:04d}_*.json'))) + 1}"
            name.with_suffix(f".{kind}").write_bytes(data)
            shown = {"setup": asdict(session.setup), "game": games[0]}
            name.with_suffix(".json").write_text(json.dumps(shown, ensure_ascii=False))
            return {"photos": len(list(folder.glob("*.json")))}

    def _session(self, at: int) -> Session:
        """La partita, se è ancora al punto che la pagina ha mostrato: un tocco doppio non vale due volte."""
        if self.session is None:
            raise ValueError("nessuna partita aperta")
        if at != len(self.session.events):
            raise Stale
        return self.session

    def _open(self, session: Session | None) -> None:
        self.session = session
        self._advise()
        self._tell()

    def _tell(self) -> None:
        self.version += 1
        self.changed.notify_all()

    # --- i consigli -----------------------------------------------------------------------------

    def _advise(self) -> None:
        """Un consiglio nuovo, se c'è una domanda per chi viene assistito."""
        session = self.session
        self.advice = Advice(session.fork()) if session and my_question(session) is not None else None

    def _follow(self, event: dict[str, Any]) -> None:
        """Chi fa quello che dice il consiglio ne tiene il resto, senza ricominciare a pensare."""
        advice = self.advice
        if advice and advice.moves and advice.moves[0].event == event and (advice.moves[1:] or advice.thinking):
            advice.moves.pop(0)
        else:
            self._advise()

    def _think(self, expert_for: Callable[[list[str]], Expert]) -> None:
        """Il filo che calcola i consigli: ne segue uno per volta e lo lascia appena non serve più."""
        done: Advice | None = None
        while True:
            with self.changed:
                self.changed.wait_for(lambda: self.advice is not None and self.advice is not done)
                advice = done = self.advice
            assert advice is not None
            error = ""
            try:
                factions = advice.session.setup.factions
                expert = expert_for(factions)
                if not set(factions) <= expert.trained:
                    advice.note = "La rete non è allenata con tutte queste fazioni: il consiglio è poco affidabile."
                for move, lines in plan(advice.session, expert):
                    with self.changed:
                        if self.advice is not advice:
                            break
                        advice.moves.append(move)
                        advice.lines = lines
                        self._tell()
            # il consiglio è un di più: la partita va avanti senza, anche dopo un panico del motore
            except BaseException as problem:
                traceback.print_exc()
                error = str(problem)
            with self.changed:
                advice.thinking, advice.error = False, error
                self._tell()

    def _advice_view(self) -> dict[str, Any] | None:
        if self.advice is None:
            return None
        lines: dict[int, dict[str, Any]] = {}
        for move in self.advice.moves:
            line = lines.setdefault(move.line, {"text": self.advice.lines[move.line], "moves": []})
            line["moves"].append(asdict(move))
        return {"lines": list(lines.values()), "thinking": self.advice.thinking, "error": self.advice.error,
                "note": self.advice.note}


class Stale(Exception):
    """La partita è andata avanti da quando la pagina è stata disegnata."""


def access_key(folder: Path) -> str:
    """La chiave dell'indirizzo, sempre la stessa: il telefono la tiene nel segnalibro."""
    path = folder / "key"
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        path.write_text(secrets.token_hex(4))
        path.chmod(0o600)
    return path.read_text().strip()


def make_server(room: Room, key: str, host: str = "127.0.0.1", port: int = 0) -> ThreadingHTTPServer:
    actions: dict[str, Callable[..., None]] = {
        "/new": room.new,
        "/resume": room.resume,
        "/close": room.close,
        "/play": room.play,
        "/undo": room.undo,
        "/more": room.search_more,
    }

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self) -> None:
            url, query = self._url()
            if not self._allowed(query):
                return
            number = {name: int(value) for name, value in query.items() if value.removeprefix("-").isdigit()}
            if url == "/":
                self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            elif url == "/state":
                self._answer(lambda: room.state(number.get("after", -1)))
            elif url == "/start":
                self._answer(room.start)
            elif url == "/fixes":
                self._answer(lambda: room.fixes(number.get("node"), number.get("seat")))
            else:
                self._json(404, {"error": "indirizzo sconosciuto"})

        def do_POST(self) -> None:
            url, query = self._url()
            length = int(self.headers.get("Content-Length", 0))
            if length > (MAX_PHOTO if url == "/photo" else MAX_BODY):
                self.close_connection = True
                self._json(413, {"error": "richiesta troppo grande"})
                return
            body = self.rfile.read(length)
            if not self._allowed(query):
                return
            if url == "/photo":
                self._answer(lambda: room.photo(int(query["at"]), body))
                return
            if url not in actions:
                self._json(404, {"error": "indirizzo sconosciuto"})
                return
            self._answer(lambda: actions[url](**json.loads(body or b"{}")))

        def _answer(self, ask: Callable[[], Any]) -> None:
            try:
                value = ask()
            except Stale:
                self._json(409, {"error": "la partita è già andata avanti"})
            except (ValueError, KeyError, IndexError, TypeError) as error:
                self._json(400, {"error": str(error)})
            except BaseException:  # un panico del motore non è una `Exception`
                traceback.print_exc()
                self._json(500, {"error": "errore del programma: la partita è rimasta com'era"})
            else:
                self._json(200, value)

        def _url(self) -> tuple[str, dict[str, str]]:
            url = urlsplit(self.path)
            return url.path, {name: values[0] for name, values in parse_qs(url.query).items()}

        def _allowed(self, query: dict[str, str]) -> bool:
            if secrets.compare_digest(query.get("k", "").encode(), key.encode()):
                return True
            self._json(403, {"error": "manca la chiave nell'indirizzo"})
            return False

        def _json(self, status: int, value: Any) -> None:
            self._send(status, json.dumps(value, ensure_ascii=False).encode(), "application/json")

        def _send(self, status: int, body: bytes, kind: str) -> None:
            try:
                self.send_response(status)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
            except ConnectionError:  # il telefono si è spento mentre aspettava
                self.close_connection = True

        def log_message(self, format: str, *args: Any) -> None:
            if len(args) > 1 and str(args[1]).startswith(("4", "5")):
                print(f"{self.command} {urlsplit(self.path).path}: {args[1]}", file=sys.stderr)

    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    return server
