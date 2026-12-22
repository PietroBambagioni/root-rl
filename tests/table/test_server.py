"""La pagina servita dal Mac (PLAN.md T6.2): chiave, più schermi, tocchi doppi, consigli e ripresa."""
from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from table.server import Room, access_key, make_server
from table.session import Session, Setup
from test_session import BASE, start

SETUP = {"map": "fall", "factions": BASE, "viewer": 0, "random_suits": False}


class FakeExpert:
    """Consiglia sempre la prima mossa legale."""

    trained = set(BASE)

    def options(self, game: Any) -> list[tuple[int, float]]:
        return [(int(action), 0.5) for action in np.flatnonzero(game.action_mask())[:2]]


class Screen:
    """Uno schermo con la pagina aperta."""

    def __init__(self, port: int, key: str) -> None:
        self.address, self.key = f"http://127.0.0.1:{port}", key

    def ask(self, path: str, body: Any = None, **query: Any) -> tuple[int, Any]:
        query = {"k": self.key, **query}
        url = f"{self.address}{path}?" + "&".join(f"{name}={value}" for name, value in query.items())
        data = None if body is None else json.dumps(body).encode()
        try:
            with urllib.request.urlopen(urllib.request.Request(url, data=data), timeout=10) as answer:
                content = answer.read()
                return answer.status, json.loads(content) if "json" in answer.headers["Content-Type"] else content
        except urllib.error.HTTPError as error:
            return error.code, json.loads(error.read())

    def state(self, until: Callable[[Any], bool] = lambda _: True) -> Any:
        """Il primo stato che va bene."""
        after = -1
        for _ in range(100):
            _, state = self.ask("/state", after=after)
            if until(state):
                return state
            after = state["version"]
        raise AssertionError("stato mai arrivato")

    def play(self, *events: dict[str, Any], at: int) -> int:
        return self.ask("/play", {"at": at, "events": list(events)})[0]


def serve(folder: Path, expert_for: Callable[[list[str]], Any]) -> tuple[Screen, Callable[[], None]]:
    key = access_key(folder)
    server = make_server(Room(folder, expert_for), key)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def close() -> None:
        server.shutdown()
        server.server_close()

    return Screen(server.server_address[1], key), close


@pytest.fixture
def screen(tmp_path: Path) -> Iterator[Screen]:
    opened, close = serve(tmp_path, lambda factions: FakeExpert())
    yield opened
    close()


def name_my_hand(screen: Screen) -> Any:
    """Comincia una partita e nomina la mano iniziale: poi tocca alla Marchesa, che è chi viene assistito."""
    assert screen.ask("/new", {"setup": SETUP})[0] == 200
    for at, card in enumerate(["fox_anvil", "bird_ambush", "mouse_sword"]):
        assert screen.play({"kind": "card", "card": card}, at=at) == 200
    return screen.state()


def test_everything_wants_the_key(screen: Screen) -> None:
    status, page = screen.ask("/")
    assert status == 200 and page.startswith(b"<!doctype html>")
    intruder = Screen(int(screen.address.rsplit(":", 1)[1]), "0000")
    for path in ("/", "/state", "/start"):
        assert intruder.ask(path)[0] == 403
    assert intruder.ask("/new", {"setup": SETUP})[0] == 403
    assert screen.state()["table"] is None


def test_the_key_stays_the_same(tmp_path: Path) -> None:
    assert access_key(tmp_path) == access_key(tmp_path)


def test_a_double_tap_counts_once(screen: Screen) -> None:
    screen.ask("/new", {"setup": SETUP})
    tap = {"kind": "card", "card": "fox_anvil"}
    assert [screen.play(tap, at=0), screen.play(tap, at=0)] == [200, 409]
    assert screen.state()["table"]["events"] == 1


def test_what_the_page_cannot_ask_is_refused(screen: Screen) -> None:
    state = name_my_hand(screen)
    assert screen.play({"kind": "act", "action": "clearing:4"}, at=3) == 400  # il Mastio va in un angolo
    assert screen.ask("/play", {"events": []})[0] == 400
    assert screen.ask("/new", {"setup": {**SETUP, "map": "luna"}})[0] == 400
    assert screen.ask("/resume", {"name": "../key"})[0] == 400
    assert screen.ask("/boh", {})[0] == 404
    assert screen.state()["table"] == state["table"]


def test_the_other_screen_sees_the_move_at_once(screen: Screen) -> None:
    version = name_my_hand(screen)["version"]
    seen: list[Any] = []
    # dopo la mano il finto esperto può ancora scrivere: si aspetta che l'evento sia arrivato
    waiting = threading.Thread(target=lambda: seen.append(screen.state(lambda s: s["table"]["events"] == 4)))
    waiting.start()
    assert screen.play({"kind": "act", "action": "clearing:0"}, at=3) == 200
    waiting.join(timeout=5)
    assert seen and seen[0]["version"] > version
    assert seen[0]["table"]["lines"][-1]["text"] == "Mastio in Volpe 1"


def test_following_the_advice_keeps_the_rest_of_it(screen: Screen) -> None:
    name_my_hand(screen)
    advice = screen.state(lambda s: s["advice"] and not s["advice"]["thinking"])["advice"]
    moves = [move for line in advice["lines"] for move in line["moves"]]
    assert len(moves) >= 4 and advice["lines"][0]["text"] == "Mastio in Volpe 1"  # Mastio e tre edifici
    assert moves[0]["options"][0] == {"label": "Volpe 1", "share": 0.5}
    # due risposte in un tocco solo, e il resto del consiglio resta
    assert screen.play(*(move["event"] for move in moves[:2]), at=3) == 200
    after = screen.state()
    assert after["table"]["events"] == 5
    assert [move for line in after["advice"]["lines"] for move in line["moves"]] == moves[2:]


def test_undo_and_a_deeper_search(screen: Screen) -> None:
    before = name_my_hand(screen)["table"]
    screen.play({"kind": "act", "action": "clearing:0"}, at=3)
    assert screen.ask("/undo", {"at": 4})[0] == 200
    assert screen.state()["table"] == before
    assert screen.ask("/more", {"at": 3})[0] == 200
    assert screen.state()["table"]["searched"]


def test_corrections_go_through_the_page(screen: Screen, tmp_path: Path) -> None:
    start(Session(Setup("fall", BASE, 1), tmp_path / "partita.json"), until="Che cosa fa nel Giorno?")
    assert screen.ask("/resume", {"name": "partita.json"})[0] == 200
    at = screen.state()["table"]["events"]

    def warriors() -> dict[str, Any]:
        entries = screen.ask("/fixes", node=5)[1]["entries"]
        return next(entry for entry in entries if entry["label"] == "Guerrieri della Marchesa")

    before = warriors()
    one_more = {"kind": "correct", "seat": before["seat"], "change": before["more"]}
    assert screen.play(one_more, at=at) == 200
    assert warriors()["count"] == before["count"] + 1
    too_many = {"Warriors": {"clearing": 5, "count": 90}}
    assert screen.play({**one_more, "change": too_many}, at=at + 1) == 400
    assert screen.state()["table"]["events"] == at + 1
    assert screen.ask("/fixes", seat=2)[1]["title"] == "Alleanza"
    assert screen.ask("/fixes", node=99)[0] == 400


def test_a_program_error_leaves_the_game_as_it_was(screen: Screen, monkeypatch: pytest.MonkeyPatch) -> None:
    class Panic(BaseException):
        """Come quello del motore, che non è una `Exception`."""

    def broken(*_: Any, **__: Any) -> None:
        raise Panic("indice sbagliato")

    before = name_my_hand(screen)["table"]
    keep = {"kind": "act", "action": "clearing:0"}
    with monkeypatch.context() as patch:
        patch.setattr(Session, "_look", broken)
        assert screen.play(keep, at=3) == 500
    assert screen.state()["table"] == before
    # e i consigli continuano ad arrivare
    assert screen.play(keep, at=3) == 200
    assert screen.state(lambda s: s["advice"] and not s["advice"]["thinking"])["advice"]["lines"]


def shoot(screen: Screen, photo: bytes, at: int, key: str | None = None) -> tuple[int, Any]:
    url = f"{screen.address}/photo?k={screen.key if key is None else key}&at={at}"
    try:
        with urllib.request.urlopen(urllib.request.Request(url, data=photo), timeout=10) as answer:
            return answer.status, json.loads(answer.read())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read())


def test_a_photo_is_kept_with_the_position_it_shows(screen: Screen, tmp_path: Path) -> None:
    jpeg = b"\xff\xd8\xff\xe0" + bytes(200_000)  # più grande di tutto quello che si manda di solito
    name_my_hand(screen)
    assert screen.play({"kind": "act", "action": "clearing:0"}, at=3) == 200  # il Mastio in Volpe 1
    before = screen.state()
    assert shoot(screen, jpeg, at=4) == (200, {"photos": 1})
    assert shoot(screen, jpeg, at=4) == (200, {"photos": 2})  # la seconda non cancella la prima
    assert screen.state()["table"] == before["table"]  # una foto non cambia la partita
    [save] = tmp_path.glob("*.json")
    photos = sorted(save.with_suffix("").glob("*.jpg"))
    assert [photo.name for photo in photos] == ["0004_1.jpg", "0004_2.jpg"] and photos[0].read_bytes() == jpeg
    # accanto c'è il tavolo che l'assistente conosceva in quel momento, anche se poi si annulla la mossa
    assert screen.ask("/undo", {"at": 4})[0] == 200
    shown = json.loads(photos[0].with_suffix(".json").read_text())
    assert shown["setup"] == {"map": "fall", "factions": BASE, "viewer": 0, "random_suits": False}
    session = Session.load(save)
    assert shown["game"] != session.points[0]["game"]
    session.apply({"kind": "act", "action": "clearing:0"})
    assert shown["game"] == session.points[0]["game"]
    # le foto non sono partite salvate
    assert len(screen.ask("/start")[1]["saves"]) == 1


def test_a_photo_without_a_sure_position_is_refused(screen: Screen, monkeypatch: pytest.MonkeyPatch) -> None:
    png = b"\x89PNG\r\n\x1a\n"
    assert shoot(screen, png, at=0)[0] == 400  # nessuna partita aperta
    name_my_hand(screen)
    assert shoot(screen, png, at=3, key="0000")[0] == 403
    assert shoot(screen, png, at=2)[0] == 409  # la pagina era rimasta indietro
    assert "foto" in shoot(screen, b"GIF89a", at=3)[1]["error"]
    monkeypatch.setattr("table.server.MAX_PHOTO", 4)
    assert shoot(screen, png, at=3)[0] == 413


def test_a_photo_waits_until_the_board_is_known(tmp_path: Path) -> None:
    room = Room(tmp_path, lambda factions: FakeExpert())
    room.new(SETUP)
    assert room.session is not None
    [point] = room.session.points
    moved = {**point, "game": {**point["game"], "board": point["game"]["board"][::-1]}}
    # due cose possibili che lasciano gli stessi pezzi vanno bene, due tavoli diversi no
    room.session.points, room.session.groups = [point, point], [[0], [1]]
    assert room.photo(0, b"\xff\xd8\xff") == {"photos": 1}
    assert room.photo(0, b"\0\0\0\x24ftypheic") == {"photos": 2}  # una foto dell'iPhone non convertita
    assert sorted(path.suffix for path in tmp_path.glob("*/*")) == [".heic", ".jpg", ".json", ".json"]
    room.session.points = [point, moved]
    with pytest.raises(ValueError, match="che cosa è successo"):
        room.photo(0, b"\xff\xd8\xff")


def test_a_closed_game_can_be_resumed(screen: Screen) -> None:
    table = name_my_hand(screen)["table"]
    assert screen.ask("/close", {})[0] == 200
    assert screen.state()["table"] is None
    [save] = screen.ask("/start")[1]["saves"]
    assert (save["map"], save["factions"], save["events"]) == ("fall", BASE, 3)
    assert screen.ask("/resume", {"name": save["name"]})[0] == 200
    assert screen.state()["table"] == table


def test_the_game_goes_on_without_the_network(tmp_path: Path) -> None:
    def missing(factions: list[str]) -> Any:
        raise FileNotFoundError("la rete non c'è")

    screen, close = serve(tmp_path, missing)
    name_my_hand(screen)
    assert screen.state(lambda s: s["advice"])["advice"]["error"] == "la rete non c'è"
    assert screen.play({"kind": "act", "action": "clearing:0"}, at=3) == 200
    close()


def test_factions_the_network_never_saw_come_with_a_warning(screen: Screen) -> None:
    # chi viene assistito ha le Aquile, che si preparano per prime
    screen.ask("/new", {"setup": {**SETUP, "factions": ["lizard", "eyrie"], "viewer": 1}})
    for at, card in enumerate(["fox_anvil", "bird_ambush", "mouse_sword"]):
        screen.play({"kind": "card", "card": card}, at=at)
    assert "poco affidabile" in screen.state(lambda s: s["advice"] and not s["advice"]["thinking"])["advice"]["note"]


def test_the_table_chooses_who_gives_the_advice(tmp_path: Path) -> None:
    asked: list[list[str]] = []

    def expert_for(factions: list[str]) -> Any:
        asked.append(factions)
        return FakeExpert()

    screen, close = serve(tmp_path, expert_for)
    name_my_hand(screen)
    assert screen.state(lambda s: s["advice"] and not s["advice"]["thinking"])["advice"]["note"] == ""
    assert screen.ask("/new", {"setup": {**SETUP, "factions": ["lizard", "eyrie"], "viewer": 1}})[0] == 200
    for at, card in enumerate(["fox_anvil", "bird_ambush", "mouse_sword"]):
        screen.play({"kind": "card", "card": card}, at=at)
    screen.state(lambda s: s["advice"] and not s["advice"]["thinking"])
    assert asked[0] == BASE and asked[-1] == ["lizard", "eyrie"]
    close()
