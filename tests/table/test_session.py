"""La partita seguita al tavolo (PLAN.md T6.2): eventi, cronaca, annulla e salvataggio."""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import pytest

from table.session import SNAPSHOTS, Session, Setup, markers
from table.words import FACTIONS, MAPS, RELICS

BASE = ["marquise", "eyrie", "alliance", "vagabond"]


def outcome(chance: dict[str, Any], rng: random.Random) -> Any:
    """Un esito a caso per l'evento che la pagina chiede."""
    if chance["kind"] == "BattleDice":
        return [rng.randrange(4), rng.randrange(4)]
    values = [option["value"] for option in chance.get("options", [])]
    if "slots" in chance:
        return rng.sample(values * chance["each"], len(chance["slots"]))
    return rng.choice(values) if values else None


def some_event(session: Session, rng: random.Random) -> dict[str, Any] | None:
    """Una cosa a caso fra quelle che la pagina propone; `None` a partita finita."""
    points = session.view()["points"]
    i = rng.randrange(len(points))
    point = points[i]
    if "cards" in point:
        return {"kind": "card", "point": i, "card": rng.choice(point["cards"])["kind"]}
    if point["choices"]:
        return {"kind": "act", "point": i, "action": rng.choice(point["choices"])["action"]}
    if "chance" in point:
        return {"kind": "chance", "point": i, "value": outcome(point["chance"], rng)}
    return None


def play(session: Session, rng: random.Random, events: int) -> None:
    for _ in range(events):
        event = some_event(session, rng)
        if event is None:
            return
        session.apply(event)


@pytest.mark.parametrize("seed", range(8))
def test_random_games_go_through_the_page(seed: int) -> None:
    # ogni evento proposto si può inserire, e ogni situazione si può mostrare
    rng = random.Random(seed)
    factions = rng.sample(list(FACTIONS), rng.randint(2, 4))
    session = Session(Setup(list(MAPS)[seed % 4], factions, rng.randrange(len(factions)), random_suits=seed % 3 == 0))
    play(session, rng, 250)
    json.dumps(session.view())
    assert len(session.events) > 50


def start(session: Session, *, until: str) -> None:
    """Prepara il tavolo con le prime scelte proposte, finché la pagina non fa la domanda `until`."""
    for _ in range(60):
        points = session.view()["points"]
        if points[0]["prompt"] == until:
            return
        point = points[0]
        if "cards" in point:
            session.apply({"kind": "card", "card": point["cards"][0]["kind"]})
        elif "chance" in point:
            session.apply({"kind": "chance", "value": outcome(point["chance"], random.Random(1))})
        else:
            session.apply({"kind": "act", "action": point["choices"][0]["action"]})
    raise AssertionError(f"domanda mai fatta: {until}")


def act(session: Session, *actions: str) -> None:
    for action in actions:
        session.apply({"kind": "act", "action": action})


@pytest.fixture
def marquise_turn() -> Session:
    """Primo Giorno della Marchesa, che è chi viene assistito, col Mastio in Volpe 1."""
    session = Session(Setup("fall", BASE, 0))
    start(session, until="Che cosa fa nel Giorno?")
    return session


def test_a_move_is_told_in_one_line(marquise_turn: Session) -> None:
    session = marquise_turn
    act(session, "button:March", "clearing:4", "clearing:5", "clearing:5", "clearing:3", "number:2")
    line = session.view()["lines"][-1]
    assert line["seat"] == 0
    assert line["text"] == "Marcia da Topo 5 a Volpe 6 con 1 guerriero, da Volpe 6 a Coniglio 4 con 2 guerrieri"
    assert line["changes"] == [
        "Topo 5: guerrieri della Marchesa 0 (-1)",
        "Volpe 6: guerrieri della Marchesa 2 (+1)",
        "Coniglio 4: guerrieri della Marchesa 3 (+2)",
        "Volpe 6: guerrieri della Marchesa 0 (-2)",
    ]


def test_the_opponents_silence_is_not_asked(marquise_turn: Session) -> None:
    session, rng = marquise_turn, random.Random(3)
    silence, points = 0, 0
    for _ in range(80):
        play(session, rng, 1)
        for point in session.view()["points"]:
            points += point["seat"] not in (0, None)
            silence += any(choice["action"] == "pass" for choice in point["choices"]) and point["seat"] != 0
            # una situazione senza niente da toccare non aiuta nessuno
            assert point["choices"] or "cards" in point or "chance" in point
    assert points > 20 and silence == 0


def test_undo_gives_back_the_same_page() -> None:
    session, rng = Session(Setup("fall", BASE, 2)), random.Random(5)
    pages = []
    # più eventi di quelli tenuti pronti: gli ultimi annulla rigiocano la partita dall'inizio
    for _ in range(SNAPSHOTS + 5):
        pages.append(session.view())
        play(session, rng, 1)
    for page in reversed(pages):
        session.undo()
        assert session.view() == page
    with pytest.raises(ValueError):
        session.undo()


def test_searching_more_keeps_what_was_already_there() -> None:
    session, rng = Session(Setup("fall", BASE, 2)), random.Random(5)
    play(session, rng, 40)
    before = session.view()
    session.search_more()
    after = session.view()
    prompts = [point["prompt"] for point in after["points"]]
    assert all(point["prompt"] in prompts for point in before["points"])
    assert after["lines"] == before["lines"] and after["events"] == before["events"]


def test_a_saved_game_goes_on_from_where_it_was(tmp_path: Path) -> None:
    path = tmp_path / "partita.json"
    session, rng = Session(Setup("lake", BASE, 1), path), random.Random(6)
    play(session, rng, 80)
    assert Session.load(path).view() == session.view()
    session.undo()
    assert Session.load(path).view() == session.view()


def test_what_cannot_have_happened_changes_nothing(marquise_turn: Session, tmp_path: Path) -> None:
    session = marquise_turn
    before = session.view()
    wrong: list[dict[str, Any]] = [
        {"kind": "act", "action": "clearing:3"},
        {"kind": "act", "action": "non esiste"},
        {"kind": "act", "point": 7, "action": "button:March"},
        {"kind": "chance", "value": [1, 2]},
        {"kind": "card", "card": "fox_anvil"},
        {"kind": "boh"},
    ]
    for event in wrong:
        with pytest.raises((ValueError, IndexError, KeyError)):
            session.apply(event)
    assert session.view() == before


def test_setups_that_do_not_exist_are_refused() -> None:
    for setup in (("luna", BASE, 0), ("fall", [*BASE, "gatti"], 0), ("fall", BASE, 4)):
        with pytest.raises(ValueError):
            Setup(*setup)
    with pytest.raises(ValueError):  # Law 5.1.1: una fazione per giocatore
        Session(Setup("fall", ["eyrie", "eyrie"], 0))
    with pytest.raises(ValueError, match="Advanced Setup"):  # Law 5: gli angoli sono quattro
        Setup("fall", ["marquise", "eyrie", "lizard", "duchy", "keepers"], 0)
    Session(Setup("fall", ["marquise", "eyrie", "lizard", "duchy", "corvid"], 0))


def test_relics_are_asked_where_they_can_go() -> None:
    session, rng = Session(Setup("fall", ["keepers", "marquise"], 0)), random.Random(1)
    asked: dict[str, dict[str, Any]] = {}
    for _ in range(400):
        for point in session.view()["points"]:
            if "chance" in point:
                asked.setdefault(point["chance"]["kind"], point["chance"])
        play(session, rng, 1)
    # Law 15.3.1: una per foresta; 15.3.4: le cinque rimaste lontano dai propri guerrieri
    assert len(asked["Relics"]["slots"]) == 7
    assert len(asked["RelicForests"]["slots"]) == 5 <= len(asked["RelicForests"]["options"]) < 7
    # Law 15.2.1: di ogni tipo una vale 1, una 2 e due 3; l'indice è il posto fra quelle non ancora viste
    assert asked["RelicValue"]["options"] == [
        {"value": 0, "label": "1"}, {"value": 1, "label": "2"}, {"value": 2, "label": "3"},
    ]  # fmt: skip


def test_markers_become_the_order_the_engine_wants() -> None:
    suits = ("fox", "rabbit", "mouse")
    assert markers(["mouse", "fox", "mouse"] + ["rabbit"] * 4 + ["fox"] * 3 + ["mouse"] * 2, suits) == [
        8, 0, 9, 4, 5, 6, 7, 1, 2, 3, 10, 11,
    ]  # fmt: skip
    with pytest.raises(ValueError, match="quattro per tipo"):
        markers(["fox"] * 5, suits)
    with pytest.raises(ValueError, match="manca"):
        markers(["fox"], suits)
    # le reliquie che avanzano aspettano, in fondo
    assert sorted(markers(["Tablet", "Figure"], tuple(RELICS), 12)) == list(range(12))
