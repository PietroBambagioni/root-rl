"""Correzioni a mano al tavolo (PLAN.md T6.2): quando si è sbagliata una regola."""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import pytest

from table.fixes import ITEM_STATES, node_fixes, seat_fixes
from table.session import Session, Setup
from table.words import FACTIONS, MAPS, SUITS
from test_session import BASE, act, play, some_event, start


@pytest.fixture
def game() -> Session:
    """Primo Giorno della Marchesa, vista dalle Aquile."""
    session = Session(Setup("fall", BASE, 1))
    start(session, until="Che cosa fa nel Giorno?")
    return session


def changes(entry: dict[str, Any]) -> dict[str, Any]:
    """Quello che si può toccare in una voce: + (`more`) e − (`less`), o i pulsanti col loro nome."""
    return {**{step: entry[step] for step in ("less", "more") if entry.get(step)}, **dict(entry.get("buttons", []))}


def fix(session: Session, label: str, step: str, *, node: int | None = None, seat: int = 0) -> None:
    """Tocca un pulsante accanto a una voce."""
    entries = (seat_fixes(session, seat) if node is None else node_fixes(session, node))["entries"]
    entry = next(entry for entry in entries if entry["label"] == label)
    session.apply({"kind": "correct", "seat": entry["seat"], "change": changes(entry)[step]})


def pieces(session: Session, node: int) -> dict[str, int]:
    return {piece["name"]: piece["count"] for piece in session.view()["board"]["nodes"][node]["pieces"]}


def test_pieces_become_what_is_on_the_table(game: Session) -> None:
    before = pieces(game, 5)
    fix(game, "Guerrieri della Marchesa", "more", node=5)
    fix(game, "Segheria", "more", node=5)
    fix(game, "Guerrieri delle Aquile", "more", node=5)
    after = pieces(game, 5)
    assert after["guerrieri della Marchesa"] == before["guerrieri della Marchesa"] + 1
    assert (after["segheria"], after["guerrieri delle Aquile"]) == (1, 1)
    # la cronaca dice solo che cosa ha cambiato ogni correzione
    assert [line["changes"] for line in game.view()["lines"][-3:]] == [
        ["Volpe 6: guerrieri della Marchesa 2 (+1)"],
        ["Volpe 6: segheria 1 (+1)"],
        ["Volpe 6: guerrieri delle Aquile 1 (+1)"],
    ]
    assert game.view()["points"][0]["prompt"] == "Che cosa fa nel Giorno?"


def test_the_new_pieces_can_move(game: Session) -> None:
    # Law 4.2: la Marchesa muove dove governa; in Volpe 6 ora ha tre guerrieri
    for _ in range(2):
        fix(game, "Guerrieri della Marchesa", "more", node=5)
    act(game, "button:March", "clearing:5", "clearing:6")
    [point] = game.view()["points"]
    assert [choice["action"] for choice in point["choices"]] == ["number:1", "number:2", "number:3"]


def test_points_items_and_pawns(game: Session) -> None:
    fix(game, "Punti", "more", seat=2)
    fix(game, "Spada: a faccia in giù", "more", seat=3)
    fix(game, "Pedina del Vagabondo", "Mettila qui", node=0)
    seats = game.view()["seats"]
    assert seats[2]["vp"] == 1
    assert "spada" in seats[3]["facts"]["oggetti a faccia in giù"]
    assert pieces(game, 0)["pedina del Vagabondo"] == 1
    # adesso è già lì: la voce non serve più
    assert not any("Pedina" in entry["label"] for entry in node_fixes(game, 0)["entries"])


def test_a_card_drawn_by_mistake_is_named(game: Session) -> None:
    fix(game, "Carte in mano", "more", seat=1)  # chi viene assistito
    [point] = game.view()["points"]
    assert point["prompt"] == "Quale carta ti è arrivata in mano?"
    game.apply({"kind": "card", "card": "mouse_mouseinasack"})  # ce n'è una sola
    assert "mouse_mouseinasack" in [card["kind"] for card in game.view()["seats"][1]["known"]]
    assert game.view()["points"][0]["prompt"] == "Che cosa fa nel Giorno?"
    # e così quella che un altro ha scartato di troppo
    fix(game, "In mano: una carta coperta", "Scarta", seat=0)
    [point] = game.view()["points"]
    assert point["prompt"] == "Negli scarti: quale carta?"
    assert "mouse_mouseinasack" not in [card["kind"] for card in point["cards"]]
    game.apply({"kind": "card", "card": "fox_anvil"})
    view = game.view()
    assert [card["kind"] for card in view["discard"]] == ["fox_anvil"]
    assert view["seats"][0]["facts"]["carte in mano"] == "2"


def test_a_card_drawn_too_few_goes_back_to_the_deck(game: Session) -> None:
    before = game.view()
    fix(game, "Carte in mano", "less", seat=0)
    view = game.view()
    # non c'è niente da nominare: negli scarti non è arrivato niente
    assert view["points"][0]["prompt"] == "Che cosa fa nel Giorno?" and view["discard"] == []
    assert (view["seats"][0]["facts"]["carte in mano"], view["deck_size"]) == ("2", before["deck_size"] + 1)
    fix(game, "Carte in mano", "more", seat=0)
    assert game.view()["seats"] == before["seats"]


@pytest.mark.parametrize("button", ["Nel mazzo", "Scarta"])
def test_my_card_too_many_goes_where_i_put_it(game: Session, button: str) -> None:
    before = game.view()
    [first, *rest] = before["seats"][1]["known"]
    fix(game, f"In mano: {first['name']} ({SUITS[first['suit']]})", button, seat=1)
    view = game.view()
    assert view["seats"][1]["known"] == rest
    assert view["discard"] == ([first] if button == "Scarta" else [])
    assert view["deck_size"] == before["deck_size"] + (button == "Nel mazzo")


def test_a_card_of_mine_with_the_wrong_name_is_replaced(game: Session) -> None:
    wrong = game.view()["seats"][1]["known"][0]
    fix(game, f"In mano: {wrong['name']} ({SUITS[wrong['suit']]})", "Nel mazzo", seat=1)
    fix(game, "Carte in mano", "more", seat=1)
    game.apply({"kind": "card", "card": "mouse_mouseinasack"})
    kinds = [card["kind"] for card in game.view()["seats"][1]["known"]]
    assert len(kinds) == 3 and "mouse_mouseinasack" in kinds and wrong["kind"] not in kinds
    # e quella che non avevo può averla un altro
    act(game, "button:Recruit")
    fix(game, "In mano: una carta coperta", "Scarta", seat=0)
    assert wrong["kind"] in [card["kind"] for card in game.view()["points"][0]["cards"]]


def test_what_cannot_be_is_refused(game: Session) -> None:
    before = game.view()
    wrong: list[tuple[int, dict[str, Any]]] = [
        (0, {"Warriors": {"clearing": 5, "count": 90}}),
        (0, {"Pieces": {"piece": {"Building": "Sawmill"}, "clearing": 0, "count": 3}}),
        (1, {"Pieces": {"piece": {"Token": "Wood"}, "clearing": 0, "count": 1}}),
        (0, {"Points": 30}),
        (0, {"Boh": 1}),
        (9, {"Points": 3}),
    ]
    for seat, change in wrong:
        with pytest.raises(ValueError, match="così non può essere"):
            game.apply({"kind": "correct", "seat": seat, "change": change})
    assert game.view() == before


def test_a_move_is_finished_or_undone_first(game: Session) -> None:
    assert game.view()["correctable"]
    act(game, "button:March")
    assert not game.view()["correctable"]
    with pytest.raises(ValueError, match="mossa a metà"):
        game.apply({"kind": "correct", "seat": 0, "change": {"Points": 3}})
    game.undo()
    game.apply({"kind": "correct", "seat": 0, "change": {"Points": 3}})
    assert game.view()["seats"][0]["vp"] == 3


def test_the_chronicle_says_what_a_correction_changed(game: Session) -> None:
    # una correzione che riporta com'era prima, e una dopo l'altra
    for step in ("more", "more", "less"):
        fix(game, "Punti", step, seat=0)
    assert [line["changes"] for line in game.view()["lines"][-3:]] == [
        ["Marchesa: punti 1 (+1)"],
        ["Marchesa: punti 2 (+1)"],
        ["Marchesa: punti 1 (-1)"],
    ]


def test_the_warlord_is_a_pawn() -> None:
    session = Session(Setup("fall", ["hundreds", "eyrie"], 1))
    start(session, until="Che cosa fa nel Giorno?")
    nodes = session.view()["board"]["nodes"]
    home = next(i for i in range(len(nodes)) if "Signore della Guerra" in pieces(session, i))
    # Law 14.3.2: parte con quattro guerrieri e il Signore della Guerra nella stessa radura
    before = pieces(session, home)["guerrieri delle Centurie"]
    fix(session, "Guerrieri delle Centurie", "more", node=home)
    assert pieces(session, home)["guerrieri delle Centurie"] == before + 1
    fix(session, "Signore della Guerra", "Toglilo", node=home)
    assert pieces(session, home)["guerrieri delle Centurie"] == before + 1
    assert "Signore della Guerra" not in pieces(session, home)


def test_every_state_of_an_item_can_be_corrected(game: Session) -> None:
    fix(game, "Balestra: danneggiati e a faccia in giù", "more", seat=3)
    assert "balestra a faccia in giù" in game.view()["seats"][3]["facts"]["oggetti danneggiati"]
    # le voci degli oggetti che ha vengono prima, così sul telefono non si cercano
    entries = [e for e in seat_fixes(game, 3)["entries"] if e["label"].partition(": ")[2] in ITEM_STATES]
    owned = [any(e["count"] for e in entries[i : i + 4]) for i in range(0, len(entries), 4)]
    assert owned == sorted(owned, reverse=True) and any(owned)


def test_corrections_are_undone_and_saved(game: Session, tmp_path: Path) -> None:
    before = game.view()
    fix(game, "Punti", "more", seat=0)
    game.undo()
    assert game.view() == before
    path = tmp_path / "partita.json"
    game.path = path
    fix(game, "Punti", "more", seat=0)
    fix(game, "Guerrieri della Marchesa", "less", node=5)
    assert Session.load(path).view() == game.view()


@pytest.mark.parametrize("seed", range(4))
def test_every_correction_the_page_offers_is_understood(seed: int) -> None:
    # il motore può dire di no, ma sempre capendo che cosa si chiede, e la partita poi continua
    rng = random.Random(seed)
    factions = rng.sample(list(FACTIONS), 4)
    session = Session(Setup(list(MAPS)[seed], factions, rng.randrange(4)))
    done = 0
    for _ in range(60):
        play(session, rng, 2)
        if not session.view()["correctable"]:
            continue
        node, seat = rng.randrange(len(session.view()["board"]["nodes"])), rng.randrange(4)
        picked = node_fixes(session, node) if rng.random() < 0.6 else seat_fixes(session, seat)
        json.dumps(picked)
        offered = [(entry["seat"], change) for entry in picked["entries"] for change in changes(entry).values()]
        for seat, change in rng.sample(offered, min(2, len(offered))):
            try:
                session.apply({"kind": "correct", "seat": seat, "change": change})
            except ValueError as refusal:
                assert "così non può essere" in str(refusal)
            else:
                done += 1
    assert done > 20


def test_the_game_waits_after_a_correction() -> None:
    # nel Decreto una carta e una battaglia sola: senza correzioni si va dritti ai dadi
    def decree_battle() -> Session:
        session = Session(Setup("fall", ["marquise", "eyrie"], 0))
        rng = random.Random(0)
        for _ in range(400):
            if session.view()["points"][-1]["prompt"] == "Decreto, Combattere: quale carta risolve?":
                return session
            session.apply(some_event(session, rng))
        raise AssertionError("nessuna battaglia dal Decreto")

    session = decree_battle()
    for _ in range(3):
        fix(session, "Punti", "more", seat=0)
        assert session.view()["correctable"]
