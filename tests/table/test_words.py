"""Testi del tavolo (PLAN.md T6.2): ogni domanda e ogni risposta del motore ha il suo in italiano."""
from __future__ import annotations

import re
from pathlib import Path

import pytest

import root_rs
from table.words import CARDS, DATA, FACTIONS, STEPS, Voice, card_kinds, contract, difference, json_piece, step_of

ENGINE = DATA.parent / "engine" / "root-engine" / "src"
# passi che il motore fa da solo, o che aspettano un evento casuale
AUTOMATIC = {
    "BattleRoll", "Draw", "SuitMarkers", "ShuffleDeck", "DealStartingHands", "VagabondOrder", "ShuffleQuests",
    "RuinItems", "BirdsongStart", "DaylightStart", "EveningStart", "StealCard", "SupporterDraw", "Revolt",
    "Sympathize", "AllianceDraw", "DiscardRandom", "MobDie", "SetupFactions", "Turn", "Birdsong", "Evening", "EndTurn",
    "VagabondAllyCheck", "Lizard.AdjustOutcast", "Riverfolk.Business", "Duchy.Muster", "Hundreds.Raze",
    "Hundreds.Recruit", "Hundreds.Oppress", "Hundreds.Draw", "Keepers.ScatterRelics", "Keepers.ScatterRest",
    "Keepers.Unearth", "Keepers.LiveOffTheLand", "Keepers.Draw",
}  # fmt: skip


def variants(source: Path, enum: str) -> list[str]:
    body = re.search(rf"^pub enum {enum} \{{\n(.*?)^\}}", source.read_text(), re.S | re.M)
    assert body, f"{enum} non è in {source}"
    return re.findall(r"^    ([A-Z]\w+)", body[1], re.M)


def test_every_question_of_the_engine_has_a_text() -> None:
    steps = set(variants(ENGINE / "state.rs", "Step"))
    for faction in ("Lizard", "Riverfolk", "Duchy", "Corvid", "Hundreds", "Keepers"):
        steps.remove(faction)
        steps |= {f"{faction}.{s}" for s in variants(ENGINE / "factions" / f"{faction.lower()}.rs", f"{faction}Step")}
    assert steps - AUTOMATIC == set(STEPS)


def test_every_action_has_a_name() -> None:
    maps, cards = DATA / "maps" / "fall.json", DATA / "cards" / "base.json"
    game = root_rs.Game(maps.read_text(), cards.read_text(), ["marquise", "eyrie"], 1)
    voice = Voice(["marquise", "eyrie", "alliance", "vagabond", "lizard"])
    view = {"map": {"clearings": [{"suit": "fox"}] * 12, "forests": []}}
    for action in game.action_names:
        # i nodi oltre le radure sono foreste, e i passi del Seguito chiamano le colonne con dei bottoni
        if action != "pass":
            assert voice.noun(view, 0, "Daylight", action)
    assert [name for name in game.action_names if name.startswith("card:")] == [f"card:{k}" for k in CARDS]


def test_cards_are_the_ones_of_the_engine() -> None:
    kinds = card_kinds()
    assert len(kinds) == 54
    assert list(dict.fromkeys(kinds)) == list(CARDS)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("contro le Aquile", "contro le Aquile"),
        ("di le Aquile", "delle Aquile"),
        ("a l'Alleanza", "all'Alleanza"),
        ("da il Vagabondo a la Marchesa", "dal Vagabondo alla Marchesa"),
        ("in la foresta B", "nella foresta B"),
        ("esaurendo gli stivali di i Corvi", "esaurendo gli stivali dei Corvi"),
        ("a Topo 5 con 1 guerrieri", "a Topo 5 con 1 guerriero"),
        ("con 11 guerrieri", "con 11 guerrieri"),
    ],
)
def test_prepositions_join_their_article(text: str, expected: str) -> None:
    assert contract(text) == expected


def test_steps_and_pieces_are_read_from_the_json_of_the_engine() -> None:
    assert step_of("Daylight") == ("Daylight", {})
    assert step_of({"MoveCount": {"player": 1, "from": 2, "to": 3}})[0] == "MoveCount"
    plot = {"Corvid": {"player": 1, "step": {"PlotKind": {"clearing": 3}}}}
    assert step_of(plot) == ("Corvid.PlotKind", {"player": 1, "step": {"PlotKind": {"clearing": 3}}, "clearing": 3})
    assert step_of({"Riverfolk": {"player": 0, "step": {"SetPrice": "HandCard"}}})[1]["value"] == "HandCard"
    assert json_piece({"Base": "fox"}) == "Base(Fox)"
    assert json_piece({"Relic": ["Tablet", 2]}) == "RelicTablet2"


def test_relics_agree_with_their_article() -> None:
    voice = Voice(["keepers", "eyrie"])
    assert voice.piece("RelicJewelry0") == "il gioiello coperto"
    assert voice.piece("RelicFigure0") == "la statuetta coperta"
    assert voice.piece("RelicTablet3") == "la tavoletta da 3"


@pytest.mark.parametrize(
    ("before", "after", "expected"),
    [
        ("3", "5", " 5 (+2)"),
        ("Despota", "Costruttore", ": Costruttore"),
        ("uccello", "", ": niente"),
        ("spada, stivali ×2", "spada ×2, stivali", " +spada, −stivali"),
        ("spada", "sacco, spada", " +sacco"),
        ("torcia", "", ": niente"),
    ],
)
def test_changes_of_a_board_entry(before: str, after: str, expected: str) -> None:
    assert difference(before, after) == expected


def test_two_vagabonds_are_told_apart() -> None:
    assert Voice(["vagabond", "eyrie", "vagabond"]).seats == ["il Vagabondo 1", "le Aquile", "il Vagabondo 3"]
    assert set(FACTIONS) >= {"marquise", "keepers"}
