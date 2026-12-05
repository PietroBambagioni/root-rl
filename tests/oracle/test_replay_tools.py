"""Test degli strumenti per analizzare il replay dei log della mod (tools/oracle/replay_corpus.py,
tools/oracle/replay_diff.py, tools/oracle/mirror_probe.py)."""

import json
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "oracle"))
import mirror_probe  # noqa: E402
import replay_corpus  # noqa: E402
import replay_diff  # noqa: E402
from oracle_replay import Entity  # noqa: E402
from oracle_to_replay import convert  # noqa: E402

# Partita del bridge che il motore rigioca fino in fondo dopo 0020507 (Dominio prima del
# Better Burrow Bank); i log del bridge restano in locale
CLEAN_LOG = ROOT / "extracted" / "oracle_logs_bridge" / "61c82d21-f999-44f8-9ab7-d507b499993d.jsonl"
needs_clean_log = pytest.mark.skipif(not CLEAN_LOG.exists(), reason="log del bridge non presente")
BROKEN_LOG = '{"seq": 0}\n'  # nessuno stato di gioco: il convertitore non sa leggerlo


def test_find_logs_skips_empty_files_and_filters_by_id_prefix(tmp_path: Path) -> None:
    (tmp_path / "bottle_1").mkdir()
    (tmp_path / "bottle_1" / "aaaa1111-x.jsonl").write_text(BROKEN_LOG)
    (tmp_path / "bbbb2222-y.jsonl").write_text(BROKEN_LOG)
    (tmp_path / "cccc3333-z.jsonl").write_text("")
    (tmp_path / "notes.txt").write_text(BROKEN_LOG)
    assert sorted(p.name for p in replay_corpus.find_logs([tmp_path])) == ["aaaa1111-x.jsonl", "bbbb2222-y.jsonl"]
    assert [p.name for p in replay_corpus.find_logs([tmp_path], {"bbbb", "cccc"})] == ["bbbb2222-y.jsonl"]


def test_an_unreadable_log_is_reported_as_a_conversion_error(tmp_path: Path) -> None:
    log = tmp_path / "broken.jsonl"
    log.write_text(BROKEN_LOG)
    outcome = replay_corpus.replay_log(log)
    assert outcome.error is not None and outcome.error.startswith("conversione: ")
    assert outcome.truncation is None


def test_a_replay_error_keeps_the_truncation_reason(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def unreachable(*_: Any) -> None:
        raise ValueError("g: punto di controllo 3/9 (seq 120) irraggiungibile\n  hands: ...")

    monkeypatch.setattr(replay_corpus, "convert", lambda _: {"map": "fall", "truncated": {"reason": "Law 9.6.4"}})
    monkeypatch.setattr(replay_corpus.root_rs, "replay_samples", unreachable)
    outcome = replay_corpus.replay_log(tmp_path / "g.jsonl")
    assert outcome.error == "g: punto di controllo 3/9 (seq 120) irraggiungibile\n  hands: ..."
    assert outcome.truncation == "Law 9.6.4"


def test_the_corpus_exit_code_says_whether_a_log_failed(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert replay_corpus.main([str(tmp_path)]) == 0
    assert capsys.readouterr().out.startswith("0 partite, 0 errori")
    (tmp_path / "broken.jsonl").write_text(BROKEN_LOG)
    assert replay_corpus.main([str(tmp_path), "--workers", "1"]) == 1
    out = capsys.readouterr().out
    assert out.startswith("1 partite, 1 errori")
    assert f"{tmp_path / 'broken.jsonl'}: conversione: " in out


@needs_clean_log
def test_a_log_without_differences_replays_to_the_end() -> None:
    assert replay_corpus.replay_log(CLEAN_LOG).error is None


def test_projection_delta_opens_objects_but_not_value_lists_and_skips_the_deck() -> None:
    prev = {
        "vp": [3, 5],
        "deck": ["a", "b"],
        "hands": [["fox_ambush"], []],
        "board": [{"buildings": [["Sawmill", 0]]}],
        "eyrie": [{"leader": "Builder"}, None],
    }
    cur = {
        "vp": [3, 6],
        "deck": ["a"],
        "hands": [["fox_ambush"], ["bird_ambush"]],
        "board": [{"buildings": [["Sawmill", 0], ["Roost", 1]]}],
        "eyrie": [{"leader": "Builder"}, None],
    }
    assert replay_diff.projection_delta(prev, cur) == [
        ("board[0].buildings", [["Sawmill", 0]], [["Sawmill", 0], ["Roost", 1]]),
        ("hands[1]", [], ["bird_ambush"]),
        ("vp", [3, 5], [3, 6]),
    ]


def _entity(eid: str, name: str, attrs: dict[int, Any], children: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Entità nel formato di SerializedGameState."""
    return {
        "entityID": eid,
        "entityName": name,
        "attributes": [{"name": k, "value": v} for k, v in attrs.items()],
        "children": children or [],
    }


def test_labels_name_clearings_cards_pieces_and_players() -> None:
    state = {
        "root": Entity("Game", None),
        "p0": Entity("Player", "root", {500011: "MarquiseDeCat"}),
        "hand": Entity("Hand", "p0"),
        "c3": Entity("Clearing", "board", {500000: "Clearing", 500002: 3}),
        "card": Entity("Card", "hand", {10020: "fox_dominance", 500009: "Card"}),
        "w": Entity("Warrior", "c3", {500009: "Warrior", 500011: "EyrieDynasties"}),
    }
    labels = [replay_diff.label(state, "root", e) for e in ("c3", "card", "w", "p0", "hand", "0123456789")]
    assert labels == [
        "radura3",
        "carta:fox_dominance",
        "Warrior::EyrieDyn",
        "giocatore:MarquiseDeCat",
        "Hand@Marquise",
        "01234567",
    ]


def test_log_lines_names_the_entities_and_keeps_to_the_seq_window(tmp_path: Path) -> None:
    clearings = [_entity(f"c{i}", "Clearing", {500000: "Clearing", 500002: i}) for i in (0, 3)]
    warrior = _entity("w", "Warrior", {500009: "Warrior", 500011: "MarquiseDeCat"})
    clearings[0]["children"] = [warrior]
    tree = _entity("root", "Game", {}, [_entity("board", "Board", {}, clearings)])
    rows: list[dict[str, Any]] = [
        {"seq": 1, "to": "", "msg": {"name": "SerializedGameState", "value": {"entities": tree}}},
        {"seq": 2, "to": "", "msg": {"name": "EntityMoved", "value": {"entityID": "w", "sourceID": "c0", "destinationID": "c3"}}},
        {"seq": 3, "response": {"msg": {"value": {"selection": {"entityID": "w", "targetResponses": [{"entityList": ["c0"]}]}}}}},
        {"seq": 4, "to": "", "msg": {"name": "AttributeModified", "value": {"entityID": "c3", "attribute": {"name": 500047, "value": "MarquiseDeCat"}}}},
        {"seq": 5, "to": "", "msg": {"name": "EntityMoved", "value": {"entityID": "w", "sourceID": "c3", "destinationID": "c0"}}},
    ]
    log = tmp_path / "g.jsonl"
    log.write_text("".join(json.dumps(r) + "\n" for r in rows))
    # i messaggi fuori dalla finestra (seq 2 e 5) aggiornano lo stato ma non si stampano
    assert list(replay_diff.log_lines(log, 3, 4)) == [
        "3 RSP Warrior::Marquise [['radura0']]",
        '4   attr radura3 500047="MarquiseDeCat"',
    ]


@needs_clean_log
def test_replay_diff_prints_the_delta_and_the_log_between_two_points(capsys: pytest.CaptureFixture[str]) -> None:
    cps = convert(CLEAN_LOG)["checkpoints"]
    assert replay_diff.main([str(CLEAN_LOG), "5"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith(f"punti 4 (seq {cps[4]['seq']}) -> 5 (seq {cps[5]['seq']})")
    assert any(" REQ " in line for line in lines[1:])
    with pytest.raises(SystemExit):
        replay_diff.main([str(CLEAN_LOG), "0"])


class FakeMirror:
    """Registra le sincronizzazioni; fallisce sulle proiezioni marcate `bad`."""

    def __init__(self, *_: Any) -> None:
        self.calls: list[tuple[list[list[int]], list[list[str]], list[str]]] = []

    def sync(self, projection_json: str, dice: list[list[int]], refills: list[list[str]], drawn: list[str]) -> int:
        self.calls.append((dice, refills, drawn))
        if json.loads(projection_json).get("bad"):
            raise ValueError("hands: motore [] / oracolo []")
        return 1


def test_the_probe_gives_each_roll_once_and_every_refill_at_the_first_sync(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mirror_probe.root_rs, "OracleMirror", FakeMirror)
    rep = {
        "map": "fall",
        "factions": ["Marquise", "Eyrie"],
        "suits": [],
        "deck": [],
        "dice": [[1, 2], [3, 0], [2, 2]],
        "refills": [["fox_ambush", "bird_ambush"]],
        "checkpoints": [
            {"seq": 10, "state": {"rolls": 0}},
            {"seq": 20, "state": {"rolls": 2, "bad": True}},
            {"seq": 30, "state": {"rolls": 3}},
            {"seq": 40, "state": {"rolls": 3}},
        ],
    }
    mirror, failures = mirror_probe.mirror_until(rep, 3)
    assert mirror.calls == [
        ([], [["fox_ambush", "bird_ambush"]], []),
        ([[1, 2], [3, 0]], [], []),
        ([[2, 2]], [], []),
    ]
    assert failures == [(1, "hands: motore [] / oracolo []")]


@needs_clean_log
def test_the_probe_shows_the_question_and_plays_the_given_action(capsys: pytest.CaptureFixture[str]) -> None:
    mirror, _ = mirror_probe.mirror_until(convert(CLEAN_LOG), 5)
    decider = mirror.candidate_deciders()[0]
    action = mirror.state(decider).describe_legal()[0][0]
    assert mirror_probe.main([str(CLEAN_LOG), "5", str(action)]) == 0
    out = capsys.readouterr().out
    assert "specchio al punto 4 (seq " in out
    assert f"decisore {decider} | Decision" in out
    assert f"  dopo {action} | " in out
