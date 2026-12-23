"""I consigli al tavolo (PLAN.md T6.1): la stessa scelta della ricerca misurata, un pezzo di turno per volta."""
from __future__ import annotations

import random
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest

from rl.search import make_search_policy_fn
from table import advice
from table.advice import Expert, expert_for, my_question, plan
from table.session import Session, Setup
from test_session import BASE, play

SMALL = replace(advice.EXPERT, rollouts=8, top_k=3, threads=1)


def save_network(path: Path, factions: list[str]) -> Path:
    """Una rete piccola e mai allenata: conta solo che le scelte siano le stesse."""
    import torch

    from rl.ppo import Config, SelfPlay, make_model

    torch.manual_seed(0)
    cfg = Config(envs=1, hidden=16, factions=",".join(factions), random_suits=True)
    torch.save({"model": make_model(SelfPlay(cfg).games[0], cfg).state_dict(), "config": asdict(cfg)}, path)
    return path


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return save_network(tmp_path_factory.mktemp("rete") / "net.pt", BASE)


@pytest.fixture
def expert(checkpoint: Path, monkeypatch: pytest.MonkeyPatch) -> Expert:
    monkeypatch.setattr(advice, "EXPERT", SMALL)
    return Expert(checkpoint)


def my_turns(seed: int, count: int) -> list[Session]:
    """Situazioni di una partita a caso in cui tocca a chi viene assistito."""
    session, rng, found = Session(Setup("fall", BASE, 0)), random.Random(seed), []
    while len(found) < count:
        play(session, rng, 1)
        if my_question(session) is not None:
            found.append(session.fork())
    return found


def test_the_advice_is_the_choice_of_the_measured_search(expert: Expert, checkpoint: Path) -> None:
    measured = make_search_policy_fn(checkpoint, SMALL)
    for session in my_turns(1, 12):
        place = my_question(session)
        assert place is not None
        game = session.table.game(session.points[session.groups[place][0]]["index"])
        options = expert.options(game)
        assert options[0][0] == measured(game)
        assert all(0.0 <= share <= 1.0 and game.action_mask()[action] for action, share in options)
        # le alternative dalla più promettente
        assert [share for _, share in options[1:]] == sorted((s for _, s in options[1:]), reverse=True)


def test_a_plan_can_be_followed_to_its_end(expert: Expert) -> None:
    for session in my_turns(2, 8):
        steps = list(plan(session, expert))
        moves, lines = [move for move, _ in steps], steps[-1][1]
        assert max(move.line for move in moves) < len(lines)
        assert session.events == []  # il piano si fa su una copia
        turn = session.points[0]["game"]["turn"]
        for move in moves[:-1]:
            session.apply(move.event)
            assert my_question(session) is not None
        session.apply(moves[-1].event)
        assert session.told() == lines
        # si ferma quando decide il caso o un altro, o il turno è finito
        assert my_question(session) is None or len(session.groups) > 1 or session.points[0]["game"]["turn"] != turn


def test_candidates_dropped_early_keep_their_estimate(expert: Expert, monkeypatch: pytest.MonkeyPatch) -> None:
    # la seconda candidata è uscita dopo due mondi, sotto di 0,2: la stima è quella della prima meno 0,2,
    # non la media dei due mondi facili che ha giocato
    game = my_turns(3, 1)[0].table.game(0)
    legal = int(np.flatnonzero(game.action_mask()).size)
    assert legal >= 2
    mat = np.array([[0.9, 0.7], [0.9, 0.7], [0.1, np.nan], [0.1, np.nan]])
    monkeypatch.setattr(advice, "EXPERT", replace(SMALL, rollouts=4, top_k=2))
    monkeypatch.setattr(advice, "staged_matrix", lambda *_: mat)
    shares = [share for _, share in expert.options(game)]
    assert shares == pytest.approx([0.5, 0.3])


def test_no_advice_when_somebody_else_decides(expert: Expert) -> None:
    session = Session(Setup("fall", BASE, 3))
    assert my_question(session) is None  # comincia la Marchesa, e prima ci sono le carte da nominare
    assert list(plan(session, expert)) == []


def test_each_table_gets_the_network_trained_for_it(checkpoint: Path, tmp_path: Path) -> None:
    mixed = tmp_path / "mixed.pt"
    # finché la rete a dieci fazioni non c'è, consiglia quella di prima
    assert expert_for(["lizard", "eyrie"], checkpoint, mixed).trained == set(BASE)
    save_network(mixed, [*BASE, "lizard"])
    # con sole fazioni base, in qualunque ordine di turno e anche in due o in tre, resta la rete di prima
    for factions in (BASE[::-1], BASE[1:], BASE[:2]):
        assert expert_for(factions, checkpoint, mixed).trained == set(BASE)
    for factions in (["lizard", "eyrie"], [*BASE, "lizard"]):
        assert expert_for(factions, checkpoint, mixed).trained == {*BASE, "lizard"}
    # la rete si legge dal disco una volta sola
    assert expert_for(BASE, checkpoint, mixed) is expert_for(BASE, checkpoint, mixed)
