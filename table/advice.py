"""I consigli dell'Esperto durante una partita vera (PLAN.md T6.1, T6.2).

L'Esperto è la configurazione misurata in T4.5: la rete con la ricerca a stadi. Il consiglio non è una
risposta sola ma il pezzo di turno che si può decidere adesso, cioè fino al prossimo dado, carta da
pescare o risposta di un altro. Si calcola su una copia della partita, così le righe del consiglio sono
scritte come quelle della cronaca.
"""
from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from rl.search import NetEvaluator, SearchConfig, staged_choice, staged_matrix, state_key
from table.session import Session

CHECKPOINTS = Path(__file__).resolve().parents[1] / "checkpoints"
# allenata solo in 4 con le fazioni base (T4.4), e a dieci fazioni in 4 e in 5 (T4.11)
CHECKPOINT = CHECKPOINTS / "t44_v2_h192_4maps_3000it" / "best.pt"
MIXED_CHECKPOINT = CHECKPOINTS / "t411_ten_factions" / "best.pt"
# C1 a stadi (D11 in docs/decisioni.md)
EXPERT = SearchConfig(rollouts=32, top_k=4, level="hard", threads=2, margin=0.02, viewer_policy="net", depth=1,
                      opponent_policy="net", prune_z=2.0)
BASE_FACTIONS = {"marquise", "eyrie", "alliance", "vagabond"}
LONGEST_PLAN = 40


class Expert:
    def __init__(self, checkpoint: Path = CHECKPOINT) -> None:
        import torch

        from rl.ppo import load, tensors

        torch.set_num_threads(1)  # i lotti sono piccoli: con più thread, a Mac occupato, va dieci volte più piano
        self.model, config = load(checkpoint)
        self.model.eval()
        self.net = NetEvaluator(self.model, config.shaping)
        self.trained = set(config.factions.split(","))
        self.tensors = tensors

    def options(self, game: Any) -> list[tuple[int, float]]:
        """Le azioni che l'Esperto ha provato con la quota di vittoria stimata; la prima è la sua scelta,
        la stessa di `rl.search.search_action`."""
        import torch

        seat = game.decider
        obs, mask, adjacency = game.observe(seat), game.action_mask(), game.adjacency()
        with torch.no_grad():
            logits = self.model(*self.tensors([obs], [mask], [adjacency]))[0][0].numpy()
        legal = np.flatnonzero(mask)
        order = legal[np.argsort(-logits[legal], kind="stable")][: EXPERT.top_k]
        if len(order) == 1:
            return [(int(order[0]), float(self.net.win_shares([game], seat)[0]))]
        # il seed viene dallo stato, come in `make_search_policy_fn`: stessa situazione, stesso consiglio
        seed = int.from_bytes(state_key(seat, obs, mask, adjacency)[:8], "little")
        mat = staged_matrix(game, order, EXPERT, seed, self.net)
        # le candidate uscite prima si confrontano con la mossa della rete sui mondi che hanno giocato
        shares = np.nanmean(mat[:, 0]) + np.nanmean(mat - mat[:, :1], axis=0)
        best = staged_choice(order, mat, EXPERT)
        options = sorted(zip(map(int, order), shares.tolist()), key=lambda o: (o[0] != best, -o[1]))
        return [(action, min(max(share, 0.0), 1.0)) for action, share in options]


_load = lru_cache(maxsize=2)(Expert)


def expert_for(factions: Iterable[str], base: Path = CHECKPOINT, mixed: Path = MIXED_CHECKPOINT) -> Expert:
    """L'Esperto del tavolo (D31): con sole fazioni base la rete allenata su quelle, che è più forte anche in 2 e
    in 3; altrove quella a dieci fazioni, se c'è."""
    return _load(base if BASE_FACTIONS.issuperset(factions) or not mixed.exists() else mixed)


@dataclass(frozen=True)
class Move:
    """Una risposta del consiglio."""

    event: dict[str, Any]  # come si inserisce nella partita (`Session.apply`)
    prompt: str
    options: list[dict[str, Any]]  # la scelta e poi le alternative: testo e quota di vittoria
    line: int  # la riga del consiglio che la racconta


def my_question(session: Session) -> int | None:
    """La posizione fra le proposte della domanda a chi viene assistito, se ce n'è una sola."""
    mine = [
        i
        for i, group in enumerate(session.groups)
        if not session.points[group[0]]["unknown"] and session.decider(group[0]) == session.setup.viewer
    ]
    return mine[0] if len(mine) == 1 else None


def plan(session: Session, expert: Expert) -> Iterator[tuple[Move, list[str]]]:
    """Le risposte consigliate una alla volta, ognuna con le righe del consiglio scritte fin lì."""
    session = session.fork()
    turn = session.points[0]["game"]["turn"]
    for _ in range(LONGEST_PLAN):
        place = my_question(session)
        if place is None:
            return
        here = session.groups[place][0]
        point = session.points[here]
        options = expert.options(session.table.game(point["index"]))
        move = Move(
            {"kind": "act", "point": place, "action": session.names[options[0][0]]},
            session.prompt(point),
            [{"label": session.label(point, action), "share": round(share, 3)} for action, share in options],
            len(session.lines) - (not session.opens_line(here)),
        )
        session.apply(move.event)
        yield move, session.told()
        # la risposta di un altro, un dado o una carta cambiano tutto: il resto si decide dopo
        if len(session.groups) > 1 or session.points[0]["game"]["turn"] != turn:
            return
