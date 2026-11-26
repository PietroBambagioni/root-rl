"""Baseline Random e Greedy sul motore Rust `root_rs` (T4.1).

Entrambe seguono la firma `Opponent` di `rl/ppo.py`:
  `(game: root_rs.Game, rng: np.random.Generator) -> int`

Regole di `greedy_bot`:
- Clona la partita per ogni azione legale, esegue `step`, e completa le decisioni successive dello
  stesso giocatore con mosse semplici finché la decisione non passa all'avversario (`decider != player`),
  la partita finisce (`winner is not None`) o si incontra un evento casuale (`is_chance`).
- Non chiama MAI `resolve_chances` nella copia (per non sbirciare dadi o pescate futuri nel RNG)
  e non legge informazioni nascoste (usa solo `vp`, `action_mask`, `step`, `decider`, `winner`,
  `is_chance`, `clone`, `num_players`).
- Valuta la differenza di punti vittoria `vp(player) - max_other_vp` e, a parità di punteggio,
  sceglie uniformemente a caso tramite `rng`.
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np
import root_rs

Bot = Callable[[root_rs.Game, np.random.Generator], int]

# Ordine di priorità per le mosse semplici di completamento del turno in `greedy_bot`.
# Indici dallo spazio piatto di `engine/root-engine/src/encoding.rs`:
# - Bottoni che producono punti o azioni: RoyalClaim(5), Craft(9), Build(13), Overwork(14),
#   Recruit(12), SpendBird(15), ResolveDecree(2);
# - Pezzi da costruire: Sawmill(71), Workshop(72), Recruiter(73), Roost(74), Keep(75), Wood(76);
# - Pass(0) per scelte facoltative (es. non aggiungere una seconda carta al Decreto);
# - Leader Eyrie: Despot(62), Charismatic(60), Commander(61), Builder(59);
# - Colonne del Decreto: Build(66), Move(64), Recruit(63), Battle(65);
# - Chiusura fase: EndBirdsong(4), EndDaylight(1).
_PRIORITY_ORDER: list[int] = (
    [5, 9, 13, 14, 12, 15, 2]
    + [71, 72, 73, 74, 75, 76]
    + [0]
    + [62, 60, 61, 59]
    + [66, 64, 63, 65]
    + [4, 1, 3, 6, 7, 8, 11, 10]
    + list(range(16, 59))
    + list(range(67, 71))
    + list(range(77, 119))
)

_ACTION_RANK: np.ndarray = np.full(256, 999, dtype=np.int32)
for _rank, _act_idx in enumerate(_PRIORITY_ORDER):
    _ACTION_RANK[_act_idx] = _rank


def random_bot(game: root_rs.Game, rng: np.random.Generator) -> int:
    """Sceglie un'azione legale uniformemente a caso."""
    legal = np.flatnonzero(game.action_mask())
    return int(rng.choice(legal))


def _simple_move(game: root_rs.Game) -> int:
    """Sceglie una mossa semplice deterministica per completare la decisione in corso del giocatore."""
    legal = np.flatnonzero(game.action_mask())
    ranks = _ACTION_RANK[legal]
    return int(legal[int(np.argmin(ranks))])


def _vp_diff(game: root_rs.Game, player: int) -> int:
    """Differenza di punti vittoria tra `player` e il migliore degli avversari (+1000/-1000 se vinta/persa)."""
    winner = game.winner
    if winner is not None:
        return 1000 if winner == player else -1000
    others = max(int(game.vp(p)) for p in range(game.num_players) if p != player)
    return int(game.vp(player)) - others


def _rollout_turn(game: root_rs.Game, player: int, max_steps: int = 40) -> int:
    """Completa le decisioni dello stesso giocatore senza risolvere nodi di caso (`is_chance`)."""
    for _ in range(max_steps):
        if game.winner is not None or game.is_chance or game.decider != player:
            break
        game.step(_simple_move(game))
    return _vp_diff(game, player)


def greedy_bot(game: root_rs.Game, rng: np.random.Generator) -> int:
    """Per ogni azione legale clona lo stato, applica l'azione, completa le decisioni dello stesso
    giocatore con mosse semplici (fermandosi su `is_chance` o passaggio all'avversario) e massimizza
    la differenza di VP. A parità di punteggio sceglie a caso con `rng`."""
    legal = np.flatnonzero(game.action_mask())
    if len(legal) == 1:
        return int(legal[0])

    player = game.decider
    if player is None:
        return int(legal[0])

    best_score = -10_000
    best_actions: list[int] = []

    for a in legal:
        act = int(a)
        copy = game.clone()
        copy.step(act)
        score = _rollout_turn(copy, player)
        if score > best_score:
            best_score = score
            best_actions = [act]
        elif score == best_score:
            best_actions.append(act)

    return int(rng.choice(best_actions))
