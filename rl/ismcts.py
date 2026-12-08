"""Ricerca ad albero sulle nostre decisioni del turno (PLAN T4.5, opzione C): IS-MCTS a singolo
osservatore con PUCT sopra la rete, alla AlphaZero.

Ogni simulazione gioca in uno dei mondi campionati alla radice da quello che sappiamo
(`Game.determinize`, Law 1.2.1) e scende con PUCT nell'albero delle nostre decisioni del turno,
indicizzato dalla sola sequenza delle nostre azioni (open-loop: dadi e pescate sono quelli del
mondo, e in ogni mondo si sceglie solo fra le azioni legali lì). Un nodo nuovo prende dalla rete i
prior e, come valore dei figli mai visitati, la quota di vittoria `win_share(V + Φ)`. Ogni foglia
non terminale si valuta come nell'opzione B: si gioca fino alla nostra prima decisione del turno
successivo (la rete nel nostro seggio, gli avversari `TuberAi` o la rete) e lì vale la rete. Il
solo V a metà turno non basta: dà ragione al prior e l'albero non cambia mai la mossa della rete.
Le simulazioni vanno a lotti con perdita virtuale; la mossa è il figlio della radice più visitato."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from rl.search import CACHE_SIZE, NetEvaluator, drive, state_key

VIRTUAL_LOSS = 1.0  # visite fittizie a valore 0 sui cammini di un lotto ancora da valutare
# Quota uniforme nei prior dei figli (la frazione del rumore alla radice di AlphaZero, ma fissa): la
# rete è quasi deterministica (prior mediano della sua mossa 1,00 su stati reali) e senza questa
# quota PUCT non prova mai le alternative.
PRIOR_MIX = 0.25
MASK64 = (1 << 64) - 1


@dataclass(frozen=True)
class MctsConfig:
    simulations: int = 256
    batch: int = 32  # simulazioni valutate insieme (una forward e un `RolloutBatch` per lotto)
    c_puct: float = 1.0  # valori in [0, 1]
    worlds: int = 32  # mondi campionati alla radice, usati a turno dalle simulazioni
    max_children: int = 8  # figli di un nodo: le azioni legali più probabili per la rete
    level: str = "hard"  # `TuberAi` degli avversari nei rollout di fine turno
    opponent_policy: str = "tuber"  # "net": gli avversari dei rollout li gioca la rete
    threads: int = 2
    seed: int = 0

    def __post_init__(self) -> None:
        if min(self.simulations, self.batch, self.worlds, self.max_children) < 1 or self.c_puct <= 0.0:
            raise ValueError(f"servono simulations, batch, worlds, max_children >= 1 e c_puct > 0: {self}")
        if self.opponent_policy not in ("tuber", "net"):
            raise ValueError(f"opponent_policy sconosciuta: {self.opponent_policy!r} (attese: 'tuber', 'net')")


class Node:
    """Una nostra decisione del turno: le azioni più probabili per la rete nel primo mondo che la
    raggiunge, con prior rinormalizzati, visite e somma dei valori di ogni figlio."""

    __slots__ = ("actions", "prior", "value", "n", "w", "children")

    def __init__(self, actions: np.ndarray, prior: np.ndarray, value: float) -> None:
        self.actions = actions
        self.prior = prior
        self.value = value  # stima della rete nel nodo: Q dei figli mai visitati
        self.n = np.zeros(len(actions))
        self.w = np.zeros(len(actions))
        self.children: dict[int, Node] = {}

    def select(self, mask: np.ndarray, c_puct: float) -> int:
        """Indice in `actions` del figlio PUCT fra quelli legali in questo mondo, -1 se nessuno."""
        legal = np.asarray(mask, dtype=bool)[self.actions]
        if not legal.any():
            return -1
        q = np.where(self.n > 0, self.w / np.maximum(self.n, 1e-9), self.value)
        u = q + c_puct * self.prior * np.sqrt(self.n.sum() + 1.0) / (1.0 + self.n)
        return int(np.argmax(np.where(legal, u, -np.inf)))


def expand(logits: np.ndarray, mask: np.ndarray, value: float, max_children: int) -> Node:
    legal = np.flatnonzero(np.asarray(mask, dtype=bool))
    order = legal[np.argsort(-logits[legal], kind="stable")][:max_children]
    z = logits[order] - logits[order].max()
    p = np.exp(z)
    return Node(order, (1.0 - PRIOR_MIX) * p / p.sum() + PRIOR_MIX / len(order), value)


def turn_index(game: Any) -> int:
    return (game.turn - 1) * game.num_players + game.current_player


def _descend(g: Any, root: Node, me: int, root_turn: int, c_puct: float) -> tuple[list, Any, str, Any]:
    """Una discesa nel mondo `g` (modificato sul posto): cammino `(nodo, figlio)` con perdita
    virtuale, stato finale e tipo di foglia ("expand" con il genitore da completare, "evaluate"
    se nessun figlio è legale in questo mondo, "rollout" a fine turno, "terminal")."""
    node, path = root, []
    while True:
        k = node.select(g.action_mask(), c_puct)
        if k < 0:
            return path, g, "evaluate", None
        node.n[k] += VIRTUAL_LOSS
        path.append((node, k))
        a = int(node.actions[k])
        g.step(a)
        g.resolve_chances()
        if g.winners:
            return path, g, "terminal", None
        if g.decider != me or turn_index(g) != root_turn:
            return path, g, "rollout", None
        child = node.children.get(a)
        if child is None:
            return path, g, "expand", (node, a)
        node = child


def rollout_shares(root_game: Any, games: list[Any], net: NetEvaluator, cfg: MctsConfig, seed: int) -> np.ndarray:
    """Quota di vittoria dagli stati di fine turno: si gioca fino alla nostra prima decisione del
    turno successivo (`RolloutBatch.from_games`, profondità 1) e lì vale la rete."""
    import root_rs

    batch = root_rs.RolloutBatch.from_games(root_game, games, cfg.level, seed, cfg.threads, 5000, None, 1,
                                            cfg.opponent_policy == "net")
    drive(batch, net)
    out = np.array([np.nan if row[0] is None else row[0] for row in batch.values()], dtype=np.float64)
    leaves = batch.leaves()
    if leaves:
        out[leaves] = net.win_shares([batch.game(s) for s in leaves], batch.viewer)
    assert not np.isnan(out).any(), "rollout senza valore"
    return out


def ismcts_search(game: Any, net: NetEvaluator, cfg: MctsConfig, seed: int) -> tuple[int, Node, dict[str, int]]:
    """Mossa scelta, radice dell'albero e quante simulazioni sono finite in ogni tipo di foglia."""
    me = game.decider
    assert me is not None
    stats = dict.fromkeys(("expand", "evaluate", "rollout", "terminal"), 0)
    logits, shares = net.evaluate([game], me)
    root = expand(logits[0], game.action_mask(), float(shares[0]), cfg.max_children)
    if len(root.actions) == 1:
        return int(root.actions[0]), root, stats
    root_turn = turn_index(game)
    worlds = [game.determinize(me, (seed + (i + 1) * 0x9E3779B97F4A7C15) & MASK64) for i in range(cfg.worlds)]
    done, rnd = 0, 0
    while done < cfg.simulations:
        sims = [_descend(worlds[(done + j) % cfg.worlds].clone(), root, me, root_turn, cfg.c_puct)
                for j in range(min(cfg.batch, cfg.simulations - done))]
        values = np.zeros(len(sims))
        grow = [i for i, s in enumerate(sims) if s[2] == "expand"]
        if grow:
            leaf_logits, leaf_shares = net.evaluate([sims[i][1] for i in grow], me)
            for j, i in enumerate(grow):  # due simulazioni del lotto possono arrivare allo stesso nodo
                _, g, _, (node, a) = sims[i]
                node.children.setdefault(a, expand(leaf_logits[j], g.action_mask(), float(leaf_shares[j]),
                                                   cfg.max_children))
        for i, (_, g, kind, _) in enumerate(sims):
            if kind == "terminal":
                winners = list(g.winners)
                values[i] = 1.0 / len(winners) if me in winners else 0.0
        roll = [i for i, s in enumerate(sims) if s[2] != "terminal"]
        if roll:
            values[roll] = rollout_shares(game, [sims[i][1] for i in roll], net, cfg,
                                          (seed + (rnd + 1) * 0xBF58476D1CE4E5B9) & MASK64)
        for (path, _, kind, _), v in zip(sims, values):
            stats[kind] += 1
            for node, k in path:
                node.n[k] += 1.0 - VIRTUAL_LOSS
                node.w[k] += v
        done += len(sims)
        rnd += 1
    return int(root.actions[int(np.argmax(root.n))]), root, stats


def make_mcts_policy_fn(checkpoint_path: Path, cfg: MctsConfig, threads: int = 1) -> Callable[[Any], int]:
    """Come `rl.search.make_search_policy_fn`, con l'albero al posto della ricerca 1-ply: seed dei
    mondi dallo stato e cache per stato, quindi lo stesso stato dà sempre la stessa mossa."""
    import torch

    from rl.ppo import load

    if threads > 0:
        torch.set_num_threads(threads)
    model, train_cfg = load(checkpoint_path)
    model.eval()
    net = NetEvaluator(model, train_cfg.shaping)
    cache: dict[bytes, int] = {}

    def act(game: Any) -> int:
        seat = game.decider
        assert seat is not None
        key = state_key(seat, game.observe(seat), game.action_mask())
        if key not in cache:
            if len(cache) >= CACHE_SIZE:
                cache.clear()
            cache[key] = ismcts_search(game, net, cfg, (cfg.seed ^ int.from_bytes(key[:8], "little")) & MASK64)[0]
        return cache[key]

    return act
