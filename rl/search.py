"""Ricerca al tavolo (PLAN T4.5, opzione A): la rete propone le mosse più probabili, i rollout
determinizzati di `tuber-canis` (Rust, `Game.rollout_values`) scelgono fra quelle.

I rollout partono da mondi compatibili con quello che sa chi decide (`GameState::determinize`),
quindi la ricerca non usa le mani avversarie né l'ordine del mazzo anche quando lo stato li
contiene (lo specchio del ponte li riceve dal gioco)."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np


@dataclass(frozen=True)
class SearchConfig:
    rollouts: int = 32
    top_k: int = 4
    level: str = "hard"
    viewer_level: str | None = None
    threads: int = 2
    seed: int = 0
    # scarto minimo di quota di vittoria perché i rollout cambino la mossa preferita dalla rete:
    # con 32 rollout scarti più piccoli sono soprattutto rumore (contro 3 TuberAi Hard, 400
    # partite: 66,2% senza soglia, 78,1% con 0,1, 60,8% la rete da sola)
    margin: float = 0.1
    # se > 0, usa `rollout_matrix` e richiede anche un t-score appaiato sui numeri casuali comuni
    # (CRN) >= `crn_z`, filtrando oscillazioni rumorose a parità di media
    crn_z: float = 0.0
    # chi gioca il nostro seggio nei rollout (T4.5): "tuber" = `TuberAi` a `viewer_level` (la
    # ricerca 1-ply di T4.9); "net" = la rete (azione più probabile), avversari sempre `TuberAi`
    viewer_policy: str = "tuber"
    # solo con "net": 0 = rollout fino alla fine (opzione A); d > 0 = foglia alla nostra prima
    # decisione dal d-esimo turno successivo, valutata con la testa di valore (opzione B)
    depth: int = 0
    # solo con depth > 0: peso del valore della rete nella foglia, il resto è un rollout `TuberAi`
    # dalla foglia fino alla fine (λ·V + (1−λ)·rollout)
    lam: float = 1.0
    # solo con "net": chi gioca gli avversari nei rollout, "tuber" = `TuberAi` a `level`, "net" = la
    # rete (azione più probabile) come modello degli avversari
    opponent_policy: str = "tuber"
    # solo con "net", se > 0: mondi a stadi (D11 in docs/decisioni.md). Le candidate giocano un
    # quarto dei mondi, poi metà, poi tutti; dopo ogni stadio esce l'alternativa la cui media dello
    # scarto appaiato con la mossa della rete, più `prune_z` errori standard, non supera `margin`
    prune_z: float = 0.0

    def __post_init__(self) -> None:
        if self.viewer_policy not in ("tuber", "net"):
            raise ValueError(f"viewer_policy sconosciuta: {self.viewer_policy!r} (attese: 'tuber', 'net')")
        if self.opponent_policy not in ("tuber", "net"):
            raise ValueError(f"opponent_policy sconosciuta: {self.opponent_policy!r} (attese: 'tuber', 'net')")
        if self.depth < 0 or not 0.0 <= self.lam <= 1.0 or self.prune_z < 0.0:
            raise ValueError("servono depth >= 0, 0 <= lam <= 1 e prune_z >= 0 "
                             f"(depth={self.depth}, lam={self.lam}, prune_z={self.prune_z})")
        if self.viewer_policy == "tuber" and (self.depth or self.lam != 1.0 or self.opponent_policy != "tuber"
                                              or self.prune_z):
            raise ValueError("depth, lam, opponent_policy e prune_z valgono solo con viewer_policy='net'")
        if self.opponent_policy == "net" and self.lam != 1.0:
            # il rollout della miscela lo giocano le `TuberAi` in tutti i seggi
            raise ValueError("con opponent_policy='net' la foglia è solo il valore della rete (lam=1)")


def _choose(order: np.ndarray, mat: np.ndarray, cfg: SearchConfig) -> int:
    """Dalla matrice mondi × candidate (colonna 0 = mossa della rete): la candidata con la quota
    media più alta se supera la mossa della rete di più di `margin` e, con `crn_z > 0`, con
    t-score appaiato sui CRN >= `crn_z`; altrimenti la mossa della rete."""
    best = int(np.argmax(mat.mean(axis=0)))
    if best == 0:
        return int(order[0])
    diffs = mat[:, best] - mat[:, 0]
    mean_diff = float(diffs.mean())
    if mean_diff <= cfg.margin:
        return int(order[0])
    if cfg.crn_z > 0.0 and len(diffs) > 1:
        std = float(diffs.std(ddof=1))
        se = std / np.sqrt(len(diffs))
        z = mean_diff / se if se > 1e-12 else float("inf")
        if z < cfg.crn_z:
            return int(order[0])
    return int(order[best])


def win_share(value_plus_phi: np.ndarray, players: int) -> np.ndarray:
    """Quota di vittoria stimata dalla testa di valore. In training il ritorno è +1 al vincitore e
    −1/(N−1) agli sconfitti (`rl.ppo.outcome`) e con lo shaping la rete stima `E[G] − Φ(s)`:
    `E[G] = p − (1 − p)/(N−1)` dà `p = ((N−1)·E[G] + 1)/N` (approssimata in Coalizione)."""
    return np.clip(((players - 1) * value_plus_phi + 1.0) / players, 0.0, 1.0)


class NetEvaluator:
    """La rete dentro i rollout (T4.5): l'azione più probabile per il nostro seggio e la quota di
    vittoria nelle foglie (`win_share` di valore + potenziale dello shaping del training)."""

    def __init__(self, model: Any, shaping: float) -> None:
        self.model = model
        self.shaping = shaping

    def _forward(self, games: list[Any], seat: int) -> tuple[Any, Any]:
        import torch

        from rl.ppo import tensors

        with torch.no_grad():
            return self.model(*tensors([g.observe(seat) for g in games], [g.action_mask() for g in games],
                                       [g.adjacency() for g in games]))

    def actions(self, games: list[Any], seat: int) -> list[int]:
        logits, _ = self._forward(games, seat)
        return [int(a) for a in logits.argmax(-1)]

    def win_shares(self, games: list[Any], seat: int) -> np.ndarray:
        from rl.ppo import potential

        _, value = self._forward(games, seat)
        phi = np.array([potential(g, seat, self.shaping) for g in games])
        return win_share(value.numpy().astype(np.float64) + phi, games[0].num_players)


def net_rollout_matrix(game: Any, cands: list[int], cfg: SearchConfig, seed: int, net: NetEvaluator,
                       first_world: int = 0, rollouts: int | None = None) -> np.ndarray:
    """Matrice mondi × candidate con la rete nel nostro seggio (`Game.rollout_batch`), e negli
    altri con `opponent_policy="net"`: fino alla fine con `depth=0`, altrimenti fino alle foglie
    valutate con `λ·V + (1−λ)·rollout`. Con `first_world` e `rollouts` le sole righe
    `first_world..first_world + rollouts` della matrice con tutti i mondi (mondi a stadi)."""
    batch = game.rollout_batch(cands, cfg.rollouts if rollouts is None else rollouts, cfg.level, seed, cfg.threads,
                               5000, cfg.viewer_level, cfg.depth or None, cfg.opponent_policy == "net", first_world)
    seat = batch.viewer
    while True:
        batch.advance()
        waiting = batch.waiting()
        if not waiting:
            break
        games = [batch.game(s) for s in waiting]
        deciders = [g.decider for g in games]
        actions = [0] * len(waiting)
        for p in sorted(set(deciders)):  # una forward per seggio: ognuno osserva dal suo punto di vista
            idx = [k for k, d in enumerate(deciders) if d == p]
            for k, a in zip(idx, net.actions([games[k] for k in idx], p)):
                actions[k] = a
        batch.apply(waiting, actions)
    leaves = batch.leaves()
    shares = net.win_shares([batch.game(s) for s in leaves], seat) if leaves else np.zeros(0)
    if leaves and cfg.lam < 1.0:
        batch.playout_leaves()
    mat = np.array([[np.nan if v is None else v for v in row] for row in batch.values()], dtype=np.float64)
    for s, p in zip(leaves, shares):
        r, c = divmod(s, len(cands))
        mat[r, c] = p if cfg.lam == 1.0 else cfg.lam * p + (1.0 - cfg.lam) * mat[r, c]
    assert not np.isnan(mat).any(), "slot del batch senza valore"
    return mat


def staged_matrix(game: Any, order: np.ndarray, cfg: SearchConfig, seed: int, net: NetEvaluator) -> np.ndarray:
    """Mondi a stadi (`prune_z`, D11 in docs/decisioni.md): la matrice di `net_rollout_matrix`, con nan nei
    mondi che una candidata non ha giocato perché è uscita prima. Se escono tutte ci si ferma lì."""
    mat = np.full((cfg.rollouts, len(order)), np.nan)
    active = list(range(1, len(order)))
    done = 0
    for stop in sorted({max(1, cfg.rollouts // 4), max(1, cfg.rollouts // 2), cfg.rollouts}):
        cols = [0, *active]
        mat[done:stop, cols] = net_rollout_matrix(game, [int(order[c]) for c in cols], cfg, seed, net,
                                                  first_world=done, rollouts=stop - done)
        done = stop
        if stop > 1:  # con un mondo solo non c'è errore standard
            d = mat[:stop, active] - mat[:stop, :1]
            bound = d.mean(axis=0) + cfg.prune_z * d.std(axis=0, ddof=1) / np.sqrt(stop)
            active = [j for j, b in zip(active, bound) if b > cfg.margin]
        if not active:
            break
    return mat


def staged_choice(order: np.ndarray, mat: np.ndarray, cfg: SearchConfig) -> int:
    """La mossa scelta da `staged_matrix`: fra quelle che hanno giocato tutti i mondi sceglie `_choose`."""
    full = ~np.isnan(mat).any(axis=0)
    if not full[0]:
        return int(order[0])
    return _choose(order[full], mat[:, full], cfg)


def search_action(game: Any, logits: np.ndarray, cfg: SearchConfig, seed: int,
                  net: NetEvaluator | None = None) -> int:
    """Fra le `top_k` azioni legali con i logit più alti, quella con la quota di vittoria media
    più alta nei rollout, se supera quella della mossa preferita dalla rete di più di `margin`
    (e, se `crn_z > 0`, con t-score appaiato sui CRN >= `crn_z`); altrimenti la mossa della rete.
    Con `viewer_policy="net"` il nostro seggio nei rollout lo gioca `net`."""
    if cfg.viewer_policy == "net" and net is None:
        raise ValueError("viewer_policy='net' richiede la rete (NetEvaluator)")
    legal = np.flatnonzero(np.asarray(game.action_mask(), dtype=bool))
    order = legal[np.argsort(-logits[legal], kind="stable")][: cfg.top_k]
    if len(order) == 1:
        return int(order[0])
    cands = [int(i) for i in order]
    if net is not None and cfg.viewer_policy == "net":
        if cfg.prune_z > 0.0:
            return staged_choice(order, staged_matrix(game, order, cfg, seed, net), cfg)
        return _choose(order, net_rollout_matrix(game, cands, cfg, seed, net), cfg)
    if cfg.crn_z > 0.0 and hasattr(game, "rollout_matrix"):
        mat = np.asarray(
            game.rollout_matrix(cands, cfg.rollouts, cfg.level, seed, cfg.threads, 5000, cfg.viewer_level),
            dtype=np.float64,
        )
        return _choose(order, mat, cfg)
    if cfg.viewer_level is not None and cfg.viewer_level != cfg.level:
        values = game.rollout_values(cands, cfg.rollouts, cfg.level, seed, cfg.threads, 5000, cfg.viewer_level)
    else:
        values = game.rollout_values(cands, cfg.rollouts, cfg.level, seed, cfg.threads)
    best = int(np.argmax(values))
    return int(order[best] if values[best] - values[0] > cfg.margin else order[0])


CACHE_SIZE = 4096


def state_key(seat: int, obs: tuple[np.ndarray, np.ndarray], mask: np.ndarray, adjacency: np.ndarray) -> bytes:
    """Impronta di quello che vede `seat` (osservazione Markoviana di T3.7, maschera e adiacenza:
    l'osservazione conta i sentieri chiusi per radura ma non dice quali)."""
    nodes, glob = obs
    h = hashlib.blake2b(digest_size=16)
    for part in (np.int64(seat), nodes, glob, mask, adjacency):
        h.update(np.ascontiguousarray(part).tobytes())
    return h.digest()


def make_search_policy_fn(checkpoint_path: Path, cfg: SearchConfig, threads: int = 1) -> Callable[[Any], int]:
    """Come `rl.oracle_bridge.make_ppo_policy_fn`, con la ricerca sopra la rete. Il seed dei
    rollout viene dallo stato, quindi lo stesso stato dà sempre la stessa mossa: il ponte rifà il
    piano dallo stesso stato finché lo specchio non avanza e tiene il piano residuo. La cache
    evita di ripetere quei rollout."""
    import torch

    from rl.ppo import load, tensors

    if threads > 0:
        torch.set_num_threads(threads)
    model, train_cfg = load(checkpoint_path)
    model.eval()
    net = NetEvaluator(model, train_cfg.shaping) if cfg.viewer_policy == "net" else None
    cache: dict[bytes, int] = {}

    @torch.no_grad()
    def act(game: Any) -> int:
        seat = game.decider
        assert seat is not None
        obs, mask, adjacency = game.observe(seat), game.action_mask(), game.adjacency()
        key = state_key(seat, obs, mask, adjacency)
        if key not in cache:
            logits, _ = model(*tensors([obs], [mask], [adjacency]))
            seed = cfg.seed ^ int.from_bytes(key[:8], "little")
            if len(cache) >= CACHE_SIZE:
                cache.clear()
            cache[key] = search_action(game, logits[0].numpy(), cfg, seed, net)
        return cache[key]

    return act
