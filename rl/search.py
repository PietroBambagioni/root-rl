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


def search_action(game: Any, logits: np.ndarray, cfg: SearchConfig, seed: int) -> int:
    """Fra le `top_k` azioni legali con i logit più alti, quella con la quota di vittoria media
    più alta nei rollout, se supera quella della mossa preferita dalla rete di più di `margin`;
    altrimenti (e a parità) la mossa della rete. Con una sola candidata niente rollout."""
    legal = np.flatnonzero(np.asarray(game.action_mask(), dtype=bool))
    order = legal[np.argsort(-logits[legal], kind="stable")][: cfg.top_k]
    if len(order) == 1:
        return int(order[0])
    if cfg.viewer_level is not None and cfg.viewer_level != cfg.level:
        values = game.rollout_values(
            [int(i) for i in order], cfg.rollouts, cfg.level, seed, cfg.threads, 5000, cfg.viewer_level
        )
    else:
        values = game.rollout_values([int(i) for i in order], cfg.rollouts, cfg.level, seed, cfg.threads)
    best = int(np.argmax(values))
    return int(order[best] if values[best] - values[0] > cfg.margin else order[0])


CACHE_SIZE = 4096


def state_key(seat: int, obs: tuple[np.ndarray, np.ndarray], mask: np.ndarray) -> bytes:
    """Impronta di quello che vede `seat` (osservazione Markoviana di T3.7 più maschera)."""
    nodes, glob = obs
    h = hashlib.blake2b(digest_size=16)
    for part in (np.int64(seat), nodes, glob, mask):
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
    model, _ = load(checkpoint_path)
    model.eval()
    cache: dict[bytes, int] = {}

    @torch.no_grad()
    def act(game: Any) -> int:
        seat = game.decider
        assert seat is not None
        obs, mask = game.observe(seat), game.action_mask()
        key = state_key(seat, obs, mask)
        if key not in cache:
            logits, _ = model(*tensors([obs], [mask]))
            seed = cfg.seed ^ int.from_bytes(key[:8], "little")
            if len(cache) >= CACHE_SIZE:
                cache.clear()
            cache[key] = search_action(game, logits[0].numpy(), cfg, seed)
        return cache[key]

    return act
