"""Misura di una rete ai tavoli misti (tools/training/mixed_tables.py, T4.11)."""
from __future__ import annotations

import numpy as np
import torch

from rl.ppo import Config, SelfPlay, checkpoint, make_model
from tools.training.mixed_tables import paired, play_block


def test_a_block_is_reproducible_and_counts_every_game(tmp_path) -> None:
    cfg = Config(hidden=16)
    game = SelfPlay(Config(envs=1, steps=1)).games[0]
    for name in ("a", "b"):
        torch.save(checkpoint(make_model(game, cfg), cfg, 1), tmp_path / f"{name}.pt")
    a, b = str(tmp_path / "a.pt"), str(tmp_path / "b.pt")
    first = play_block(a, b, "lizard", "winter", 5, games=2)
    assert len(first) == 2 and all(x in (0.0, 0.2, 0.25, 1.0) for x in first)
    assert play_block(a, b, "lizard", "winter", 5, games=2) == first


def test_paired_difference() -> None:
    a, b = np.array([1.0, 1.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0, 0.0])
    diff, ci = paired(a, b)
    assert diff == 0.5 and np.isclose(ci, 1.96 * np.std([0, 1, 0, 1], ddof=1) / 2)
