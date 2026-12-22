"""Disposizione di osservazioni e azioni per nome (T3.9).

La codifica del motore (`engine/root-engine/src/encoding.rs`) cresce con le fazioni: colonne nuove
nelle radure e nel vettore globale, azioni nuove. Ogni voce ha un nome che non cambia significato,
quindi una rete salvata con un motore più vecchio si adatta mettendo ogni peso sulla voce con lo
stesso nome. Le voci nuove partono con peso zero: nelle partite che la rete conosceva già non si
accendono mai, e la rete gioca come prima. Lo stesso vale per i campioni di Behavioral Cloning.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import root_rs
import torch

from rl.env import DATA

Layout = dict[str, list[str]]  # "clearings", "global" e "actions": un nome per voce

# Motore prima delle fazioni di espansione (commit 5c1a568): i checkpoint e gli shard salvati fino ad
# allora non portano con sé la loro disposizione.
BASE_LAYOUT_PATH = Path(__file__).with_name("base_layout.json")

# strati che toccano la codifica: chiave dei pesi, asse delle voci, parte della disposizione
_LAYERS = (
    (re.compile(r"(^|\.)embed(\.0)?\.weight$"), 1, "clearings"),
    (re.compile(r"(^|\.)glob\.0\.weight$"), 1, "global"),
    (re.compile(r"(^|\.)logits(\.\d+)?\.(weight|bias)$"), 0, "actions"),
)


@lru_cache(maxsize=1)
def current_layout() -> Layout:
    """Disposizione del motore installato."""
    game = root_rs.Game((DATA / "maps" / "fall.json").read_text(), (DATA / "cards" / "base.json").read_text(),
                        ["marquise", "eyrie"], 0)
    return {
        "clearings": list(root_rs.Game.CLEARING_FEATURE_NAMES),
        "global": list(game.global_feature_names),
        "actions": list(game.action_names),
    }


@lru_cache(maxsize=1)
def base_layout() -> Layout:
    return json.loads(BASE_LAYOUT_PATH.read_text())


def _positions(old: list[str], new: list[str]) -> list[int]:
    """Posizione in `new` di ogni voce di `old`."""
    where = {name: i for i, name in enumerate(new)}
    missing = [name for name in old if name not in where]
    if missing:
        raise ValueError(f"voci della codifica sparite dal motore: {missing[:5]} ({len(missing)} in tutto)")
    return [where[name] for name in old]


def adapt_state(state: dict[str, torch.Tensor], layout: Layout | None) -> dict[str, torch.Tensor]:
    """Pesi per il motore installato, da una rete salvata con la disposizione `layout`. Senza
    `layout` (checkpoint vecchi) vale quella di base, se le dimensioni sono le sue."""
    current = current_layout()
    out = dict(state)
    for key, weight in state.items():
        for pattern, axis, part in _LAYERS:
            if not pattern.search(key):
                continue
            new = current[part]
            if layout is None and weight.shape[axis] == len(new):
                continue
            old = (layout or base_layout())[part]
            if weight.shape[axis] != len(old) or old == new:
                continue  # misure di un motore ancora più vecchio: se ne accorge `load_state_dict`
            shape = list(weight.shape)
            shape[axis] = len(new)
            index = torch.tensor(_positions(old, new))
            out[key] = weight.new_zeros(shape).index_copy_(axis, index, weight)
    return out


def adapt_columns(values: np.ndarray, part: str, layout: Layout | None) -> np.ndarray:
    """Campioni salvati con la disposizione `layout` (ultima dimensione = voci), per il motore
    installato; le voci nuove sono a zero. Senza `layout`, come in `adapt_state`."""
    new = current_layout()[part]
    if layout is None and values.shape[-1] == len(new):
        return values
    old = (layout or base_layout())[part]
    if old == new:
        return values
    out = np.zeros((*values.shape[:-1], len(new)), dtype=values.dtype)
    out[..., _positions(old, new)] = values
    return out
