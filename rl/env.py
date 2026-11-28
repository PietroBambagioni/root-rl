"""Env PettingZoo (AEC) sul motore Rust `root_rs` (T3.5); sostituisce `prototype/engine.py`.

Ogni passo è una micro-decisione (PLAN.md §3.1): l'agente sceglie un indice nello spazio fisso
delle azioni, la maschera dice quali sono legali. Gli eventi casuali (mescolate, dadi, carte a
caso) li risolve il motore con il suo generatore, quindi una partita dipende solo dal seed e dalle
azioni. Ricompensa solo a fine partita: +1 al vincitore, -1 agli altri.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import root_rs
from gymnasium import spaces
from pettingzoo import AECEnv

DATA = Path(__file__).resolve().parent.parent / "data"


class RootEnv(AECEnv):
    metadata = {"name": "root_v0", "is_parallelizable": False}

    def __init__(self, map_name: str = "fall", factions: tuple[str, ...] = ("marquise", "eyrie"),
                 max_steps: int = 10_000, random_suits: bool = False):
        super().__init__()
        self._map_json = (DATA / "maps" / f"{map_name}.json").read_text()
        self._cards_json = (DATA / "cards" / "base.json").read_text()
        self._factions = list(factions)
        self._random_suits = random_suits  # Law A.1: semi delle radure dai segnalini mescolati
        self.max_steps = max_steps
        self.possible_agents = [f"player_{i}" for i in range(len(factions))]
        self.game = self._new_game(0)
        n, g = self.game.action_space_size, self.game.global_features
        shape = (root_rs.Game.MAX_NODES, root_rs.Game.CLEARING_FEATURES)
        space = spaces.Dict({
            "clearings": spaces.Box(0.0, np.inf, shape=shape, dtype=np.float32),
            "global": spaces.Box(0.0, np.inf, shape=(g,), dtype=np.float32),
            "adjacency": spaces.Box(0.0, 1.0, shape=self.game.adjacency().shape, dtype=np.float32),
            "action_mask": spaces.Box(0, 1, shape=(n,), dtype=np.int8),
        })
        self.observation_spaces = {a: space for a in self.possible_agents}
        self.action_spaces = {a: spaces.Discrete(n) for a in self.possible_agents}

    def _new_game(self, seed: int) -> root_rs.Game:
        game = root_rs.Game(self._map_json, self._cards_json, self._factions, seed, self._random_suits)
        game.resolve_chances()
        return game

    def observation_space(self, agent: str) -> spaces.Space:
        return self.observation_spaces[agent]

    def action_space(self, agent: str) -> spaces.Space:
        return self.action_spaces[agent]

    def reset(self, seed: int | None = None, options: dict | None = None) -> None:
        if seed is None:
            seed = int(np.random.SeedSequence().generate_state(1, dtype=np.uint64)[0])
        self.game = self._new_game(seed)
        self.agents = list(self.possible_agents)
        self.rewards = {a: 0.0 for a in self.agents}
        self._cumulative_rewards = {a: 0.0 for a in self.agents}
        self.terminations = {a: False for a in self.agents}
        self.truncations = {a: False for a in self.agents}
        self.infos = {a: {} for a in self.agents}
        self.steps = 0
        self.agent_selection = self.agents[self.game.decider]

    def observe(self, agent: str) -> dict[str, np.ndarray]:
        seat = self.possible_agents.index(agent)
        clearings, global_ = self.game.observe(seat)
        if agent == self.agent_selection and self.game.decider == seat:
            mask = self.game.action_mask().view(np.int8)
        else:
            mask = np.zeros(self.game.action_space_size, dtype=np.int8)
        # Law M.4.3: i sentieri aperti sulla Montagna cambiano l'adiacenza durante la partita
        adjacency = self.game.adjacency()
        return {"clearings": clearings, "global": global_, "adjacency": adjacency, "action_mask": mask}

    def step(self, action: int | None) -> None:
        agent = self.agent_selection
        if self.terminations[agent] or self.truncations[agent]:
            self._was_dead_step(action)
            return
        self._cumulative_rewards[agent] = 0.0
        self.game.step(int(action))
        self.game.resolve_chances()
        self.steps += 1
        winner = self.game.winner
        if winner is not None:
            for i, a in enumerate(self.agents):
                self.rewards[a] = 1.0 if i == winner else -1.0
                self.terminations[a] = True
        elif self.steps >= self.max_steps:
            self.truncations = {a: True for a in self.agents}
        else:
            self.agent_selection = self.agents[self.game.decider]
        self._accumulate_rewards()
