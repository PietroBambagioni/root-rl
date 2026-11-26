from __future__ import annotations
from collections import deque
from enum import IntEnum
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from pettingzoo import AECEnv


# ==============================================================================
# COSTANTI E MAPPA AUTUNNALE DI ROOT
# ==============================================================================

class Suit(IntEnum):
    FOX = 0
    RABBIT = 1
    MOUSE = 2
    BIRD = 3


class Phase(IntEnum):
    CAT_DAYLIGHT = 0
    EYRIE_DECREE = 1
    EYRIE_DAYLIGHT = 2


class DecreeCol(IntEnum):
    RECRUIT = 0
    MOVE = 1
    BATTLE = 2
    BUILD = 3


class EyrieLeader(IntEnum):
    BUILDER = 0      # Visir: Recruit, Move
    CHARISMATIC = 1  # Visir: Recruit, Battle (+1 recluta per azione)
    COMMANDER = 2    # Visir: Move, Battle (+1 colpo in attacco)
    DESPOT = 3       # Visir: Move, Build (+1 VP se distrugge edifici/segnalini)


LEADER_VIZIERS = {
    EyrieLeader.BUILDER: (DecreeCol.RECRUIT, DecreeCol.MOVE),
    EyrieLeader.CHARISMATIC: (DecreeCol.RECRUIT, DecreeCol.BATTLE),
    EyrieLeader.COMMANDER: (DecreeCol.MOVE, DecreeCol.BATTLE),
    EyrieLeader.DESPOT: (DecreeCol.MOVE, DecreeCol.BUILD),
}

# 12 radure della mappa Autunnale: (seme, slot_edifici)
AUTUMN_CLEARINGS = [
    (Suit.FOX, 1),     # 0 - Angolo Alto-Sx (Keep iniziale Gatti)
    (Suit.RABBIT, 2),  # 1
    (Suit.MOUSE, 2),   # 2 - Angolo Alto-Dx
    (Suit.MOUSE, 2),   # 3
    (Suit.RABBIT, 2),  # 4
    (Suit.FOX, 2),     # 5
    (Suit.MOUSE, 2),   # 6
    (Suit.FOX, 1),     # 7
    (Suit.RABBIT, 1),  # 8 - Angolo Basso-Sx
    (Suit.FOX, 2),     # 9
    (Suit.MOUSE, 2),   # 10
    (Suit.RABBIT, 1),  # 11 - Angolo Basso-Dx (Nido iniziale Aquile)
]

# 20 archi non orientati -> 40 archi orientati
AUTUMN_EDGES_UNDIRECTED = [
    (0, 1), (0, 3), (0, 4),
    (1, 2), (1, 5),
    (2, 6), (2, 7),
    (3, 4), (3, 8),
    (4, 5), (4, 9), (4, 10),
    (5, 6), (5, 10),
    (6, 7), (6, 11),
    (7, 11),
    (8, 9),
    (9, 10),
    (10, 11),
]

DIRECTED_EDGES: list[tuple[int, int]] = []
ADJACENCY: list[list[int]] = [[] for _ in range(12)]
for u, v in AUTUMN_EDGES_UNDIRECTED:
    DIRECTED_EDGES.append((u, v))
    DIRECTED_EDGES.append((v, u))
    ADJACENCY[u].append(v)
    ADJACENCY[v].append(u)

NUM_CLEARINGS = 12
NUM_DIR_EDGES = len(DIRECTED_EDGES)  # 40

# Tracciati edifici Marchesato (costo in legna, VP ottenuti)
CAT_BUILD_COSTS = [0, 1, 2, 3, 3, 4]
CAT_BUILD_VPS = [
    [0, 1, 2, 3, 4, 5],  # 0: Segheria (Sawmill)
    [0, 2, 2, 3, 4, 5],  # 1: Officina (Workshop)
    [0, 1, 2, 3, 3, 4],  # 2: Reclutatore (Recruiter)
]
EYRIE_ROOST_VP = [0, 0, 1, 2, 3, 4, 4, 5]  # indicizzato per numero di Nidi su mappa

# ==============================================================================
# MAPPATURA SPAZIO AZIONI DISCRETO (Totale: 209 azioni)
# ==============================================================================
ACT_PASS = 0
ACT_MOVE_START = 1                               # 40 archi * 3 modalità (1, metà, tutti) = 120
ACT_BATTLE_START = ACT_MOVE_START + NUM_DIR_EDGES * 3  # 121..132 (12 radure)
ACT_BUILD_START = ACT_BATTLE_START + 12          # 133..168 (12 radure * 3 tipi)
ACT_RECRUIT_START = ACT_BUILD_START + 36         # 169..180 (12 radure; Gatti usa radura 0 come globale)
ACT_OVERWORK_START = ACT_RECRUIT_START + 12      # 181..192 (12 radure)
ACT_DECREE_START = ACT_OVERWORK_START + 12       # 193..208 (4 semi * 4 colonne)
TOTAL_ACTIONS = ACT_DECREE_START + 16            # 209


class RootEnv(AECEnv):
    """Ambiente PettingZoo AEC per Root (Marchesato dei Gatti vs Dinastia delle Aquile)."""

    metadata = {"name": "root_rl_v1", "render_modes": ["ansi"]}

    def __init__(
        self,
        max_turns: int = 80,
        reward_shaping: bool = True,
        render_mode: str | None = None,
    ):
        super().__init__()
        self.possible_agents = ["cats", "eyrie"]
        self.max_turns = max_turns
        self.reward_shaping = reward_shaping
        self.render_mode = render_mode

        self._obs_dim = self._compute_obs_dim()
        self._action_spaces = {a: spaces.Discrete(TOTAL_ACTIONS) for a in self.possible_agents}
        self._observation_spaces = {
            a: spaces.Dict({
                "observation": spaces.Box(0.0, 1.0, shape=(self._obs_dim,), dtype=np.float32),
                "action_mask": spaces.Box(0, 1, shape=(TOTAL_ACTIONS,), dtype=np.int8),
            })
            for a in self.possible_agents
        }

        self.rng = np.random.default_rng()
        self.reset()

    def observation_space(self, agent: str) -> spaces.Space:
        return self._observation_spaces[agent]

    def action_space(self, agent: str) -> spaces.Space:
        return self._action_spaces[agent]

    def _compute_obs_dim(self) -> int:
        # Globali: 2 (agent) + 3 (phase) + 4 (turn, vp_cat, vp_eyrie, deck) = 9
        # Radure: 12 * 15 = 180
        # Mani & Fazioni: 4 (mia mano) + 1 (mano avversario) + 6 (Gatti) + 29 (Aquile) = 40
        return 9 + NUM_CLEARINGS * 15 + 40

    # --------------------------------------------------------------------------
    # RESET & SETUP INIZIALE
    # --------------------------------------------------------------------------
    def reset(self, seed: int | None = None, options: dict | None = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        self.agents = self.possible_agents[:]
        self.rewards = {a: 0.0 for a in self.agents}
        self._cumulative_rewards = {a: 0.0 for a in self.agents}
        self.terminations = {a: False for a in self.agents}
        self.truncations = {a: False for a in self.agents}
        self.infos = {a: {} for a in self.agents}

        self.turn_count = 0
        self.vp = {"cats": 0, "eyrie": 0}
        self.prev_vp = {"cats": 0, "eyrie": 0}

        # Mazzo base (54 carte raggruppate per seme)
        self.deck = (
            [Suit.FOX] * 14 + [Suit.RABBIT] * 13 + [Suit.MOUSE] * 13 + [Suit.BIRD] * 14
        )
        self.rng.shuffle(self.deck)
        self.discard: list[int] = []

        self.hands = {
            "cats": np.zeros(4, dtype=np.int32),
            "eyrie": np.zeros(4, dtype=np.int32),
        }
        self._draw_cards("cats", 3)
        self._draw_cards("eyrie", 3)

        # Stato della plancia
        self.cat_warriors = np.zeros(NUM_CLEARINGS, dtype=np.int32)
        self.eyrie_warriors = np.zeros(NUM_CLEARINGS, dtype=np.int32)
        self.cat_buildings = np.zeros((NUM_CLEARINGS, 3), dtype=np.int32)  # Sawmill, Workshop, Recruiter
        self.cat_wood = np.zeros(NUM_CLEARINGS, dtype=np.int32)
        self.eyrie_roosts = np.zeros(NUM_CLEARINGS, dtype=np.int32)

        # Setup Marchesato dei Gatti
        self.keep_clearing = 0
        for c in range(NUM_CLEARINGS):
            if c != 11:
                self.cat_warriors[c] = 1
        self.cat_buildings[0, 0] = 1  # Segheria in 0
        self.cat_buildings[1, 1] = 1  # Officina in 1
        self.cat_buildings[3, 2] = 1  # Reclutatore in 3
        self.cat_actions_left = 3
        self.cat_free_moves = 0
        self.cat_recruited_this_turn = False

        # Setup Dinastia delle Aquile
        self.eyrie_roosts[11] = 1
        self.eyrie_warriors[11] = 6
        self.eyrie_leader = EyrieLeader.DESPOT
        self.eyrie_available_leaders = [
            EyrieLeader.BUILDER, EyrieLeader.CHARISMATIC, EyrieLeader.COMMANDER
        ]
        self.eyrie_decree = np.zeros((4, 4), dtype=np.int32)
        for col in LEADER_VIZIERS[self.eyrie_leader]:
            self.eyrie_decree[col, Suit.BIRD] += 1
        self.eyrie_decree_col = 0
        self.eyrie_remaining = np.zeros(4, dtype=np.int32)
        self.eyrie_added_cards = 0
        self.eyrie_added_bird = False
        self.eyrie_despot_scored_battle = False

        # Inizia il Marchesato dei Gatti
        self.agent_selection = "cats"
        self.phase = Phase.CAT_DAYLIGHT
        self._start_cat_turn()

    # --------------------------------------------------------------------------
    # UTILITÀ DI GIOCO (MAZZO, GOVERNO, LINEE DI RIFORNIMENTO, BATTAGLIA)
    # --------------------------------------------------------------------------
    def _draw_cards(self, agent: str, n: int):
        for _ in range(n):
            if not self.deck:
                if not self.discard:
                    break
                self.deck = self.discard[:]
                self.discard.clear()
                self.rng.shuffle(self.deck)
            card = self.deck.pop()
            self.hands[agent][card] += 1

    def _trim_hand(self, agent: str, limit: int = 5):
        """Scarta l'eccesso oltre 5 carte (priorità ai semi non-Uccello per stabilità RL)."""
        while self.hands[agent].sum() > limit:
            non_birds = [s for s in (Suit.FOX, Suit.RABBIT, Suit.MOUSE) if self.hands[agent][s] > 0]
            suit = int(self.rng.choice(non_birds)) if non_birds else Suit.BIRD
            self.hands[agent][suit] -= 1
            self.discard.append(suit)

    def _get_ruler(self, c: int) -> int:
        """Ritorna: 0 = nessuno, 1 = Gatti, 2 = Aquile (le Aquile vincono i pareggi)."""
        cat_score = int(self.cat_warriors[c] + self.cat_buildings[c].sum())
        eyrie_score = int(self.eyrie_warriors[c] + self.eyrie_roosts[c])
        if cat_score == 0 and eyrie_score == 0:
            return 0
        if eyrie_score >= cat_score and eyrie_score > 0:
            return 2
        return 1

    def _empty_slots(self, c: int) -> int:
        used = int(self.cat_buildings[c].sum() + self.eyrie_roosts[c])
        return AUTUMN_CLEARINGS[c][1] - used

    def _connected_cat_wood_clearings(self, target_c: int) -> list[int]:
        """BFS sulle radure governate dai Gatti per calcolare la legna disponibile."""
        if self._get_ruler(target_c) != 1:
            return []
        visited = {target_c}
        queue = deque([target_c])
        order = [target_c]
        while queue:
            curr = queue.popleft()
            for nxt in ADJACENCY[curr]:
                if nxt not in visited and self._get_ruler(nxt) == 1:
                    visited.add(nxt)
                    queue.append(nxt)
                    order.append(nxt)
        return order

    def _available_wood(self, target_c: int) -> int:
        return sum(int(self.cat_wood[c]) for c in self._connected_cat_wood_clearings(target_c))

    def _spend_wood(self, target_c: int, amount: int):
        rem = amount
        for c in self._connected_cat_wood_clearings(target_c):
            take = min(int(self.cat_wood[c]), rem)
            self.cat_wood[c] -= take
            rem -= take
            if rem == 0:
                break

    def _resolve_battle(self, attacker: str, c: int):
        defender = "eyrie" if attacker == "cats" else "cats"
        rolls = self.rng.integers(0, 4, size=2)
        high, low = int(max(rolls)), int(min(rolls))

        att_w = int(self.cat_warriors[c] if attacker == "cats" else self.eyrie_warriors[c])
        def_w = int(self.eyrie_warriors[c] if attacker == "cats" else self.cat_warriors[c])

        att_hits = min(high, att_w)
        def_hits = min(low, def_w)

        # Bonus Indifeso (+1 colpo se il difensore ha 0 guerrieri)
        if def_w == 0:
            att_hits += 1
        # Bonus Comandante Aquile (+1 colpo in attacco)
        if attacker == "eyrie" and self.eyrie_leader == EyrieLeader.COMMANDER:
            att_hits += 1

        # Applicazione danni al difensore
        removed_def_tokens = self._apply_hits(defender, c, att_hits, attacker)
        # Applicazione danni all'attaccante
        self._apply_hits(attacker, c, def_hits, defender)

        # Abilità Despota Aquile (+1 VP extra se rimuove almeno un edificio/segnalino in battaglia)
        if attacker == "eyrie" and self.eyrie_leader == EyrieLeader.DESPOT and removed_def_tokens > 0:
            self.vp["eyrie"] += 1

    def _apply_hits(self, target: str, c: int, hits: int, scorer: str) -> int:
        if hits <= 0:
            return 0
        removed_cardboard = 0
        if target == "cats":
            w_rem = min(int(self.cat_warriors[c]), hits)
            self.cat_warriors[c] -= w_rem
            hits -= w_rem

            # Poi legna -> edifici -> Keep
            if hits > 0 and self.cat_wood[c] > 0:
                wood_rem = min(int(self.cat_wood[c]), hits)
                self.cat_wood[c] -= wood_rem
                hits -= wood_rem
                removed_cardboard += wood_rem

            for b_type in range(3):
                if hits > 0 and self.cat_buildings[c, b_type] > 0:
                    b_rem = min(int(self.cat_buildings[c, b_type]), hits)
                    self.cat_buildings[c, b_type] -= b_rem
                    hits -= b_rem
                    removed_cardboard += b_rem

            if hits > 0 and self.keep_clearing == c:
                self.keep_clearing = -1
                hits -= 1
                removed_cardboard += 1
        else:
            w_rem = min(int(self.eyrie_warriors[c]), hits)
            self.eyrie_warriors[c] -= w_rem
            hits -= w_rem

            if hits > 0 and self.eyrie_roosts[c] > 0:
                self.eyrie_roosts[c] = 0
                hits -= 1
                removed_cardboard += 1

        self.vp[scorer] += removed_cardboard
        return removed_cardboard

    # --------------------------------------------------------------------------
    # GESTIONE FASI E TRANSIZIONI DI TURNO
    # --------------------------------------------------------------------------
    def _start_cat_turn(self):
        # Alba Gatti: posiziona 1 legna per ogni Segheria (max 8 legna in plancia)
        wood_supply = 8 - int(self.cat_wood.sum())
        for c in range(NUM_CLEARINGS):
            sawmills = int(self.cat_buildings[c, 0])
            if sawmills > 0 and wood_supply > 0:
                place = min(sawmills, wood_supply)
                self.cat_wood[c] += place
                wood_supply -= place

        self.phase = Phase.CAT_DAYLIGHT
        self.cat_actions_left = 3
        self.cat_free_moves = 0
        self.cat_recruited_this_turn = False

    def _end_cat_turn(self):
        # Sera Gatti: pesca 1 + bonus Reclutatori
        recruiters = int(self.cat_buildings[:, 2].sum())
        draw_n = 1 + (1 if recruiters >= 3 else 0) + (1 if recruiters >= 5 else 0)
        self._draw_cards("cats", draw_n)
        self._trim_hand("cats")

        self.turn_count += 1
        if self._check_end_game():
            return

        self.agent_selection = "eyrie"
        self._start_eyrie_turn()

    def _start_eyrie_turn(self):
        # Alba Aquile: se mano vuota pesca 1 carta
        if self.hands["eyrie"].sum() == 0:
            self._draw_cards("eyrie", 1)

        self.phase = Phase.EYRIE_DECREE
        self.eyrie_added_cards = 0
        self.eyrie_added_bird = False

        if self.hands["eyrie"].sum() == 0:
            self._start_eyrie_daylight()

    def _start_eyrie_daylight(self):
        # Regola "Nuovo Nido" se le Aquile non hanno Nidi sulla mappa
        if self.eyrie_roosts.sum() == 0:
            candidates = [c for c in range(NUM_CLEARINGS) if c != self.keep_clearing and self._empty_slots(c) > 0]
            if candidates:
                best_c = min(
                    candidates,
                    key=lambda c: int(
                        self.cat_warriors[c] + self.eyrie_warriors[c] +
                        self.cat_buildings[c].sum() + self.cat_wood[c]
                    ),
                )
                self.eyrie_roosts[best_c] = 1
                supply = 20 - int(self.eyrie_warriors.sum())
                self.eyrie_warriors[best_c] += min(3, supply)

        self.phase = Phase.EYRIE_DAYLIGHT
        self.eyrie_decree_col = 0
        self.eyrie_remaining = self.eyrie_decree[0].copy()
        self._advance_eyrie_decree()

    def _trigger_turmoil(self):
        # Perdi 1 VP per ogni carta Uccello nel Decreto
        bird_cards = int(self.eyrie_decree[:, Suit.BIRD].sum())
        self.vp["eyrie"] = max(0, self.vp["eyrie"] - bird_cards)

        # Svuota decreto (scarta le carte non-Visir)
        for col in range(4):
            for s in range(4):
                count = int(self.eyrie_decree[col, s])
                if s == Suit.BIRD and col in LEADER_VIZIERS[self.eyrie_leader]:
                    count = max(0, count - 1)
                self.discard.extend([s] * count)

        # Cambio Leader
        if not self.eyrie_available_leaders:
            self.eyrie_available_leaders = [l for l in EyrieLeader if l != self.eyrie_leader]
        self.eyrie_leader = self.eyrie_available_leaders.pop(0)

        self.eyrie_decree.fill(0)
        for col in LEADER_VIZIERS[self.eyrie_leader]:
            self.eyrie_decree[col, Suit.BIRD] += 1

        self._end_eyrie_turn()

    def _advance_eyrie_decree(self):
        while self.eyrie_decree_col < 4:
            if self.eyrie_remaining.sum() == 0:
                self.eyrie_decree_col += 1
                if self.eyrie_decree_col < 4:
                    self.eyrie_remaining = self.eyrie_decree[self.eyrie_decree_col].copy()
                continue

            # Verifica se esiste almeno un'azione legale per la colonna corrente
            if self._compute_action_mask("eyrie").sum() == 0:
                self._trigger_turmoil()
                return
            return

        # Decreto completato con successo
        self._end_eyrie_turn()

    def _end_eyrie_turn(self):
        # Sera Aquile: punti dai Nidi e pesca
        roosts = int(self.eyrie_roosts.sum())
        self.vp["eyrie"] += EYRIE_ROOST_VP[min(roosts, 7)]

        if self._check_end_game():
            return

        draw_n = 1 + (1 if roosts >= 3 else 0) + (1 if roosts >= 6 else 0)
        self._draw_cards("eyrie", draw_n)
        self._trim_hand("eyrie")

        self.turn_count += 1
        if self._check_end_game():
            return

        self.agent_selection = "cats"
        self._start_cat_turn()

    def _check_end_game(self) -> bool:
        winner = None
        if self.vp["cats"] >= 30:
            winner = "cats"
        elif self.vp["eyrie"] >= 30:
            winner = "eyrie"

        if winner is not None:
            for a in self.agents:
                self.terminations[a] = True
                self.rewards[a] += 1.0 if a == winner else -1.0
            self._accumulate_rewards()
            return True

        if self.turn_count >= self.max_turns:
            for a in self.agents:
                self.truncations[a] = True
            # Tie-breaker leggero sul punteggio finale
            if self.vp["cats"] > self.vp["eyrie"]:
                self.rewards["cats"] += 0.5
                self.rewards["eyrie"] -= 0.5
            elif self.vp["eyrie"] > self.vp["cats"]:
                self.rewards["eyrie"] += 0.5
                self.rewards["cats"] -= 0.5
            self._accumulate_rewards()
            return True

        return False

    # --------------------------------------------------------------------------
    # ACTION MASKING ESATTO
    # --------------------------------------------------------------------------
    def _compute_action_mask(self, agent: str) -> np.ndarray:
        mask = np.zeros(TOTAL_ACTIONS, dtype=np.int8)
        if self.terminations[agent] or self.truncations[agent]:
            return mask

        if agent == "cats":
            mask[ACT_PASS] = 1
            can_move = self.cat_actions_left > 0 or self.cat_free_moves > 0

            # 1. Movimenti
            if can_move:
                for e_idx, (u, v) in enumerate(DIRECTED_EDGES):
                    w = int(self.cat_warriors[u])
                    if w > 0 and (self._get_ruler(u) == 1 or self._get_ruler(v) == 1):
                        base = ACT_MOVE_START + e_idx * 3
                        mask[base] = 1  # Muovi 1
                        if w >= 2:
                            mask[base + 1] = 1  # Muovi metà
                            mask[base + 2] = 1  # Muovi tutti

            if self.cat_actions_left > 0:
                # 2. Battaglia
                for c in range(NUM_CLEARINGS):
                    if self.cat_warriors[c] > 0 and (self.eyrie_warriors[c] > 0 or self.eyrie_roosts[c] > 0):
                        mask[ACT_BATTLE_START + c] = 1

                # 3. Costruzione
                for c in range(NUM_CLEARINGS):
                    if self._get_ruler(c) == 1 and self._empty_slots(c) > 0:
                        avail_wood = self._available_wood(c)
                        for b_type in range(3):
                            built_count = int(self.cat_buildings[:, b_type].sum())
                            if built_count < 6 and avail_wood >= CAT_BUILD_COSTS[built_count]:
                                mask[ACT_BUILD_START + c * 3 + b_type] = 1

                # 4. Reclutamento globale (1 volta a turno)
                if not self.cat_recruited_this_turn and self.cat_buildings[:, 2].sum() > 0:
                    if int(self.cat_warriors.sum()) < 25:
                        mask[ACT_RECRUIT_START] = 1

                # 5. Lavoro extra (Overwork: scarta carta dello stesso seme o Uccello per 1 legna)
                if int(self.cat_wood.sum()) < 8:
                    for c in range(NUM_CLEARINGS):
                        if self.cat_buildings[c, 0] > 0:
                            suit = AUTUMN_CLEARINGS[c][0]
                            if self.hands["cats"][suit] > 0 or self.hands["cats"][Suit.BIRD] > 0:
                                mask[ACT_OVERWORK_START + c] = 1

        elif agent == "eyrie":
            if self.phase == Phase.EYRIE_DECREE:
                if self.eyrie_added_cards >= 1:
                    mask[ACT_PASS] = 1
                for s in range(4):
                    if self.hands["eyrie"][s] > 0:
                        if s == Suit.BIRD and self.eyrie_added_bird:
                            continue
                        for col in range(4):
                            mask[ACT_DECREE_START + s * 4 + col] = 1

            elif self.phase == Phase.EYRIE_DAYLIGHT:
                col = self.eyrie_decree_col
                has_bird = self.eyrie_remaining[Suit.BIRD] > 0

                def suit_ok(clearing: int) -> bool:
                    s = AUTUMN_CLEARINGS[clearing][0]
                    return bool(self.eyrie_remaining[s] > 0 or has_bird)

                if col == DecreeCol.RECRUIT:
                    if int(self.eyrie_warriors.sum()) < 20:
                        for c in range(NUM_CLEARINGS):
                            if self.eyrie_roosts[c] > 0 and c != self.keep_clearing and suit_ok(c):
                                mask[ACT_RECRUIT_START + c] = 1

                elif col == DecreeCol.MOVE:
                    for e_idx, (u, v) in enumerate(DIRECTED_EDGES):
                        w = int(self.eyrie_warriors[u])
                        if w > 0 and suit_ok(u) and (self._get_ruler(u) == 2 or self._get_ruler(v) == 2):
                            base = ACT_MOVE_START + e_idx * 3
                            mask[base] = 1
                            if w >= 2:
                                mask[base + 1] = 1
                                mask[base + 2] = 1

                elif col == DecreeCol.BATTLE:
                    for c in range(NUM_CLEARINGS):
                        has_cat_piece = (
                            self.cat_warriors[c] > 0 or self.cat_buildings[c].sum() > 0
                            or self.cat_wood[c] > 0 or self.keep_clearing == c
                        )
                        if self.eyrie_warriors[c] > 0 and has_cat_piece and suit_ok(c):
                            mask[ACT_BATTLE_START + c] = 1

                elif col == DecreeCol.BUILD:
                    if int(self.eyrie_roosts.sum()) < 7:
                        for c in range(NUM_CLEARINGS):
                            if (
                                self._get_ruler(c) == 2
                                and self.eyrie_roosts[c] == 0
                                and self._empty_slots(c) > 0
                                and c != self.keep_clearing
                                and suit_ok(c)
                            ):
                                mask[ACT_BUILD_START + c * 3] = 1

        return mask

    # --------------------------------------------------------------------------
    # STEP PRINCIPALE
    # --------------------------------------------------------------------------
    def step(self, action: int):
        agent = self.agent_selection
        if self.terminations[agent] or self.truncations[agent]:
            self._was_dead_step(action)
            return

        self._cumulative_rewards[agent] = 0.0
        self.rewards = {a: 0.0 for a in self.agents}

        mask = self._compute_action_mask(agent)
        if mask[action] == 0:
            raise ValueError(f"Azione illegale {action} per {agent} in fase {self.phase}")

        if agent == "cats":
            self._step_cats(action)
        else:
            self._step_eyrie(action)

        # Reward shaping opzionale basato sul delta dei punti vittoria
        if self.reward_shaping and not any(self.terminations.values()):
            for a in self.agents:
                delta = self.vp[a] - self.prev_vp[a]
                if delta != 0:
                    self.rewards[a] += delta * 0.05
                    other = "eyrie" if a == "cats" else "cats"
                    self.rewards[other] -= delta * 0.02
            self._accumulate_rewards()

        self.prev_vp["cats"] = self.vp["cats"]
        self.prev_vp["eyrie"] = self.vp["eyrie"]

    def _decode_move(self, action: int, warriors: int) -> tuple[int, int, int]:
        rel = action - ACT_MOVE_START
        e_idx, mode = divmod(rel, 3)
        u, v = DIRECTED_EDGES[e_idx]
        if mode == 0:
            qty = 1
        elif mode == 1:
            qty = max(1, warriors // 2)
        else:
            qty = warriors
        return u, v, qty

    def _step_cats(self, action: int):
        if action == ACT_PASS:
            if self.cat_free_moves > 0:
                self.cat_free_moves = 0
                if self.cat_actions_left == 0:
                    self._end_cat_turn()
            else:
                self._end_cat_turn()
            return

        if ACT_MOVE_START <= action < ACT_BATTLE_START:
            rel = action - ACT_MOVE_START
            u, v, qty = self._decode_move(action, int(self.cat_warriors[DIRECTED_EDGES[rel // 3][0]]))
            self.cat_warriors[u] -= qty
            self.cat_warriors[v] += qty
            if self.cat_free_moves > 0:
                self.cat_free_moves -= 1
            else:
                self.cat_actions_left -= 1
                self.cat_free_moves = 1  # Marcia concede un secondo movimento gratuito

        elif ACT_BATTLE_START <= action < ACT_BUILD_START:
            c = action - ACT_BATTLE_START
            self.cat_free_moves = 0
            self.cat_actions_left -= 1
            self._resolve_battle("cats", c)

        elif ACT_BUILD_START <= action < ACT_RECRUIT_START:
            rel = action - ACT_BUILD_START
            c, b_type = divmod(rel, 3)
            self.cat_free_moves = 0
            self.cat_actions_left -= 1
            built_count = int(self.cat_buildings[:, b_type].sum())
            self._spend_wood(c, CAT_BUILD_COSTS[built_count])
            self.cat_buildings[c, b_type] += 1
            self.vp["cats"] += CAT_BUILD_VPS[b_type][built_count]

        elif action == ACT_RECRUIT_START:
            self.cat_free_moves = 0
            self.cat_actions_left -= 1
            self.cat_recruited_this_turn = True
            supply = 25 - int(self.cat_warriors.sum())
            for c in range(NUM_CLEARINGS):
                recs = int(self.cat_buildings[c, 2])
                if recs > 0 and supply > 0:
                    add = min(recs, supply)
                    self.cat_warriors[c] += add
                    supply -= add

        elif ACT_OVERWORK_START <= action < ACT_DECREE_START:
            c = action - ACT_OVERWORK_START
            self.cat_free_moves = 0
            self.cat_actions_left -= 1
            suit = AUTUMN_CLEARINGS[c][0]
            if self.hands["cats"][suit] > 0:
                self.hands["cats"][suit] -= 1
                self.discard.append(suit)
            else:
                self.hands["cats"][Suit.BIRD] -= 1
                self.discard.append(Suit.BIRD)
            self.cat_wood[c] += 1

        if self._check_end_game():
            return

        if self.cat_actions_left == 0 and self.cat_free_moves == 0:
            self._end_cat_turn()

    def _consume_decree_suit(self, clearing: int):
        suit = AUTUMN_CLEARINGS[clearing][0]
        if self.eyrie_remaining[suit] > 0:
            self.eyrie_remaining[suit] -= 1
        else:
            self.eyrie_remaining[Suit.BIRD] -= 1

    def _step_eyrie(self, action: int):
        if self.phase == Phase.EYRIE_DECREE:
            if action == ACT_PASS:
                self._start_eyrie_daylight()
                return
            rel = action - ACT_DECREE_START
            suit, col = divmod(rel, 4)
            self.hands["eyrie"][suit] -= 1
            self.eyrie_decree[col, suit] += 1
            self.eyrie_added_cards += 1
            if suit == Suit.BIRD:
                self.eyrie_added_bird = True
            if self.eyrie_added_cards >= 2 or self.hands["eyrie"].sum() == 0:
                self._start_eyrie_daylight()
            return

        # Fase EYRIE_DAYLIGHT: esecuzione Decreto
        if ACT_RECRUIT_START <= action < ACT_OVERWORK_START:
            c = action - ACT_RECRUIT_START
            supply = 20 - int(self.eyrie_warriors.sum())
            qty = 2 if self.eyrie_leader == EyrieLeader.CHARISMATIC else 1
            self.eyrie_warriors[c] += min(qty, supply)
            self._consume_decree_suit(c)

        elif ACT_MOVE_START <= action < ACT_BATTLE_START:
            rel = action - ACT_MOVE_START
            u, v, qty = self._decode_move(action, int(self.eyrie_warriors[DIRECTED_EDGES[rel // 3][0]]))
            self.eyrie_warriors[u] -= qty
            self.eyrie_warriors[v] += qty
            self._consume_decree_suit(u)

        elif ACT_BATTLE_START <= action < ACT_BUILD_START:
            c = action - ACT_BATTLE_START
            self._resolve_battle("eyrie", c)
            self._consume_decree_suit(c)

        elif ACT_BUILD_START <= action < ACT_RECRUIT_START:
            c = (action - ACT_BUILD_START) // 3
            self.eyrie_roosts[c] = 1
            self._consume_decree_suit(c)

        if self._check_end_game():
            return

        self._advance_eyrie_decree()

    # --------------------------------------------------------------------------
    # VETTORIZZAZIONE OSSERVAZIONE
    # --------------------------------------------------------------------------
    def observe(self, agent: str) -> dict[str, np.ndarray]:
        obs = np.zeros(self._obs_dim, dtype=np.float32)
        idx = 0

        # 1. Informazioni globali (9)
        obs[idx + (0 if agent == "cats" else 1)] = 1.0
        idx += 2
        obs[idx + int(self.phase)] = 1.0
        idx += 3
        obs[idx] = min(1.0, self.turn_count / self.max_turns)
        obs[idx + 1] = min(1.0, self.vp["cats"] / 30.0)
        obs[idx + 2] = min(1.0, self.vp["eyrie"] / 30.0)
        obs[idx + 3] = len(self.deck) / 54.0
        idx += 4

        # 2. Stato delle 12 radure (12 * 15 = 180)
        for c in range(NUM_CLEARINGS):
            suit, slots = AUTUMN_CLEARINGS[c]
            obs[idx + int(suit)] = 1.0
            obs[idx + 3] = slots / 3.0
            obs[idx + 4] = self._empty_slots(c) / 3.0
            obs[idx + 5] = self.cat_warriors[c] / 25.0
            obs[idx + 6] = self.eyrie_warriors[c] / 20.0
            obs[idx + 7] = 1.0 if self.keep_clearing == c else 0.0
            obs[idx + 8] = self.cat_buildings[c, 0] / 3.0
            obs[idx + 9] = self.cat_buildings[c, 1] / 3.0
            obs[idx + 10] = self.cat_buildings[c, 2] / 3.0
            obs[idx + 11] = self.cat_wood[c] / 8.0
            obs[idx + 12] = float(self.eyrie_roosts[c])
            ruler = self._get_ruler(c)
            if ruler == 1:
                obs[idx + 13] = 1.0
            elif ruler == 2:
                obs[idx + 14] = 1.0
            idx += 15

        # 3. Mano privata & info avversario (5)
        other = "eyrie" if agent == "cats" else "cats"
        obs[idx:idx + 4] = np.clip(self.hands[agent] / 5.0, 0.0, 1.0)
        obs[idx + 4] = min(1.0, self.hands[other].sum() / 5.0)
        idx += 5

        # 4. Stato Marchesato (6)
        obs[idx] = self.cat_actions_left / 3.0
        obs[idx + 1] = float(self.cat_free_moves)
        obs[idx + 2] = float(self.cat_recruited_this_turn)
        obs[idx + 3] = self.cat_buildings[:, 0].sum() / 6.0
        obs[idx + 4] = self.cat_buildings[:, 1].sum() / 6.0
        obs[idx + 5] = self.cat_buildings[:, 2].sum() / 6.0
        idx += 6

        # 5. Stato Aquile (29)
        obs[idx + int(self.eyrie_leader)] = 1.0
        idx += 4
        obs[idx:idx + 16] = np.clip(self.eyrie_decree.flatten() / 5.0, 0.0, 1.0)
        idx += 16
        obs[idx:idx + 4] = np.clip(self.eyrie_remaining / 5.0, 0.0, 1.0)
        idx += 4
        if self.eyrie_decree_col < 4:
            obs[idx + self.eyrie_decree_col] = 1.0
        idx += 4
        obs[idx] = self.eyrie_roosts.sum() / 7.0

        return {
            "observation": obs,
            "action_mask": self._compute_action_mask(agent),
        }

    def render(self):
        lines = [
            f"=== Turno {self.turn_count} | Attivo: {self.agent_selection} ({self.phase.name}) ===",
            f"VP -> Gatti: {self.vp['cats']} | Aquile: {self.vp['eyrie']} (Leader: {self.eyrie_leader.name})",
        ]
        for c in range(NUM_CLEARINGS):
            suit = AUTUMN_CLEARINGS[c][0].name[0]
            lines.append(
                f"  R{c:02d}({suit}): CatW={self.cat_warriors[c]:2d} B={self.cat_buildings[c].tolist()} "
                f"Wood={self.cat_wood[c]} | EyrW={self.eyrie_warriors[c]:2d} Roost={self.eyrie_roosts[c]}"
            )
        output = "\n".join(lines)
        if self.render_mode == "ansi":
            return output
        print(output)
        print(output)