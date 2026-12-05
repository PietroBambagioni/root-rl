"""PPO in self-play sul motore Rust (T4.2), in un solo file.

Una sola rete gioca tutte le fazioni (la fazione è nell'osservazione). Ogni decisione è una
transizione del giocatore che la prende; la transizione "successiva" è la sua prossima decisione,
non quella dell'avversario, quindi GAE si calcola lungo la catena di ogni giocatore.

Fazioni (T4.4): `Config.factions` sceglie chi gioca (di default tutte e 4), in un ordine di turno
casuale a ogni partita. Ricompensa a somma zero a fine partita: +1 diviso fra i vincitori (il
Vagabondo in coalizione vince col partner, Law 9.2.8), -1/(N-1) a ogni sconfitto; con 2 fazioni è
+1/-1. In più lo shaping potential-based (Ng et al. 1999) con
Φ = coef · (punti propri - punti del miglior avversario) / 30, e Φ = 0 a fine partita: la policy
ottima non cambia, ma il segnale arriva prima.

League (T4.3): una parte delle partite mette il learner contro un avversario congelato (Random,
Greedy o uno snapshot passato della rete); le mosse dell'avversario non entrano nel batch, per il
learner sono parte dell'ambiente. Così ogni fazione incontra anche avversari alla sua portata.

Rete: una GNN sulle radure (messaggi lungo i sentieri) più un MLP sul vettore globale; le azioni
"radura" prendono il logit dal nodo della radura, le altre dal tronco.

Uso: uv run python -m rl.ppo --iterations 500 --seed 0
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import root_rs
import torch
import torch.nn as nn
from torch.distributions import Categorical

from rl.baselines import greedy_bot
from rl.env import DATA

# ordine dell'enum `Faction` del motore: l'indice è quello del one-hot nell'osservazione
FACTIONS = ("marquise", "eyrie", "alliance", "vagabond")
ROOT = Path(__file__).resolve().parent.parent


@dataclass
class Config:
    map_name: str = "fall"
    factions: str = ",".join(FACTIONS)  # fazioni in gioco, separate da virgole
    random_suits: bool = False  # Law A.1: semi delle radure casuali a ogni partita
    envs: int = 64
    steps: int = 128  # decisioni per partita parallela in ogni raccolta
    iterations: int = 500
    lr: float = 2.5e-4
    gamma: float = 0.999
    lam: float = 0.95
    clip: float = 0.2
    epochs: int = 4
    minibatches: int = 8
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    shaping: float = 0.5
    max_decisions: int = 3_000  # oltre, la partita si tronca (tempo scaduto, non un pareggio)
    hidden: int = 128
    eval_every: int = 10
    eval_games: int = 100
    seed: int = 0
    league: float = 0.5  # frazione di partite contro un avversario del pool invece che in self-play
    snapshot_every: int = 10  # iterazioni tra due snapshot aggiunti al pool
    pool_size: int = 30  # snapshot tenuti nel pool, oltre a Random e Greedy
    fixed_share: float = 0.25  # quota delle partite di league riservata a Random e Greedy
    record_games: int = 2  # partite di valutazione salvate per fazione, da rivedere nel viewer
    save_every: int = 50  # iterazioni tra due checkpoint tenuti (itNNNNN.pt), per la curva Elo
    # esperimenti contro l'interferenza fra fazioni
    faction_heads: bool = False  # tronco condiviso, teste di azioni, radure e valore separate per fazione
    faction_nets: bool = False  # una rete intera per fazione, nessun parametro condiviso
    faction_adv_norm: bool = False  # vantaggi normalizzati per fazione dentro ogni minibatch
    # warm-start da Behavioral Cloning (T4.8)
    init_from: str = ""  # checkpoint iniziale (es. checkpoints/bc_4p_hard/bc_10000g/bc_best.pt)
    critic_warmup: int = 0  # iterazioni iniziali in cui si aggiorna solo la testa di valore
    kl_coef: float = 0.0  # penalità KL verso la policy iniziale `init_from` (decade linearmente a 0)
    bc_opponent: bool = False  # aggiunge la policy `init_from` congelata agli avversari fissi della league
    # euristica `tuber-canis` (root-ai) come avversario: livello ("hard"...) o "" per non usarla; con
    # un livello, `best.pt` si sceglie sulla media delle fazioni contro di lei invece che su Greedy
    tuber_opponent: str = ""
    tuber_share: float = 0.5  # quota delle partite di league contro la TuberAi
    threads: int = 0  # 0 = default PyTorch; utile limitare con più processi in parallelo


def playing(cfg: Config) -> list[int]:
    """Indici in FACTIONS delle fazioni in gioco."""
    return [FACTIONS.index(f) for f in cfg.factions.split(",")]


def new_game(map_json: str, cards_json: str, seed: int, random_suits: bool = False,
             order: Sequence[int] = tuple(range(len(FACTIONS)))) -> root_rs.Game:
    """`order` sono gli indici in FACTIONS in ordine di turno: il giocatore `p` del motore ha la
    fazione `order[p]`."""
    game = root_rs.Game(map_json, cards_json, [FACTIONS[f] for f in order], seed, random_suits)
    game.resolve_chances()
    return game


def player_of(faction: int, order: Sequence[int]) -> int:
    return list(order).index(faction)


def faction_of(player: int, order: Sequence[int]) -> int:
    return order[player]


def outcome(player: int, winners: Sequence[int], players: int) -> float:
    """Ricompensa finale a somma zero: +1 diviso fra i k vincitori (Law 9.2.8: il Vagabondo in
    coalizione vince col partner), -1 diviso fra gli N-k sconfitti."""
    return 1.0 / len(winners) if player in winners else -1.0 / (players - len(winners))


def viewer_faction(global_: torch.Tensor) -> torch.Tensor:
    """Fazione di chi osserva, letta dall'osservazione: `observe` in encoding.rs mette per primo il
    blocco di chi guarda, con il one-hot della fazione subito dopo il flag di presenza."""
    return global_[:, 1:1 + len(FACTIONS)].argmax(-1)


def normalize_advantages(adv: torch.Tensor, faction: torch.Tensor, by_faction: bool) -> torch.Tensor:
    if not by_faction:
        return (adv - adv.mean()) / (adv.std() + 1e-8)
    out = adv.clone()
    for f in range(len(FACTIONS)):
        sel = faction == f
        if sel.sum() > 1:  # con un solo campione la deviazione standard non è definita
            out[sel] = (adv[sel] - adv[sel].mean()) / (adv[sel].std() + 1e-8)
    return out


class Policy(nn.Module):
    """Con `heads > 1`, una testa per fazione (scelta da `viewer_faction`) sopra un tronco condiviso."""

    def __init__(self, global_features: int, n_actions: int, adjacency: np.ndarray, hidden: int, rounds: int = 2,
                 heads: int = 1):
        super().__init__()
        # un canale per tipo di arco (sentieri, foreste): media dei vicini in ciascuno
        adj = torch.as_tensor(adjacency, dtype=torch.float32)
        self.register_buffer("adj", adj / adj.sum(2, keepdim=True).clamp(min=1))
        self.embed = nn.Linear(root_rs.Game.CLEARING_FEATURES, hidden)
        self.own = nn.ModuleList(nn.Linear(hidden, hidden) for _ in range(rounds))
        self.near = nn.ModuleList(
            nn.ModuleList(nn.Linear(hidden, hidden, bias=False) for _ in range(adj.shape[0])) for _ in range(rounds)
        )
        self.glob = nn.Sequential(nn.Linear(global_features, 2 * hidden), nn.ReLU())
        self.trunk = nn.Sequential(
            nn.Linear(4 * hidden, 2 * hidden), nn.ReLU(), nn.Linear(2 * hidden, 2 * hidden), nn.ReLU()
        )
        self.logits = nn.ModuleList(nn.Linear(2 * hidden, n_actions) for _ in range(heads))
        # non lineare: con uno strato lineare il contributo del tronco è uguale per tutte le radure
        # e si cancella nel softmax, quindi la scelta della radura non dipenderebbe dalla domanda
        self.clearing_logit = nn.ModuleList(
            nn.Sequential(nn.Linear(3 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1)) for _ in range(heads)
        )
        self.value = nn.ModuleList(nn.Linear(2 * hidden, 1) for _ in range(heads))

    def forward(self, clearings: torch.Tensor, global_: torch.Tensor, mask: torch.Tensor):
        h = torch.relu(self.embed(clearings))
        for own, near in zip(self.own, self.near):
            h = torch.relu(own(h) + sum(lin(a @ h) for lin, a in zip(near, self.adj)))
        z = self.trunk(torch.cat([h.mean(1), h.amax(1), self.glob(global_)], -1))
        hz = torch.cat([h, z.unsqueeze(1).expand(-1, h.shape[1], -1)], -1)
        # tutte le teste su tutto il batch, poi per ogni riga quella della sua fazione
        rows = torch.arange(len(z))
        head = viewer_faction(global_) if len(self.value) > 1 else torch.zeros_like(rows)
        per_clearing = torch.stack([m(hz).squeeze(-1) for m in self.clearing_logit], 1)[rows, head]
        logits = torch.stack([m(z) for m in self.logits], 1)[rows, head]
        value = torch.stack([m(z).squeeze(-1) for m in self.value], 1)[rows, head]
        c, n = root_rs.Game.CLEARING_ACTIONS, root_rs.Game.MAX_NODES
        logits = torch.cat([logits[:, :c], per_clearing, logits[:, c + n:]], -1)
        return logits.masked_fill(~mask, -1e9), value


def make_policy(game: root_rs.Game, hidden: int, heads: int = 1) -> Policy:
    return Policy(game.global_features, game.action_space_size, game.adjacency(), hidden, heads=heads)


class FactionNets(nn.Module):
    """Una `Policy` indipendente per fazione; ogni riga del batch passa solo da quella della fazione
    di chi osserva (`viewer_faction`)."""

    def __init__(self, nets: list[Policy]):
        super().__init__()
        self.nets = nn.ModuleList(nets)

    def forward(self, clearings: torch.Tensor, global_: torch.Tensor, mask: torch.Tensor):
        faction = viewer_faction(global_)
        logits, value = clearings.new_empty(mask.shape), clearings.new_empty(len(mask))
        for f, net in enumerate(self.nets):
            sel = faction == f
            if sel.any():
                logits[sel], value[sel] = net(clearings[sel], global_[sel], mask[sel])
        return logits, value


def make_model(game: root_rs.Game, cfg: Config) -> Policy | FactionNets:
    assert not (cfg.faction_heads and cfg.faction_nets), "faction_heads e faction_nets si escludono"
    if cfg.faction_nets:
        return FactionNets([make_policy(game, cfg.hidden) for _ in FACTIONS])
    return make_policy(game, cfg.hidden, len(FACTIONS) if cfg.faction_heads else 1)


def potential(game: root_rs.Game, player: int, coef: float) -> float:
    others = max(game.vp(p) for p in range(game.num_players) if p != player)
    return coef * (game.vp(player) - others) / 30.0


def gae(reward, value, next_, done, boot, gamma: float, lam: float):
    """Vantaggi lungo le catene: `next_[k]` è la prossima decisione dello stesso giocatore (o -1),
    `boot[k]` il valore stimato dove la raccolta si è fermata."""
    adv = np.zeros_like(value)
    for k in reversed(range(len(value))):
        n = next_[k]
        if done[k]:
            next_value, next_adv = 0.0, 0.0
        elif n >= 0:
            next_value, next_adv = value[n], adv[n]
        else:
            next_value, next_adv = boot[k], 0.0
        adv[k] = reward[k] + gamma * next_value - value[k] + gamma * lam * next_adv
    return adv, adv + value


def tensors(obs: list, masks: list):
    clearings = torch.as_tensor(np.stack([o[0] for o in obs]))
    global_ = torch.as_tensor(np.stack([o[1] for o in obs]))
    return clearings, global_, torch.as_tensor(np.stack(masks)).bool()


Opponent = Callable[[root_rs.Game, np.random.Generator], int]


def random_opponent(game: root_rs.Game, rng: np.random.Generator) -> int:
    return int(rng.choice(np.flatnonzero(game.action_mask())))


class SelfPlay:
    """Partite parallele in self-play o contro il pool della league; raccoglie `steps` decisioni
    del learner per partita."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.map_json = (DATA / "maps" / f"{cfg.map_name}.json").read_text()
        self.cards_json = (DATA / "cards" / "base.json").read_text()
        self.rng = np.random.default_rng(cfg.seed)
        self.factions = playing(cfg)
        self.fixed: dict[str, Opponent] = {"random": random_opponent, "greedy": greedy_bot}
        self.snapshots: dict[str, Policy] = {}
        # win-rate del learner contro ogni avversario (media mobile), per fazione del learner
        # (indice in FACTIONS)
        self.rate: dict[str, list[float]] = {name: [0.5] * len(FACTIONS) for name in self.fixed}
        if cfg.tuber_opponent:
            self.rate["tuber"] = [0.5] * len(FACTIONS)
        self.taken = 0
        started = [self._new() for _ in range(cfg.envs)]
        self.games = [g for g, _ in started]
        self.order = [o for _, o in started]  # fazioni in ordine di turno in ogni partita
        # (fazione del learner, nome, avversario che gioca tutte le altre) o None per il self-play
        self.opponent: list[tuple[int, str, Opponent | Policy] | None] = [self._draw() for _ in range(cfg.envs)]
        self.lengths = [0] * cfg.envs
        # (fazioni vincitrici o None se troncata, decisioni, fazione del learner o None in self-play)
        self.finished: list[tuple[tuple[int, ...] | None, int, int | None]] = []

    def _new(self) -> tuple[root_rs.Game, tuple[int, ...]]:
        # Law 5.1.1: chi gioca per primo si sceglie a caso; anche i posti al tavolo sono casuali
        order = tuple(int(f) for f in self.rng.permutation(self.factions))
        seed = int(self.rng.integers(2**63))
        return new_game(self.map_json, self.cards_json, seed, self.cfg.random_suits, order), order

    def _weight(self, name: str, seat: int) -> float:
        """Peso PFSP (Vinyals et al. 2019): massimo dove il learner vince metà delle volte."""
        p = self.rate[name][seat]
        return p * (1 - p) + 0.01

    def _draw(self) -> tuple[int, str, Opponent | Policy] | None:
        """Avversario per una nuova partita, o None per il self-play. Il learner siede più spesso
        sul seggio dove vince meno; una quota fissa delle partite va comunque a Random e Greedy."""
        if self.rng.random() >= self.cfg.league:
            return None
        n = len(self.factions)
        behind = np.array([1 - np.mean([r[f] for r in self.rate.values()]) for f in self.factions])
        # ogni fazione fra 0,4/N e 1,6/N delle partite (con 2 fazioni: fra il 20% e l'80%)
        share = np.clip(behind / max(behind.sum(), 1e-9), 0.4 / n, 1.6 / n)
        seat = self.factions[int(self.rng.choice(n, p=share / share.sum()))]
        if self.cfg.tuber_opponent and self.rng.random() < self.cfg.tuber_share:
            # la TuberAi ricorda il piano di turno: un'istanza nuova per ogni partita
            ai = root_rs.TuberAi(self.cfg.tuber_opponent, seed=int(self.rng.integers(2**63)))
            return seat, "tuber", ai
        if not self.snapshots or self.rng.random() < self.cfg.fixed_share:
            name = list(self.fixed)[int(self.rng.integers(len(self.fixed)))]
            return seat, name, self.fixed[name]
        names = list(self.snapshots)
        w = np.array([self._weight(n, seat) for n in names])
        name = names[int(self.rng.choice(len(names), p=w / w.sum()))]
        return seat, name, self.snapshots[name]

    def snapshot(self, model: Policy) -> None:
        self.taken += 1
        name = f"snapshot{self.taken}"
        self.snapshots[name] = copy.deepcopy(model).requires_grad_(False)
        self.rate[name] = [0.5] * len(FACTIONS)
        if len(self.snapshots) > self.cfg.pool_size:
            # esce quello che non serve a nessun seggio: il learner lo batte sempre o mai
            drop = min(self.snapshots, key=lambda n: max(self._weight(n, f) for f in self.factions))
            del self.snapshots[drop], self.rate[drop]

    def _play_opponents(self, step: Callable[[int, int], None]) -> None:
        """Fa muovere gli avversari della league finché in ogni partita decide il learner."""
        while True:
            groups: dict[int, list[int]] = {}
            for i, (g, o) in enumerate(zip(self.games, self.opponent)):
                if o is not None and g.decider != player_of(o[0], self.order[i]):
                    groups.setdefault(id(o[2]), []).append(i)
            if not groups:
                return
            for idx in groups.values():
                opp = self.opponent[idx[0]][2]
                if isinstance(opp, nn.Module):  # snapshot: una forward per tutte le sue partite
                    games = [self.games[i] for i in idx]
                    obs = [g.observe(g.decider) for g in games]
                    logits, _ = opp(*tensors(obs, [g.action_mask() for g in games]))
                    actions = Categorical(logits=logits).sample().tolist()
                else:
                    actions = [opp(self.games[i], self.rng) for i in idx]
                for i, a in zip(idx, actions):
                    step(i, int(a))

    @torch.no_grad()
    def collect(self, model: Policy) -> dict[str, np.ndarray]:
        cfg, games = self.cfg, self.games
        size = cfg.steps * len(games)
        b = {
            "action": np.zeros(size, np.int64), "logp": np.zeros(size, np.float32),
            "value": np.zeros(size, np.float32), "reward": np.zeros(size, np.float32),
            "done": np.zeros(size, bool), "next": np.full(size, -1), "boot": np.zeros(size, np.float32),
            "phi": np.zeros(size, np.float32),
        }
        obs_all, mask_all = [], []
        players = games[0].num_players
        last = [[-1] * players for _ in games]
        # catene da stimare col valore: (partita, giocatore, ultima decisione)
        open_: list[tuple[root_rs.Game, int, int]] = []

        def step(i: int, action: int) -> None:
            g = games[i]
            g.step(action)
            g.resolve_chances()
            self.lengths[i] += 1
            winners = g.winners
            if not winners and self.lengths[i] < cfg.max_decisions:
                return
            for p, k in enumerate(last[i]):  # gli avversari della league non hanno catene
                if k < 0:
                    continue
                if not winners:
                    # troncata: come una catena aperta, non una fine partita
                    open_.append((g, p, k))
                else:
                    b["reward"][k] += outcome(p, winners, players) - b["phi"][k]
                    b["done"][k] = True
            last[i] = [-1] * players
            o = self.opponent[i]
            won = tuple(faction_of(w, self.order[i]) for w in winners) if winners else None
            seat = None if o is None else o[0]
            if o is not None and o[1] in self.rate:  # lo snapshot può essere già uscito dal pool
                r = self.rate[o[1]]
                r[seat] += 0.1 * ((1 / players if won is None else float(seat in won)) - r[seat])
            self.finished.append((won, self.lengths[i], seat))
            (games[i], self.order[i]), self.lengths[i], self.opponent[i] = self._new(), 0, self._draw()

        for t in range(cfg.steps):
            self._play_opponents(step)
            deciders = [g.decider for g in games]
            obs = [g.observe(d) for g, d in zip(games, deciders)]
            masks = [g.action_mask() for g in games]
            logits, value = model(*tensors(obs, masks))
            dist = Categorical(logits=logits)
            action = dist.sample()
            logp = dist.log_prob(action)
            for i, (g, d) in enumerate(zip(games, deciders)):
                j = t * len(games) + i
                b["action"][j], b["logp"][j], b["value"][j] = action[i], logp[i], value[i]
                b["phi"][j] = potential(g, d, cfg.shaping)
                if (k := last[i][d]) >= 0:
                    b["next"][k] = j
                    b["reward"][k] += cfg.gamma * b["phi"][j] - b["phi"][k]
                last[i][d] = j
                step(i, int(action[i]))
            obs_all += obs
            mask_all += masks
        # catene aperte o troncate: valore stimato dal punto di vista di quel giocatore
        open_ += [(games[i], p, k) for i, row in enumerate(last) for p, k in enumerate(row) if k >= 0]
        if open_:
            obs = [g.observe(p) for g, p, _ in open_]
            zero = np.zeros(games[0].action_space_size, np.uint8)
            _, value = model(*tensors(obs, [zero] * len(obs)))
            for (g, p, k), v in zip(open_, value.numpy()):
                b["boot"][k] = v
                b["reward"][k] += cfg.gamma * potential(g, p, cfg.shaping) - b["phi"][k]
        b["adv"], b["ret"] = gae(b["reward"], b["value"], b["next"], b["done"], b["boot"], cfg.gamma, cfg.lam)
        b["clearings"], b["global"], b["mask"] = (t.numpy() for t in tensors(obs_all, mask_all))
        return b


def update(model: Policy, opt: torch.optim.Optimizer, b: dict[str, np.ndarray], cfg: Config,
           ref: Policy | None = None, kl_coef: float = 0.0, value_only: bool = False) -> dict[str, float]:
    t = {k: torch.as_tensor(v) for k, v in b.items() if k in ("clearings", "global", "mask", "action", "logp", "adv", "ret")}
    size = len(b["action"])
    mb = size // cfg.minibatches
    stats: dict[str, list[float]] = {"pg": [], "vf": [], "entropy": [], "kl": [], "clipfrac": []}
    if ref is not None and kl_coef > 0:
        stats["kl_ref"] = []
    # durante il critic warmup blocchiamo tutto tranne la testa di valore per non rovinare la policy BC
    if value_only:
        value_params = {id(p) for m in (model.nets if isinstance(model, FactionNets) else [model]) for p in m.value.parameters()}
        for p in model.parameters():
            p.requires_grad_(id(p) in value_params)
    try:
        for _ in range(cfg.epochs):
            perm = torch.randperm(size)
            for start in range(0, size - mb + 1, mb):
                idx = perm[start:start + mb]
                c_mb, g_mb, m_mb = t["clearings"][idx], t["global"][idx], t["mask"][idx]
                logits, value = model(c_mb, g_mb, m_mb)
                dist = Categorical(logits=logits)
                log_ratio = dist.log_prob(t["action"][idx]) - t["logp"][idx]
                ratio = log_ratio.exp()
                vf = 0.5 * ((value - t["ret"][idx]) ** 2).mean()
                entropy = dist.entropy().mean()
                if value_only:
                    pg = torch.zeros((), dtype=vf.dtype)
                    loss = cfg.vf_coef * vf
                else:
                    adv = normalize_advantages(t["adv"][idx], viewer_faction(g_mb), cfg.faction_adv_norm)
                    pg = torch.max(-adv * ratio, -adv * ratio.clamp(1 - cfg.clip, 1 + cfg.clip)).mean()
                    loss = pg + cfg.vf_coef * vf - cfg.ent_coef * entropy
                    if ref is not None and kl_coef > 0:
                        with torch.no_grad():
                            ref_logits, _ = ref(c_mb, g_mb, m_mb)
                            log_q = torch.log_softmax(ref_logits, dim=-1)
                        log_p = torch.log_softmax(logits, dim=-1)
                        # usa log_softmax diretto sulle sole azioni legali: evita +inf di kl_divergence
                        # quando una probabilità di `ref` va in underflow float32 a 0
                        kl_ref = (log_p.exp() * (log_p - log_q)).masked_fill(~m_mb, 0.0).sum(dim=-1).mean()
                        loss = loss + kl_coef * kl_ref
                        stats["kl_ref"].append(kl_ref.item())
                opt.zero_grad()
                loss.backward()
                # con reti separate, una norma per rete: una globale legherebbe i passi delle fazioni
                for part in model.nets if isinstance(model, FactionNets) else [model]:
                    nn.utils.clip_grad_norm_(part.parameters(), cfg.max_grad_norm)
                opt.step()
                with torch.no_grad():
                    stats["pg"].append(pg.item())
                    stats["vf"].append(vf.item())
                    stats["entropy"].append(entropy.item())
                    stats["kl"].append(((ratio - 1) - log_ratio).mean().item())
                    stats["clipfrac"].append(((ratio - 1).abs() > cfg.clip).float().mean().item())
    finally:
        if value_only:
            for p in model.parameters():
                p.requires_grad_(True)
    return {k: float(np.mean(v)) for k, v in stats.items()}


@torch.no_grad()
def evaluate(model: Policy, cfg: Config, opponent: Opponent = random_opponent, games: int | None = None,
             seed: int = 10**9, record: list[dict] | None = None) -> list[float]:
    """Win-rate della policy (azione più probabile) per fazione in gioco, nell'ordine di
    `cfg.factions`, con `opponent` su tutti gli altri seggi. Il posto del learner nell'ordine di
    turno ruota a ogni partita, le altre fazioni si mescolano; una vittoria in coalizione conta 1,
    una partita troncata 1/N.

    Con `record`, vi aggiunge le prime `cfg.record_games` partite di ogni fazione: il motore è
    deterministico dato il seed, quindi seed, ordine di turno e azioni bastano a rigiocarle."""
    map_json = (DATA / "maps" / f"{cfg.map_name}.json").read_text()
    cards_json = (DATA / "cards" / "base.json").read_text()
    games = games or cfg.eval_games
    factions, rates = playing(cfg), []
    for faction in factions:
        rng, score = np.random.default_rng(seed + faction), 0.0
        for n in range(games):
            others = [int(f) for f in np.random.default_rng(seed + n).permutation([f for f in factions if f != faction])]
            seat = n % len(factions)
            order = others[:seat] + [faction] + others[seat:]
            g = new_game(map_json, cards_json, seed + n, cfg.random_suits, order)
            if isinstance(opponent, root_rs.TuberAi):  # memoria di turno della partita precedente
                opponent.reset()
            steps: list[dict] | None = [] if record is not None and n < cfg.record_games else None
            for _ in range(cfg.max_decisions):
                if g.winner is not None:
                    break
                if g.decider == seat:
                    logits, value = model(*tensors([g.observe(seat)], [g.action_mask()]))
                    action = int(logits.argmax())
                    if steps is not None:
                        probs = torch.softmax(logits[0], -1)
                        top = probs.topk(min(5, int(g.action_mask().sum())))
                        steps.append({"action": action, "learner": True, "value": round(float(value), 4),
                                      "top": [[int(a), round(float(p), 4)] for p, a in zip(*top)]})
                else:
                    action = opponent(g, rng)
                    if steps is not None:
                        steps.append({"action": int(action), "learner": False})
                g.step(action)
                g.resolve_chances()
            score += 1 / len(factions) if g.winner is None else float(seat in g.winners)
            if steps is not None:
                record.append({"map_name": cfg.map_name, "factions": [FACTIONS[f] for f in order],
                               "seed": seed + n, "random_suits": cfg.random_suits, "learner_seat": seat,
                               "opponent": getattr(opponent, "__name__", "opponent"),
                               "winner": g.winner, "winners": g.winners,
                               "vp": [g.vp(p) for p in range(g.num_players)], "steps": steps})
        rates.append(score / games)
    return rates


def train(cfg: Config, out: Path) -> Policy:
    if cfg.threads > 0:
        torch.set_num_threads(cfg.threads)
    torch.manual_seed(cfg.seed)
    play = SelfPlay(cfg)
    model = make_model(play.games[0], cfg)
    ref: Policy | FactionNets | None = None
    if cfg.init_from:
        ckpt = torch.load(Path(cfg.init_from), weights_only=True)
        model.load_state_dict(ckpt["model"])
        ref = copy.deepcopy(model).requires_grad_(False)
        if cfg.bc_opponent:
            play.fixed["bc"] = ref  # type: ignore[assignment]
            play.rate["bc"] = [1.0 / len(play.factions)] * len(FACTIONS)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, eps=1e-5)
    out.mkdir(parents=True, exist_ok=True)
    (out / "games").mkdir(exist_ok=True)
    # totale atteso per tools/training/progress.py (avanzamento ed ETA)
    (out / "progress.json").write_text(json.dumps({"total": cfg.iterations, "unit": "iterazioni"}))
    metrics = (out / "metrics.jsonl").open("w")
    best = -1.0  # miglior seggio peggiore contro Greedy, o media contro la TuberAi
    for it in range(1, cfg.iterations + 1):
        start = time.perf_counter()
        for group in opt.param_groups:  # learning rate che scende linearmente a 0
            group["lr"] = cfg.lr * (1 - (it - 1) / cfg.iterations)
        b = play.collect(model)
        collected = time.perf_counter()
        value_only = it <= cfg.critic_warmup
        kl_cur = cfg.kl_coef * max(0.0, 1.0 - (it - cfg.critic_warmup - 1) / max(cfg.iterations - cfg.critic_warmup, 1)) if not value_only else 0.0
        stats = update(model, opt, b, cfg, ref=ref, kl_coef=kl_cur, value_only=value_only)
        if it % cfg.snapshot_every == 0 and not value_only:
            play.snapshot(model)
        done = play.finished[-400:]
        tie = 1 / len(play.factions)
        # in self-play: quota di partite vinte da ogni fazione (la coalizione conta per entrambi)
        selfplay = [[w is not None and f in w for w, _, s in done if s is None] for f in play.factions]
        wins = [float(np.mean(x)) if x else None for x in selfplay]
        league = [tie if w is None else float(s in w) for w, _, s in done if s is not None]
        by_seat = [[tie if w is None else float(f in w) for w, _, s in done if s == f] for f in play.factions]
        by_seat_mean = [float(np.mean(x)) if x else None for x in by_seat]
        names = [FACTIONS[f].capitalize() for f in play.factions]
        line = (f"it {it:4d} | {len(b['action']) / (collected - start):6.0f} dec/s raccolta, "
                f"{time.perf_counter() - start:5.1f}s | partite {len(play.finished):6d}, "
                f"lunghezza {np.mean([n for _, n, _ in done]) if done else 0:5.0f}, "
                "self-play vince " + " ".join(f"{n} {w or 0:.2f}" for n, w in zip(names, wins)) + ", "
                f"learner vs league {np.mean(league) if league else 0:.2f} ("
                + ", ".join(f"{n} {m or 0:.2f} su {len(x)}" for n, m, x in zip(names, by_seat_mean, by_seat))
                + ") | " + " ".join(f"{k} {v:.3f}" for k, v in stats.items()))
        row = {"iteration": it, "seconds": time.perf_counter() - start,
               "decisions_per_s": len(b["action"]) / (collected - start), "games": len(play.finished),
               "length": float(np.mean([n for _, n, _ in done])) if done else None,
               "selfplay_marquise": wins[play.factions.index(0)] if 0 in play.factions else None,
               "selfplay_wins": wins,
               "learner_vs_league": float(np.mean(league)) if league else None,
               "league_by_seat": by_seat_mean,
               "pool": len(play.snapshots), **stats}
        if it % cfg.eval_every == 0 or it == cfg.iterations:
            recorded: list[dict] = []
            # seed diversi da quelli di `evaluate` per il giudizio finale: scegliere `best.pt` su
            # quelle partite gonfierebbe il risultato
            rates = evaluate(model, cfg, greedy_bot, seed=2 * 10**9, record=recorded)
            line += " | vs greedy: " + ", ".join(f"{n} {r:.2f}" for n, r in zip(names, rates))
            row["vs_greedy"] = rates
            score = min(rates)
            if cfg.tuber_opponent:
                tuber = evaluate(model, cfg, root_rs.TuberAi(cfg.tuber_opponent, seed=cfg.seed), seed=2 * 10**9)
                line += " | vs tuber: " + ", ".join(f"{n} {r:.2f}" for n, r in zip(names, tuber))
                row["vs_tuber"] = tuber
                score = float(np.mean(tuber))
            for k, game in enumerate(recorded):
                (out / "games" / f"it{it:05d}_{k}.json").write_text(json.dumps(game))
            ckpt = {"model": model.state_dict(), "config": asdict(cfg), "iteration": it}
            torch.save(ckpt, out / "latest.pt")
            if score > best:
                best = score
                torch.save(ckpt, out / "best.pt")
        if it % cfg.save_every == 0:
            torch.save({"model": model.state_dict(), "config": asdict(cfg), "iteration": it}, out / f"it{it:05d}.pt")
        metrics.write(json.dumps(row) + "\n")
        metrics.flush()
        print(line, flush=True)
    metrics.close()
    return model


def load(path: Path) -> tuple[Policy, Config]:
    ckpt = torch.load(path, weights_only=True)
    raw = {k: v for k, v in ckpt["config"].items() if k in Config.__dataclass_fields__}
    cfg = Config(**raw)
    model = make_model(SelfPlay(Config(**{**raw, "envs": 1})).games[0], cfg)
    model.load_state_dict(ckpt["model"])
    return model, cfg


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for name, field in Config.__dataclass_fields__.items():
        flag = f"--{name.replace('_', '-')}"
        if isinstance(field.default, bool):
            parser.add_argument(flag, action=argparse.BooleanOptionalAction, default=field.default)
        else:
            parser.add_argument(flag, type=type(field.default), default=field.default)
    parser.add_argument("--out", type=Path, default=None)
    args = vars(parser.parse_args())
    out = args.pop("out") or ROOT / "checkpoints" / f"ppo_seed{args['seed']}"
    train(Config(**args), out)
