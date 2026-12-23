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

Dieci fazioni (T4.11): con `Config.players` ogni partita sorteggia quanti giocano e con quali fazioni, fra
i tavoli che la Law consiglia (5.2).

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
import itertools
import json
import multiprocessing
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, replace
from multiprocessing.connection import Connection
from pathlib import Path

import numpy as np
import root_rs
import torch
import torch.nn as nn
from torch.distributions import Categorical

from rl.baselines import greedy_bot
from rl.env import DATA
from rl.layout import adapt_state, current_layout

# ordine dell'enum `Faction` del motore: l'indice è quello del one-hot nell'osservazione
FACTIONS = ("marquise", "eyrie", "alliance", "vagabond")
# le espansioni in coda: gli indici delle fazioni base restano gli stessi
ALL_FACTIONS = (*FACTIONS, "lizard", "riverfolk", "duchy", "corvid", "hundreds", "keepers")
# Law 5.2: Portata di ogni fazione (nell'ordine di ALL_FACTIONS) e somma minima consigliata per giocatori
REACH = (10, 7, 3, 5, 2, 5, 8, 3, 9, 8)
MIN_REACH = {2: 17, 3: 18, 4: 21, 5: 25}
# Law 5: più di quattro fazioni che partono da un angolo vogliono l'Advanced Setup, che il motore non ha
CORNER_FACTIONS = {ALL_FACTIONS.index(f) for f in ("marquise", "eyrie", "lizard", "duchy", "hundreds", "keepers")}
ROOT = Path(__file__).resolve().parent.parent


@dataclass
class Config:
    map_name: str = "fall"
    # T4.4: se impostato (es. "fall,winter,lake,mountain"), addestra e valuta su tutte le mappe
    maps: str = ""
    factions: str = ",".join(FACTIONS)  # fazioni in gioco, separate da virgole
    # T4.11: quanti giocano (es. "4,5", scelto a caso a ogni partita); le fazioni al tavolo si sorteggiano
    # fra quelle di `factions` con la Portata consigliata (Law 5.2). Vuoto: giocano sempre tutte
    players: str = ""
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
    arch: str = "v1"  # "v1" (Policy) | "v2" (PolicyV2 residuale + LayerNorm + FiLM, T4.4)
    gnn_rounds: int = 2  # default 2 per compatibilità v1; i run v2 passano --gnn-rounds 4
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
    # euristica `tuber-canis` (root-ai) come avversario: livello ("hard", "medium", "easy",
    # "hard_med", "mix") o "" per non usarla; con un livello, `best.pt` si sceglie sulla media
    # delle fazioni contro di lei (o media con BC se attivo) invece che su Greedy
    tuber_opponent: str = ""
    tuber_share: float = 0.5  # quota delle partite di league contro la TuberAi
    # estensioni per league mista e training specialistico per fazione
    bc_checkpoint: str = ""  # checkpoint BC dedicato (anche in fine-tuning da PPO)
    bc_share: float = 0.0  # quota dedicata di partite/seggi contro il clone BC
    extra_opponent: str = ""  # checkpoint avversario forte congelato aggiuntivo (es. v15)
    extra_share: float = 0.0  # quota dedicata contro `extra_opponent`
    mixed_opponents: bool = False  # campiona ogni seggio non-learner indipendentemente
    # T4.11: anche tavoli di soli Random e di soli Greedy (`LADDER`), oltre a quelli di league. Ogni fazione gioca
    # più spesso il tipo di tavolo dove il suo esito è più incerto: chi perde sempre non impara niente
    ladder: bool = False
    skip_forced: bool = False  # T4.11: le decisioni con una sola mossa legale si giocano senza metterle fra i dati
    train_factions: str = ""  # se impostato (es. "vagabond"), il learner gioca solo queste fazioni
    lr_min_frac: float = 0.0  # frazione minima del LR a fine run (0 = scende linearmente a 0)
    kl_decay_iters: int = 0  # se > 0, l'ancora KL decade a 0 in questo numero di iterazioni
    # Law 9.3.1 / ADSET: assegna casualmente uno dei 9 personaggi del Vagabondo al setup
    # (evita il collasso su Arbiter) e in valutazione ruota su tutti e 9
    random_vagabond_character: bool = False
    # con `random_vagabond_character`, campiona più spesso i personaggi con win-rate più basso
    vagabond_char_pfsp: bool = False
    threads: int = 0  # 0 = default PyTorch; utile limitare con più processi in parallelo
    workers: int = 0  # T4.11: processi che raccolgono le partite, `envs` divise fra loro; 0 = in questo
    # T4.11, con `workers`: si raccoglie il blocco dopo mentre si aggiorna la rete, quindi con i pesi di un
    # aggiornamento prima; il rapporto di PPO è già rispetto a chi ha giocato
    overlap: bool = False
    # device per `update()` ("cpu" | "auto", con auto = cuda -> mps -> cpu); raccolta/eval restano su CPU
    update_device: str = "cpu"
    # T4.10: punti Simpatia del gioco digitale invece della plancia (Law 8.4.2.III), per i
    # checkpoint da confrontare con le IA del gioco; al tavolo resta la Law
    digital_sympathy_vp: bool = False


def resolve_update_device(spec: str) -> torch.device:
    """Risolve `--update-device` (`cpu` oppure `auto` con priorità `cuda -> mps -> cpu`)."""
    if spec == "cpu":
        return torch.device("cpu")
    if spec == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    raise ValueError(f"update_device non valido: {spec!r} (valori ammessi: 'cpu', 'auto')")


def _sync_cpu_model(src: nn.Module, dst_cpu: nn.Module) -> None:
    """Sincronizza i pesi dal modello di training (`src`, es. MPS/CUDA) alla copia CPU."""
    dst_cpu.load_state_dict({k: v.detach().cpu() for k, v in src.state_dict().items()})


def playing(cfg: Config) -> list[int]:
    """Indici in ALL_FACTIONS delle fazioni in gioco."""
    return [ALL_FACTIONS.index(f) for f in cfg.factions.split(",")]


def tables(cfg: Config) -> list[list[tuple[int, ...]]]:
    """Per ogni numero di giocatori, i tavoli (fazioni in ordine crescente) fra cui sorteggiare."""
    factions = playing(cfg)
    if not cfg.players:
        return [[tuple(factions)]]
    groups = []
    for n in map(int, cfg.players.split(",")):
        # Law 5.2: la Portata delle fazioni al tavolo deve arrivare alla somma consigliata
        group = [t for t in itertools.combinations(sorted(factions), n)
                 if sum(REACH[f] for f in t) >= MIN_REACH[n] and len(CORNER_FACTIONS & set(t)) <= 4]
        if not group:
            raise ValueError(f"nessun tavolo da {n} con {cfg.factions} ha la Portata consigliata (Law 5.2)")
        groups.append(group)
    return groups


def active_maps(cfg: Config) -> list[str]:
    """Elenco ordinato e validato delle mappe di training/valutazione (`cfg.maps` o `[cfg.map_name]`)."""
    raw = [m.strip() for m in cfg.maps.split(",") if m.strip()] if cfg.maps.strip() else [cfg.map_name]
    seen: list[str] = []
    for m in raw:
        if not (DATA / "maps" / f"{m}.json").is_file():
            raise ValueError(f"mappa sconosciuta: {m!r}")
        if m not in seen:
            seen.append(m)
    return seen


def new_game(map_json: str, cards_json: str, seed: int, random_suits: bool = False,
             order: Sequence[int] = tuple(range(len(FACTIONS))),
             digital_sympathy_vp: bool = False) -> root_rs.Game:
    """`order` sono gli indici in ALL_FACTIONS in ordine di turno: il giocatore `p` del motore ha la
    fazione `order[p]`."""
    game = root_rs.Game(map_json, cards_json, [ALL_FACTIONS[f] for f in order], seed, random_suits,
                        digital_sympathy_vp=digital_sympathy_vp)
    game.resolve_chances()
    return game


def vagabond_character_actions(game: root_rs.Game) -> tuple[list[int], list[str]]:
    """Indici e nomi dei personaggi del Vagabondo nello spazio delle azioni (Law 9.3.1)."""
    pairs = [(i, n.split(":")[1]) for i, n in enumerate(game.action_names) if n.startswith("character:")]
    return [i for i, _ in pairs], [n for _, n in pairs]


def _resolve_vagabond_character(
    game: root_rs.Game,
    char_actions: Sequence[int],
    target_idx: int,
    rng: np.random.Generator,
    steps: list[dict] | None = None,
) -> None:
    """Se la decisione pendente è `Step::VagabondCharacter` (Law 9.3.1), applica il personaggio
    assegnato (o uno legale a caso con due Vagabondi) e risolve eventuali chance node. Le azioni
    applicate vanno anche in `steps`, il record di `evaluate`, che senza non si rigioca."""
    if not char_actions:
        return
    lo, hi = char_actions[0], char_actions[-1] + 1
    while game.winner is None:
        mask = game.action_mask()
        if not mask[lo:hi].any():
            return
        target = char_actions[target_idx]
        if mask[target]:
            act = target
        else:
            legal = [c for c in char_actions if mask[c]]
            act = int(rng.choice(legal))
        game.step(act)
        game.resolve_chances()
        if steps is not None:
            steps.append({"action": act, "learner": False})


def player_of(faction: int, order: Sequence[int]) -> int:
    return list(order).index(faction)


def faction_of(player: int, order: Sequence[int]) -> int:
    return order[player]


def outcome(player: int, winners: Sequence[int], players: int) -> float:
    """Ricompensa finale a somma zero: +1 diviso fra i k vincitori (Law 9.2.8: il Vagabondo in
    coalizione vince col partner), -1 diviso fra gli N-k sconfitti."""
    return 1.0 / len(winners) if player in winners else -1.0 / (players - len(winners))


# colonna di ogni fazione nel blocco di chi osserva: dopo il flag di presenza c'è il one-hot del motore,
# che fra le fazioni base e le espansioni tiene `Generic`
FACTION_COLUMNS = [1, 2, 3, 4, 6, 7, 8, 9, 10, 11]


def viewer_faction(global_: torch.Tensor) -> torch.Tensor:
    """Fazione di chi osserva (indice in ALL_FACTIONS), letta dall'osservazione: `observe` in encoding.rs
    mette per primo il blocco di chi guarda."""
    return global_[:, FACTION_COLUMNS].argmax(-1)


def normalize_advantages(adv: torch.Tensor, faction: torch.Tensor, by_faction: bool) -> torch.Tensor:
    if not by_faction:
        return (adv - adv.mean()) / (adv.std() + 1e-8)
    out = adv.clone()
    for f in range(len(ALL_FACTIONS)):
        sel = faction == f
        if sel.sum() > 1:  # con un solo campione la deviazione standard non è definita
            out[sel] = (adv[sel] - adv[sel].mean()) / (adv[sel].std() + 1e-8)
    return out


# Canali d'arco: Policy v1 resta a 2 (retro-compatibilità con i checkpoint esistenti);
# PolicyV2 usa tutti i 4 canali esposti dal motore (`Game.EDGE_CHANNELS`, T4.4).
V1_EDGE_CHANNELS = 2
V2_EDGE_CHANNELS = root_rs.Game.EDGE_CHANNELS


def model_state(ckpt: dict[str, Any]) -> dict[str, torch.Tensor]:
    """Pesi di un checkpoint per il motore installato: senza i vecchi buffer `adj` (checkpoint v1
    precedenti alla Fase 4) e adattati per nome se la codifica è cresciuta (`rl/layout.py`)."""
    state = {k: v for k, v in ckpt["model"].items() if k != "adj" and not k.endswith(".adj")}
    return adapt_state(state, ckpt.get("layout"))


def checkpoint(model: nn.Module, cfg: Config, iteration: int) -> dict[str, Any]:
    return {"model": model.state_dict(), "config": asdict(cfg), "iteration": iteration,
            "layout": current_layout()}


class Policy(nn.Module):
    """Con `heads > 1`, una testa per fazione (scelta da `viewer_faction`) sopra un tronco condiviso."""

    def __init__(self, global_features: int, n_actions: int, channels: int, hidden: int, rounds: int = 2,
                 heads: int = 1):
        super().__init__()
        self.embed = nn.Linear(root_rs.Game.CLEARING_FEATURES, hidden)
        self.own = nn.ModuleList(nn.Linear(hidden, hidden) for _ in range(rounds))
        self.near = nn.ModuleList(
            nn.ModuleList(nn.Linear(hidden, hidden, bias=False) for _ in range(channels)) for _ in range(rounds)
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

    def forward(self, clearings: torch.Tensor, global_: torch.Tensor, mask: torch.Tensor, adj: torch.Tensor):
        """`adj` (`batch × canali × nodi × nodi`) è l'adiacenza di ogni campione (`Game.adjacency`):
        cambia a metà partita quando si apre un sentiero (Law M.4.3) e da una mappa all'altra.
        Per retro-compatibilità con i checkpoint v1 (2 canali) legge i primi `len(self.near[0])` canali."""
        n_ch = len(self.near[0])
        assert adj.ndim == 4 and adj.shape[1] >= n_ch, (
            f"Policy richiede adj (B, >={n_ch}, N, N), ricevuto {tuple(adj.shape)}"
        )
        a_norm = adj[:, :n_ch].to(dtype=clearings.dtype)
        a_norm = a_norm / a_norm.sum(-1, keepdim=True).clamp(min=1)
        h = torch.relu(self.embed(clearings))
        for own, near in zip(self.own, self.near):
            h = torch.relu(own(h) + sum(lin(torch.bmm(a_norm[:, k], h)) for k, lin in enumerate(near)))
        z = self.trunk(torch.cat([h.mean(1), h.amax(1), self.glob(global_)], -1))
        hz = torch.cat([h, z.unsqueeze(1).expand(-1, h.shape[1], -1)], -1)
        # tutte le teste su tutto il batch, poi per ogni riga quella della sua fazione
        rows = torch.arange(len(z), device=z.device)
        head = viewer_faction(global_) if len(self.value) > 1 else torch.zeros_like(rows)
        per_clearing = torch.stack([m(hz).squeeze(-1) for m in self.clearing_logit], 1)[rows, head]
        logits = torch.stack([m(z) for m in self.logits], 1)[rows, head]
        value = torch.stack([m(z).squeeze(-1) for m in self.value], 1)[rows, head]
        c, n = root_rs.Game.CLEARING_ACTIONS, root_rs.Game.MAX_NODES
        logits = torch.cat([logits[:, :c], per_clearing, logits[:, c + n:]], -1)
        return logits.masked_fill(~mask, -1e9), value


class PolicyV2(nn.Module):
    """GNN residuale con LayerNorm, condizionamento FiLM dal contesto globale e pooling mascherato
    (T4.4, rete condivisa). Usa sempre `V2_EDGE_CHANNELS = 4` canali d'arco passati per campione;
    fuori dai blocchi GNN (`glob`, `trunk`, teste) mantiene `ReLU` come `Policy` v1."""

    def __init__(self, global_features: int, n_actions: int, hidden: int, rounds: int = 4):
        super().__init__()
        self.embed = nn.Sequential(
            nn.Linear(root_rs.Game.CLEARING_FEATURES, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )
        self.glob = nn.Sequential(nn.Linear(global_features, 2 * hidden), nn.ReLU())
        self.own = nn.ModuleList(nn.Linear(hidden, hidden) for _ in range(rounds))
        self.near = nn.ModuleList(
            nn.ModuleList(nn.Linear(hidden, hidden, bias=False) for _ in range(V2_EDGE_CHANNELS))
            for _ in range(rounds)
        )
        # Canali extra (sentieri chiusi e fiumi/lago) a zero: su Autunno restano nulli, su Lago e
        # Montagna partono senza perturbazioni casuali e ricevono gradiente pieno allo step 1.
        for round_near in self.near:
            for ch in range(2, V2_EDGE_CHANNELS):
                nn.init.zeros_(round_near[ch].weight)
        self.norm = nn.ModuleList(nn.LayerNorm(hidden) for _ in range(rounds))
        self.film = nn.ModuleList(nn.Linear(2 * hidden, 2 * hidden) for _ in range(rounds))
        # Inizializzazione identità per FiLM: allo step 0 (1 + gamma) = 1 e beta = 0.
        for film in self.film:
            nn.init.zeros_(film.weight)
            nn.init.zeros_(film.bias)
        self.trunk = nn.Sequential(
            nn.Linear(4 * hidden, 2 * hidden), nn.ReLU(), nn.Linear(2 * hidden, 2 * hidden), nn.ReLU()
        )
        self.logits = nn.Linear(2 * hidden, n_actions)
        # Non lineare (PLAN.md §3.1): evita che il contributo globale si cancelli nel softmax.
        self.clearing_logit = nn.Sequential(nn.Linear(3 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        # Nome `self.value` richiesto da `update(..., value_only=True)` per il `critic_warmup`.
        self.value = nn.Linear(2 * hidden, 1)

    def encode_nodes(
        self,
        clearings: torch.Tensor,
        global_: torch.Tensor,
        adj: torch.Tensor,
        return_trace: bool = False,
    ):
        assert adj.ndim == 4 and adj.shape[1] == V2_EDGE_CHANNELS, (
            f"PolicyV2 richiede adj (B, {V2_EDGE_CHANNELS}, N, N), ricevuto {tuple(adj.shape)}"
        )
        adj_t = adj.to(dtype=clearings.dtype)
        a_norm = adj_t / adj_t.sum(-1, keepdim=True).clamp(min=1)
        valid = clearings.abs().sum(-1) > 0
        vf = valid.unsqueeze(-1).to(clearings.dtype)
        g_emb = self.glob(global_)
        h = self.embed(clearings) * vf
        trace = [h] if return_trace else None
        for own, near, norm, film in zip(self.own, self.near, self.norm, self.film):
            msg = own(h)
            for ch, lin in enumerate(near):
                msg = msg + lin(torch.bmm(a_norm[:, ch], h))
            gamma, beta = film(g_emb).chunk(2, dim=-1)
            h_new = norm(msg) * (1.0 + gamma.unsqueeze(1)) + beta.unsqueeze(1)
            h = (h + torch.nn.functional.silu(h_new)) * vf
            if trace is not None:
                trace.append(h)
        h_mean = h.sum(1) / vf.sum(1).clamp(min=1)
        h_max = h.masked_fill(~valid.unsqueeze(-1), -1e9).amax(1)
        h_max = h_max.masked_fill(~valid.any(1, keepdim=True), 0.0)
        if trace is not None:
            return h, valid, h_mean, h_max, g_emb, trace
        return h, valid, h_mean, h_max, g_emb

    def forward(
        self,
        clearings: torch.Tensor,
        global_: torch.Tensor,
        mask: torch.Tensor,
        adj: torch.Tensor,
    ):
        h, _, h_mean, h_max, g_emb = self.encode_nodes(clearings, global_, adj)
        z = self.trunk(torch.cat([h_mean, h_max, g_emb], -1))
        hz = torch.cat([h, z.unsqueeze(1).expand(-1, h.shape[1], -1)], -1)
        per_clearing = self.clearing_logit(hz).squeeze(-1)
        logits = self.logits(z)
        value = self.value(z).squeeze(-1)
        c, n = root_rs.Game.CLEARING_ACTIONS, root_rs.Game.MAX_NODES
        logits = torch.cat([logits[:, :c], per_clearing, logits[:, c + n:]], -1)
        return logits.masked_fill(~mask, -1e9), value


def make_policy(
    game: root_rs.Game,
    hidden: int,
    heads: int = 1,
    rounds: int = 2,
    channels: int = V1_EDGE_CHANNELS,
) -> Policy:
    return Policy(game.global_features, game.action_space_size, channels, hidden,
                  rounds=rounds, heads=heads)


class FactionNets(nn.Module):
    """Una `Policy` indipendente per fazione; ogni riga del batch passa solo da quella della fazione
    di chi osserva (`viewer_faction`)."""

    def __init__(self, nets: list[Policy]):
        super().__init__()
        self.nets = nn.ModuleList(nets)

    def forward(self, clearings: torch.Tensor, global_: torch.Tensor, mask: torch.Tensor, adj: torch.Tensor):
        faction = viewer_faction(global_)
        logits, value = clearings.new_empty(mask.shape), clearings.new_empty(len(mask))
        for f, net in enumerate(self.nets):
            sel = faction == f
            if sel.any():
                logits[sel], value[sel] = net(clearings[sel], global_[sel], mask[sel], adj[sel])
        return logits, value


def make_model(game: root_rs.Game, cfg: Config) -> Policy | PolicyV2 | FactionNets:
    assert not (cfg.faction_heads and cfg.faction_nets), "faction_heads e faction_nets si escludono"
    assert not (cfg.faction_heads or cfg.faction_nets) or max(playing(cfg)) < len(FACTIONS), (
        "faction_heads e faction_nets coprono solo le quattro fazioni base"
    )
    if cfg.arch == "v2":
        assert not (cfg.faction_heads or cfg.faction_nets), (
            "PolicyV2 supporta solo la rete condivisa (T4.6)"
        )
        return PolicyV2(
            game.global_features,
            game.action_space_size,
            cfg.hidden,
            rounds=cfg.gnn_rounds,
        )
    assert cfg.arch == "v1", f"architettura sconosciuta: {cfg.arch}"
    if cfg.faction_nets:
        return FactionNets([make_policy(game, cfg.hidden, rounds=cfg.gnn_rounds) for _ in FACTIONS])
    return make_policy(game, cfg.hidden, len(FACTIONS) if cfg.faction_heads else 1, rounds=cfg.gnn_rounds)


def potential(game: root_rs.Game, player: int, coef: float) -> float:
    # Law 3.3.1: chi ha attivato un Dominio esce dal tracciato VP (non penalizzare l'attivazione).
    # Law 9.2.8: in Coalizione il Vagabondo vince con i VP del partner.
    if game.has_dominance(player):
        return 0.0
    partner = game.coalition_partner(player)
    my_vp = game.vp(partner) if partner is not None else game.vp(player)
    others = [
        game.vp(p)
        for p in range(game.num_players)
        if p != player and p != partner and not game.has_dominance(p)
    ]
    best_other = max(others) if others else 0
    return coef * (my_vp - best_other) / 30.0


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


def tensors(obs: list, masks: list, adjs: list):
    clearings = torch.as_tensor(np.stack([o[0] for o in obs]))
    global_ = torch.as_tensor(np.stack([o[1] for o in obs]))
    adj = torch.as_tensor(np.stack(adjs), dtype=torch.float32)
    return clearings, global_, torch.as_tensor(np.stack(masks)).bool(), adj


Opponent = Callable[[root_rs.Game, np.random.Generator], int]
# i tipi di tavolo di `Config.ladder`, dal più facile, e chi siede a tutti gli altri posti (None: la league)
LADDER = {"all_random": "random", "all_greedy": "greedy", "league": None}


def random_opponent(game: root_rs.Game, rng: np.random.Generator) -> int:
    return int(rng.choice(np.flatnonzero(game.action_mask())))


def only_move(game: root_rs.Game, rng: np.random.Generator) -> int:
    return int(np.flatnonzero(game.action_mask())[0])


class SelfPlay:
    """Partite parallele in self-play o contro il pool della league; raccoglie `steps` decisioni
    del learner per partita."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.map_names = active_maps(cfg)
        self.maps_json = {m: (DATA / "maps" / f"{m}.json").read_text() for m in self.map_names}
        self.map_json = self.maps_json[self.map_names[0]]
        self.cards_json = (DATA / "cards" / "base.json").read_text()
        self.rng = np.random.default_rng(cfg.seed)
        self.factions = playing(cfg)
        self.train_factions = (
            [ALL_FACTIONS.index(f.strip()) for f in cfg.train_factions.split(",") if f.strip()]
            if cfg.train_factions
            else list(self.factions)
        )
        # solo tavoli dove il learner ha una fazione da allenare
        self.tables = [[t for t in group if set(t) & set(self.train_factions)] for group in tables(cfg)]
        self.fixed: dict[str, Opponent] = {"random": random_opponent, "greedy": greedy_bot}
        self.snapshots: dict[str, Policy] = {}
        self.bc_model: Policy | FactionNets | None = None
        self.extra_model: Policy | FactionNets | None = None
        # win-rate del learner contro ogni avversario (media mobile), per fazione del learner
        # (indice in ALL_FACTIONS)
        self.rate: dict[str, list[float]] = {name: [0.5] * len(ALL_FACTIONS) for name in self.fixed}
        if cfg.tuber_opponent:
            self.rate["tuber"] = [0.5] * len(ALL_FACTIONS)
        if cfg.ladder:
            self.rate.update({kind: [0.5] * len(ALL_FACTIONS) for kind in LADDER})
        self.taken = 0
        self._spawned = 0
        probe = new_game(self.map_json, self.cards_json, 0, cfg.random_suits, self.tables[0][0])
        self.char_actions, self.char_names = vagabond_character_actions(probe)
        self.char_rate: list[float] = [0.5] * len(self.char_actions)
        started = [self._new() for _ in range(cfg.envs)]
        self.games = [g for g, _, _, _ in started]
        self.order = [o for _, o, _, _ in started]  # fazioni in ordine di turno in ogni partita
        self.vag_char = [c for _, _, c, _ in started]  # personaggio Vagabondo assegnato (Law 9.3.1)
        self.game_map = [m for _, _, _, m in started]
        # (fazione del learner, nome, avversario unico o dict[fazione -> (nome, opp)]) o None per self-play
        self.opponent: list[tuple[int, str, Any] | None] = self._draw_all()
        self.lengths = [0] * cfg.envs
        # (fazioni vincitrici o None se troncata, decisioni, fazione del learner o None in self-play, tavolo)
        self.finished: list[tuple[tuple[int, ...] | None, int, int | None, tuple[int, ...]]] = []

    def _draw_vagabond_character(self) -> int:
        """Indice in `self.char_actions` per il prossimo Vagabondo: uniforme o PFSP sui personaggi
        più deboli quando `vagabond_char_pfsp` è attivo."""
        n = len(self.char_actions)
        if not self.cfg.vagabond_char_pfsp:
            return int(self.rng.integers(n))
        behind = np.array([1.0 - r for r in self.char_rate], dtype=np.float64)
        share = np.clip(behind / max(behind.sum(), 1e-9), 0.5 / n, 2.0 / n)
        return int(self.rng.choice(n, p=share / share.sum()))

    def _draw_table(self) -> tuple[int, ...]:
        """Fazioni della prossima partita: prima quanti giocano, poi quali."""
        if not self.cfg.players:  # un tavolo solo: lo stream RNG resta quello di prima
            return self.tables[0][0]
        group = self.tables[int(self.rng.integers(len(self.tables)))]
        return group[int(self.rng.integers(len(group)))]

    def _new(self) -> tuple[root_rs.Game, tuple[int, ...], int, str]:
        # Campionamento bilanciato fra le mappe attive senza alterare lo stream RNG a mappa singola
        map_name = self.map_names[self._spawned % len(self.map_names)]
        self._spawned += 1
        # Law 5.1.1: chi gioca per primo si sceglie a caso; anche i posti al tavolo sono casuali
        order = tuple(int(f) for f in self.rng.permutation(self._draw_table()))
        seed = int(self.rng.integers(2**63))
        game = new_game(self.maps_json[map_name], self.cards_json, seed, self.cfg.random_suits, order,
                        self.cfg.digital_sympathy_vp)
        vag_char = 0
        if self.cfg.random_vagabond_character:
            vag_char = self._draw_vagabond_character()
            _resolve_vagabond_character(game, self.char_actions, vag_char, self.rng)
        return game, order, vag_char, map_name

    def _weight(self, name: str, seat: int) -> float:
        """Peso PFSP (Vinyals et al. 2019): massimo dove il learner vince metà delle volte."""
        p = self.rate[name][seat]
        return p * (1 - p) + 0.01

    def _draw_tuber(self) -> root_rs.TuberAi:
        spec = self.cfg.tuber_opponent
        if spec == "mix":
            lv = str(self.rng.choice(("hard", "medium", "easy"), p=(0.50, 0.35, 0.15)))
        elif spec == "hard_med":
            lv = "hard" if self.rng.random() < 0.5 else "medium"
        else:
            lv = spec
        return root_rs.TuberAi(lv, seed=int(self.rng.integers(2**63)))

    def _draw_one_opponent(self, seat: int, map_name: str,
                           plays: Sequence[int]) -> tuple[str, Opponent | Policy | FactionNets]:
        """Avversario del learner `seat` per le fazioni `plays`."""
        # BC-v2 e TuberAi sanno giocare solo le fazioni base
        base = all(f < len(FACTIONS) for f in plays)
        # BC-v2 è allenato solo su Autunno (T4.4): sulle altre mappe `bc_share` si salta
        # rinormalizzando la massa residua su `extra`, `tuber` e pool PFSP/fixed.
        has_bc_share = self.bc_model is not None and self.cfg.bc_share > 0
        allow_bc = has_bc_share and map_name == "fall" and base
        if has_bc_share and not allow_bc:
            scale = max(1.0 - self.cfg.bc_share, 0.0)
            u = self.rng.random() * scale if scale > 0.0 else 1.0
        else:
            u = self.rng.random()
        acc = 0.0
        if allow_bc:
            acc += self.cfg.bc_share
            if u < acc:
                return "bc", self.bc_model  # type: ignore[return-value]
        if self.extra_model is not None and self.cfg.extra_share > 0:
            acc += self.cfg.extra_share
            if u < acc:
                return "extra", self.extra_model
        if self.cfg.tuber_opponent and self.cfg.tuber_share > 0 and base:
            acc += self.cfg.tuber_share
            if u < acc:
                return "tuber", self._draw_tuber()
        if not self.snapshots or self.rng.random() < self.cfg.fixed_share:
            fixed_names = [n for n in self.fixed if map_name == "fall" or n != "bc"]
            name = fixed_names[int(self.rng.integers(len(fixed_names)))]
            return name, self.fixed[name]
        names = list(self.snapshots)
        w = np.array([self._weight(n, seat) for n in names])
        name = names[int(self.rng.choice(len(names), p=w / w.sum()))]
        return name, self.snapshots[name]

    def _draw_all(self) -> list[tuple[int, str, Any] | None]:
        return [self._draw(m, o) for m, o in zip(self.game_map, self.order)]

    def _draw(self, map_name: str = "fall", table: Sequence[int] | None = None) -> tuple[int, str, Any] | None:
        """Avversario per una nuova partita fra le fazioni di `table` (di default tutte), o None per il
        self-play. Il learner siede più spesso sul seggio dove vince meno; una quota fissa delle partite va
        comunque a Random e Greedy."""
        # Con `train_factions` ristretto, tutte le partite sono in league così il learner addestra
        # solo le fazioni richieste
        if not self.cfg.train_factions and self.rng.random() >= self.cfg.league:
            return None
        seated = [f for f in self.factions if table is None or f in table]
        cands = [f for f in self.train_factions if f in seated]
        n = len(cands)
        if n == 1:
            seat = cands[0]
        else:
            behind = np.array([1 - np.mean([r[f] for r in self.rate.values()]) for f in cands])
            # ogni fazione fra 0,4/N e 1,6/N delle partite (con 2 fazioni: fra il 20% e l'80%)
            share = np.clip(behind / max(behind.sum(), 1e-9), 0.4 / n, 1.6 / n)
            seat = cands[int(self.rng.choice(n, p=share / share.sum()))]
        others = [f for f in seated if f != seat]
        if self.cfg.ladder:
            w = np.array([self._weight(kind, seat) for kind in LADDER])
            kind = list(LADDER)[int(self.rng.choice(len(w), p=w / w.sum()))]
            if (name := LADDER[kind]) is not None:
                return seat, kind, {f: (name, self.fixed[name]) for f in others}
            return seat, kind, {f: self._draw_one_opponent(seat, map_name, [f]) for f in others}
        if self.cfg.mixed_opponents:
            return seat, "mixed", {f: self._draw_one_opponent(seat, map_name, [f]) for f in others}
        name, opp = self._draw_one_opponent(seat, map_name, others)
        return seat, name, opp

    def snapshot(self, model: Policy) -> None:
        self.taken += 1
        name = f"snapshot{self.taken}"
        self.snapshots[name] = copy.deepcopy(model).requires_grad_(False)
        self.rate[name] = [0.5] * len(ALL_FACTIONS)
        if len(self.snapshots) > self.cfg.pool_size:
            # esce quello che non serve a nessun seggio: il learner lo batte sempre o mai
            drop = min(self.snapshots, key=lambda n: max(self._weight(n, f) for f in self.factions))
            del self.snapshots[drop], self.rate[drop]

    def _play_opponents(self, step: Callable[[int, int], None]) -> None:
        """Fa muovere gli avversari della league finché in ogni partita decide il learner (con `skip_forced`,
        finché ha una scelta vera)."""
        while True:
            groups: dict[int, tuple[Any, list[int]]] = {}
            for i, (g, o) in enumerate(zip(self.games, self.opponent)):
                if o is None or g.decider == player_of(o[0], self.order[i]):
                    if not self.cfg.skip_forced or np.count_nonzero(g.action_mask()) > 1:
                        continue
                    opp = only_move
                elif isinstance(o[2], dict):
                    opp = o[2][faction_of(g.decider, self.order[i])][1]
                else:
                    opp = o[2]
                entry = groups.get(id(opp))
                if entry is None:
                    groups[id(opp)] = (opp, [i])
                else:
                    entry[1].append(i)
            if not groups:
                return
            for opp, idx in groups.values():
                if isinstance(opp, nn.Module):  # snapshot/BC/extra: una forward per tutte le sue partite
                    games = [self.games[i] for i in idx]
                    obs = [g.observe(g.decider) for g in games]
                    logits, _ = opp(*tensors(obs, [g.action_mask() for g in games], [g.adjacency() for g in games]))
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
            "phi": np.zeros(size, np.float32), "adj_index": np.zeros(size, np.int64),
        }
        obs_all, mask_all = [], []
        # deduplica le matrici di adiacenza nel batch: poche distinte anche su 4 mappe + sentieri aperti
        adj_table: list[np.ndarray] = []
        adj_ids: dict[bytes, int] = {}
        last = [[-1] * g.num_players for g in games]
        # catene da stimare col valore: (partita, giocatore, ultima decisione)
        open_: list[tuple[root_rs.Game, int, int]] = []

        def step(i: int, action: int) -> None:
            g, players = games[i], games[i].num_players
            g.step(action)
            g.resolve_chances()
            if cfg.random_vagabond_character:
                _resolve_vagabond_character(g, self.char_actions, self.vag_char[i], self.rng)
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
            o = self.opponent[i]
            won = tuple(faction_of(w, self.order[i]) for w in winners) if winners else None
            seat = None if o is None else o[0]
            if o is not None:
                win_val = 1 / players if won is None else float(seat in won)
                if isinstance(o[2], dict):
                    seen_names = {o[1], *(nm for nm, _ in o[2].values())}
                    for nm in seen_names:
                        if nm in self.rate:
                            r = self.rate[nm]
                            r[seat] += 0.1 * (win_val - r[seat])
                elif o[1] in self.rate:  # lo snapshot può essere già uscito dal pool
                    r = self.rate[o[1]]
                    r[seat] += 0.1 * (win_val - r[seat])
            vag_fac = FACTIONS.index("vagabond")
            if cfg.random_vagabond_character and (seat == vag_fac or (seat is None and vag_fac in self.order[i])):
                vag_win = 1 / players if won is None else float(vag_fac in won)
                c_idx = self.vag_char[i]
                self.char_rate[c_idx] += 0.05 * (vag_win - self.char_rate[c_idx])
            self.finished.append((won, self.lengths[i], seat, self.order[i]))
            g_new, o_new, vc_new, m_new = self._new()
            games[i], self.order[i], self.vag_char[i], self.game_map[i] = g_new, o_new, vc_new, m_new
            last[i] = [-1] * g_new.num_players
            self.lengths[i], self.opponent[i] = 0, self._draw(m_new, o_new)

        for t in range(cfg.steps):
            self._play_opponents(step)
            deciders = [g.decider for g in games]
            obs = [g.observe(d) for g, d in zip(games, deciders)]
            masks = [g.action_mask() for g in games]
            adjs = [g.adjacency() for g in games]
            logits, value = model(*tensors(obs, masks, adjs))
            dist = Categorical(logits=logits)
            action = dist.sample()
            logp = dist.log_prob(action)
            for i, (g, d) in enumerate(zip(games, deciders)):
                j = t * len(games) + i
                b["action"][j], b["logp"][j], b["value"][j] = action[i], logp[i], value[i]
                b["phi"][j] = potential(g, d, cfg.shaping)
                idx_a = adj_ids.setdefault(adjs[i].tobytes(), len(adj_ids))
                if idx_a == len(adj_table):
                    adj_table.append(adjs[i])
                b["adj_index"][j] = idx_a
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
            _, value = model(*tensors(obs, [zero] * len(obs), [g.adjacency() for g, _, _ in open_]))
            for (g, p, k), v in zip(open_, value.numpy()):
                b["boot"][k] = v
                b["reward"][k] += cfg.gamma * potential(g, p, cfg.shaping) - b["phi"][k]
        b["adv"], b["ret"] = gae(b["reward"], b["value"], b["next"], b["done"], b["boot"], cfg.gamma, cfg.lam)
        b["clearings"] = np.stack([o[0] for o in obs_all])
        b["global"] = np.stack([o[1] for o in obs_all])
        b["mask"] = np.stack(mask_all).astype(bool)
        b["adj_table"] = np.stack(adj_table)
        return b


def worker_config(cfg: Config, k: int) -> Config:
    """Configurazione del processo di raccolta `k`: la sua parte di partite, con un seed suo."""
    return replace(cfg, envs=cfg.envs // cfg.workers, seed=cfg.seed + 1_000 * (k + 1))


def _collect_worker(conn: Connection, cfg: Config, weights: Any, observations: dict[str, Any]) -> None:
    """Processo di raccolta: riceve pesi, pool e win-rate aggiornati e risponde con le sue decisioni. I pesi e le
    osservazioni stanno in memoria condivisa, il resto passa da `conn`."""
    torch.set_num_threads(1)
    play = SelfPlay(cfg)
    model = make_model(play.games[0], cfg)
    torch.manual_seed(cfg.seed)
    try:
        while True:
            play.rate, play.char_rate, new = conn.recv()
            start = 0
            for v in model.state_dict().values():
                v.copy_(torch.frombuffer(weights, dtype=v.dtype, count=v.numel(), offset=4 * start).view_as(v))
                start += v.numel()
            if new:
                play.snapshots[new] = copy.deepcopy(model).requires_grad_(False)
            for name in set(play.snapshots) - set(play.rate):  # usciti dal pool
                del play.snapshots[name]
            batch = play.collect(model)
            for name, block in observations.items():
                np.frombuffer(block, np.float32)[:] = batch.pop(name).ravel()
            conn.send((batch, play.finished, play.rate, play.char_rate))
            play.finished = []
    except (EOFError, BrokenPipeError):  # chi allena ha finito
        return


def _merge_rates(before: list[float], after: Sequence[list[float]]) -> list[float]:
    """Win-rate dopo una raccolta: ogni processo è partito da `before`, gli spostamenti si sommano."""
    start = np.array(before)
    return (start + (np.array(after) - start).sum(0)).clip(0, 1).tolist()


class ParallelPlay(SelfPlay):
    """`SelfPlay` divisa in `cfg.workers` processi da un thread. La raccolta interroga una trentina di reti
    diverse quasi una decisione alla volta: più thread nello stesso processo non la accelerano, più processi
    sì. Qui restano il pool e i win-rate della league, uguali per tutti i processi, che li ricevono coi pesi."""

    def __init__(self, cfg: Config):
        if cfg.envs % cfg.workers:
            raise ValueError(f"envs ({cfg.envs}) dev'essere un multiplo di workers ({cfg.workers})")
        if cfg.bc_share or cfg.bc_opponent or cfg.extra_opponent:
            raise ValueError("con workers gli avversari BC ed extra non ci sono")
        super().__init__(replace(cfg, envs=1))
        self._new_snapshot = ""
        self._collecting = False
        self.pipes: list[Connection] = []
        self.processes = []
        # pesi e osservazioni sono quasi tutti i dati: da un tubo passerebbero in più di mezzo secondo a raccolta
        self.observations: list[dict[str, np.ndarray]] = []
        context = multiprocessing.get_context("spawn")
        weights = context.RawArray("f", sum(v.numel() for v in make_model(self.games[0], cfg).state_dict().values()))
        self.weights = np.frombuffer(weights, np.float32)
        decisions = cfg.envs // cfg.workers * cfg.steps
        shapes = {name: (decisions, *x.shape) for name, x in zip(("clearings", "global"), self.games[0].observe(0))}
        for k in range(cfg.workers):
            here, there = context.Pipe()
            blocks = {name: context.RawArray("f", int(np.prod(shape))) for name, shape in shapes.items()}
            self.observations.append({name: np.frombuffer(block, np.float32).reshape(shapes[name])
                                      for name, block in blocks.items()})
            process = context.Process(target=_collect_worker, args=(there, worker_config(cfg, k), weights, blocks),
                                      daemon=True)
            process.start()
            there.close()  # resta aperta solo nel processo: se muore, `recv` dà errore invece di aspettare
            self.pipes.append(here)
            self.processes.append(process)

    def snapshot(self, model: Policy) -> None:
        super().snapshot(model)
        self._new_snapshot = f"snapshot{self.taken}"  # i processi lo copiano dai pesi della prossima raccolta

    def collect(self, model: Policy) -> dict[str, np.ndarray]:
        if not self._collecting:
            self._start(model)
        batch = self._finish()
        if self.cfg.overlap:
            self._start(model)
        return batch

    def _start(self, model: Policy) -> None:
        self.weights[:] = np.concatenate([v.numpy().ravel() for v in model.state_dict().values()])
        for pipe in self.pipes:
            pipe.send((self.rate, self.char_rate, self._new_snapshot))
        self._new_snapshot, self._collecting = "", True

    def _finish(self) -> dict[str, np.ndarray]:
        batches, finished, rates, char_rates = zip(*[pipe.recv() for pipe in self.pipes])
        self._collecting = False
        self.finished += [game for games in finished for game in games]
        # uno snapshot preso dopo l'inizio di questa raccolta non ha ancora giocato
        self.rate = {name: _merge_rates(r, [other[name] for other in rates]) if name in rates[0] else r
                     for name, r in self.rate.items()}
        self.char_rate = _merge_rates(self.char_rate, char_rates)
        rows = tables_ = 0
        for b in batches:  # gli indici di ogni processo partono da zero
            b["next"][b["next"] >= 0] += rows
            b["adj_index"] += tables_
            rows += len(b["action"])
            tables_ += len(b["adj_table"])
        # copiate prima che la prossima raccolta le riscriva
        whole = {k: np.concatenate([b[k] for b in batches]) for k in batches[0]}
        return whole | {k: np.concatenate([o[k] for o in self.observations]) for k in self.observations[0]}


def update(model: Policy, opt: torch.optim.Optimizer, b: dict[str, np.ndarray], cfg: Config,
           ref: Policy | None = None, kl_coef: float = 0.0, value_only: bool = False) -> dict[str, float]:
    dev = next(model.parameters()).device
    t = {k: torch.as_tensor(v, device=dev) for k, v in b.items()
         if k in ("clearings", "global", "mask", "action", "logp", "adv", "ret", "adj_index", "adj_table")}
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
            perm = torch.randperm(size, device=dev)
            for start in range(0, size - mb + 1, mb):
                idx = perm[start:start + mb]
                c_mb, g_mb, m_mb = t["clearings"][idx], t["global"][idx], t["mask"][idx]
                a_mb = t["adj_table"][t["adj_index"][idx]]
                logits, value = model(c_mb, g_mb, m_mb, a_mb)
                dist = Categorical(logits=logits)
                log_ratio = dist.log_prob(t["action"][idx]) - t["logp"][idx]
                ratio = log_ratio.exp()
                vf = 0.5 * ((value - t["ret"][idx]) ** 2).mean()
                entropy = dist.entropy().mean()
                if value_only:
                    pg = torch.zeros((), dtype=vf.dtype, device=dev)
                    loss = cfg.vf_coef * vf
                else:
                    adv = normalize_advantages(t["adv"][idx], viewer_faction(g_mb), cfg.faction_adv_norm)
                    pg = torch.max(-adv * ratio, -adv * ratio.clamp(1 - cfg.clip, 1 + cfg.clip)).mean()
                    loss = pg + cfg.vf_coef * vf - cfg.ent_coef * entropy
                    if ref is not None and kl_coef > 0:
                        with torch.no_grad():
                            ref_logits, _ = ref(c_mb, g_mb, m_mb, a_mb)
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
             seed: int = 10**9, record: list[dict] | None = None,
             eval_factions: Sequence[int] | None = None,
             char_rates_out: dict[str, float] | None = None,
             map_name: str | None = None) -> list[float]:
    """Win-rate della policy (azione più probabile) per fazione in gioco, nell'ordine di
    `eval_factions` (default `cfg.factions`), con `opponent` su tutti gli altri seggi. Con `cfg.players`
    i numeri di giocatori si alternano e il tavolo di ogni partita si sorteggia dal suo seed.
    Con `cfg.random_vagabond_character` ruota in modo deterministico su tutti e 9 i personaggi
    del Vagabondo e, se passato, popola `char_rates_out`."""
    eval_map = map_name or cfg.map_name
    map_json = (DATA / "maps" / f"{eval_map}.json").read_text()
    cards_json = (DATA / "cards" / "base.json").read_text()
    games = games or cfg.eval_games
    factions = playing(cfg)
    target_factions = list(eval_factions) if eval_factions is not None else factions
    vag_fac = FACTIONS.index("vagabond")
    rates = []
    groups = tables(cfg)
    for faction in target_factions:
        rng, score = np.random.default_rng(seed + faction), 0.0
        char_scores: dict[str, float] = {}
        char_counts: dict[str, int] = {}
        char_actions: list[int] = []
        char_names: list[str] = []
        for n in range(games):
            draw = np.random.default_rng(seed + n)
            table: Sequence[int] = factions
            if cfg.players:
                seated = [t for t in groups[n % len(groups)] if faction in t]
                table = seated[int(draw.integers(len(seated)))]
            others = [int(f) for f in draw.permutation([f for f in table if f != faction])]
            seat = n // len(groups) % len(table)
            order = others[:seat] + [faction] + others[seat:]
            g = new_game(map_json, cards_json, seed + n, cfg.random_suits, order, cfg.digital_sympathy_vp)
            if not char_actions:
                char_actions, char_names = vagabond_character_actions(g)
            char_idx = n % len(char_actions) if char_actions else 0
            steps: list[dict] | None = [] if record is not None and n < cfg.record_games else None
            if cfg.random_vagabond_character:
                _resolve_vagabond_character(g, char_actions, char_idx, rng, steps)
            if isinstance(opponent, root_rs.TuberAi):  # memoria di turno della partita precedente
                opponent.reset()
            for _ in range(cfg.max_decisions):
                if g.winner is not None:
                    break
                if g.decider == seat:
                    logits, value = model(*tensors([g.observe(seat)], [g.action_mask()], [g.adjacency()]))
                    action = int(logits.argmax())
                    if steps is not None:
                        probs = torch.softmax(logits[0], -1)
                        top = probs.topk(min(5, int(g.action_mask().sum())))
                        steps.append({"action": action, "learner": True, "value": round(float(value), 4),
                                      "top": [[int(a), round(float(p), 4)] for p, a in zip(*top)]})
                else:
                    if isinstance(opponent, nn.Module):
                        logits, _ = opponent(*tensors([g.observe(g.decider)], [g.action_mask()], [g.adjacency()]))
                        action = int(logits.argmax())
                    else:
                        action = opponent(g, rng)
                    if steps is not None:
                        steps.append({"action": int(action), "learner": False})
                g.step(action)
                g.resolve_chances()
                if cfg.random_vagabond_character:
                    _resolve_vagabond_character(g, char_actions, char_idx, rng, steps)
            game_score = 1 / len(order) if g.winner is None else float(seat in g.winners)
            score += game_score
            if faction == vag_fac and cfg.random_vagabond_character and char_names:
                cn = char_names[char_idx]
                char_scores[cn] = char_scores.get(cn, 0.0) + game_score
                char_counts[cn] = char_counts.get(cn, 0) + 1
            if steps is not None:
                record.append({"map_name": eval_map, "factions": [ALL_FACTIONS[f] for f in order],
                               "seed": seed + n, "random_suits": cfg.random_suits,
                               "digital_sympathy_vp": cfg.digital_sympathy_vp, "learner_seat": seat,
                               "opponent": getattr(opponent, "__name__", "opponent"),
                               "winner": g.winner, "winners": g.winners,
                               "vp": [g.vp(p) for p in range(g.num_players)], "steps": steps})
        if faction == vag_fac and char_rates_out is not None and char_counts:
            char_rates_out.clear()
            for cn in char_names:
                if cn in char_counts:
                    char_rates_out[cn] = char_scores[cn] / char_counts[cn]
        rates.append(score / games)
    return rates


@torch.no_grad()
def evaluate_maps(
    model: Policy,
    cfg: Config,
    opponent: Opponent,
    maps: Sequence[str],
    games: int | None = None,
    seed: int = 10**9,
    record: list[dict] | None = None,
    eval_factions: Sequence[int] | None = None,
    char_rates_out: dict[str, float] | None = None,
) -> tuple[list[float], dict[str, list[float]]]:
    """Valuta `model` su ogni mappa in `maps`, restituendo media per fazione e dettaglio per mappa."""
    by_map: dict[str, list[float]] = {}
    char_acc: dict[str, list[float]] = {}
    for mi, m_name in enumerate(maps):
        cm: dict[str, float] = {}
        by_map[m_name] = evaluate(
            model, cfg, opponent, games=games, seed=seed + mi * 100_000,
            record=record, eval_factions=eval_factions,
            char_rates_out=cm if char_rates_out is not None else None,
            map_name=m_name,
        )
        for cn, v in cm.items():
            char_acc.setdefault(cn, []).append(v)
    if char_rates_out is not None and char_acc:
        char_rates_out.clear()
        for cn, vals in char_acc.items():
            char_rates_out[cn] = float(np.mean(vals))
    n_fac = len(next(iter(by_map.values())))
    avg = [float(np.mean([by_map[m][i] for m in maps])) for i in range(n_fac)]
    return avg, by_map


def train(cfg: Config, out: Path) -> Policy:
    if cfg.threads > 0:
        torch.set_num_threads(cfg.threads)
    torch.manual_seed(cfg.seed)
    if cfg.overlap and not cfg.workers:
        raise ValueError("overlap vuole workers: senza altri processi non c'è niente da sovrapporre")
    play = ParallelPlay(cfg) if cfg.workers else SelfPlay(cfg)
    model = make_model(play.games[0], cfg)
    ref: Policy | FactionNets | None = None
    if cfg.init_from:
        ckpt = torch.load(Path(cfg.init_from), weights_only=True)
        model.load_state_dict(model_state(ckpt))
        ref = copy.deepcopy(model).requires_grad_(False)
        if cfg.bc_opponent and not cfg.bc_checkpoint:
            play.bc_model = ref
            play.fixed["bc"] = ref  # type: ignore[assignment]
            play.rate["bc"] = [1.0 / len(play.factions)] * len(ALL_FACTIONS)
    if cfg.bc_checkpoint:
        bc_m, _ = load(Path(cfg.bc_checkpoint))
        bc_m.eval().requires_grad_(False)
        play.bc_model = bc_m
        if cfg.bc_opponent:
            play.fixed["bc"] = bc_m  # type: ignore[assignment]
        play.rate["bc"] = [1.0 / len(play.factions)] * len(ALL_FACTIONS)
    if cfg.extra_opponent:
        ex_m, _ = load(Path(cfg.extra_opponent))
        ex_m.eval().requires_grad_(False)
        play.extra_model = ex_m
        play.rate["extra"] = [1.0 / len(play.factions)] * len(ALL_FACTIONS)
    if play.bc_model is not None or play.extra_model is not None:
        play.opponent = play._draw_all()
    update_dev = resolve_update_device(cfg.update_device)
    # Modello di training, ancora KL e stati di Adam restano su `update_dev`; `model` resta la copia
    # CPU usata da raccolta, snapshot PFSP, `evaluate()` e salvataggio dei checkpoint.
    if update_dev.type == "cpu":
        train_model = model
        ref_train = ref
    else:
        train_model = copy.deepcopy(model).to(update_dev)
        ref_train = (
            copy.deepcopy(ref).to(update_dev).requires_grad_(False)
            if (ref is not None and cfg.kl_coef > 0)
            else None
        )
    opt = torch.optim.Adam(train_model.parameters(), lr=cfg.lr, eps=1e-5)
    out.mkdir(parents=True, exist_ok=True)
    (out / "games").mkdir(exist_ok=True)
    # totale atteso per tools/training/progress.py (avanzamento ed ETA)
    (out / "progress.json").write_text(json.dumps({"total": cfg.iterations, "unit": "iterazioni"}))
    metrics = (out / "metrics.jsonl").open("w")
    best = -1.0  # miglior seggio peggiore contro Greedy, o media contro TuberAi / BC
    best_by_faction: dict[int, float] = {f: -1.0 for f in play.train_factions}
    eval_facs = play.train_factions if cfg.train_factions else play.factions
    eval_names = [ALL_FACTIONS[f].capitalize() for f in eval_facs]
    tuber_eval_level = "hard" if cfg.tuber_opponent in ("mix", "hard_med") else cfg.tuber_opponent
    # TuberAi sa giocare solo le fazioni base: con i tavoli misti si misura al loro, come nei run a quattro
    tuber_cfg = replace(cfg, factions=",".join(FACTIONS), players="") if cfg.players else cfg
    tuber_facs = [f for f in eval_facs if f in playing(tuber_cfg)]
    for it in range(1, cfg.iterations + 1):
        start = time.perf_counter()
        frac = (it - 1) / cfg.iterations
        lr_now = cfg.lr * (cfg.lr_min_frac + (1.0 - cfg.lr_min_frac) * (1.0 - frac))
        for group in opt.param_groups:
            group["lr"] = lr_now
        b = play.collect(model)
        collected = time.perf_counter()
        value_only = it <= cfg.critic_warmup
        kl_span = cfg.kl_decay_iters if cfg.kl_decay_iters > 0 else max(cfg.iterations - cfg.critic_warmup, 1)
        kl_cur = cfg.kl_coef * max(0.0, 1.0 - (it - cfg.critic_warmup - 1) / max(kl_span, 1)) if not value_only else 0.0
        stats = update(train_model, opt, b, cfg, ref=ref_train, kl_coef=kl_cur, value_only=value_only)
        if train_model is not model:
            _sync_cpu_model(train_model, model)
        if it % cfg.snapshot_every == 0 and not value_only:
            play.snapshot(model)
        done = play.finished[-400:]
        # in self-play: quota di partite vinte da ogni fazione fra quelle giocate (la coalizione conta per
        # entrambi)
        selfplay = [[w is not None and f in w for w, _, s, t in done if s is None and f in t] for f in play.factions]
        wins = [float(np.mean(x)) if x else None for x in selfplay]
        league = [1 / len(t) if w is None else float(s in w) for w, _, s, t in done if s is not None]
        by_seat = [[1 / len(t) if w is None else float(f in w) for w, _, s, t in done if s == f] for f in play.factions]
        by_seat_mean = [float(np.mean(x)) if x else None for x in by_seat]
        names = [ALL_FACTIONS[f].capitalize() for f in play.factions]
        line = (f"it {it:4d} | {len(b['action']) / (collected - start):6.0f} dec/s raccolta, "
                f"{time.perf_counter() - start:5.1f}s | partite {len(play.finished):6d}, "
                f"lunghezza {np.mean([n for _, n, *_ in done]) if done else 0:5.0f}, "
                "self-play vince " + " ".join(f"{n} {w or 0:.2f}" for n, w in zip(names, wins)) + ", "
                f"learner vs league {np.mean(league) if league else 0:.2f} ("
                + ", ".join(f"{n} {m or 0:.2f} su {len(x)}" for n, m, x in zip(names, by_seat_mean, by_seat))
                + ") | " + " ".join(f"{k} {v:.3f}" for k, v in stats.items()))
        row = {"iteration": it, "seconds": time.perf_counter() - start,
               "decisions_per_s": len(b["action"]) / (collected - start), "games": len(play.finished),
               "length": float(np.mean([n for _, n, *_ in done])) if done else None,
               "selfplay_marquise": wins[play.factions.index(0)] if 0 in play.factions else None,
               "selfplay_wins": wins,
               "learner_vs_league": float(np.mean(league)) if league else None,
               "league_by_seat": by_seat_mean,
               "pool": len(play.snapshots), **stats}
        if it % cfg.eval_every == 0 or it == cfg.iterations:
            recorded: list[dict] = []
            # seed diversi da quelli di `evaluate` per il giudizio finale: scegliere `best.pt` su
            # quelle partite gonfierebbe il risultato
            eval_maps = play.map_names
            if len(eval_maps) == 1:
                rates = evaluate(model, cfg, greedy_bot, seed=2 * 10**9, record=recorded, eval_factions=eval_facs,
                                 map_name=eval_maps[0])
            else:
                rates, greedy_by_map = evaluate_maps(
                    model, cfg, greedy_bot, eval_maps, seed=2 * 10**9, record=recorded, eval_factions=eval_facs,
                )
                row["vs_greedy_by_map"] = greedy_by_map
            line += " | vs greedy: " + ", ".join(f"{n} {r:.2f}" for n, r in zip(eval_names, rates))
            row["vs_greedy"] = rates
            score = float(np.mean(rates)) if cfg.players else min(rates)
            per_fac_score = list(rates)
            tuber_rates: list[float] | None = None
            bc_rates: list[float] | None = None
            if cfg.tuber_opponent and tuber_facs:
                tuber_vag_chars: dict[str, float] = {}
                tuber_opp = root_rs.TuberAi(tuber_eval_level, seed=cfg.seed)
                if len(eval_maps) == 1:
                    tuber_rates = evaluate(
                        model, tuber_cfg, tuber_opp, seed=2 * 10**9, eval_factions=tuber_facs,
                        char_rates_out=tuber_vag_chars, map_name=eval_maps[0],
                    )
                else:
                    tuber_rates, tuber_by_map = evaluate_maps(
                        model, tuber_cfg, tuber_opp, eval_maps, seed=2 * 10**9, eval_factions=tuber_facs,
                        char_rates_out=tuber_vag_chars,
                    )
                    row["vs_tuber_by_map"] = tuber_by_map
                line += " | vs tuber: " + ", ".join(
                    f"{ALL_FACTIONS[f].capitalize()} {r:.2f}" for f, r in zip(tuber_facs, tuber_rates))
                if len(eval_maps) > 1:
                    m_str = " ".join(f"{m[:3]}:{np.mean(row['vs_tuber_by_map'][m]):.2f}" for m in eval_maps)
                    line += f" ({m_str})"
                row["vs_tuber"] = tuber_rates
                if tuber_vag_chars:
                    row["vs_tuber_vag_chars"] = tuber_vag_chars
                    line += " [" + " ".join(f"{k[:3]}:{v:.2f}" for k, v in tuber_vag_chars.items()) + "]"
                if not cfg.players:  # ai tavoli misti `best.pt` segue Greedy, l'unico metro per tutte le fazioni
                    score = float(np.mean(tuber_rates))
                    per_fac_score = list(tuber_rates)
            if play.bc_model is not None and cfg.bc_share > 0 and "fall" in eval_maps:
                bc_vag_chars: dict[str, float] = {}
                bc_rates = evaluate(
                    model, cfg, play.bc_model, seed=2 * 10**9, eval_factions=eval_facs,
                    char_rates_out=bc_vag_chars, map_name="fall",
                )
                line += " | vs bc: " + ", ".join(f"{n} {r:.2f}" for n, r in zip(eval_names, bc_rates))
                row["vs_bc"] = bc_rates
                if bc_vag_chars:
                    row["vs_bc_vag_chars"] = bc_vag_chars
                # In multi-mappa `best.pt` segue la media su tutte le mappe contro `TuberAi` (BC è solo Autunno)
                if len(eval_maps) == 1:
                    if tuber_rates is not None:
                        per_fac_score = [0.5 * (t + b_) for t, b_ in zip(tuber_rates, bc_rates)]
                        score = float(np.mean(per_fac_score))
                    else:
                        per_fac_score = list(bc_rates)
                        score = float(np.mean(bc_rates))
            for k, game in enumerate(recorded):
                (out / "games" / f"it{it:05d}_{k}.json").write_text(json.dumps(game))
            ckpt = checkpoint(model, cfg, it)
            torch.save(ckpt, out / "latest.pt")
            if score > best:
                best = score
                torch.save(ckpt, out / "best.pt")
            for f_idx, f_sc in zip(eval_facs, per_fac_score):
                if f_idx in best_by_faction and f_sc > best_by_faction[f_idx]:
                    best_by_faction[f_idx] = f_sc
                    torch.save(ckpt, out / f"best_{ALL_FACTIONS[f_idx]}.pt")
        if it % cfg.save_every == 0:
            torch.save(checkpoint(model, cfg, it), out / f"it{it:05d}.pt")
        metrics.write(json.dumps(row) + "\n")
        metrics.flush()
        print(line, flush=True)
    metrics.close()
    return model


def load(path: Path) -> tuple[Policy | PolicyV2 | FactionNets, Config]:
    ckpt = torch.load(path, weights_only=True)
    raw = {k: v for k, v in ckpt["config"].items() if k in Config.__dataclass_fields__}
    cfg = Config(**raw)
    model = make_model(SelfPlay(Config(**{**raw, "envs": 1})).games[0], cfg)
    model.load_state_dict(model_state(ckpt))
    return model, cfg


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for name, field in Config.__dataclass_fields__.items():
        flag = f"--{name.replace('_', '-')}"
        if isinstance(field.default, bool):
            parser.add_argument(flag, action=argparse.BooleanOptionalAction, default=field.default)
        elif name == "update_device":
            parser.add_argument(flag, choices=("cpu", "auto"), default=field.default)
        else:
            parser.add_argument(flag, type=type(field.default), default=field.default)
    parser.add_argument("--out", type=Path, default=None)
    args = vars(parser.parse_args())
    out = args.pop("out") or ROOT / "checkpoints" / f"ppo_seed{args['seed']}"
    train(Config(**args), out)
