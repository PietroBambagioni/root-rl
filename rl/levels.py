"""Livelli di forza (PLAN T4.5) ed Elo a tavoli misti da 4.

Un giocatore è un livello di `TuberAi` oppure un checkpoint giocato con l'azione più probabile, con
temperatura o con la ricerca al tavolo (`rl/search.py`). Ogni partita mette 4 giocatori del pool
allo stesso tavolo: ogni quaterna gioca blocchi di 4 partite in cui ognuno ha ogni fazione una
volta, con ordine di turno casuale (Law 5.1.1) e personaggio del Vagabondo bilanciato (Law 9.3.1).

L'Elo si stima con Bradley–Terry sulle coppie "il vincitore batte ogni sconfitto" (`rl.elo.fit_elo`;
Law 9.2.8: in Coalizione i vincitori sono due e fra loro non c'è confronto). Se la probabilità di
vincere al tavolo è proporzionale a 10^(Elo/400) (Plackett–Luce sul solo vincitore), P(vince i |
vince i oppure j) è esattamente quella di Bradley–Terry: le coppie danno una stima consistente, ma
non indipendente dentro la stessa partita, quindi gli intervalli sono bootstrap sulle partite.
Accanto c'è Plackett–Luce sul primo posto con un effetto per fazione (`faction_elo_report`, D16 in
`docs/decisioni.md`): le fazioni distano fino a ~350 Elo e ignorarle comprime le differenze fra i
giocatori anche con il calendario bilanciato.

Uso:
  uv run python -m rl.levels --players levels.json --games 384 --workers 6 --out checkpoints/levels_elo.json
con `levels.json` una lista di `PlayerSpec`, es.
  [{"name": "tuber_hard", "tuber": "hard"},
   {"name": "base", "checkpoint": "checkpoints/t44_v2_h192_4maps_3000it/it00500.pt", "temperature": 1.0},
   {"name": "intermedio", "checkpoint": "checkpoints/t44_v2_h192_4maps_3000it/best.pt"},
   {"name": "esperto", "checkpoint": "checkpoints/t44_v2_h192_4maps_3000it/best.pt",
    "search": {"rollouts": 32, "top_k": 4, "level": "hard", "viewer_policy": "net", "depth": 1}}]
"""
from __future__ import annotations

import argparse
import itertools
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence

import numpy as np

from rl.elo import K, fit_elo

TUBER_LEVELS = ("easy", "medium", "hard")
PLAYERS = 4
CHARACTERS = 9  # personaggi del Vagabondo nel motore (Law 9.3.1)
Policy = Callable[[Any], int]
# seed (partita e seggio) → policy per quella partita: `TuberAi` e temperatura hanno stato o RNG
PlayerFactory = Callable[[int], Policy]
# (giocatori per seggio, fazioni per seggio, seggi vincitori)
FactionGame = tuple[Sequence[int], Sequence[int], Sequence[int]]


@dataclass(frozen=True)
class PlayerSpec:
    name: str
    tuber: str | None = None  # livello di `TuberAi`
    checkpoint: str | None = None
    temperature: float = 0.0  # 0 = azione più probabile
    search: dict[str, Any] | None = None  # campi di `rl.search.SearchConfig`

    def __post_init__(self) -> None:
        if (self.tuber is None) == (self.checkpoint is None):
            raise ValueError(f"{self.name}: serve esattamente uno fra `tuber` e `checkpoint`")
        if self.tuber is not None and self.tuber not in TUBER_LEVELS:
            raise ValueError(f"{self.name}: livello di TuberAi sconosciuto {self.tuber!r} (ammessi: {TUBER_LEVELS})")
        if self.temperature < 0.0:
            raise ValueError(f"{self.name}: temperatura negativa")
        if self.search is not None:
            if self.checkpoint is None or self.temperature > 0.0:
                raise ValueError(f"{self.name}: la ricerca vale solo per un checkpoint con l'azione più probabile")
            from rl.search import SearchConfig

            try:
                SearchConfig(**self.search)
            except TypeError as err:
                raise ValueError(f"{self.name}: {err}") from err


def load_player(spec: PlayerSpec) -> PlayerFactory:
    """Carica il giocatore una volta per processo; la factory dà la policy di una partita."""
    import root_rs
    import torch

    if spec.tuber is not None:
        level = spec.tuber
        return lambda seed: root_rs.TuberAi(level, seed).choose_action
    assert spec.checkpoint is not None
    path = Path(spec.checkpoint)
    if spec.search is not None:
        from rl.search import SearchConfig, make_search_policy_fn

        searched = make_search_policy_fn(path, SearchConfig(**spec.search), threads=1)
        return lambda seed: searched

    from rl.ppo import load, tensors

    model, _ = load(path)
    model.eval()
    temperature = spec.temperature

    def factory(seed: int) -> Policy:
        rng = np.random.default_rng(seed)

        @torch.no_grad()
        def act(game: Any) -> int:
            logits, _ = model(*tensors([game.observe(game.decider)], [game.action_mask()], [game.adjacency()]))
            if temperature == 0.0:
                return int(logits.argmax())
            z = logits[0].double().numpy() / temperature  # le illegali hanno logit −1e9: probabilità 0
            p = np.exp(z - z.max())
            return int(rng.choice(len(p), p=p / p.sum()))

        return act

    return factory


@dataclass(frozen=True)
class Table:
    game: int
    seed: int
    players: tuple[int, ...]  # giocatore del pool a ogni seggio
    order: tuple[int, ...]  # fazione (indice in `rl.ppo.FACTIONS`) a ogni seggio, in ordine di turno
    character: int  # personaggio assegnato al Vagabondo


# una permutazione per laterale di S4 rispetto alle rotazioni: con le 4 rotazioni di ognuna si
# ottengono tutte le 24 assegnazioni fazione → giocatore della quaterna
_COSETS = [p for p in itertools.permutations(range(PLAYERS)) if p[0] == 0]


def schedule(pool: int, games: int, seed: int) -> list[Table]:
    """Le quaterne del pool a turno, 4 partite per volta: al giro `r` (un passaggio su tutte le
    quaterne) nella partita `i` la fazione `f` va al giocatore `σ_r((f + i) mod 4)` della quaterna,
    con `σ_r` che cambia a ogni giro. In 4 partite ognuno fa ogni fazione una volta; in 6 giri ogni
    quaterna fa tutte le 24 assegnazioni, quindi due giocatori si incontrano con ogni coppia di
    fazioni lo stesso numero di volte (con le sole rotazioni la loro distanza di fazione era fissa).
    Il personaggio del Vagabondo cambia a ogni giro, quindi ogni giocatore fa il Vagabondo con ogni
    personaggio lo stesso numero di volte; l'ordine di turno è casuale (Law 5.1.1)."""
    quads = list(itertools.combinations(range(pool), PLAYERS))
    if not quads:
        raise ValueError(f"servono almeno {PLAYERS} giocatori, non {pool}")
    tables = []
    for i in range(games):
        quad = quads[(i // PLAYERS) % len(quads)]
        round_ = i // (PLAYERS * len(quads))
        sigma = _COSETS[round_ % len(_COSETS)]
        order = tuple(int(f) for f in np.random.default_rng([seed, i]).permutation(PLAYERS))
        tables.append(Table(
            game=i,
            seed=seed + i,
            players=tuple(quad[sigma[(f + i) % PLAYERS]] for f in order),
            order=order,
            character=round_ % CHARACTERS,
        ))
    return tables


def play_table(table: Table, players: Sequence[PlayerFactory], map_json: str, cards_json: str,
               char_actions: Sequence[int], max_decisions: int) -> dict[str, Any]:
    """Una partita; `winners` sono seggi (`players[s]` è il giocatore del pool), vuota se troncata."""
    from rl.ppo import _resolve_vagabond_character, new_game

    t0 = time.perf_counter()
    g = new_game(map_json, cards_json, table.seed, True, table.order)
    policies = [players[p](table.seed * PLAYERS + seat) for seat, p in enumerate(table.players)]
    rng = np.random.default_rng(table.seed)  # solo se il personaggio assegnato non fosse legale
    _resolve_vagabond_character(g, char_actions, table.character, rng)
    decisions = 0
    while not g.winners and decisions < max_decisions:
        d = g.decider
        if d is None:
            g.resolve_chances()
            continue
        g.step(policies[d](g))
        g.resolve_chances()
        _resolve_vagabond_character(g, char_actions, table.character, rng)
        decisions += 1
    winners = [int(w) for w in g.winners]
    return {"game": table.game, "seed": table.seed, "players": list(table.players), "order": list(table.order),
            "character": table.character, "winners": winners, "truncated": not winners, "decisions": decisions,
            "seconds": round(time.perf_counter() - t0, 3)}


_WORKER: dict[str, Any] = {}


def _context(specs: Sequence[PlayerSpec], map_name: str) -> dict[str, Any]:
    from rl.env import DATA
    from rl.ppo import new_game, vagabond_character_actions

    map_json = (DATA / "maps" / f"{map_name}.json").read_text()
    cards_json = (DATA / "cards" / "base.json").read_text()
    char_actions, _ = vagabond_character_actions(new_game(map_json, cards_json, 0, True))
    if len(char_actions) != CHARACTERS:
        raise ValueError(f"il motore ha {len(char_actions)} personaggi del Vagabondo, attesi {CHARACTERS}")
    return {"players": [load_player(s) for s in specs], "map_json": map_json, "cards_json": cards_json,
            "char_actions": char_actions}


def _init_worker(specs: Sequence[PlayerSpec], map_name: str) -> None:
    import torch

    torch.set_num_threads(1)
    _WORKER.update(_context(specs, map_name))


def _play_in_worker(table: Table, max_decisions: int) -> dict[str, Any]:
    w = _WORKER
    return play_table(table, w["players"], w["map_json"], w["cards_json"], w["char_actions"], max_decisions)


def iter_tables(specs: Sequence[PlayerSpec], tables: Sequence[Table], max_decisions: int = 3_000,
                workers: int = 1, map_name: str = "fall") -> Iterator[dict[str, Any]]:
    """Esiti delle partite nell'ordine in cui finiscono (con `workers > 1`, processi separati)."""
    if workers <= 1:
        ctx = _context(specs, map_name)
        for t in tables:
            yield play_table(t, ctx["players"], ctx["map_json"], ctx["cards_json"], ctx["char_actions"],
                             max_decisions)
        return
    ex = ProcessPoolExecutor(workers, initializer=_init_worker, initargs=(list(specs), map_name))
    try:
        for fut in as_completed([ex.submit(_play_in_worker, t, max_decisions) for t in tables]):
            yield fut.result()
    finally:  # su un errore non aspettare le partite ancora in coda
        ex.shutdown(wait=True, cancel_futures=True)


def play_tables(specs: Sequence[PlayerSpec], tables: Sequence[Table], max_decisions: int = 3_000,
                workers: int = 1, map_name: str = "fall") -> list[dict[str, Any]]:
    return sorted(iter_tables(specs, tables, max_decisions, workers, map_name), key=lambda r: r["game"])


def pairs_from_winners(players: Sequence[int], winners: Sequence[int]) -> list[tuple[int, int]]:
    """(vincitore, sconfitto) come giocatori del pool; `winners` sono seggi."""
    return [(players[w], players[s]) for w in winners for s in range(len(players)) if s not in winners]


def _wins(pool: int, games: Sequence[tuple[Sequence[int], Sequence[int]]]) -> np.ndarray:
    wins = np.zeros((pool, pool))
    for players, winners in games:
        for a, b in pairs_from_winners(players, winners):
            wins[a, b] += 1
    return wins


def _fit(wins: np.ndarray, anchor: int) -> np.ndarray:
    pool = len(wins)
    results = [(i, j, float(wins[i, j]), int(wins[i, j] + wins[j, i]))
               for i in range(pool) for j in range(i + 1, pool) if wins[i, j] + wins[j, i] > 0]
    return fit_elo(pool, results, anchor)


def elo_from_games(pool: int, games: Sequence[tuple[Sequence[int], Sequence[int]]], anchor: int = 0) -> np.ndarray:
    """Elo dei giocatori del pool da `(giocatori per seggio, seggi vincitori)`, con `anchor` a 0."""
    return _fit(_wins(pool, games), anchor)


def elo_report(names: Sequence[str], games: Sequence[tuple[Sequence[int], Sequence[int]]], anchor: int = 0,
               samples: int = 500, seed: int = 0) -> dict[str, Any]:
    """Elo, intervalli bootstrap al 95% (partite ricampionate) di ogni giocatore e di ogni
    differenza, e vittorie dirette `wins[a][b]` (quante volte `a` ha vinto con `b` sconfitto)."""
    pool = len(names)
    per_game = np.stack([_wins(pool, [g]) for g in games])
    wins = per_game.sum(0)
    elo = _fit(wins, anchor)
    rng = np.random.default_rng(seed)
    boot = np.stack([_fit(per_game[rng.integers(0, len(games), len(games))].sum(0), anchor) for _ in range(samples)])
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    diff = {}
    for i, j in itertools.combinations(range(pool), 2):
        d_lo, d_hi = np.percentile(boot[:, j] - boot[:, i], [2.5, 97.5])
        diff[f"{names[j]} - {names[i]}"] = [float(elo[j] - elo[i]), float(d_lo), float(d_hi)]
    return {
        "anchor": names[anchor],
        "games": len(games),
        "elo": {n: float(e) for n, e in zip(names, elo)},
        "ci95": {n: [float(a), float(b)] for n, a, b in zip(names, lo, hi)},
        "diff": diff,
        "wins": {names[i]: {names[j]: int(wins[i, j]) for j in range(pool) if j != i} for i in range(pool)},
    }


# effetti delle fazioni a somma zero: le prime tre hanno un parametro, la quarta l'opposto della somma
_CONTRAST = np.vstack([np.eye(PLAYERS - 1), -np.ones(PLAYERS - 1)])
# prior gaussiano largo sui parametri: come il pareggio fittizio di `fit_elo`, rende finito l'Elo di
# chi non vince mai (anche solo in un ricampionamento bootstrap) senza spostare gli altri
_PRIOR_ELO = 1000.0


def _faction_design(pool: int, games: Sequence[FactionGame], anchor: int) -> tuple[np.ndarray, np.ndarray]:
    """Per partita e seggio: indicatori del giocatore (senza l'ancora) e della fazione (a somma zero),
    e il peso del seggio fra i vincitori (1/|W|: in Coalizione i vincitori sono due, Law 9.2.8)."""
    others = [p for p in range(pool) if p != anchor]
    x = np.zeros((len(games), PLAYERS, len(others) + PLAYERS - 1))
    w = np.zeros((len(games), PLAYERS))
    for g, (players, factions, winners) in enumerate(games):
        for s, (p, f) in enumerate(zip(players, factions)):
            if p != anchor:
                x[g, s, others.index(p)] = 1.0
            x[g, s, len(others):] = _CONTRAST[f]
        for s in winners:
            w[g, s] = 1.0 / len(winners)
    return x, w


def _faction_fit(x: np.ndarray, w: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Massimo a posteriori (Newton) della verosimiglianza del primo posto; `counts` dice quante volte
    conta ogni partita (1, oppure i conteggi di un ricampionamento bootstrap)."""
    precision = 1.0 / (K * _PRIOR_ELO) ** 2
    cw = counts[:, None] * w
    total = cw.sum(1)  # 0 nelle partite troncate
    beta = np.zeros(x.shape[2])
    for _ in range(100):
        eta = x @ beta
        p = np.exp(eta - eta.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        xp = np.einsum("gsk,gs->gk", x, p)
        grad = np.einsum("gsk,gs->k", x, cw) - total @ xp - precision * beta
        hess = (np.einsum("g,gsk,gs,gsl->kl", total, x, p, x) - np.einsum("g,gk,gl->kl", total, xp, xp)
                + precision * np.eye(len(beta)))
        step = np.linalg.solve(hess, grad)
        step /= max(1.0, float(np.abs(step).max()))  # al massimo ~174 Elo per passo
        beta += step
        if np.abs(step).max() < 1e-9:
            break
    return beta


def _faction_elo(beta: np.ndarray, pool: int, anchor: int) -> tuple[np.ndarray, np.ndarray]:
    return np.insert(beta[:pool - 1], anchor, 0.0) / K, _CONTRAST @ beta[pool - 1:] / K


def faction_elo_from_games(pool: int, games: Sequence[FactionGame], anchor: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Elo dei giocatori (`anchor` a 0) ed effetti delle fazioni (a somma zero) con Plackett–Luce sul
    primo posto: P(vince il seggio s) ∝ 10^((Elo del giocatore + effetto della fazione)/400)."""
    x, w = _faction_design(pool, games, anchor)
    return _faction_elo(_faction_fit(x, w, np.ones(len(games))), pool, anchor)


def faction_elo_report(names: Sequence[str], factions: Sequence[str], games: Sequence[FactionGame],
                       anchor: int = 0, samples: int = 500, seed: int = 0) -> dict[str, Any]:
    """Come `elo_report` per `faction_elo_from_games`, con l'effetto di ogni fazione e il suo
    intervallo bootstrap al 95%."""
    pool, n = len(names), len(games)
    x, w = _faction_design(pool, games, anchor)
    elo, fx = _faction_elo(_faction_fit(x, w, np.ones(n)), pool, anchor)
    rng = np.random.default_rng(seed)
    boot = [_faction_elo(_faction_fit(x, w, np.bincount(rng.integers(0, n, n), minlength=n).astype(float)),
                         pool, anchor) for _ in range(samples)]
    b_elo, b_fx = (np.stack(b) for b in zip(*boot))
    lo, hi = np.percentile(b_elo, [2.5, 97.5], axis=0)
    f_lo, f_hi = np.percentile(b_fx, [2.5, 97.5], axis=0)
    diff = {}
    for i, j in itertools.combinations(range(pool), 2):
        d_lo, d_hi = np.percentile(b_elo[:, j] - b_elo[:, i], [2.5, 97.5])
        diff[f"{names[j]} - {names[i]}"] = [float(elo[j] - elo[i]), float(d_lo), float(d_hi)]
    return {
        "anchor": names[anchor],
        "games": n,
        "elo": {name: float(e) for name, e in zip(names, elo)},
        "ci95": {name: [float(a), float(b)] for name, a, b in zip(names, lo, hi)},
        "diff": diff,
        "factions": {f: float(e) for f, e in zip(factions, fx)},
        "factions_ci95": {f: [float(a), float(b)] for f, a, b in zip(factions, f_lo, f_hi)},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--players", type=Path, required=True, help="JSON: lista di PlayerSpec")
    parser.add_argument("--anchor", default=None, help="giocatore a Elo 0 (default: il primo)")
    parser.add_argument("--games", type=int, default=384)
    parser.add_argument("--seed", type=int, default=123_000)
    parser.add_argument("--map", dest="map_name", default="fall")
    parser.add_argument("--max-decisions", type=int, default=3_000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--bootstrap", type=int, default=500)
    parser.add_argument("--out", type=Path, required=True, help="JSON finale; le partite vanno in <out>.jsonl")
    args = parser.parse_args()

    specs = [PlayerSpec(**p) for p in json.loads(args.players.read_text())]
    names = [s.name for s in specs]
    if len(set(names)) != len(names):
        raise SystemExit("nomi dei giocatori ripetuti")
    anchor = names.index(args.anchor) if args.anchor is not None else 0
    tables = schedule(len(specs), args.games, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    log = args.out.with_suffix(".jsonl")
    records: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    with log.open("w") as fh:
        for r in iter_tables(specs, tables, args.max_decisions, args.workers, args.map_name):
            records.append(r)
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            done, elapsed = len(records), time.perf_counter() - t0
            if done == len(tables) or done % max(1, len(tables) // 32) == 0:
                eta = elapsed / done * (len(tables) - done)
                print(f"{done}/{len(tables)} partite, {elapsed / 60:.1f} min, {elapsed / done:.1f} s/partita "
                      f"(con {args.workers} processi), ETA {eta / 60:.1f} min", flush=True)
    records.sort(key=lambda r: r["game"])
    rep = elo_report(names, [(r["players"], r["winners"]) for r in records], anchor, args.bootstrap, args.seed)
    from rl.ppo import FACTIONS

    frep = faction_elo_report(names, FACTIONS, [(r["players"], r["order"], r["winners"]) for r in records], anchor,
                              args.bootstrap, args.seed)
    by_player: dict[str, dict[str, float]] = {}
    for k, name in enumerate(names):
        mine = [r for r in records if k in r["players"]]
        won = [r for r in mine if any(r["players"][w] == k for w in r["winners"])]
        by_player[name] = {"games": len(mine), "win_rate": len(won) / max(1, len(mine))}
    out = {"players": [asdict(s) for s in specs], "seed": args.seed, "map": args.map_name,
           "truncated": sum(r["truncated"] for r in records), "by_player": by_player} | rep | {"faction_model": frep}
    args.out.write_text(json.dumps(out, indent=1))
    print(f"{len(records)} partite ({out['truncated']} troncate), ancora {rep['anchor']}")
    for n in sorted(names, key=lambda n: rep["elo"][n]):
        lo, hi = rep["ci95"][n]
        print(f"  {n:20s} Elo {rep['elo'][n]:+7.1f}  [{lo:+7.1f}, {hi:+7.1f}]  "
              f"vittorie {by_player[n]['win_rate']:.1%} su {by_player[n]['games']}")
    for k, (d, lo, hi) in rep["diff"].items():
        print(f"  {k:40s} {d:+7.1f}  [{lo:+7.1f}, {hi:+7.1f}]")
    print("Plackett–Luce con effetto fazione:")
    for n in sorted(names, key=lambda n: frep["elo"][n]):
        lo, hi = frep["ci95"][n]
        print(f"  {n:20s} Elo {frep['elo'][n]:+7.1f}  [{lo:+7.1f}, {hi:+7.1f}]")
    for k, (d, lo, hi) in frep["diff"].items():
        print(f"  {k:40s} {d:+7.1f}  [{lo:+7.1f}, {hi:+7.1f}]")
    for f, e in frep["factions"].items():
        lo, hi = frep["factions_ci95"][f]
        print(f"  fazione {f:12s} {e:+7.1f}  [{lo:+7.1f}, {hi:+7.1f}]")
    print(f"→ {args.out}")


if __name__ == "__main__":
    main()
