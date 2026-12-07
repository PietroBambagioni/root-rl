"""Curva Elo dei checkpoint di una run (T4.3).

Giocatori: Random, Greedy e i checkpoint `itNNNNN.pt` di una run. Ogni checkpoint gioca contro
Random, Greedy e i due checkpoint precedenti; ogni coppia gioca `games` partite divise in parti
uguali tra le 4 combinazioni (fazione × chi inizia), così il vantaggio di una fazione si annulla.
L'Elo si stima per massima verosimiglianza (modello di Bradley–Terry) con Random fissato a 0, sia
complessivo sia per fazione: in quel caso ogni giocatore ha un Elo da Marquise e uno da Eyrie, ogni
partita confronta l'Elo di fazione dei due, e l'ancora è Random da Marquise (il vantaggio di una
fazione finisce nei suoi Elo).
Solo per run a 2 fazioni (`Config.factions`): a 3–4 giocatori il confronto a coppie va ripensato.

Uso: uv run python -m rl.elo checkpoints/order_rs_seed0 checkpoints/order_rs_seed1 --games 20
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from rl.baselines import greedy_bot, random_bot
from rl.env import DATA
from rl.ppo import Config, Opponent, Policy, load, new_game, player_of, playing, tensors

K = np.log(10) / 400  # 400 punti Elo = vittoria 10 volte più probabile


def policy_bot(model: Policy) -> Opponent:
    """La policy come avversario: l'azione più probabile, come in `rl.ppo.evaluate`."""

    @torch.no_grad()
    def act(game, rng: np.random.Generator) -> int:
        logits, _ = model(*tensors([game.observe(game.decider)], [game.action_mask()], [game.adjacency()]))
        return int(logits.argmax())

    return act


def match(bot_a: Opponent, bot_b: Opponent, games: int, cfg: Config, seed: int) -> list[float]:
    """Punteggio di `bot_a` (vittoria 1, pareggio 0,5) per fazione di `bot_a`, su `games` partite che
    alternano la fazione di `bot_a` e chi gioca per primo (`games / 2` per fazione)."""
    map_json = (DATA / "maps" / f"{cfg.map_name}.json").read_text()
    cards_json = (DATA / "cards" / "base.json").read_text()
    factions = playing(cfg)
    assert len(factions) == 2, "la curva Elo è definita solo per partite a 2 fazioni"
    rng, score = np.random.default_rng(seed), [0.0, 0.0]
    for n in range(games):
        faction_a, first = n % 2, (n // 2) % 2
        order = factions[first:] + factions[:first]
        seat_a = player_of(factions[faction_a], order)
        g = new_game(map_json, cards_json, seed + n, cfg.random_suits, order)
        for _ in range(cfg.max_decisions):
            if g.winner is not None:
                break
            g.step((bot_a if g.decider == seat_a else bot_b)(g, rng))
            g.resolve_chances()
        score[faction_a] += 0.5 if g.winner is None else float(g.winner == seat_a)
    return score


def fit_elo(players: int, results: list[tuple[int, int, float, int]], anchor: int = 0) -> np.ndarray:
    """Elo di massima verosimiglianza da `(i, j, punteggio di i, partite)`, con `anchor` a 0.

    Ogni coppia riceve un pareggio fittizio in più, così un 100% dà un Elo finito."""
    i, j = (np.array([r[k] for r in results]) for k in (0, 1))
    score = np.array([r[2] for r in results]) + 0.5
    games = np.array([r[3] for r in results], float) + 1.0
    elo = np.zeros(players)
    for _ in range(2000):  # Newton sulla diagonale, smorzato
        p = 1 / (1 + np.exp(-K * (elo[i] - elo[j])))
        g, h = K * (score - games * p), K * K * games * p * (1 - p)
        grad, hess = np.zeros(players), np.full(players, 1e-9)
        np.add.at(grad, i, g)
        np.add.at(grad, j, -g)
        np.add.at(hess, i, h)
        np.add.at(hess, j, h)
        elo += 0.5 * grad / hess
        elo -= elo[anchor]
    return elo


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Correlazione di rango: 1 se `y` cresce sempre con `x`."""
    rx, ry = (np.argsort(np.argsort(v)).astype(float) for v in (x, y))
    return float(np.corrcoef(rx, ry)[0, 1])


def run_elo(run_dir: Path, games: int = 20, seed: int = 3 * 10**9) -> dict:
    """Torneo sui checkpoint di `run_dir`; scrive e restituisce `elo.json`."""
    paths = sorted(run_dir.glob("it*.pt"))
    models = [load(p) for p in paths]
    cfg = models[0][1]
    names = ["random", "greedy"] + [p.stem for p in paths]
    bots = [random_bot, greedy_bot] + [policy_bot(m) for m, _ in models]
    pairs = [(c, j) for c in range(2, len(bots)) for j in {0, 1, c - 1, c - 2} if j < c]
    # punteggio di a per fazione di a, su games / 2 partite ciascuna
    played = [(a, b, match(bots[a], bots[b], games, cfg, seed + 1000 * k)) for k, (a, b) in enumerate(sorted(pairs))]
    half = games // 2
    elo = fit_elo(len(bots), [(a, b, sum(s), games) for a, b, s in played])
    # giocatore (bot, fazione) = 2 * bot + fazione; in ogni partita le fazioni sono diverse
    by_faction = fit_elo(2 * len(bots), [(2 * a + f, 2 * b + 1 - f, s[f], half)
                                         for a, b, s in played for f in range(2)])
    by_faction = by_faction.reshape(len(bots), 2)
    iterations = np.array([int(torch.load(p, weights_only=True)["iteration"]) for p in paths])
    many = len(paths) > 1
    out = {"players": names, "elo": elo.round(1).tolist(), "iterations": iterations.tolist(),
           "games_per_pair": games, "spearman": spearman(iterations, elo[2:]) if many else None,
           "elo_by_faction": by_faction.round(1).tolist(),
           "spearman_by_faction": [spearman(iterations, by_faction[2:, f]) if many else None
                                   for f in range(2)],
           "results": [[names[a], names[b], s] for a, b, s in played]}
    (run_dir / "elo.json").write_text(json.dumps(out, indent=1))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--games", type=int, default=20, help="partite per coppia (multiplo di 4)")
    args = parser.parse_args()
    for run in args.runs:
        out = run_elo(run, args.games)
        sm, se = out["spearman_by_faction"]
        print(f"{run}: Spearman(iterazione, Elo) = {out['spearman']:.2f}, Marquise {sm:.2f}, Eyrie {se:.2f}")
        print(f"  {'':10s} {'totale':>7s} {'Marquise':>9s} {'Eyrie':>7s}")
        for name, elo, (m, e) in zip(out["players"], out["elo"], out["elo_by_faction"]):
            print(f"  {name:10s} {elo:7.0f} {m:9.0f} {e:7.0f}")


if __name__ == "__main__":
    main()
