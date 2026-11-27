"""Arena di valutazione bot contro bot con win-rate per seggio (Marquise/Eyrie) ed Elo (T4.1).

Uso:
  uv run python -m rl.arena
  uv run python -m rl.arena --games 200 --seed 1000
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import root_rs

from rl.baselines import Bot, greedy_bot, random_bot
from rl.env import DATA

FACTIONS: tuple[str, str] = ("marquise", "eyrie")


@dataclass
class MatchupResult:
    """Risultato di una sfida tra `bot_a` e `bot_b` a seggi invertiti."""
    name_a: str
    name_b: str
    games_per_seat: int
    win_rate_seat0: float       # Win-rate di bot_a sul seggio 0 (Marquise), pareggi = 0.5
    win_rate_seat1: float       # Win-rate di bot_a sul seggio 1 (Eyrie), pareggi = 0.5
    wins_seat0: int
    wins_seat1: int
    draws_seat0: int
    draws_seat1: int
    mean_decisions: float

    @property
    def overall_win_rate(self) -> float:
        return 0.5 * (self.win_rate_seat0 + self.win_rate_seat1)


def play_game(
    map_json: str,
    cards_json: str,
    seat_bots: tuple[Bot, Bot],
    seed: int,
    rng: np.random.Generator,
    random_suits: bool = False,
    max_decisions: int = 3_000,
) -> tuple[int | None, int]:
    """Gioca una singola partita sul seed dato e restituisce `(winner, num_decisions)`."""
    game = root_rs.Game(map_json, cards_json, list(FACTIONS), seed, random_suits)
    game.resolve_chances()
    decisions = 0
    for _ in range(max_decisions):
        if game.winner is not None:
            break
        decider = game.decider
        if decider is None:
            break
        action = seat_bots[decider](game, rng)
        game.step(int(action))
        game.resolve_chances()
        decisions += 1
    return game.winner, decisions


def evaluate_pair(
    bot_a: Bot,
    bot_b: Bot,
    games_per_seat: int = 200,
    map_name: str = "fall",
    random_suits: bool = False,
    seed: int = 1000,
    max_decisions: int = 3_000,
    name_a: str = "greedy",
    name_b: str = "random",
) -> MatchupResult:
    """Gioca `games_per_seat` partite con `bot_a` come Marquise (seggio 0) e `games_per_seat`
    partite con `bot_a` come Eyrie (seggio 1) sugli stessi seed."""
    map_json = (DATA / "maps" / f"{map_name}.json").read_text()
    cards_json = (DATA / "cards" / "base.json").read_text()

    wins: list[int] = [0, 0]
    draws: list[int] = [0, 0]
    scores: list[float] = [0.0, 0.0]
    total_decisions = 0

    for seat in (0, 1):
        rng = np.random.default_rng(seed + seat)
        seat_bots = (bot_a, bot_b) if seat == 0 else (bot_b, bot_a)
        for n in range(games_per_seat):
            winner, decs = play_game(
                map_json=map_json,
                cards_json=cards_json,
                seat_bots=seat_bots,
                seed=seed + n,
                rng=rng,
                random_suits=random_suits,
                max_decisions=max_decisions,
            )
            total_decisions += decs
            if winner is None:
                draws[seat] += 1
                scores[seat] += 0.5
            elif winner == seat:
                wins[seat] += 1
                scores[seat] += 1.0

    return MatchupResult(
        name_a=name_a,
        name_b=name_b,
        games_per_seat=games_per_seat,
        win_rate_seat0=scores[0] / games_per_seat,
        win_rate_seat1=scores[1] / games_per_seat,
        wins_seat0=wins[0],
        wins_seat1=wins[1],
        draws_seat0=draws[0],
        draws_seat1=draws[1],
        mean_decisions=total_decisions / (2.0 * games_per_seat),
    )


def elo_diff_from_win_rate(win_rate: float) -> float:
    """Differenza di Elo corrispondente a un win-rate in (0, 1): `400 * log10(p / (1 - p))`."""
    p = min(max(win_rate, 1e-4), 1.0 - 1e-4)
    return 400.0 * math.log10(p / (1.0 - p))


def compute_elo(win_rates_vs_pool: dict[str, float], base_elo: float = 1000.0) -> dict[str, float]:
    """Calcola gli Elo dei bot ancorando l'ultimo/baseline a `base_elo` (o centrati su `base_elo`)."""
    if "random" in win_rates_vs_pool and len(win_rates_vs_pool) == 2:
        other = next(k for k in win_rates_vs_pool if k != "random")
        diff = elo_diff_from_win_rate(win_rates_vs_pool[other])
        return {"random": base_elo, other: base_elo + diff}

    out: dict[str, float] = {}
    for name, wr in win_rates_vs_pool.items():
        out[name] = base_elo + 0.5 * elo_diff_from_win_rate(wr)
    return out


def run_arena(
    games_per_seat: int = 200,
    map_name: str = "fall",
    random_suits: bool = False,
    seed: int = 1000,
    max_decisions: int = 3_000,
) -> dict[str, Any]:
    """Esegue il torneo tra le baseline (`greedy` vs `random`) e restituisce statistiche ed Elo."""
    t0 = time.perf_counter()
    res = evaluate_pair(
        bot_a=greedy_bot,
        bot_b=random_bot,
        games_per_seat=games_per_seat,
        map_name=map_name,
        random_suits=random_suits,
        seed=seed,
        max_decisions=max_decisions,
        name_a="greedy",
        name_b="random",
    )
    elapsed = time.perf_counter() - t0
    elos = compute_elo({"greedy": res.overall_win_rate, "random": 1.0 - res.overall_win_rate})
    return {
        "matchup": res,
        "elo": elos,
        "elapsed_s": elapsed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Arena bot contro bot con win-rate per seggio ed Elo (T4.1)")
    parser.add_argument("--games", type=int, default=200, help="Partite per seggio (totale = 2 * games)")
    parser.add_argument("--map-name", type=str, default="fall")
    parser.add_argument("--random-suits", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--max-decisions", type=int, default=3_000)
    args = parser.parse_args()

    out = run_arena(
        games_per_seat=args.games,
        map_name=args.map_name,
        random_suits=args.random_suits,
        seed=args.seed,
        max_decisions=args.max_decisions,
    )
    res: MatchupResult = out["matchup"]
    elos: dict[str, float] = out["elo"]
    print(
        f"Arena ({args.map_name}, random_suits={args.random_suits}, {res.games_per_seat} partite/seggio, "
        f"{out['elapsed_s']:.2f}s, media {res.mean_decisions:.0f} dec/partita):"
    )
    print(
        f"  Greedy (Marquise, seggio 0) vs Random (Eyrie, seggio 1): "
        f"{res.win_rate_seat0 * 100:5.1f}% ({res.wins_seat0}/{res.games_per_seat} vittorie, {res.draws_seat0} troncate)"
    )
    print(
        f"  Greedy (Eyrie, seggio 1) vs Random (Marquise, seggio 0): "
        f"{res.win_rate_seat1 * 100:5.1f}% ({res.wins_seat1}/{res.games_per_seat} vittorie, {res.draws_seat1} troncate)"
    )
    print(
        f"  Totale Greedy vs Random: {res.overall_win_rate * 100:5.1f}% | "
        f"Elo: greedy {elos['greedy']:.0f}, random {elos['random']:.0f} (+{elos['greedy'] - elos['random']:.0f})"
    )


if __name__ == "__main__":
    main()
