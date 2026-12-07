"""Torneo offline disgiunto a 4 giocatori con confronto appaiato e z-test (T4.4, Fase 3.0).

Valuta una policy condivisa oppure un dizionario di specialisti per fazione (es. i 3 teacher v1)
su tutte e 4 le fazioni base, ruotando i seggi (Law 5.1.1) e tutti e 9 i personaggi del Vagabondo
(Law 9.3.1), contro `BC-v2 Hard`, `TuberAi` (`hard`, `medium`, `easy`) o `greedy`.

Esempi:
  uv run python -m rl.tournament \
    --arm-a checkpoints/distill_v2/student.pt \
    --arm-b marquise=checkpoints/gemini_v16_mixed/latest.pt,eyrie=checkpoints/ppo_bc20k_5000it_tuber_seed1/best.pt,alliance=checkpoints/gemini_v16_mixed/latest.pt,vagabond=checkpoints/t410_vagabond_all9_v4/latest.pt \
    --bc-checkpoint checkpoints/gemini_bc_v2_hard/bc_best.pt \
    --games-per-opp 72 --seed 88000 --min-ratio 0.90

  uv run python -m rl.tournament \
    --arm-a s0_v2.pt s1_v2.pt s2_v2.pt \
    --arm-b s0_v1.pt s1_v1.pt s2_v1.pt \
    --bc-checkpoint checkpoints/gemini_bc_v2_hard/bc_best.pt \
    --games-per-opp 72 --seed 88000 --out gate_result.json
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import numpy as np
import root_rs
import torch
import torch.nn as nn

from rl.baselines import greedy_bot
from rl.env import DATA
from rl.ppo import (
    FACTIONS,
    _resolve_vagabond_character,
    load,
    new_game,
    tensors,
    vagabond_character_actions,
)

VALID_OPPONENTS: tuple[str, ...] = ("bc", "hard", "medium", "easy", "greedy")
DEFAULT_OPPONENTS: tuple[str, ...] = ("bc", "hard", "medium", "easy")
CandidateMap = Mapping[str, nn.Module]


@dataclass(frozen=True)
class GameRecord:
    """Esito deterministico di una singola partita appaiata del torneo."""
    faction: str
    opponent: str
    game_idx: int
    seat: int
    vag_char: str
    seed: int
    score: float
    coalition: bool
    truncated: bool
    decisions: int

    @property
    def pair_key(self) -> tuple[str, str, int]:
        return (self.faction, self.opponent, self.game_idx)


@dataclass
class TournamentResult:
    """Risultati aggregati e per partita di un candidato."""
    name: str
    overall: float
    by_faction: dict[str, float]
    by_opponent: dict[str, float]
    by_faction_opponent: dict[str, dict[str, float]]
    vagabond_by_char: dict[str, float]
    coalitions: int
    truncated: int
    elapsed_s: float
    records: list[GameRecord]

    def to_dict(self, include_records: bool = False) -> dict[str, Any]:
        out: dict[str, Any] = {
            "name": self.name,
            "n_games": len(self.records),
            "overall": self.overall,
            "by_faction": self.by_faction,
            "by_opponent": self.by_opponent,
            "by_faction_opponent": self.by_faction_opponent,
            "vagabond_by_char": self.vagabond_by_char,
            "coalitions": self.coalitions,
            "truncated": self.truncated,
            "elapsed_s": self.elapsed_s,
        }
        if include_records:
            out["records"] = [asdict(r) for r in self.records]
        return out


def summarize_records(name: str, records: Sequence[GameRecord], elapsed_s: float = 0.0) -> TournamentResult:
    """Aggrega i record di partita per fazione, avversario e personaggio del Vagabondo."""
    by_fac_vals: dict[str, list[float]] = {}
    by_opp_vals: dict[str, list[float]] = {}
    by_fo_vals: dict[str, dict[str, list[float]]] = {}
    vag_char_vals: dict[str, list[float]] = {}
    coalitions = 0
    truncated = 0

    for r in records:
        by_fac_vals.setdefault(r.faction, []).append(r.score)
        by_opp_vals.setdefault(r.opponent, []).append(r.score)
        by_fo_vals.setdefault(r.faction, {}).setdefault(r.opponent, []).append(r.score)
        if r.faction == "vagabond":
            vag_char_vals.setdefault(r.vag_char, []).append(r.score)
        if r.coalition:
            coalitions += 1
        if r.truncated:
            truncated += 1

    by_faction = {f: float(np.mean(v)) for f, v in by_fac_vals.items()}
    by_opponent = {o: float(np.mean(v)) for o, v in by_opp_vals.items()}
    by_faction_opponent = {
        f: {o: float(np.mean(vs)) for o, vs in om.items()} for f, om in by_fo_vals.items()
    }
    vagabond_by_char = {c: float(np.mean(v)) for c, v in vag_char_vals.items()}
    overall = float(np.mean(list(by_faction.values()))) if by_faction else 0.0
    return TournamentResult(
        name=name,
        overall=overall,
        by_faction=by_faction,
        by_opponent=by_opponent,
        by_faction_opponent=by_faction_opponent,
        vagabond_by_char=vagabond_by_char,
        coalitions=coalitions,
        truncated=truncated,
        elapsed_s=elapsed_s,
        records=list(records),
    )


def paired_z(scores_a: Sequence[float], scores_b: Sequence[float]) -> dict[str, float | int]:
    """Statistica z appaiata per `scores_a - scores_b` sulle stesse partite."""
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError(f"lunghezze diverse nel confronto appaiato: {a.shape} vs {b.shape}")
    n = int(len(a))
    if n == 0:
        return {"n": 0, "mean_a": 0.0, "mean_b": 0.0, "delta": 0.0, "se": 0.0, "z": 0.0}
    diff = a - b
    delta = float(diff.mean())
    if n < 2:
        se = 0.0
    else:
        se = float(diff.std(ddof=1) / math.sqrt(n))
    z = float(delta / se) if se > 0.0 else (math.copysign(math.inf, delta) if delta != 0.0 else 0.0)
    return {
        "n": n,
        "mean_a": float(a.mean()),
        "mean_b": float(b.mean()),
        "delta": delta,
        "se": se,
        "z": z,
    }


def compare_arms(
    runs_a: Sequence[TournamentResult],
    runs_b: Sequence[TournamentResult],
    non_inferiority_z: float = -2.0,
    superiority_z: float = 2.0,
) -> dict[str, Any]:
    """Confronto appaiato multi-seed fra braccio A (es. `v2`) e braccio B (es. `v1`).

    Ogni run `i` di A è appaiato con il run `i` di B sulle stesse chiavi `(faction, opponent, game_idx)`.
    Criterio di non-inferiorità (piano PolicyV2 rev. 6): `overall.z >= -2` e nessuna fazione con `z < -2`.
    """
    if not runs_a or len(runs_a) != len(runs_b):
        raise ValueError(f"numero di seed non valido/diverso: {len(runs_a)} vs {len(runs_b)}")
    all_a: list[float] = []
    all_b: list[float] = []
    fac_a: dict[str, list[float]] = {}
    fac_b: dict[str, list[float]] = {}
    opp_a: dict[str, list[float]] = {}
    opp_b: dict[str, list[float]] = {}

    per_seed: list[dict[str, Any]] = []
    for seed_idx, (ra, rb) in enumerate(zip(runs_a, runs_b)):
        map_a = {r.pair_key: r for r in ra.records}
        map_b = {r.pair_key: r for r in rb.records}
        if map_a.keys() != map_b.keys():
            raise ValueError(f"chiavi partita diverse tra {ra.name!r} e {rb.name!r}")
        s_all_a: list[float] = []
        s_all_b: list[float] = []
        s_fac_a: dict[str, list[float]] = {}
        s_fac_b: dict[str, list[float]] = {}
        for key in sorted(map_a):
            fac, opp, _idx = key
            rec_a, rec_b = map_a[key], map_b[key]
            if rec_a.seed != rec_b.seed or rec_a.seat != rec_b.seat or rec_a.vag_char != rec_b.vag_char:
                raise ValueError(
                    f"seed/setup diversi su {key} tra {ra.name!r} "
                    f"(seed={rec_a.seed}, seat={rec_a.seat}, char={rec_a.vag_char}) e {rb.name!r} "
                    f"(seed={rec_b.seed}, seat={rec_b.seat}, char={rec_b.vag_char})"
                )
            sa, sb = rec_a.score, rec_b.score
            all_a.append(sa)
            all_b.append(sb)
            fac_a.setdefault(fac, []).append(sa)
            fac_b.setdefault(fac, []).append(sb)
            opp_a.setdefault(opp, []).append(sa)
            opp_b.setdefault(opp, []).append(sb)
            s_all_a.append(sa)
            s_all_b.append(sb)
            s_fac_a.setdefault(fac, []).append(sa)
            s_fac_b.setdefault(fac, []).append(sb)
        per_seed.append({
            "seed_idx": seed_idx,
            "name_a": ra.name,
            "name_b": rb.name,
            "overall": paired_z(s_all_a, s_all_b),
            "by_faction": {f: paired_z(s_fac_a[f], s_fac_b[f]) for f in sorted(s_fac_a)},
        })

    overall = paired_z(all_a, all_b)
    by_faction = {f: paired_z(fac_a[f], fac_b[f]) for f in sorted(fac_a)}
    by_opponent = {o: paired_z(opp_a[o], opp_b[o]) for o in sorted(opp_a)}
    non_inferior = bool(
        float(overall["z"]) >= non_inferiority_z
        and all(float(v["z"]) >= non_inferiority_z for v in by_faction.values())
    )
    superior = bool(
        float(overall["z"]) > superiority_z
        and all(float(v["z"]) >= non_inferiority_z for v in by_faction.values())
    )
    return {
        "n_seeds": len(runs_a),
        "overall": overall,
        "by_faction": by_faction,
        "by_opponent": by_opponent,
        "per_seed": per_seed,
        "non_inferior": non_inferior,
        "superior": superior,
    }


def check_distillation_ratio(
    student: TournamentResult,
    teacher: TournamentResult,
    min_ratio: float = 0.90,
) -> dict[str, Any]:
    """Verifica che lo studente raggiunga almeno `min_ratio` del win-rate teacher su ogni fazione."""
    ratios: dict[str, float] = {}
    failed: list[str] = []
    for fac, t_wr in teacher.by_faction.items():
        if fac not in student.by_faction:
            raise ValueError(f"fazione mancante nello studente: {fac!r}")
        s_wr = student.by_faction[fac]
        ratio = (s_wr / t_wr) if t_wr > 0.0 else (1.0 if s_wr >= 0.0 else 0.0)
        ratios[fac] = float(ratio)
        if ratio + 1e-12 < min_ratio:
            failed.append(fac)
    return {
        "min_ratio": min_ratio,
        "ratios": ratios,
        "failed_factions": failed,
        "passed": len(failed) == 0,
    }


def load_candidate_spec(spec: str, factions: Sequence[str] = FACTIONS) -> dict[str, nn.Module]:
    """Carica un checkpoint singolo (`path.pt`) oppure una mappa `fazione=path.pt,...` su CPU."""
    cache: dict[Path, nn.Module] = {}

    def _get(raw_path: str) -> nn.Module:
        path = Path(raw_path.strip())
        if path not in cache:
            model, _ = load(path)
            model.eval().requires_grad_(False)
            cache[path] = model
        return cache[path]

    if "=" not in spec:
        model = _get(spec)
        return {f: model for f in factions}

    mapping: dict[str, nn.Module] = {}
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"voce candidato malformata: {item!r} (atteso fazione=path.pt)")
        fac, path_str = item.split("=", 1)
        fac = fac.strip()
        if fac not in FACTIONS:
            raise ValueError(f"fazione sconosciuta: {fac!r}")
        mapping[fac] = _get(path_str)
    missing = [f for f in factions if f not in mapping]
    if missing:
        raise ValueError(f"fazioni mancanti nella specifica candidato: {missing}")
    return {f: mapping[f] for f in factions}


def _normalize_candidate(candidate: nn.Module | CandidateMap, factions: Sequence[str]) -> dict[str, nn.Module]:
    if isinstance(candidate, nn.Module):
        candidate.eval()
        return {f: candidate for f in factions}
    missing = [f for f in factions if f not in candidate]
    if missing:
        raise ValueError(f"fazioni mancanti nel candidato: {missing}")
    out = {f: candidate[f] for f in factions}
    for m in out.values():
        m.eval()
    return out


@torch.no_grad()
def evaluate_candidate(
    candidate: nn.Module | CandidateMap,
    name: str = "candidate",
    opponents: Sequence[str] = DEFAULT_OPPONENTS,
    bc_model: nn.Module | None = None,
    games_per_opp: int = 72,
    seed_base: int = 88_000,
    map_name: str = "fall",
    random_suits: bool = True,
    factions: Sequence[str] = FACTIONS,
    max_decisions: int = 3_000,
    digital_sympathy_vp: bool = False,
    batch_size: int = 16,
) -> TournamentResult:
    """Esegue il torneo offline 4p su seed deterministici e disgiunti dal training.

    - Law 5.1.1: ordine di turno casuale, seggio del candidato ruotato (`game_idx % 4`).
    - Law 9.3.1: personaggio del Vagabondo assegnato uniformemente sui 9 (`game_idx % 9`) su tutti i tavoli.
    - Law 9.2.8: la vittoria in Coalizione conta `1.0` se `seat in g.winners`; troncamento = `1/4`.
    - Law A.1: `random_suits=True` assegna i 12 segnalini seme casualmente.
    """
    for opp in opponents:
        if opp not in VALID_OPPONENTS:
            raise ValueError(f"avversario sconosciuto: {opp!r} (ammessi: {VALID_OPPONENTS})")
        if opp == "bc" and bc_model is None:
            raise ValueError("l'avversario 'bc' richiede `bc_model`")
    if bc_model is not None:
        bc_model.eval()
    if batch_size < 1:
        raise ValueError("batch_size deve essere >= 1")

    models = _normalize_candidate(candidate, factions)
    map_json = (DATA / "maps" / f"{map_name}.json").read_text()
    cards_json = (DATA / "cards" / "base.json").read_text()
    all_facs = list(range(len(FACTIONS)))
    probe = new_game(map_json, cards_json, 0, random_suits, all_facs, digital_sympathy_vp)
    char_actions, char_names = vagabond_character_actions(probe)
    n_chars = len(char_actions)

    t0 = time.perf_counter()
    records: list[GameRecord] = []

    for fac_name in factions:
        fac_idx = FACTIONS.index(fac_name)
        cand_model = models[fac_name]
        for opp_idx, opp_kind in enumerate(opponents):
            for chunk_start in range(0, games_per_opp, batch_size):
                chunk_end = min(chunk_start + batch_size, games_per_opp)
                slots: list[dict[str, Any]] = []
                for g_idx in range(chunk_start, chunk_end):
                    seed = seed_base + fac_idx * 100_000 + opp_idx * 10_000 + g_idx
                    rng = np.random.default_rng(seed)
                    # Law 5.1.1: permutazione degli avversari e rotazione esatta del seggio candidato
                    others = [int(f) for f in rng.permutation([f for f in all_facs if f != fac_idx])]
                    seat = g_idx % len(all_facs)
                    order = others[:seat] + [fac_idx] + others[seat:]
                    game = new_game(map_json, cards_json, seed, random_suits, order, digital_sympathy_vp)
                    c_idx = g_idx % n_chars
                    # Law 9.3.1: personaggio Vagabondo fisso e bilanciato sui 9 per evitare collasso
                    _resolve_vagabond_character(game, char_actions, c_idx, rng)
                    tuber = (
                        root_rs.TuberAi(opp_kind, seed=seed + 7)
                        if opp_kind in ("hard", "medium", "easy")
                        else None
                    )
                    slots.append({
                        "game_idx": g_idx,
                        "seed": seed,
                        "seat": seat,
                        "c_idx": c_idx,
                        "rng": rng,
                        "game": game,
                        "tuber": tuber,
                        "decisions": 0,
                        "done": game.winner is not None,
                    })

                active = [s for s in slots if not s["done"]]
                while active:
                    cand_wait: list[dict[str, Any]] = []
                    bc_wait: list[dict[str, Any]] = []
                    other_wait: list[dict[str, Any]] = []
                    for s in active:
                        d = s["game"].decider
                        if d == s["seat"]:
                            cand_wait.append(s)
                        elif opp_kind == "bc":
                            bc_wait.append(s)
                        else:
                            other_wait.append(s)

                    if cand_wait:
                        obs = [s["game"].observe(s["seat"]) for s in cand_wait]
                        masks = [s["game"].action_mask() for s in cand_wait]
                        adjs = [s["game"].adjacency() for s in cand_wait]
                        logits, _ = cand_model(*tensors(obs, masks, adjs))
                        actions = logits.argmax(dim=-1).tolist()
                        for s, a in zip(cand_wait, actions):
                            _advance_slot(s, int(a), char_actions, max_decisions)

                    if bc_wait:
                        assert bc_model is not None
                        obs = [s["game"].observe(s["game"].decider) for s in bc_wait]
                        masks = [s["game"].action_mask() for s in bc_wait]
                        adjs = [s["game"].adjacency() for s in bc_wait]
                        logits, _ = bc_model(*tensors(obs, masks, adjs))
                        actions = logits.argmax(dim=-1).tolist()
                        for s, a in zip(bc_wait, actions):
                            _advance_slot(s, int(a), char_actions, max_decisions)

                    for s in other_wait:
                        if opp_kind == "greedy":
                            a = greedy_bot(s["game"], s["rng"])
                        else:
                            a = s["tuber"](s["game"], s["rng"])
                        _advance_slot(s, int(a), char_actions, max_decisions)

                    active = [s for s in active if not s["done"]]

                for s in slots:
                    g = s["game"]
                    trunc = g.winner is None
                    winners = g.winners
                    # Law 9.2.8: la coalizione conta vittoria per entrambi i partner
                    won = (not trunc) and (s["seat"] in winners)
                    score = (1.0 / len(all_facs)) if trunc else float(won)
                    coal = bool(won and len(winners) > 1)
                    records.append(GameRecord(
                        faction=fac_name,
                        opponent=opp_kind,
                        game_idx=s["game_idx"],
                        seat=s["seat"],
                        vag_char=char_names[s["c_idx"]],
                        seed=s["seed"],
                        score=score,
                        coalition=coal,
                        truncated=trunc,
                        decisions=s["decisions"],
                    ))

    elapsed = time.perf_counter() - t0
    return summarize_records(name, records, elapsed_s=elapsed)


def _advance_slot(slot: dict[str, Any], action: int, char_actions: Sequence[int], max_decisions: int) -> None:
    g = slot["game"]
    g.step(action)
    g.resolve_chances()
    _resolve_vagabond_character(g, char_actions, slot["c_idx"], slot["rng"])
    slot["decisions"] += 1
    if g.winner is not None or slot["decisions"] >= max_decisions:
        slot["done"] = True


def _print_result(res: TournamentResult) -> None:
    fac_str = " ".join(f"{f[:1].upper()}={res.by_faction[f]*100:5.1f}%" for f in FACTIONS if f in res.by_faction)
    opp_str = " ".join(f"{o}={res.by_opponent[o]*100:5.1f}%" for o in res.by_opponent)
    print(
        f"[{res.name}] n={len(res.records)} ({res.elapsed_s:.1f}s) | "
        f"MEDIA={res.overall*100:5.2f}% | {fac_str} | {opp_str} | "
        f"coal={res.coalitions} trunc={res.truncated}",
        flush=True,
    )
    if res.vagabond_by_char:
        vc = " ".join(f"{c[:3]}={v*100:4.1f}%" for c, v in res.vagabond_by_char.items())
        print(f"  vagabondo: {vc}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Torneo offline disgiunto a 4 giocatori (T4.4)")
    p.add_argument("--arm-a", nargs="+", required=True, help="Checkpoint o fazione=path.pt,... (1+ seed)")
    p.add_argument("--arm-b", nargs="+", default=None, help="Braccio di riferimento opzionale (stesso numero di seed)")
    p.add_argument("--opponents", default=",".join(DEFAULT_OPPONENTS))
    p.add_argument("--bc-checkpoint", default="checkpoints/gemini_bc_v2_hard/bc_best.pt")
    p.add_argument("--factions", default=",".join(FACTIONS))
    p.add_argument("--games-per-opp", type=int, default=72, help="Consigliato multiplo di 36 (4 seggi × 9 personaggi)")
    p.add_argument("--seed", type=int, default=88_000)
    p.add_argument("--map-name", default="fall")
    p.add_argument("--random-suits", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--digital-sympathy-vp", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--max-decisions", type=int, default=3_000)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--min-ratio", type=float, default=None, help="Se impostato (es. 0.90), verifica arm-a >= min_ratio * arm-b per fazione")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--save-records", action=argparse.BooleanOptionalAction, default=False)
    args = p.parse_args()

    if args.threads > 0:
        torch.set_num_threads(args.threads)
    opps = [o.strip() for o in args.opponents.split(",") if o.strip()]
    facs = [f.strip() for f in args.factions.split(",") if f.strip()]
    bc_model: nn.Module | None = None
    if "bc" in opps:
        bc_model, _ = load(Path(args.bc_checkpoint))
        bc_model.eval().requires_grad_(False)

    runs_a: list[TournamentResult] = []
    for i, spec in enumerate(args.arm_a):
        cand = load_candidate_spec(spec, facs)
        res = evaluate_candidate(
            cand, name=f"A{i}:{Path(spec).parent.name if '=' not in spec else 'combo'}",
            opponents=opps, bc_model=bc_model, games_per_opp=args.games_per_opp,
            seed_base=args.seed + i * 1_000_000, map_name=args.map_name,
            random_suits=args.random_suits, factions=facs, max_decisions=args.max_decisions,
            digital_sympathy_vp=args.digital_sympathy_vp, batch_size=args.batch_size,
        )
        _print_result(res)
        runs_a.append(res)

    payload: dict[str, Any] = {
        "arm_a": [r.to_dict(include_records=args.save_records) for r in runs_a],
    }

    if args.arm_b is not None:
        runs_b: list[TournamentResult] = []
        for i, spec in enumerate(args.arm_b):
            cand = load_candidate_spec(spec, facs)
            res = evaluate_candidate(
                cand, name=f"B{i}:{Path(spec).parent.name if '=' not in spec else 'combo'}",
                opponents=opps, bc_model=bc_model, games_per_opp=args.games_per_opp,
                seed_base=args.seed + i * 1_000_000, map_name=args.map_name,
                random_suits=args.random_suits, factions=facs, max_decisions=args.max_decisions,
                digital_sympathy_vp=args.digital_sympathy_vp, batch_size=args.batch_size,
            )
            _print_result(res)
            runs_b.append(res)
        payload["arm_b"] = [r.to_dict(include_records=args.save_records) for r in runs_b]
        cmp_res = compare_arms(runs_a, runs_b)
        payload["comparison"] = cmp_res
        ov = cmp_res["overall"]
        print(
            f"\n=== CONFRONTO APPAIATO A - B ({cmp_res['n_seeds']} seed, n={ov['n']}) ===\n"
            f"  MEDIA: {ov['mean_a']*100:.2f}% vs {ov['mean_b']*100:.2f}% "
            f"(Δ={ov['delta']*100:+.2f} pt, SE={ov['se']*100:.2f}, z={ov['z']:+.2f})\n"
            f"  non_inferior (z >= -2): {cmp_res['non_inferior']} | superior (z > +2): {cmp_res['superior']}",
            flush=True,
        )
        for f, st in cmp_res["by_faction"].items():
            print(
                f"  {f:<10s}: {st['mean_a']*100:.2f}% vs {st['mean_b']*100:.2f}% "
                f"(Δ={st['delta']*100:+.2f} pt, z={st['z']:+.2f})",
                flush=True,
            )
        if len(cmp_res["per_seed"]) > 1:
            print("  Per seed:", flush=True)
            for ps in cmp_res["per_seed"]:
                pso = ps["overall"]
                f_str = " ".join(
                    f"{f[:1].upper()}{st['delta']*100:+.1f}"
                    for f, st in ps["by_faction"].items()
                )
                print(
                    f"    seed {ps['seed_idx']}: {pso['mean_a']*100:.2f}% vs {pso['mean_b']*100:.2f}% "
                    f"(Δ={pso['delta']*100:+.2f} pt, z={pso['z']:+.2f} | {f_str})",
                    flush=True,
                )
        if args.min_ratio is not None and len(runs_a) == 1 and len(runs_b) == 1:
            ret = check_distillation_ratio(runs_a[0], runs_b[0], min_ratio=args.min_ratio)
            payload["distillation_ratio"] = ret
            r_str = " ".join(f"{f}={v*100:.1f}%" for f, v in ret["ratios"].items())
            print(f"  ratio vs teacher (soglia {args.min_ratio*100:.0f}%): passed={ret['passed']} | {r_str}", flush=True)

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
