"""Test del torneo offline disgiunto a 4 giocatori con confronto appaiato (T4.4, Fase 3.0)."""
from __future__ import annotations

from dataclasses import asdict
import math

import numpy as np
import pytest
import torch

from rl.ppo import FACTIONS, Config, SelfPlay, make_model
from rl.tournament import (
    GameRecord,
    TournamentResult,
    check_distillation_ratio,
    compare_arms,
    evaluate_candidate,
    load_candidate_spec,
    paired_z,
    summarize_records,
)


def _make_record(faction: str, opp: str, idx: int, score: float) -> GameRecord:
    return GameRecord(
        faction=faction,
        opponent=opp,
        game_idx=idx,
        seat=idx % 4,
        vag_char="thief",
        seed=88000 + idx,
        score=score,
        coalition=False,
        truncated=False,
        decisions=50,
    )


def test_paired_z_exact_and_edge_cases():
    a = [1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0]
    b = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]
    diff = np.array(a) - np.array(b)
    expected_delta = float(diff.mean())
    expected_se = float(diff.std(ddof=1) / math.sqrt(len(diff)))
    stats = paired_z(a, b)
    assert stats["n"] == len(a)
    assert math.isclose(stats["delta"], expected_delta, rel_tol=1e-9)
    assert math.isclose(stats["se"], expected_se, rel_tol=1e-9)
    assert math.isclose(stats["z"], expected_delta / expected_se, rel_tol=1e-9)

    tied = paired_z(a, a)
    assert tied["delta"] == 0.0 and tied["se"] == 0.0 and tied["z"] == 0.0

    with pytest.raises(ValueError):
        paired_z([1.0, 0.0], [1.0])


def test_compare_arms_non_inferiority_overall_and_per_faction():
    # Pareggio esatto su 2 seed: passa non-inferiorità (`z >= -2`), non superiorità (`z > +2`)
    def make_run(scores_by_fac: dict[str, list[float]]) -> TournamentResult:
        recs = [
            _make_record(fac, "hard", i, sc)
            for fac, vals in scores_by_fac.items()
            for i, sc in enumerate(vals)
        ]
        return summarize_records("cand", recs)

    base = {f: [0.0, 1.0] * 10 for f in FACTIONS}
    tie_cmp = compare_arms([make_run(base), make_run(base)], [make_run(base), make_run(base)])
    assert tie_cmp["non_inferior"] is True
    assert tie_cmp["superior"] is False
    assert tie_cmp["overall"]["z"] == 0.0

    # Una sola fazione (`alliance`) crolla con z < -2 mentre le altre compensano: DEVE fallire
    cand_bad_fac = {
        "marquise": [1.0] * 20,
        "eyrie": [0.0, 1.0] * 10,
        "alliance": [0.0] * 20,
        "vagabond": [0.0, 1.0] * 10,
    }
    bad_cmp = compare_arms([make_run(cand_bad_fac)], [make_run(base)])
    assert bad_cmp["overall"]["z"] >= -2.0
    assert bad_cmp["by_faction"]["alliance"]["z"] < -2.0
    assert bad_cmp["non_inferior"] is False

    # Tutte le fazioni leggermente sotto con z complessivo < -2: DEVE fallire
    all_worse = {f: [0.0] * 16 + [1.0] * 4 for f in FACTIONS}
    worse_cmp = compare_arms([make_run(all_worse)], [make_run(base)])
    assert worse_cmp["overall"]["z"] < -2.0
    assert worse_cmp["non_inferior"] is False

    # Disallineamento chiavi, seed o numero seed
    with pytest.raises(ValueError):
        compare_arms([make_run(base)], [make_run(base), make_run(base)])
    shifted = summarize_records("x", [_make_record("marquise", "easy", 0, 1.0)])
    with pytest.raises(ValueError):
        compare_arms([shifted], [make_run(base)])

    # Stesse chiavi `(faction, opponent, game_idx)` ma `seed` diverso -> DEVE sollevare ValueError
    rec_a = [_make_record("marquise", "hard", 0, 1.0)]
    rec_b_diff_seed = [
        GameRecord(
            faction="marquise", opponent="hard", game_idx=0, seat=0, vag_char="thief",
            seed=99999, score=0.0, coalition=False, truncated=False, decisions=50,
        )
    ]
    with pytest.raises(ValueError, match="seed"):
        compare_arms([summarize_records("a", rec_a)], [summarize_records("b", rec_b_diff_seed)])

    # Delta per singolo seed esposto in `per_seed`
    assert len(tie_cmp["per_seed"]) == 2
    assert tie_cmp["per_seed"][0]["seed_idx"] == 0
    assert tie_cmp["per_seed"][1]["seed_idx"] == 1
    assert tie_cmp["per_seed"][0]["overall"]["delta"] == 0.0
    assert set(tie_cmp["per_seed"][0]["by_faction"].keys()) == set(FACTIONS)


def test_check_distillation_ratio_threshold():
    teacher = summarize_records(
        "teacher",
        [
            _make_record("marquise", "hard", 0, 0.8),
            _make_record("eyrie", "hard", 0, 0.8),
            _make_record("alliance", "hard", 0, 0.5),
            _make_record("vagabond", "hard", 0, 0.5),
        ],
    )
    good = summarize_records(
        "good",
        [
            _make_record("marquise", "hard", 0, 0.72),  # 0.90 esatto
            _make_record("eyrie", "hard", 0, 0.76),
            _make_record("alliance", "hard", 0, 0.46),
            _make_record("vagabond", "hard", 0, 0.45),
        ],
    )
    ok = check_distillation_ratio(good, teacher, min_ratio=0.90)
    assert ok["passed"] is True
    assert math.isclose(ok["ratios"]["marquise"], 0.90, rel_tol=1e-9)

    weak = summarize_records(
        "weak",
        [
            _make_record("marquise", "hard", 0, 0.80),
            _make_record("eyrie", "hard", 0, 0.80),
            _make_record("alliance", "hard", 0, 0.42),  # 0.84 < 0.90
            _make_record("vagabond", "hard", 0, 0.50),
        ],
    )
    fail = check_distillation_ratio(weak, teacher, min_ratio=0.90)
    assert fail["passed"] is False
    assert fail["ratios"]["alliance"] < 0.90


def test_load_candidate_spec_single_and_per_faction(tmp_path):
    cfg1 = Config(hidden=16, arch="v1", gnn_rounds=2, envs=1, steps=1)
    cfg2 = Config(hidden=16, arch="v2", gnn_rounds=4, envs=1, steps=1)
    g = SelfPlay(cfg1).games[0]
    p1 = tmp_path / "m1.pt"
    p2 = tmp_path / "m2.pt"
    torch.save({"model": make_model(g, cfg1).state_dict(), "config": asdict(cfg1), "iteration": 1}, p1)
    torch.save({"model": make_model(g, cfg2).state_dict(), "config": asdict(cfg2), "iteration": 1}, p2)

    single = load_candidate_spec(str(p2))
    assert set(single.keys()) == set(FACTIONS)
    assert single["marquise"] is single["vagabond"]

    spec = f"marquise={p1},eyrie={p2},alliance={p1},vagabond={p2}"
    combo = load_candidate_spec(spec)
    assert combo["marquise"] is combo["alliance"]
    assert combo["eyrie"] is combo["vagabond"]
    assert combo["marquise"] is not combo["eyrie"]

    with pytest.raises(ValueError):
        load_candidate_spec(f"marquise={p1},eyrie={p2}")
    with pytest.raises(ValueError):
        load_candidate_spec(f"marquise={p1},eyrie={p2},alliance={p1},lizard={p2}")


def test_evaluate_candidate_rotates_seats_all_9_chars_and_is_deterministic():
    torch.manual_seed(0)
    cfg_v2 = Config(hidden=16, arch="v2", gnn_rounds=4, envs=1, steps=1)
    cfg_v1 = Config(hidden=16, arch="v1", gnn_rounds=2, envs=1, steps=1)
    g0 = SelfPlay(cfg_v2).games[0]
    m_v2 = make_model(g0, cfg_v2).eval()
    bc_m = make_model(g0, cfg_v1).eval()

    res_seq = evaluate_candidate(
        candidate=m_v2,
        name="v2_tiny",
        opponents=("easy", "bc"),
        bc_model=bc_m,
        games_per_opp=9,
        seed_base=88000,
        max_decisions=40,
        batch_size=1,
    )
    # 4 fazioni × 2 avversari × 9 partite = 72 partite totali
    assert len(res_seq.records) == 4 * 2 * 9
    assert len(res_seq.vagabond_by_char) == 9
    # Verifica che tutti e 9 i personaggi siano coperti esattamente 1 volta per (fazione, avversario)
    for fac in FACTIONS:
        for opp in ("easy", "bc"):
            sub = [r for r in res_seq.records if r.faction == fac and r.opponent == opp]
            assert len(sub) == 9
            assert len({r.vag_char for r in sub}) == 9
            assert [r.seat for r in sub] == [i % 4 for i in range(9)]
    # Partite troncate a max_decisions=40 ricevono 1/4 = 0.25
    assert all(r.score == 0.25 for r in res_seq.records if r.truncated)

    # Riproducibilità esatta e coerenza con valutazione a batch (`batch_size=4`)
    res_bat = evaluate_candidate(
        candidate=m_v2,
        name="v2_tiny",
        opponents=("easy", "bc"),
        bc_model=bc_m,
        games_per_opp=9,
        seed_base=88000,
        max_decisions=40,
        batch_size=4,
    )
    assert [(r.faction, r.opponent, r.game_idx, r.seed, r.vag_char, r.score, r.decisions) for r in res_seq.records] == [
        (r.faction, r.opponent, r.game_idx, r.seed, r.vag_char, r.score, r.decisions) for r in res_bat.records
    ]

    # Routing per fazione con dizionario di specialisti
    combo = {f: (m_v2 if f in ("marquise", "alliance") else bc_m) for f in FACTIONS}
    res_combo = evaluate_candidate(
        candidate=combo,
        name="combo",
        opponents=("easy",),
        games_per_opp=4,
        seed_base=91000,
        max_decisions=30,
        batch_size=2,
    )
    assert len(res_combo.records) == 16
