"""Test della distillazione DAgger per studenti v1 e v2 su Autunno (T4.4, Fase 3.1)."""
from __future__ import annotations

from dataclasses import asdict
import math

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from rl.distill import (
    DistillConfig,
    collect_dagger_round,
    distill_loss,
    pack_teacher_logits_fp16,
    train_distill,
)
from rl.ppo import FACTIONS, Config, Policy, PolicyV2, SelfPlay, load, make_model, viewer_faction


class _FactionSpy(nn.Module):
    """Avvolge un modello verificando che venga interrogato solo sulla propria fazione."""

    def __init__(self, inner: nn.Module, expected_faction: int | None = None, bias_value: float = 0.0):
        super().__init__()
        self.inner = inner
        self.expected_faction = expected_faction
        self.bias_value = bias_value
        self.calls = 0
        self.samples = 0

    def forward(self, clearings: torch.Tensor, global_: torch.Tensor, mask: torch.Tensor, adj: torch.Tensor):
        if self.expected_faction is not None:
            facs = viewer_faction(global_).tolist()
            assert all(f == self.expected_faction for f in facs), (
                f"teacher interrogato su fazione sbagliata: atteso {self.expected_faction}, visto {facs}"
            )
        self.calls += 1
        self.samples += len(clearings)
        logits, val = self.inner(clearings, global_, mask, adj)
        return logits, val + self.bias_value


def test_distill_loss_masked_zero_kl_tau_alpha_and_underflow_safe():
    mask = torch.tensor([
        [True, True, False, False],
        [True, False, False, False],  # mossa forzata
        [True, True, True, False],
    ])
    t_logits = torch.tensor([
        [2.0, -1.0, 9999.0, -9999.0],
        [3.0, 5000.0, -5000.0, 123.0],
        [50.0, -200.0, 49.0, 1e6],  # underflow su azione 1
    ])
    s_logits = torch.tensor([
        [2.0, -1.0, -8888.0, 7777.0],
        [0.5, -100.0, 200.0, -300.0],
        [50.0, -200.0, 49.0, -1e6],
    ], requires_grad=True)
    t_val = torch.tensor([0.2, -0.5, 0.8])
    s_val = torch.tensor([0.2, -0.5, 0.8], requires_grad=True)

    loss, kl, vf = distill_loss(s_logits, s_val, t_logits, t_val, mask, tau=1.0, alpha=0.5)
    assert torch.isfinite(loss) and torch.isfinite(kl) and torch.isfinite(vf)
    assert kl.item() < 1e-6 and vf.item() < 1e-12
    loss.backward()
    assert s_logits.grad is not None and torch.isfinite(s_logits.grad).all()
    # Nessun gradiente sulle azioni illegali
    assert float(s_logits.grad[~mask].abs().max()) == 0.0

    # Verifica formula esatta con tau=2.0 e alpha=0.5 su un caso non banale
    tl = torch.tensor([[1.2, -0.4, 99.0]])
    sl = torch.tensor([[0.1, 0.8, -99.0]])
    mk = torch.tensor([[True, True, False]])
    tv = torch.tensor([0.6])
    sv = torch.tensor([-0.2])
    tot, kl2, vf2 = distill_loss(sl, sv, tl, tv, mk, tau=2.0, alpha=0.5)
    q = F.softmax(tl[:, :2] / 2.0, dim=-1)
    lp = F.log_softmax(sl[:, :2] / 2.0, dim=-1)
    lq = F.log_softmax(tl[:, :2] / 2.0, dim=-1)
    expected_kl = float((q * (lq - lp)).sum() * 4.0)
    expected_vf = (0.6 - (-0.2)) ** 2
    assert math.isclose(float(kl2), expected_kl, rel_tol=1e-5)
    assert math.isclose(float(vf2), expected_vf, rel_tol=1e-6)
    assert math.isclose(float(tot), expected_kl + 0.5 * expected_vf, rel_tol=1e-5)


def test_pack_teacher_logits_fp16_preserves_legal_softmax():
    mask = torch.tensor([[True, True, False, True]])
    raw = torch.tensor([[1000.0, 998.5, -1e9, 996.0]])
    packed = pack_teacher_logits_fp16(raw, mask)
    assert packed.dtype == np.float16
    assert np.isfinite(packed).all()
    restored = torch.from_numpy(packed.astype(np.float32)).masked_fill(~mask, -1e9)
    p_orig = F.softmax(raw.masked_fill(~mask, -1e9), dim=-1)
    p_rest = F.softmax(restored, dim=-1)
    assert float((p_orig - p_rest).abs().max()) < 1e-3


def test_collect_dagger_round_routes_teachers_uniform_chars_and_student_share(tmp_path):
    torch.manual_seed(0)
    cfg_v1 = Config(hidden=16, arch="v1", gnn_rounds=2, envs=1, steps=1)
    g0 = SelfPlay(cfg_v1).games[0]
    teachers = {
        f: _FactionSpy(make_model(g0, cfg_v1).eval(), expected_faction=i, bias_value=float(i) * 10.0)
        for i, f in enumerate(FACTIONS)
    }
    student = _FactionSpy(make_model(g0, cfg_v1).eval(), expected_faction=None)

    # Round 0: student_share=0.0 -> lo studente non viene mai chiamato; tutti i 9 personaggi Vagabondo coperti
    shards0, stats0 = collect_dagger_round(
        teachers=teachers,
        student=student,
        out_dir=tmp_path / "r0",
        round_idx=0,
        games=9,
        student_share=0.0,
        tuber_table_share=0.5,
        seed=1234,
        max_decisions=30,
        batch_envs=4,
        shard_size=10_000,
    )
    assert shards0 and stats0["samples"] > 0
    assert student.calls == 0
    assert len(stats0["vagabond_chars"]) == 9
    assert stats0["tuber_tables"] > 0 and stats0["neural_tables"] > 0

    # Round 1: student_share=1.0 -> lo studente gioca i seggi neurali ma le etichette restano del teacher giusto
    for sp in teachers.values():
        sp.calls = 0
    shards1, stats1 = collect_dagger_round(
        teachers=teachers,
        student=student,
        out_dir=tmp_path / "r1",
        round_idx=1,
        games=8,
        student_share=1.0,
        tuber_table_share=0.0,
        seed=5678,
        max_decisions=25,
        batch_envs=4,
        shard_size=10_000,
    )
    assert shards1 and stats1["samples"] > 0
    assert student.calls > 0
    # Campionamento stocastico: su pesi casuali non coincide sempre con argmax
    assert stats1["non_greedy_frac"] > 0.0
    # Controlla che `teacher_value` contenga il bias `i * 10.0` della fazione che decide
    with np.load(shards1[0]) as d:
        facs = d["faction"]
        tvals = d["teacher_value"]
        assert np.isfinite(d["teacher_logits"]).all()
        for fi in range(len(FACTIONS)):
            sel = facs == fi
            if sel.any():
                assert np.all(np.abs(tvals[sel] - fi * 10.0) < 5.0)


def test_train_distill_end_to_end_v1_v2_reuse_round0_and_overfit(tmp_path):
    torch.manual_seed(7)
    base_cfg = Config(hidden=16, arch="v1", gnn_rounds=2, envs=1, steps=1)
    g0 = SelfPlay(base_cfg).games[0]
    t_path = tmp_path / "teacher.pt"
    torch.save({"model": make_model(g0, base_cfg).state_dict(), "config": asdict(base_cfg), "iteration": 1}, t_path)

    # Mappa diversa da Autunno rifiutata (i teacher sono allenati solo su Autunno)
    with pytest.raises(ValueError):
        train_distill(
            DistillConfig(
                map_name="winter",
                teacher_spec=str(t_path),
                games_per_round=2,
                student_shares=(0.0,),
            ),
            tmp_path / "bad_map",
        )

    out_v1 = tmp_path / "student_v1"
    cfg_s1 = DistillConfig(
        arch="v1",
        hidden=16,
        gnn_rounds=2,
        teacher_spec=str(t_path),
        student_shares=(0.0, 0.5),
        games_per_round=4,
        tuber_table_share=0.5,
        epochs_per_round=1,
        batch_size=32,
        max_decisions=30,
        batch_envs=4,
        device="auto",
        seed=0,
    )
    m_v1, summary_v1 = train_distill(cfg_s1, out_v1)
    assert isinstance(m_v1, Policy)
    assert all(p.device.type == "cpu" for p in m_v1.parameters())
    assert len(summary_v1["rounds"]) == 2
    # La validazione cresce ad ogni round DAgger (include anche gli stati del round 1)
    assert summary_v1["rounds"][1]["epochs"][-1]["val"]["n"] > summary_v1["rounds"][0]["epochs"][-1]["val"]["n"]
    # `student_best.pt` proviene sempre dall'ultimo round (non regredisce al round 0)
    raw_best_v1 = torch.load(out_v1 / "student_best.pt", weights_only=True)
    assert raw_best_v1["iteration"] > cfg_s1.epochs_per_round
    r0_dir = out_v1 / "shards" / "round_00"
    assert list(r0_dir.glob("shard_*.npz"))

    # Studente v2 riutilizza round_00 di v1 e riduce la loss in più epoche
    out_v2 = tmp_path / "student_v2"
    cfg_s2 = DistillConfig(
        arch="v2",
        hidden=16,
        gnn_rounds=4,
        teacher_spec=str(t_path),
        student_shares=(0.0, 0.5),
        games_per_round=4,
        tuber_table_share=0.5,
        epochs_per_round=4,
        batch_size=32,
        lr=3e-3,
        max_decisions=30,
        batch_envs=4,
        device="auto",
        reuse_round0_dir=str(r0_dir),
        seed=1,
    )
    m_v2, summary_v2 = train_distill(cfg_s2, out_v2)
    assert isinstance(m_v2, PolicyV2)
    assert summary_v2["rounds"][0]["reused"] is True
    ep_losses = [e["train_loss"] for e in summary_v2["rounds"][0]["epochs"]]
    assert ep_losses[-1] < ep_losses[0]

    # Checkpoint salvati strettamente su CPU e caricabili con rl.ppo.load
    for p, expected_cls in (
        (out_v1 / "student_latest.pt", Policy),
        (out_v1 / "student_best.pt", Policy),
        (out_v2 / "student_latest.pt", PolicyV2),
        (out_v2 / "student_best.pt", PolicyV2),
    ):
        raw = torch.load(p, weights_only=True)
        assert all(t.device.type == "cpu" for t in raw["model"].values())
        if expected_cls is PolicyV2:
            assert "default_adj" not in raw["model"]
        loaded, _ = load(p)
        assert isinstance(loaded, expected_cls)
        assert all(par.device.type == "cpu" for par in loaded.parameters())
