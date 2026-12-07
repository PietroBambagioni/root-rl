"""Distillazione stile DAgger su Autunno dai teacher specialisti v1 (T4.4, Fase 3.1).

Raccoglie traiettorie in più round con quota crescente giocata dallo studente (es. `0% -> 50% -> 80%`),
campionamento stocastico delle azioni, assegnazione uniforme dei 9 personaggi del Vagabondo
(Law 9.3.1) e una quota di tavoli contro `TuberAi mix` (es. 50%). Ogni stato di teacher/studente
è etichettato con logit e valore del **solo** teacher della fazione che decide.

Loss mascherata sulle azioni legali:
  L = KL(softmax(l_T / tau) || softmax(l_S / tau)) * tau^2 + alpha * MSE(V_T, V_S)

I checkpoint salvati (`student_best.pt`, `student_latest.pt`, `student_roundNN.pt`) contengono
sempre tensori CPU nel formato di `rl/ppo.py`, pronti per `--init-from`.

Esempio:
  uv run python -m rl.distill \
    --arch v1 --hidden 128 --gnn-rounds 2 \
    --games-per-round 5000 --student-shares 0.0,0.5,0.8 \
    --epochs-per-round 3 --device auto --out checkpoints/distill_v1_h128

  uv run python -m rl.distill \
    --arch v2 --hidden 192 --gnn-rounds 4 \
    --games-per-round 5000 --student-shares 0.0,0.5,0.8 \
    --epochs-per-round 3 --device auto \
    --reuse-round0-dir checkpoints/distill_v1_h128/shards/round_00 \
    --out checkpoints/distill_v2_h192
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import numpy as np
import root_rs
import torch
import torch.nn as nn
import torch.nn.functional as F

from rl.env import DATA
from rl.ppo import (
    FACTIONS,
    Config,
    Policy,
    PolicyV2,
    _resolve_vagabond_character,
    _sync_cpu_model,
    make_model,
    new_game,
    playing,
    resolve_update_device,
    tensors,
    vagabond_character_actions,
)
from rl.tournament import load_candidate_spec

DEFAULT_TEACHER_SPEC = (
    "marquise=checkpoints/gemini_v16_mixed/latest.pt,"
    "eyrie=checkpoints/ppo_bc20k_5000it_tuber_seed1/best.pt,"
    "alliance=checkpoints/gemini_v16_mixed/latest.pt,"
    "vagabond=checkpoints/t410_vagabond_all9_v4/latest.pt"
)


@dataclass
class DistillConfig:
    map_name: str = "fall"
    random_suits: bool = True
    arch: str = "v2"
    hidden: int = 192
    gnn_rounds: int = 4
    teacher_spec: str = DEFAULT_TEACHER_SPEC
    student_shares: tuple[float, ...] = (0.0, 0.5, 0.8)
    games_per_round: int = 5_000
    tuber_table_share: float = 0.5
    skip_forced: bool = False
    max_decisions: int = 3_000
    batch_envs: int = 64
    shard_size: int = 100_000
    tau: float = 1.0
    alpha: float = 0.5
    epochs_per_round: int = 3
    batch_size: int = 512
    lr: float = 1e-3
    lr_end_frac: float = 0.05
    weight_decay: float = 1e-4
    max_grad_norm: float = 1.0
    val_frac: float = 0.05
    device: str = "cpu"  # "cpu" | "auto" (cuda -> mps -> cpu)
    reuse_round0_dir: str = ""
    seed: int = 0
    threads: int = 4


def pack_teacher_logits_fp16(logits: torch.Tensor, mask: torch.Tensor) -> np.ndarray:
    """Sposta i logit legali sottraendo il massimo per riga e comprime in float16 senza overflow.

    `softmax((l - max(l)) / tau)` è invariante per traslazione costante; le posizioni illegali
    vengono azzerate e ri-mascherate in `distill_loss`.
    """
    masked = logits.detach().float().masked_fill(~mask, -1e9)
    has_legal = mask.any(dim=-1, keepdim=True)
    row_max = torch.where(has_legal, masked.amax(dim=-1, keepdim=True), torch.zeros_like(masked[:, :1]))
    shifted = (masked - row_max).clamp(min=-1000.0, max=0.0)
    packed = torch.where(mask, shifted, torch.zeros_like(shifted))
    return packed.cpu().numpy().astype(np.float16)


def distill_loss(
    student_logits: torch.Tensor,
    student_value: torch.Tensor,
    teacher_logits: torch.Tensor,
    teacher_value: torch.Tensor,
    mask: torch.Tensor,
    tau: float = 1.0,
    alpha: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """KL mascherata teacher||student scalata per `tau^2` + `alpha * MSE(V_T, V_S)`.

    Evita `0 * (-inf) = NaN` sulle azioni illegali o in underflow float32.
    """
    if tau <= 0.0:
        raise ValueError(f"tau deve essere > 0, ricevuto {tau}")
    t_masked = teacher_logits.float().masked_fill(~mask, -1e9)
    s_masked = student_logits.float().masked_fill(~mask, -1e9)
    log_q = F.log_softmax(t_masked / tau, dim=-1)
    q = log_q.exp().masked_fill(~mask, 0.0)
    log_p = F.log_softmax(s_masked / tau, dim=-1)
    active = mask & (q > 0.0)
    kl_terms = torch.where(active, q * (log_q - log_p), torch.zeros_like(q))
    kl = kl_terms.sum(dim=-1).mean() * (tau * tau)
    vf = F.mse_loss(student_value.float(), teacher_value.float())
    return kl + alpha * vf, kl, vf


def _flush_shard(
    out_dir: Path,
    shard_idx: int,
    buf_c: list[np.ndarray],
    buf_g: list[np.ndarray],
    buf_m: list[np.ndarray],
    buf_tl: list[np.ndarray],
    buf_tv: list[np.ndarray],
    buf_f: list[np.ndarray],
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"shard_{shard_idx:05d}.npz"
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        clearings=np.concatenate(buf_c, axis=0),
        global_=np.concatenate(buf_g, axis=0),
        mask=np.concatenate(buf_m, axis=0),
        teacher_logits=np.concatenate(buf_tl, axis=0),
        teacher_value=np.concatenate(buf_tv, axis=0),
        faction=np.concatenate(buf_f, axis=0),
    )
    tmp.replace(path)
    buf_c.clear()
    buf_g.clear()
    buf_m.clear()
    buf_tl.clear()
    buf_tv.clear()
    buf_f.clear()
    return path


def _draw_tuber_mix(rng: np.random.Generator) -> root_rs.TuberAi:
    """Stessa miscela di `SelfPlay._draw_tuber('mix')` in `rl/ppo.py`."""
    lv = str(rng.choice(("hard", "medium", "easy"), p=(0.50, 0.35, 0.15)))
    return root_rs.TuberAi(lv, seed=int(rng.integers(2**63)))


def _sample_actions(logits: torch.Tensor, mask: torch.Tensor, gen: torch.Generator) -> tuple[list[int], list[int]]:
    """Campionamento stocastico `Categorical(logits)` sulle sole azioni legali + `argmax`."""
    masked = logits.detach().float().masked_fill(~mask, -1e9)
    probs = F.softmax(masked, dim=-1)
    sampled = torch.multinomial(probs, num_samples=1, generator=gen).squeeze(-1)
    greedy = masked.argmax(dim=-1)
    return sampled.tolist(), greedy.tolist()


@torch.no_grad()
def collect_dagger_round(
    teachers: Mapping[str, nn.Module],
    student: nn.Module | None,
    out_dir: Path,
    round_idx: int,
    games: int,
    student_share: float,
    tuber_table_share: float = 0.5,
    seed: int = 0,
    map_name: str = "fall",
    random_suits: bool = True,
    max_decisions: int = 3_000,
    batch_envs: int = 64,
    shard_size: int = 100_000,
    skip_forced: bool = False,
) -> tuple[list[Path], dict[str, Any]]:
    """Raccoglie un round DAgger su Autunno e salva gli shard `.npz` compressi in `out_dir`.

    - Ogni teacher viene interrogato **esclusivamente** sugli stati della propria fazione.
    - Law 5.1.1: ordine di turno casuale per ogni partita.
    - Law 9.3.1: personaggio del Vagabondo ruotato uniformemente sui 9 in tutti i round.
    - Azioni campionate stocasticamente per coprire stati diversi.
    """
    if map_name != "fall":
        raise ValueError(f"i teacher v1 sono addestrati solo su Autunno ('fall'), ricevuto {map_name!r}")
    if not (0.0 <= student_share <= 1.0):
        raise ValueError(f"student_share deve essere in [0, 1], ricevuto {student_share}")
    if student_share > 0.0 and student is None:
        raise ValueError("student_share > 0 richiede `student`")
    for f in FACTIONS:
        if f not in teachers:
            raise ValueError(f"teacher mancante per fazione {f!r}")
        teachers[f].eval()
    if student is not None:
        student.eval()

    map_json = (DATA / "maps" / f"{map_name}.json").read_text()
    cards_json = (DATA / "cards" / "base.json").read_text()
    all_facs = list(range(len(FACTIONS)))
    probe = new_game(map_json, cards_json, 0, random_suits, all_facs)
    char_actions, char_names = vagabond_character_actions(probe)
    n_chars = len(char_actions)

    rng = np.random.default_rng(seed)
    gen = torch.Generator(device="cpu").manual_seed(int(seed) & 0x7FFF_FFFF_FFFF_FFFF)

    n_tuber = int(round(games * tuber_table_share))
    table_is_tuber = np.zeros(games, dtype=bool)
    table_is_tuber[:n_tuber] = True
    rng.shuffle(table_is_tuber)

    buf_c: list[np.ndarray] = []
    buf_g: list[np.ndarray] = []
    buf_m: list[np.ndarray] = []
    buf_tl: list[np.ndarray] = []
    buf_tv: list[np.ndarray] = []
    buf_f: list[np.ndarray] = []
    buffered = 0
    shards: list[Path] = []

    total_samples = 0
    fac_counts = np.zeros(len(FACTIONS), dtype=np.int64)
    char_counts: dict[str, int] = {}
    multi_action_turns = 0
    non_greedy_turns = 0
    student_turns = 0
    teacher_turns = 0
    truncated_games = 0

    t0 = time.perf_counter()
    next_game = 0

    def _spawn(g_idx: int) -> dict[str, Any]:
        # Law 5.1.1: ordine di turno casuale
        order = tuple(int(f) for f in rng.permutation(all_facs))
        g_seed = int(rng.integers(2**63))
        game = new_game(map_json, cards_json, g_seed, random_suits, order)
        # Law 9.3.1: rotazione uniforme sui 9 personaggi del Vagabondo
        c_idx = (round_idx * games + g_idx) % n_chars
        _resolve_vagabond_character(game, char_actions, c_idx, rng)
        cn = char_names[c_idx]
        char_counts[cn] = char_counts.get(cn, 0) + 1

        seat_kind: list[str] = []
        tubers: dict[int, root_rs.TuberAi] = {}
        is_tub = bool(table_is_tuber[g_idx])
        target_fac = g_idx % len(FACTIONS)
        for p, fac_i in enumerate(order):
            if is_tub and fac_i != target_fac:
                seat_kind.append("tuber")
                tubers[p] = _draw_tuber_mix(rng)
            else:
                use_student = (student_share > 0.0) and (rng.random() < student_share)
                seat_kind.append("student" if use_student else "teacher")
        return {
            "game": game,
            "order": order,
            "c_idx": c_idx,
            "seat_kind": seat_kind,
            "tubers": tubers,
            "decisions": 0,
        }

    active: list[dict[str, Any]] = []
    while next_game < games and len(active) < batch_envs:
        active.append(_spawn(next_game))
        next_game += 1

    while active:
        tuber_slots: list[dict[str, Any]] = []
        by_fac: list[list[tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray, str]]] = [
            [] for _ in range(len(FACTIONS))
        ]
        for s in active:
            g = s["game"]
            p = g.decider
            kind = s["seat_kind"][p]
            if kind == "tuber":
                tuber_slots.append(s)
            else:
                fac_i = s["order"][p]
                c_obs, g_obs = g.observe(p)
                m_obs = g.action_mask()
                by_fac[fac_i].append((s, c_obs, g_obs, m_obs, kind))

        # Passi `TuberAi` (non etichettati né registrati)
        for s in tuber_slots:
            g = s["game"]
            a = int(s["tubers"][g.decider](g, rng))
            g.step(a)
            g.resolve_chances()
            _resolve_vagabond_character(g, char_actions, s["c_idx"], rng)
            s["decisions"] += 1

        # Passi neurali: ogni fazione è etichettata dal proprio teacher
        student_query: list[tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray]] = []
        pending_steps: list[tuple[dict[str, Any], int]] = []

        for fac_i, items in enumerate(by_fac):
            if not items:
                continue
            obs_list = [(c, gl) for _, c, gl, _, _ in items]
            mask_list = [m for _, _, _, m, _ in items]
            adj_list = [s["game"].adjacency() for s, _, _, _, _ in items]
            ct, gt, mt, at_adj = tensors(obs_list, mask_list, adj_list)
            t_logits, t_val = teachers[FACTIONS[fac_i]](ct, gt, mt, at_adj)

            c_np = ct.numpy().astype(np.float16)
            g_np = gt.numpy().astype(np.float16)
            m_np = mt.numpy().astype(np.uint8)
            tl_np = pack_teacher_logits_fp16(t_logits, mt)
            tv_np = t_val.detach().cpu().numpy().astype(np.float32)

            if skip_forced:
                keep = m_np.sum(axis=-1) > 1
            else:
                keep = np.ones(len(items), dtype=bool)
            n_keep = int(keep.sum())
            if n_keep > 0:
                buf_c.append(c_np[keep])
                buf_g.append(g_np[keep])
                buf_m.append(m_np[keep])
                buf_tl.append(tl_np[keep])
                buf_tv.append(tv_np[keep])
                buf_f.append(np.full(n_keep, fac_i, dtype=np.uint8))
                buffered += n_keep
                total_samples += n_keep
                fac_counts[fac_i] += n_keep

            t_idx = [k for k, it in enumerate(items) if it[4] == "teacher"]
            if t_idx:
                sampled, greedy = _sample_actions(t_logits[t_idx], mt[t_idx], gen)
                legal_cnt = m_np[t_idx].sum(axis=-1)
                for k, a, ga, lc in zip(t_idx, sampled, greedy, legal_cnt):
                    pending_steps.append((items[k][0], a))
                    teacher_turns += 1
                    if lc > 1:
                        multi_action_turns += 1
                        if a != ga:
                            non_greedy_turns += 1

            for s, c_obs, g_obs, m_obs, kind in items:
                if kind == "student":
                    student_query.append((s, c_obs, g_obs, m_obs))

        if student_query:
            assert student is not None
            obs_s = [(c, gl) for _, c, gl, _ in student_query]
            mask_s = [m for _, _, _, m in student_query]
            adj_s = [s["game"].adjacency() for s, _, _, _ in student_query]
            ct_s, gt_s, mt_s, at_s = tensors(obs_s, mask_s, adj_s)
            s_logits, _ = student(ct_s, gt_s, mt_s, at_s)
            sampled_s, greedy_s = _sample_actions(s_logits, mt_s, gen)
            legal_s = mt_s.numpy().sum(axis=-1)
            for (s, _, _, _), a, ga, lc in zip(student_query, sampled_s, greedy_s, legal_s):
                pending_steps.append((s, a))
                student_turns += 1
                if lc > 1:
                    multi_action_turns += 1
                    if a != ga:
                        non_greedy_turns += 1

        for s, a in pending_steps:
            g = s["game"]
            g.step(a)
            g.resolve_chances()
            _resolve_vagabond_character(g, char_actions, s["c_idx"], rng)
            s["decisions"] += 1

        next_active: list[dict[str, Any]] = []
        for s in active:
            if s["game"].winner is not None or s["decisions"] >= max_decisions:
                if s["game"].winner is None:
                    truncated_games += 1
                if next_game < games:
                    next_active.append(_spawn(next_game))
                    next_game += 1
            else:
                next_active.append(s)
        active = next_active

        if buffered >= shard_size:
            shards.append(_flush_shard(out_dir, len(shards), buf_c, buf_g, buf_m, buf_tl, buf_tv, buf_f))
            buffered = 0

    if buffered > 0:
        shards.append(_flush_shard(out_dir, len(shards), buf_c, buf_g, buf_m, buf_tl, buf_tv, buf_f))

    stats = {
        "round": round_idx,
        "games": games,
        "student_share": student_share,
        "tuber_tables": n_tuber,
        "neural_tables": games - n_tuber,
        "truncated_games": truncated_games,
        "samples": total_samples,
        "shards": len(shards),
        "by_faction_samples": {FACTIONS[i]: int(fac_counts[i]) for i in range(len(FACTIONS))},
        "vagabond_chars": char_counts,
        "student_turns": student_turns,
        "teacher_turns": teacher_turns,
        "non_greedy_frac": float(non_greedy_turns / max(multi_action_turns, 1)),
        "seconds": round(time.perf_counter() - t0, 2),
        "reused": False,
    }
    return shards, stats


def _load_distill_shard(
    path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    with np.load(path) as d:
        return (
            d["clearings"],
            d["global_"],
            d["mask"],
            d["teacher_logits"],
            d["teacher_value"],
            d["faction"],
        )


@torch.no_grad()
def _eval_distill(
    model: nn.Module,
    val_items: Sequence[tuple[Path, slice | None]],
    adj_fall: torch.Tensor,
    batch_size: int,
    tau: float,
    alpha: float,
    dev: torch.device,
) -> dict[str, Any]:
    model.eval()
    loss_sum = 0.0
    kl_sum = 0.0
    vf_sum = 0.0
    correct = 0
    total = 0
    fac_ok = np.zeros(len(FACTIONS), dtype=np.int64)
    fac_tot = np.zeros(len(FACTIONS), dtype=np.int64)

    for path, sl in val_items:
        c, g, m, tl, tv, f = _load_distill_shard(path)
        if sl is not None:
            c, g, m, tl, tv, f = c[sl], g[sl], m[sl], tl[sl], tv[sl], f[sl]
        n = len(f)
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            ct = torch.from_numpy(c[start:end].astype(np.float32)).to(dev)
            gt = torch.from_numpy(g[start:end].astype(np.float32)).to(dev)
            mt = torch.from_numpy(m[start:end]).bool().to(dev)
            tlt = torch.from_numpy(tl[start:end].astype(np.float32)).to(dev)
            tvt = torch.from_numpy(tv[start:end].astype(np.float32)).to(dev)
            sl_out, sv_out = model(ct, gt, mt, adj_fall.expand(len(mt), -1, -1, -1))
            lo, kl, vf = distill_loss(sl_out, sv_out, tlt, tvt, mt, tau=tau, alpha=alpha)
            bs = end - start
            loss_sum += float(lo.item()) * bs
            kl_sum += float(kl.item()) * bs
            vf_sum += float(vf.item()) * bs
            t_arg = tlt.masked_fill(~mt, -1e9).argmax(dim=-1).cpu().numpy()
            s_arg = sl_out.argmax(dim=-1).cpu().numpy()
            hit = s_arg == t_arg
            correct += int(hit.sum())
            total += bs
            fb = f[start:end]
            for fi in range(len(FACTIONS)):
                sel = fb == fi
                fac_tot[fi] += int(sel.sum())
                fac_ok[fi] += int(hit[sel].sum())

    return {
        "loss": round(loss_sum / max(total, 1), 5),
        "kl": round(kl_sum / max(total, 1), 5),
        "vf": round(vf_sum / max(total, 1), 5),
        "top1": round(correct / max(total, 1), 4),
        "by_faction_top1": {
            FACTIONS[i]: round(float(fac_ok[i] / fac_tot[i]), 4) if fac_tot[i] > 0 else 0.0
            for i in range(len(FACTIONS))
        },
        "n": total,
    }


def train_distill(cfg: DistillConfig, out_dir: Path) -> tuple[Policy | PolicyV2, dict[str, Any]]:
    """Esegue la distillazione DAgger completa (raccolta + training aggregato su `0..r`).

    Restituisce lo studente su CPU e il dizionario riassuntivo salvato in `summary.json`.
    """
    if cfg.map_name != "fall":
        raise ValueError(f"distillazione consentita solo su Autunno ('fall'), ricevuto {cfg.map_name!r}")
    if not cfg.student_shares:
        raise ValueError("student_shares non può essere vuoto")
    if cfg.threads > 0:
        torch.set_num_threads(cfg.threads)
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    teachers = load_candidate_spec(cfg.teacher_spec, FACTIONS)
    dev = resolve_update_device(cfg.device)

    ppo_cfg = Config(
        map_name=cfg.map_name,
        factions=",".join(FACTIONS),
        random_suits=cfg.random_suits,
        random_vagabond_character=True,
        hidden=cfg.hidden,
        arch=cfg.arch,
        gnn_rounds=cfg.gnn_rounds,
        seed=cfg.seed,
    )
    map_json = (DATA / "maps" / f"{cfg.map_name}.json").read_text()
    cards_json = (DATA / "cards" / "base.json").read_text()
    probe = new_game(map_json, cards_json, cfg.seed, cfg.random_suits, playing(ppo_cfg))
    adj_fall = torch.as_tensor(probe.adjacency(), dtype=torch.float32, device=dev).unsqueeze(0)
    student_cpu = make_model(probe, ppo_cfg)
    assert isinstance(student_cpu, (Policy, PolicyV2))
    train_model = student_cpu if dev.type == "cpu" else copy.deepcopy(student_cpu).to(dev)
    opt = torch.optim.AdamW(train_model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "distill_metrics.jsonl"
    best_val_loss = float("inf")
    global_epoch = 0

    train_items: list[tuple[Path, slice | None]] = []
    val_items: list[tuple[Path, slice | None]] = []
    rounds_summary: list[dict[str, Any]] = []

    with metrics_path.open("w") as mf:
        for r_idx, s_share in enumerate(cfg.student_shares):
            r_dir = out_dir / "shards" / f"round_{r_idx:02d}"
            if r_idx == 0 and cfg.reuse_round0_dir:
                src = Path(cfg.reuse_round0_dir)
                r_shards = sorted(src.glob("shard_*.npz"))
                if not r_shards:
                    raise ValueError(f"nessuno shard trovato in reuse_round0_dir={src}")
                n_s = 0
                for p in r_shards:
                    with np.load(p) as d:
                        n_s += int(len(d["faction"]))
                c_stats: dict[str, Any] = {
                    "round": 0,
                    "student_share": s_share,
                    "samples": n_s,
                    "shards": len(r_shards),
                    "reused": True,
                    "source": str(src),
                }
            else:
                r_shards, c_stats = collect_dagger_round(
                    teachers=teachers,
                    student=student_cpu if s_share > 0.0 else None,
                    out_dir=r_dir,
                    round_idx=r_idx,
                    games=cfg.games_per_round,
                    student_share=s_share,
                    tuber_table_share=cfg.tuber_table_share,
                    seed=cfg.seed * 100_000 + r_idx * 1_000,
                    map_name=cfg.map_name,
                    random_suits=cfg.random_suits,
                    max_decisions=cfg.max_decisions,
                    batch_envs=cfg.batch_envs,
                    shard_size=cfg.shard_size,
                    skip_forced=cfg.skip_forced,
                )

            # Split di validazione su OGNI round DAgger (così `val` copre anche gli stati dello
            # studente) e reset di `best_val_loss` per round così `student_best.pt` non regredisce
            # mai a un round precedente; per `--init-from` resta comunque consigliato `student_latest.pt`.
            if len(r_shards) >= 2:
                n_val = max(1, int(round(len(r_shards) * cfg.val_frac)))
                for p in r_shards[:-n_val]:
                    train_items.append((p, None))
                for p in r_shards[-n_val:]:
                    val_items.append((p, None))
            else:
                with np.load(r_shards[0]) as d:
                    n0 = int(len(d["faction"]))
                cut = max(1, min(n0 - 1, int(n0 * (1.0 - cfg.val_frac)))) if n0 >= 2 else n0
                train_items.append((r_shards[0], slice(0, cut)))
                val_items.append((r_shards[0], slice(cut, n0) if cut < n0 else slice(0, n0)))
            best_val_loss = float("inf")

            print(
                f"[round {r_idx}] share={s_share:.2f} shards={len(r_shards)} "
                f"samples={c_stats['samples']:,} reused={c_stats.get('reused', False)}",
                flush=True,
            )

            round_epochs: list[dict[str, Any]] = []
            for ep in range(1, cfg.epochs_per_round + 1):
                global_epoch += 1
                t_ep = time.perf_counter()
                frac = (ep - 1) / max(cfg.epochs_per_round - 1, 1)
                cur_lr = cfg.lr * (cfg.lr_end_frac + 0.5 * (1.0 - cfg.lr_end_frac) * (1.0 + np.cos(np.pi * frac)))
                for group in opt.param_groups:
                    group["lr"] = float(cur_lr)

                train_model.train()
                order = rng.permutation(len(train_items))
                tr_loss = 0.0
                tr_kl = 0.0
                tr_vf = 0.0
                tr_ok = 0
                tr_tot = 0

                for idx in order:
                    path, sl = train_items[int(idx)]
                    c, g, m, tl, tv, _f = _load_distill_shard(path)
                    if sl is not None:
                        c, g, m, tl, tv = c[sl], g[sl], m[sl], tl[sl], tv[sl]
                    perm = rng.permutation(len(tv))
                    for start in range(0, len(tv), cfg.batch_size):
                        bidx = perm[start : start + cfg.batch_size]
                        ct = torch.from_numpy(c[bidx].astype(np.float32)).to(dev)
                        gt = torch.from_numpy(g[bidx].astype(np.float32)).to(dev)
                        mt = torch.from_numpy(m[bidx]).bool().to(dev)
                        tlt = torch.from_numpy(tl[bidx].astype(np.float32)).to(dev)
                        tvt = torch.from_numpy(tv[bidx].astype(np.float32)).to(dev)
                        s_logits, s_val = train_model(ct, gt, mt, adj_fall.expand(len(mt), -1, -1, -1))
                        loss, kl, vf = distill_loss(s_logits, s_val, tlt, tvt, mt, tau=cfg.tau, alpha=cfg.alpha)
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        nn.utils.clip_grad_norm_(train_model.parameters(), cfg.max_grad_norm)
                        opt.step()
                        with torch.no_grad():
                            bs = len(bidx)
                            tr_loss += float(loss.item()) * bs
                            tr_kl += float(kl.item()) * bs
                            tr_vf += float(vf.item()) * bs
                            t_arg = tlt.masked_fill(~mt, -1e9).argmax(dim=-1)
                            tr_ok += int((s_logits.argmax(dim=-1) == t_arg).sum().item())
                            tr_tot += bs

                val_m = _eval_distill(train_model, val_items, adj_fall, cfg.batch_size * 2, cfg.tau, cfg.alpha, dev)
                if train_model is not student_cpu:
                    _sync_cpu_model(train_model, student_cpu)
                dt = time.perf_counter() - t_ep
                ep_row: dict[str, Any] = {
                    "round": r_idx,
                    "epoch": ep,
                    "global_epoch": global_epoch,
                    "seconds": round(dt, 2),
                    "lr": round(float(cur_lr), 6),
                    "train_samples": tr_tot,
                    "train_loss": round(tr_loss / max(tr_tot, 1), 5),
                    "train_kl": round(tr_kl / max(tr_tot, 1), 5),
                    "train_vf": round(tr_vf / max(tr_tot, 1), 5),
                    "train_top1": round(tr_ok / max(tr_tot, 1), 4),
                    "val": val_m,
                }
                round_epochs.append(ep_row)
                mf.write(json.dumps(ep_row) + "\n")
                mf.flush()
                print(
                    f"  [r{r_idx} ep {ep}/{cfg.epochs_per_round}] ({dt:.1f}s) "
                    f"tr={ep_row['train_loss']:.4f} (kl={ep_row['train_kl']:.4f} vf={ep_row['train_vf']:.4f} "
                    f"top1={ep_row['train_top1']*100:.2f}%) | "
                    f"val={val_m['loss']:.4f} (kl={val_m['kl']:.4f} vf={val_m['vf']:.4f} "
                    f"top1={val_m['top1']*100:.2f}%)",
                    flush=True,
                )
                # Salvataggio rigorosamente dalla copia CPU
                ckpt = {"model": student_cpu.state_dict(), "config": asdict(ppo_cfg), "iteration": global_epoch}
                torch.save(ckpt, out_dir / "student_latest.pt")
                if float(val_m["loss"]) < best_val_loss:
                    best_val_loss = float(val_m["loss"])
                    torch.save(ckpt, out_dir / "student_best.pt")

            torch.save(
                {"model": student_cpu.state_dict(), "config": asdict(ppo_cfg), "iteration": global_epoch},
                out_dir / f"student_round{r_idx:02d}.pt",
            )
            rounds_summary.append({**c_stats, "epochs": round_epochs})

    summary: dict[str, Any] = {
        "config": {**asdict(cfg), "student_shares": list(cfg.student_shares)},
        "device_resolved": dev.type,
        "params": sum(p.numel() for p in student_cpu.parameters()),
        "best_val_loss": best_val_loss,
        "rounds": rounds_summary,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return student_cpu, summary


def main() -> None:
    p = argparse.ArgumentParser(description="Distillazione DAgger su Autunno (T4.4, Fase 3.1)")
    p.add_argument("--arch", choices=("v1", "v2"), default="v2")
    p.add_argument("--hidden", type=int, default=192)
    p.add_argument("--gnn-rounds", type=int, default=4)
    p.add_argument("--teacher-spec", default=DEFAULT_TEACHER_SPEC)
    p.add_argument("--student-shares", default="0.0,0.5,0.8")
    p.add_argument("--games-per-round", type=int, default=5_000)
    p.add_argument("--tuber-table-share", type=float, default=0.5)
    p.add_argument("--skip-forced", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--max-decisions", type=int, default=3_000)
    p.add_argument("--batch-envs", type=int, default=64)
    p.add_argument("--shard-size", type=int, default=100_000)
    p.add_argument("--tau", type=float, default=1.0)
    p.add_argument("--alpha", type=float, default=0.5)
    p.add_argument("--epochs-per-round", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--lr-end-frac", type=float, default=0.05)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--val-frac", type=float, default=0.05)
    p.add_argument("--device", choices=("cpu", "auto"), default="cpu")
    p.add_argument("--reuse-round0-dir", default="")
    p.add_argument("--random-suits", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    shares = tuple(float(x.strip()) for x in args.student_shares.split(",") if x.strip())
    cfg = DistillConfig(
        arch=args.arch,
        hidden=args.hidden,
        gnn_rounds=args.gnn_rounds,
        teacher_spec=args.teacher_spec,
        student_shares=shares,
        games_per_round=args.games_per_round,
        tuber_table_share=args.tuber_table_share,
        skip_forced=args.skip_forced,
        max_decisions=args.max_decisions,
        batch_envs=args.batch_envs,
        shard_size=args.shard_size,
        tau=args.tau,
        alpha=args.alpha,
        epochs_per_round=args.epochs_per_round,
        batch_size=args.batch_size,
        lr=args.lr,
        lr_end_frac=args.lr_end_frac,
        weight_decay=args.weight_decay,
        max_grad_norm=args.max_grad_norm,
        val_frac=args.val_frac,
        device=args.device,
        reuse_round0_dir=args.reuse_round0_dir,
        random_suits=args.random_suits,
        seed=args.seed,
        threads=args.threads,
    )
    train_distill(cfg, args.out)


if __name__ == "__main__":
    main()
