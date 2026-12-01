"""Benchmark dell'agente contro le IA ufficiali del gioco digitale (T4.7, solo locale).

Avvia N bottle CrossOver in parallelo (`HeadlessRunner` + `BridgeClient` su TCP locale),
fa giocare un checkpoint PPO/BC su tutte e 4 le fazioni contro i profili `Easy` (0), `Medium` (1)
e `Hard` (2), verifica a fine partita 0 differenze motore/gioco tramite `oracle_to_replay.py` +
`root_rs.replay_samples`, e salva `metrics.jsonl`, `summary.json` e `report.html`.

Uso tipico:
  uv run python tools/eval_oracle.py \
      --checkpoint checkpoints/ppo_bc20k_2500it_seed1/best.pt \
      --games-per-level 40 --levels easy,medium,hard --bottles 4 \
      --out checkpoints/eval_oracle_ppo2500
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import html
import json
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

CX_WINE = Path.home() / "Applications/CrossOver.app/Contents/SharedSupport/CrossOver/bin/wine"
BOTTLES_DIR = Path.home() / "Library/Application Support/CrossOver/Bottles"

LEVEL_TO_ID: dict[str, int] = {"easy": 0, "medium": 1, "hard": 2}
ORACLE_FACTIONS: tuple[str, ...] = (
    "MarquiseDeCat",
    "EyrieDynasties",
    "WoodlandAlliance",
    "Vagabond",
)
SHORT_NAME: dict[str, str] = {
    "MarquiseDeCat": "Marquise",
    "EyrieDynasties": "Eyrie",
    "WoodlandAlliance": "Alliance",
    "Vagabond": "Vagabond",
}
SKIP_SYNC_PROMPTS = {
    "tuber.canis.actions.VagabondActions.VagabondDamageActionSelections",
    "tuber.canis.actions.VagabondActions.ChooseQuestOption",
}


def _win_path(p: Path) -> str:
    return "Z:" + str(p.resolve()).replace("/", "\\")


def _sync_plugin(bottles: int) -> None:
    subprocess.run(["dotnet", "build", "oracle/RootOracle", "-c", "Release"], cwd=ROOT, check=True)
    src = BOTTLES_DIR / "root-oracle/drive_c/Root/BepInEx/plugins/RootOracle"
    for i in range(2, bottles + 1):
        bdir = BOTTLES_DIR / f"root-oracle-{i}"
        if not bdir.is_dir():
            raise SystemExit(f"manca la bottle {bdir.name}: esegui tools/clone_oracle_bottles.sh {bottles}")
        dst = bdir / "drive_c/Root/BepInEx/plugins/RootOracle"
        shutil.copytree(src, dst, dirs_exist_ok=True)


def _run_worker(
    bottle_idx: int,
    jobs: list[dict[str, Any]],
    checkpoint: str,
    log_dir: str,
    random_suits: bool,
    keep_logs: bool,
    timeout_s: int,
) -> list[dict[str, Any]]:
    """Esegue un lotto di partite in una singola bottle Wine persistente (startup pagato 1 volta)."""
    import root_rs
    from oracle_to_replay import convert
    from rl.oracle_bridge import OracleSession, make_ppo_policy_fn

    if not jobs:
        return []

    bottle = "root-oracle" if bottle_idx == 1 else f"root-oracle-{bottle_idx}"
    out_dir = Path(log_dir) / f"bottle_{bottle_idx}"
    out_dir.mkdir(parents=True, exist_ok=True)
    map_json = (ROOT / "data/maps/fall.json").read_text()
    cards_json = (ROOT / "data/cards/base.json").read_text()
    policy_fn = make_ppo_policy_fn(Path(checkpoint), threads=1)

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    port = srv.getsockname()[1]
    srv.listen(1)
    srv.settimeout(60.0)

    first_tmpl = Path(jobs[0]["template"])
    env = os.environ.copy()
    env.update(
        {
            "ROOT_HEADLESS": "1",
            "ROOT_BRIDGE_PORT": str(port),
            "ROOT_HEADLESS_TEMPLATE": _win_path(first_tmpl),
            "ROOT_HEADLESS_OUT": _win_path(out_dir),
            "ROOT_HEADLESS_LOG": "1",
            "ROOT_HEADLESS_TIMEOUT": str(timeout_s),
        }
    )
    proc = subprocess.Popen(
        [str(CX_WINE), "--bottle", bottle, "--cx-app", r"C:\Root\Root.exe", "-batchmode", "-nographics"],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    results: list[dict[str, Any]] = []
    try:
        conn, _ = srv.accept()
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        conn.settimeout(max(60.0, timeout_s + 30.0))
        rfile = conn.makefile("r", encoding="utf-8")
        wfile = conn.makefile("w", encoding="utf-8")
        hello_line = rfile.readline()
        if not hello_line:
            raise RuntimeError(f"bottle {bottle}: connessione chiusa prima di ready")

        for job in jobs:
            fac = job["faction"]
            t0 = time.perf_counter()
            cmd = {
                "cmd": "start",
                "template": _win_path(Path(job["template"])),
                "seed": int(job["seed"]),
                "ai_level": int(job["ai_level"]),
                "random_suits": bool(random_suits),
                "agent_faction": fac,
            }
            wfile.write(json.dumps(cmd) + "\n")
            wfile.flush()

            session = OracleSession(policy_fn=policy_fn)
            done_msg: dict[str, Any] | None = None
            while True:
                line = rfile.readline()
                if not line:
                    raise RuntimeError(f"bottle {bottle}: EOF durante {job}")
                ev = json.loads(line)
                et = ev.get("type")
                if et == "msg":
                    session.feed_message(ev["msg"])
                elif et == "checkpoint":
                    if session.ready and ev.get("prompt") not in SKIP_SYNC_PROMPTS:
                        session.sync_to_current()
                elif et == "request":
                    seat = session.faction_to_seat[fac]
                    kind, payload = session.decide(ev["request"], seat)
                    wfile.write(json.dumps({"kind": kind, "msg": payload}) + "\n")
                    wfile.flush()
                elif et == "done":
                    done_msg = ev
                    break

            dt = time.perf_counter() - t0
            assert done_msg is not None
            game_id = str(done_msg.get("game_id", ""))
            winner = str(done_msg.get("winner", ""))
            stalled = bool(done_msg.get("stalled", False))
            seat = session.faction_to_seat.get(fac, -1)

            log_path = out_dir / f"{game_id}.jsonl"
            replay_ok = False
            replay_truncated = False
            replay_trunc_reason: str | None = None
            replay_error: str | None = None
            if not stalled and log_path.exists():
                try:
                    rep = convert(log_path)
                    res = root_rs.replay_samples(json.dumps(rep), map_json, cards_json, True)
                    replay_ok = True
                    replay_truncated = bool(res[5])
                    if rep.get("truncated"):
                        replay_trunc_reason = str(rep["truncated"].get("reason"))
                except Exception as exc:
                    replay_error = str(exc)[:300]
            elif stalled:
                replay_error = "stalled"
            else:
                replay_error = "missing_log"

            if replay_ok and not keep_logs and log_path.exists():
                log_path.unlink(missing_ok=True)

            row = {
                "level": job["level"],
                "ai_level": int(job["ai_level"]),
                "faction": SHORT_NAME[fac],
                "oracle_faction": fac,
                "seat": seat,
                "seed": int(job["seed"]),
                "template": Path(job["template"]).stem,
                "game_id": game_id,
                "winner": SHORT_NAME.get(winner, winner),
                "won": (not stalled) and (winner == fac),
                "stalled": stalled,
                "seconds": round(dt, 2),
                "decisions": session.decisions,
                "plan_hits": session.plan_hits,
                "sync_ok": session.sync_ok,
                "sync_errors": len(session.sync_errors),
                "replay_ok": replay_ok,
                "replay_truncated": replay_truncated,
                "replay_trunc_reason": replay_trunc_reason,
                "replay_error": replay_error,
            }
            results.append(row)
            status = "0-diff" if replay_ok else f"ERR({replay_error})"
            print(
                f"[b{bottle_idx}] {job['level']:6s} | {SHORT_NAME[fac]:8s} s{seat} | "
                f"{'WIN ' if row['won'] else 'loss'} (vince {row['winner']:8s}) | "
                f"{dt:4.1f}s dec={session.decisions:3d} plan={session.plan_hits:3d} | {status}",
                flush=True,
            )

        wfile.write(json.dumps({"cmd": "quit"}) + "\n")
        wfile.flush()
    finally:
        srv.close()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
    return results


def summarize_results(rows: list[dict[str, Any]], checkpoint: str, levels: list[str]) -> dict[str, Any]:
    """Aggrega le partite per livello, fazione e seggio (ordine di turno 0..3)."""
    by_level: dict[str, Any] = {}
    factions = [SHORT_NAME[f] for f in ORACLE_FACTIONS]
    for lv in levels:
        sub = [r for r in rows if r["level"] == lv]
        completed = [r for r in sub if not r["stalled"]]
        fac_stats: dict[str, Any] = {}
        for fac in factions:
            fs = [r for r in completed if r["faction"] == fac]
            wins = sum(1 for r in fs if r["won"])
            fac_stats[fac] = {
                "games": len(fs),
                "wins": wins,
                "win_rate": round(wins / len(fs), 4) if fs else 0.0,
            }
        seat_stats: dict[str, Any] = {}
        for s in range(4):
            ss = [r for r in completed if r["seat"] == s]
            wins = sum(1 for r in ss if r["won"])
            seat_stats[str(s)] = {
                "games": len(ss),
                "wins": wins,
                "win_rate": round(wins / len(ss), 4) if ss else 0.0,
            }
        total_wins = sum(1 for r in completed if r["won"])
        diffs = sum(1 for r in completed if not r["replay_ok"])
        by_level[lv] = {
            "games": len(completed),
            "stalled": len(sub) - len(completed),
            "wins": total_wins,
            "win_rate": round(total_wins / len(completed), 4) if completed else 0.0,
            "mean_faction_win_rate": round(
                sum(fac_stats[f]["win_rate"] for f in factions) / len(factions), 4
            ),
            "replay_diffs": diffs,
            "replay_truncated": sum(1 for r in completed if r["replay_truncated"]),
            "by_faction": fac_stats,
            "by_seat": seat_stats,
        }
    total_completed = sum(v["games"] for v in by_level.values())
    total_diffs = sum(v["replay_diffs"] for v in by_level.values())
    return {
        "checkpoint": checkpoint,
        "total_games": total_completed,
        "total_stalled": sum(v["stalled"] for v in by_level.values()),
        "total_replay_diffs": total_diffs,
        "levels": by_level,
    }


def format_markdown_table(summary: dict[str, Any]) -> str:
    factions = [SHORT_NAME[f] for f in ORACLE_FACTIONS]
    lines = [
        "| Livello IA | Partite | Marquise | Eyrie | Alliance | Vagabond | **Media** | 0-diff |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for lv, info in summary["levels"].items():
        cols = [f"{info['by_faction'][f]['win_rate'] * 100:.1f}%" for f in factions]
        ok = info["games"] - info["replay_diffs"]
        lines.append(
            f"| {lv.capitalize()} | {info['games']} | {' | '.join(cols)} | "
            f"**{info['win_rate'] * 100:.1f}%** | {ok}/{info['games']} |"
        )
    return "\n".join(lines)


def render_html(summary: dict[str, Any], rows: list[dict[str, Any]]) -> str:
    factions = [SHORT_NAME[f] for f in ORACLE_FACTIONS]
    level_rows = []
    for lv, info in summary["levels"].items():
        tds = "".join(
            f"<td>{info['by_faction'][f]['win_rate'] * 100:.1f}% "
            f"<small>({info['by_faction'][f]['wins']}/{info['by_faction'][f]['games']})</small></td>"
            for f in factions
        )
        seats_td = " · ".join(
            f"S{s}: {info['by_seat'][str(s)]['win_rate'] * 100:.0f}%"
            for s in range(4)
        )
        ok = info["games"] - info["replay_diffs"]
        level_rows.append(
            f"<tr><td><b>{html.escape(lv.capitalize())}</b></td><td>{info['games']}</td>{tds}"
            f"<td><b>{info['win_rate'] * 100:.1f}%</b></td><td>{seats_td}</td>"
            f"<td>{ok}/{info['games']}</td></tr>"
        )
    game_rows = []
    for r in rows[:200]:
        badge = "win" if r["won"] else "loss"
        diff_txt = "0-diff" if r["replay_ok"] else html.escape(str(r["replay_error"]))
        game_rows.append(
            f"<tr class='{badge}'><td>{html.escape(r['level'])}</td><td>{html.escape(r['faction'])}</td>"
            f"<td>S{r['seat']}</td><td>{r['seed']}</td><td>{html.escape(r['winner'])}</td>"
            f"<td>{'WIN' if r['won'] else 'LOSS'}</td><td>{r['seconds']:.1f}s</td>"
            f"<td>{r['plan_hits']}/{r['decisions']}</td><td>{diff_txt}</td></tr>"
        )
    return f"""<!doctype html>
<html lang="it"><head><meta charset="utf-8">
<title>Root T4.7 — Valutazione contro IA ufficiali</title>
<style>
body{{font-family:-apple-system,system-ui,sans-serif;max-width:1100px;margin:24px auto;padding:0 16px;color:#1e293b}}
table{{border-collapse:collapse;width:100%;margin:16px 0;font-size:14px}}
th,td{{border:1px solid #cbd5e1;padding:8px 10px;text-align:right}}
th:first-child,td:first-child{{text-align:left}}
th{{background:#f1f5f9}}
tr.win td:nth-child(6){{color:#15803d;font-weight:700}}
tr.loss td:nth-child(6){{color:#b91c1c}}
.meta{{color:#475569;font-size:13px}}
</style></head><body>
<h1>Valutazione contro le IA del gioco digitale (T4.7)</h1>
<p class="meta">Checkpoint: <code>{html.escape(summary['checkpoint'])}</code> ·
Partite completate: <b>{summary['total_games']}</b> (stalli: {summary['total_stalled']}) ·
Differenze motore/gioco: <b>{summary['total_replay_diffs']}</b></p>
<h2>Win-rate per livello, fazione e seggio (parità a 4 giocatori = 25,0%)</h2>
<table>
<thead><tr><th>Livello</th><th>Partite</th><th>Marquise</th><th>Eyrie</th><th>Alliance</th><th>Vagabond</th><th>Totale</th><th>Per seggio</th><th>0-diff</th></tr></thead>
<tbody>{''.join(level_rows)}</tbody>
</table>
<h2>Ultime partite (fino a 200)</h2>
<table>
<thead><tr><th>Livello</th><th>Fazione</th><th>Seggio</th><th>Seed</th><th>Vincitore</th><th>Esito</th><th>Tempo</th><th>Piano PPO</th><th>Verifica</th></tr></thead>
<tbody>{''.join(game_rows)}</tbody>
</table>
</body></html>"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--games-per-level", type=int, default=40, help="Partite per livello (divise equamente fra le 4 fazioni)")
    parser.add_argument("--levels", type=str, default="easy,medium,hard")
    parser.add_argument("--bottles", type=int, default=4)
    parser.add_argument("--seed", type=int, default=10_000)
    parser.add_argument("--random-suits", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--timeout", type=int, default=45)
    parser.add_argument("--keep-logs", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    import torch

    ckpt = torch.load(args.checkpoint, weights_only=True)
    random_suits = bool(ckpt["config"].get("random_suits", True)) if args.random_suits is None else bool(args.random_suits)
    levels = [x.strip().lower() for x in args.levels.split(",") if x.strip()]
    for lv in levels:
        if lv not in LEVEL_TO_ID:
            raise SystemExit(f"livello sconosciuto: {lv} (usa easy, medium, hard)")

    templates = sorted((ROOT / "oracle/match_templates").glob("marquise_eyrie_alliance_vagabond_fall_*.json"))
    if not templates:
        raise SystemExit("nessun template 4p trovato in oracle/match_templates/")

    args.out.mkdir(parents=True, exist_ok=True)
    raw_dir = args.out / "raw_logs"
    raw_dir.mkdir(exist_ok=True)

    _sync_plugin(args.bottles)

    # Costruisci piano bilanciato: tutte le 4 fazioni equamente coperte per ogni livello
    all_jobs: list[dict[str, Any]] = []
    seed_cur = args.seed
    for lv in levels:
        for i in range(args.games_per_level):
            fac = ORACLE_FACTIONS[i % len(ORACLE_FACTIONS)]
            tmpl = templates[i % len(templates)]
            all_jobs.append(
                {
                    "level": lv,
                    "ai_level": LEVEL_TO_ID[lv],
                    "faction": fac,
                    "template": str(tmpl),
                    "seed": seed_cur,
                }
            )
            seed_cur += 1

    # Distribuisci in round-robin sulle bottle
    shards: list[list[dict[str, Any]]] = [[] for _ in range(args.bottles)]
    for idx, job in enumerate(all_jobs):
        shards[idx % args.bottles].append(job)

    t0 = time.perf_counter()
    print(
        f"Avvio benchmark T4.7: checkpoint={args.checkpoint}, levels={levels}, "
        f"games_per_level={args.games_per_level} (tot={len(all_jobs)}), "
        f"bottles={args.bottles}, random_suits={random_suits}",
        flush=True,
    )

    all_rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=args.bottles) as pool:
        futs = [
            pool.submit(
                _run_worker,
                b + 1,
                shards[b],
                str(args.checkpoint),
                str(raw_dir),
                random_suits,
                args.keep_logs,
                args.timeout,
            )
            for b in range(args.bottles)
            if shards[b]
        ]
        for fut in as_completed(futs):
            all_rows.extend(fut.result())

    all_rows.sort(key=lambda r: (levels.index(r["level"]), r["seed"]))
    with (args.out / "metrics.jsonl").open("w", encoding="utf-8") as fh:
        for r in all_rows:
            fh.write(json.dumps(r) + "\n")

    summary = summarize_results(all_rows, str(args.checkpoint), levels)
    summary["elapsed_seconds"] = round(time.perf_counter() - t0, 1)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (args.out / "report.html").write_text(render_html(summary, all_rows), encoding="utf-8")

    print("\n=== Riepilogo T4.7 ===")
    print(format_markdown_table(summary))
    print(
        f"\nTempo totale: {summary['elapsed_seconds']}s | "
        f"Differenze motore/gioco: {summary['total_replay_diffs']} | "
        f"Report: {args.out / 'report.html'}"
    )


if __name__ == "__main__":
    main()
