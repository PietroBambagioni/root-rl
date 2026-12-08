"""Benchmark dell'agente contro le IA ufficiali del gioco digitale (T4.7, solo locale).

Avvia N bottle CrossOver in parallelo (`HeadlessRunner` + `BridgeClient` su TCP locale),
fa giocare un checkpoint PPO/BC su tutte e 4 le fazioni contro i profili `Easy` (0), `Medium` (1)
e `Hard` (2), verifica a fine partita 0 differenze motore/gioco tramite `oracle_to_replay.py` +
`root_rs.replay_samples`, e salva `metrics.jsonl`, `summary.json` e `report.html`.

Uso tipico:
  caffeinate -i uv run python tools/oracle/eval_oracle.py \
      --checkpoint checkpoints/ppo_bc20k_2500it_seed1/best.pt \
      --games-per-level 128 --levels easy,medium,hard --bottles 4 \
      --out checkpoints/eval_oracle_ppo2500
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
import html
import json
import math
import multiprocessing
import os
import random
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path
from collections.abc import Callable
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "tools" / "oracle") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools" / "oracle"))

from rl.oracle_bridge import SKIP_SYNC_PROMPTS  # noqa: E402

CX_WINE = Path.home() / "Applications/CrossOver.app/Contents/SharedSupport/CrossOver/bin/wine"
BOTTLES_DIR = Path.home() / "Library/Application Support/CrossOver/Bottles"

LEVEL_TO_ID: dict[str, int] = {"easy": 0, "medium": 1, "hard": 2}
VALID_MAPS: tuple[str, ...] = ("fall", "winter", "lake", "mountain")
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


def _append_metric(metrics_path: Path, row: dict[str, Any]) -> None:
    """Appende in modo atomico (flock) il risultato di una partita a `metrics.jsonl`."""
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("a", encoding="utf-8") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            fh.write(json.dumps(row) + "\n")
            fh.flush()
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def _win_path(p: Path) -> str:
    return "Z:" + str(p.resolve()).replace("/", "\\")


def _sync_plugin(bottles: int) -> None:
    subprocess.run(["dotnet", "build", "oracle/RootOracle", "-c", "Release"], cwd=ROOT, check=True)
    src = BOTTLES_DIR / "root-oracle/drive_c/Root/BepInEx/plugins/RootOracle"
    for i in range(2, bottles + 1):
        bdir = BOTTLES_DIR / f"root-oracle-{i}"
        if not bdir.is_dir():
            raise SystemExit(f"manca la bottle {bdir.name}: esegui tools/oracle/clone_oracle_bottles.sh {bottles}")
        dst = bdir / "drive_c/Root/BepInEx/plugins/RootOracle"
        shutil.copytree(src, dst, dirs_exist_ok=True)


def worker_pool(workers: int) -> ProcessPoolExecutor:
    """Pool dei worker delle bottle, sempre in `spawn`: `main()` ha già caricato torch e OpenMP, e un
    `fork` (default su Linux fino a Python 3.13) ne copierebbe lo stato nei figli."""
    return ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"))


# Riavvii massimi di una bottle bloccata o caduta prima di rinunciare ai suoi job rimasti.
MAX_BOTTLE_RESTARTS = 3


def run_with_restarts(
    jobs: list[dict[str, Any]],
    play: Callable[[list[dict[str, Any]], Callable[[dict[str, Any]], None]], None],
    on_hang: Callable[[dict[str, Any], BaseException], None],
    max_restarts: int = MAX_BOTTLE_RESTARTS,
) -> int:
    """Esegue `jobs` con `play(pending, started)`, che avvia una bottle, chiama `started(job)` quando
    invia `start` e toglie ogni job dalla testa di `pending` a partita finita. Se la bottle si
    blocca o cade (`OSError`, `RuntimeError`) o il motore va in panic, la partita in corso va a
    `on_hang` (resta nel denominatore come stallo, mai ripetuta) e la bottle riparte con i job
    rimasti.
    Restituisce il numero di riavvii."""
    pending = list(jobs)
    restarts = 0
    while pending:
        started: list[dict[str, Any]] = []
        try:
            play(pending, started.append)
        except BaseException as exc:
            # il panic di Rust (`pyo3_runtime.PanicException`) deriva da `BaseException` e il suo
            # modulo non si importa: lo si riconosce dal nome
            if not isinstance(exc, (OSError, RuntimeError)) and type(exc).__name__ != "PanicException":
                raise
            if started and pending and pending[0] is started[-1]:
                on_hang(pending.pop(0), exc)
            restarts += 1
            if restarts > max_restarts:
                raise RuntimeError(f"bottle bloccata {restarts} volte, ultimo errore: {exc}") from exc
    return restarts


def save_hang_log(bottles_dir: Path, bottle: str, dest_dir: Path, tag: str) -> Path | None:
    """Copia il `LogOutput.log` di BepInEx di una bottle bloccata, che il riavvio sovrascrive
    (con l'avviso del watchdog della mod, vedi `HeadlessRunner.WatchdogTick`)."""
    src = bottles_dir / bottle / "drive_c/Root/BepInEx/LogOutput.log"
    if not src.exists():
        return None
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / f"{bottle}_{tag}.log"
    shutil.copyfile(src, dest)
    return dest


def _stop_bottle(proc: subprocess.Popen[bytes], bottle: str) -> None:
    """Attende l'uscita del gioco (chiude da solo quando Python chiude il socket), altrimenti
    termina tutti i processi Wine della bottle."""
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        subprocess.run(
            [str(CX_WINE.parent / "wineserver"), "-k"],
            env={**os.environ, "WINEPREFIX": str(BOTTLES_DIR / bottle)},
            check=False,
        )
        proc.kill()


def load_map_templates(map_name: str, templates_dir: Path | None = None) -> list[Path]:
    """Restituisce i 9 template 4p (uno per personaggio Vagabondo, Law 9.3.1) per la mappa scelta."""
    name = map_name.strip().lower()
    if name not in VALID_MAPS:
        raise ValueError(f"mappa sconosciuta: {map_name!r} (usa {', '.join(VALID_MAPS)})")
    base = templates_dir if templates_dir is not None else (ROOT / "oracle/match_templates")
    templates = sorted(base.glob(f"marquise_eyrie_alliance_vagabond_{name}_*.json"))
    if not templates:
        raise FileNotFoundError(f"nessun template 4p trovato per mappa {name!r} in {base}")
    return templates


def _run_worker(
    bottle_idx: int,
    jobs: list[dict[str, Any]],
    checkpoint: str,
    log_dir: str,
    metrics_file: str,
    random_suits: bool,
    keep_logs: bool,
    timeout_s: int,
    search: dict[str, Any] | None = None,
    checkpoints_by_faction: dict[str, str] | None = None,
    map_name: str = "fall",
) -> list[dict[str, Any]]:
    """Esegue un lotto di partite in una bottle Wine persistente (startup pagato 1 volta),
    riavviandola se si blocca (`run_with_restarts`). Con `search` la rete gioca con la ricerca
    al tavolo di T4.5 (`rl/search.py`)."""
    import root_rs
    from oracle_to_replay import convert
    from rl.oracle_bridge import OracleSession, make_ppo_policy_fn

    if not jobs:
        return []

    bottle = "root-oracle" if bottle_idx == 1 else f"root-oracle-{bottle_idx}"
    out_dir = Path(log_dir) / f"bottle_{bottle_idx}"
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = Path(metrics_file)
    map_json = (ROOT / "data/maps" / f"{map_name}.json").read_text()
    cards_json = (ROOT / "data/cards/base.json").read_text()
    fac_ckpts = checkpoints_by_faction or {}
    policy_cache: dict[tuple[str, str], Any] = {}

    def _get_policy(oracle_fac: str, job_level: str) -> Any:
        ckpt_path = fac_ckpts.get(oracle_fac, checkpoint)
        s_cfg = search_config_for(search, oracle_fac, job_level)
        key = (ckpt_path, s_cfg["level"] if s_cfg else "")
        if key not in policy_cache:
            if s_cfg:
                from rl.search import SearchConfig, make_search_policy_fn

                policy_cache[key] = make_search_policy_fn(
                    Path(ckpt_path), SearchConfig(**s_cfg, seed=bottle_idx), threads=1
                )
            else:
                policy_cache[key] = make_ppo_policy_fn(Path(ckpt_path), threads=1)
        return policy_cache[key]

    results: list[dict[str, Any]] = []
    # sessione e inizio della partita in corso, per registrare come stallo quella di una bottle bloccata
    live: dict[str, Any] = {}

    def record(job: dict[str, Any], session: Any, dt: float, game_id: str, winner: str, stalled: bool,
               replay: tuple[bool, bool, str | None, str | None]) -> None:
        replay_ok, replay_truncated, replay_trunc_reason, replay_error = replay
        fac = job["faction"]
        seat = session.faction_to_seat.get(fac, -1)
        fidelity = round(session.policy_matches / session.decisions, 4) if session.decisions else 1.0
        won = (not stalled) and (winner == fac)
        row = {
            "map": map_name,
            "level": job["level"],
            "ai_level": int(job["ai_level"]),
            "faction": SHORT_NAME[fac],
            "oracle_faction": fac,
            "seat": seat,
            "seed": int(job["seed"]),
            "template": Path(job["template"]).stem,
            "game_id": game_id,
            "winner": SHORT_NAME.get(winner, winner),
            "won": won,
            "did_win": (not stalled) and did_win(session.game_results, fac, won),
            "stalled": stalled,
            "seconds": round(dt, 2),
            "decisions": session.decisions,
            "plan_hits": session.plan_hits,
            "policy_matches": session.policy_matches,
            "fallbacks": session.fallbacks,
            "policy_fidelity": fidelity,
            "sync_ok": session.sync_ok,
            "sync_errors": len(session.sync_errors),
            "replay_ok": replay_ok,
            "replay_truncated": replay_truncated,
            "replay_trunc_reason": replay_trunc_reason,
            "replay_error": replay_error,
        }
        _append_metric(metrics_path, row)
        results.append(row)
        if replay_ok:
            status = "0-diff (tronc.)" if replay_truncated else "0-diff"
        else:
            status = f"ERR({replay_error})"
        print(
            f"[b{bottle_idx}] {job['level']:6s} | {SHORT_NAME[fac]:8s} s{seat} | "
            f"{'WIN ' if row['won'] else 'loss'} (vince {row['winner']:8s}) | "
            f"{dt:4.1f}s fid={fidelity * 100:5.1f}% ({session.policy_matches}/{session.decisions}) "
            f"syncErr={len(session.sync_errors)} | {status}",
            flush=True,
        )

    def play(pending: list[dict[str, Any]], started: Callable[[dict[str, Any]], None]) -> None:
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.bind(("127.0.0.1", 0))
        port = srv.getsockname()[1]
        srv.listen(1)
        srv.settimeout(60.0)
        env = os.environ.copy()
        env.update(
            {
                "ROOT_HEADLESS": "1",
                "ROOT_BRIDGE_PORT": str(port),
                "ROOT_HEADLESS_TEMPLATE": _win_path(Path(pending[0]["template"])),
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
        conn: socket.socket | None = None
        try:
            conn, _ = srv.accept()
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            conn.settimeout(max(60.0, timeout_s + 30.0))
            rfile = conn.makefile("r", encoding="utf-8")
            wfile = conn.makefile("w", encoding="utf-8")
            if not rfile.readline():
                raise RuntimeError(f"bottle {bottle}: connessione chiusa prima di ready")

            while pending:
                job = pending[0]
                fac = job["faction"]
                cmd = {
                    "cmd": "start",
                    "template": _win_path(Path(job["template"])),
                    "seed": int(job["seed"]),
                    "ai_level": int(job["ai_level"]),
                    "random_suits": bool(random_suits),
                    "agent_faction": fac,
                    "seat_order": job["seat_order"],
                }
                session = OracleSession(policy_fn=_get_policy(fac, str(job["level"])))
                live.update(session=session, t0=time.perf_counter())
                started(job)
                wfile.write(json.dumps(cmd) + "\n")
                wfile.flush()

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

                dt = time.perf_counter() - live["t0"]
                assert done_msg is not None
                game_id = str(done_msg.get("game_id", ""))
                stalled = bool(done_msg.get("stalled", False))
                bridge_error = done_msg.get("error")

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
                    replay_error = str(bridge_error) if bridge_error else "stalled"
                else:
                    replay_error = "missing_log"

                if replay_ok and not keep_logs and log_path.exists():
                    log_path.unlink(missing_ok=True)

                record(job, session, dt, game_id, str(done_msg.get("winner", "")), stalled,
                       (replay_ok, replay_truncated, replay_trunc_reason, replay_error))
                pending.pop(0)

            wfile.write(json.dumps({"cmd": "quit"}) + "\n")
            wfile.flush()
        finally:
            if conn is not None:
                conn.close()
            srv.close()
            _stop_bottle(proc, bottle)

    def on_hang(job: dict[str, Any], exc: BaseException) -> None:
        print(f"[b{bottle_idx}] bottle bloccata ({exc}): partita registrata come stallo, riavvio", flush=True)
        save_hang_log(BOTTLES_DIR, bottle, out_dir / "stalls", f"seed{job['seed']}")
        record(job, live["session"], time.perf_counter() - live["t0"], "", "", True,
               (False, False, None, f"bottle bloccata: {exc}"[:300]))

    run_with_restarts(jobs, play, on_hang)
    return results


def did_win(game_results: dict[str, dict[str, Any]], faction: str, won: bool) -> bool:
    """Esito ufficiale dal messaggio `GameResults` del gioco: conta anche le vittorie in Coalizione
    del Vagabondo (Law 9.2.8), che `won` (solo il vincitore) conta come sconfitte. Senza il
    messaggio, o senza la fazione, resta `won`."""
    res = game_results.get(faction)
    return bool(res["didWin"]) if res is not None and "didWin" in res else won


def faction_names(names: str, flag: str) -> list[str]:
    """Nomi brevi separati da virgole (es. "vagabond,alliance") → fazioni del gioco nell'ordine di
    `ORACLE_FACTIONS`; vuoto = nessuna. `flag` serve solo al messaggio d'errore."""
    wanted = {n.strip().lower() for n in names.split(",") if n.strip()}
    known = {SHORT_NAME[f].lower(): f for f in ORACLE_FACTIONS}
    unknown = wanted - known.keys()
    if unknown:
        raise ValueError(f"{flag}: fazioni sconosciute {sorted(unknown)} (usa {sorted(known)})")
    return [f for f in ORACLE_FACTIONS if SHORT_NAME[f].lower() in wanted]


def filter_factions(jobs: list[dict[str, Any]], names: str) -> list[dict[str, Any]]:
    """Solo le partite delle fazioni indicate (nomi brevi separati da virgole, es. "vagabond,alliance";
    vuoto = tutte), con i seed del piano completo: restano appaiabili con un benchmark su tutte."""
    keep = set(faction_names(names, "--factions"))
    if not keep:
        return jobs
    return [j for j in jobs if j["faction"] in keep]


def search_config_for(search: dict[str, Any] | None, oracle_fac: str, job_level: str) -> dict[str, Any] | None:
    """Parametri di `rl.search.SearchConfig` per una partita in cui l'agente gioca `oracle_fac`
    (T4.5): `None` se la ricerca è spenta o esclusa per quella fazione (`--search-factions`, chiave
    `factions`); `level="auto"` diventa il livello dell'IA del tavolo."""
    if not search:
        return None
    factions = search.get("factions")
    if factions is not None and oracle_fac not in factions:
        return None
    cfg = {k: v for k, v in search.items() if k != "factions"}
    if cfg.get("level") == "auto":
        cfg["level"] = job_level
    return cfg


def build_jobs(
    levels: list[str], games_per_level: int, templates: list[Path], seed: int
) -> list[dict[str, Any]]:
    """Piano bilanciato per livello: ogni (fazione dell'agente, seggio) compare lo stesso numero
    di volte. Il gioco digitale sceglie l'ordine di turno, gli oggetti delle rovine e le mosse
    dell'IA con una casualità che non dipende da `randomSeed` (che fissa solo semi, mazzo e
    missioni): i seggi li imponiamo noi con `seat_order` e la riproducibilità è statistica."""
    n = len(ORACLE_FACTIONS)
    if games_per_level <= 0 or games_per_level % (n * n):
        raise ValueError(f"--games-per-level deve essere un multiplo positivo di {n * n} (fazione × seggio)")
    jobs: list[dict[str, Any]] = []
    seed_cur = seed
    for lv in levels:
        for i in range(games_per_level):
            # rotazione ciclica dell'ordine base: in 16 partite ogni fazione occupa ogni seggio
            shift = (i // n) % n
            jobs.append(
                {
                    "level": lv,
                    "ai_level": LEVEL_TO_ID[lv],
                    "faction": ORACLE_FACTIONS[i % n],
                    "seat_order": [ORACLE_FACTIONS[(s + shift) % n] for s in range(n)],
                    "template": str(templates[i % len(templates)]),
                    "seed": seed_cur,
                }
            )
            seed_cur += 1
    return jobs


def shard_jobs(jobs: list[dict[str, Any]], bottles: int, seed: int) -> list[list[dict[str, Any]]]:
    """Round-robin sulle bottle dopo un rimescolamento deterministico: senza, con 4 bottle e 4
    fazioni ogni bottle giocherebbe sempre la stessa fazione (e una bottle lenta o caduta
    distorcerebbe o cancellerebbe un'intera fazione)."""
    order = list(jobs)
    random.Random(seed).shuffle(order)
    shards: list[list[dict[str, Any]]] = [[] for _ in range(bottles)]
    for idx, job in enumerate(order):
        shards[idx % bottles].append(job)
    return shards


def wilson_ci95(wins: int, games: int) -> tuple[float, float]:
    """Intervallo di confidenza di Wilson al 95% per un win-rate (`(0, 1)` senza partite)."""
    if games == 0:
        return 0.0, 1.0
    z = 1.959963984540054
    p = wins / games
    den = 1 + z * z / games
    center = p + z * z / (2 * games)
    margin = z * math.sqrt(p * (1 - p) / games + z * z / (4 * games * games))
    return max(0.0, (center - margin) / den), min(1.0, (center + margin) / den)


def _ci(wins: int, games: int) -> list[float]:
    return [round(x, 4) for x in wilson_ci95(wins, games)]


def _did_win(row: dict[str, Any]) -> bool:
    # le righe dei run precedenti a `did_win` hanno solo `won`
    return bool(row.get("did_win", row["won"]))


def summarize_results(
    rows: list[dict[str, Any]],
    checkpoint: str,
    levels: list[str],
    map_name: str = "fall",
) -> dict[str, Any]:
    """Aggrega le partite per livello, fazione e seggio (ordine di turno 0..3).
    Gli stalli restano nel denominatore del win-rate (mai scartati silenziosamente).
    Accanto alle vittorie `won` (vincitore unico) riporta `did_win`, l'esito del gioco che conta
    anche le Coalizioni (Law 9.2.8)."""
    by_level: dict[str, Any] = {}
    factions = [SHORT_NAME[f] for f in ORACLE_FACTIONS]
    for lv in levels:
        sub = [r for r in rows if r["level"] == lv]
        completed = [r for r in sub if not r["stalled"]]
        stalled_count = len(sub) - len(completed)
        fac_stats: dict[str, Any] = {}
        for fac in factions:
            fs = [r for r in sub if r["faction"] == fac]
            wins = sum(1 for r in fs if r["won"])
            did_wins = sum(1 for r in fs if _did_win(r))
            fac_stats[fac] = {
                "games": len(fs),
                "stalled": sum(1 for r in fs if r["stalled"]),
                "wins": wins,
                "win_rate": round(wins / len(fs), 4) if fs else 0.0,
                "win_rate_ci95": _ci(wins, len(fs)),
                "did_wins": did_wins,
                "did_win_rate": round(did_wins / len(fs), 4) if fs else 0.0,
            }
        seat_stats: dict[str, Any] = {}
        for s in range(4):
            ss = [r for r in sub if r["seat"] == s]
            wins = sum(1 for r in ss if r["won"])
            seat_stats[str(s)] = {
                "games": len(ss),
                "wins": wins,
                "win_rate": round(wins / len(ss), 4) if ss else 0.0,
                "win_rate_ci95": _ci(wins, len(ss)),
            }
        total_wins = sum(1 for r in sub if r["won"])
        total_did_wins = sum(1 for r in sub if _did_win(r))
        played = [f for f in factions if fac_stats[f]["games"]]
        replay_clean = sum(1 for r in completed if r["replay_ok"] and not r["replay_truncated"])
        replay_truncated = sum(1 for r in completed if r["replay_ok"] and r["replay_truncated"])
        diffs = sum(1 for r in completed if not r["replay_ok"])
        decs = sum(int(r.get("decisions", 0)) for r in sub)
        matches = sum(int(r.get("policy_matches", r.get("plan_hits", 0))) for r in sub)
        fallbacks = sum(int(r.get("fallbacks", max(0, int(r.get("decisions", 0)) - int(r.get("plan_hits", 0))))) for r in sub)
        sync_errs = sum(int(r.get("sync_errors", 0)) for r in sub)
        games_sync_err = sum(1 for r in sub if int(r.get("sync_errors", 0)) > 0)
        by_level[lv] = {
            "games": len(sub),
            "completed": len(completed),
            "stalled": stalled_count,
            "wins": total_wins,
            "win_rate": round(total_wins / len(sub), 4) if sub else 0.0,
            "win_rate_ci95": _ci(total_wins, len(sub)),
            "did_wins": total_did_wins,
            "did_win_rate": round(total_did_wins / len(sub), 4) if sub else 0.0,
            "did_win_rate_ci95": _ci(total_did_wins, len(sub)),
            # con `--factions` alcune fazioni non giocano: la media è sulle fazioni giocate
            "mean_faction_win_rate": round(
                sum(fac_stats[f]["win_rate"] for f in played) / len(played), 4
            ) if played else 0.0,
            "decisions": decs,
            "policy_matches": matches,
            "fallbacks": fallbacks,
            "policy_fidelity": round(matches / decs, 4) if decs else 1.0,
            "sync_errors": sync_errs,
            "games_with_sync_errors": games_sync_err,
            "replay_clean": replay_clean,
            "replay_truncated": replay_truncated,
            "replay_diffs": diffs,
            "by_faction": fac_stats,
            "by_seat": seat_stats,
        }
    total_games = sum(v["games"] for v in by_level.values())
    total_completed = sum(v["completed"] for v in by_level.values())
    total_decs = sum(v["decisions"] for v in by_level.values())
    total_matches = sum(v["policy_matches"] for v in by_level.values())
    total_wins = sum(v["wins"] for v in by_level.values())
    total_did_wins = sum(v["did_wins"] for v in by_level.values())
    return {
        "map": map_name,
        "checkpoint": checkpoint,
        "total_games": total_games,
        "total_completed": total_completed,
        "total_wins": total_wins,
        "win_rate": round(total_wins / total_games, 4) if total_games else 0.0,
        "win_rate_ci95": _ci(total_wins, total_games),
        "total_did_wins": total_did_wins,
        "did_win_rate": round(total_did_wins / total_games, 4) if total_games else 0.0,
        "did_win_rate_ci95": _ci(total_did_wins, total_games),
        "total_stalled": sum(v["stalled"] for v in by_level.values()),
        "total_replay_clean": sum(v["replay_clean"] for v in by_level.values()),
        "total_replay_truncated": sum(v["replay_truncated"] for v in by_level.values()),
        "total_replay_diffs": sum(v["replay_diffs"] for v in by_level.values()),
        "total_decisions": total_decs,
        "total_policy_matches": total_matches,
        "total_fallbacks": sum(v["fallbacks"] for v in by_level.values()),
        "policy_fidelity": round(total_matches / total_decs, 4) if total_decs else 1.0,
        "total_sync_errors": sum(v["sync_errors"] for v in by_level.values()),
        "total_games_with_sync_errors": sum(v["games_with_sync_errors"] for v in by_level.values()),
        "levels": by_level,
    }


def format_markdown_table(summary: dict[str, Any]) -> str:
    factions = [SHORT_NAME[f] for f in ORACLE_FACTIONS]
    lines = [
        "| Livello IA | Partite | Marquise | Eyrie | Alliance | Vagabond | **Media** [IC95] | didWin [IC95] | Fedeltà | Sync err | 0-diff (pulite/tronc.) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for lv, info in summary["levels"].items():
        cols = [f"{info['by_faction'][f]['win_rate'] * 100:.1f}%" for f in factions]
        games_col = f"{info['games']}" if info["stalled"] == 0 else f"{info['games']} ({info['stalled']} st.)"
        diff_col = (
            f"{info['replay_clean']}/{info['completed']}"
            if info["replay_truncated"] == 0
            else f"{info['replay_clean']}+{info['replay_truncated']}t/{info['completed']}"
        )
        lo, hi = info["win_rate_ci95"]
        dlo, dhi = info["did_win_rate_ci95"]
        lines.append(
            f"| {lv.capitalize()} | {games_col} | {' | '.join(cols)} | "
            f"**{info['win_rate'] * 100:.1f}%** [{lo * 100:.0f}–{hi * 100:.0f}] | "
            f"{info['did_win_rate'] * 100:.1f}% [{dlo * 100:.0f}–{dhi * 100:.0f}] | {info['policy_fidelity'] * 100:.1f}% | "
            f"{info['sync_errors']} ({info['games_with_sync_errors']}g) | {diff_col} |"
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
        diff_td = (
            f"{info['replay_clean']}/{info['completed']}"
            if info["replay_truncated"] == 0
            else f"{info['replay_clean']} + {info['replay_truncated']} tronc. / {info['completed']}"
        )
        games_td = str(info["games"]) if info["stalled"] == 0 else f"{info['games']} <small>({info['stalled']} st.)</small>"
        lo, hi = info["win_rate_ci95"]
        dlo, dhi = info["did_win_rate_ci95"]
        level_rows.append(
            f"<tr><td><b>{html.escape(lv.capitalize())}</b></td><td>{games_td}</td>{tds}"
            f"<td><b>{info['win_rate'] * 100:.1f}%</b> <small>[{lo * 100:.0f}–{hi * 100:.0f}]</small></td>"
            f"<td>{info['did_win_rate'] * 100:.1f}% <small>[{dlo * 100:.0f}–{dhi * 100:.0f}]</small></td><td>{seats_td}</td>"
            f"<td>{info['policy_fidelity'] * 100:.1f}%</td>"
            f"<td>{info['sync_errors']} <small>({info['games_with_sync_errors']}g)</small></td>"
            f"<td>{diff_td}</td></tr>"
        )
    game_rows = []
    for r in rows[:200]:
        badge = "win" if _did_win(r) else "loss"
        # vittoria in Coalizione (Law 9.2.8): il gioco la dà vinta, `won` no
        outcome = "STALL" if r["stalled"] else ("WIN" if r["won"] else ("WIN (coal.)" if _did_win(r) else "LOSS"))
        if r["replay_ok"]:
            diff_txt = "0-diff (tronc.)" if r["replay_truncated"] else "0-diff"
        else:
            diff_txt = html.escape(str(r["replay_error"]))
        pm = int(r.get("policy_matches", r.get("plan_hits", 0)))
        decs = int(r.get("decisions", 0))
        fid_txt = f"{pm}/{decs} ({pm / decs * 100:.0f}%)" if decs else "-"
        se = int(r.get("sync_errors", 0))
        game_rows.append(
            f"<tr class='{badge}'><td>{html.escape(r['level'])}</td><td>{html.escape(r['faction'])}</td>"
            f"<td>S{r['seat']}</td><td>{r['seed']}</td><td>{html.escape(r['winner'])}</td>"
            f"<td>{outcome}</td><td>{r['seconds']:.1f}s</td>"
            f"<td>{fid_txt}</td><td>{se}</td><td>{diff_txt}</td></tr>"
        )
    by_faction = summary.get("checkpoints_by_faction") or {}
    ckpt_txt = (
        " · ".join(f"{html.escape(f)}: <code>{html.escape(p)}</code>" for f, p in by_faction.items())
        if by_faction
        else f"<code>{html.escape(summary['checkpoint'])}</code>"
    )
    map_txt = html.escape(str(summary.get("map", "fall")))
    return f"""<!doctype html>
<html lang="it"><head><meta charset="utf-8">
<title>Root T4.7 — Valutazione contro IA ufficiali ({map_txt})</title>
<style>
body{{font-family:-apple-system,system-ui,sans-serif;max-width:1200px;margin:24px auto;padding:0 16px;color:#1e293b}}
table{{border-collapse:collapse;width:100%;margin:16px 0;font-size:14px}}
th,td{{border:1px solid #cbd5e1;padding:8px 10px;text-align:right}}
th:first-child,td:first-child{{text-align:left}}
th{{background:#f1f5f9}}
tr.win td:nth-child(6){{color:#15803d;font-weight:700}}
tr.loss td:nth-child(6){{color:#b91c1c}}
.meta{{color:#475569;font-size:13px;line-height:1.6}}
</style></head><body>
<h1>Valutazione contro le IA del gioco digitale (T4.7 — mappa: {map_txt})</h1>
<p class="meta">Mappa: <b>{map_txt}</b> · Checkpoint: {ckpt_txt}<br>
Partite: <b>{summary['total_games']}</b> (completate: {summary['total_completed']}, stalli nel denominatore: {summary['total_stalled']}) ·
Vittorie: <b>{summary['win_rate'] * 100:.1f}%</b> ({summary['total_wins']}), con le Coalizioni (<code>didWin</code>) <b>{summary['did_win_rate'] * 100:.1f}%</b> ({summary['total_did_wins']})<br>
Fedeltà policy: <b>{summary['policy_fidelity'] * 100:.1f}%</b> ({summary['total_policy_matches']}/{summary['total_decisions']}, fallback: {summary['total_fallbacks']})<br>
Errori sync specchio: <b>{summary['total_sync_errors']}</b> ({summary['total_games_with_sync_errors']} partite) ·
Verifica offline: <b>{summary['total_replay_clean']}</b> pulite, <b>{summary['total_replay_truncated']}</b> troncate, <b>{summary['total_replay_diffs']}</b> differenze</p>
<h2>Win-rate per livello, fazione e seggio (parità a 4 giocatori = 25,0%; totale con IC95 di Wilson)</h2>
<p class="meta">Il gioco digitale non è deterministico (ordine di turno, rovine e IA non dipendono dal seed):
i seggi sono ruotati in modo bilanciato e i risultati vanno letti entro l'intervallo di confidenza.</p>
<table>
<thead><tr><th>Livello</th><th>Partite</th><th>Marquise</th><th>Eyrie</th><th>Alliance</th><th>Vagabond</th><th>Totale</th><th>didWin</th><th>Per seggio</th><th>Fedeltà</th><th>Sync err</th><th>0-diff</th></tr></thead>
<tbody>{''.join(level_rows)}</tbody>
</table>
<h2>Ultime partite (fino a 200)</h2>
<table>
<thead><tr><th>Livello</th><th>Fazione</th><th>Seggio</th><th>Seed</th><th>Vincitore</th><th>Esito</th><th>Tempo</th><th>Fedeltà PPO</th><th>Sync err</th><th>Verifica</th></tr></thead>
<tbody>{''.join(game_rows)}</tbody>
</table>
</body></html>"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint-marquise", type=Path, default=None)
    parser.add_argument("--checkpoint-eyrie", type=Path, default=None)
    parser.add_argument("--checkpoint-alliance", type=Path, default=None)
    parser.add_argument("--checkpoint-vagabond", type=Path, default=None)
    parser.add_argument("--games-per-level", type=int, default=128, help="Partite per livello (multiplo di 16: ogni fazione in ogni seggio)")
    parser.add_argument("--levels", type=str, default="easy,medium,hard")
    parser.add_argument("--map", dest="map_name", type=str, default="fall",
                        help="mappa su cui giocare (fall, winter, lake, mountain)")
    parser.add_argument("--factions", type=str, default="",
                        help="solo le partite di queste fazioni dell'agente (es. 'vagabond,alliance'; vuoto = tutte), "
                             "con i seed del piano completo")
    parser.add_argument("--bottles", type=int, default=4)
    parser.add_argument("--seed", type=int, default=10_000)
    parser.add_argument("--random-suits", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--timeout", type=int, default=45)
    parser.add_argument("--keep-logs", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--search-rollouts", type=int, default=0,
                        help="T4.5: rollout per candidata della ricerca al tavolo (0 = solo la rete)")
    parser.add_argument("--search-top-k", type=int, default=4, help="candidate della rete valutate dai rollout")
    parser.add_argument("--search-level", type=str, default="hard",
                        help="livello di tuber-canis per gli avversari nei rollout ('easy', 'medium', 'hard', o 'auto')")
    parser.add_argument("--search-viewer-level", type=str, default="",
                        help="livello di tuber-canis per il nostro seggio nei rollout (vuoto = uguale a --search-level)")
    parser.add_argument("--search-threads", type=int, default=2, help="thread dei rollout per bottle")
    parser.add_argument("--search-margin", type=float, default=0.1,
                        help="scarto minimo dei rollout per cambiare la mossa della rete")
    parser.add_argument("--search-crn-z", type=float, default=0.0,
                        help="se > 0, richiede anche un t-score appaiato CRN >= valore indicato")
    parser.add_argument("--search-factions", type=str, default="",
                        help="T4.5: fazioni dell'agente che usano la ricerca (es. 'eyrie,vagabond'; vuoto = tutte), "
                             "le altre giocano con la sola rete")
    parser.add_argument("--search-viewer-policy", choices=("tuber", "net"), default="tuber",
                        help="T4.5: chi gioca il nostro seggio nei rollout (tuber = TuberAi a --search-viewer-level, "
                             "net = la rete)")
    parser.add_argument("--search-depth", type=int, default=0,
                        help="T4.5, con 'net': 0 = rollout fino alla fine (A); d > 0 = valore della rete "
                             "dal d-esimo nostro turno successivo (B)")
    parser.add_argument("--search-lambda", type=float, default=1.0,
                        help="T4.5, con --search-depth > 0: peso del valore della rete nella foglia "
                             "(il resto è un rollout TuberAi)")
    parser.add_argument("--search-opponent-policy", choices=("tuber", "net"), default="tuber",
                        help="T4.5, con 'net' nel nostro seggio: chi gioca gli avversari nei rollout "
                             "(tuber = TuberAi a --search-level, net = la rete)")
    args = parser.parse_args()
    search = (
        {"rollouts": args.search_rollouts, "top_k": args.search_top_k, "level": args.search_level,
         "viewer_level": args.search_viewer_level or None,
         "threads": args.search_threads, "margin": args.search_margin, "crn_z": args.search_crn_z,
         "viewer_policy": args.search_viewer_policy, "depth": args.search_depth, "lam": args.search_lambda,
         "opponent_policy": args.search_opponent_policy}
        if args.search_rollouts > 0 else None
    )
    try:
        search_factions = faction_names(args.search_factions, "--search-factions")
        if search is not None:
            from rl.search import SearchConfig

            SearchConfig(**search)  # parametri incoerenti: errore subito, non nei worker
    except ValueError as err:
        raise SystemExit(str(err)) from err
    if search_factions:
        if search is None:
            raise SystemExit("--search-factions richiede --search-rollouts > 0")
        search["factions"] = search_factions
    checkpoints_by_faction: dict[str, str] = {}
    for oracle_fac, p in (
        ("MarquiseDeCat", args.checkpoint_marquise),
        ("EyrieDynasties", args.checkpoint_eyrie),
        ("WoodlandAlliance", args.checkpoint_alliance),
        ("Vagabond", args.checkpoint_vagabond),
    ):
        if p is not None:
            checkpoints_by_faction[oracle_fac] = str(p)

    import torch

    ckpt = torch.load(args.checkpoint, weights_only=True)
    random_suits = bool(ckpt["config"].get("random_suits", True)) if args.random_suits is None else bool(args.random_suits)
    levels = [x.strip().lower() for x in args.levels.split(",") if x.strip()]
    for lv in levels:
        if lv not in LEVEL_TO_ID:
            raise SystemExit(f"livello sconosciuto: {lv} (usa easy, medium, hard)")

    map_name = args.map_name.strip().lower()
    try:
        templates = load_map_templates(map_name)
    except (ValueError, FileNotFoundError) as err:
        raise SystemExit(str(err)) from err
    try:
        all_jobs = filter_factions(build_jobs(levels, args.games_per_level, templates, args.seed), args.factions)
    except ValueError as err:
        raise SystemExit(str(err)) from err

    args.out.mkdir(parents=True, exist_ok=True)
    raw_dir = args.out / "raw_logs"
    raw_dir.mkdir(exist_ok=True)
    metrics_path = args.out / "metrics.jsonl"
    metrics_path.write_text("", encoding="utf-8")
    # totale atteso per tools/training/progress.py (avanzamento ed ETA)
    (args.out / "progress.json").write_text(json.dumps({"total": len(all_jobs), "unit": "partite"}))

    _sync_plugin(args.bottles)

    shards = shard_jobs(all_jobs, args.bottles, args.seed)

    t0 = time.perf_counter()
    print(
        f"Avvio benchmark T4.7: map={map_name}, checkpoint={args.checkpoint}, levels={levels}, "
        f"games_per_level={args.games_per_level} (tot={len(all_jobs)}), "
        f"bottles={args.bottles}, random_suits={random_suits}, search={search}",
        flush=True,
    )

    worker_errors: list[str] = []
    with worker_pool(args.bottles) as pool:
        futs = {
            pool.submit(
                _run_worker,
                b + 1,
                shards[b],
                str(args.checkpoint),
                str(raw_dir),
                str(metrics_path),
                random_suits,
                args.keep_logs,
                args.timeout,
                search,
                checkpoints_by_faction or None,
                map_name,
            ): b + 1
            for b in range(args.bottles)
            if shards[b]
        }
        for fut in as_completed(futs):
            b_idx = futs[fut]
            try:
                fut.result()
            except Exception as exc:
                msg = f"bottle {b_idx}: {exc}"
                worker_errors.append(msg)
                print(f"[ERRORE WORKER] {msg}", file=sys.stderr, flush=True)

    # Rilegge sempre le righe già salvate incrementalmente su disco (nulla va perso su errore)
    all_rows = [
        json.loads(line)
        for line in metrics_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    all_rows.sort(key=lambda r: (levels.index(r["level"]), r["seed"]))
    with metrics_path.open("w", encoding="utf-8") as fh:
        for r in all_rows:
            fh.write(json.dumps(r) + "\n")

    summary = summarize_results(all_rows, str(args.checkpoint), levels, map_name=map_name)
    summary["elapsed_seconds"] = round(time.perf_counter() - t0, 1)
    summary["worker_errors"] = worker_errors
    summary["search"] = search
    summary["checkpoints_by_faction"] = {
        SHORT_NAME[f]: checkpoints_by_faction.get(f, str(args.checkpoint)) for f in ORACLE_FACTIONS
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (args.out / "report.html").write_text(render_html(summary, all_rows), encoding="utf-8")

    print("\n=== Riepilogo T4.7 ===")
    print(format_markdown_table(summary))
    print(
        f"\nTempo totale: {summary['elapsed_seconds']}s | "
        f"Fedeltà policy: {summary['policy_fidelity'] * 100:.1f}% | "
        f"Differenze motore/gioco: {summary['total_replay_diffs']} | "
        f"Worker errori: {len(worker_errors)} | "
        f"Report: {args.out / 'report.html'}"
    )


if __name__ == "__main__":
    main()
