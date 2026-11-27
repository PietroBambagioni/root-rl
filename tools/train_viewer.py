"""Visualizzatore HTML statico e autonomo dell'addestramento PPO (curve + replay delle partite).

Legge una o più cartelle di output di `rl.ppo` (`metrics.jsonl` e `games/itNNNNN_K.json`),
rigioca ogni partita registrata selezionata col motore Rust `root_rs` estraendo i pezzi in ogni
radura da `game.observe(0)` (secondo il layout `CLEARING_FEATURES` in `engine/root-engine/src/encoding.rs`),
codifica gli stati in forma numerica compatta e genera un singolo file HTML locale senza dipendenze esterne.

Uso:
  uv run python -m tools.train_viewer checkpoints/ppo_seed0 -o viewer.html
  uv run python -m tools.train_viewer runs/seed0 runs/seed1 runs/seed2 --games-every 50 --last 10 -o viewer.html
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
from typing import Any

import numpy as np
import root_rs

from rl.env import DATA
from rl.ppo import new_game
from vision.board import get_clearing_coords

SUIT_NAMES: tuple[str, str, str] = ("fox", "rabbit", "mouse")
BUILDING_NAMES: tuple[str, str, str, str] = ("Sawmill", "Workshop", "Recruiter", "Roost")
TOKEN_NAMES: tuple[str, str] = ("Keep", "Wood")

# Default dei filtri: ultime 20 valutazioni per run (~8-10 MB per 3 run da 1000 iterazioni)
DEFAULT_GAMES_EVERY: int = 1
DEFAULT_LAST: int = 20

# Metriche tracciate nei grafici per iterazione
CURVE_METRICS: tuple[str, ...] = (
    "vs_greedy",
    "selfplay_marquise",
    "learner_vs_league",
    "league_by_seat",
    "length",
    "entropy",
    "kl",
    "clipfrac",
    "vf",
)

_PAYLOAD_START = "<!-- VIEWER_DATA_START -->"
_PAYLOAD_END = "<!-- VIEWER_DATA_END -->"


def decode_clearings_from_obs(game: root_rs.Game) -> list[dict[str, Any]]:
    """Decodifica lo stato pubblico delle 12 radure da `game.observe(0)[0]` (`CLEARING_FEATURES = 50`).

    Layout di ogni riga in `engine/root-engine/src/encoding.rs`:
    - `0..3`: one-hot del seme (`fox`, `rabbit`, `mouse`)
    - `3`: `slots / 3.0`
    - `4`: `free_slots / 3.0`
    - `5`: `ruin` (0 o 1)
    - `6`: `corner` (0 o 1)
    - `7..9`: flag radure di riferimento della domanda corrente
    - Per ciascun giocatore `p in 0..num_players` (con `viewer = 0`, `seat(rel) == rel`),
      blocco di 8 float a `base = 9 + p * 8`:
      - `base + 0`: `warriors[p] / 10.0`
      - `base + 1`: `ruler == Some(p)`
      - `base + 2..6`: conteggio edifici (`Sawmill`, `Workshop`, `Recruiter`, `Roost`)
      - `base + 6..8`: conteggio segnalini (`Keep`, `Wood`)
    - `49`: pezzi già piazzati nella radura nel passo corrente (`placed[c] / 3.0`)
    """
    clearings_arr, _ = game.observe(0)
    n_players = game.num_players
    out: list[dict[str, Any]] = []

    for cid in range(root_rs.Game.MAX_CLEARINGS):
        row = clearings_arr[cid]
        suit: str | None = None
        for s_idx, s_name in enumerate(SUIT_NAMES):
            if float(row[s_idx]) > 0.5:
                suit = s_name
                break

        slots = int(round(float(row[3]) * 3.0))
        free_slots = int(round(float(row[4]) * 3.0))
        ruin = bool(float(row[5]) > 0.5)
        corner = bool(float(row[6]) > 0.5)
        highlighted = bool(float(row[7]) > 0.5 or float(row[8]) > 0.5)

        ruler: int | None = None
        warriors: list[int] = []
        buildings: list[dict[str, int]] = []
        tokens: list[dict[str, int]] = []

        for p in range(n_players):
            base = 9 + p * 8
            w = int(round(float(row[base + 0]) * 10.0))
            warriors.append(w)
            if float(row[base + 1]) > 0.5:
                ruler = p

            b_map: dict[str, int] = {}
            for b_i, b_name in enumerate(BUILDING_NAMES):
                cnt = int(round(float(row[base + 2 + b_i])))
                if cnt > 0:
                    b_map[b_name] = cnt
            buildings.append(b_map)

            t_map: dict[str, int] = {}
            for t_i, t_name in enumerate(TOKEN_NAMES):
                cnt = int(round(float(row[base + 6 + t_i])))
                if cnt > 0:
                    t_map[t_name] = cnt
            tokens.append(t_map)

        out.append({
            "id": cid,
            "suit": suit,
            "slots": slots,
            "free_slots": free_slots,
            "ruin": ruin,
            "corner": corner,
            "highlighted": highlighted,
            "ruler": ruler,
            "warriors": warriors,
            "buildings": buildings,
            "tokens": tokens,
        })
    return out


def _extract_paths_from_adjacency(adj: np.ndarray) -> list[list[int]]:
    """Converte la matrice di adiacenza `(12, 12)` in lista di archi `[u, v]` con `u < v`."""
    paths: list[list[int]] = []
    n = adj.shape[0]
    for i in range(n):
        for j in range(i + 1, n):
            if float(adj[i, j]) > 0.5:
                paths.append([i, j])
    return paths


def _pack_clearing_row(c: dict[str, Any], n_players: int) -> list[int]:
    """Codifica una radura come vettore di interi `[id, suit, slots, free_slots, flags, ruler, ...]`."""
    suit_idx = SUIT_NAMES.index(c["suit"]) if c["suit"] in SUIT_NAMES else -1
    flags = (1 if c["ruin"] else 0) | (2 if c["corner"] else 0) | (4 if c["highlighted"] else 0)
    ruler_val = int(c["ruler"]) if c["ruler"] is not None else -1
    row = [int(c["id"]), suit_idx, int(c["slots"]), int(c["free_slots"]), flags, ruler_val]
    for p in range(n_players):
        row.append(int(c["warriors"][p]))
        b_map = c["buildings"][p]
        for b_name in BUILDING_NAMES:
            row.append(int(b_map.get(b_name, 0)))
        t_map = c["tokens"][p]
        for t_name in TOKEN_NAMES:
            row.append(int(t_map.get(t_name, 0)))
    return row


def _unpack_clearing_row(row: list[int], n_players: int) -> dict[str, Any]:
    """Ricostruisce il dizionario di una radura dal vettore intero compatto."""
    cid, suit_idx, slots, free_slots, flags, ruler_val = row[:6]
    suit = SUIT_NAMES[suit_idx] if 0 <= suit_idx < len(SUIT_NAMES) else None
    warriors: list[int] = []
    buildings: list[dict[str, int]] = []
    tokens: list[dict[str, int]] = []
    for p in range(n_players):
        off = 6 + p * 7
        warriors.append(int(row[off]))
        b_map = {
            b_name: int(row[off + 1 + i])
            for i, b_name in enumerate(BUILDING_NAMES)
            if int(row[off + 1 + i]) > 0
        }
        t_map = {
            t_name: int(row[off + 5 + i])
            for i, t_name in enumerate(TOKEN_NAMES)
            if int(row[off + 5 + i]) > 0
        }
        buildings.append(b_map)
        tokens.append(t_map)
    return {
        "id": int(cid),
        "suit": suit,
        "slots": int(slots),
        "free_slots": int(free_slots),
        "ruin": bool(flags & 1),
        "corner": bool(flags & 2),
        "highlighted": bool(flags & 4),
        "ruler": int(ruler_val) if ruler_val >= 0 else None,
        "warriors": warriors,
        "buildings": buildings,
        "tokens": tokens,
    }


def _pack_game(game: dict[str, Any]) -> dict[str, Any]:
    """Comprime `frames` e `raw_steps` di una partita con tabella stringhe e delta sulle radure."""
    n_players = len(game["factions"])
    strings: list[str] = []
    str_to_id: dict[str, int] = {}

    def intern(s: str) -> int:
        idx = str_to_id.get(s)
        if idx is None:
            idx = len(strings)
            strings.append(s)
            str_to_id[s] = idx
        return idx

    prev_rows: list[list[int] | None] = [None] * root_rs.Game.MAX_CLEARINGS
    cframes: list[list[Any]] = []
    for f in game["frames"]:
        deltas: list[list[int]] = []
        for c in f["clearings"]:
            crow = _pack_clearing_row(c, n_players)
            cid = crow[0]
            if prev_rows[cid] != crow:
                deltas.append(crow)
                prev_rows[cid] = crow
        top_packed = [[int(act_id), intern(str(lbl)), float(prob)] for act_id, lbl, prob in f["top"]]
        cframes.append([
            int(f["turn"]),
            -1 if f["decider"] is None else int(f["decider"]),
            -1 if f["winner"] is None else int(f["winner"]),
            [int(v) for v in f["vp"]],
            intern(str(f["pending"])),
            -1 if f["action"] is None else int(f["action"]),
            intern(str(f["action_text"])),
            1 if f["learner"] else 0,
            f["value"],
            top_packed,
            deltas,
        ])

    return {
        "name": game["name"],
        "iteration": game["iteration"],
        "map_name": game["map_name"],
        "factions": game["factions"],
        "seed": game["seed"],
        "random_suits": game["random_suits"],
        "first": game["first"],
        "learner_seat": game["learner_seat"],
        "opponent": game["opponent"],
        "winner": game["winner"],
        "vp": game["vp"],
        "clearing_coords": game["clearing_coords"],
        "paths": game["paths"],
        "strings": strings,
        "cframes": cframes,
    }


def _unpack_game(packed: dict[str, Any]) -> dict[str, Any]:
    """Espande una partita dal formato compatto nei campi completi `frames` e `raw_steps`."""
    if "frames" in packed and "raw_steps" in packed:
        return packed

    n_players = len(packed["factions"])
    strings: list[str] = packed["strings"]
    cframes: list[list[Any]] = packed["cframes"]
    cur_clearings: list[dict[str, Any] | None] = [None] * root_rs.Game.MAX_CLEARINGS
    frames: list[dict[str, Any]] = []
    raw_steps: list[dict[str, Any]] = []

    for step_idx, cf in enumerate(cframes):
        turn, dec_v, win_v, vp, p_idx, act_v, a_idx, lrn_v, val, top_packed, deltas = cf
        for crow in deltas:
            cur_clearings[int(crow[0])] = _unpack_clearing_row(crow, n_players)
        clearings = [c for c in cur_clearings if c is not None]
        is_learner = bool(lrn_v)
        top = [[int(act_id), strings[int(l_idx)], float(prob)] for act_id, l_idx, prob in top_packed]
        action = None if int(act_v) < 0 else int(act_v)

        frames.append({
            "step": step_idx,
            "turn": int(turn),
            "decider": None if int(dec_v) < 0 else int(dec_v),
            "winner": None if int(win_v) < 0 else int(win_v),
            "vp": [int(v) for v in vp],
            "pending": strings[int(p_idx)],
            "action": action,
            "action_text": strings[int(a_idx)],
            "learner": is_learner,
            "value": val,
            "top": top,
            "clearings": clearings,
        })

        if step_idx + 1 < len(cframes) and action is not None:
            if is_learner:
                raw_steps.append({
                    "action": action,
                    "learner": True,
                    "value": val,
                    "top": [[int(act_id), float(prob)] for act_id, _, prob in top_packed],
                })
            else:
                raw_steps.append({"action": action, "learner": False})

    out = {k: v for k, v in packed.items() if k not in ("strings", "cframes")}
    out["raw_steps"] = raw_steps
    out["frames"] = frames
    return out


def replay_recorded_game(game_data: dict[str, Any], name: str, iteration: int) -> dict[str, Any]:
    """Rigioca una partita registrata da `rl.ppo.evaluate` e pre-calcola lo stato di ogni passo."""
    map_name = game_data["map_name"]
    map_json = (DATA / "maps" / f"{map_name}.json").read_text()
    cards_json = (DATA / "cards" / "base.json").read_text()
    seed = int(game_data["seed"])
    random_suits = bool(game_data.get("random_suits", False))

    g = new_game(map_json, cards_json, seed, random_suits, int(game_data.get("first", 0)))
    coords = get_clearing_coords(map_name).round(4).tolist()
    paths = _extract_paths_from_adjacency(g.adjacency())

    raw_steps: list[dict[str, Any]] = game_data["steps"]
    frames: list[dict[str, Any]] = []

    for step_idx, s in enumerate(raw_steps):
        legal_map = dict(g.describe_legal())
        act = int(s["action"])
        act_text = legal_map.get(act, f"Action({act})")
        is_learner = bool(s.get("learner", False))
        val = s.get("value") if is_learner else None
        top_list: list[list[Any]] = []
        if is_learner and "top" in s:
            for top_act, top_prob in s["top"]:
                t_id = int(top_act)
                top_list.append([t_id, legal_map.get(t_id, f"Action({t_id})"), float(top_prob)])

        frames.append({
            "step": step_idx,
            "turn": int(g.turn),
            "decider": g.decider,
            "winner": g.winner,
            "vp": [int(g.vp(p)) for p in range(g.num_players)],
            "pending": g.describe_pending(),
            "action": act,
            "action_text": act_text,
            "learner": is_learner,
            "value": val,
            "top": top_list,
            "clearings": decode_clearings_from_obs(g),
        })
        g.step(act)
        g.resolve_chances()

    # Stato finale al termine della partita
    frames.append({
        "step": len(raw_steps),
        "turn": int(g.turn),
        "decider": g.decider,
        "winner": g.winner,
        "vp": [int(g.vp(p)) for p in range(g.num_players)],
        "pending": g.describe_pending(),
        "action": None,
        "action_text": "Fine partita" if g.winner is not None else "Troncata",
        "learner": False,
        "value": None,
        "top": [],
        "clearings": decode_clearings_from_obs(g),
    })

    return {
        "name": name,
        "iteration": iteration,
        "map_name": map_name,
        "factions": game_data["factions"],
        "seed": seed,
        "random_suits": random_suits,
        "first": int(game_data.get("first", 0)),
        "learner_seat": int(game_data["learner_seat"]),
        "opponent": game_data.get("opponent", "opponent"),
        "winner": g.winner,
        "vp": [int(g.vp(p)) for p in range(g.num_players)],
        "clearing_coords": coords,
        "paths": paths,
        "raw_steps": raw_steps,
        "frames": frames,
    }


def load_run_dir(
    run_dir: Path,
    games_every: int = DEFAULT_GAMES_EVERY,
    last: int | None = DEFAULT_LAST,
) -> dict[str, Any]:
    """Carica tutte le curve da `metrics.jsonl` e le partite filtrate da `games/itNNNNN_K.json`."""
    if games_every < 1:
        raise ValueError(f"games_every deve essere >= 1, ricevuto {games_every}")

    metrics_path = run_dir / "metrics.jsonl"
    metrics: list[dict[str, Any]] = []
    if metrics_path.is_file():
        for line in metrics_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                metrics.append(json.loads(line))

    games: list[dict[str, Any]] = []
    games_dir = run_dir / "games"
    if games_dir.is_dir():
        by_iter: dict[int, list[Path]] = {}
        for gpath in sorted(games_dir.glob("it*.json")):
            m = re.match(r"it(\d+)_(\d+)\.json$", gpath.name)
            it_num = int(m.group(1)) if m else 0
            by_iter.setdefault(it_num, []).append(gpath)

        selected_iters = sorted(by_iter)
        if games_every > 1:
            selected_iters = [it for it in selected_iters if it % games_every == 0]
        if last is not None and last > 0:
            selected_iters = selected_iters[-last:]

        for it_num in selected_iters:
            for gpath in by_iter[it_num]:
                raw_game = json.loads(gpath.read_text(encoding="utf-8"))
                games.append(replay_recorded_game(raw_game, gpath.stem, it_num))

    return {
        "name": run_dir.name,
        "path": str(run_dir),
        "metrics": metrics,
        "games": games,
    }


def extract_embedded_payload(html_text: str) -> dict[str, Any]:
    """Estrae e decomprime il payload JSON incorporato nel file HTML generato (usato dai test)."""
    start = html_text.index(_PAYLOAD_START) + len(_PAYLOAD_START)
    end = html_text.index(_PAYLOAD_END)
    payload: dict[str, Any] = json.loads(html_text[start:end].strip())
    for run in payload.get("runs", []):
        run["games"] = [_unpack_game(g) for g in run.get("games", [])]
    return payload


def build_viewer(
    run_dirs: list[Path],
    out_path: Path,
    games_every: int = DEFAULT_GAMES_EVERY,
    last: int | None = DEFAULT_LAST,
) -> Path:
    """Costruisce il file HTML statico con i dati compatti di `run_dirs` e lo scrive in `out_path`."""
    runs: list[dict[str, Any]] = []
    for d in run_dirs:
        run = load_run_dir(Path(d), games_every=games_every, last=last)
        run["games"] = [_pack_game(g) for g in run["games"]]
        runs.append(run)

    payload = {"runs": runs}
    payload_json = json.dumps(payload, separators=(",", ":"))

    html = _HTML_TEMPLATE.replace("__VIEWER_PAYLOAD__", f"{_PAYLOAD_START}\n{payload_json}\n{_PAYLOAD_END}")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    return out_path


_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="it">
<head>
<meta charset="utf-8">
<title>Root PPO Training Viewer</title>
<style>
  :root {
    --bg: #14171c;
    --panel: #1e232b;
    --border: #2f3744;
    --text: #e6edf3;
    --muted: #9da7b3;
    --marquise: #e46c24;
    --eyrie: #3478d6;
    --fox: #d9534f;
    --rabbit: #ebd254;
    --mouse: #e09658;
    --accent: #4ac26b;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    padding: 18px 24px;
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    font-size: 14px;
  }
  h1, h2, h3 { margin: 0 0 10px 0; font-weight: 600; }
  h1 { font-size: 20px; border-bottom: 1px solid var(--border); padding-bottom: 10px; margin-bottom: 16px; }
  h2 { font-size: 16px; margin-top: 20px; }
  .charts-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(310px, 1fr));
    gap: 12px;
    margin-bottom: 22px;
  }
  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 12px;
  }
  .card-title {
    font-size: 13px;
    color: var(--muted);
    margin-bottom: 6px;
    display: flex;
    justify-content: space-between;
  }
  .replay-layout {
    display: grid;
    grid-template-columns: minmax(440px, 1.35fr) minmax(340px, 1fr);
    gap: 16px;
    align-items: start;
  }
  .controls-bar {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    align-items: center;
    margin-bottom: 12px;
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px 12px;
  }
  select, button, input[type="range"] {
    background: #272d38;
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 5px;
    padding: 5px 9px;
    font-size: 13px;
  }
  button { cursor: pointer; }
  button:hover { background: #333b48; }
  input[type="range"] { flex: 1; min-width: 160px; padding: 0; }
  .badge {
    display: inline-block;
    padding: 2px 8px;
    border-radius: 4px;
    font-size: 12px;
    font-weight: 600;
  }
  .seat-0 { background: rgba(228, 108, 36, 0.22); color: #ffa66b; border: 1px solid var(--marquise); }
  .seat-1 { background: rgba(52, 120, 214, 0.22); color: #7cb3ff; border: 1px solid var(--eyrie); }
  .learner-tag { background: rgba(74, 194, 107, 0.22); color: #7ee787; border: 1px solid var(--accent); }
  .top-row {
    display: grid;
    grid-template-columns: 1fr 64px;
    gap: 6px;
    align-items: center;
    margin: 5px 0;
    font-size: 12.5px;
  }
  .bar-bg {
    background: #14171c;
    height: 18px;
    border-radius: 4px;
    position: relative;
    overflow: hidden;
    border: 1px solid var(--border);
  }
  .bar-fill {
    background: rgba(74, 194, 107, 0.35);
    height: 100%;
  }
  .bar-label {
    position: absolute;
    left: 6px;
    top: 1px;
    white-space: nowrap;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 11.5px;
  }
  .kv-table { width: 100%; border-collapse: collapse; font-size: 13px; margin-bottom: 10px; }
  .kv-table td { padding: 5px 4px; border-bottom: 1px solid var(--border); }
  .kv-table td:first-child { color: var(--muted); width: 120px; }
  .mono { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; word-break: break-all; }
</style>
</head>
<body>
  <h1>Root RL — Visualizzatore Addestramento PPO (Locale)</h1>

  <h2>1. Curve per iterazione</h2>
  <div id="charts-container" class="charts-grid"></div>

  <h2>2. Replay delle partite di valutazione</h2>
  <div class="controls-bar">
    <label>Run: <select id="sel-run"></select></label>
    <label>Partita: <select id="sel-game"></select></label>
    <button id="btn-first" title="Inizio">⏮</button>
    <button id="btn-prev" title="Passo precedente (←)">◀</button>
    <button id="btn-next" title="Passo successivo (→)">▶</button>
    <button id="btn-last" title="Fine">⏭</button>
    <input id="step-slider" type="range" min="0" max="0" value="0">
    <span id="step-counter" class="mono">0 / 0</span>
  </div>

  <div class="replay-layout">
    <div class="card">
      <div class="card-title">
        <span id="map-header">Mappa</span>
        <span>Rosso=Volpe | Giallo=Coniglio | Arancio=Topo | Arancione=Marquise | Blu=Eyrie</span>
      </div>
      <svg id="board-svg" viewBox="0 0 640 580" width="100%" style="background:#181c22;border-radius:6px;"></svg>
    </div>

    <div class="card">
      <div class="card-title"><span>Dettaglio decisione e policy learner</span></div>
      <table class="kv-table">
        <tr><td>Turno / Passo</td><td id="info-turn">-</td></tr>
        <tr><td>Punti Vittoria</td><td id="info-vp">-</td></tr>
        <tr><td>Chi decide</td><td id="info-decider">-</td></tr>
        <tr><td>Domanda motore</td><td id="info-pending" class="mono">-</td></tr>
        <tr><td>Azione scelta</td><td id="info-action" class="mono">-</td></tr>
        <tr><td>Valore stimato V(s)</td><td id="info-value" class="mono">-</td></tr>
      </table>
      <div style="font-size:12.5px;color:var(--muted);margin-bottom:6px;">Top-5 azioni del learner (probabilità):</div>
      <div id="info-top5"></div>
    </div>
  </div>

<script id="viewer-data" type="application/json">
__VIEWER_PAYLOAD__
</script>
<script>
(function() {
  const rawText = document.getElementById("viewer-data").textContent
    .replace("<!-- VIEWER_DATA_START -->", "")
    .replace("<!-- VIEWER_DATA_END -->", "");
  const DATA = JSON.parse(rawText);
  const RUN_COLORS = ["#58a6ff", "#f0883e", "#3fb950", "#d2a8ff", "#ff7b72", "#e3b341"];
  const SUITS = ["fox", "rabbit", "mouse"];
  const BUILDINGS = ["Sawmill", "Workshop", "Recruiter", "Roost"];
  const TOKENS = ["Keep", "Wood"];

  function unpackClearingRow(row, nPlayers) {
    const cid = row[0], suitIdx = row[1], slots = row[2], freeSlots = row[3], flags = row[4], rulerVal = row[5];
    const warriors = [], buildings = [], tokens = [];
    for (let p = 0; p < nPlayers; p++) {
      const off = 6 + p * 7;
      warriors.push(row[off]);
      const bMap = {}, tMap = {};
      for (let i = 0; i < 4; i++) {
        if (row[off + 1 + i] > 0) bMap[BUILDINGS[i]] = row[off + 1 + i];
      }
      for (let i = 0; i < 2; i++) {
        if (row[off + 5 + i] > 0) tMap[TOKENS[i]] = row[off + 5 + i];
      }
      buildings.push(bMap);
      tokens.push(tMap);
    }
    return {
      id: cid,
      suit: suitIdx >= 0 && suitIdx < SUITS.length ? SUITS[suitIdx] : null,
      slots: slots,
      free_slots: freeSlots,
      ruin: Boolean(flags & 1),
      corner: Boolean(flags & 2),
      highlighted: Boolean(flags & 4),
      ruler: rulerVal >= 0 ? rulerVal : null,
      warriors: warriors,
      buildings: buildings,
      tokens: tokens
    };
  }

  function ensureFrames(game) {
    if (game.frames) return game;
    const nPlayers = game.factions.length;
    const strings = game.strings || [];
    const cur = new Array(12).fill(null);
    game.frames = (game.cframes || []).map((cf, stepIdx) => {
      const [turn, decV, winV, vp, pIdx, actV, aIdx, lrnV, val, topPacked, deltas] = cf;
      deltas.forEach(crow => { cur[crow[0]] = unpackClearingRow(crow, nPlayers); });
      return {
        step: stepIdx,
        turn: turn,
        decider: decV < 0 ? null : decV,
        winner: winV < 0 ? null : winV,
        vp: vp,
        pending: strings[pIdx],
        action: actV < 0 ? null : actV,
        action_text: strings[aIdx],
        learner: Boolean(lrnV),
        value: val,
        top: topPacked.map(([id, lIdx, pr]) => [id, strings[lIdx], pr]),
        clearings: cur.filter(c => c !== null)
      };
    });
    return game;
  }

  const CHARTS = [
    { key: "vs_greedy_0", title: "vs_greedy — Marquise (seggio 0)", getter: r => r.vs_greedy ? r.vs_greedy[0] : null, threshold: 0.60, yMin: 0, yMax: 1 },
    { key: "vs_greedy_1", title: "vs_greedy — Eyrie (seggio 1)", getter: r => r.vs_greedy ? r.vs_greedy[1] : null, threshold: 0.60, yMin: 0, yMax: 1 },
    { key: "selfplay_marquise", title: "selfplay_marquise (win-rate seggio 0)", getter: r => r.selfplay_marquise, threshold: 0.50, yMin: 0, yMax: 1 },
    { key: "learner_vs_league", title: "learner_vs_league (win-rate)", getter: r => r.learner_vs_league, threshold: 0.50, yMin: 0, yMax: 1 },
    { key: "league_by_seat_0", title: "league_by_seat — Marquise (seggio 0)", getter: r => Array.isArray(r.league_by_seat) ? r.league_by_seat[0] : null, threshold: 0.50, yMin: 0, yMax: 1 },
    { key: "league_by_seat_1", title: "league_by_seat — Eyrie (seggio 1)", getter: r => Array.isArray(r.league_by_seat) ? r.league_by_seat[1] : null, threshold: 0.50, yMin: 0, yMax: 1 },
    { key: "length", title: "length (decisioni / partita)", getter: r => r.length },
    { key: "entropy", title: "entropy", getter: r => r.entropy },
    { key: "kl", title: "kl", getter: r => r.kl },
    { key: "clipfrac", title: "clipfrac", getter: r => r.clipfrac },
    { key: "vf", title: "vf (value loss)", getter: r => r.vf }
  ];

  function renderCharts() {
    const container = document.getElementById("charts-container");
    container.innerHTML = "";
    const W = 320, H = 150, PAD_L = 38, PAD_R = 12, PAD_T = 12, PAD_B = 24;

    CHARTS.forEach(cfg => {
      const card = document.createElement("div");
      card.className = "card";
      const title = document.createElement("div");
      title.className = "card-title";
      title.innerHTML = `<span>${cfg.title}</span>`;
      card.appendChild(title);

      let xs = [], ys = [];
      DATA.runs.forEach(run => {
        run.metrics.forEach(m => {
          const val = cfg.getter(m);
          if (val !== null && val !== undefined && !Number.isNaN(val)) {
            xs.push(m.iteration);
            ys.push(val);
          }
        });
      });

      if (cfg.threshold !== undefined) ys.push(cfg.threshold);
      const xMin = xs.length ? Math.min(...xs) : 1;
      const xMax = xs.length ? Math.max(...xs, xMin + 1) : 2;
      let yMin = cfg.yMin !== undefined ? cfg.yMin : (ys.length ? Math.min(...ys) : 0);
      let yMax = cfg.yMax !== undefined ? cfg.yMax : (ys.length ? Math.max(...ys) : 1);
      if (Math.abs(yMax - yMin) < 1e-6) { yMax = yMin + 1; }

      const sx = x => PAD_L + ((x - xMin) / (xMax - xMin)) * (W - PAD_L - PAD_R);
      const sy = y => H - PAD_B - ((y - yMin) / (yMax - yMin)) * (H - PAD_T - PAD_B);

      let svgParts = [`<svg viewBox="0 0 ${W} ${H}" width="100%">`];
      svgParts.push(`<line x1="${PAD_L}" y1="${PAD_T}" x2="${PAD_L}" y2="${H-PAD_B}" stroke="#3b4352"/>`);
      svgParts.push(`<line x1="${PAD_L}" y1="${H-PAD_B}" x2="${W-PAD_R}" y2="${H-PAD_B}" stroke="#3b4352"/>`);
      svgParts.push(`<text x="4" y="${PAD_T+8}" fill="#9da7b3" font-size="10">${yMax.toFixed(2)}</text>`);
      svgParts.push(`<text x="4" y="${H-PAD_B}" fill="#9da7b3" font-size="10">${yMin.toFixed(2)}</text>`);
      svgParts.push(`<text x="${PAD_L}" y="${H-6}" fill="#9da7b3" font-size="10">it ${xMin}</text>`);
      svgParts.push(`<text x="${W-PAD_R-32}" y="${H-6}" fill="#9da7b3" font-size="10">it ${xMax}</text>`);

      if (cfg.threshold !== undefined) {
        const ty = sy(cfg.threshold);
        svgParts.push(`<line x1="${PAD_L}" y1="${ty}" x2="${W-PAD_R}" y2="${ty}" stroke="#4ac26b" stroke-dasharray="4,3"/>`);
        svgParts.push(`<text x="${W-PAD_R-28}" y="${ty-4}" fill="#4ac26b" font-size="9.5">${cfg.threshold.toFixed(2)}</text>`);
      }

      DATA.runs.forEach((run, rIdx) => {
        const color = RUN_COLORS[rIdx % RUN_COLORS.length];
        const pts = [];
        run.metrics.forEach(m => {
          const v = cfg.getter(m);
          if (v !== null && v !== undefined && !Number.isNaN(v)) {
            pts.push([sx(m.iteration), sy(v)]);
          }
        });
        if (pts.length > 1) {
          const poly = pts.map(p => `${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(" ");
          svgParts.push(`<polyline fill="none" stroke="${color}" stroke-width="2" points="${poly}"/>`);
        }
        pts.forEach(p => {
          svgParts.push(`<circle cx="${p[0].toFixed(1)}" cy="${p[1].toFixed(1)}" r="2.8" fill="${color}"/>`);
        });
      });

      svgParts.push(`</svg>`);
      card.innerHTML += svgParts.join("");
      container.appendChild(card);
    });
  }

  const selRun = document.getElementById("sel-run");
  const selGame = document.getElementById("sel-game");
  const slider = document.getElementById("step-slider");
  let currentRunIdx = 0;
  let currentGameIdx = 0;
  let currentStepIdx = 0;

  function populateRuns() {
    selRun.innerHTML = "";
    DATA.runs.forEach((run, i) => {
      const opt = document.createElement("option");
      opt.value = i;
      opt.textContent = `${run.name} (${run.games.length} partite)`;
      selRun.appendChild(opt);
    });
    populateGames();
  }

  function populateGames() {
    selGame.innerHTML = "";
    const run = DATA.runs[currentRunIdx];
    if (!run || !run.games.length) return;
    run.games.forEach((g, i) => {
      const opt = document.createElement("option");
      opt.value = i;
      const seatName = g.factions[g.learner_seat] || `seggio ${g.learner_seat}`;
      const winStr = g.winner === null ? "troncata" : (g.winner === g.learner_seat ? "VINTA" : "PERSA");
      opt.textContent = `${g.name} — Learner: ${seatName} vs ${g.opponent} (${winStr}, VP ${g.vp.join("-")})`;
      selGame.appendChild(opt);
    });
    currentGameIdx = 0;
    loadSelectedGame();
  }

  function loadSelectedGame() {
    const game = getActiveGame();
    if (!game) return;
    currentStepIdx = 0;
    slider.max = Math.max(0, game.frames.length - 1);
    slider.value = 0;
    renderFrame();
  }

  function getActiveGame() {
    const run = DATA.runs[currentRunIdx];
    if (!run || !run.games || !run.games[currentGameIdx]) return null;
    return ensureFrames(run.games[currentGameIdx]);
  }

  function setStep(idx) {
    const game = getActiveGame();
    if (!game) return;
    currentStepIdx = Math.max(0, Math.min(game.frames.length - 1, idx));
    slider.value = currentStepIdx;
    renderFrame();
  }

  const SUIT_COLOR = { fox: "#d9534f", rabbit: "#ebd254", mouse: "#e09658" };

  function renderFrame() {
    const game = getActiveGame();
    if (!game) return;
    const frame = game.frames[currentStepIdx];
    const total = game.frames.length - 1;
    document.getElementById("step-counter").textContent = `${currentStepIdx} / ${total}`;
    document.getElementById("map-header").textContent =
      `Mappa: ${game.map_name.toUpperCase()} (seed ${game.seed}, random_suits=${game.random_suits})`;

    document.getElementById("info-turn").textContent = `Turno ${frame.turn} — Decisione ${frame.step} di ${total}`;
    document.getElementById("info-vp").innerHTML =
      `<span class="badge seat-0">Marquise: ${frame.vp[0]} VP</span> ` +
      `<span class="badge seat-1">Eyrie: ${frame.vp[1]} VP</span>`;

    if (frame.decider !== null && frame.decider !== undefined) {
      const fName = game.factions[frame.decider] || `Player ${frame.decider}`;
      const role = frame.learner ? `<span class="badge learner-tag">LEARNER</span>` : `<span class="badge">${game.opponent}</span>`;
      document.getElementById("info-decider").innerHTML =
        `<span class="badge seat-${frame.decider}">${fName} (seggio ${frame.decider})</span> ${role}`;
    } else {
      const wText = frame.winner !== null ? `Vincitore: ${game.factions[frame.winner]} (seggio ${frame.winner})` : "Nessun vincitore";
      document.getElementById("info-decider").textContent = wText;
    }

    document.getElementById("info-pending").textContent = frame.pending;
    document.getElementById("info-action").textContent =
      frame.action !== null ? `[${frame.action}] ${frame.action_text}` : frame.action_text;
    document.getElementById("info-value").textContent =
      frame.value !== null && frame.value !== undefined ? frame.value.toFixed(4) : "-";

    const topDiv = document.getElementById("info-top5");
    topDiv.innerHTML = "";
    if (frame.top && frame.top.length) {
      frame.top.forEach(([actId, actLabel, prob]) => {
        const pct = Math.max(0, Math.min(100, prob * 100));
        const row = document.createElement("div");
        row.className = "top-row";
        row.innerHTML = `
          <div class="bar-bg">
            <div class="bar-fill" style="width:${pct.toFixed(1)}%"></div>
            <div class="bar-label">[${actId}] ${actLabel}</div>
          </div>
          <div class="mono" style="text-align:right">${pct.toFixed(1)}%</div>
        `;
        topDiv.appendChild(row);
      });
    } else {
      topDiv.innerHTML = `<div style="color:var(--muted);font-size:12px;">(Mossa dell'avversario o fine partita)</div>`;
    }

    // Disegna la mappa SVG
    const svg = document.getElementById("board-svg");
    const W = 640, H = 580;
    const px = u => 35 + u * (W - 70);
    const py = v => 35 + v * (H - 70);
    const coords = game.clearing_coords;
    let parts = [];

    game.paths.forEach(([a, b]) => {
      const x1 = px(coords[a][0]), y1 = py(coords[a][1]);
      const x2 = px(coords[b][0]), y2 = py(coords[b][1]);
      parts.push(`<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="#445063" stroke-width="3.5" stroke-dasharray="6,4"/>`);
    });

    frame.clearings.forEach(c => {
      const cx = px(coords[c.id][0]), cy = py(coords[c.id][1]);
      const sCol = SUIT_COLOR[c.suit] || "#8b949e";
      const rStroke = c.ruler === 0 ? "#e46c24" : (c.ruler === 1 ? "#3478d6" : "#586069");
      const rWidth = c.highlighted ? 4.5 : (c.ruler !== null ? 3.5 : 2);

      parts.push(`<circle cx="${cx}" cy="${cy}" r="36" fill="#222730" stroke="${rStroke}" stroke-width="${rWidth}"/>`);
      parts.push(`<circle cx="${cx-22}" cy="${cy-22}" r="10" fill="${sCol}"/>`);
      parts.push(`<text x="${cx-22}" y="${cy-18}" text-anchor="middle" fill="#111" font-size="11" font-weight="700">${c.id}</text>`);

      const suitLabel = c.suit ? c.suit.toUpperCase() : "?";
      parts.push(`<text x="${cx+4}" y="${cy-20}" text-anchor="middle" fill="${sCol}" font-size="10" font-weight="600">${suitLabel} (${c.slots-c.free_slots}/${c.slots}${c.ruin ? " R" : ""})</text>`);

      // Guerrieri
      parts.push(`<rect x="${cx-28}" y="${cy-11}" width="25" height="17" rx="3" fill="#e46c24"/>`);
      parts.push(`<text x="${cx-15.5}" y="${cy+1}" text-anchor="middle" fill="#fff" font-size="11" font-weight="700">${c.warriors[0] || 0}</text>`);
      parts.push(`<rect x="${cx+3}" y="${cy-11}" width="25" height="17" rx="3" fill="#3478d6"/>`);
      parts.push(`<text x="${cx+15.5}" y="${cy+1}" text-anchor="middle" fill="#fff" font-size="11" font-weight="700">${c.warriors[1] || 0}</text>`);

      // Edifici e segnalini
      let bTokens = [];
      [0, 1].forEach(p => {
        const bMap = c.buildings[p] || {};
        Object.keys(bMap).forEach(k => bTokens.push(`${k[0]}:${bMap[k]}`));
        const tMap = c.tokens[p] || {};
        Object.keys(tMap).forEach(k => bTokens.push(`${k[0].toLowerCase()}:${tMap[k]}`));
      });
      const btText = bTokens.length ? bTokens.join(" ") : "-";
      parts.push(`<text x="${cx}" y="${cy+20}" text-anchor="middle" fill="#c9d1d9" font-size="10">${btText}</text>`);
    });

    svg.innerHTML = parts.join("");
  }

  selRun.addEventListener("change", () => { currentRunIdx = Number(selRun.value); populateGames(); });
  selGame.addEventListener("change", () => { currentGameIdx = Number(selGame.value); loadSelectedGame(); });
  slider.addEventListener("input", () => setStep(Number(slider.value)));
  document.getElementById("btn-first").addEventListener("click", () => setStep(0));
  document.getElementById("btn-prev").addEventListener("click", () => setStep(currentStepIdx - 1));
  document.getElementById("btn-next").addEventListener("click", () => setStep(currentStepIdx + 1));
  document.getElementById("btn-last").addEventListener("click", () => {
    const g = getActiveGame();
    if (g) setStep(g.frames.length - 1);
  });
  window.addEventListener("keydown", e => {
    if (e.key === "ArrowLeft") setStep(currentStepIdx - 1);
    else if (e.key === "ArrowRight") setStep(currentStepIdx + 1);
  });

  renderCharts();
  populateRuns();
})();
</script>
</body>
</html>
"""


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Genera un file HTML statico con curve e replay PPO")
    parser.add_argument("dirs", nargs="+", type=Path, help="Una o più cartelle di run PPO")
    parser.add_argument("-o", "--output", type=Path, default=Path("viewer.html"), help="File HTML di output")
    parser.add_argument(
        "--games-every",
        type=int,
        default=None,
        help="Includi solo le valutazioni con iterazione multipla di N",
    )
    parser.add_argument(
        "--last",
        type=int,
        default=None,
        help=f"Includi solo le ultime N valutazioni (0 = tutte; default {DEFAULT_LAST} se non si filtra)",
    )
    args = parser.parse_args(argv)

    if args.games_every is None and args.last is None:
        games_every: int = DEFAULT_GAMES_EVERY
        last: int | None = DEFAULT_LAST
    else:
        games_every = args.games_every if args.games_every is not None else 1
        last = args.last if (args.last is not None and args.last > 0) else None

    out = build_viewer(args.dirs, args.output, games_every=games_every, last=last)
    print(f"Viewer generato in {out} ({len(args.dirs)} run)")


if __name__ == "__main__":
    main()
