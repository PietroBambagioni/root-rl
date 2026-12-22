"""Visualizzatore HTML statico e autonomo dell'addestramento PPO (curve + replay delle partite).

Legge una o più cartelle di output di `rl.ppo` (`metrics.jsonl` e `games/itNNNNN_K.json`),
rigioca ogni partita registrata selezionata col motore Rust `root_rs` estraendo i pezzi in ogni
radura da `game.observe(0)` (secondo il layout `CLEARING_FEATURES` in `engine/root-engine/src/encoding.rs`),
codifica gli stati in forma numerica compatta e genera un singolo file HTML locale senza dipendenze esterne.

Uso:
  uv run python -m tools.training.train_viewer checkpoints/ppo_seed0 -o viewer.html
  uv run python -m tools.training.train_viewer runs/seed0 runs/seed1 runs/seed2 --games-every 50 --last 10 -o viewer.html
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
from rl.ppo import ALL_FACTIONS, new_game
from vision.board import get_clearing_coords

SUIT_NAMES: tuple[str, str, str] = ("fox", "rabbit", "mouse")
# Colonne delle radure per nome, dal motore (`encoding::clearing_feature_names`): niente offset
# cablati, così nuove fazioni o pezzi non rompono il viewer.
FEATURE_INDEX: dict[str, int] = {n: i for i, n in enumerate(root_rs.Game.CLEARING_FEATURE_NAMES)}
BUILDING_NAMES: tuple[str, ...] = tuple(
    n.removeprefix("p0:building:") for n in root_rs.Game.CLEARING_FEATURE_NAMES if n.startswith("p0:building:")
)
TOKEN_NAMES: tuple[str, ...] = tuple(
    n.removeprefix("p0:token:") for n in root_rs.Game.CLEARING_FEATURE_NAMES if n.startswith("p0:token:")
)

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
    """Decodifica lo stato pubblico delle 12 radure da `game.observe(0)[0]`.

    Le colonne si leggono per nome (`FEATURE_INDEX`); con `viewer = 0` il giocatore relativo `p`
    è il giocatore `p` del motore. Guerrieri `/ 10`, slot `/ 3`, flag e conteggi di edifici e
    segnalini così come sono.
    """
    clearings_arr, _ = game.observe(0)
    n_players = game.num_players
    out: list[dict[str, Any]] = []

    for cid in range(root_rs.Game.MAX_CLEARINGS):
        row = clearings_arr[cid]
        suit: str | None = None
        for s_name in SUIT_NAMES:
            if float(row[FEATURE_INDEX[f"suit:{s_name}"]]) > 0.5:
                suit = s_name
                break

        slots = int(round(float(row[FEATURE_INDEX["slots"]]) * 3.0))
        free_slots = int(round(float(row[FEATURE_INDEX["free_slots"]]) * 3.0))
        ruin = bool(float(row[FEATURE_INDEX["ruin"]]) > 0.5)
        corner = bool(float(row[FEATURE_INDEX["corner"]]) > 0.5)
        highlighted = bool(float(row[FEATURE_INDEX["focus:0"]]) > 0.5 or float(row[FEATURE_INDEX["focus:1"]]) > 0.5)

        ruler: int | None = None
        warriors: list[int] = []
        buildings: list[dict[str, int]] = []
        tokens: list[dict[str, int]] = []

        for p in range(n_players):
            w = int(round(float(row[FEATURE_INDEX[f"p{p}:warriors"]]) * 10.0))
            warriors.append(w)
            if float(row[FEATURE_INDEX[f"p{p}:ruler"]]) > 0.5:
                ruler = p

            b_map: dict[str, int] = {}
            for b_name in BUILDING_NAMES:
                cnt = int(round(float(row[FEATURE_INDEX[f"p{p}:building:{b_name}"]])))
                if cnt > 0:
                    b_map[b_name] = cnt
            buildings.append(b_map)

            t_map: dict[str, int] = {}
            for t_name in TOKEN_NAMES:
                cnt = int(round(float(row[FEATURE_INDEX[f"p{p}:token:{t_name}"]])))
                if cnt > 0:
                    t_map[t_name] = cnt
            tokens.append(t_map)

        tower = bool(float(row[FEATURE_INDEX["tower"]]) > 0.5)
        ferry = bool(float(row[FEATURE_INDEX["ferry"]]) > 0.5)
        closed_count = int(round(float(row[FEATURE_INDEX["closed_paths"]]) * 2.0))

        out.append({
            "id": cid,
            "suit": suit,
            "slots": slots,
            "free_slots": free_slots,
            "ruin": ruin,
            "corner": corner,
            "highlighted": highlighted,
            "tower": tower,
            "ferry": ferry,
            "closed_count": closed_count,
            "ruler": ruler,
            "warriors": warriors,
            "buildings": buildings,
            "tokens": tokens,
        })
    return out


def resolve_closed_paths(
    initial_closed_paths: list[list[int]],
    clearings: list[dict[str, Any]],
    prev_closed_paths: list[list[int]] | None = None,
) -> tuple[list[list[int]], list[list[int]]]:
    """Ricava i sentieri ancora chiusi e quelli aperti confrontando `closed_paths` col calo della colonna `closed_paths`."""
    if not initial_closed_paths:
        return [], []

    target_deg = [0] * root_rs.Game.MAX_CLEARINGS
    for c in clearings:
        target_deg[int(c["id"])] = int(c.get("closed_count", 0))

    active = [list(p) for p in (prev_closed_paths if prev_closed_paths is not None else initial_closed_paths)]
    cur_deg = [0] * root_rs.Game.MAX_CLEARINGS
    for u, v in active:
        cur_deg[u] += 1
        cur_deg[v] += 1

    # Rimuove i sentieri i cui due estremi mostrano un calo nella colonna 52
    changed = True
    while changed and cur_deg != target_deg:
        changed = False
        candidates = [p for p in active if cur_deg[p[0]] > target_deg[p[0]] and cur_deg[p[1]] > target_deg[p[1]]]
        if len(candidates) == 1:
            u, v = candidates[0]
            active.remove([u, v])
            cur_deg[u] -= 1
            cur_deg[v] -= 1
            changed = True
        elif len(candidates) > 1:
            # Se più sentieri sono stati aperti insieme, cerca il sottoinsieme compatibile coi gradi della colonna 52
            for mask in range(1 << len(active)):
                deg = [0] * root_rs.Game.MAX_CLEARINGS
                sub: list[list[int]] = []
                for idx, (u, v) in enumerate(active):
                    if mask & (1 << idx):
                        sub.append([u, v])
                        deg[u] += 1
                        deg[v] += 1
                if deg == target_deg:
                    active = sub
                    cur_deg = deg
                    break
            break

    active_set = {tuple(p) for p in active}
    closed_now = [list(p) for p in initial_closed_paths if tuple(p) in active_set]
    opened_now = [list(p) for p in initial_closed_paths if tuple(p) not in active_set]
    return closed_now, opened_now


def _pack_clearing_row(c: dict[str, Any], n_players: int) -> list[int]:
    """Codifica una radura come vettore di interi `[id, suit, slots, free_slots, flags, ruler, ...]`."""
    suit_idx = SUIT_NAMES.index(c["suit"]) if c["suit"] in SUIT_NAMES else -1
    closed_cnt = int(c.get("closed_count", 0)) & 7
    flags = (
        (1 if c["ruin"] else 0)
        | (2 if c["corner"] else 0)
        | (4 if c["highlighted"] else 0)
        | (8 if c.get("tower", False) else 0)
        | (16 if c.get("ferry", False) else 0)
        | (closed_cnt << 5)
    )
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
    nb, nt = len(BUILDING_NAMES), len(TOKEN_NAMES)
    for p in range(n_players):
        off = 6 + p * (1 + nb + nt)
        warriors.append(int(row[off]))
        b_map = {
            b_name: int(row[off + 1 + i])
            for i, b_name in enumerate(BUILDING_NAMES)
            if int(row[off + 1 + i]) > 0
        }
        t_map = {
            t_name: int(row[off + 1 + nb + i])
            for i, t_name in enumerate(TOKEN_NAMES)
            if int(row[off + 1 + nb + i]) > 0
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
        "tower": bool(flags & 8),
        "ferry": bool(flags & 16),
        "closed_count": int((flags >> 5) & 7),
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
        "closed_paths": game.get("closed_paths", []),
        "rivers": game.get("rivers", []),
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
    initial_closed: list[list[int]] = [list(p) for p in packed.get("closed_paths", [])]
    active_closed: list[list[int]] | None = None
    cur_clearings: list[dict[str, Any] | None] = [None] * root_rs.Game.MAX_CLEARINGS
    frames: list[dict[str, Any]] = []
    raw_steps: list[dict[str, Any]] = []

    for step_idx, cf in enumerate(cframes):
        turn, dec_v, win_v, vp, p_idx, act_v, a_idx, lrn_v, val, top_packed, deltas = cf
        for crow in deltas:
            cur_clearings[int(crow[0])] = _unpack_clearing_row(crow, n_players)
        clearings = [c for c in cur_clearings if c is not None]
        closed_now, opened_now = resolve_closed_paths(initial_closed, clearings, active_closed)
        active_closed = closed_now
        tower_cid = next((int(c["id"]) for c in clearings if c.get("tower")), None)
        ferry_cid = next((int(c["id"]) for c in clearings if c.get("ferry")), None)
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
            "closed_paths": closed_now,
            "opened_paths": opened_now,
            "tower": tower_cid,
            "ferry": ferry_cid,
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
    map_file = "fall" if map_name == "autumn" else map_name
    map_json = (DATA / "maps" / f"{map_file}.json").read_text()
    map_info = json.loads(map_json)
    cards_json = (DATA / "cards" / "base.json").read_text()
    seed = int(game_data["seed"])
    random_suits = bool(game_data.get("random_suits", False))

    g = new_game(map_json, cards_json, seed, random_suits, [ALL_FACTIONS.index(f) for f in game_data["factions"]])
    action_names = g.action_names
    coords = get_clearing_coords(map_name).round(4).tolist()
    paths = [list(p) for p in map_info.get("paths", [])]
    initial_closed_paths = [list(p) for p in map_info.get("closed_paths", [])]
    rivers = [list(r) for r in map_info.get("rivers", [])]

    raw_steps: list[dict[str, Any]] = game_data["steps"]
    frames: list[dict[str, Any]] = []
    active_closed: list[list[int]] | None = None

    for step_idx, s in enumerate(raw_steps):
        act = int(s["action"])
        act_text = action_names[act] if 0 <= act < len(action_names) else f"Action({act})"
        is_learner = bool(s.get("learner", False))
        val = s.get("value") if is_learner else None
        top_list: list[list[Any]] = []
        if is_learner and "top" in s:
            for top_act, top_prob in s["top"]:
                t_id = int(top_act)
                t_lbl = action_names[t_id] if 0 <= t_id < len(action_names) else f"Action({t_id})"
                top_list.append([t_id, t_lbl, float(top_prob)])

        clearings = decode_clearings_from_obs(g)
        closed_now, opened_now = resolve_closed_paths(initial_closed_paths, clearings, active_closed)
        active_closed = closed_now
        tower_cid = next((int(c["id"]) for c in clearings if c.get("tower")), None)
        ferry_cid = next((int(c["id"]) for c in clearings if c.get("ferry")), None)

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
            "clearings": clearings,
            "closed_paths": closed_now,
            "opened_paths": opened_now,
            "tower": tower_cid,
            "ferry": ferry_cid,
        })
        g.step(act)
        g.resolve_chances()

    # Stato finale al termine della partita
    final_clearings = decode_clearings_from_obs(g)
    closed_final, opened_final = resolve_closed_paths(initial_closed_paths, final_clearings, active_closed)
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
        "clearings": final_clearings,
        "closed_paths": closed_final,
        "opened_paths": opened_final,
        "tower": next((int(c["id"]) for c in final_clearings if c.get("tower")), None),
        "ferry": next((int(c["id"]) for c in final_clearings if c.get("ferry")), None),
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
        "closed_paths": initial_closed_paths,
        "rivers": rivers,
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

    payload = {"runs": runs, "building_names": list(BUILDING_NAMES), "token_names": list(TOKEN_NAMES)}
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
  /* Palette scura della skill dataviz: piano, superficie, inchiostri, griglia */
  :root {
    color-scheme: dark;
    --bg: #0b0b0b;
    --panel: #191919;
    --border: rgba(255, 255, 255, 0.10);
    --text: #efefef;
    --muted: #9c9c9c;
    --grid: #303030;
    --axis: #474747;
    --series-1: #338ced;
    --series-2: #e76624;
    --series-3: #00a888;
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
    grid-template-columns: repeat(auto-fill, minmax(380px, 1fr));
    gap: 16px;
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
  .section-note { color: var(--muted); font-size: 13px; margin: -4px 0 12px 0; }
  .chart-toolbar {
    display: flex; flex-wrap: wrap; gap: 8px 24px; align-items: center;
    margin: 8px 0 16px 0; font-size: 13px; color: var(--muted);
  }
  .legend { display: flex; flex-wrap: wrap; gap: 6px 18px; }
  .legend-item { display: inline-flex; align-items: center; gap: 8px; color: var(--text); }
  .line-key { width: 16px; height: 2px; border-radius: 1px; display: inline-block; }
  .smooth-ctl { display: inline-flex; align-items: center; gap: 8px; }
  .smooth-ctl input[type="range"] { flex: none; width: 140px; min-width: 0; }
  .chart-card { position: relative; padding: 14px 16px 10px 16px; }
  .chart-name { font-size: 14px; font-weight: 600; color: var(--text); }
  .chart-sub { font-size: 12px; color: var(--muted); margin: 2px 0 8px 0; }
  .chart-card svg { display: block; overflow: visible; }
  .chart-card svg text { font-variant-numeric: tabular-nums; }
  .tooltip {
    position: absolute; pointer-events: none; display: none; z-index: 5;
    background: #262626; border: 1px solid var(--border); border-radius: 6px;
    padding: 6px 10px; font-size: 12px; white-space: nowrap;
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.4);
  }
  .tooltip .tt-head { color: var(--muted); margin-bottom: 4px; }
  .tooltip .tt-row { display: flex; align-items: center; gap: 8px; line-height: 1.6; }
  .tooltip .tt-val { font-weight: 600; color: var(--text); font-variant-numeric: tabular-nums; min-width: 52px; }
  .tooltip .tt-raw { color: var(--muted); font-variant-numeric: tabular-nums; }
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

  <div class="chart-toolbar">
    <div id="run-legend" class="legend"></div>
    <label class="smooth-ctl">Smussamento EMA
      <input id="smooth-slider" type="range" min="0" max="0.99" step="0.01" value="0.9">
      <span id="smooth-value" class="mono">0.90</span>
    </label>
  </div>

  <h2>1. Valutazione</h2>
  <p class="section-note">Win-rate del learner (0–100%). Linea piena = media mobile esponenziale, traccia tenue = valore grezzo, tratteggio = soglia.</p>
  <div id="charts-eval" class="charts-grid"></div>

  <h2>2. Ottimizzazione PPO</h2>
  <p class="section-note">Statistiche dell'update. Asse y ritagliato al 1°–99° percentile: i picchi isolati escono dal riquadro.</p>
  <div id="charts-ppo" class="charts-grid"></div>

  <h2>3. Replay delle partite di valutazione</h2>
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
  // Ordine categorico fisso (skill dataviz, modo scuro); le prime 3 passano la validazione CVD tra tutte le coppie
  const RUN_COLORS = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"];
  const SUITS = ["fox", "rabbit", "mouse"];
  // nomi dei pezzi dal motore (`BUILDING_NAMES`, `TOKEN_NAMES` in Python)
  const BUILDINGS = DATA.building_names;
  const TOKENS = DATA.token_names;

  function unpackClearingRow(row, nPlayers) {
    const cid = row[0], suitIdx = row[1], slots = row[2], freeSlots = row[3], flags = row[4], rulerVal = row[5];
    const warriors = [], buildings = [], tokens = [];
    for (let p = 0; p < nPlayers; p++) {
      const nb = BUILDINGS.length, nt = TOKENS.length;
      const off = 6 + p * (1 + nb + nt);
      warriors.push(row[off]);
      const bMap = {}, tMap = {};
      for (let i = 0; i < nb; i++) {
        if (row[off + 1 + i] > 0) bMap[BUILDINGS[i]] = row[off + 1 + i];
      }
      for (let i = 0; i < nt; i++) {
        if (row[off + 1 + nb + i] > 0) tMap[TOKENS[i]] = row[off + 1 + nb + i];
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
      tower: Boolean(flags & 8),
      ferry: Boolean(flags & 16),
      closed_count: (flags >> 5) & 7,
      ruler: rulerVal >= 0 ? rulerVal : null,
      warriors: warriors,
      buildings: buildings,
      tokens: tokens
    };
  }

  function resolveClosedPaths(initialClosed, clearings, prevClosed) {
    if (!initialClosed || !initialClosed.length) return { closed: [], opened: [] };
    const targetDeg = new Array(12).fill(0);
    clearings.forEach(c => { targetDeg[c.id] = c.closed_count || 0; });
    let active = (prevClosed || initialClosed).map(p => [p[0], p[1]]);
    const curDeg = new Array(12).fill(0);
    active.forEach(([u, v]) => { curDeg[u]++; curDeg[v]++; });

    let changed = true;
    const degMismatch = () => curDeg.some((d, i) => d !== targetDeg[i]);
    while (changed && degMismatch()) {
      changed = false;
      const cands = active.filter(([u, v]) => curDeg[u] > targetDeg[u] && curDeg[v] > targetDeg[v]);
      if (cands.length === 1) {
        const [u, v] = cands[0];
        active = active.filter(p => !(p[0] === u && p[1] === v));
        curDeg[u]--; curDeg[v]--;
        changed = true;
      } else if (cands.length > 1) {
        for (let mask = 0; mask < (1 << active.length); mask++) {
          const deg = new Array(12).fill(0);
          const sub = [];
          active.forEach(([u, v], idx) => {
            if (mask & (1 << idx)) { sub.push([u, v]); deg[u]++; deg[v]++; }
          });
          if (deg.every((d, i) => d === targetDeg[i])) { active = sub; break; }
        }
        break;
      }
    }
    const key = ([u, v]) => `${u}-${v}`;
    const activeSet = new Set(active.map(key));
    return {
      closed: initialClosed.filter(p => activeSet.has(key(p))),
      opened: initialClosed.filter(p => !activeSet.has(key(p)))
    };
  }

  function ensureFrames(game) {
    if (game.frames) return game;
    const nPlayers = game.factions.length;
    const strings = game.strings || [];
    const initialClosed = game.closed_paths || [];
    let prevClosed = null;
    const cur = new Array(12).fill(null);
    game.frames = (game.cframes || []).map((cf, stepIdx) => {
      const [turn, decV, winV, vp, pIdx, actV, aIdx, lrnV, val, topPacked, deltas] = cf;
      deltas.forEach(crow => { cur[crow[0]] = unpackClearingRow(crow, nPlayers); });
      const clearings = cur.filter(c => c !== null);
      const { closed, opened } = resolveClosedPaths(initialClosed, clearings, prevClosed);
      prevClosed = closed;
      const towerClearing = clearings.find(c => c.tower);
      const ferryClearing = clearings.find(c => c.ferry);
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
        clearings: clearings,
        closed_paths: closed,
        opened_paths: opened,
        tower: towerClearing ? towerClearing.id : null,
        ferry: ferryClearing ? ferryClearing.id : null
      };
    });
    return game;
  }

  // group: sezione della pagina; pct: asse in percentuale; threshold: linea di riferimento
  const CHARTS = [
    { key: "vs_greedy_0", group: "eval", pct: true, title: "Contro Greedy — learner Marquise", sub: "vs_greedy · seggio 0", getter: r => r.vs_greedy ? r.vs_greedy[0] : null, threshold: 0.60, yMin: 0, yMax: 1 },
    { key: "vs_greedy_1", group: "eval", pct: true, title: "Contro Greedy — learner Eyrie", sub: "vs_greedy · seggio 1", getter: r => r.vs_greedy ? r.vs_greedy[1] : null, threshold: 0.60, yMin: 0, yMax: 1 },
    { key: "selfplay_marquise", group: "eval", pct: true, title: "Self-play — vittorie Marquise", sub: "selfplay_marquise · win-rate del seggio 0", getter: r => r.selfplay_marquise, threshold: 0.50, yMin: 0, yMax: 1 },
    { key: "learner_vs_league", group: "eval", pct: true, title: "Learner contro la league", sub: "learner_vs_league · win-rate complessivo", getter: r => r.learner_vs_league, threshold: 0.50, yMin: 0, yMax: 1 },
    { key: "league_by_seat_0", group: "eval", pct: true, title: "League — learner Marquise", sub: "league_by_seat · seggio 0", getter: r => Array.isArray(r.league_by_seat) ? r.league_by_seat[0] : null, threshold: 0.50, yMin: 0, yMax: 1 },
    { key: "league_by_seat_1", group: "eval", pct: true, title: "League — learner Eyrie", sub: "league_by_seat · seggio 1", getter: r => Array.isArray(r.league_by_seat) ? r.league_by_seat[1] : null, threshold: 0.50, yMin: 0, yMax: 1 },
    { key: "length", group: "ppo", title: "Lunghezza delle partite", sub: "length · decisioni per partita", getter: r => r.length },
    { key: "entropy", group: "ppo", title: "Entropia della policy", sub: "entropy", getter: r => r.entropy },
    { key: "kl", group: "ppo", title: "KL tra policy vecchia e nuova", sub: "kl · approssimata", getter: r => r.kl },
    { key: "clipfrac", group: "ppo", title: "Frazione di ratio clippati", sub: "clipfrac", getter: r => r.clipfrac },
    { key: "vf", group: "ppo", title: "Value loss", sub: "vf", getter: r => r.vf }
  ];

  const SVG_NS = "http://www.w3.org/2000/svg";
  const CHART_H = 210, PAD_L = 46, PAD_R = 14, PAD_T = 10, PAD_B = 24;
  const runColor = i => RUN_COLORS[i % RUN_COLORS.length];
  let smoothing = 0.9;
  const chartStates = [];

  function svgEl(tag, attrs) {
    const el = document.createElementNS(SVG_NS, tag);
    Object.entries(attrs).forEach(([k, v]) => el.setAttribute(k, v));
    return el;
  }

  // EMA con correzione del bias iniziale (come TensorBoard): alpha=0 restituisce i dati grezzi
  function ema(ys, alpha) {
    let acc = 0, w = 0;
    return ys.map(y => { acc = alpha * acc + (1 - alpha) * y; w = alpha * w + (1 - alpha); return acc / w; });
  }

  function niceStep(span, n) {
    const raw = span / Math.max(1, n);
    const p = Math.pow(10, Math.floor(Math.log10(raw)));
    const f = raw / p;
    return (f < 1.5 ? 1 : f < 3 ? 2 : f < 7 ? 5 : 10) * p;
  }

  function tickValues(lo, hi, step) {
    const out = [];
    for (let v = Math.ceil(lo / step - 1e-9) * step; v <= hi + step * 1e-9; v += step) out.push(+v.toFixed(12));
    return out;
  }

  function quantile(sorted, q) {
    return sorted[Math.min(sorted.length - 1, Math.max(0, Math.round(q * (sorted.length - 1))))];
  }

  function fmtTick(v, step, pct) {
    if (pct) return `${Math.round(v * 100)}%`;
    return v.toFixed(Math.max(0, -Math.floor(Math.log10(step) + 1e-9)));
  }

  function fmtValue(v, pct) {
    if (pct) return `${(v * 100).toFixed(1)}%`;
    return Math.abs(v) >= 100 ? v.toFixed(0) : v.toPrecision(3);
  }

  function nearestIndex(xs, x) {
    let lo = 0, hi = xs.length - 1;
    while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (xs[mid] <= x) lo = mid; else hi = mid; }
    return Math.abs(xs[hi] - x) < Math.abs(xs[lo] - x) ? hi : lo;
  }

  function collectSeries(cfg) {
    return DATA.runs.map(run => {
      const xs = [], ys = [];
      run.metrics.forEach(m => {
        const v = cfg.getter(m);
        if (v !== null && v !== undefined && !Number.isNaN(v)) { xs.push(m.iteration); ys.push(v); }
      });
      return { xs, ys };
    });
  }

  function renderLegend() {
    const legend = document.getElementById("run-legend");
    legend.innerHTML = "";
    DATA.runs.forEach((run, i) => {
      const item = document.createElement("span");
      item.className = "legend-item";
      const key = document.createElement("span");
      key.className = "line-key";
      key.style.background = runColor(i);
      item.appendChild(key);
      item.appendChild(document.createTextNode(run.name));
      legend.appendChild(item);
    });
  }

  function drawChart(state) {
    const { cfg, holder, tooltip, series } = state;
    holder.innerHTML = "";
    const W = Math.max(240, holder.clientWidth);
    const H = CHART_H;
    const plotW = W - PAD_L - PAD_R, plotH = H - PAD_T - PAD_B;

    const allX = series.flatMap(s => s.xs);
    if (!allX.length) {
      holder.style.height = `${H}px`;
      holder.style.display = "grid";
      holder.style.placeItems = "center";
      holder.style.color = "var(--muted)";
      holder.textContent = "Nessun dato registrato";
      return;
    }
    const smoothed = series.map(s => ema(s.ys, smoothing));

    // Dominio x: iterazioni; dominio y: fisso per i win-rate, altrimenti 1°–99° percentile dei grezzi
    const xMin = Math.min(...allX), xMax = Math.max(xMin + 1, ...allX);
    let yLo, yHi, yStep;
    if (cfg.yMin !== undefined) {
      yLo = cfg.yMin; yHi = cfg.yMax; yStep = cfg.pct ? 0.25 : niceStep(yHi - yLo, 4);
    } else {
      const sorted = series.flatMap(s => s.ys).sort((a, b) => a - b);
      let lo = quantile(sorted, 0.01), hi = quantile(sorted, 0.99);
      if (hi - lo < 1e-12) { lo -= 0.5; hi += 0.5; }
      yStep = niceStep(hi - lo, 4);
      yLo = Math.floor(lo / yStep) * yStep; yHi = Math.ceil(hi / yStep) * yStep;
      if (lo >= 0 && yLo < 0) yLo = 0;
    }
    const sx = x => PAD_L + ((x - xMin) / (xMax - xMin)) * plotW;
    const sy = y => PAD_T + plotH - ((y - yLo) / (yHi - yLo)) * plotH;

    const svg = svgEl("svg", { width: W, height: H, viewBox: `0 0 ${W} ${H}` });
    const clipId = `clip-${cfg.key}`;
    const defs = svgEl("defs", {});
    const clip = svgEl("clipPath", { id: clipId });
    clip.appendChild(svgEl("rect", { x: PAD_L, y: PAD_T - 2, width: plotW, height: plotH + 4 }));
    defs.appendChild(clip);
    svg.appendChild(defs);

    // Griglia orizzontale a filo, etichette y a destra-allineate
    tickValues(yLo, yHi, yStep).forEach(v => {
      const y = sy(v);
      svg.appendChild(svgEl("line", { x1: PAD_L, x2: W - PAD_R, y1: y, y2: y, stroke: v === yLo ? "var(--axis)" : "var(--grid)", "stroke-width": 1 }));
      const t = svgEl("text", { x: PAD_L - 8, y: y + 4, "text-anchor": "end", fill: "var(--muted)", "font-size": 11 });
      t.textContent = fmtTick(v, yStep, cfg.pct);
      svg.appendChild(t);
    });

    // Etichette x sulle iterazioni "tonde"
    const xStep = niceStep(xMax - xMin, Math.max(2, Math.floor(plotW / 90)));
    tickValues(xMin, xMax, xStep).forEach(v => {
      const t = svgEl("text", { x: sx(v), y: H - 6, "text-anchor": "middle", fill: "var(--muted)", "font-size": 11 });
      t.textContent = v;
      svg.appendChild(t);
    });

    if (cfg.threshold !== undefined) {
      const ty = sy(cfg.threshold);
      svg.appendChild(svgEl("line", { x1: PAD_L, x2: W - PAD_R, y1: ty, y2: ty, stroke: "var(--muted)", "stroke-width": 1, "stroke-dasharray": "4 4", opacity: 0.7 }));
      const t = svgEl("text", { x: PAD_L + 6, y: ty - 5, fill: "var(--muted)", "font-size": 11, stroke: "var(--panel)", "stroke-width": 3, "paint-order": "stroke" });
      t.textContent = `soglia ${fmtTick(cfg.threshold, 0.01, cfg.pct)}`;
      svg.appendChild(t);
    }

    const data = svgEl("g", { "clip-path": `url(#${clipId})` });
    const toPoints = (xs, ys) => xs.map((x, i) => `${sx(x).toFixed(1)},${sy(ys[i]).toFixed(1)}`).join(" ");
    // Prima tutte le tracce grezze (sotto), poi le EMA (sopra)
    series.forEach((s, i) => {
      if (s.xs.length > 1 && smoothing > 0) {
        data.appendChild(svgEl("polyline", { points: toPoints(s.xs, s.ys), fill: "none", stroke: runColor(i), "stroke-width": 1, opacity: 0.22 }));
      }
    });
    series.forEach((s, i) => {
      if (s.xs.length > 1) {
        data.appendChild(svgEl("polyline", { points: toPoints(s.xs, smoothed[i]), fill: "none", stroke: runColor(i), "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round" }));
      }
    });
    svg.appendChild(data);

    // Punto finale di ogni run con anello del colore della superficie
    series.forEach((s, i) => {
      if (!s.xs.length) return;
      const n = s.xs.length - 1;
      svg.appendChild(svgEl("circle", { cx: sx(s.xs[n]), cy: Math.min(PAD_T + plotH, Math.max(PAD_T, sy(smoothed[i][n]))), r: 4, fill: runColor(i), stroke: "var(--panel)", "stroke-width": 2 }));
    });

    // Livello di hover: mirino verticale + punti + tooltip con tutte le run
    const cross = svgEl("line", { y1: PAD_T, y2: PAD_T + plotH, stroke: "var(--muted)", "stroke-width": 1, visibility: "hidden" });
    svg.appendChild(cross);
    const hoverDots = series.map((s, i) => {
      const c = svgEl("circle", { r: 4, fill: runColor(i), stroke: "var(--panel)", "stroke-width": 2, visibility: "hidden" });
      svg.appendChild(c);
      return c;
    });
    const hit = svgEl("rect", { x: PAD_L, y: 0, width: plotW, height: H - PAD_B, fill: "transparent" });
    svg.appendChild(hit);

    hit.addEventListener("pointermove", ev => {
      const box = svg.getBoundingClientRect();
      const px = ev.clientX - box.left;
      const target = xMin + ((px - PAD_L) / plotW) * (xMax - xMin);
      let snapX = null;
      const rows = [];
      series.forEach((s, i) => {
        if (!s.xs.length) { hoverDots[i].setAttribute("visibility", "hidden"); return; }
        const k = nearestIndex(s.xs, target);
        if (snapX === null || Math.abs(s.xs[k] - target) < Math.abs(snapX - target)) snapX = s.xs[k];
        hoverDots[i].setAttribute("cx", sx(s.xs[k]));
        hoverDots[i].setAttribute("cy", sy(smoothed[i][k]));
        hoverDots[i].setAttribute("visibility", "visible");
        rows.push({ i, it: s.xs[k], sm: smoothed[i][k], raw: s.ys[k] });
      });
      cross.setAttribute("x1", sx(snapX));
      cross.setAttribute("x2", sx(snapX));
      cross.setAttribute("visibility", "visible");

      tooltip.innerHTML = "";
      const head = document.createElement("div");
      head.className = "tt-head";
      head.textContent = `Iterazione ${snapX}`;
      tooltip.appendChild(head);
      rows.sort((a, b) => b.sm - a.sm).forEach(r => {
        const row = document.createElement("div");
        row.className = "tt-row";
        const key = document.createElement("span");
        key.className = "line-key";
        key.style.background = runColor(r.i);
        const val = document.createElement("span");
        val.className = "tt-val";
        val.textContent = fmtValue(r.sm, cfg.pct);
        const name = document.createElement("span");
        name.textContent = DATA.runs[r.i].name;
        const raw = document.createElement("span");
        raw.className = "tt-raw";
        raw.textContent = smoothing > 0 ? `grezzo ${fmtValue(r.raw, cfg.pct)}` : "";
        if (r.it !== snapX) raw.textContent += ` (it ${r.it})`;
        row.append(key, val, name, raw);
        tooltip.appendChild(row);
      });
      tooltip.style.display = "block";
      const card = holder.parentElement;
      const cardBox = card.getBoundingClientRect();
      let left = ev.clientX - cardBox.left + 14;
      if (left + tooltip.offsetWidth > card.clientWidth - 4) left = ev.clientX - cardBox.left - tooltip.offsetWidth - 14;
      tooltip.style.left = `${Math.max(4, left)}px`;
      tooltip.style.top = `${holder.offsetTop + 8}px`;
    });
    hit.addEventListener("pointerleave", () => {
      cross.setAttribute("visibility", "hidden");
      hoverDots.forEach(c => c.setAttribute("visibility", "hidden"));
      tooltip.style.display = "none";
    });

    holder.appendChild(svg);
  }

  function renderCharts() {
    renderLegend();
    const containers = { eval: document.getElementById("charts-eval"), ppo: document.getElementById("charts-ppo") };
    CHARTS.forEach(cfg => {
      const card = document.createElement("div");
      card.className = "card chart-card";
      const name = document.createElement("div");
      name.className = "chart-name";
      name.textContent = cfg.title;
      const sub = document.createElement("div");
      sub.className = "chart-sub mono";
      sub.textContent = cfg.sub;
      const holder = document.createElement("div");
      const tooltip = document.createElement("div");
      tooltip.className = "tooltip";
      card.append(name, sub, holder, tooltip);
      containers[cfg.group].appendChild(card);
      chartStates.push({ cfg, holder, tooltip, series: collectSeries(cfg) });
    });
    chartStates.forEach(drawChart);

    const slider = document.getElementById("smooth-slider");
    slider.addEventListener("input", () => {
      smoothing = Number(slider.value);
      document.getElementById("smooth-value").textContent = smoothing.toFixed(2);
      chartStates.forEach(drawChart);
    });
    let pending = false;
    window.addEventListener("resize", () => {
      if (pending) return;
      pending = true;
      requestAnimationFrame(() => { pending = false; chartStates.forEach(drawChart); });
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

    // Disegna la mappa SVG (fiumi/lago, sentieri aperti, sentieri chiusi/riaperti, Torre e Traghetto)
    const svg = document.getElementById("board-svg");
    const W = 640, H = 580;
    const px = u => 35 + u * (W - 70);
    const py = v => 35 + v * (H - 70);
    const coords = game.clearing_coords;
    let parts = [];

    // Fiumi o connessioni del Lago (rivers)
    const rivers = game.rivers || [];
    if (game.map_name === "lake" && rivers.length) {
      const coastal = Array.from(new Set(rivers.flatMap(r => r)));
      const lx = coastal.reduce((acc, id) => acc + px(coords[id][0]), 0) / coastal.length;
      const ly = coastal.reduce((acc, id) => acc + py(coords[id][1]), 0) / coastal.length;
      parts.push(`<ellipse cx="${lx}" cy="${ly}" rx="74" ry="54" fill="rgba(56, 189, 248, 0.10)" stroke="rgba(56, 189, 248, 0.35)" stroke-width="1.5" stroke-dasharray="4,4"/>`);
      parts.push(`<text x="${lx}" y="${ly+4}" text-anchor="middle" fill="#38bdf8" font-size="11" font-weight="600" opacity="0.8">LAGO</text>`);
    }
    rivers.forEach(([a, b]) => {
      const x1 = px(coords[a][0]), y1 = py(coords[a][1]);
      const x2 = px(coords[b][0]), y2 = py(coords[b][1]);
      parts.push(`<line class="river-edge" x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="#38bdf8" stroke-width="5.5" stroke-opacity="0.38" stroke-linecap="round"/>`);
    });

    // Sentieri stampati aperti
    game.paths.forEach(([a, b]) => {
      const x1 = px(coords[a][0]), y1 = py(coords[a][1]);
      const x2 = px(coords[b][0]), y2 = py(coords[b][1]);
      parts.push(`<line class="open-path" x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="#445063" stroke-width="3.5" stroke-dasharray="6,4"/>`);
    });

    // Sentieri originariamente chiusi e poi riaperti (ricavati dal calo della colonna 52)
    (frame.opened_paths || []).forEach(([a, b]) => {
      const x1 = px(coords[a][0]), y1 = py(coords[a][1]);
      const x2 = px(coords[b][0]), y2 = py(coords[b][1]);
      parts.push(`<line class="opened-path" x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="#4ac26b" stroke-width="3.5" stroke-dasharray="6,4"/>`);
    });

    // Sentieri chiusi attivi (closed_paths)
    (frame.closed_paths || []).forEach(([a, b]) => {
      const x1 = px(coords[a][0]), y1 = py(coords[a][1]);
      const x2 = px(coords[b][0]), y2 = py(coords[b][1]);
      const mx = (x1 + x2) / 2, my = (y1 + y2) / 2;
      parts.push(`<line class="closed-path" x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="#d97706" stroke-width="3.5" stroke-dasharray="2,6"/>`);
      parts.push(`<circle cx="${mx}" cy="${my}" r="8" fill="#2a1c08" stroke="#d97706" stroke-width="1.5"/>`);
      parts.push(`<text x="${mx}" y="${my+3.5}" text-anchor="middle" fill="#fbbf24" font-size="10" font-weight="700">✖</text>`);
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

      // Torre (colonna 50) e Traghetto (colonna 51)
      if (c.tower) {
        parts.push(`<rect class="tower-marker" x="${cx-26}" y="${cy+25}" width="52" height="14" rx="3" fill="#7c3aed" stroke="#c4b5fd" stroke-width="1"/>`);
        parts.push(`<text x="${cx}" y="${cy+35}" text-anchor="middle" fill="#fff" font-size="9.5" font-weight="700">TORRE</text>`);
      }
      if (c.ferry) {
        parts.push(`<rect class="ferry-marker" x="${cx-30}" y="${cy+25}" width="60" height="14" rx="3" fill="#0284c7" stroke="#7dd3fc" stroke-width="1"/>`);
        parts.push(`<text x="${cx}" y="${cy+35}" text-anchor="middle" fill="#fff" font-size="9.5" font-weight="700">TRAGHETTO</text>`);
      }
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
