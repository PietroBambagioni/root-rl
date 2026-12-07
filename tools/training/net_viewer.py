"""Visualizzatore 3D interattivo dei neuroni, dei pesi e delle attivazioni della policy PPO (`rl.ppo.Policy`).

Legge un checkpoint (`latest.pt`, `best.pt`, `itNNNNN.pt`), ricava l'architettura dalle forme dei tensori e
genera un file HTML autonomo con three.js. Ogni neurone è una sfera, ogni peso una curva che fra due strati
si raccoglie in un fascio (bundling); i neuroni nascosti sono disposti in modo che quelli con profilo simile
stiano vicini (prime due componenti principali delle attivazioni, o dei pesi se non ci sono stati).

Con `--games N` rigioca N partite registrate in `<cartella del checkpoint>/games` (le ultime valutate) e salva
le attivazioni di ogni decisione del learner: nella vista "Attivazioni" un arco vale peso × attivazione del
neurone di partenza nello stato scelto. Le osservazioni dipendono dalla versione del motore: il motore
installato deve essere quello su cui è stato addestrato il checkpoint.

I pesi delle radure sono condivisi fra tutti i nodi (12 radure e 10 foreste): si disegna un nodo solo,
scelto nel pannello. Solo checkpoint della `Policy` attuale con una testa (niente `faction_heads`/`faction_nets`).
Serve la connessione a internet per caricare three.js dalla CDN.

Uso:
  uv run python -m tools.training.net_viewer checkpoints/long_rs_seed0/best.pt -o net.html
  uv run python -m tools.training.net_viewer checkpoints/long_rs_seed0/best.pt --games 2 -o net.html
"""
from __future__ import annotations

import argparse
import base64
import json
import math
from pathlib import Path
import re
from typing import Any

import numpy as np
import root_rs
import torch

from rl.env import DATA
from rl.ppo import FACTIONS, Policy, make_policy, model_state, new_game, tensors

GAP: float = 36.0  # distanza fra due strati lungo l'asse x
# canali di `Game.adjacency()` (engine/root-py/src/lib.rs), uno strato `near` per canale in `Policy`
ADJACENCY_CHANNELS: tuple[str, ...] = ("sentieri", "foreste")


def _b64(m: np.ndarray, dtype: str = "<f4") -> str:
    return base64.b64encode(np.ascontiguousarray(m, dtype=dtype).tobytes()).decode("ascii")


def grid_slots(profile: np.ndarray) -> list[int]:
    """Posto nella griglia dello strato (riga * colonne + colonna) per ogni neurone: la prima componente
    principale dei profili standardizzati sceglie la colonna, la seconda la riga, così neuroni simili
    finiscono vicini. Griglia come nel JS: `cols = ceil(sqrt(n))`."""
    n = profile.shape[0]
    cols = math.ceil(math.sqrt(n))
    x = profile - profile.mean(1, keepdims=True)
    x = x / np.maximum(x.std(1, keepdims=True), 1e-8)
    u, s, _ = np.linalg.svd(x, full_matrices=False)
    pc = np.zeros((n, 2))
    k = min(2, len(s))
    pc[:, :k] = u[:, :k] * s[:k]
    slots = np.empty(n, dtype=int)
    for col, members in enumerate(np.array_split(np.argsort(pc[:, 0], kind="stable"), cols)):
        for row, i in enumerate(members[np.argsort(pc[members, 1], kind="stable")]):
            slots[i] = row * cols + col
    return slots.tolist()


def layer_activations(model: Policy, clearings: torch.Tensor, global_: torch.Tensor,
                      adj: torch.Tensor) -> dict[str, torch.Tensor]:
    """Uscita di ogni strato, come in `Policy.forward` (rl/ppo.py): (B, radure, n) per gli strati di
    radura, (B, n) per gli altri. I logit sono quelli grezzi, prima della maschera."""
    n_ch = len(model.near[0])
    a_norm = adj[:, :n_ch].to(dtype=clearings.dtype)
    a_norm = a_norm / a_norm.sum(-1, keepdim=True).clamp(min=1)
    a = {"clearing_in": clearings, "glob_in": global_}
    h = a["h0"] = torch.relu(model.embed(clearings))
    for i, (own, near) in enumerate(zip(model.own, model.near)):
        h = a[f"h{i + 1}"] = torch.relu(own(h) + sum(lin(torch.bmm(a_norm[:, k], h)) for k, lin in enumerate(near)))
    a["mean"], a["max"] = h.mean(1), h.amax(1)
    a["glob"] = model.glob(global_)
    a["trunk1"] = torch.relu(model.trunk[0](torch.cat([a["mean"], a["max"], a["glob"]], -1)))
    z = a["trunk2"] = torch.relu(model.trunk[2](a["trunk1"]))
    # una sola testa: `build_viewer` rifiuta le reti con una testa per fazione
    a["logits"], a["value"] = model.logits[0](z), model.value[0](z)
    zc = z.unsqueeze(1).expand(-1, h.shape[1], -1)
    a["clearing_hidden"] = torch.relu(model.clearing_logit[0][0](torch.cat([h, zc], -1)))
    a["clearing_out"] = model.clearing_logit[0][2](a["clearing_hidden"])
    return a


def build_network(state: dict[str, torch.Tensor], action_names: list[str] | None = None,
                  activations: dict[str, np.ndarray] | None = None) -> dict[str, Any]:
    """Strati (neuroni) e gruppi di pesi; ogni matrice ha righe = neuroni di arrivo, colonne = di partenza.
    `activations` (strato -> (campioni, ..., n)) serve solo a ordinare i neuroni nella griglia."""
    w = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in state.items()}
    hidden, clearing_features = w["embed.weight"].shape
    rounds = sum(1 for k in w if k.startswith("own.") and k.endswith(".weight"))
    global_features = w["glob.0.weight"].shape[1]
    n_actions = w["logits.0.weight"].shape[0]
    if action_names is not None and len(action_names) != n_actions:
        action_names = None  # checkpoint di una versione diversa del motore: indici senza nome

    layers: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []

    def layer(id_: str, name: str, n: int, x: float, y: float, bias: np.ndarray | None = None,
              labels: list[str] | None = None) -> None:
        per_clearing = id_ in ("clearing_in", "clearing_hidden", "clearing_out") or re.fullmatch(r"h\d+", id_)
        layers.append({"id": id_, "name": name, "n": int(n), "x": x, "y": y, "per_clearing": bool(per_clearing),
                       "bias": None if bias is None else bias.tolist(), "labels": labels})

    def edge(name: str, src: str, dst: str, m: np.ndarray, fixed: bool = False) -> None:
        edges.append({"name": name, "src": src, "dst": dst, "m": m, "fixed": fixed})

    layer("clearing_in", "Ingresso radura (feature)", clearing_features, 0.0, 0.0)
    layer("h0", "Embedding radura", hidden, GAP, 0.0, w["embed.bias"])
    edge("embed", "clearing_in", "h0", w["embed.weight"])
    for i in range(rounds):
        layer(f"h{i + 1}", f"GNN round {i + 1}", hidden, GAP * (i + 2), 0.0, w[f"own.{i}.bias"])
        edge(f"own.{i} (radura stessa)", f"h{i}", f"h{i + 1}", w[f"own.{i}.weight"])
        for c, kind in enumerate(ADJACENCY_CHANNELS):
            edge(f"near.{i}.{c} (media dei vicini, {kind})", f"h{i}", f"h{i + 1}", w[f"near.{i}.{c}.weight"])
    h, x = f"h{rounds}", GAP * (rounds + 2)

    # pooling sulle radure: connessioni fisse, non pesi addestrati
    eye = np.eye(hidden, dtype=np.float32)
    layer("mean", "Media sulle radure", hidden, x, 10.0)
    layer("max", "Massimo sulle radure", hidden, x, -10.0)
    edge("pooling media (fisso)", h, "mean", eye, fixed=True)
    edge("pooling massimo (fisso)", h, "max", eye, fixed=True)

    layer("glob_in", "Ingresso globale (feature)", global_features, x - GAP, -55.0)
    layer("glob", "Globale", 2 * hidden, x, -55.0, w["glob.0.bias"])
    edge("glob.0", "glob_in", "glob", w["glob.0.weight"])

    # trunk.0 legge cat([media, massimo, globale]) (rl/ppo.py, Policy.forward)
    t0 = w["trunk.0.weight"]
    layer("trunk1", "Tronco 1", 2 * hidden, x + GAP, -20.0, w["trunk.0.bias"])
    edge("trunk.0 (da media)", "mean", "trunk1", t0[:, :hidden])
    edge("trunk.0 (da massimo)", "max", "trunk1", t0[:, hidden:2 * hidden])
    edge("trunk.0 (da globale)", "glob", "trunk1", t0[:, 2 * hidden:])
    layer("trunk2", "Tronco 2", 2 * hidden, x + 2 * GAP, -20.0, w["trunk.2.bias"])
    edge("trunk.2", "trunk1", "trunk2", w["trunk.2.weight"])

    layer("logits", "Logit delle azioni", n_actions, x + 3 * GAP, -20.0, w["logits.0.bias"], action_names)
    edge("logits.0", "trunk2", "logits", w["logits.0.weight"])
    layer("value", "Valore", 1, x + 3 * GAP, -45.0, w["value.0.bias"], ["V(s)"])
    edge("value.0", "trunk2", "value", w["value.0.weight"])

    # testa delle radure: cat([h della radura, z del tronco]) -> MLP -> un logit per radura
    c0 = w["clearing_logit.0.0.weight"]
    layer("clearing_hidden", "Testa radure (nascosto)", hidden, x + 3 * GAP, 32.0, w["clearing_logit.0.0.bias"])
    edge("clearing_logit.0.0 (da radura)", h, "clearing_hidden", c0[:, :hidden])
    edge("clearing_logit.0.0 (da tronco)", "trunk2", "clearing_hidden", c0[:, hidden:])
    layer("clearing_out", "Logit della radura", 1, x + 4 * GAP, 32.0, w["clearing_logit.0.2.bias"],
          ["logit di una radura (stessi pesi per tutte le radure)"])
    edge("clearing_logit.0.2", "clearing_hidden", "clearing_out", w["clearing_logit.0.2.weight"])

    # solo gli strati nascosti si riordinano: ingressi e uscite tengono l'ordine delle feature e delle azioni
    for L in layers:
        L["slot"] = list(range(L["n"]))
    by_id = {L["id"]: L for L in layers}
    for id_ in [f"h{i}" for i in range(rounds + 1)] + ["glob", "trunk1", "trunk2", "clearing_hidden"]:
        if activations is not None:
            profile = activations[id_].reshape(-1, by_id[id_]["n"]).T
        else:
            profile = np.concatenate([e["m"] for e in edges if e["dst"] == id_ and not e["fixed"]]
                                     + [e["m"].T for e in edges if e["src"] == id_ and not e["fixed"]], 1)
        by_id[id_]["slot"] = grid_slots(profile)
    by_id["mean"]["slot"] = by_id["max"]["slot"] = by_id[h]["slot"]  # copie di h: archi di pooling paralleli

    for e in edges:
        m = e.pop("m")
        e |= {"rows": int(m.shape[0]), "cols": int(m.shape[1]), "w": _b64(m)}
    return {"layers": layers, "edges": edges}


def recorded_games(games_dir: Path, n: int) -> list[tuple[str, dict[str, Any]]]:
    """Le prime `n` partite dell'ultima valutazione registrata (`itNNNNN_K.json`)."""
    files = [(int(m[1]), int(m[2]), p) for p in games_dir.glob("it*_*.json")
             if (m := re.fullmatch(r"it(\d+)_(\d+)\.json", p.name))]
    if not files:
        return []
    last = max(f[0] for f in files)
    chosen = sorted((k, p) for it, k, p in files if it == last)[:n]
    return [(p.stem, json.loads(p.read_text())) for _, p in chosen]


def collect_states(model: Policy, games: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    """Rigioca le partite e calcola le attivazioni a ogni decisione del learner."""
    cards_json = (DATA / "cards" / "base.json").read_text()
    infos: list[dict[str, Any]] = []
    obs: list[Any] = []
    masks: list[np.ndarray] = []
    adjs: list[np.ndarray] = []
    legal: list[dict[int, str]] = []
    for gi, rec in enumerate(games):
        factions = list(rec["factions"])  # in ordine di turno, come le scrive `evaluate` in rl/ppo.py
        # i record senza la regola dei punti Simpatia sono di prima di T4.10: Law 8.4.2.III
        g = new_game((DATA / "maps" / f"{rec['map_name']}.json").read_text(), cards_json, int(rec["seed"]),
                     bool(rec.get("random_suits", False)), [FACTIONS.index(f) for f in factions],
                     bool(rec.get("digital_sympathy_vp", False)))
        for k, s in enumerate(rec["steps"]):
            if s.get("learner"):
                legal.append(dict(g.describe_legal()))
                obs.append(g.observe(g.decider))
                masks.append(g.action_mask())
                adjs.append(g.adjacency())
                infos.append({"game": gi, "step": k, "faction": factions[g.decider],
                              "pending": g.describe_pending(), "action": int(s["action"]),
                              "vp": [g.vp(p) for p in range(g.num_players)]})
            g.step(int(s["action"]))
            g.resolve_chances()
    with torch.no_grad():
        clearings, global_, mask, adj = tensors(obs, masks, adjs)
        acts = layer_activations(model, clearings, global_, adj)
        logits, value = model(clearings, global_, mask, adj)
        probs = torch.softmax(logits, -1)
    for i, info in enumerate(infos):
        top = probs[i].topk(min(5, len(legal[i])))
        info["action_text"] = legal[i].get(info["action"], f"azione {info['action']}")
        info["top"] = [[legal[i].get(int(j), f"azione {int(j)}"), round(float(p), 4)] for p, j in zip(*top)]
        info["value"] = round(float(value[i]), 4)
        info["legal"] = sorted(legal[i])
    return infos, {k: v.numpy() for k, v in acts.items()}


def check_supported_policy(sd: dict[str, torch.Tensor]) -> None:
    """Accetta solo la `Policy` attuale di rl/ppo.py con una testa (`faction_heads` e `faction_nets` spenti)."""
    if any(k.startswith("nets.") for k in sd) or "value.1.weight" in sd:
        raise SystemExit("il checkpoint ha una testa o una rete per fazione: il visualizzatore ne disegna una sola")
    n_near = sum(1 for k in sd if k.startswith("near.0.") and k.endswith(".weight"))
    if "logits.0.weight" not in sd or n_near != len(ADJACENCY_CHANNELS):
        raise SystemExit("checkpoint di una versione precedente di `Policy` (rl/ppo.py): non supportato")


def build_viewer(ckpt_path: Path, out_path: Path, n_games: int = 0) -> None:
    ckpt = torch.load(ckpt_path, weights_only=True)
    sd = ckpt["model"]
    check_supported_policy(sd)
    game = new_game((DATA / "maps" / "fall.json").read_text(), (DATA / "cards" / "base.json").read_text(), 0)
    names = getattr(game, "action_names", None)  # assente nei motori più vecchi di T3.6
    games = recorded_games(ckpt_path.parent / "games", n_games) if n_games > 0 else []

    states, acts = None, None
    if games:
        engine = (root_rs.Game.CLEARING_FEATURES, game.global_features, game.action_space_size)
        trained = (sd["embed.weight"].shape[1], sd["glob.0.weight"].shape[1], sd["logits.0.weight"].shape[0])
        if engine != trained:
            raise SystemExit(f"il motore installato osserva {engine} (feature radura, globali, azioni), il "
                             f"checkpoint vuole {trained}: usa il motore del commit su cui è stato addestrato")
        model = make_policy(game, sd["embed.weight"].shape[0])
        model.load_state_dict(model_state(ckpt))
        model.eval()
        infos, acts = collect_states(model, [rec for _, rec in games])
        states = {"games": [name for name, _ in games], "list": infos,
                  "clearings": root_rs.Game.MAX_NODES, "real_clearings": root_rs.Game.MAX_CLEARINGS,
                  "clearing_actions": root_rs.Game.CLEARING_ACTIONS}

    payload = build_network(sd, None if names is None else list(names), acts)
    if states is not None and acts is not None:
        flat = [acts[L["id"]].reshape(len(states["list"]), -1) for L in payload["layers"]]
        states["acts"] = _b64(np.concatenate(flat, 1), "<f2")
    payload |= {"checkpoint": str(ckpt_path), "iteration": ckpt.get("iteration"), "states": states}
    data = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
    out_path.write_text(_HTML.replace("__NET_DATA__", data), encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Genera un HTML 3D con neuroni, pesi e attivazioni della policy")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("-o", "--output", type=Path, default=Path("net.html"))
    parser.add_argument("--games", type=int, default=0,
                        help="partite registrate da rigiocare per le attivazioni (0 = solo pesi)")
    args = parser.parse_args(argv)
    build_viewer(args.checkpoint, args.output, args.games)
    print(f"scritto {args.output}")


_HTML = r"""<!doctype html>
<html lang="it">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Rete della policy</title>
<style>
  :root { --bg: #04060b; --panel: rgba(12, 15, 23, .88); --line: #232a3a; --text: #dfe3ec; --muted: #8890a4;
    --pos: #ffa040; --neg: #3fa8ff; --accent: #ffcf7a; }
  html, body { margin: 0; height: 100%; overflow: hidden; background: var(--bg); color: var(--text);
    font: 13px/1.45 "Inter", system-ui, -apple-system, sans-serif; }
  canvas { display: block; }
  #panel { position: fixed; z-index: 2; top: 14px; left: 14px; width: 310px; max-height: calc(100% - 28px); overflow: auto;
    background: var(--panel); backdrop-filter: blur(10px); border: 1px solid var(--line); border-radius: 12px;
    padding: 14px 16px; box-shadow: 0 10px 40px rgba(0, 0, 0, .5); }
  h1 { font-size: 15px; margin: 0 0 2px; letter-spacing: .02em; }
  h2 { font-size: 11px; text-transform: uppercase; letter-spacing: .1em; color: var(--muted); margin: 14px 0 6px;
    font-weight: 600; }
  .muted { color: var(--muted); font-size: 12px; }
  label { display: flex; gap: 6px; align-items: center; cursor: pointer; }
  .row { display: flex; gap: 6px; align-items: center; justify-content: space-between; }
  input[type=range] { width: 100%; accent-color: var(--accent); }
  select, button { background: #161b27; color: var(--text); border: 1px solid var(--line); border-radius: 6px;
    padding: 3px 8px; font: inherit; }
  button { cursor: pointer; min-width: 30px; }
  button:hover, select:hover { border-color: #3a4560; }
  .seg { display: flex; border: 1px solid var(--line); border-radius: 7px; overflow: hidden; }
  .seg button { flex: 1; border: 0; border-radius: 0; background: transparent; padding: 5px 0; }
  .seg button.on { background: #222a3c; color: var(--accent); }
  .seg button:disabled { color: #4a5164; cursor: default; }
  #state { background: #0d1119; border: 1px solid var(--line); border-radius: 8px; padding: 8px 10px; margin-top: 6px; }
  #state .act { color: var(--accent); }
  .bar { position: relative; height: 16px; margin: 2px 0; font-size: 11px; line-height: 16px; padding-left: 4px;
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .bar i { position: absolute; left: 0; top: 0; bottom: 0; background: rgba(255, 160, 64, .22); border-radius: 3px;
    z-index: -1; }
  .bar span { position: relative; }
  #groups label { font-size: 12px; padding: 1px 0; }
  details summary { cursor: pointer; color: var(--muted); font-size: 12px; margin-top: 12px; }
  .legend { display: flex; gap: 14px; font-size: 12px; margin-top: 4px; }
  .sw { display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 5px; }
  #tip { position: fixed; z-index: 3; pointer-events: none; display: none; max-width: 360px; background: var(--panel);
    backdrop-filter: blur(8px); border: 1px solid #39425a; border-radius: 8px; padding: 8px 11px; font-size: 12px;
    white-space: pre-wrap; font-variant-numeric: tabular-nums; }
  .lbl { position: fixed; pointer-events: none; font-size: 11px; color: #9aa3b8; transform: translate(-50%, -100%);
    white-space: nowrap; letter-spacing: .03em; text-shadow: 0 0 4px #000; }
  @media (max-width: 600px) { #panel { width: auto; right: 14px; max-height: 45%; } }
</style>
<script type="importmap">
{ "imports": {
  "three": "https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js",
  "three/addons/": "https://cdn.jsdelivr.net/npm/three@0.160.0/examples/jsm/" } }
</script>
</head>
<body>
<div id="panel">
  <h1>Rete della policy</h1>
  <div class="muted" id="meta"></div>

  <h2>Vista</h2>
  <div class="seg"><button id="mode-w" class="on">Pesi</button><button id="mode-a">Attivazioni</button></div>
  <div class="muted" id="mode-help" style="margin-top:4px"></div>

  <div id="state-box">
    <h2>Stato di gioco</h2>
    <div class="row"><select id="game"></select>
      <span><button id="prev">◀</button> <button id="play">▶︎</button> <button id="next">▶</button></span></div>
    <input id="step" type="range" min="0" max="0" value="0">
    <div class="row"><span class="muted">Nodo mostrato</span><select id="clearing"></select></div>
    <div id="state"></div>
  </div>

  <h2>Archi</h2>
  <label for="frac" class="row"><span>Più forti mostrati</span><b id="fracv"></b></label>
  <input id="frac" type="range" min="0" max="100" value="40">
  <label for="beta" class="row"><span>Raggruppamento in fasci</span><b id="betav"></b></label>
  <input id="beta" type="range" min="0" max="95" value="65">
  <label for="gain" class="row"><span>Luminosità</span><b id="gainv"></b></label>
  <input id="gain" type="range" min="10" max="300" value="100">
  <div class="muted" id="count"></div>
  <div class="row" style="margin-top:6px"><label><input type="checkbox" id="bloom" checked>Bagliore</label>
    <label><input type="checkbox" id="pulse" checked>Onda del segnale</label></div>
  <div class="legend"><span><span class="sw" style="background:var(--pos)"></span>positivo</span>
    <span><span class="sw" style="background:var(--neg)"></span>negativo</span>
    <span><span class="sw" style="background:#777"></span>fisso</span></div>

  <details><summary>Matrici di pesi</summary><div id="groups"></div></details>
  <p class="muted">Trascina per ruotare, rotella per lo zoom, tasto destro per spostare. Passa su un neurone per
    vederne gli archi; clic per bloccarlo, clic nel vuoto per sbloccarlo.</p>
</div>
<div id="tip"></div>
<script type="application/json" id="net-data">__NET_DATA__</script>
<script type="module">
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';

const D = JSON.parse(document.getElementById('net-data').textContent);
const S = D.states;
const $ = id => document.getElementById(id);
const POS = [1.0, 0.58, 0.2], NEG = [0.22, 0.62, 1.0], FIXED = [0.45, 0.45, 0.5], DIM = [0.13, 0.15, 0.21];
const SP = 1.3, SEG = 14;  // passo della griglia, segmenti per curva

function bytes(b64) { const b = atob(b64), u = new Uint8Array(b.length); for (let i = 0; i < b.length; i++) u[i] = b.charCodeAt(i); return u; }
function half(u8) {
  const h = new Uint16Array(u8.buffer), out = new Float32Array(h.length);
  for (let i = 0; i < h.length; i++) {
    const s = h[i] & 0x8000 ? -1 : 1, e = (h[i] >> 10) & 31, f = h[i] & 1023;
    out[i] = e === 0 ? s * 2 ** -14 * f / 1024 : e === 31 ? (f ? NaN : s * Infinity) : s * 2 ** (e - 15) * (1 + f / 1024);
  }
  return out;
}

// --- neuroni
const byId = {};
let total = 0, stride = 0;
D.layers.forEach((L, li) => {
  byId[L.id] = L; L.li = li; L.start = total; total += L.n;
  L.cols = Math.ceil(Math.sqrt(L.n)); L.rows = Math.ceil(L.n / L.cols);
  L.off = stride; if (S) stride += L.per_clearing ? S.clearings * L.n : L.n;
});
const maxX = Math.max(...D.layers.map(L => L.x));
const npos = new Float32Array(total * 3), owner = new Int32Array(total);
D.layers.forEach(L => {
  for (let i = 0; i < L.n; i++) {
    const s = L.slot[i], r = Math.floor(s / L.cols), c = s % L.cols, k = L.start + i;
    npos.set([L.x, L.y + ((L.rows - 1) / 2 - r) * SP, (c - (L.cols - 1) / 2) * SP], 3 * k);
    owner[k] = L.li;
  }
});
const P = k => [npos[3 * k], npos[3 * k + 1], npos[3 * k + 2]];

// --- pesi
let nParams = D.layers.reduce((s, L) => s + (L.bias ? L.bias.length : 0), 0);
D.edges.forEach(E => {
  E.w = new Float32Array(bytes(E.w).buffer); E.src = byId[E.src]; E.dst = byId[E.dst]; E.on = true;
  if (E.fixed) E.order = new Uint32Array(E.w.length).map((_, i) => i).filter(i => E.w[i] !== 0);
  else { E.order = new Uint32Array(E.w.length).map((_, i) => i).sort((a, b) => Math.abs(E.w[b]) - Math.abs(E.w[a])); nParams += E.w.length; }
  E.waist = [(E.src.x + E.dst.x) / 2, (E.src.y + E.dst.y) / 2, 0];
});
$('meta').textContent = `${D.checkpoint} · iterazione ${D.iteration ?? '?'} · ${nParams.toLocaleString('it-IT')} parametri`;

// --- stati e attivazioni
const acts = S ? half(bytes(S.acts)) : null;
let mode = 'w', cur = 0, clearing = 0;
function layerActs(L) {  // attivazioni dello strato nello stato e nella radura correnti
  const base = cur * stride + L.off + (L.per_clearing ? clearing * L.n : 0);
  return acts.subarray(base, base + L.n);
}
function edgeValues(E) {  // valore mostrato per ogni peso: il peso, o peso × attivazione di partenza
  if (mode === 'w') return E.w;
  const a = layerActs(E.src), v = new Float32Array(E.w.length);
  for (let r = 0; r < E.rows; r++) for (let c = 0; c < E.cols; c++) v[r * E.cols + c] = E.w[r * E.cols + c] * a[c];
  return v;
}

// --- scena
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2)); renderer.setSize(innerWidth, innerHeight);
document.body.appendChild(renderer.domElement);
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x04060b);
const camera = new THREE.PerspectiveCamera(45, innerWidth / innerHeight, 0.5, 6000);
camera.position.set(-30, 75, 250);
const controls = new OrbitControls(camera, renderer.domElement);
controls.target.set(maxX * 0.33, -10, 0); controls.enableDamping = true; controls.dampingFactor = 0.08;
const composer = new EffectComposer(renderer);
composer.addPass(new RenderPass(scene, camera));
const bloom = new UnrealBloomPass(new THREE.Vector2(innerWidth, innerHeight), 0.5, 0.35, 0.55);
composer.addPass(bloom);

const uniforms = { uTime: { value: 0 }, uPulse: { value: 1 }, uMaxX: { value: maxX }, uBeta: { value: 0.65 },
  uScale: { value: 1 } };
const PULSE = `
  float pulse(float x) { float ph = fract(uTime * 0.22) * 1.3 - 0.15; return uPulse * exp(-pow((x / uMaxX - ph) * 9.0, 2.0)); }`;

// lastre traslucide dietro gli strati
D.layers.forEach(L => {
  const w = L.cols * SP + 1.6, h = L.rows * SP + 1.6;
  const plate = new THREE.Mesh(new THREE.PlaneGeometry(w, h), new THREE.MeshBasicMaterial({ color: 0x1b2436,
    transparent: true, opacity: 0.22, side: THREE.DoubleSide, depthWrite: false }));
  plate.rotation.y = Math.PI / 2; plate.position.set(L.x - 0.05, L.y, 0); scene.add(plate);
  const frame = new THREE.LineSegments(new THREE.EdgesGeometry(plate.geometry),
    new THREE.LineBasicMaterial({ color: 0x34405a, transparent: true, opacity: 0.6 }));
  frame.rotation.y = Math.PI / 2; frame.position.copy(plate.position); scene.add(frame);
});

// neuroni: sprite con ombreggiatura sferica
const ncol = new Float32Array(total * 3), nsize = new Float32Array(total);
const ngeo = new THREE.BufferGeometry();
ngeo.setAttribute('position', new THREE.BufferAttribute(npos, 3));
ngeo.setAttribute('color', new THREE.BufferAttribute(ncol, 3));
ngeo.setAttribute('size', new THREE.BufferAttribute(nsize, 1));
const points = new THREE.Points(ngeo, new THREE.ShaderMaterial({ uniforms, vertexShader: `
  uniform float uTime, uPulse, uMaxX, uScale; attribute vec3 color; attribute float size;
  varying vec3 vColor; varying float vBoost; ${PULSE}
  void main() { vec4 mv = modelViewMatrix * vec4(position, 1.0); gl_Position = projectionMatrix * mv;
    vBoost = pulse(position.x); vColor = color; gl_PointSize = size * uScale * (1.0 + 0.35 * vBoost) / -mv.z; }`,
  fragmentShader: `
  varying vec3 vColor; varying float vBoost;
  void main() { vec2 p = gl_PointCoord * 2.0 - 1.0; p.y = -p.y; float r2 = dot(p, p); if (r2 > 1.0) discard;
    vec3 n = vec3(p, sqrt(1.0 - r2)), l = normalize(vec3(-0.45, 0.55, 0.75));
    float diff = max(dot(n, l), 0.0), spec = pow(max(reflect(-l, n).z, 0.0), 28.0), rim = pow(1.0 - n.z, 2.5);
    vec3 c = vColor * (0.22 + 0.9 * diff) + 0.45 * spec + vColor * rim * 0.5;
    gl_FragColor = vec4(c * (1.0 + 1.2 * vBoost), 1.0); }` }));
scene.add(points);

// archi: curve di Bézier cubiche calcolate nel vertex shader, un'istanza per peso
const base = new Float32Array(SEG * 2 * 3);
for (let s = 0; s < SEG; s++) { base[6 * s] = s / SEG; base[6 * s + 3] = (s + 1) / SEG; }
function edgeMaterial(additive) {
  return new THREE.ShaderMaterial({ uniforms: { ...uniforms, uGain: { value: 1 } }, transparent: true,
    depthWrite: false, blending: additive ? THREE.AdditiveBlending : THREE.NormalBlending, vertexShader: `
    uniform float uTime, uPulse, uMaxX, uBeta, uGain; attribute vec3 aA, aB, aM; attribute vec4 aC;
    varying vec3 vC; ${PULSE}
    void main() { float t = position.x, u = 1.0 - t;
      vec3 p1 = vec3(mix(aA.x, aB.x, 0.33), mix(aA.yz, aM.yz, uBeta)), p2 = vec3(mix(aA.x, aB.x, 0.67), mix(aB.yz, aM.yz, uBeta));
      vec3 p = u * u * u * aA + 3.0 * u * u * t * p1 + 3.0 * u * t * t * p2 + t * t * t * aB;
      gl_Position = projectionMatrix * modelViewMatrix * vec4(p, 1.0);
      vC = aC.rgb * uGain * (0.02 + 0.98 * aC.a * aC.a) * (1.0 + 2.5 * pulse(p.x) * aC.a); }`,
    fragmentShader: `varying vec3 vC; void main() { gl_FragColor = vec4(vC, 1.0); }` });
}
function edgeObject(material) {
  const o = new THREE.LineSegments(new THREE.InstancedBufferGeometry(), material);
  o.frustumCulled = false; scene.add(o); return o;
}
const edgeLines = edgeObject(edgeMaterial(true)), hiLines = edgeObject(edgeMaterial(true));
hiLines.material.uniforms.uGain.value = 1.2;

function segments(list) {  // list di [E, indice del peso, valore, massimo del gruppo]
  const n = list.length, A = new Float32Array(3 * n), B = new Float32Array(3 * n), M = new Float32Array(3 * n), C = new Float32Array(4 * n);
  list.forEach(([E, idx, v, max], j) => {
    const r = Math.floor(idx / E.cols), c = idx % E.cols;
    A.set(P(E.src.start + c), 3 * j); B.set(P(E.dst.start + r), 3 * j); M.set(E.waist, 3 * j);
    C.set([...(E.fixed && mode === 'w' ? FIXED : v >= 0 ? POS : NEG), Math.min(1, Math.abs(v) / max)], 4 * j);
  });
  const g = new THREE.InstancedBufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(base, 3));
  g.setAttribute('aA', new THREE.InstancedBufferAttribute(A, 3)); g.setAttribute('aB', new THREE.InstancedBufferAttribute(B, 3));
  g.setAttribute('aM', new THREE.InstancedBufferAttribute(M, 3)); g.setAttribute('aC', new THREE.InstancedBufferAttribute(C, 4));
  g.instanceCount = n; return g;
}
function setGeometry(o, g) { o.geometry.dispose(); o.geometry = g; }

// --- selezione degli archi più forti, per gruppo (scala logaritmica 0,1% – 100%)
const frac = () => 10 ** (-3 + 3 * $('frac').value / 100);
function absMax(v) { let m = 1e-9; for (let i = 0; i < v.length; i++) m = Math.max(m, Math.abs(v[i])); return m; }
function rebuild() {
  const list = [], f = frac();
  D.edges.forEach(E => {
    if (!E.on) return;
    const v = edgeValues(E), max = absMax(v);
    const k = E.fixed ? E.order.length : Math.max(1, Math.round(f * E.w.length));
    let idx = E.order;
    if (mode === 'a' && !E.fixed) {  // ordine per |peso × attivazione| nello stato corrente
      const a = v.map(Math.abs), thr = a.slice().sort()[a.length - k];
      idx = []; for (let i = 0; i < a.length && idx.length < k; i++) if (a[i] >= thr && a[i] > 0) idx.push(i);
    }
    for (let i = 0; i < Math.min(k, idx.length); i++) list.push([E, idx[i], v[idx[i]], max]);
  });
  setGeometry(edgeLines, segments(list));
  density = Math.min(1, 600 / Math.max(1, list.length)) ** 0.5;
  $('fracv').textContent = (100 * f).toLocaleString('it-IT', { maximumSignificantDigits: 2 }) + '%';
  $('count').textContent = `${list.length.toLocaleString('it-IT')} archi disegnati`;
  paintNeurons(); showGain();
  if (selected !== null) highlight(selected);
}

function paintNeurons() {
  D.layers.forEach(L => {
    const a = mode === 'a' ? layerActs(L) : null, vals = a ?? L.bias;
    const max = vals ? absMax(vals) : 1;
    const illegal = mode === 'a' && L.id === 'logits' ? legalSet() : null;
    for (let i = 0; i < L.n; i++) {
      const k = L.start + i, t = vals ? Math.min(1, Math.abs(vals[i]) / max) : 0, s = vals && vals[i] < 0 ? NEG : POS;
      let c = DIM.map((d, j) => d + (s[j] - d) * t), size = 0.75 + (mode === 'a' ? 1.1 * t : 0.35 * t);
      if (illegal && !illegal.has(i)) { c = DIM; size = 0.5; }
      ncol.set(c, 3 * k); nsize[k] = size;
    }
  });
  ngeo.attributes.color.needsUpdate = true; ngeo.attributes.size.needsUpdate = true;
}
function legalSet() { return new Set(S.list[cur].legal); }

// --- pannello: vista e stati
const modeHelp = { w: 'Archi = pesi, sfere = bias. Neuroni nascosti raggruppati per somiglianza.',
  a: 'Archi = peso × attivazione del neurone di partenza, sfere = attivazione nello stato scelto.' };
function setMode(m) {
  mode = m; $('mode-w').classList.toggle('on', m === 'w'); $('mode-a').classList.toggle('on', m === 'a');
  $('mode-help').textContent = modeHelp[m]; rebuild();
}
$('mode-w').onclick = () => setMode('w'); $('mode-a').onclick = () => setMode('a');
if (!S) { $('mode-a').disabled = true; $('state-box').style.display = 'none';
  modeHelp.w += ' Per le attivazioni genera il file con --games N.'; }

let gameStates = [];
function chooseGame(g) {
  gameStates = S.list.map((s, i) => [s, i]).filter(([s]) => s.game === g).map(([, i]) => i);
  $('step').max = gameStates.length - 1; $('step').value = 0; setState(gameStates[0]);
}
function setState(i) {
  cur = i; const s = S.list[i], ca = S.clearing_actions;
  if (s.action >= ca && s.action < ca + S.clearings) clearing = s.action - ca;
  $('clearing').value = clearing;
  const pos = gameStates.indexOf(i) + 1;
  $('state').innerHTML = `<div class="row"><b>${s.faction}</b><span class="muted">decisione ${pos}/${gameStates.length} · passo ${s.step}</span></div>
    <div class="muted">VP ${s.vp.join(' – ')} · V(s) ${s.value.toFixed(3)}</div>
    <div style="margin:4px 0">${esc(s.pending)}</div>
    <div>Scelta: <span class="act">${esc(s.action_text)}</span></div>
    ${s.top.map(([t, p]) => `<div class="bar"><i style="width:${(100 * p).toFixed(1)}%"></i><span>${(100 * p).toFixed(1)}% ${esc(t)}</span></div>`).join('')}`;
  t0 = performance.now() / 1000;
  if (mode === 'a') rebuild();
}
const esc = t => String(t).replace(/[&<>]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;' })[c]);
// righe dell'osservazione: prima le radure, poi le foreste (encoding.rs)
const nodeName = c => c < S.real_clearings ? `radura ${c}` : `foresta ${c - S.real_clearings}`;
let t0 = 0, timer = null;
if (S) {
  S.games.forEach((name, g) => $('game').add(new Option(name, g)));
  for (let c = 0; c < S.clearings; c++) $('clearing').add(new Option(nodeName(c), c));
  $('game').onchange = () => chooseGame(+$('game').value);
  $('step').oninput = () => setState(gameStates[+$('step').value]);
  const move = d => { const j = Math.max(0, Math.min(gameStates.length - 1, +$('step').value + d)); $('step').value = j; setState(gameStates[j]); };
  $('prev').onclick = () => move(-1); $('next').onclick = () => move(1);
  $('play').onclick = () => {
    if (timer) { clearInterval(timer); timer = null; $('play').textContent = '▶︎'; return; }
    $('play').textContent = '❚❚'; timer = setInterval(() => move(1), 1400);
  };
  $('clearing').onchange = () => { clearing = +$('clearing').value; if (mode === 'a') rebuild(); };
  chooseGame(0);
}

// --- controlli degli archi
$('frac').oninput = rebuild;
const showBeta = () => { uniforms.uBeta.value = $('beta').value / 100; $('betav').textContent = $('beta').value + '%'; };
let density = 1;
const showGain = () => { edgeLines.material.uniforms.uGain.value = 0.45 * density * $('gain').value / 100 * (selected === null ? 1 : 0.15);
  $('gainv').textContent = ($('gain').value / 100).toFixed(1) + '×'; };
$('beta').oninput = showBeta; $('gain').oninput = showGain;
$('bloom').onchange = () => { bloom.enabled = $('bloom').checked; };
$('pulse').onchange = () => { uniforms.uPulse.value = $('pulse').checked ? 1 : 0; };
D.edges.forEach(E => {
  const l = document.createElement('label'), cb = document.createElement('input');
  cb.type = 'checkbox'; cb.checked = true; cb.onchange = () => { E.on = cb.checked; rebuild(); };
  l.append(cb, `${E.name}  (${E.dst.n}×${E.src.n})`); $('groups').append(l);
});

// --- evidenziazione di un neurone: tutti i suoi archi in ingresso e in uscita
let selected = null, locked = false;
const tip = $('tip');
const name = (L, i) => `${L.name} #${i}${L.labels ? ' — ' + L.labels[i] : ''}`;
function highlight(k) {
  const L = D.layers[owner[k]], i = k - L.start, list = [], ins = [], outs = [];
  D.edges.forEach(E => {
    if (!E.on || (E.dst !== L && E.src !== L)) return;
    const v = edgeValues(E);
    if (E.dst === L) for (let c = 0; c < E.cols; c++) { const j = i * E.cols + c; if (E.w[j]) { list.push([E, j, v[j], 0]); ins.push([E, j, v[j]]); } }
    if (E.src === L) for (let r = 0; r < E.rows; r++) { const j = r * E.cols + i; if (E.w[j]) { list.push([E, j, v[j], 0]); outs.push([E, j, v[j]]); } }
  });
  // intensità relativa al neurone scelto, non a tutta la matrice
  const max = list.reduce((m, e) => Math.max(m, Math.abs(e[2])), 1e-9); list.forEach(e => { e[3] = max; });
  selected = k; setGeometry(hiLines, segments(list)); showGain();
  const top = (arr, fn) => arr.filter(([E]) => !E.fixed).sort((a, b) => Math.abs(b[2]) - Math.abs(a[2])).slice(0, 5)
    .map(([E, j, v]) => `  ${v >= 0 ? '+' : ''}${v.toFixed(3)}  ${fn(E, j)}`).join('\n');
  const inTop = top(ins, (E, j) => name(E.src, j % E.cols)), outTop = top(outs, (E, j) => name(E.dst, Math.floor(j / E.cols)));
  const what = mode === 'a' ? 'peso × attivazione' : 'peso';
  tip.textContent = name(L, i) + (L.bias ? `\nbias ${L.bias[i].toFixed(3)}` : '') +
    (mode === 'a' ? `\nattivazione ${layerActs(L)[i].toFixed(3)}${L.per_clearing ? ` (${nodeName(clearing)})` : ''}` : '') +
    `\n${ins.length} archi in ingresso, ${outs.length} in uscita` +
    (inTop ? `\nIngressi più forti (${what}):\n` + inTop : '') +
    (outTop ? `\nUscite più forti (${what}):\n` + outTop : '');
}
function clearHighlight() {
  selected = null; setGeometry(hiLines, new THREE.InstancedBufferGeometry()); showGain(); tip.style.display = 'none';
}
const ray = new THREE.Raycaster(), mouse = new THREE.Vector2();
function pick(ev) {
  mouse.set(ev.clientX / innerWidth * 2 - 1, -ev.clientY / innerHeight * 2 + 1);
  ray.params.Points.threshold = 0.6; ray.setFromCamera(mouse, camera);
  const hit = ray.intersectObject(points)[0]; return hit ? hit.index : null;
}
function placeTip(ev) {
  tip.style.display = 'block';
  tip.style.left = Math.min(ev.clientX + 16, innerWidth - 370) + 'px';
  tip.style.top = Math.min(ev.clientY + 16, innerHeight - tip.offsetHeight - 8) + 'px';
}
renderer.domElement.addEventListener('pointermove', ev => {
  if (locked) return;
  const k = pick(ev);
  if (k === null) { if (selected !== null) clearHighlight(); return; }
  if (k !== selected) highlight(k);
  placeTip(ev);
});
let down = null;
renderer.domElement.addEventListener('pointerdown', ev => { down = [ev.clientX, ev.clientY]; });
renderer.domElement.addEventListener('pointerup', ev => {
  if (!down || Math.hypot(ev.clientX - down[0], ev.clientY - down[1]) > 4) return;  // era un trascinamento
  const k = pick(ev);
  if (k === null) { locked = false; clearHighlight(); return; }
  locked = true; highlight(k); placeTip(ev);
});

// --- etichette degli strati
const labels = D.layers.map(L => {
  const d = document.createElement('div'); d.className = 'lbl'; d.textContent = `${L.name} · ${L.n}`;
  document.body.append(d); return [d, new THREE.Vector3(L.x, L.y + L.rows * SP / 2 + 2, 0)];
});
const v3 = new THREE.Vector3();
function resize() {
  camera.aspect = innerWidth / innerHeight; camera.updateProjectionMatrix();
  renderer.setSize(innerWidth, innerHeight); composer.setSize(innerWidth, innerHeight);
  uniforms.uScale.value = innerHeight * renderer.getPixelRatio() / (2 * Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)));
}
addEventListener('resize', resize); resize();
showBeta(); showGain(); setMode(S ? 'a' : 'w');
renderer.setAnimationLoop(() => {
  uniforms.uTime.value = performance.now() / 1000 - t0;
  controls.update(); composer.render();
  labels.forEach(([d, p]) => {
    v3.copy(p).project(camera); d.style.display = v3.z < 1 ? 'block' : 'none';
    d.style.left = (v3.x + 1) / 2 * innerWidth + 'px'; d.style.top = (1 - v3.y) / 2 * innerHeight + 'px';
  });
});
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
