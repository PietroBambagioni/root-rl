"""Test per il visualizzatore HTML statico dell'addestramento PPO (tools/training/train_viewer.py)."""
from __future__ import annotations

import json
from pathlib import Path

import torch

from rl.baselines import random_bot
from rl.env import DATA
from rl.ppo import FACTIONS, Config, evaluate, make_policy, new_game, train
from tools.training.train_viewer import (
    CURVE_METRICS,
    build_viewer,
    decode_clearings_from_obs,
    extract_embedded_payload,
    main as viewer_main,
    resolve_closed_paths,
)


def _assert_exact_game_replay(recorded_game: dict) -> None:
    """Verifica che ogni passo della partita nel viewer coincida esattamente col motore Rust."""
    cards_json = (DATA / "cards" / "base.json").read_text()
    map_file = "fall" if recorded_game["map_name"] == "autumn" else recorded_game["map_name"]
    map_json = (DATA / "maps" / f"{map_file}.json").read_text()
    map_info = json.loads(map_json)
    g = new_game(map_json, cards_json, recorded_game["seed"], recorded_game["random_suits"],
                 [FACTIONS.index(f) for f in recorded_game["factions"]])
    action_names = g.action_names

    assert len(recorded_game["clearing_coords"]) == 12
    assert recorded_game["paths"] == map_info["paths"]
    assert recorded_game["closed_paths"] == map_info["closed_paths"]
    assert recorded_game["rivers"] == map_info["rivers"]
    assert len(recorded_game["frames"]) == len(recorded_game["raw_steps"]) + 1

    active_closed: list[list[int]] | None = None
    for step_idx, raw_step in enumerate(recorded_game["raw_steps"]):
        frame = recorded_game["frames"][step_idx]
        expected_clearings = decode_clearings_from_obs(g)
        expected_closed, expected_opened = resolve_closed_paths(
            map_info["closed_paths"], expected_clearings, active_closed
        )
        active_closed = expected_closed

        assert frame["step"] == step_idx
        assert frame["decider"] == g.decider
        assert frame["turn"] == g.turn
        assert frame["vp"] == [g.vp(p) for p in range(g.num_players)]
        assert frame["pending"] == g.describe_pending()
        assert frame["action"] == raw_step["action"]
        assert frame["action_text"] == action_names[raw_step["action"]]
        assert frame["learner"] == raw_step["learner"]
        assert frame["clearings"] == expected_clearings
        assert frame["closed_paths"] == expected_closed
        assert frame["opened_paths"] == expected_opened
        assert frame["tower"] == next((c["id"] for c in expected_clearings if c["tower"]), None)
        assert frame["ferry"] == next((c["id"] for c in expected_clearings if c["ferry"]), None)

        if raw_step["learner"]:
            assert frame["value"] == raw_step["value"]
            assert len(frame["top"]) == len(raw_step["top"])
            for (act_id, act_label, prob), (raw_id, raw_prob) in zip(frame["top"], raw_step["top"]):
                assert act_id == raw_id
                assert act_label == action_names[raw_id]
                assert prob == raw_prob

        g.step(raw_step["action"])
        g.resolve_chances()

    final_frame = recorded_game["frames"][-1]
    final_clearings = decode_clearings_from_obs(g)
    final_closed, final_opened = resolve_closed_paths(
        map_info["closed_paths"], final_clearings, active_closed
    )
    assert final_frame["vp"] == [g.vp(p) for p in range(g.num_players)]
    assert final_frame["winner"] == g.winner
    assert final_frame["clearings"] == final_clearings
    assert final_frame["closed_paths"] == final_closed
    assert final_frame["opened_paths"] == final_opened
    assert final_frame["tower"] == next((c["id"] for c in final_clearings if c["tower"]), None)
    assert final_frame["ferry"] == next((c["id"] for c in final_clearings if c["ferry"]), None)


def test_train_viewer_end_to_end_curves_and_exact_step_replay(tmp_path: Path) -> None:
    """Genera una run con rl.ppo.train (iterations=2, eval_every=2, record_games=1), costruisce
    l'HTML con tools.training.train_viewer e verifica che curve e replay di ogni passo coincidano col motore."""
    run_dir = tmp_path / "run_seed0"
    cfg = Config(
        envs=4,
        steps=32,
        iterations=2,
        eval_every=2,
        minibatches=2,
        hidden=16,
        eval_games=1,
        record_games=1,
        max_decisions=220,
        seed=0,
    )
    train(cfg, run_dir)

    out_html = tmp_path / "viewer.html"
    viewer_main([str(run_dir), "-o", str(out_html)])
    assert out_html.is_file()

    html_text = out_html.read_text(encoding="utf-8")
    for metric_key in CURVE_METRICS:
        assert metric_key in html_text, f"Metrica {metric_key!r} mancante nell'HTML"
    assert "0.6" in html_text or "0.60" in html_text

    payload = extract_embedded_payload(html_text)
    assert len(payload["runs"]) == 1
    run_data = payload["runs"][0]
    assert run_data["name"] == "run_seed0"
    assert [m["iteration"] for m in run_data["metrics"]] == [1, 2]
    assert "vs_greedy" in run_data["metrics"][1]
    assert len(run_data["games"]) == len(FACTIONS)  # 1 partita per ciascuna fazione

    for recorded_game in run_data["games"]:
        _assert_exact_game_replay(recorded_game)


def test_train_viewer_filters_size_and_complete_curves(tmp_path: Path) -> None:
    """Verifica --games-every e --last: dimensione HTML minore coi filtri, curve sempre complete,
    stima su 3 run da 1000 iterazioni ben sotto 30 MB e replay esatto sulle partite incluse."""
    run_dir = tmp_path / "run_many"
    (run_dir / "games").mkdir(parents=True)

    cfg = Config(factions="marquise,eyrie", envs=1, steps=8, hidden=16, eval_games=1, record_games=1,
                 max_decisions=180, seed=7)
    map_json = (DATA / "maps" / "fall.json").read_text()
    cards_json = (DATA / "cards" / "base.json").read_text()
    model = make_policy(new_game(map_json, cards_json, 0), cfg.hidden)

    # Scrive 6 valutazioni (iterazioni 10, 20, 30, 40, 50, 60) e metriche per tutte le 60 iterazioni
    metrics_lines: list[str] = []
    for it in range(1, 61):
        row: dict[str, object] = {
            "iteration": it,
            "length": 150.0,
            "selfplay_marquise": 0.6,
            "learner_vs_league": 0.5,
            "pg": -0.01,
            "vf": 0.02,
            "entropy": 0.8,
            "kl": 0.003,
            "clipfrac": 0.04,
        }
        if it % 10 == 0:
            row["vs_greedy"] = [0.7, 0.5]
            recorded: list[dict] = []
            evaluate(model, cfg, opponent=random_bot, games=1, seed=1000 + it * 10, record=recorded)
            for k, game in enumerate(recorded):
                (run_dir / "games" / f"it{it:05d}_{k}.json").write_text(json.dumps(game), encoding="utf-8")
        metrics_lines.append(json.dumps(row))
    (run_dir / "metrics.jsonl").write_text("\n".join(metrics_lines) + "\n", encoding="utf-8")

    # 1) Senza filtri (--last 0): tutte e 6 le valutazioni (12 partite)
    html_all = tmp_path / "all.html"
    viewer_main([str(run_dir), "--last", "0", "-o", str(html_all)])
    payload_all = extract_embedded_payload(html_all.read_text(encoding="utf-8"))
    assert len(payload_all["runs"][0]["metrics"]) == 60
    assert [g["iteration"] for g in payload_all["runs"][0]["games"]] == [10, 10, 20, 20, 30, 30, 40, 40, 50, 50, 60, 60]

    # 2) Con --games-every 20: solo iterazioni 20, 40, 60 (6 partite)
    html_every = tmp_path / "every20.html"
    viewer_main([str(run_dir), "--games-every", "20", "-o", str(html_every)])
    payload_every = extract_embedded_payload(html_every.read_text(encoding="utf-8"))
    assert len(payload_every["runs"][0]["metrics"]) == 60  # curve sempre complete
    assert [g["iteration"] for g in payload_every["runs"][0]["games"]] == [20, 20, 40, 40, 60, 60]

    # 3) Con --games-every 20 --last 2: ultime 2 valutazioni multiple di 20 -> 40 e 60 (4 partite)
    html_both = tmp_path / "both.html"
    viewer_main([str(run_dir), "--games-every", "20", "--last", "2", "-o", str(html_both)])
    payload_both = extract_embedded_payload(html_both.read_text(encoding="utf-8"))
    assert len(payload_both["runs"][0]["metrics"]) == 60  # curve sempre complete
    assert [g["iteration"] for g in payload_both["runs"][0]["games"]] == [40, 40, 60, 60]

    # La dimensione dell'HTML cala strettamente riducendo le partite incluse
    size_all = html_all.stat().st_size
    size_every = html_every.stat().st_size
    size_both = html_both.stat().st_size
    assert size_both < size_every < size_all

    # Costo marginale per partita compatta: (size_all - size_both) / 8 partite <= 60 KB/partita
    bytes_per_game = (size_all - size_both) / 8.0
    assert bytes_per_game < 60_000, f"Partita troppo pesante nell'HTML: {bytes_per_game:.0f} B"

    # Replay esatto su tutte le partite incluse nel viewer filtrato
    for g_rec in payload_both["runs"][0]["games"]:
        _assert_exact_game_replay(g_rec)


def test_train_viewer_multiple_runs_overlay(tmp_path: Path) -> None:
    """Verifica che il viewer accetti più directory di run e le includa tutte per sovrapporre le curve."""
    dirs = []
    for seed in (0, 1):
        d = tmp_path / f"seed_{seed}"
        d.mkdir()
        (d / "metrics.jsonl").write_text(
            json.dumps(
                {
                    "iteration": 1,
                    "seconds": 0.5,
                    "decisions_per_s": 100.0,
                    "games": 4,
                    "length": 110.0,
                    "selfplay_marquise": 0.5,
                    "learner_vs_league": None,
                    "pool": 0,
                    "pg": 0.01,
                    "vf": 0.25,
                    "entropy": 1.8,
                    "kl": 0.005,
                    "clipfrac": 0.02,
                    "vs_greedy": [0.5 + 0.1 * seed, 0.6],
                }
            )
            + "\n",
            encoding="utf-8",
        )
        dirs.append(d)

    out_html = tmp_path / "multi_viewer.html"
    build_viewer(dirs, out_html)
    payload = extract_embedded_payload(out_html.read_text(encoding="utf-8"))
    assert [r["name"] for r in payload["runs"]] == ["seed_0", "seed_1"]
    assert payload["runs"][0]["metrics"][0]["vs_greedy"] == [0.5, 0.6]
    assert payload["runs"][1]["metrics"][0]["vs_greedy"] == [0.6, 0.6]


def test_train_viewer_league_by_seat_with_nulls(tmp_path: Path) -> None:
    """Verifica la curva league_by_seat ([Marquise, Eyrie]) con valori null parziali o assenti."""
    assert "league_by_seat" in CURVE_METRICS

    run_dir = tmp_path / "pfsp_run"
    run_dir.mkdir()
    rows = [
        {"iteration": 1, "league_by_seat": None, "learner_vs_league": None},
        {"iteration": 2, "league_by_seat": [None, 0.42], "learner_vs_league": 0.42},
        {"iteration": 3, "league_by_seat": [0.68, None], "learner_vs_league": 0.68},
        {"iteration": 4, "league_by_seat": [0.75, 0.53], "learner_vs_league": 0.64},
        {"iteration": 5, "learner_vs_league": 0.60},  # campo assente (vecchie run)
    ]
    (run_dir / "metrics.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n",
        encoding="utf-8",
    )

    out_html = tmp_path / "league_seat.html"
    build_viewer([run_dir], out_html)
    html_text = out_html.read_text(encoding="utf-8")
    assert "league_by_seat_0" in html_text
    assert "league_by_seat_1" in html_text

    payload = extract_embedded_payload(html_text)
    metrics = payload["runs"][0]["metrics"]
    assert metrics[0]["league_by_seat"] is None
    assert metrics[1]["league_by_seat"] == [None, 0.42]
    assert metrics[2]["league_by_seat"] == [0.68, None]
    assert metrics[3]["league_by_seat"] == [0.75, 0.53]
    assert "league_by_seat" not in metrics[4]


def test_decode_clearings_reads_every_player_with_three_factions() -> None:
    """Gli offset vengono dai nomi del motore: anche a 3 fazioni ogni giocatore si legge giusto."""
    import root_rs

    g = root_rs.Game((DATA / "maps" / "fall.json").read_text(), (DATA / "cards" / "base.json").read_text(),
                     ["marquise", "eyrie", "alliance"], 1)
    g.resolve_chances()
    # setup: Mastio e tre edifici della Marquise, leader dell'Eyrie
    for _ in range(5):
        g.step(g.describe_legal()[0][0])
        g.resolve_chances()
    clearings = decode_clearings_from_obs(g)
    totals = [sum(c["warriors"][p] for c in clearings) for p in range(3)]
    # Law 6.3.3: un guerriero in ogni radura tranne l'angolo opposto al Mastio; Law 7.3.2: sei guerrieri
    assert totals == [11, 6, 0]
    assert sum(c["tokens"][0].get("Keep", 0) for c in clearings) == 1
    assert sum(c["buildings"][1].get("Roost", 0) for c in clearings) == 1


def test_train_viewer_mountain_and_lake_exact_replay(tmp_path: Path) -> None:
    """Verifica il replay esatto di partite registrate su mountain (sentieri chiusi/aperti, Torre,
    fiumi) e su lake (lago/rivers, Traghetto in movimento) generate con rl.ppo.evaluate."""
    cards_json = (DATA / "cards" / "base.json").read_text()
    run_dirs: list[Path] = []

    for map_name in ("mountain", "lake"):
        run_dir = tmp_path / f"run_{map_name}"
        (run_dir / "games").mkdir(parents=True)
        map_json = (DATA / "maps" / f"{map_name}.json").read_text()
        # pesi a zero: mosse uniformi, quindi le partite dipendono solo dal seme e non cambiano se
        # crescono azioni e osservazione del motore
        model = make_policy(new_game(map_json, cards_json, 0), 16)
        with torch.no_grad():
            for weight in model.parameters():
                weight.zero_()
        cfg = Config(
            factions="marquise,eyrie",
            map_name=map_name,
            hidden=16,
            eval_games=1,
            record_games=1,
            max_decisions=260,
            seed=0,
        )
        recorded: list[dict] = []
        # il seme va scelto perché il Traghetto si muova su Lake e un sentiero si apra su Mountain
        rates = evaluate(model, cfg, opponent=random_bot, games=1, seed=0, record=recorded)
        (run_dir / "metrics.jsonl").write_text(
            json.dumps({"iteration": 1, "vs_greedy": rates}) + "\n",
            encoding="utf-8",
        )
        for k, game in enumerate(recorded):
            (run_dir / "games" / f"it00001_{k}.json").write_text(json.dumps(game), encoding="utf-8")
        run_dirs.append(run_dir)

    out_html = tmp_path / "maps_viewer.html"
    viewer_main([str(d) for d in run_dirs] + ["-o", str(out_html)])
    html_text = out_html.read_text(encoding="utf-8")
    assert "closed-path" in html_text
    assert "opened-path" in html_text
    assert "river-edge" in html_text
    assert "TORRE" in html_text
    assert "TRAGHETTO" in html_text

    payload = extract_embedded_payload(html_text)
    assert [r["name"] for r in payload["runs"]] == ["run_mountain", "run_lake"]

    mountain_games = payload["runs"][0]["games"]
    lake_games = payload["runs"][1]["games"]
    assert len(mountain_games) == 2
    assert len(lake_games) == 2

    opened_any = False
    saw_open_button = False
    for g_rec in mountain_games:
        assert g_rec["map_name"] == "mountain"
        assert len(g_rec["closed_paths"]) == 6
        assert len(g_rec["rivers"]) == 2
        _assert_exact_game_replay(g_rec)
        assert g_rec["frames"][0]["tower"] == 3
        assert len(g_rec["frames"][0]["closed_paths"]) == 6
        if g_rec["frames"][-1]["opened_paths"]:
            opened_any = True
        if any(f["action_text"] == "button:OpenPath" for f in g_rec["frames"][:-1]):
            saw_open_button = True
    assert opened_any, "Almeno un sentiero chiuso deve risultare aperto su Mountain"
    assert saw_open_button, "L'etichetta button:OpenPath da game.action_names deve comparire"

    ferry_positions: set[int | None] = set()
    for g_rec in lake_games:
        assert g_rec["map_name"] == "lake"
        assert g_rec["closed_paths"] == []
        assert len(g_rec["rivers"]) == 6
        _assert_exact_game_replay(g_rec)
        assert g_rec["frames"][0]["ferry"] == 11
        assert g_rec["frames"][0]["tower"] is None
        ferry_positions.update(f["ferry"] for f in g_rec["frames"])
    assert len(ferry_positions - {None}) >= 2, "Il Traghetto deve essersi spostato su Lake"


