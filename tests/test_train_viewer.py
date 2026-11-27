"""Test per il visualizzatore HTML statico dell'addestramento PPO (tools/train_viewer.py)."""
from __future__ import annotations

import json
from pathlib import Path

from rl.env import DATA
from rl.ppo import Config, new_game, train
from tools.train_viewer import (
    CURVE_METRICS,
    build_viewer,
    decode_clearings_from_obs,
    extract_embedded_payload,
    main as viewer_main,
)


def test_train_viewer_end_to_end_curves_and_exact_step_replay(tmp_path: Path) -> None:
    """Genera una run con rl.ppo.train (iterations=2, eval_every=2, record_games=1), costruisce
    l'HTML con tools.train_viewer e verifica che curve e replay di ogni passo coincidano col motore."""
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
    # Verifica la presenza delle metriche richieste e della soglia 0.60 nell'HTML
    for metric_key in CURVE_METRICS:
        assert metric_key in html_text, f"Metrica {metric_key!r} mancante nell'HTML"
    assert "0.6" in html_text or "0.60" in html_text

    payload = extract_embedded_payload(html_text)
    assert len(payload["runs"]) == 1
    run_data = payload["runs"][0]
    assert run_data["name"] == "run_seed0"
    assert [m["iteration"] for m in run_data["metrics"]] == [1, 2]
    assert "vs_greedy" in run_data["metrics"][1]
    assert len(run_data["games"]) == 2  # 1 partita per ciascuno dei 2 seggi

    # Verifica che ogni singolo passo di ogni partita nel viewer corrisponda esattamente al motore
    cards_json = (DATA / "cards" / "base.json").read_text()
    for recorded_game in run_data["games"]:
        map_json = (DATA / "maps" / f"{recorded_game['map_name']}.json").read_text()
        g = new_game(map_json, cards_json, recorded_game["seed"], recorded_game["random_suits"],
                     recorded_game["first"])

        # Coordinate e adiacenza della mappa devono essere presenti
        assert len(recorded_game["clearing_coords"]) == 12
        assert len(recorded_game["paths"]) >= 15

        # I passi nel viewer sono len(steps) decisioni + 1 stato finale
        assert len(recorded_game["frames"]) == len(recorded_game["raw_steps"]) + 1

        for step_idx, raw_step in enumerate(recorded_game["raw_steps"]):
            frame = recorded_game["frames"][step_idx]
            legal_dict = dict(g.describe_legal())

            assert frame["step"] == step_idx
            assert frame["decider"] == g.decider
            assert frame["turn"] == g.turn
            assert frame["vp"] == [g.vp(p) for p in range(g.num_players)]
            assert frame["pending"] == g.describe_pending()
            assert frame["action"] == raw_step["action"]
            assert frame["action_text"] == legal_dict[raw_step["action"]]
            assert frame["learner"] == raw_step["learner"]

            expected_clearings = decode_clearings_from_obs(g)
            assert frame["clearings"] == expected_clearings

            if raw_step["learner"]:
                assert frame["value"] == raw_step["value"]
                assert len(frame["top"]) == len(raw_step["top"])
                for (act_id, act_label, prob), (raw_id, raw_prob) in zip(frame["top"], raw_step["top"]):
                    assert act_id == raw_id
                    assert act_label == legal_dict[raw_id]
                    assert prob == raw_prob

            g.step(raw_step["action"])
            g.resolve_chances()

        # Verifica il frame finale dopo l'ultima decisione
        final_frame = recorded_game["frames"][-1]
        assert final_frame["vp"] == [g.vp(p) for p in range(g.num_players)]
        assert final_frame["winner"] == g.winner
        assert final_frame["clearings"] == decode_clearings_from_obs(g)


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

