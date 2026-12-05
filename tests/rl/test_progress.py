import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "training"))
from progress import format_line, scan, start_progress, status  # noqa: E402


def write_run(d: Path, rows: list[dict], total: int, unit: str, started: float, last: float) -> None:
    d.mkdir(parents=True)
    start_progress(d, total, unit)
    os.utime(d / "progress.json", (started, started))
    (d / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    os.utime(d / "metrics.jsonl", (last, last))


def test_training_progress_eta_and_last_greedy_eval(tmp_path):
    rows = [{"iteration": i} for i in range(1, 101)]
    rows[49]["vs_greedy"] = [0.5, 0.4, 0.3, 0.2]
    rows[99]["vs_greedy"] = [0.96, 0.89, 0.82, 0.85]
    write_run(tmp_path / "ppo", rows, 400, "iterazioni", started=1000.0, last=1400.0)
    s = status(tmp_path / "ppo", now=1405.0)
    assert (s.done, s.total, s.unit) == (100, 400, "iterazioni")
    assert s.seconds_per_unit == 4.0 and s.eta_seconds == 1200.0
    assert s.last_update_seconds == 5.0
    assert s.extra == "vs greedy 0.96 0.89 0.82 0.85"
    line = format_line(s)
    assert "100/400 iterazioni (25%)" in line and "ETA 20m" in line


def test_benchmark_progress_reports_wins_so_far(tmp_path):
    rows = [{"level": "hard", "won": w} for w in (True, False, False, False)]
    write_run(tmp_path / "eval", rows, 8, "partite", started=0.0, last=40.0)
    s = status(tmp_path / "eval", now=50.0)
    assert (s.done, s.total) == (4, 8) and s.eta_seconds == 40.0
    assert s.extra == "vittorie 25.0%"


def test_finished_and_stalled_runs(tmp_path):
    write_run(tmp_path / "done", [{"iteration": 1}, {"iteration": 2}], 2, "iterazioni", 0.0, 10.0)
    write_run(tmp_path / "stuck", [{"iteration": 1}], 5, "iterazioni", 0.0, 10.0)
    assert "finito" in format_line(status(tmp_path / "done", now=10_000.0))
    assert "fermo da" in format_line(status(tmp_path / "stuck", now=10_000.0))


def test_scan_skips_old_runs_and_folders_without_progress(tmp_path):
    write_run(tmp_path / "recent", [{"iteration": 1}], 5, "iterazioni", 0.0, 100.0)
    write_run(tmp_path / "old", [{"iteration": 1}], 5, "iterazioni", 0.0, 100.0)
    os.utime(tmp_path / "old" / "progress.json", (0.0, 0.0))
    os.utime(tmp_path / "old" / "metrics.jsonl", (0.0, 0.0))
    (tmp_path / "other").mkdir()
    os.utime(tmp_path / "recent" / "metrics.jsonl", (3600.0 * 30, 3600.0 * 30))
    names = [s.name for s in scan(tmp_path, hours=24, now=3600.0 * 30 + 1)]
    assert names == ["recent"]


def test_no_metrics_yet(tmp_path):
    (tmp_path / "new").mkdir()
    start_progress(tmp_path / "new", 10, "partite")
    s = status(tmp_path / "new", now=1e12)
    assert s.done == 0 and s.eta_seconds is None


def test_training_against_the_tuber_ai_shows_both_evaluations(tmp_path):
    rows = [{"iteration": 1, "vs_greedy": [0.9, 0.9, 0.9, 0.9], "vs_tuber": [0.4, 0.5, 0.6, 0.7]}]
    write_run(tmp_path / "ppo", rows, 10, "iterazioni", started=0.0, last=10.0)
    assert status(tmp_path / "ppo", now=10.0).extra == "vs greedy 0.90 0.90 0.90 0.90 | vs tuber 0.40 0.50 0.60 0.70 (media 0.55)"
