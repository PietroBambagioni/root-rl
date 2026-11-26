"""Test di registrazione della plancia e localizzazione delle radure da video tenuto in mano (T5.1).

Criterio "fatto quando" (PLAN.md T5.1):
- Ogni radura localizzata con errore < 2% della larghezza della plancia (< 0.02 in coordinate
  normalizzate rispetto alla larghezza della plancia).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from vision.board import (
    BOARD_CLEARINGS,
    HandheldBoardTracker,
    assign_points_to_clearings,
    clearing_localization_error,
    estimate_homography_dlt,
    estimate_homography_ransac,
    get_clearing_coords,
    image_to_board,
    locate_clearings,
    project_points,
    register_board_frame,
    render_synthetic_board,
    warp_perspective_image,
)

ROOT = Path(__file__).resolve().parent.parent
MAPS_DIR = ROOT / "data" / "maps"


@pytest.mark.parametrize("map_name", ["fall", "winter", "lake", "mountain"])
def test_clearing_coords_defined_and_valid(map_name: str) -> None:
    """Ogni mappa ha 12 radure (0..11) con coordinate normalizzate (u, v) in (0, 1)^2 ben separate."""
    assert map_name in BOARD_CLEARINGS
    coords = get_clearing_coords(map_name)
    assert coords.shape == (12, 2)
    assert np.all(coords > 0.05) and np.all(coords < 0.95)

    # Tutte le 12 radure devono essere ben distinte (distanza minima > 15% della plancia)
    diffs = coords[:, None, :] - coords[None, :, :]
    dists = np.linalg.norm(diffs, axis=-1) + np.eye(12)
    assert float(np.min(dists)) > 0.15

    # Le radure d'angolo in data/maps/<map>.json devono trovarsi vicino ai 4 angoli della plancia
    map_data = json.loads((MAPS_DIR / f"{map_name}.json").read_text())
    corners = [c["id"] for c in map_data["clearings"] if c["corner"]]
    assert len(corners) == 4
    for cid in corners:
        u, v = coords[cid]
        assert (u < 0.25 or u > 0.75) and (v < 0.35 or v > 0.70), (
            f"{map_name} radura d'angolo {cid} in posizione non angolare ({u:.3f}, {v:.3f})"
        )


def test_dlt_and_ransac_recover_homography_with_outliers() -> None:
    """DLT normalizzato e RANSAC ricostruiscono l'omografia con errore < 2% anche con 35% di outlier."""
    rng = np.random.default_rng(42)
    # Punti sorgente sulla plancia [0, 1]^2
    src = rng.uniform(0.05, 0.95, size=(40, 2))
    # Omografia prospettica realistica (plancia vista da camera inclinata in 640x480)
    H_true = np.array([
        [420.0, -35.0, 95.0],
        [25.0, 360.0, 55.0],
        [0.08, -0.12, 1.0],
    ], dtype=np.float64)

    dst_clean = project_points(H_true, src)
    H_dlt = estimate_homography_dlt(src, dst_clean)
    err_dlt = clearing_localization_error(H_dlt, H_true, map_name="fall")
    assert float(np.max(err_dlt)) < 1e-6

    # Aggiunge rumore gaussiano ai punti inlier (1.5 px) e 35% di outlier grossolani
    dst_noisy = dst_clean + rng.normal(0.0, 1.5, size=dst_clean.shape)
    n_outliers = 14
    outlier_idx = rng.choice(len(src), size=n_outliers, replace=False)
    dst_noisy[outlier_idx] = rng.uniform(0.0, 600.0, size=(n_outliers, 2))

    H_ransac, inliers = estimate_homography_ransac(src, dst_noisy, threshold=5.0, rng=rng)
    assert int(np.sum(inliers)) >= len(src) - n_outliers - 1

    for map_name in ("fall", "winter", "lake", "mountain"):
        errors = clearing_localization_error(H_ransac, H_true, map_name=map_name)
        assert errors.shape == (12,)
        assert float(np.max(errors)) < 0.02, (
            f"Errore massimo su {map_name}: {float(np.max(errors)):.4f} >= 0.02"
        )


def test_assign_points_to_clearings_under_perspective() -> None:
    """I pezzi rilevati nel frame prospettico vengono assegnati alla radura corretta tramite H^-1."""
    rng = np.random.default_rng(7)
    H_true = np.array([
        [510.0, 40.0, 70.0],
        [-20.0, 450.0, 40.0],
        [0.05, 0.09, 1.0],
    ], dtype=np.float64)
    clearings_board = get_clearing_coords("fall")
    # Simula 12 pezzi leggermente spostati dal centro di ciascuna radura (+/- 2.5% della plancia)
    piece_board = clearings_board + rng.normal(0.0, 0.015, size=clearings_board.shape)
    piece_px = project_points(H_true, piece_board)

    recovered_board = image_to_board(H_true, piece_px)
    assert np.allclose(recovered_board, piece_board, atol=1e-6)

    assigned = assign_points_to_clearings(H_true, piece_px, map_name="fall")
    assert list(assigned) == list(range(12))


@pytest.mark.parametrize("with_markers,mode", [(True, "markers"), (True, "keypoints"), (False, "keypoints")])
def test_register_board_frame_from_synthetic_image(with_markers: bool, mode: str) -> None:
    """Registrazione da immagine grezza (con o senza marker) con errore < 2% su tutte le 12 radure."""
    rng = np.random.default_rng(123)
    ref_img = render_synthetic_board(
        width=320, height=290, map_name="fall", with_markers=with_markers, seed=10
    )

    # Omografia che mappa coordinate plancia [0, 1]^2 nel frame della fotocamera (480x360)
    H_true = np.array([
        [295.0, -28.0, 82.0],
        [18.0, 255.0, 46.0],
        [0.06, -0.08, 1.0],
    ], dtype=np.float64)

    frame = warp_perspective_image(ref_img, H_true, out_width=480, out_height=360)
    # Aggiunge rumore del sensore
    noisy_frame = np.clip(
        frame.astype(np.float64) + rng.normal(0.0, 3.0, size=frame.shape), 0, 255
    ).astype(np.uint8)

    reg = register_board_frame(
        noisy_frame,
        map_name="fall",
        mode=mode,
        reference_image=ref_img,
        rng=rng,
    )
    assert reg.clearings_px.shape == (12, 2)
    errors = clearing_localization_error(reg.homography, H_true, map_name="fall")
    assert float(np.max(errors)) < 0.02, (
        f"Modalità {mode} (markers={with_markers}): errore massimo {float(np.max(errors)):.4f} >= 0.02"
    )


@pytest.mark.parametrize("with_markers", [True, False])
def test_handheld_video_tracker_under_camera_shake_and_occlusion(with_markers: bool) -> None:
    """Sequenza video tenuta in mano (24 frame con oscillazione, rotazione, prospettiva e occlusioni):
    ogni radura in ogni frame deve essere localizzata con errore < 2% della larghezza della plancia."""
    rng = np.random.default_rng(2026)
    ref_img = render_synthetic_board(
        width=320, height=290, map_name="fall", with_markers=with_markers, seed=99
    )
    tracker = HandheldBoardTracker(map_name="fall", reference_image=ref_img, rng=rng)

    n_frames = 24
    max_err_overall = 0.0

    for t in range(n_frames):
        # Simula il movimento continuo di un iPhone tenuto in mano sopra il tavolo
        angle = 0.08 * np.sin(2.0 * np.pi * t / n_frames)
        scale = 1.0 + 0.05 * np.cos(2.0 * np.pi * t / n_frames)
        tx = 85.0 + 18.0 * np.sin(2.0 * np.pi * t / 12.0) + rng.normal(0.0, 1.5)
        ty = 45.0 + 14.0 * np.cos(2.0 * np.pi * t / 12.0) + rng.normal(0.0, 1.5)
        persp_x = 0.05 * np.sin(2.0 * np.pi * t / n_frames)
        persp_y = -0.06 * np.cos(2.0 * np.pi * t / n_frames)

        cos_a, sin_a = float(np.cos(angle)), float(np.sin(angle))
        bw, bh = 290.0 * scale, 260.0 * scale
        H_true = np.array([
            [bw * cos_a, -bh * sin_a, tx],
            [bw * sin_a, bh * cos_a, ty],
            [persp_x, persp_y, 1.0],
        ], dtype=np.float64)

        frame = warp_perspective_image(ref_img, H_true, out_width=480, out_height=360)

        # Simula pezzi/mani che occludono parzialmente 2 radure nel frame
        true_clearings = locate_clearings(H_true, map_name="fall")
        for occ_cid in ((t % 12), ((t + 5) % 12)):
            cx, cy = int(true_clearings[occ_cid, 0]), int(true_clearings[occ_cid, 1])
            frame[max(0, cy - 10):min(360, cy + 10), max(0, cx - 10):min(480, cx + 10)] = 40

        result = tracker.update(frame)
        errors = clearing_localization_error(result.homography, H_true, map_name="fall")
        frame_max_err = float(np.max(errors))
        max_err_overall = max(max_err_overall, frame_max_err)
        assert frame_max_err < 0.02, (
            f"Frame {t}: errore massimo radura {frame_max_err:.4f} >= 0.02"
        )

    assert max_err_overall < 0.02
