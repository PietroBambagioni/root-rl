"""Test per il generatore del dataset ibrido (modelli 3D del gioco + plancia/pezzi reali annotati, T5.2).

Criterio "fatto quando" (PLAN.md T5.2):
- Dataset ≥ 2k immagini reali + sintetiche annotate (bounding box YOLO + conteggi per radura).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from vision.board import assign_points_to_clearings
from vision.dataset import (
    CLASS_TO_ID,
    PIECE_CLASSES,
    REPO_ROOT,
    UNITY_MESH_SOURCES,
    _find_bundle_dir,
    build_sprite_bank,
    generate_vision_dataset,
    load_piece_3d_meshes,
    load_ppm,
    render_mesh_rgba,
)

ROOT = Path(__file__).resolve().parents[2]


def test_no_hardcoded_absolute_paths_in_vision_code() -> None:
    """Verifica che non ci siano percorsi utente assoluti hardcoded nel codice visione."""
    targets = [
        ROOT / "vision" / "dataset.py",
        ROOT / "vision" / "board.py",
        ROOT / "tools" / "vision" / "build_vision_dataset.py",
        ROOT / "tests" / "vision" / "test_vision_dataset.py",
    ]
    forbidden_prefixes = ("/" + "Users/", "/" + "home/", "C:\\" + "Users")
    for path in targets:
        text = path.read_text(encoding="utf-8")
        for bad in forbidden_prefixes:
            assert bad not in text, f"Percorso assoluto {bad!r} trovato in {path.name}"


def test_every_class_mesh_corresponds_to_piece() -> None:
    """Verifica che ogni classe punti a una mesh coerente col pezzo (o a fallback procedurale
    esplicito solo per i 2 pezzi privi di Mesh 3D dedicata nei bundle Unity)."""
    assert set(UNITY_MESH_SOURCES.keys()) == set(PIECE_CLASSES)

    # Pezzi che nel gioco digitale non hanno una singola Mesh 3D dedicata nei bundle
    missing_unity_mesh = {"lizard_garden", "riverfolk_tradepost"}

    # Token attesi (in minuscolo) in (bundle_name, mesh_name) per ciascuna classe dotata di mesh Unity
    expected_tokens: dict[str, tuple[str, str]] = {
        "marquise_warrior": ("marquise", "body"),
        "marquise_sawmill": ("sawmill", "sawmill"),
        "marquise_workshop": ("workshop", "workshop"),
        "marquise_recruiter": ("recruiter", "office"),
        "marquise_keep": ("marquise", "keep"),
        "marquise_wood": ("marquise", "log"),
        "eyrie_warrior": ("eyrie", "finch"),
        "eyrie_roost": ("roost", "roost"),
        "alliance_warrior": ("alliance", "rabbit"),
        "alliance_base": ("alliance", "base"),
        "alliance_sympathy": ("alliance", "sympathy"),
        "vagabond_pawn": ("vagabond", "vaga"),
        "lizard_warrior": ("lizard", "lizard"),
        "riverfolk_warrior": ("riverfolk", "otter"),
        "duchy_warrior": ("duchy", "duchybody"),
        "duchy_citadel": ("duchycitadel", "duchycitadel"),
        "duchy_market": ("duchy", "duchymarket"),
        "duchy_tunnel": ("duchytunnel", "duchytunnel"),
        "corvid_warrior": ("corvid", "corvid"),
        "corvid_plot": ("corvid", "plot"),
        "keepers_warrior": ("keepers", "keeperbody"),
        "keepers_waystation": ("keepers", "waystationbase"),
        "ruin": ("playmat", "ruins"),
        "tower": ("tower", "tower"),
        "ferry": ("ferry", "ferry"),
    }
    wrong_placeholders = ("large hut", "signpost", "lostcity", "waystationrocks", "exilewarrior")

    meshes = load_piece_3d_meshes()
    has_local_bundles = _find_bundle_dir() is not None

    for cls_name in PIECE_CLASSES:
        src = UNITY_MESH_SOURCES[cls_name]
        mesh = meshes[cls_name]
        if cls_name in missing_unity_mesh:
            assert src is None, f"{cls_name} non ha una singola Mesh 3D dedicata nei bundle"
            assert not mesh.from_unity_bundle
            assert mesh.name == f"procedural:{cls_name}"
        else:
            assert src is not None, f"Sorgente Unity mancante per {cls_name}"
            bundle_name, mesh_name = src
            combined = f"{bundle_name} {mesh_name}".lower()
            for bad in wrong_placeholders:
                assert bad not in combined, f"Asset errato {bad!r} associato a {cls_name}"
            b_tok, m_tok = expected_tokens[cls_name]
            assert b_tok in bundle_name.lower(), f"Bundle {bundle_name!r} incoerente con {cls_name}"
            assert m_tok in mesh_name.lower(), f"Mesh {mesh_name!r} incoerente con {cls_name}"
            if has_local_bundles:
                assert mesh.from_unity_bundle, f"Estrazione Unity fallita per {cls_name} ({src})"
                assert mesh.name == mesh_name


def test_piece_classes_and_3d_mesh_rendering() -> None:
    """Tutte le classi di pezzi hanno ID univoco e i modelli 3D producono sprite RGBA validi."""
    assert len(PIECE_CLASSES) >= 16
    assert len(CLASS_TO_ID) == len(PIECE_CLASSES)

    meshes = load_piece_3d_meshes()
    assert len(meshes) == len(PIECE_CLASSES)
    for cls_name, mesh in meshes.items():
        assert mesh.vertices.ndim == 2 and mesh.vertices.shape[1] == 3
        assert mesh.triangles.ndim == 2 and mesh.triangles.shape[1] == 3
        assert len(mesh.vertices) >= 8 and len(mesh.triangles) >= 12, f"Mesh troppo piccola per {cls_name}"

    # Verifica il rendering 3D da due angoli diversi
    sample_mesh = meshes["marquise_warrior"]
    rgba1 = render_mesh_rgba(sample_mesh, size=56, yaw=0.3, pitch=0.6)
    rgba2 = render_mesh_rgba(sample_mesh, size=56, yaw=1.4, pitch=0.8)
    assert rgba1.shape == (56, 56, 4) and rgba1.dtype == np.uint8
    assert int(np.sum(rgba1[:, :, 3] > 128)) > 80
    assert not np.array_equal(rgba1, rgba2)


def test_generate_vision_dataset_yolo_and_clearing_labels(tmp_path: Path) -> None:
    """Genera un mini-dataset ibrido (sintetico 3D + reale/PNP) e verifica formato YOLO e radure."""
    manifest = generate_vision_dataset(
        out_dir=tmp_path,
        num_synthetic_3d=8,
        num_real_tabletop=8,
        width=320,
        height=288,
        seed=42,
    )
    assert manifest["total_images"] == 16
    assert manifest["num_synthetic_3d"] == 8
    assert manifest["num_real_tabletop"] == 8
    assert (tmp_path / "dataset.yaml").is_file()
    assert (tmp_path / "manifest.json").is_file()
    assert (tmp_path / "annotations.jsonl").is_file()

    rows = [json.loads(line) for line in (tmp_path / "annotations.jsonl").read_text().splitlines()]
    assert len(rows) == 16

    for row in rows:
        img_path = tmp_path / row["image_path"]
        lbl_path = tmp_path / row["label_path"]
        assert img_path.is_file() and lbl_path.is_file()

        img = load_ppm(img_path)
        assert img.shape == (288, 320, 3)

        yolo_lines = [l.strip() for l in lbl_path.read_text().splitlines() if l.strip()]
        assert len(yolo_lines) == len(row["pieces"])
        assert len(yolo_lines) >= 4

        for line in yolo_lines:
            parts = line.split()
            assert len(parts) == 5
            cid = int(parts[0])
            xc, yc, w, h = (float(x) for x in parts[1:])
            assert 0 <= cid < len(PIECE_CLASSES)
            assert 0.0 < xc <= 1.0 and 0.0 < yc <= 1.0
            assert 0.01 <= w <= 0.5 and 0.01 <= h <= 0.5

        # Verifica che i centri dei pezzi proiettati con H^-1 cadano nella radura annotata
        H = np.array(row["homography"], dtype=np.float64)
        centers_px = np.array([p["center_px"] for p in row["pieces"]], dtype=np.float64)
        expected_clearings = [p["clearing_id"] for p in row["pieces"]]
        assigned = assign_points_to_clearings(H, centers_px, map_name=row["map_name"])
        assert list(assigned) == expected_clearings


def test_full_2k_dataset_exists_and_meets_criteria() -> None:
    """Verifica che il dataset completo generato per T5.2 contenga >= 2.000 immagini reali + sintetiche."""
    candidates = [
        ROOT / "extracted" / "vision_dataset",
        REPO_ROOT / "extracted" / "vision_dataset",
    ]
    ds_dir = next((p for p in candidates if (p / "manifest.json").is_file()), None)
    assert ds_dir is not None, "Dataset T5.2 non trovato in extracted/vision_dataset"

    manifest = json.loads((ds_dir / "manifest.json").read_text())
    assert manifest["total_images"] >= 2000, f"Attese >= 2000 immagini, trovate {manifest['total_images']}"
    assert manifest["num_synthetic_3d"] >= 1000
    assert manifest["num_real_tabletop"] >= 1000

    train_imgs = list((ds_dir / "images" / "train").glob("*.ppm"))
    val_imgs = list((ds_dir / "images" / "val").glob("*.ppm"))
    train_lbls = list((ds_dir / "labels" / "train").glob("*.txt"))
    val_lbls = list((ds_dir / "labels" / "val").glob("*.txt"))

    assert len(train_imgs) + len(val_imgs) >= 2000
    assert len(train_lbls) == len(train_imgs)
    assert len(val_lbls) == len(val_imgs)
