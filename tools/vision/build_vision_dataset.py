"""Genera il dataset di visione >= 2k immagini (modelli 3D Unity + plancia/pezzi fisici, T5.2).

Uso:
  uv run python tools/vision/build_vision_dataset.py --out extracted/vision_dataset
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vision.dataset import REPO_ROOT, generate_vision_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Genera il dataset ibrido T5.2 (YOLO + radure)")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "extracted" / "vision_dataset")
    parser.add_argument("--game-dir", type=Path, default=None, help="Cartella locale del gioco digitale (game/)")
    parser.add_argument("--synthetic-3d", type=int, default=1100)
    parser.add_argument("--real-tabletop", type=int, default=1100)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--height", type=int, default=288)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    manifest = generate_vision_dataset(
        out_dir=args.out,
        num_synthetic_3d=args.synthetic_3d,
        num_real_tabletop=args.real_tabletop,
        width=args.width,
        height=args.height,
        seed=args.seed,
        game_dir=args.game_dir,
    )
    print(
        f"Dataset generato in {args.out}: {manifest['total_images']} immagini "
        f"({manifest['num_synthetic_3d']} synthetic_3d + {manifest['num_real_tabletop']} real_tabletop), "
        f"{manifest['unity_3d_meshes_loaded']}/{len(manifest['classes'])} mesh 3D estratte da Unity."
    )


if __name__ == "__main__":
    main()
