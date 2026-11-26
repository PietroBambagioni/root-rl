"""Modulo di visione per la registrazione della plancia e il riconoscimento dello stato (M5)."""
from __future__ import annotations

from vision.board import (
    BOARD_CLEARINGS,
    MARKER_CENTERS,
    HandheldBoardTracker,
    RegistrationResult,
    assign_points_to_clearings,
    clearing_localization_error,
    detect_corner_markers,
    estimate_homography_dlt,
    estimate_homography_ransac,
    get_clearing_coords,
    image_to_board,
    locate_clearings,
    project_points,
    refine_homography_lm,
    register_board_frame,
    render_synthetic_board,
    warp_perspective_image,
)

from vision.dataset import (
    CLASS_TO_ID,
    PIECE_CLASSES,
    Mesh3D,
    build_sprite_bank,
    generate_vision_dataset,
    load_piece_3d_meshes,
    render_mesh_rgba,
)

__all__ = [
    "BOARD_CLEARINGS",
    "CLASS_TO_ID",
    "HandheldBoardTracker",
    "MARKER_CENTERS",
    "Mesh3D",
    "PIECE_CLASSES",
    "RegistrationResult",
    "assign_points_to_clearings",
    "build_sprite_bank",
    "clearing_localization_error",
    "detect_corner_markers",
    "estimate_homography_dlt",
    "estimate_homography_ransac",
    "generate_vision_dataset",
    "get_clearing_coords",
    "image_to_board",
    "load_piece_3d_meshes",
    "locate_clearings",
    "project_points",
    "refine_homography_lm",
    "register_board_frame",
    "render_mesh_rgba",
    "render_synthetic_board",
    "warp_perspective_image",
]
