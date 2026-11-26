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

__all__ = [
    "BOARD_CLEARINGS",
    "MARKER_CENTERS",
    "HandheldBoardTracker",
    "RegistrationResult",
    "assign_points_to_clearings",
    "clearing_localization_error",
    "detect_corner_markers",
    "estimate_homography_dlt",
    "estimate_homography_ransac",
    "get_clearing_coords",
    "image_to_board",
    "locate_clearings",
    "project_points",
    "refine_homography_lm",
    "register_board_frame",
    "render_synthetic_board",
    "warp_perspective_image",
]
