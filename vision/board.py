"""Registrazione della plancia tramite omografia da immagini e video tenuti in mano (T5.1).

Coordinate canoniche della plancia:
- `(u, v) in [0, 1]^2`, con `(0, 0)` nell'angolo in alto a sinistra e `(1, 1)` in basso a destra.
- `u` è misurato lungo la larghezza della plancia e `v` lungo l'altezza.
- Gli indici delle radure `0..11` corrispondono a `data/maps/<map>.json` (Law Appendice M).
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

# Coordinate canoniche (u, v) in [0, 1]^2 dei centri delle 12 radure (ID 0..11 come in data/maps/*.json),
# calibrate sulle plance ufficiali (Autunno, Inverno, Lago, Montagna; Law Appendice M).
BOARD_CLEARINGS: dict[str, dict[int, tuple[float, float]]] = {
    "fall": {
        0: (0.115, 0.145),
        1: (0.540, 0.095),
        2: (0.875, 0.235),
        3: (0.405, 0.305),
        4: (0.105, 0.425),
        5: (0.320, 0.575),
        6: (0.630, 0.490),
        7: (0.895, 0.520),
        8: (0.840, 0.855),
        9: (0.565, 0.765),
        10: (0.365, 0.880),
        11: (0.125, 0.835),
    },
    "winter": {
        0: (0.125, 0.135),
        1: (0.375, 0.175),
        2: (0.600, 0.235),
        3: (0.865, 0.230),
        4: (0.915, 0.595),
        5: (0.625, 0.475),
        6: (0.355, 0.505),
        7: (0.140, 0.415),
        8: (0.145, 0.805),
        9: (0.375, 0.845),
        10: (0.595, 0.735),
        11: (0.845, 0.855),
    },
    "lake": {
        0: (0.155, 0.185),
        1: (0.465, 0.145),
        2: (0.690, 0.235),
        3: (0.895, 0.320),
        4: (0.655, 0.480),
        5: (0.325, 0.360),
        6: (0.125, 0.495),
        7: (0.865, 0.580),
        8: (0.335, 0.655),
        9: (0.135, 0.815),
        10: (0.435, 0.855),
        11: (0.865, 0.785),
    },
    "mountain": {
        0: (0.105, 0.155),
        1: (0.535, 0.155),
        2: (0.840, 0.195),
        3: (0.500, 0.400),
        4: (0.290, 0.320),
        5: (0.095, 0.560),
        6: (0.325, 0.675),
        7: (0.630, 0.615),
        8: (0.920, 0.505),
        9: (0.865, 0.785),
        10: (0.565, 0.855),
        11: (0.135, 0.820),
    },
}

# Posizioni canoniche (TL, TR, BR, BL) dei 4 marker fiduciali d'angolo in coordinate plancia [0, 1]^2
MARKER_CENTERS: np.ndarray = np.array([
    [0.045, 0.045],
    [0.955, 0.045],
    [0.955, 0.955],
    [0.045, 0.955],
], dtype=np.float64)

# Vertici canonici (TL, TR, BR, BL) dell'intera plancia [0, 1]^2
BOARD_UNIT_CORNERS: np.ndarray = np.array([
    [0.0, 0.0],
    [1.0, 0.0],
    [1.0, 1.0],
    [0.0, 1.0],
], dtype=np.float64)


@dataclass
class RegistrationResult:
    """Risultato della registrazione di un singolo frame."""
    homography: np.ndarray      # Matrice 3x3: coordinate plancia [0, 1]^2 -> coordinate pixel
    clearings_px: np.ndarray    # Array (12, 2) con i centri delle radure 0..11 nel frame
    inliers: int                # Numero di corrispondenze inlier
    mean_reproj_error: float    # Errore medio di riproiezione sugli inlier (in pixel)


def get_clearing_coords(map_name: str = "fall") -> np.ndarray:
    """Restituisce un array (12, 2) con le coordinate canoniche (u, v) in [0, 1]^2 delle radure 0..11."""
    key = map_name.lower()
    if key == "autumn":
        key = "fall"
    if key not in BOARD_CLEARINGS:
        raise ValueError(f"Mappa sconosciuta: {map_name!r}")
    mapping = BOARD_CLEARINGS[key]
    return np.array([mapping[i] for i in range(12)], dtype=np.float64)


def project_points(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Applica una trasformazione proiettiva 3x3 `H` a un array di punti 2D di forma (N, 2)."""
    pts_arr = np.asarray(pts, dtype=np.float64)
    ones = np.ones((pts_arr.shape[0], 1), dtype=np.float64)
    hom = np.hstack([pts_arr, ones]) @ H.T
    w = np.where(np.abs(hom[:, 2:3]) > 1e-12, hom[:, 2:3], 1e-12)
    return hom[:, :2] / w


def image_to_board(H: np.ndarray, image_pts: np.ndarray) -> np.ndarray:
    """Proietta punti pixel dell'immagine `(x, y)` nello spazio canonico della plancia `[0, 1]^2`."""
    H_inv = np.linalg.inv(H)
    return project_points(H_inv, image_pts)


def locate_clearings(H: np.ndarray, map_name: str = "fall") -> np.ndarray:
    """Restituisce le coordinate pixel `(12, 2)` dei centri delle radure `0..11` tramite l'omografia `H`."""
    return project_points(H, get_clearing_coords(map_name))


def assign_points_to_clearings(
    H: np.ndarray,
    image_pts: np.ndarray,
    map_name: str = "fall",
) -> np.ndarray:
    """Assegna ogni punto rilevato nell'immagine `(N, 2)` all'ID della radura più vicina (`0..11`)
    nello spazio rettificato della plancia."""
    board_pts = image_to_board(H, image_pts)
    clearings = get_clearing_coords(map_name)
    dists = np.linalg.norm(board_pts[:, None, :] - clearings[None, :, :], axis=-1)
    return np.argmin(dists, axis=1).astype(np.int64)


def clearing_localization_error(
    H_est: np.ndarray,
    H_true: np.ndarray,
    map_name: str = "fall",
) -> np.ndarray:
    """Calcola per ciascuna delle 12 radure l'errore di localizzazione normalizzato rispetto
    alla larghezza della plancia (criterio T5.1: ogni elemento < 0.02, cioè < 2%)."""
    clearings_true_board = get_clearing_coords(map_name)
    est_px = project_points(H_est, clearings_true_board)
    est_in_true_board = image_to_board(H_true, est_px)
    return np.linalg.norm(est_in_true_board - clearings_true_board, axis=1)


def _normalize_points(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Normalizzazione di Hartley-Zisserman: baricentro nell'origine e distanza media sqrt(2)."""
    centroid = np.mean(pts, axis=0)
    shifted = pts - centroid
    mean_dist = float(np.mean(np.linalg.norm(shifted, axis=1)))
    scale = np.sqrt(2.0) / max(mean_dist, 1e-9)
    T = np.array([
        [scale, 0.0, -scale * centroid[0]],
        [0.0, scale, -scale * centroid[1]],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    norm_pts = shifted * scale
    return norm_pts, T


def estimate_homography_dlt(src_pts: np.ndarray, dst_pts: np.ndarray) -> np.ndarray:
    """Stima l'omografia 3x3 `H` (tale che `dst ~ H @ src`) con Normalized Direct Linear Transform."""
    src = np.asarray(src_pts, dtype=np.float64)
    dst = np.asarray(dst_pts, dtype=np.float64)
    if src.shape != dst.shape or src.shape[0] < 4 or src.shape[1] != 2:
        raise ValueError("Servono almeno 4 corrispondenze 2D (N, 2)")

    src_n, T_src = _normalize_points(src)
    dst_n, T_dst = _normalize_points(dst)

    n = src.shape[0]
    A = np.zeros((2 * n, 9), dtype=np.float64)
    u, v = src_n[:, 0], src_n[:, 1]
    x, y = dst_n[:, 0], dst_n[:, 1]

    A[0::2, 0] = -u
    A[0::2, 1] = -v
    A[0::2, 2] = -1.0
    A[0::2, 6] = x * u
    A[0::2, 7] = x * v
    A[0::2, 8] = x

    A[1::2, 3] = -u
    A[1::2, 4] = -v
    A[1::2, 5] = -1.0
    A[1::2, 6] = y * u
    A[1::2, 7] = y * v
    A[1::2, 8] = y

    _, _, vh = np.linalg.svd(A)
    H_norm = vh[-1].reshape(3, 3)
    H = np.linalg.inv(T_dst) @ H_norm @ T_src
    if abs(H[2, 2]) > 1e-12:
        H = H / H[2, 2]
    return H


def refine_homography_lm(
    H_init: np.ndarray,
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
    iterations: int = 8,
    damping: float = 1e-3,
) -> np.ndarray:
    """Raffinamento non lineare Levenberg-Marquardt dell'errore geometrico di riproiezione."""
    src = np.asarray(src_pts, dtype=np.float64)
    dst = np.asarray(dst_pts, dtype=np.float64)
    H = np.asarray(H_init, dtype=np.float64).copy()
    if abs(H[2, 2]) > 1e-12:
        H /= H[2, 2]

    h_vec = H.ravel()[:8].copy()
    u, v = src[:, 0], src[:, 1]
    n = len(src)
    lam = damping

    for _ in range(iterations):
        H_cur = np.append(h_vec, 1.0).reshape(3, 3)
        proj = project_points(H_cur, src)
        res = (dst - proj).ravel()
        cost = float(np.dot(res, res))

        denom = H_cur[2, 0] * u + H_cur[2, 1] * v + 1.0
        inv_w = 1.0 / np.where(np.abs(denom) > 1e-12, denom, 1e-12)
        px, py = proj[:, 0], proj[:, 1]

        J = np.zeros((2 * n, 8), dtype=np.float64)
        J[0::2, 0] = u * inv_w
        J[0::2, 1] = v * inv_w
        J[0::2, 2] = inv_w
        J[0::2, 6] = -u * px * inv_w
        J[0::2, 7] = -v * px * inv_w

        J[1::2, 3] = u * inv_w
        J[1::2, 4] = v * inv_w
        J[1::2, 5] = inv_w
        J[1::2, 6] = -u * py * inv_w
        J[1::2, 7] = -v * py * inv_w

        jtj = J.T @ J + lam * np.eye(8)
        jtr = J.T @ res
        try:
            delta = np.linalg.solve(jtj, jtr)
        except np.linalg.LinAlgError:
            break

        cand_vec = h_vec + delta
        H_cand = np.append(cand_vec, 1.0).reshape(3, 3)
        cand_res = (dst - project_points(H_cand, src)).ravel()
        cand_cost = float(np.dot(cand_res, cand_res))
        if cand_cost < cost:
            h_vec = cand_vec
            lam = max(lam * 0.3, 1e-7)
            if float(np.linalg.norm(delta)) < 1e-8:
                break
        else:
            lam *= 5.0

    return np.append(h_vec, 1.0).reshape(3, 3)


def _are_four_points_non_collinear(pts: np.ndarray, min_area: float = 1e-4) -> bool:
    """Verifica che nessuna terna tra i 4 punti sia quasi collineare."""
    for i, j, k in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)):
        v1 = pts[j] - pts[i]
        v2 = pts[k] - pts[i]
        area2 = abs(v1[0] * v2[1] - v1[1] * v2[0])
        if area2 < min_area:
            return False
    return True


def estimate_homography_ransac(
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
    threshold: float = 4.0,
    max_iters: int = 250,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Stima robusta dell'omografia `H` tramite RANSAC + raffinamento DLT e Levenberg-Marquardt
    sugli inlier. Restituisce `(H, inlier_mask)`."""
    src = np.asarray(src_pts, dtype=np.float64)
    dst = np.asarray(dst_pts, dtype=np.float64)
    n = src.shape[0]
    if n < 4:
        raise ValueError("Servono almeno 4 corrispondenze per RANSAC")
    if n == 4:
        H = refine_homography_lm(estimate_homography_dlt(src, dst), src, dst)
        return H, np.ones(4, dtype=bool)

    gen = rng if rng is not None else np.random.default_rng(0)
    best_inliers = np.zeros(n, dtype=bool)
    best_count = 0
    best_err = float("inf")
    best_H = np.eye(3, dtype=np.float64)

    for _ in range(max_iters):
        idx = gen.choice(n, size=4, replace=False)
        if not _are_four_points_non_collinear(src[idx]):
            continue
        try:
            H_cand = estimate_homography_dlt(src[idx], dst[idx])
        except np.linalg.LinAlgError:
            continue
        proj = project_points(H_cand, src)
        errs = np.linalg.norm(proj - dst, axis=1)
        inliers = errs < threshold
        count = int(np.sum(inliers))
        if count > best_count or (count == best_count and count > 0 and float(np.mean(errs[inliers])) < best_err):
            best_count = count
            best_inliers = inliers
            best_err = float(np.mean(errs[inliers])) if count > 0 else float("inf")
            best_H = H_cand

    if best_count >= 4:
        H_dlt = estimate_homography_dlt(src[best_inliers], dst[best_inliers])
        best_H = refine_homography_lm(H_dlt, src[best_inliers], dst[best_inliers])
        errs = np.linalg.norm(project_points(best_H, src) - dst, axis=1)
        best_inliers = errs < threshold
        if int(np.sum(best_inliers)) >= 4:
            H_dlt = estimate_homography_dlt(src[best_inliers], dst[best_inliers])
            best_H = refine_homography_lm(H_dlt, src[best_inliers], dst[best_inliers])
    else:
        best_H = estimate_homography_dlt(src, dst)
        best_inliers = np.ones(n, dtype=bool)

    return best_H, best_inliers


def _to_gray(img: np.ndarray) -> np.ndarray:
    """Converte un'immagine RGB o grayscale in un array 2D float64 in [0, 255]."""
    arr = np.asarray(img, dtype=np.float64)
    if arr.ndim == 2:
        return arr
    return 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]


def _box_mean(gray: np.ndarray, radius: int) -> np.ndarray:
    """Media mobile quadrata di raggio `radius` (finestra `(2*radius+1)^2`) tramite immagine integrale."""
    h, w = gray.shape
    pad = radius + 1
    padded = np.pad(gray, ((pad, pad), (pad, pad)), mode="edge")
    ii = np.cumsum(np.cumsum(padded, axis=0), axis=1)
    d = 2 * radius + 1
    y0 = np.arange(h)
    x0 = np.arange(w)
    y1 = y0 + d
    x1 = x0 + d
    total = (
        ii[np.ix_(y1, x1)]
        - ii[np.ix_(y0, x1)]
        - ii[np.ix_(y1, x0)]
        + ii[np.ix_(y0, x0)]
    )
    return total / float(d * d)


def render_synthetic_board(
    width: int = 320,
    height: int = 290,
    map_name: str = "fall",
    with_markers: bool = True,
    seed: int = 0,
) -> np.ndarray:
    """Genera un'immagine RGB sintetica della plancia con texture multi-scala, sentieri, radure
    e (opzionalmente) 4 marker fiduciali d'angolo concentrici in `MARKER_CENTERS`."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width]
    u = xx / float(width)
    v = yy / float(height)

    tex_r = 75.0 + 28.0 * np.sin(2.0 * np.pi * (3.0 * u + 2.0 * v)) + 18.0 * np.cos(2.0 * np.pi * (7.0 * u - 5.0 * v))
    tex_g = 95.0 + 25.0 * np.cos(2.0 * np.pi * (4.0 * u - 3.0 * v)) + 20.0 * np.sin(2.0 * np.pi * (9.0 * u + 6.0 * v))
    tex_b = 58.0 + 20.0 * np.sin(2.0 * np.pi * (5.0 * u + 4.0 * v)) + 15.0 * np.cos(2.0 * np.pi * (8.0 * u + 7.0 * v))
    img = np.stack([tex_r, tex_g, tex_b], axis=-1)

    n_landmarks = 55
    pts_u = rng.uniform(0.08, 0.92, size=n_landmarks)
    pts_v = rng.uniform(0.08, 0.92, size=n_landmarks)
    colors = rng.uniform(35.0, 220.0, size=(n_landmarks, 3))
    radii = rng.uniform(0.012, 0.024, size=n_landmarks)
    for pu, pv, col, rad in zip(pts_u, pts_v, colors, radii):
        d2 = (u - pu) ** 2 + (v - pv) ** 2
        w_mask = np.exp(-d2 / (2.0 * (rad * 0.6) ** 2))[..., None]
        img = img * (1.0 - w_mask) + col[None, None, :] * w_mask

    clearings = get_clearing_coords(map_name)
    for cid, (cu, cv) in enumerate(clearings):
        d2 = (u - cu) ** 2 + (v - cv) ** 2
        ring = (d2 <= 0.036 ** 2) & (d2 >= 0.026 ** 2)
        inner = d2 < 0.026 ** 2
        suit_col = np.array([[215.0, 95.0, 65.0], [230.0, 210.0, 85.0], [225.0, 145.0, 80.0]][cid % 3])
        img[inner] = suit_col
        img[ring] = np.array([45.0, 35.0, 25.0])

    if with_markers:
        for mu, mv in MARKER_CENTERS:
            du = np.abs(u - mu)
            dv = np.abs(v - mv)
            cheb = np.maximum(du, dv)
            outer_mask = cheb <= 0.036
            inner_mask = cheb <= 0.016
            img[outer_mask] = np.array([12.0, 12.0, 12.0])
            img[inner_mask] = np.array([250.0, 250.0, 250.0])

    return np.clip(img, 0, 255).astype(np.uint8)


def warp_perspective_image(
    board_img: np.ndarray,
    H_board_to_frame: np.ndarray,
    out_width: int = 480,
    out_height: int = 360,
    bg_color: tuple[int, int, int] = (20, 18, 16),
) -> np.ndarray:
    """Deforma prospetticamente `board_img` (coordinate canoniche `[0, 1]^2`) in un frame
    di dimensione `(out_height, out_width, 3)` secondo l'omografia `H_board_to_frame` con
    interpolazione bilineare."""
    bh, bw = board_img.shape[:2]
    yy, xx = np.mgrid[0:out_height, 0:out_width]
    frame_pts = np.stack([xx.ravel(), yy.ravel()], axis=-1).astype(np.float64)
    board_uv = image_to_board(H_board_to_frame, frame_pts)
    u = board_uv[:, 0].reshape(out_height, out_width)
    v = board_uv[:, 1].reshape(out_height, out_width)

    valid = (u >= 0.0) & (u <= 1.0) & (v >= 0.0) & (v <= 1.0)
    sx = np.clip(u * (bw - 1), 0.0, bw - 1.001)
    sy = np.clip(v * (bh - 1), 0.0, bh - 1.001)

    x0 = np.floor(sx).astype(np.int32)
    y0 = np.floor(sy).astype(np.int32)
    x1 = np.minimum(x0 + 1, bw - 1)
    y1 = np.minimum(y0 + 1, bh - 1)

    wx = (sx - x0)[..., None]
    wy = (sy - y0)[..., None]

    src_f = board_img.astype(np.float64)
    interp = (
        (1.0 - wy) * ((1.0 - wx) * src_f[y0, x0] + wx * src_f[y0, x1])
        + wy * ((1.0 - wx) * src_f[y1, x0] + wx * src_f[y1, x1])
    )

    out = np.empty((out_height, out_width, 3), dtype=np.uint8)
    out[:, :] = np.array(bg_color, dtype=np.uint8)
    out[valid] = np.clip(interp[valid], 0, 255).astype(np.uint8)
    return out


def _order_quad_corners(pts: np.ndarray) -> np.ndarray:
    """Ordina 4 vertici 2D in senso orario a partire da Top-Left: `(TL, TR, BR, BL)`."""
    center = np.mean(pts, axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    ordered = pts[np.argsort(angles)]
    tl_idx = int(np.argmin(ordered[:, 0] + ordered[:, 1]))
    return np.roll(ordered, -tl_idx, axis=0)


def _detect_corner_markers_with_score(frame: np.ndarray) -> tuple[np.ndarray, float]:
    """Rileva i 4 marker fiduciali concentrici d'angolo e restituisce `(corners_4x2, min_response)`."""
    gray = _to_gray(frame)
    h, w = gray.shape

    m_inner = _box_mean(gray, radius=2)
    m_outer = _box_mean(gray, radius=9)
    a_in = 5.0 * 5.0
    a_out = 19.0 * 19.0
    m_ring = (m_outer * a_out - m_inner * a_in) / (a_out - a_in)
    response = m_inner - m_ring

    margin = 10
    response[:margin, :] = -1e9
    response[h - margin:, :] = -1e9
    response[:, :margin] = -1e9
    response[:, w - margin:] = -1e9

    resp_work = response.copy()
    peaks: list[tuple[float, float]] = []
    peak_scores: list[float] = []
    nms_radius = max(20, min(h, w) // 12)

    for _ in range(4):
        flat_idx = int(np.argmax(resp_work))
        py, px = divmod(flat_idx, w)
        peak_scores.append(float(resp_work[py, px]))
        win_r = 5
        y0, y1 = max(0, py - win_r), min(h, py + win_r + 1)
        x0, x1 = max(0, px - win_r), min(w, px + win_r + 1)
        patch = gray[y0:y1, x0:x1]
        thresh = 0.5 * (float(np.max(patch)) + float(np.min(patch)))
        weights = np.maximum(0.0, patch - thresh) ** 2
        w_sum = float(np.sum(weights))
        if w_sum > 1e-6:
            yy_p, xx_p = np.mgrid[y0:y1, x0:x1]
            cx = float(np.sum(xx_p * weights) / w_sum)
            cy = float(np.sum(yy_p * weights) / w_sum)
        else:
            cx, cy = float(px), float(py)
        peaks.append((cx, cy))

        ny0, ny1 = max(0, py - nms_radius), min(h, py + nms_radius + 1)
        nx0, nx1 = max(0, px - nms_radius), min(w, px + nms_radius + 1)
        resp_work[ny0:ny1, nx0:nx1] = -1e9

    ordered = _order_quad_corners(np.array(peaks, dtype=np.float64))
    return ordered, float(min(peak_scores))


def detect_corner_markers(frame: np.ndarray) -> np.ndarray:
    """Rileva i 4 marker fiduciali concentrici d'angolo nel frame e restituisce le loro coordinate
    sub-pixel `(4, 2)` ordinate in senso orario: `(TL, TR, BR, BL)`."""
    corners, _ = _detect_corner_markers_with_score(frame)
    return corners


def detect_board_quad(frame: np.ndarray) -> np.ndarray:
    """Stima i 4 vertici esterni `(TL, TR, BR, BL)` della plancia nel frame per segmentazione
    rispetto al colore di sfondo del tavolo (usato come seed iniziale in assenza di marker)."""
    arr = np.asarray(frame, dtype=np.float64)
    if arr.ndim == 2:
        arr = arr[..., None]
    # Stima il colore dello sfondo dai 4 angoli del frame della fotocamera
    bg_samples = np.concatenate([
        arr[:6, :6].reshape(-1, arr.shape[2]),
        arr[:6, -6:].reshape(-1, arr.shape[2]),
        arr[-6:, :6].reshape(-1, arr.shape[2]),
        arr[-6:, -6:].reshape(-1, arr.shape[2]),
    ], axis=0)
    bg_color = np.median(bg_samples, axis=0)
    diff = np.linalg.norm(arr - bg_color[None, None, :], axis=-1)
    fg_mask = diff > 15.0

    ys, xs = np.nonzero(fg_mask)
    if len(xs) < 100:
        h, w = arr.shape[:2]
        return np.array([[0.0, 0.0], [w - 1.0, 0.0], [w - 1.0, h - 1.0], [0.0, h - 1.0]])

    pts = np.stack([xs, ys], axis=-1).astype(np.float64)
    center = np.mean(pts, axis=0)
    # Vertice 0: punto più lontano dal baricentro; Vertice 1: opposto lungo la diagonale massima
    p0 = pts[int(np.argmax(np.sum((pts - center) ** 2, axis=1)))]
    p1 = pts[int(np.argmax(np.sum((pts - p0) ** 2, axis=1)))]
    diag = p1 - p0
    # Vertici 2 e 3: massimi opposti della distanza orientata dalla diagonale p0 -> p1
    cross = (pts[:, 0] - p0[0]) * diag[1] - (pts[:, 1] - p0[1]) * diag[0]
    p2 = pts[int(np.argmax(cross))]
    p3 = pts[int(np.argmin(cross))]
    return _order_quad_corners(np.array([p0, p1, p2, p3], dtype=np.float64))


def _select_reference_keypoints(ref_gray: np.ndarray, grid_rows: int = 6, grid_cols: int = 6) -> np.ndarray:
    """Seleziona un keypoint ad alto gradiente per ciascuna cella di una griglia sulla plancia di riferimento.
    Restituisce le coordinate normalizzate `(K, 2)` in `(u, v) in [0, 1]^2`."""
    rh, rw = ref_gray.shape
    gx = np.zeros_like(ref_gray)
    gy = np.zeros_like(ref_gray)
    gx[:, 1:-1] = 0.5 * (ref_gray[:, 2:] - ref_gray[:, :-2])
    gy[1:-1, :] = 0.5 * (ref_gray[2:, :] - ref_gray[:-2, :])

    ixx = _box_mean(gx * gx, radius=3)
    iyy = _box_mean(gy * gy, radius=3)
    ixy = _box_mean(gx * gy, radius=3)
    trace = ixx + iyy
    det = ixx * iyy - ixy * ixy
    disc = np.maximum(0.0, 0.25 * trace * trace - det)
    score = 0.5 * trace - np.sqrt(disc)

    u_edges = np.linspace(0.08, 0.92, grid_cols + 1)
    v_edges = np.linspace(0.08, 0.92, grid_rows + 1)
    kps: list[tuple[float, float]] = []

    for r in range(grid_rows):
        y0 = int(v_edges[r] * rh)
        y1 = max(y0 + 1, int(v_edges[r + 1] * rh))
        for c in range(grid_cols):
            x0 = int(u_edges[c] * rw)
            x1 = max(x0 + 1, int(u_edges[c + 1] * rw))
            cell = score[y0:y1, x0:x1]
            idx = int(np.argmax(cell))
            cy, cx = divmod(idx, x1 - x0)
            kps.append(((x0 + cx) / float(rw - 1), (y0 + cy) / float(rh - 1)))

    return np.array(kps, dtype=np.float64)


def _refine_keypoints_ncc(
    ref_gray: np.ndarray,
    frame_gray: np.ndarray,
    H_init: np.ndarray,
    ref_kps_uv: np.ndarray,
    patch_radius: int = 6,
    search_radius: int = 8,
    min_ncc: float = 0.65,
) -> tuple[np.ndarray, np.ndarray]:
    """Raffina la posizione dei keypoint della plancia nel frame corrente deformando ciascuna
    patch di riferimento tramite `H_init` e cercando il massimo di correlazione incrociata
    normalizzata (NCC) con interpolazione sub-pixel parabolica."""
    rh, rw = ref_gray.shape
    fh, fw = frame_gray.shape
    H_inv = np.linalg.inv(H_init)

    pred_px = project_points(H_init, ref_kps_uv)
    p_offsets = np.arange(-patch_radius, patch_radius + 1)
    p_dy, p_dx = np.meshgrid(p_offsets, p_offsets, indexing="ij")
    p_dx_flat = p_dx.ravel()
    p_dy_flat = p_dy.ravel()

    matched_src: list[np.ndarray] = []
    matched_dst: list[np.ndarray] = []

    for uv, (px_f, py_f) in zip(ref_kps_uv, pred_px):
        px, py = int(round(px_f)), int(round(py_f))
        margin = patch_radius + search_radius + 2
        if px < margin or px >= fw - margin or py < margin or py >= fh - margin:
            continue

        sample_x = px_f + p_dx_flat
        sample_y = py_f + p_dy_flat
        sample_uv = project_points(H_inv, np.stack([sample_x, sample_y], axis=-1))
        su = np.clip(sample_uv[:, 0] * (rw - 1), 0.0, rw - 1.001)
        sv = np.clip(sample_uv[:, 1] * (rh - 1), 0.0, rh - 1.001)
        x0 = np.floor(su).astype(np.int32)
        y0 = np.floor(sv).astype(np.int32)
        wx = su - x0
        wy = sv - y0
        tpl = (
            (1.0 - wy) * ((1.0 - wx) * ref_gray[y0, x0] + wx * ref_gray[y0, x0 + 1])
            + wy * ((1.0 - wx) * ref_gray[y0 + 1, x0] + wx * ref_gray[y0 + 1, x0 + 1])
        )
        tpl = tpl - np.mean(tpl)
        tpl_norm = float(np.linalg.norm(tpl))
        if tpl_norm < 1e-3:
            continue
        tpl /= tpl_norm

        s_dim = 2 * search_radius + 1
        ncc_map = np.full((s_dim, s_dim), -1.0, dtype=np.float64)
        for iy, dy in enumerate(range(-search_radius, search_radius + 1)):
            cy = py + dy
            for ix, dx in enumerate(range(-search_radius, search_radius + 1)):
                cx = px + dx
                cand = frame_gray[
                    cy - patch_radius:cy + patch_radius + 1,
                    cx - patch_radius:cx + patch_radius + 1,
                ].ravel()
                cand_z = cand - np.mean(cand)
                c_norm = float(np.linalg.norm(cand_z))
                if c_norm > 1e-3:
                    ncc_map[iy, ix] = float(np.dot(tpl, cand_z) / c_norm)

        best_flat = int(np.argmax(ncc_map))
        by, bx = divmod(best_flat, s_dim)
        best_val = float(ncc_map[by, bx])
        if best_val < min_ncc:
            continue

        sub_dx = 0.0
        sub_dy = 0.0
        if 0 < bx < s_dim - 1:
            denom_x = 2.0 * (ncc_map[by, bx - 1] - 2.0 * best_val + ncc_map[by, bx + 1])
            if abs(denom_x) > 1e-9:
                sub_dx = float(np.clip((ncc_map[by, bx - 1] - ncc_map[by, bx + 1]) / denom_x, -0.5, 0.5))
        if 0 < by < s_dim - 1:
            denom_y = 2.0 * (ncc_map[by - 1, bx] - 2.0 * best_val + ncc_map[by + 1, bx])
            if abs(denom_y) > 1e-9:
                sub_dy = float(np.clip((ncc_map[by - 1, bx] - ncc_map[by + 1, bx]) / denom_y, -0.5, 0.5))

        refined_x = px + (bx - search_radius) + sub_dx
        refined_y = py + (by - search_radius) + sub_dy
        matched_src.append(uv)
        matched_dst.append(np.array([refined_x, refined_y], dtype=np.float64))

    if not matched_src:
        return np.empty((0, 2)), np.empty((0, 2))
    return np.array(matched_src, dtype=np.float64), np.array(matched_dst, dtype=np.float64)


def register_board_frame(
    frame: np.ndarray,
    map_name: str = "fall",
    mode: str = "auto",
    reference_image: np.ndarray | None = None,
    init_homography: np.ndarray | None = None,
    rng: np.random.Generator | None = None,
) -> RegistrationResult:
    """Registra la plancia in un singolo frame video (`mode`: `'markers'`, `'keypoints'`, o `'auto'`).

    - `'markers'`: rileva i 4 marker fiduciali d'angolo e calcola l'omografia DLT + raffinamento;
      se `reference_image` è fornita, raffina anche gli angoli con NCC sub-pixel.
    - `'keypoints'`: stima l'omografia iniziale (da `init_homography`, dai marker se presenti, o
      dal quadrilatero della plancia `detect_board_quad`) e raffina una griglia di 36 keypoint
      distribuiti sulla plancia in due stadi (coarse + fine) con NCC + RANSAC + LM.
    - `'auto'`: usa `'keypoints'` se `reference_image` è disponibile, altrimenti `'markers'`.
    """
    gen = rng if rng is not None else np.random.default_rng(0)
    effective_mode = mode
    if effective_mode == "auto":
        effective_mode = "keypoints" if reference_image is not None else "markers"

    frame_gray = _to_gray(frame)
    has_strong_markers = False

    if init_homography is not None:
        H_seed = np.asarray(init_homography, dtype=np.float64).copy()
    elif effective_mode == "markers":
        corners_px, marker_score = _detect_corner_markers_with_score(frame)
        has_strong_markers = marker_score >= 85.0
        H_seed = estimate_homography_dlt(MARKER_CENTERS, corners_px)
        H_seed = refine_homography_lm(H_seed, MARKER_CENTERS, corners_px)
    else:
        quad_px = detect_board_quad(frame)
        H_seed = estimate_homography_dlt(BOARD_UNIT_CORNERS, quad_px)

    if effective_mode == "markers" and reference_image is None:
        corners_px = detect_corner_markers(frame)
        reproj = float(np.mean(np.linalg.norm(project_points(H_seed, MARKER_CENTERS) - corners_px, axis=1)))
        return RegistrationResult(
            homography=H_seed,
            clearings_px=locate_clearings(H_seed, map_name),
            inliers=4,
            mean_reproj_error=reproj,
        )

    if reference_image is None:
        raise ValueError("La modalità 'keypoints' richiede reference_image")

    ref_gray = _to_gray(reference_image)

    if effective_mode == "markers":
        src_m, dst_m = _refine_keypoints_ncc(
            ref_gray, frame_gray, H_seed, MARKER_CENTERS, patch_radius=7, search_radius=6, min_ncc=0.5
        )
        if len(src_m) == 4:
            H_refined = refine_homography_lm(estimate_homography_dlt(src_m, dst_m), src_m, dst_m)
            err = float(np.mean(np.linalg.norm(project_points(H_refined, src_m) - dst_m, axis=1)))
            return RegistrationResult(
                homography=H_refined,
                clearings_px=locate_clearings(H_refined, map_name),
                inliers=4,
                mean_reproj_error=err,
            )

    grid_kps = _select_reference_keypoints(ref_gray, grid_rows=6, grid_cols=6)
    ref_kps = np.vstack([MARKER_CENTERS, grid_kps]) if has_strong_markers else grid_kps

    # Stadio 1 (coarse): raggio di ricerca più ampio se il seed viene dal quadrilatero senza marker
    coarse_radius = 8 if has_strong_markers else 14
    src_matched, dst_matched = _refine_keypoints_ncc(
        ref_gray, frame_gray, H_seed, ref_kps, patch_radius=7, search_radius=coarse_radius, min_ncc=0.55
    )
    if len(src_matched) >= 6:
        H_mid, inliers = estimate_homography_ransac(
            src_matched, dst_matched, threshold=3.5, max_iters=200, rng=gen
        )
        # Stadio 2 (fine): raffinamento sub-pixel stretto attorno a H_mid
        src_fine, dst_fine = _refine_keypoints_ncc(
            ref_gray, frame_gray, H_mid, ref_kps, patch_radius=6, search_radius=5, min_ncc=0.65
        )
        if len(src_fine) >= 6:
            H_final, inliers = estimate_homography_ransac(
                src_fine, dst_fine, threshold=2.0, max_iters=200, rng=gen
            )
            src_matched, dst_matched = src_fine, dst_fine
        else:
            H_final = H_mid
        inlier_errs = np.linalg.norm(project_points(H_final, src_matched[inliers]) - dst_matched[inliers], axis=1)
        mean_err = float(np.mean(inlier_errs)) if len(inlier_errs) > 0 else 0.0
        n_inliers = int(np.sum(inliers))
    else:
        H_final = H_seed
        mean_err = 0.0
        n_inliers = 4

    return RegistrationResult(
        homography=H_final,
        clearings_px=locate_clearings(H_final, map_name),
        inliers=n_inliers,
        mean_reproj_error=mean_err,
    )


def _reference_has_markers(ref_gray: np.ndarray) -> bool:
    """Verifica se l'immagine di riferimento contiene i 4 marker fiduciali concentrici in MARKER_CENTERS."""
    rh, rw = ref_gray.shape
    for mu, mv in MARKER_CENTERS:
        cx, cy = int(round(mu * (rw - 1))), int(round(mv * (rh - 1)))
        inner = ref_gray[max(0, cy - 2):min(rh, cy + 3), max(0, cx - 2):min(rw, cx + 3)]
        outer = ref_gray[max(0, cy - 9):min(rh, cy + 10), max(0, cx - 9):min(rw, cx + 10)]
        if inner.size == 0 or outer.size <= inner.size:
            return False
        m_in = float(np.mean(inner))
        m_ring = float((np.sum(outer) - np.sum(inner)) / (outer.size - inner.size))
        if m_in - m_ring < 120.0:
            return False
    return True


class HandheldBoardTracker:
    """Tracker per sequenze video tenute in mano (T5.1).

    Funziona sia con marker d'angolo sia senza marker (usando keypoint della plancia e la
    predizione dal frame precedente), resistendo alle occlusioni parziali e al movimento."""

    def __init__(
        self,
        map_name: str = "fall",
        reference_image: np.ndarray | None = None,
        rng: np.random.Generator | None = None,
    ) -> None:
        self.map_name = map_name
        self.reference_image = reference_image
        self.rng = rng if rng is not None else np.random.default_rng(0)
        self.last_homography: np.ndarray | None = None
        self._ref_gray: np.ndarray | None = (
            _to_gray(reference_image) if reference_image is not None else None
        )
        self._has_markers: bool = (
            _reference_has_markers(self._ref_gray) if self._ref_gray is not None else True
        )
        self._grid_kps: np.ndarray | None = (
            _select_reference_keypoints(self._ref_gray, 6, 6)
            if self._ref_gray is not None
            else None
        )

    def update(self, frame: np.ndarray) -> RegistrationResult:
        """Processa il frame successivo del video e restituisce l'omografia e i centri delle 12 radure."""
        if self._has_markers:
            corners_px = detect_corner_markers(frame)
            H_init = refine_homography_lm(
                estimate_homography_dlt(MARKER_CENTERS, corners_px), MARKER_CENTERS, corners_px
            )
        else:
            quad_px = detect_board_quad(frame)
            H_init = estimate_homography_dlt(BOARD_UNIT_CORNERS, quad_px)

        if self._ref_gray is not None and self._grid_kps is not None:
            frame_gray = _to_gray(frame)
            ref_kps = np.vstack([MARKER_CENTERS, self._grid_kps]) if self._has_markers else self._grid_kps
            s_rad = 7 if self._has_markers else 14
            src_m, dst_m = _refine_keypoints_ncc(
                self._ref_gray,
                frame_gray,
                H_init,
                ref_kps,
                patch_radius=6,
                search_radius=s_rad,
                min_ncc=0.60,
            )
            if len(src_m) >= 6:
                H_mid, inliers = estimate_homography_ransac(
                    src_m, dst_m, threshold=3.0, max_iters=200, rng=self.rng
                )
                if not self._has_markers:
                    src_f, dst_f = _refine_keypoints_ncc(
                        self._ref_gray, frame_gray, H_mid, ref_kps, patch_radius=6, search_radius=5, min_ncc=0.65
                    )
                    if len(src_f) >= 6:
                        H_mid, inliers = estimate_homography_ransac(
                            src_f, dst_f, threshold=2.0, max_iters=200, rng=self.rng
                        )
                        src_m, dst_m = src_f, dst_f
                errs = np.linalg.norm(project_points(H_mid, src_m[inliers]) - dst_m[inliers], axis=1)
                res = RegistrationResult(
                    homography=H_mid,
                    clearings_px=locate_clearings(H_mid, self.map_name),
                    inliers=int(np.sum(inliers)),
                    mean_reproj_error=float(np.mean(errs)) if len(errs) > 0 else 0.0,
                )
                self.last_homography = H_mid
                return res

        self.last_homography = H_init
        return RegistrationResult(
            homography=H_init,
            clearings_px=locate_clearings(H_init, self.map_name),
            inliers=4,
            mean_reproj_error=0.0,
        )
