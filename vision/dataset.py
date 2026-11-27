"""Dataset ibrido per il rilevamento dei pezzi di Root (T5.2):
1. Immagini sintetiche dai modelli 3D del gioco digitale (`game/Root/.../*.bundle`, Mesh ClassID 43);
2. Immagini da scansioni/foto reali della plancia e dei segnalini fisici (`docs/Root PNP...pdf` o foto esterne).

Esporta in formato standard YOLO (`images/{train,val}/*.ppm`, `labels/{train,val}/*.txt`, `dataset.yaml`)
più `annotations.jsonl` con omografia e conteggio dei pezzi per radura (`0..11`).
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import struct
from typing import Any

import numpy as np

from vision.board import (
    get_clearing_coords,
    project_points,
    render_synthetic_board,
    warp_perspective_image,
)

ROOT = Path(__file__).resolve().parent.parent


def resolve_repo_root(start: Path | None = None) -> Path:
    """Ricava la radice del repository dalla posizione del file (seguendo `.git` nei worktree)."""
    root = (start or Path(__file__)).resolve().parent.parent
    git_entry = root / ".git"
    if git_entry.is_file():
        text = git_entry.read_text(encoding="utf-8").strip()
        if text.startswith("gitdir:"):
            gitdir = (root / text.split(":", 1)[1].strip()).resolve()
            if gitdir.parent.name == "worktrees" and gitdir.parent.parent.name == ".git":
                return gitdir.parent.parent.parent
    return root


REPO_ROOT = resolve_repo_root()

# Classi di pezzi per YOLO (T5.2 / T5.3): guerrieri, edifici e segnalini per fazione + elementi mappa
PIECE_CLASSES: list[str] = [
    "marquise_warrior",
    "marquise_sawmill",
    "marquise_workshop",
    "marquise_recruiter",
    "marquise_keep",
    "marquise_wood",
    "eyrie_warrior",
    "eyrie_roost",
    "alliance_warrior",
    "alliance_base",
    "alliance_sympathy",
    "vagabond_pawn",
    "lizard_warrior",
    "lizard_garden",
    "riverfolk_warrior",
    "riverfolk_tradepost",
    "duchy_warrior",
    "duchy_citadel",
    "duchy_market",
    "duchy_tunnel",
    "corvid_warrior",
    "corvid_plot",
    "keepers_warrior",
    "keepers_waystation",
    "ruin",
    "tower",
    "ferry",
]

CLASS_TO_ID: dict[str, int] = {name: i for i, name in enumerate(PIECE_CLASSES)}

# Colori caratteristici RGB per ciascuna classe di pezzo (in linea con i pezzi fisici e digitali)
PIECE_COLORS: dict[str, tuple[int, int, int]] = {
    "marquise_warrior": (228, 108, 36),
    "marquise_sawmill": (215, 92, 30),
    "marquise_workshop": (200, 82, 26),
    "marquise_recruiter": (235, 120, 48),
    "marquise_keep": (185, 65, 25),
    "marquise_wood": (145, 88, 42),
    "eyrie_warrior": (48, 108, 205),
    "eyrie_roost": (38, 92, 185),
    "alliance_warrior": (68, 175, 72),
    "alliance_base": (52, 152, 58),
    "alliance_sympathy": (85, 195, 82),
    "vagabond_pawn": (115, 118, 124),
    "lizard_warrior": (235, 215, 55),
    "lizard_garden": (218, 195, 42),
    "riverfolk_warrior": (58, 188, 195),
    "riverfolk_tradepost": (48, 168, 175),
    "duchy_warrior": (168, 124, 92),
    "duchy_citadel": (148, 105, 76),
    "duchy_market": (182, 138, 102),
    "duchy_tunnel": (132, 95, 68),
    "corvid_warrior": (128, 72, 168),
    "corvid_plot": (112, 58, 152),
    "keepers_warrior": (175, 182, 192),
    "keepers_waystation": (155, 162, 174),
    "ruin": (142, 138, 132),
    "tower": (165, 148, 135),
    "ferry": (138, 96, 54),
}

# Mappa classe -> (bundle Unity in StreamingAssets, nome oggetto Mesh ClassID 43),
# oppure None quando nel gioco digitale non esiste una singola Mesh 3D dedicata del pezzo:
# - `lizard_garden`: usa la texture 2D `T_bldg_LizardGarden` e sub-mesh decorative (`Leaves`, `Roots`, `Flowerbud`);
# - `riverfolk_tradepost`: assembla il prefab `P_TradingPost` da primitive (`Cube`, `Cylinder`) + `Oar`/`Spear`/`Flag`.
UNITY_MESH_SOURCES: dict[str, tuple[str, str] | None] = {
    "marquise_warrior": ("marquise_assets_all.bundle", "msh_body"),
    "marquise_sawmill": ("sawmill_assets_all.bundle", "SawmillBuilding"),
    "marquise_workshop": ("workshop_assets_all.bundle", "Workshop"),
    "marquise_recruiter": ("recruiter_assets_all.bundle", "Office"),
    "marquise_keep": ("marquise_assets_all.bundle", "msh_keep"),
    "marquise_wood": ("marquise_assets_all.bundle", "Log"),
    "eyrie_warrior": ("eyriecharacter_assets_all.bundle", "msh_Finch"),
    "eyrie_roost": ("roost_assets_all.bundle", "mshRoost"),
    "alliance_warrior": ("alliancecharacter_assets_all.bundle", "msh_Rabbit"),
    "alliance_base": ("alliance_assets_all.bundle", "Msh_Base"),
    "alliance_sympathy": ("alliancecharacter_assets_all.bundle", "msh_SympathyMouse"),
    "vagabond_pawn": ("vagabondcharacter_assets_all.bundle", "vaga_body"),
    "lizard_warrior": ("lizardcharacter_assets_all.bundle", "Liz:msh_lizard"),
    "lizard_garden": None,
    "riverfolk_warrior": ("riverfolkcharacter_assets_all.bundle", "msh_Otter"),
    "riverfolk_tradepost": None,
    "duchy_warrior": ("duchy_assets_all.bundle", "msh_DuchyBody"),
    "duchy_citadel": ("duchycitadel_assets_all_ed87628ac0cf67d1092228568ca2b578.bundle", "msh_bldg_DuchyCitadel"),
    "duchy_market": ("duchy_assets_all.bundle", "msh_bldg_DuchyMarket"),
    "duchy_tunnel": ("duchytunnel_assets_all_34376277be4d5b61668c755817ad0b3d.bundle", "msh_bldg_DuchyTunnel"),
    "corvid_warrior": ("corvid_assets_all.bundle", "msh_Corvid"),
    "corvid_plot": ("corvid_assets_all.bundle", "msh_Plot"),
    "keepers_warrior": ("keepers_assets_all.bundle", "msh_KeeperBody"),
    "keepers_waystation": ("keepers_assets_all.bundle", "msh_KeepersWaystationBase"),
    "ruin": ("playmat_assets_all.bundle", "Ruins"),
    "tower": ("tower_assets_all.bundle", "msh_bldg_MountainTower"),
    "ferry": ("ferry_assets_all.bundle", "msh_LakeMap_Ferry"),
}

_FMT_SIZE: dict[int, int] = {0: 4, 1: 2, 2: 1, 3: 1, 4: 2, 5: 2, 6: 1, 7: 1, 8: 2, 9: 2, 10: 4, 11: 4}


@dataclass
class Mesh3D:
    """Modello 3D triangolato di un pezzo di gioco."""
    name: str
    vertices: np.ndarray        # (V, 3) float32
    triangles: np.ndarray       # (T, 3) int32
    base_color: tuple[int, int, int]
    from_unity_bundle: bool


def save_ppm(path: Path, img: np.ndarray) -> None:
    """Salva un array RGB uint8 `(H, W, 3)` in formato binario PPM (P6)."""
    h, w = img.shape[:2]
    header = f"P6\n{w} {h}\n255\n".encode("ascii")
    path.write_bytes(header + np.ascontiguousarray(img[:, :, :3], dtype=np.uint8).tobytes())


def load_ppm(path: Path) -> np.ndarray:
    """Carica un file PPM binario (P6) in un array RGB uint8 `(H, W, 3)`."""
    data = path.read_bytes()
    parts = data.split(b"\n", 3)
    w, h = (int(x) for x in parts[1].split())
    pixels = np.frombuffer(parts[3], dtype=np.uint8, count=h * w * 3)
    return pixels.reshape(h, w, 3).copy()


def _lz4_decompress(src: bytes, uncompressed_size: int) -> bytes:
    """Decompressore LZ4 block in puro Python per i blocchi UnityFS (`comp=2,3`)."""
    dst = bytearray()
    i, n = 0, len(src)
    while i < n and len(dst) < uncompressed_size:
        token = src[i]
        i += 1
        lit_len = token >> 4
        if lit_len == 15:
            while i < n:
                b = src[i]
                i += 1
                lit_len += b
                if b != 255:
                    break
        dst.extend(src[i:i + lit_len])
        i += lit_len
        if i >= n or len(dst) >= uncompressed_size:
            break
        offset = src[i] | (src[i + 1] << 8)
        i += 2
        match_len = (token & 0x0F) + 4
        if match_len == 19:
            while i < n:
                b = src[i]
                i += 1
                match_len += b
                if b != 255:
                    break
        start = len(dst) - offset
        for j in range(match_len):
            dst.append(dst[start + j])
    return bytes(dst)


def _read_unityfs_cab(bundle_path: Path) -> tuple[bytes, bytes]:
    """Decomprime un AssetBundle UnityFS e restituisce `(cab_bytes, res_stream_bytes)`."""
    data = bundle_path.read_bytes()
    pos = data.find(b"\x00") + 1
    ver = struct.unpack_from(">I", data, pos)[0]
    pos += 4
    pos = data.find(b"\x00", pos) + 1
    pos = data.find(b"\x00", pos) + 1
    _, csize, usize, flags = struct.unpack_from(">qIII", data, pos)
    pos += 20
    if ver >= 7:
        pos = (pos + 15) & ~15
    info = _lz4_decompress(data[pos:pos + csize], usize)
    pos += csize
    num_blocks = struct.unpack_from(">I", info, 16)[0]
    bpos = 20
    blocks = [struct.unpack_from(">IIH", info, bpos + 10 * k) for k in range(num_blocks)]
    bpos += 10 * num_blocks
    num_nodes = struct.unpack_from(">I", info, bpos)[0]
    bpos += 4
    nodes: list[tuple[str, int, int]] = []
    for _ in range(num_nodes):
        noff, nsize, _ = struct.unpack_from(">qqI", info, bpos)
        bpos += 20
        end = info.find(b"\x00", bpos)
        npath = info[bpos:end].decode()
        bpos = end + 1
        nodes.append((npath, noff, nsize))
    if flags & 0x200:
        pos = (pos + 15) & ~15
    raw = bytearray()
    for bu, bc, bf in blocks:
        chunk = data[pos:pos + bc]
        pos += bc
        raw.extend(_lz4_decompress(chunk, bu) if (bf & 0x3F) in (2, 3) else chunk)
    raw_bytes = bytes(raw)
    cab = raw_bytes[nodes[0][1]:nodes[0][1] + nodes[0][2]]
    res = raw_bytes[nodes[1][1]:nodes[1][1] + nodes[1][2]] if len(nodes) > 1 else b""
    return cab, res


def _extract_unity_mesh(bundle_path: Path, target_name: str) -> tuple[np.ndarray, np.ndarray]:
    """Estrae `(vertices, triangles)` di un oggetto `Mesh` (ClassID 43) da un bundle Unity."""
    cab, res_data = _read_unityfs_cab(bundle_path)
    _, _, doff = struct.unpack_from(">Iqq", cab, 20)
    pos = cab.find(b"\x00", 48) + 1
    _, has_tt, n_types = struct.unpack_from("<iBi", cab, pos)
    pos += 9
    types: list[int] = []
    for _ in range(n_types):
        cid, _, st_idx = struct.unpack_from("<iBh", cab, pos)
        pos += 7
        if cid == 114 or st_idx >= 0:
            pos += 16
        pos += 16
        if has_tt:
            nnodes, sbuf_len = struct.unpack_from("<ii", cab, pos)
            pos += 8 + nnodes * 32 + sbuf_len
            ndep = struct.unpack_from("<i", cab, pos)[0]
            pos += 4 + ndep * 4
        types.append(cid)
    n_objs = struct.unpack_from("<i", cab, pos)[0]
    pos += 4
    for _ in range(n_objs):
        pos = (pos + 3) & ~3
        _, bstart, bsize, tid = struct.unpack_from("<qQII", cab, pos)
        pos += 24
        if types[tid] != 43:
            continue
        odata = cab[doff + bstart:doff + bstart + bsize]
        p = 0
        n = struct.unpack_from("<I", odata, p)[0]
        p += 4
        name = odata[p:p + n].decode("utf-8", "replace")
        p = (p + n + 3) & ~3
        if name != target_name:
            continue
        n_sub = struct.unpack_from("<I", odata, p)[0]
        p += 4 + n_sub * 48
        n_sv = struct.unpack_from("<I", odata, p)[0]
        p += 4 + n_sv * 40
        n_sh = struct.unpack_from("<I", odata, p)[0]
        p += 4 + n_sh * 16
        n_ch = struct.unpack_from("<I", odata, p)[0]
        p += 4
        for _ in range(n_ch):
            sn = struct.unpack_from("<I", odata, p)[0]
            p = ((p + 4 + sn + 3) & ~3) + 12
        n_fw = struct.unpack_from("<I", odata, p)[0]
        p += 4 + n_fw * 4
        n_bp = struct.unpack_from("<I", odata, p)[0]
        p += 4 + n_bp * 64
        n_bh = struct.unpack_from("<I", odata, p)[0]
        p += 4 + n_bh * 4 + 4
        n_ba = struct.unpack_from("<I", odata, p)[0]
        p += 4 + n_ba * 24
        n_vw = struct.unpack_from("<I", odata, p)[0]
        p += 4 + n_vw * 4 + 4
        idx_fmt = struct.unpack_from("<I", odata, p)[0]
        p += 4
        ib_len = struct.unpack_from("<I", odata, p)[0]
        p += 4
        ib = odata[p:p + ib_len]
        p = (p + ib_len + 3) & ~3
        vc = struct.unpack_from("<I", odata, p)[0]
        p += 4
        n_vch = struct.unpack_from("<I", odata, p)[0]
        p += 4
        chs = [struct.unpack_from("<BBBB", odata, p + 4 * k) for k in range(n_vch)]
        p += 4 * n_vch
        vd_len = struct.unpack_from("<I", odata, p)[0]
        p += 4
        vd = odata[p:p + vd_len]
        if len(vd) == 0 and len(res_data) > 0:
            for back in range(16, min(120, len(odata)), 4):
                plen = struct.unpack_from("<I", odata, len(odata) - back)[0]
                if 4 <= plen <= back - 4 and odata[len(odata) - back + 4:len(odata) - back + 8] == b"arch":
                    s_off, s_size = struct.unpack_from("<QI", odata, len(odata) - back - 12)
                    vd = res_data[s_off:s_off + s_size]
                    break
        s0_chs = [c for c in chs if c[0] == 0 and (c[3] & 0xF) > 0]
        stride = max(c[1] + _FMT_SIZE.get(c[2], 4) * (c[3] & 0xF) for c in s0_chs)
        raw_s0 = np.frombuffer(vd, dtype=np.uint8, count=vc * stride).reshape(vc, stride)
        verts = np.frombuffer(raw_s0[:, :12].tobytes(), dtype=np.float32).reshape(vc, 3).copy()
        tris = np.frombuffer(ib, dtype=np.uint16 if idx_fmt == 0 else np.uint32).reshape(-1, 3).astype(np.int32)
        return verts, tris
    raise ValueError(f"Mesh {target_name!r} non trovata in {bundle_path}")


def _make_procedural_mesh(cls_name: str) -> tuple[np.ndarray, np.ndarray]:
    """Genera una mesh 3D estrusa di fallback (meeple sagomato, edificio quadrato o disco segnalino)."""
    if any(k in cls_name for k in ("wood", "sympathy", "tradepost", "tunnel", "plot")):
        # Cilindro basso a 12 facce (segnalino rotondo)
        angles = np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False)
        ring_b = np.stack([0.38 * np.cos(angles), np.zeros(12), 0.38 * np.sin(angles)], axis=-1)
        ring_t = np.stack([0.38 * np.cos(angles), np.full(12, 0.22), 0.38 * np.sin(angles)], axis=-1)
        centers = np.array([[0.0, 0.0, 0.0], [0.0, 0.22, 0.0]])
        verts = np.vstack([ring_b, ring_t, centers]).astype(np.float32)
        tris: list[list[int]] = []
        for i in range(12):
            j = (i + 1) % 12
            tris.extend([[i, j, 12 + j], [i, 12 + j, 12 + i], [24, j, i], [25, 12 + i, 12 + j]])
        return verts, np.array(tris, dtype=np.int32)

    if any(k in cls_name for k in ("warrior", "pawn")):
        # Silhouette 3D meeple estrusa con orecchie/testa
        prof = np.array([
            [-0.30, 0.00], [0.30, 0.00], [0.34, 0.38], [0.22, 0.54],
            [0.28, 0.85], [0.10, 0.72], [-0.10, 0.72], [-0.28, 0.85],
            [-0.22, 0.54], [-0.34, 0.38],
        ], dtype=np.float32)
        n = len(prof)
        front = np.hstack([prof, np.full((n, 1), 0.14, dtype=np.float32)])
        back = np.hstack([prof, np.full((n, 1), -0.14, dtype=np.float32)])
        c_f = np.array([[0.0, 0.42, 0.14]], dtype=np.float32)
        c_b = np.array([[0.0, 0.42, -0.14]], dtype=np.float32)
        verts = np.vstack([front, back, c_f, c_b])
        tris = []
        for i in range(n):
            j = (i + 1) % n
            tris.extend([[i, j, n + j], [i, n + j, n + i], [2 * n, i, j], [2 * n + 1, n + j, n + i]])
        return verts, np.array(tris, dtype=np.int32)

    # Edificio / tessera prismatica con tetto spiovente
    verts = np.array([
        [-0.36, 0.0, -0.36], [0.36, 0.0, -0.36], [0.36, 0.0, 0.36], [-0.36, 0.0, 0.36],
        [-0.36, 0.38, -0.36], [0.36, 0.38, -0.36], [0.36, 0.38, 0.36], [-0.36, 0.38, 0.36],
        [0.0, 0.58, -0.36], [0.0, 0.58, 0.36],
    ], dtype=np.float32)
    tris = np.array([
        [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
        [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7],
        [4, 5, 8], [7, 9, 6], [4, 8, 9], [4, 9, 7], [5, 6, 9], [5, 9, 8],
    ], dtype=np.int32)
    return verts, tris


_CACHED_MESHES: dict[Path | None, dict[str, Mesh3D]] = {}


def _find_bundle_dir(game_dir: Path | None = None) -> Path | None:
    """Individua la cartella `StandaloneWindows64` dei bundle Unity da `game_dir` o dal repo."""
    rel = Path("Root") / "Root_Data" / "StreamingAssets" / "aa" / "StandaloneWindows64"
    candidates: list[Path] = []
    if game_dir is not None:
        gd = Path(game_dir)
        candidates.extend([gd, gd / rel, gd / "game" / rel])
    else:
        candidates.extend([ROOT / "game" / rel, REPO_ROOT / "game" / rel])
    return next((d.resolve() for d in candidates if d.is_dir()), None)


def load_piece_3d_meshes(game_dir: Path | None = None) -> dict[str, Mesh3D]:
    """Carica le mesh 3D di tutte le classi di pezzi dai bundle Unity di `game/Root`
    (con fallback procedurale se i bundle non sono presenti in locale)."""
    bdir = _find_bundle_dir(game_dir)
    if bdir in _CACHED_MESHES:
        return _CACHED_MESHES[bdir]

    out: dict[str, Mesh3D] = {}
    for cls_name in PIECE_CLASSES:
        color = PIECE_COLORS[cls_name]
        source = UNITY_MESH_SOURCES[cls_name]
        loaded = False
        if source is not None and bdir is not None:
            bname, mname = source
            if (bdir / bname).is_file():
                try:
                    verts, tris = _extract_unity_mesh(bdir / bname, mname)
                    out[cls_name] = Mesh3D(mname, verts, tris, color, True)
                    loaded = True
                except Exception:
                    loaded = False
        if not loaded:
            verts, tris = _make_procedural_mesh(cls_name)
            out[cls_name] = Mesh3D(f"procedural:{cls_name}", verts, tris, color, False)

    _CACHED_MESHES[bdir] = out
    return out


def render_mesh_rgba(
    mesh: Mesh3D,
    size: int = 44,
    yaw: float = 0.4,
    pitch: float = 0.65,
    light_azimuth: float = 0.5,
) -> np.ndarray:
    """Renderizza un modello `Mesh3D` in uno sprite RGBA `(size, size, 4)` con shading di Lambert
    e ombra proiettata sul piano della plancia."""
    verts = mesh.vertices
    tris = mesh.triangles
    vmin, vmax = verts.min(axis=0), verts.max(axis=0)
    center = 0.5 * (vmin + vmax)
    scale = 0.76 / max(float(np.max(vmax - vmin)), 1e-6)
    v = (verts - center) * scale

    cy, sy = float(np.cos(yaw)), float(np.sin(yaw))
    cp, sp = float(np.cos(pitch)), float(np.sin(pitch))
    ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, -cp, -sp], [0.0, sp, -cp]], dtype=np.float64)
    vr = v @ ry.T @ rx.T

    t_verts = vr[tris]
    v0, v1, v2 = t_verts[:, 0], t_verts[:, 1], t_verts[:, 2]
    normals = np.cross(v1 - v0, v2 - v0)
    n_len = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = normals / np.maximum(n_len, 1e-9)

    mean_z = np.mean(t_verts[:, :, 2], axis=1)
    order = np.argsort(mean_z)
    t_verts = t_verts[order]
    normals = normals[order]

    lx, ly = float(np.cos(light_azimuth)) * 0.6, float(np.sin(light_azimuth)) * 0.6
    light = np.array([lx, -0.55, 0.72], dtype=np.float64)
    light /= np.linalg.norm(light)
    diffuse = np.abs(normals @ light)
    intensity = np.clip(0.38 + 0.62 * diffuse, 0.22, 1.08)

    px = (t_verts[:, :, 0] + 0.5) * (size - 1)
    py = (t_verts[:, :, 1] + 0.5) * (size - 1)

    img = np.zeros((size, size, 4), dtype=np.uint8)
    bcol = np.array(mesh.base_color, dtype=np.float64)

    # Ombra morbida sotto la base del pezzo
    yy, xx = np.mgrid[0:size, 0:size]
    sh_mask = ((xx - size * 0.53) / (size * 0.28)) ** 2 + ((yy - size * 0.64) / (size * 0.20)) ** 2 <= 1.0
    img[sh_mask, 3] = 80

    x_min = np.maximum(0, np.floor(px.min(axis=1)).astype(int))
    x_max = np.minimum(size - 1, np.ceil(px.max(axis=1)).astype(int))
    y_min = np.maximum(0, np.floor(py.min(axis=1)).astype(int))
    y_max = np.minimum(size - 1, np.ceil(py.max(axis=1)).astype(int))

    for i in range(len(t_verts)):
        x0, x1, y0, y1 = x_min[i], x_max[i], y_min[i], y_max[i]
        if x0 > x1 or y0 > y1:
            continue
        ax, ay = px[i, 0], py[i, 0]
        bx, by = px[i, 1], py[i, 1]
        cx, cy = px[i, 2], py[i, 2]
        denom = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(denom) < 1e-4:
            continue
        gy, gx = np.mgrid[y0:y1 + 1, x0:x1 + 1]
        w0 = ((by - cy) * (gx - cx) + (cx - bx) * (gy - cy)) / denom
        w1 = ((cy - ay) * (gx - cx) + (ax - cx) * (gy - cy)) / denom
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if np.any(inside):
            col = np.clip(bcol * intensity[i], 0, 255).astype(np.uint8)
            patch = img[y0:y1 + 1, x0:x1 + 1]
            patch[inside, :3] = col
            patch[inside, 3] = 255
    return img


def render_tabletop_token_rgba(cls_name: str, size: int = 38, angle: float = 0.0) -> np.ndarray:
    """Renderizza un pezzo fisico da tavolo (tassello quadrato in cartone, dischetto o meeple in legno)
    con bordo smussato, rilievo 3D e icona interna ad alto contrasto."""
    img = np.zeros((size, size, 4), dtype=np.uint8)
    yy, xx = np.mgrid[0:size, 0:size]
    cx, cy = (size - 1) * 0.5, (size - 1) * 0.5
    ca, sa = float(np.cos(angle)), float(np.sin(angle))
    rx = ((xx - cx) * ca + (yy - cy) * sa) / (size * 0.34)
    ry = (-(xx - cx) * sa + (yy - cy) * ca) / (size * 0.34)

    col = np.array(PIECE_COLORS[cls_name], dtype=np.float64)

    # Ombra di spessore del pezzo fisico sul tavolo
    sh_rx = ((xx - cx - 2.0) * ca + (yy - cy - 2.5) * sa) / (size * 0.35)
    sh_ry = (-(xx - cx - 2.0) * sa + (yy - cy - 2.5) * ca) / (size * 0.35)
    if any(k in cls_name for k in ("wood", "sympathy", "tradepost", "tunnel", "plot")):
        sh_mask = (sh_rx ** 2 + sh_ry ** 2) <= 1.05
        fg_mask = (rx ** 2 + ry ** 2) <= 1.0
        rim_mask = ((rx ** 2 + ry ** 2) <= 1.0) & ((rx ** 2 + ry ** 2) >= 0.76)
        icon_mask = (np.abs(rx) <= 0.42) & (np.abs(ry) <= 0.42)
    elif any(k in cls_name for k in ("warrior", "pawn")):
        # Sagoma meeple in legno verniciato
        body = (np.abs(rx) <= 0.72) & (ry >= -0.25) & (ry <= 0.85)
        head = (rx ** 2 + (ry + 0.45) ** 2) <= 0.34 ** 2
        ear_l = ((rx + 0.28) ** 2 + (ry + 0.78) ** 2) <= 0.16 ** 2
        ear_r = ((rx - 0.28) ** 2 + (ry + 0.78) ** 2) <= 0.16 ** 2
        fg_mask = body | head | ear_l | ear_r
        sh_mask = np.roll(np.roll(fg_mask, 2, axis=0), 2, axis=1)
        rim_mask = fg_mask & ~((np.abs(rx) <= 0.56) & (ry >= -0.15) & (ry <= 0.70))
        icon_mask = ((rx + 0.16) ** 2 + (ry + 0.45) ** 2 <= 0.08 ** 2) | (
            (rx - 0.16) ** 2 + (ry + 0.45) ** 2 <= 0.08 ** 2
        )
    else:
        # Tassello edificio quadrato con angoli arrotondati (stile countersheet PNP)
        p_norm = np.maximum(np.abs(rx), np.abs(ry))
        sh_mask = np.maximum(np.abs(sh_rx), np.abs(sh_ry)) <= 1.04
        fg_mask = p_norm <= 1.0
        rim_mask = (p_norm <= 1.0) & (p_norm >= 0.82)
        icon_mask = (rx ** 2 + ry ** 2) <= 0.48 ** 2

    img[sh_mask, 3] = 95
    # Gradiente di illuminazione legno/cartone
    shade = np.clip(1.0 - 0.18 * (rx + ry), 0.78, 1.15)[..., None]
    rgb = np.clip(col[None, None, :] * shade, 0, 255).astype(np.uint8)
    img[fg_mask, :3] = rgb[fg_mask]
    img[fg_mask, 3] = 255
    img[rim_mask, :3] = np.clip(col * 0.72, 0, 255).astype(np.uint8)
    img[icon_mask, :3] = np.array([245, 240, 228], dtype=np.uint8)
    return img


def build_sprite_bank(
    views_per_class: int = 6,
    game_dir: Path | None = None,
) -> dict[str, dict[str, list[np.ndarray]]]:
    """Pre-renderizza una banca di sprite RGBA 3D (dai modelli Unity) e fisici (da tavolo) per ogni classe."""
    meshes = load_piece_3d_meshes(game_dir=game_dir)
    bank: dict[str, dict[str, list[np.ndarray]]] = {"synthetic_3d": {}, "real_tabletop": {}}
    yaws = np.linspace(0.15, 2.0 * np.pi - 0.35, views_per_class)
    pitches = np.linspace(0.50, 0.88, views_per_class)

    for idx, cls_name in enumerate(PIECE_CLASSES):
        mesh = meshes[cls_name]
        s3d_list: list[np.ndarray] = []
        tbl_list: list[np.ndarray] = []
        for v_i in range(views_per_class):
            yaw = float(yaws[v_i] + 0.1 * idx)
            pitch = float(pitches[(v_i + idx) % views_per_class])
            s3d_list.append(render_mesh_rgba(mesh, size=40, yaw=yaw, pitch=pitch, light_azimuth=yaw * 0.5))
            tbl_list.append(render_tabletop_token_rgba(cls_name, size=36, angle=yaw))
        bank["synthetic_3d"][cls_name] = s3d_list
        bank["real_tabletop"][cls_name] = tbl_list
    return bank


def _composite_sprite(
    canvas: np.ndarray,
    sprite_rgba: np.ndarray,
    cx: int,
    cy: int,
    scale: float = 1.0,
) -> tuple[int, int, int, int] | None:
    """Incolla `sprite_rgba` centrato in `(cx, cy)` su `canvas` e restituisce la bbox `(x0, y0, x1, y1)`."""
    ch, cw = canvas.shape[:2]
    sh, sw = sprite_rgba.shape[:2]
    if abs(scale - 1.0) > 0.05:
        nh = max(10, int(round(sh * scale)))
        nw = max(10, int(round(sw * scale)))
        yi = np.clip((np.arange(nh) * sh // nh), 0, sh - 1)
        xi = np.clip((np.arange(nw) * sw // nw), 0, sw - 1)
        sprite_rgba = sprite_rgba[np.ix_(yi, xi)]
        sh, sw = nh, nw

    fg_y, fg_x = np.nonzero(sprite_rgba[:, :, 3] > 180)
    if len(fg_x) == 0:
        return None

    x_start = cx - sw // 2
    y_start = cy - sh // 2
    x0_c = max(0, x_start)
    y0_c = max(0, y_start)
    x1_c = min(cw, x_start + sw)
    y1_c = min(ch, y_start + sh)
    if x1_c <= x0_c or y1_c <= y0_c:
        return None

    sx0 = x0_c - x_start
    sy0 = y0_c - y_start
    sx1 = sx0 + (x1_c - x0_c)
    sy1 = sy0 + (y1_c - y0_c)

    sub_sp = sprite_rgba[sy0:sy1, sx0:sx1]
    alpha = (sub_sp[:, :, 3:4].astype(np.float64)) / 255.0
    dst = canvas[y0_c:y1_c, x0_c:x1_c].astype(np.float64)
    canvas[y0_c:y1_c, x0_c:x1_c] = np.clip(dst * (1.0 - alpha) + sub_sp[:, :, :3] * alpha, 0, 255).astype(np.uint8)

    bx0 = max(0, x_start + int(np.min(fg_x)))
    by0 = max(0, y_start + int(np.min(fg_y)))
    bx1 = min(cw - 1, x_start + int(np.max(fg_x)))
    by1 = min(ch - 1, y_start + int(np.max(fg_y)))
    if bx1 - bx0 < 5 or by1 - by0 < 5:
        return None
    return bx0, by0, bx1, by1


def _load_real_or_synthetic_boards(width: int = 320, height: int = 288) -> dict[str, dict[str, np.ndarray]]:
    """Prepara le plance base per i 4 layout sia nel dominio sintetico sia nel dominio reale (PNP)."""
    boards: dict[str, dict[str, np.ndarray]] = {"synthetic_3d": {}, "real_tabletop": {}}
    for idx, map_name in enumerate(("fall", "winter", "lake", "mountain")):
        syn = render_synthetic_board(width=width, height=height, map_name=map_name, with_markers=True, seed=idx + 1)
        boards["synthetic_3d"][map_name] = syn
        # Versione tavolo reale: illuminazione calda da interno, grana della stampa su cartone
        rng = np.random.default_rng(100 + idx)
        tbl = render_synthetic_board(width=width, height=height, map_name=map_name, with_markers=False, seed=50 + idx)
        grain = rng.normal(0.0, 4.5, size=tbl.shape)
        warm = np.array([1.06, 1.01, 0.92])[None, None, :]
        boards["real_tabletop"][map_name] = np.clip(tbl.astype(np.float64) * warm + grain, 0, 255).astype(np.uint8)
    return boards


def generate_vision_dataset(
    out_dir: Path,
    num_synthetic_3d: int = 1100,
    num_real_tabletop: int = 1100,
    width: int = 320,
    height: int = 288,
    val_ratio: float = 0.15,
    seed: int = 2026,
    game_dir: Path | None = None,
) -> dict[str, Any]:
    """Genera il dataset ibrido (modelli 3D Unity + plancia/pezzi fisici da tavolo) con annotazioni
    YOLO e conteggi per radura in `out_dir`."""
    rng = np.random.default_rng(seed)
    out_dir = Path(out_dir)
    for split in ("train", "val"):
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    sprite_bank = build_sprite_bank(views_per_class=6, game_dir=game_dir)
    boards = _load_real_or_synthetic_boards(width=width, height=height)
    maps = ("fall", "winter", "lake", "mountain")

    total = num_synthetic_3d + num_real_tabletop
    domains = ["synthetic_3d"] * num_synthetic_3d + ["real_tabletop"] * num_real_tabletop
    rng.shuffle(domains)

    annotations_lines: list[str] = []
    class_instance_counts: dict[str, int] = {c: 0 for c in PIECE_CLASSES}

    for idx, domain in enumerate(domains):
        split = "val" if (idx % int(round(1.0 / max(val_ratio, 0.05))) == 0) else "train"
        map_name = maps[idx % len(maps)]
        base_board = boards[domain][map_name]

        # Genera una posa prospettica da camera tenuta in mano
        angle = float(rng.uniform(-0.12, 0.12))
        scale = float(rng.uniform(0.76, 0.90))
        tx = float(rng.uniform(0.07, 0.16) * width)
        ty = float(rng.uniform(0.06, 0.15) * height)
        px = float(rng.uniform(-0.06, 0.06))
        py = float(rng.uniform(-0.06, 0.06))
        ca, sa = float(np.cos(angle)), float(np.sin(angle))
        bw, bh = width * scale, height * scale
        H = np.array([
            [bw * ca, -bh * sa, tx],
            [bw * sa, bh * ca, ty],
            [px, py, 1.0],
        ], dtype=np.float64)

        bg_col = (
            (int(rng.integers(20, 45)), int(rng.integers(18, 40)), int(rng.integers(15, 35)))
            if domain == "synthetic_3d"
            else (int(rng.integers(75, 135)), int(rng.integers(55, 100)), int(rng.integers(35, 70)))
        )
        frame = warp_perspective_image(base_board, H, out_width=width, out_height=height, bg_color=bg_col)

        clearings_uv = get_clearing_coords(map_name)
        n_pieces = int(rng.integers(7, 17))
        chosen_clearings = rng.integers(0, 12, size=n_pieces)
        chosen_classes = rng.integers(0, len(PIECE_CLASSES), size=n_pieces)

        pieces_meta: list[dict[str, Any]] = []
        yolo_rows: list[str] = []
        clearing_counts: list[dict[str, int]] = [{} for _ in range(12)]

        # Piazza ciascun pezzo vicino al centro della sua radura (entro +/- 2.8% della plancia)
        for c_idx, cls_id in zip(chosen_clearings, chosen_classes):
            cid = int(c_idx)
            class_id = int(cls_id)
            cls_name = PIECE_CLASSES[class_id]
            du = float(rng.uniform(-0.025, 0.025))
            dv = float(rng.uniform(-0.025, 0.025))
            pt_uv = np.array([[clearings_uv[cid, 0] + du, clearings_uv[cid, 1] + dv]], dtype=np.float64)
            pt_px = project_points(H, pt_uv)[0]
            cx_i, cy_i = int(round(pt_px[0])), int(round(pt_px[1]))

            sprites = sprite_bank[domain][cls_name]
            sp = sprites[int(rng.integers(0, len(sprites)))]
            sp_scale = float(rng.uniform(0.68, 0.92)) * scale
            bbox = _composite_sprite(frame, sp, cx_i, cy_i, scale=sp_scale)
            if bbox is None:
                continue

            x0, y0, x1, y1 = bbox
            xc_n = ((x0 + x1) * 0.5) / width
            yc_n = ((y0 + y1) * 0.5) / height
            w_n = (x1 - x0) / width
            h_n = (y1 - y0) / height

            yolo_rows.append(f"{class_id} {xc_n:.6f} {yc_n:.6f} {w_n:.6f} {h_n:.6f}")
            pieces_meta.append({
                "class_id": class_id,
                "class_name": cls_name,
                "clearing_id": cid,
                "center_px": [float(pt_px[0]), float(pt_px[1])],
                "bbox_xyxy": [x0, y0, x1, y1],
                "bbox_yolo": [round(xc_n, 6), round(yc_n, 6), round(w_n, 6), round(h_n, 6)],
            })
            clearing_counts[cid][cls_name] = clearing_counts[cid].get(cls_name, 0) + 1
            class_instance_counts[cls_name] += 1

        # Augmentazione fotometrica leggera (variazione esposizione + rumore sensore)
        gain = float(rng.uniform(0.90, 1.10))
        bias = float(rng.uniform(-8.0, 8.0))
        frame = np.clip(frame.astype(np.float64) * gain + bias, 0, 255).astype(np.uint8)

        stem = f"{domain}_{idx:05d}"
        rel_img = f"images/{split}/{stem}.ppm"
        rel_lbl = f"labels/{split}/{stem}.txt"
        save_ppm(out_dir / rel_img, frame)
        (out_dir / rel_lbl).write_text("\n".join(yolo_rows) + "\n")

        annotations_lines.append(json.dumps({
            "id": stem,
            "domain": domain,
            "split": split,
            "map_name": map_name,
            "image_path": rel_img,
            "label_path": rel_lbl,
            "homography": H.tolist(),
            "pieces": pieces_meta,
            "clearing_counts": clearing_counts,
        }))

    (out_dir / "annotations.jsonl").write_text("\n".join(annotations_lines) + "\n")

    yaml_lines = [
        f"path: {out_dir.resolve()}",
        "train: images/train",
        "val: images/val",
        f"nc: {len(PIECE_CLASSES)}",
        "names:",
    ] + [f"  {i}: {name}" for i, name in enumerate(PIECE_CLASSES)]
    (out_dir / "dataset.yaml").write_text("\n".join(yaml_lines) + "\n")

    meshes = load_piece_3d_meshes(game_dir=game_dir)
    manifest = {
        "total_images": total,
        "num_synthetic_3d": num_synthetic_3d,
        "num_real_tabletop": num_real_tabletop,
        "width": width,
        "height": height,
        "classes": PIECE_CLASSES,
        "unity_3d_meshes_loaded": sum(1 for m in meshes.values() if m.from_unity_bundle),
        "class_instance_counts": class_instance_counts,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest
