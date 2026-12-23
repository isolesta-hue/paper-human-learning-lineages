"""순수 NumPy + 표준 `zlib/struct` 기반 3D 좌표계(`20×20×20`) & 3면도(`XY/ZY/XZ`) PNG 렌더러.

저사양 로컬 PC(`matplotlib`/`PIL` 미설치 환경)에서도 0.2초 이내에 선명한
4패널 과학 시각화 대시보드(`3D Isometric + XY 정면도 + ZY 측면도 + XZ 상면도`)를 생성한다.
"""

from __future__ import annotations

import math
import struct
import zlib
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from ..space import CoordinateSpace

# 깔끔한 5×7 비트맵 글꼴 (영문 대문자·숫자·기호)
_FONT_5X7: Dict[str, Tuple[str, ...]] = {
    "A": ("01110", "10001", "10001", "11111", "10001", "10001", "10001"),
    "B": ("11110", "10001", "10001", "11110", "10001", "10001", "11110"),
    "C": ("01111", "10000", "10000", "10000", "10000", "10000", "01111"),
    "D": ("11110", "10001", "10001", "10001", "10001", "10001", "11110"),
    "E": ("11111", "10000", "10000", "11110", "10000", "10000", "11111"),
    "F": ("11111", "10000", "10000", "11110", "10000", "10000", "10000"),
    "G": ("01111", "10000", "10000", "10111", "10001", "10001", "01110"),
    "H": ("10001", "10001", "10001", "11111", "10001", "10001", "10001"),
    "I": ("01110", "00100", "00100", "00100", "00100", "00100", "01110"),
    "J": ("00111", "00010", "00010", "00010", "10010", "10010", "01100"),
    "K": ("10001", "10010", "10100", "11000", "10100", "10010", "10001"),
    "L": ("10000", "10000", "10000", "10000", "10000", "10000", "11111"),
    "M": ("10001", "11011", "10101", "10101", "10001", "10001", "10001"),
    "N": ("10001", "11001", "10101", "10011", "10001", "10001", "10001"),
    "O": ("01110", "10001", "10001", "10001", "10001", "10001", "01110"),
    "P": ("11110", "10001", "10001", "11110", "10000", "10000", "10000"),
    "Q": ("01110", "10001", "10001", "10001", "10101", "10010", "01101"),
    "R": ("11110", "10001", "10001", "11110", "10100", "10010", "10001"),
    "S": ("01111", "10000", "10000", "01110", "00001", "00001", "11110"),
    "T": ("11111", "00100", "00100", "00100", "00100", "00100", "00100"),
    "U": ("10001", "10001", "10001", "10001", "10001", "10001", "01110"),
    "V": ("10001", "10001", "10001", "10001", "10001", "01010", "00100"),
    "W": ("10001", "10001", "10001", "10101", "10101", "11011", "10001"),
    "X": ("10001", "10001", "01010", "00100", "01010", "10001", "10001"),
    "Y": ("10001", "10001", "01010", "00100", "00100", "00100", "00100"),
    "Z": ("11111", "00001", "00010", "00100", "01000", "10000", "11111"),
    "0": ("01110", "10011", "10101", "10101", "11001", "10001", "01110"),
    "1": ("00100", "01100", "00100", "00100", "00100", "00100", "01110"),
    "2": ("01110", "10001", "00001", "00110", "01000", "10000", "11111"),
    "3": ("11110", "00001", "00001", "01110", "00001", "00001", "11110"),
    "4": ("00010", "00110", "01010", "10010", "11111", "00010", "00010"),
    "5": ("11111", "10000", "11110", "00001", "00001", "10001", "01110"),
    "6": ("01110", "10000", "11110", "10001", "10001", "10001", "01110"),
    "7": ("11111", "00001", "00010", "00100", "01000", "01000", "01000"),
    "8": ("01110", "10001", "10001", "01110", "10001", "10001", "01110"),
    "9": ("01110", "10001", "10001", "01111", "00001", "00001", "01110"),
    "-": ("00000", "00000", "00000", "11111", "00000", "00000", "00000"),
    "+": ("00000", "00100", "00100", "11111", "00100", "00100", "00000"),
    ":": ("00000", "00100", "00100", "00000", "00100", "00100", "00000"),
    ".": ("00000", "00000", "00000", "00000", "00000", "00100", "00100"),
    "/": ("00001", "00010", "00100", "00100", "01000", "10000", "00000"),
    "(": ("00010", "00100", "01000", "01000", "01000", "00100", "00010"),
    ")": ("01000", "00100", "00010", "00010", "00010", "00100", "01000"),
    " ": ("00000", "00000", "00000", "00000", "00000", "00000", "00000"),
    "#": ("01010", "11111", "01010", "01010", "11111", "01010", "00000"),
    "=": ("00000", "00000", "11111", "00000", "11111", "00000", "00000"),
    "&": ("01100", "10010", "10100", "01000", "10101", "10010", "01101"),
    "!": ("00100", "00100", "00100", "00100", "00100", "00000", "00100"),
    ">": ("10000", "01000", "00100", "00010", "00100", "01000", "10000"),
}

DEFAULT_GROUP_COLORS: Dict[int, Tuple[int, int, int]] = {
    0: (244, 114, 182),  # Pink — TALE (동화)
    1: (96, 165, 250),   # Blue — KOR (국어)
    2: (250, 204, 21),   # Amber — MATH (수학/도형)
    3: (52, 211, 153),   # Emerald — SCI (과학/물리)
    4: (251, 146, 60),   # Orange — SOC (사회)
    5: (192, 132, 252),  # Purple — ETH (도덕)
    6: (34, 211, 238),   # Cyan — ENG (영어 병렬)
}


def write_png_rgb(path: Union[str, Path], img: np.ndarray) -> int:
    """`(H, W, 3)` uint8 RGB 배열을 표준 무손실 PNG로 저장하고 바이트 크기를 반환한다."""
    arr = np.ascontiguousarray(img, dtype=np.uint8)
    h, w, c = arr.shape
    assert c == 3
    raw = b"".join(b"\x00" + arr[y].tobytes() for y in range(h))

    def _chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack("!I", len(data)) + tag + data + struct.pack("!I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    png = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", struct.pack("!IIBBBBB", w, h, 8, 2, 0, 0, 0))
        + _chunk(b"IDAT", zlib.compress(raw, level=9))
        + _chunk(b"IEND", b"")
    )
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(png)
    return len(png)


def _draw_text(img: np.ndarray, x: int, y: int, text: str, color: Tuple[int, int, int], scale: int = 2) -> None:
    h, w, _ = img.shape
    cx = int(x)
    for ch in text.upper():
        glyph = _FONT_5X7.get(ch, _FONT_5X7[" "])
        for ry, row in enumerate(glyph):
            for rx, bit in enumerate(row):
                if bit == "1":
                    y0 = y + ry * scale
                    x0 = cx + rx * scale
                    y1 = min(h, y0 + scale)
                    x1 = min(w, x0 + scale)
                    if y0 >= 0 and x0 >= 0 and y1 > y0 and x1 > x0:
                        img[y0:y1, x0:x1] = color
        cx += 6 * scale


def _draw_line(
    img: np.ndarray,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    color: Tuple[int, int, int],
    alpha: float = 0.85,
    thickness: int = 1,
) -> None:
    h, w, _ = img.shape
    steps = max(2, int(math.hypot(x1 - x0, y1 - y0) * 1.5))
    xs = np.linspace(x0, x1, steps)
    ys = np.linspace(y0, y1, steps)
    col = np.array(color, dtype=np.float32)
    for px, py in zip(xs, ys):
        ix, iy = int(round(px)), int(round(py))
        for dy in range(-thickness + 1, thickness):
            for dx in range(-thickness + 1, thickness):
                xx, yy = ix + dx, iy + dy
                if 0 <= xx < w and 0 <= yy < h:
                    img[yy, xx] = (img[yy, xx].astype(np.float32) * (1.0 - alpha) + col * alpha).astype(np.uint8)


def _draw_glow_dot(
    img: np.ndarray,
    cx: float,
    cy: float,
    radius: float,
    color: Tuple[int, int, int],
) -> None:
    h, w, _ = img.shape
    r_pad = int(math.ceil(radius * 2.4))
    ix, iy = int(round(cx)), int(round(cy))
    x0, x1 = max(0, ix - r_pad), min(w, ix + r_pad + 1)
    y0, y1 = max(0, iy - r_pad), min(h, iy + r_pad + 1)
    if x1 <= x0 or y1 <= y0:
        return
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    d2 = (xx - cx) ** 2 + (yy - cy) ** 2
    halo = np.exp(-d2 / max(1.0, (radius * 1.15) ** 2)) * 0.55
    core = (d2 <= radius ** 2).astype(np.float32)
    alpha = np.clip(np.maximum(halo, core), 0.0, 1.0)[..., None]
    col = np.array(color, dtype=np.float32)[None, None, :]
    patch = img[y0:y1, x0:x1].astype(np.float32)
    blended = patch * (1.0 - alpha) + col * alpha
    # 중심 하이라이트
    inner = (d2 <= max(1.0, (radius * 0.4) ** 2))[..., None]
    blended = np.where(inner, np.minimum(255.0, blended + 65.0), blended)
    img[y0:y1, x0:x1] = np.clip(blended, 0, 255).astype(np.uint8)


def _draw_rect_border(img: np.ndarray, x: int, y: int, w: int, h: int, color: Tuple[int, int, int]) -> None:
    img[y : y + 2, x : x + w] = color
    img[y + h - 2 : y + h, x : x + w] = color
    img[y : y + h, x : x + 2] = color
    img[y : y + h, x + w - 2 : x + w] = color


def _iso_project(x: float, y: float, z: float, cx: float, cy: float, scale: float, bounds: float = 20.0) -> Tuple[float, float, float]:
    """3D 좌표 `(x, y, z) ∈ [0, bounds]`를 등각(Isometric) 2D 화면 좌표 + 깊이로 투영."""
    nx = (x / bounds) - 0.5
    ny = (y / bounds) - 0.5
    nz = (z / bounds) - 0.5
    # 표준 30° 등각 투영 (X=우하, Z=좌하, Y=상단 높이!)
    sx = cx + (nx - nz) * scale * 0.88
    sy = cy + (nx + nz) * scale * 0.42 - ny * scale * 0.92
    depth = nx + nz - 0.3 * ny
    return sx, sy, depth


def render_3d_and_triplane_png(
    space: CoordinateSpace,
    out_path: Union[str, Path],
    title: str,
    legend_items: Sequence[Tuple[str, Tuple[int, int, int]]],
    explicit_edges: Optional[Sequence[Tuple[int, int]]] = None,
    group_colors: Optional[Dict[int, Tuple[int, int, int]]] = None,
    show_labels: bool = True,
) -> Dict[str, object]:
    """`CoordinateSpace (20×20×20)` -> 4패널 PNG (`3D Isometric` + `XY 정면도` + `ZY 측면도` + `XZ 상면도`) 렌더링!"""
    W, H = 1220, 780
    img = np.zeros((H, W, 3), dtype=np.uint8)
    img[:, :] = (13, 20, 36)  # Deep scientific navy background

    colors = group_colors or DEFAULT_GROUP_COLORS
    bounds = float(space.bounds[0])

    # 상단 타이틀 바 + 색상 범례
    img[0:58, :] = (20, 31, 56)
    img[58:60, :] = (56, 78, 120)
    _draw_text(img, 24, 12, title, (241, 245, 249), scale=2)
    lx = 24
    for lbl, col in legend_items:
        _draw_glow_dot(img, lx + 6, 44, 4.5, col)
        _draw_text(img, lx + 16, 39, lbl, (203, 213, 225), scale=1)
        lx += 26 + len(lbl) * 6 + 14

    # 4개 패널 좌표 정의
    panels = [
        ("3D SPACE (20X20X20)", 24, 72, 574, 336),
        ("XY FRONT VIEW (X - Y)", 622, 72, 574, 336),
        ("ZY SIDE VIEW (Z - Y)", 24, 424, 574, 336),
        ("XZ TOP VIEW (X - Z)", 622, 424, 574, 336),
    ]
    for p_title, px, py, pw, ph in panels:
        img[py : py + ph, px : px + pw] = (18, 28, 48)
        _draw_rect_border(img, px, py, pw, ph, (51, 65, 85))
        _draw_text(img, px + 14, py + 10, p_title, (148, 163, 184), scale=2)

    particles = list(space.particles.values())
    if explicit_edges is not None:
        edges = [(a, b) for a, b in explicit_edges if a in space.particles and b in space.particles]
    else:
        edges = [(a, b) for a, b, _ in space.get_bonds()]

    # ------------------------------------------------------------------
    # Panel 1: 3D Isometric Cube (20x20x20)
    # ------------------------------------------------------------------
    p0x, p0y, p0w, p0h = panels[0][1:]
    icx, icy, iscale = p0x + p0w * 0.50, p0y + p0h * 0.56, 175.0
    cube_verts = [
        (0, 0, 0), (bounds, 0, 0), (bounds, bounds, 0), (0, bounds, 0),
        (0, 0, bounds), (bounds, 0, bounds), (bounds, bounds, bounds), (0, bounds, bounds),
    ]
    cube_edges = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ]
    proj_v = [_iso_project(v[0], v[1], v[2], icx, icy, iscale, bounds) for v in cube_verts]
    for a, b in cube_edges:
        col_e = (90, 110, 145) if (a == 0 or b == 0) else (45, 62, 92)
        _draw_line(img, proj_v[a][0], proj_v[a][1], proj_v[b][0], proj_v[b][1], col_e, alpha=0.75)

    # X/Y/Z 축 강조
    _draw_text(img, int(proj_v[1][0]) + 4, int(proj_v[1][1]) - 4, "X", (248, 113, 113), scale=2)
    _draw_text(img, int(proj_v[3][0]) - 14, int(proj_v[3][1]) - 10, "Y", (74, 222, 128), scale=2)
    _draw_text(img, int(proj_v[4][0]) - 14, int(proj_v[4][1]) - 4, "Z", (96, 165, 250), scale=2)

    # 3D 결합선 그리기
    for a, b in edges:
        pa, pb = space.particles[a], space.particles[b]
        sa = _iso_project(pa.pos[0], pa.pos[1], pa.pos[2], icx, icy, iscale, bounds)
        sb = _iso_project(pb.pos[0], pb.pos[1], pb.pos[2], icx, icy, iscale, bounds)
        _draw_line(img, sa[0], sa[1], sb[0], sb[1], (148, 163, 184), alpha=0.55, thickness=1)

    # 깊이 정렬 후 입자 렌더링
    projected_pts = []
    for p in particles:
        sx, sy, depth = _iso_project(p.pos[0], p.pos[1], p.pos[2], icx, icy, iscale, bounds)
        gid = int(p.metadata.get("group", 0))
        projected_pts.append((depth, sx, sy, p, colors.get(gid, (226, 232, 240))))
    projected_pts.sort(key=lambda item: item[0])

    for _, sx, sy, p, col in projected_pts:
        _draw_glow_dot(img, sx, sy, 5.2, col)
        # 속도 벡터 화살표 표시 (물리 시뮬레이션 입자용)
        if math.hypot(p.vel[0], p.vel[1], p.vel[2]) > 0.15:
            vx, vy, _ = _iso_project(
                p.pos[0] + p.vel[0] * 0.9,
                p.pos[1] + p.vel[1] * 0.9,
                p.pos[2] + p.vel[2] * 0.9,
                icx, icy, iscale, bounds,
            )
            _draw_line(img, sx, sy, vx, vy, (254, 240, 138), alpha=0.95, thickness=2)
        if show_labels:
            tag = str(p.metadata.get("ascii_tag", f"P{p.pid}"))[:6]
            _draw_text(img, int(sx) + 7, int(sy) - 4, tag, (226, 232, 240), scale=1)

    # ------------------------------------------------------------------
    # Panels 2, 3, 4: XY (정면도), ZY (측면도), XZ (상면도) 3면도 투영!
    # ------------------------------------------------------------------
    plane_specs = [
        (1, 0, 1, "X:0..20", "Y:0..20"),  # XY Front
        (2, 2, 1, "Z:0..20", "Y:0..20"),  # ZY Side
        (3, 0, 2, "X:0..20", "Z:0..20"),  # XZ Top
    ]
    triplane_stats: Dict[str, Any] = {}

    for panel_idx, u_axis, v_axis, u_lbl, v_lbl in plane_specs:
        _, px, py, pw, ph = panels[panel_idx]
        gx0, gy0 = px + 60, py + 44
        gw, gh = pw - 96, ph - 74
        img[gy0 : gy0 + gh, gx0 : gx0 + gw] = (11, 18, 32)
        _draw_rect_border(img, gx0, gy0, gw, gh, (51, 65, 85))

        # 4×4 격자선 (0, 5, 10, 15, 20)
        for tick in (5, 10, 15):
            tx = int(gx0 + (tick / bounds) * gw)
            ty = int(gy0 + (1.0 - tick / bounds) * gh)
            _draw_line(img, tx, gy0, tx, gy0 + gh, (30, 41, 59), alpha=0.9)
            _draw_line(img, gx0, ty, gx0 + gw, ty, (30, 41, 59), alpha=0.9)

        _draw_text(img, gx0 + gw // 2 - 24, gy0 + gh + 8, u_lbl, (148, 163, 184), scale=1)
        _draw_text(img, px + 8, gy0 + gh // 2 - 4, v_lbl[:1], (148, 163, 184), scale=2)
        _draw_text(img, gx0 - 18, gy0 + gh - 8, "0", (100, 116, 139), scale=1)
        _draw_text(img, gx0 - 22, gy0, "20", (100, 116, 139), scale=1)
        _draw_text(img, gx0 + gw - 12, gy0 + gh + 8, "20", (100, 116, 139), scale=1)

        def _map_uv(u_val: float, v_val: float) -> Tuple[float, float]:
            sx = gx0 + (u_val / bounds) * gw
            sy = gy0 + (1.0 - v_val / bounds) * gh
            return sx, sy

        # 3면도 결합선 투영
        for a, b in edges:
            pa, pb = space.particles[a], space.particles[b]
            ua, va = _map_uv(pa.pos[u_axis], pa.pos[v_axis])
            ub, vb = _map_uv(pb.pos[u_axis], pb.pos[v_axis])
            _draw_line(img, ua, va, ub, vb, (148, 163, 184), alpha=0.55)

        # 3면도 가우시안 밀도 + 발광 입자 도트 투영
        occ = np.zeros((20, 20), dtype=np.float32)
        for p in particles:
            u_val, v_val = p.pos[u_axis], p.pos[v_axis]
            sx, sy = _map_uv(u_val, v_val)
            gid = int(p.metadata.get("group", 0))
            col = colors.get(gid, (226, 232, 240))
            _draw_glow_dot(img, sx, sy, 6.0, col)
            if show_labels:
                tag = str(p.metadata.get("ascii_tag", f"P{p.pid}"))[:6]
                _draw_text(img, int(sx) + 7, int(sy) - 4, tag, (226, 232, 240), scale=1)
            iu = max(0, min(19, int(round(u_val * 19.0 / bounds))))
            iv = max(0, min(19, int(round(v_val * 19.0 / bounds))))
            occ[iv, iu] = 1.0

        triplane_stats[panels[panel_idx][0].split()[0]] = {
            "occupied_cells_20x20": int(occ.sum()),
            "num_projected_particles": len(particles),
        }

    nbytes = write_png_rgb(out_path, img)
    return {
        "png_path": str(out_path),
        "width": W,
        "height": H,
        "file_bytes": nbytes,
        "num_particles": len(particles),
        "num_edges": len(edges),
        "triplane_stats": triplane_stats,
    }
