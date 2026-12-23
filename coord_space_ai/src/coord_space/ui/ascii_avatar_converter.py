r"""Step 3: 윤곽선 라인아트 고해상도 아스키 변환기 & 3D 좌표계 고해상도 아스키 투영기 (`0% Attention`, 순수 NumPy + Pillow).

사용자 레퍼런스(`안녕히, 나` 윤곽선 라인아트 아스키 스타일) 반영:
  - 단순 명암 밀도(`@@@###`) 대신, 이미지의 **소벨(Sobel) 기울기 강도와 접선 각도**를 계산해
    수직(`|`), 수평(`-`, `_`, `=`), 대각(`/`, `\`), 미세 윤곽(`´`, `,`, `.`, `:`, `ﾉ`, `ﾐ`) 문자를 배치한다.
  - 밝은 도서관 배경은 깔끔하게 여백/미세 점으로 비워 가독성과 만화적 선명도를 극대화한다.
  - 동시에 왼쪽 사고 패널용 **3D `20×20×20 CoordinateSpace` 고해상도 등각(Isometric) 아스키 렌더러**도 제공한다.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from ..space import CoordinateSpace

try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False


def _sobel_gradients(gray: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """순수 NumPy 3×3 가우시안 약블러 + Sobel(Gx, Gy) 기울기 산출."""
    p = np.pad(gray.astype(np.float32), 1, mode="edge")
    # 3×3 경량 가우시안 블러로 미세 노이즈 제거
    blur = (
        p[:-2, :-2] + 2 * p[:-2, 1:-1] + p[:-2, 2:]
        + 2 * p[1:-1, :-2] + 4 * p[1:-1, 1:-1] + 2 * p[1:-1, 2:]
        + p[2:, :-2] + 2 * p[2:, 1:-1] + p[2:, 2:]
    ) / 16.0
    bp = np.pad(blur, 1, mode="edge")
    gx = (
        -bp[:-2, :-2] + bp[:-2, 2:]
        - 2 * bp[1:-1, :-2] + 2 * bp[1:-1, 2:]
        - bp[2:, :-2] + bp[2:, 2:]
    )
    gy = (
        -bp[:-2, :-2] - 2 * bp[:-2, 1:-1] - bp[:-2, 2:]
        + bp[2:, :-2] + 2 * bp[2:, 1:-1] + bp[2:, 2:]
    )
    return gx, gy


def pil_image_to_contour_ascii(
    img: "Image.Image",
    cols: int = 92,
    aspect_ratio: float = 0.47,
    edge_hi_pct: float = 84.0,
    edge_lo_pct: float = 68.0,
    focus_crop: Optional[Tuple[float, float, float, float]] = None,
    center_boost: float = 0.30,
) -> str:
    """메모리 상의 PIL `Image`를 사용자 레퍼런스 스타일의 **고해상도 윤곽선 라인아트 아스키**로 변환한다."""
    if not HAS_PIL:
        raise RuntimeError("Pillow(PIL)가 설치되어 있어야 이미지를 아스키 아트로 변환할 수 있습니다.")

    work = img.convert("RGB")
    if focus_crop is not None:
        w0, h0 = work.size
        l, t, r, b = focus_crop
        work = work.crop((int(w0 * l), int(h0 * t), int(w0 * r), int(h0 * b)))

    w0, h0 = work.size
    rows = max(24, int(round(cols * (h0 / max(1, w0)) * aspect_ratio)))

    resample = getattr(Image, "Resampling", Image).LANCZOS
    hi_img = work.convert("L").resize((cols * 2, rows * 2), resample=resample)
    gray_hi = np.asarray(hi_img, dtype=np.float32) / 255.0

    gx_hi, gy_hi = _sobel_gradients(gray_hi)
    mag_hi = np.hypot(gx_hi, gy_hi)

    mag_blocks = mag_hi.reshape(rows, 2, cols, 2).transpose(0, 2, 1, 3).reshape(rows, cols, 4)
    gx_blocks = gx_hi.reshape(rows, 2, cols, 2).transpose(0, 2, 1, 3).reshape(rows, cols, 4)
    gy_blocks = gy_hi.reshape(rows, 2, cols, 2).transpose(0, 2, 1, 3).reshape(rows, cols, 4)
    lum = gray_hi.reshape(rows, 2, cols, 2).mean(axis=(1, 3))

    best_idx = np.argmax(mag_blocks, axis=2)
    rr, cc = np.indices((rows, cols))
    mag = mag_blocks[rr, cc, best_idx]
    gx = gx_blocks[rr, cc, best_idx]
    gy = gy_blocks[rr, cc, best_idx]

    if center_boost > 0.0:
        yy = (np.linspace(-1.0, 1.0, rows)[:, None]) ** 2
        xx = (np.linspace(-1.0, 1.0, cols)[None, :]) ** 2
        rad2 = np.clip(0.85 * xx + 0.75 * yy, 0.0, 1.4)
        mask = 1.0 + center_boost * (1.0 - rad2)
        mag = mag * mask

    tang_deg = (np.degrees(np.arctan2(gy, gx)) + 90.0) % 180.0
    hi_th = max(float(np.percentile(mag, edge_hi_pct)), 0.14)
    lo_th = max(float(np.percentile(mag, edge_lo_pct)), 0.07)

    lines: List[str] = []
    for y in range(rows):
        row_chars: List[str] = []
        for x in range(cols):
            m = float(mag[y, x])
            ang = float(tang_deg[y, x])
            lv = float(lum[y, x])

            if m >= hi_th:
                if ang < 18.0 or ang >= 162.0:
                    ch = "_" if lv < 0.45 else "-"
                elif 18.0 <= ang < 38.0:
                    ch = "\\" if lv < 0.50 else ","
                elif 38.0 <= ang < 68.0:
                    ch = "\\"
                elif 68.0 <= ang < 112.0:
                    ch = "|" if lv < 0.55 else "i"
                elif 112.0 <= ang < 142.0:
                    ch = "/"
                else:
                    ch = "/" if lv < 0.50 else "´"
            elif m >= lo_th:
                if ang < 25.0 or ang >= 155.0:
                    ch = "-" if lv < 0.55 else "."
                elif 25.0 <= ang < 72.0:
                    ch = "`" if lv > 0.55 else "\\"
                elif 72.0 <= ang < 108.0:
                    ch = ":" if lv < 0.50 else "'"
                else:
                    ch = "´" if lv > 0.55 else "/"
            else:
                if lv < 0.14:
                    ch = "="
                elif lv < 0.25:
                    ch = ":"
                elif lv < 0.37:
                    ch = "."
                else:
                    ch = " "
            row_chars.append(ch)
        lines.append("".join(row_chars))
    return "\n".join(lines)


def image_to_contour_ascii(
    image_path: Union[str, Path],
    cols: int = 96,
    aspect_ratio: float = 0.48,
    edge_hi_pct: float = 84.0,
    edge_lo_pct: float = 68.0,
    focus_crop: Optional[Tuple[float, float, float, float]] = None,
    center_boost: float = 0.30,
) -> str:
    """일러스트 이미지 파일 경로를 고해상도 윤곽선 라인아트 아스키 문자열로 변환한다."""
    if not HAS_PIL:
        raise RuntimeError("Pillow(PIL)가 설치되어 있어야 이미지를 아스키 아트로 변환할 수 있습니다.")
    with Image.open(image_path) as img:
        return pil_image_to_contour_ascii(
            img,
            cols=cols,
            aspect_ratio=aspect_ratio,
            edge_hi_pct=edge_hi_pct,
            edge_lo_pct=edge_lo_pct,
            focus_crop=focus_crop,
            center_boost=center_boost,
        )


def _draw_ascii_line(
    canvas: List[List[str]],
    x0: int,
    y0: int,
    x1: int,
    y1: int,
) -> None:
    """브레젠험 알고리즘으로 2D 아스키 캔버스에 방향성 선분(`- | / \\`)을 그린다."""
    h = len(canvas)
    w = len(canvas[0]) if h else 0
    dx = x1 - x0
    dy = y1 - y0
    steps = max(abs(dx), abs(dy))
    if steps == 0:
        return
    ang = (math.degrees(math.atan2(dy, dx)) + 180.0) % 180.0
    if ang < 22.5 or ang >= 157.5:
        ch = "-"
    elif 22.5 <= ang < 67.5:
        ch = "\\"
    elif 67.5 <= ang < 112.5:
        ch = "|"
    else:
        ch = "/"

    for i in range(1, steps):
        xi = int(round(x0 + dx * i / steps))
        yi = int(round(y0 + dy * i / steps))
        if 0 <= yi < h and 0 <= xi < w and canvas[yi][xi] in (" ", "."):
            canvas[yi][xi] = ch


def render_coord_space_hires_ascii(
    space: CoordinateSpace,
    edges: Optional[Sequence[Tuple[int, int]]] = None,
    width: int = 62,
    height: int = 24,
    yaw_deg: float = 35.0,
) -> str:
    """왼쪽 사고 패널용: `20×20×20 CoordinateSpace`를 회전 가능한 **고해상도 3D 등각 아스키 아트**로 렌더링한다!"""
    canvas = [[" " for _ in range(width)] for _ in range(height)]
    bounds = float(space.bounds[0])
    rad = math.radians(yaw_deg)
    ca, sa = math.cos(rad), math.sin(rad)

    def _proj(x: float, y: float, z: float) -> Tuple[int, int, float]:
        nx = (x / bounds) - 0.5
        ny = (y / bounds) - 0.5
        nz = (z / bounds) - 0.5
        rx = nx * ca - nz * sa
        rz = nx * sa + nz * ca
        sx = int(round(width * 0.50 + rx * (width * 0.62)))
        sy = int(round(height * 0.54 - ny * (height * 0.62) + rz * (height * 0.22)))
        return sx, sy, rz

    # 1) 3D 큐브 경계 와이어프레임 (은은한 점선 느낌)
    verts = [
        (0, 0, 0), (bounds, 0, 0), (bounds, bounds, 0), (0, bounds, 0),
        (0, 0, bounds), (bounds, 0, bounds), (bounds, bounds, bounds), (0, bounds, bounds),
    ]
    pv = [_proj(*v) for v in verts]
    cube_edges = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ]
    for a, b in cube_edges:
        x0, y0, _ = pv[a]
        x1, y1, _ = pv[b]
        steps = max(1, max(abs(x1 - x0), abs(y1 - y0)))
        for i in range(0, steps + 1, 2):
            xi = int(round(x0 + (x1 - x0) * i / steps))
            yi = int(round(y0 + (y1 - y0) * i / steps))
            if 0 <= yi < height and 0 <= xi < width and canvas[yi][xi] == " ":
                canvas[yi][xi] = "."

    # X / Y / Z 축 끝 표시
    for ax_lbl, v_idx in (("X", 1), ("Y", 3), ("Z", 4)):
        ax, ay, _ = pv[v_idx]
        if 0 <= ay < height and 0 <= ax < width:
            canvas[ay][ax] = ax_lbl

    # 2) 결합선(관계 간선) 먼저 그리기
    pid_pos: Dict[int, Tuple[int, int, float]] = {}
    for pid, p in space.particles.items():
        pid_pos[pid] = _proj(p.pos[0], p.pos[1], p.pos[2])

    for a, b in (edges or []):
        if a in pid_pos and b in pid_pos:
            _draw_ascii_line(canvas, pid_pos[a][0], pid_pos[a][1], pid_pos[b][0], pid_pos[b][1])

    # 3) 깊이 정렬 후 입자(@=핵심, !=예외/이상치, *=일반) 및 라벨 배치!
    ordered = sorted(space.particles.values(), key=lambda p: pid_pos[p.pid][2])
    for p in ordered:
        sx, sy, _ = pid_pos[p.pid]
        if not (0 <= sy < height and 0 <= sx < width):
            continue
        gid = int(p.metadata.get("group", 2))
        marker = "!" if (p.charge < 0 or gid == 5) else ("@" if gid in (0, 3) else "*")
        canvas[sy][sx] = marker
        lbl = str(p.token or "")[:6]
        if lbl and sx + 2 + len(lbl) < width:
            for k, ch in enumerate(lbl):
                if canvas[sy][sx + 2 + k] in (" ", "."):
                    canvas[sy][sx + 2 + k] = ch

    return "\n".join("".join(r) for r in canvas)
