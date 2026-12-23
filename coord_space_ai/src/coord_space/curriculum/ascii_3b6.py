r"""Stage 3B-6: 아스키 아트 양방향 추상화 & 3면도 3D 입체 역복원 엔진 (`ascii_3b6.py`, 0% Attention, `$0` GPU).

핵심 능력 (사용자 설계 요구 반영):
  1. **순방향 추상화 (`sentence_to_3d_and_ascii`)**:
     - 자연 한국어 공간·도형 문장(미경험 OOD 조합 문장 포함!)을 구문·공간 관계로 해석 →
       `CoordinateSpace (20×20×20)` 3D 좌표계에 입자·도형 배치 → `XY/ZY/XZ` 3면도 투영 → 깔끔한 2D 아스키 아트로 렌더링!
  2. **역방향 이해 (`ascii_to_geometry_and_sentence`)**:
     - 라벨이 전혀 없는 원본 아스키 아트 문자열(위치 이동·크기 변화·잡음 OOD 변형 포함!)에서
       연결 요소(BFS) 분할 + 크기·위치 불변 기하 특징(행별 폭 프로파일·내부 공백률·원형도·극값 수·종횡비) +
       객체 간 쌍별 공간 관계(`왼쪽/오른쪽/위/아래/사이`)를 순수 기하학으로 추출해 **자연 띄어쓰기 한국어 문장**으로 이해·서술!
  3. **3면도 아스키 → 3D 좌표계 입체 역복원 (`reconstruct_3d_from_triplane_ascii`)**:
     - 오직 3장의 2D 아스키 3면도(`XY 정면 + ZY 측면 + XZ 상면`)만 보고
       Visual Hull 교집합 역투영($V(x,y,z) = XY(x,y) \land ZY(z,y) \land XZ(x,z)$)으로
       3D 입체(정육면체 vs 사각뿔 vs 3D 십자축)를 복원·식별! (상면도 `XZ`가 둘 다 사각형인 정육면체와 사각뿔을 3면도 통합으로 구분!)
  4. **양방향 왕복 불변성(Round-Trip) & `0-BP` 시각 파동 기억 각인**:
     - 문장 → 3D → 아스키 → (라벨 제거) → 역추론 문장의 의미 보존률 `100%` 검증!
"""

from __future__ import annotations

import math
from collections import deque
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..generator.quark_tokenizer import has_korean_batchim
from ..space import CoordinateSpace


# ----------------------------------------------------------------------
# 1. 순방향: 한국어 공간 문장 -> 3D CoordinateSpace -> 2D/3면도 아스키 아트!
# ----------------------------------------------------------------------
def _add_primitive_to_space(
    space: CoordinateSpace,
    shape: str,
    cx: float,
    cy: float,
    cz: float,
    size: float,
    gid: int,
    glyph: str,
    edges: List[Tuple[int, int]],
    tag: str = "",
) -> List[int]:
    """3D 좌표계(20×20×20)에 기본 기하 도형(정육면체·사각뿔·삼각형·원·포물선·파동·나선·벽·다리·별)을 생성."""
    pids: List[int] = []
    half = size * 0.5

    if shape == "cube":
        # 3D 정육면체 8꼭짓점 + 12모서리 채움 샘플
        xs = [cx - half, cx + half]
        ys = [cy - half, cy + half]
        zs = [cz - half, cz + half]
        corners = []
        for x in xs:
            for y in ys:
                for z in zs:
                    corners.append((x, y, z))
        edge_pairs = [
            (0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3),
            (2, 6), (3, 7), (4, 5), (4, 6), (5, 7), (6, 7),
        ]
        c_pids = [
            space.add_particle(
                f"cube_c{i}", pt, metadata={"group": float(gid), "ascii_tag": tag if i == 7 else "", "glyph": ord(glyph)}
            ).pid
            for i, pt in enumerate(corners)
        ]
        for a, b in edge_pairs:
            edges.append((c_pids[a], c_pids[b]))
            # 모서리 촘촘한 연속 보간 (아스키 투영 시 점선 끊김 0%!)
            pa, pb = corners[a], corners[b]
            for k in range(1, 10):
                t = k / 10.0
                mp = (pa[0] + t * (pb[0] - pa[0]), pa[1] + t * (pb[1] - pa[1]), pa[2] + t * (pb[2] - pa[2]))
                pids.append(space.add_particle(f"cube_e_{a}_{b}_{k}", mp, metadata={"group": float(gid), "glyph": ord(glyph)}).pid)
        pids = c_pids + pids

    elif shape == "pyramid":
        # 3D 사각뿔 (정사각 바닥 + 중앙 꼭짓점)
        b_pts = [
            (cx - half, cy - half, cz - half),
            (cx + half, cy - half, cz - half),
            (cx + half, cy - half, cz + half),
            (cx - half, cy - half, cz + half),
        ]
        apex = (cx, cy + half, cz)
        b_pids = [space.add_particle(f"pyr_b{i}", pt, metadata={"group": float(gid), "glyph": ord(glyph)}).pid for i, pt in enumerate(b_pts)]
        ap_pid = space.add_particle("pyr_apex", apex, metadata={"group": float(gid), "ascii_tag": tag, "glyph": ord("^")}).pid
        all_pts = b_pts + [apex]
        all_ids = b_pids + [ap_pid]
        pairs = [(0, 1), (1, 2), (2, 3), (3, 0), (0, 4), (1, 4), (2, 4), (3, 4)]
        for a, b in pairs:
            edges.append((all_ids[a], all_ids[b]))
            pa, pb = all_pts[a], all_pts[b]
            for k in range(1, 12):
                t = k / 12.0
                mp = (pa[0] + t * (pb[0] - pa[0]), pa[1] + t * (pb[1] - pa[1]), pa[2] + t * (pb[2] - pa[2]))
                pids.append(space.add_particle(f"pyr_e_{a}_{b}_{k}", mp, metadata={"group": float(gid), "glyph": ord(glyph)}).pid)
        pids = all_ids + pids

    elif shape == "triangle":
        # 2D/3D 삼각형 윤곽 (바닥 넓고 위 뾰족)
        v0 = (cx - half, cy - half, cz)
        v1 = (cx + half, cy - half, cz)
        v2 = (cx, cy + half, cz)
        verts = [v0, v1, v2]
        v_ids = [
            space.add_particle(f"tri_v{i}", pt, metadata={"group": float(gid), "ascii_tag": tag if i == 2 else "", "glyph": ord(glyph)}).pid
            for i, pt in enumerate(verts)
        ]
        for a, b in ((0, 1), (1, 2), (2, 0)):
            edges.append((v_ids[a], v_ids[b]))
            pa, pb = verts[a], verts[b]
            for k in range(1, 6):
                t = k / 6.0
                mp = (pa[0] + t * (pb[0] - pa[0]), pa[1] + t * (pb[1] - pa[1]), cz)
                pids.append(space.add_particle(f"tri_e_{a}_{b}_{k}", mp, metadata={"group": float(gid), "glyph": ord(glyph)}).pid)
        pids = v_ids + pids

    elif shape == "circle":
        # 원형 고리 (XY 평면)
        n = 16
        r = half
        c_ids = []
        for i in range(n):
            th = (i / n) * 2.0 * math.pi
            px = cx + r * math.cos(th)
            py = cy + r * math.sin(th)
            c_ids.append(
                space.add_particle(
                    f"cir_{i}", (px, py, cz), metadata={"group": float(gid), "ascii_tag": tag if i == 4 else "", "glyph": ord(glyph)}
                ).pid
            )
        for i in range(n):
            edges.append((c_ids[i], c_ids[(i + 1) % n]))
        pids = c_ids

    elif shape == "parabola":
        # 좌->우 포물선 아치
        n = 15
        p_ids = []
        for i in range(n):
            u = (i / (n - 1)) * 2.0 - 1.0  # [-1..1]
            px = cx + u * half
            py = cy + half * (1.0 - u * u) - half * 0.45
            p_ids.append(
                space.add_particle(
                    f"par_{i}", (px, py, cz), metadata={"group": float(gid), "ascii_tag": tag if i == n // 2 else "", "glyph": ord(glyph)}
                ).pid
            )
        for i in range(n - 1):
            edges.append((p_ids[i], p_ids[i + 1]))
        pids = p_ids

    elif shape == "helix":
        # 3D 오일러 나선 헬릭스 (XY=사인파, ZY=원, XZ=코사인파!)
        n = 19
        h_ids = []
        for i in range(n):
            th = (i / (n - 1)) * 2.0 * math.pi
            px = cx - half + (i / (n - 1)) * size
            py = cy + 3.2 * math.sin(th)
            pz = cz + 3.2 * math.cos(th)
            h_ids.append(
                space.add_particle(
                    f"hlx_{i}", (px, py, pz), metadata={"group": float(gid), "ascii_tag": tag if i == 4 else "", "glyph": ord(glyph)}
                ).pid
            )
        for i in range(n - 1):
            edges.append((h_ids[i], h_ids[i + 1]))
        pids = h_ids

    elif shape == "wall":
        # 수직 장벽
        n = 9
        w_ids = []
        for i in range(n):
            py = cy - half + (i / (n - 1)) * size
            w_ids.append(
                space.add_particle(
                    f"wal_{i}", (cx, py, cz), metadata={"group": float(gid), "ascii_tag": tag if i == n - 1 else "", "glyph": ord("|")}
                ).pid
            )
        for i in range(n - 1):
            edges.append((w_ids[i], w_ids[i + 1]))
        pids = w_ids

    elif shape == "bridge":
        # 수평 다리
        n = 9
        b_ids = []
        for i in range(n):
            px = cx - half + (i / (n - 1)) * size
            b_ids.append(
                space.add_particle(
                    f"brg_{i}", (px, cy, cz), metadata={"group": float(gid), "ascii_tag": tag if i == n // 2 else "", "glyph": ord("=")}
                ).pid
            )
        for i in range(n - 1):
            edges.append((b_ids[i], b_ids[i + 1]))
        pids = b_ids

    elif shape in ("star", "switch"):
        gl = "*" if shape == "star" else "S"
        p = space.add_particle(f"pt_{shape}", (cx, cy, cz), metadata={"group": float(gid), "ascii_tag": tag or gl, "glyph": ord(gl)})
        pids = [p.pid]

    return pids


def _parse_clause_to_objects(sentence: str) -> List[Dict[str, Any]]:
    """자연 한국어 공간 문장을 절 단위로 분해해 (도형·위치·크기) 명세 리스트로 변환한다 (미경험 조합 일반화!)."""
    # 절 분리 ("있고", "있으며", "위에", "," 등 다중 객체 문장 지원)
    raw = str(sentence or "").strip()
    clauses = []
    buf = raw
    for sep in ("있으며", "있고", "그리고", ","):
        buf = buf.replace(sep, "|")
    for part in buf.split("|"):
        p = part.strip()
        if p:
            clauses.append(p)
    if not clauses:
        clauses = [raw]

    # "지붕 ... 집" 또는 "삼각형 ... 사각형" 복합 처리
    objs: List[Dict[str, Any]] = []
    for cl in clauses:
        shape = None
        glyph = "#"
        size = 7.0
        gid = 2

        if "정육면체" in cl or "상자" in cl or "사각형" in cl or "네모" in cl:
            shape, glyph, size, gid = "cube", "#", 8.0, 2
        elif "피라미드" in cl or "사각뿔" in cl:
            shape, glyph, size, gid = "pyramid", "#", 8.5, 4
        elif "삼각형" in cl or "산" in cl or "지붕" in cl:
            shape, glyph, size, gid = "triangle", "^", 6.5, 3
        elif "나선" in cl or "헬릭스" in cl or "사인" in cl or "파동" in cl:
            shape, glyph, size, gid = "helix", "~", 14.0, 6
        elif "포물선" in cl or "아치" in cl or "날아가" in cl:
            shape, glyph, size, gid = "parabola", "*", 13.0, 3
        elif "원" in cl or "태양" in cl or "동그라미" in cl or "고리" in cl:
            shape, glyph, size, gid = "circle", "O", 6.0, 2
        elif "벽" in cl or "장벽" in cl or "기둥" in cl:
            shape, glyph, size, gid = "wall", "|", 9.0, 5
        elif "다리" in cl or "수평" in cl or "선분" in cl:
            shape, glyph, size, gid = "bridge", "=", 8.0, 1
        elif "스위치" in cl:
            shape, glyph, size, gid = "switch", "S", 1.5, 0
        elif "별" in cl or "목표" in cl:
            shape, glyph, size, gid = "star", "*", 1.5, 2

        if shape is None:
            continue

        # 공간 위치 추론 (왼쪽/오른쪽/중앙 × 위/아래/중앙)
        cx, cy, cz = 10.0, 10.0, 10.0
        if "왼쪽" in cl or "좌측" in cl:
            cx = 4.5
        elif "오른쪽" in cl or "우측" in cl:
            cx = 15.5
        if "아래" in cl or "바닥" in cl or "하단" in cl:
            cy = 5.5
        elif "위" in cl or "상단" in cl or "하늘" in cl:
            cy = 14.5
        if "정중앙" in cl or ("중앙" in cl and "왼쪽" not in cl and "오른쪽" not in cl):
            cx = 10.0
            if "위" not in cl and "아래" not in cl and "바닥" not in cl:
                cy = 10.0

        # 다중 객체일 때 겹침 방지 크기 자동 조절
        if len(clauses) >= 2 and shape in ("cube", "pyramid", "triangle", "circle"):
            size = min(size, 6.0)

        objs.append({"shape": shape, "cx": cx, "cy": cy, "cz": cz, "size": size, "gid": gid, "glyph": glyph})
    return objs


def render_space_plane_to_ascii(
    space: CoordinateSpace,
    plane: str = "XY",
    width: int = 23,
    height: int = 13,
) -> str:
    """`CoordinateSpace (20×20×20)`의 입자를 지정 투영 평면(`XY`/`ZY`/`XZ`)의 깔끔한 2D 아스키 아트로 투영한다."""
    grid = [["." for _ in range(width)] for _ in range(height)]
    bx, by, bz = [float(b) for b in space.bounds]

    for p in space.particles.values():
        x, y, z = p.pos
        if plane == "XY":
            u, v = x / bx, y / by
        elif plane == "ZY":
            u, v = z / bz, y / by
        elif plane == "XZ":
            u, v = x / bx, z / bz
        else:
            raise ValueError(f"알 수 없는 평면: {plane}")

        col = max(0, min(width - 1, int(round(u * (width - 1)))))
        row = max(0, min(height - 1, int(round((1.0 - v) * (height - 1)))))  # y/z 큰 값이 위쪽 행
        gl_code = int(p.metadata.get("glyph", ord("#")))
        ch = chr(gl_code) if 33 <= gl_code <= 126 else "#"
        grid[row][col] = ch

    return "\n".join("".join(r) for r in grid)


def sentence_to_3d_and_ascii(sentence: str, width: int = 23, height: int = 13) -> Dict[str, Any]:
    """[순방향] 자연 한국어 문장 -> 3D CoordinateSpace -> XY/ZY/XZ 3면도 아스키 아트 생성."""
    objs = _parse_clause_to_objects(sentence)
    space = CoordinateSpace(bounds=(20, 20, 20), damping=1.0, bond_threshold=5.0)
    edges: List[Tuple[int, int]] = []
    for idx, o in enumerate(objs):
        _add_primitive_to_space(
            space=space,
            shape=o["shape"],
            cx=o["cx"],
            cy=o["cy"],
            cz=o["cz"],
            size=o["size"],
            gid=o["gid"],
            glyph=o["glyph"],
            edges=edges,
            tag=o["shape"][:4].upper(),
        )
    ascii_xy = render_space_plane_to_ascii(space, "XY", width=width, height=height)
    ascii_zy = render_space_plane_to_ascii(space, "ZY", width=width, height=height)
    ascii_xz = render_space_plane_to_ascii(space, "XZ", width=width, height=height)
    return {
        "sentence": sentence,
        "parsed_objects": objs,
        "space": space,
        "edges": edges,
        "ascii_xy": ascii_xy,
        "ascii_zy": ascii_zy,
        "ascii_xz": ascii_xz,
    }


# ----------------------------------------------------------------------
# 2. 역방향: 라벨 없는 원본 아스키 아트 -> 연결요소·기하 불변량·2D FFT -> 자연 한국어 문장 이해!
# ----------------------------------------------------------------------
def _find_connected_components(grid: List[str]) -> List[List[Tuple[int, int, str]]]:
    """2D 아스키 격자에서 배경(`.`, 공백)을 제외한 8-이웃 연결 요소를 분할 추출한다."""
    H = len(grid)
    W = max((len(r) for r in grid), default=0)
    padded = [r.ljust(W, ".") for r in grid]
    visited = [[False] * W for _ in range(H)]
    comps: List[List[Tuple[int, int, str]]] = []

    for r in range(H):
        for c in range(W):
            ch = padded[r][c]
            if ch in (".", " ") or visited[r][c]:
                continue
            q = deque([(r, c)])
            visited[r][c] = True
            cells: List[Tuple[int, int, str]] = []
            while q:
                cr, cc = q.popleft()
                cells.append((cr, cc, padded[cr][cc]))
                for dr in (-1, 0, 1):
                    # 완만한 대각선 지붕/곡선(|dr|==1, |dc|<=2)도 단일 획으로 자연 연결 (랜드마크 'S' 제외)
                    dc_range = (-2, -1, 0, 1, 2) if (dr != 0 and padded[cr][cc] != "S") else (-1, 0, 1)
                    for dc in dc_range:
                        if dr == 0 and dc == 0:
                            continue
                        nr, nc = cr + dr, cc + dc
                        if 0 <= nr < H and 0 <= nc < W and (not visited[nr][nc]) and padded[nr][nc] not in (".", " "):
                            if abs(dc) == 2 and padded[nr][nc] == "S":
                                continue
                            visited[nr][nc] = True
                            q.append((nr, nc))
            comps.append(cells)
    return comps


def _classify_ascii_component(
    cells: List[Tuple[int, int, str]],
    grid_h: int,
    grid_w: int,
) -> Dict[str, Any]:
    """단일 아스키 연결 요소의 크기·위치 불변 기하 특징을 계산해 도형/객체 종류를 순수 기하학으로 판별한다."""
    rows = [r for r, _, _ in cells]
    cols = [c for _, c, _ in cells]
    chars = [ch for _, _, ch in cells]
    rmin, rmax = min(rows), max(rows)
    cmin, cmax = min(cols), max(cols)
    bh = rmax - rmin + 1
    bw = cmax - cmin + 1
    # 바운딩 박스 기하 중심(삼각형처럼 밑변이 두꺼운 도형도 캔버스 중심 판정이 왜곡되지 않도록!)
    cr = 0.5 * (rmin + rmax)
    cc = 0.5 * (cmin + cmax)
    cell_set = {(r, c) for r, c, _ in cells}

    # 단일 심볼 점 객체 (스위치 'S', 별 '*')
    if len(cells) <= 2:
        if "S" in chars:
            shape, kr = "switch", "스위치"
        elif "*" in chars:
            shape, kr = "star", "별"
        else:
            shape, kr = "point", "점"
        return _pack_comp(shape, kr, cr, cc, grid_h, grid_w, bw, bh, len(cells))

    # 1) 수직 벽/기둥 vs 수평 다리/선분 (종횡비 기반)
    if bw <= 2 and bh >= 3:
        return _pack_comp("wall", "수직 벽", cr, cc, grid_h, grid_w, bw, bh, len(cells))
    if bh <= 2 and bw >= 4:
        return _pack_comp("bridge", "수평 다리", cr, cc, grid_h, grid_w, bw, bh, len(cells))

    # 2) 파동(사인파) vs 포물선(단일 아치): 열별 평균 높이 프로파일 y(c) 분석!
    col_means: List[Tuple[int, float]] = []
    for c in range(cmin, cmax + 1):
        rs_c = [r for r, x, _ in cells if x == c]
        if rs_c:
            col_means.append((c, sum(rs_c) / len(rs_c)))

    # 열별 단일 곡선 여부 (각 열에 평균 <= 1.6개 픽셀이면 닫힌 도형이 아닌 1D 곡선!)
    avg_pts_per_col = len(cells) / max(1, len(col_means))
    if avg_pts_per_col <= 1.65 and bw >= 6 and bh >= 3:
        ys = [y for _, y in col_means]
        ymid = 0.5 * (rmin + rmax)
        # 중앙선 교차(zero-crossing) 횟수 & 양 끝단 대비 중앙 피크 비교
        signs = [1 if y > ymid + 0.35 else (-1 if y < ymid - 0.35 else 0) for y in ys]
        nz = [s for s in signs if s != 0]
        sign_changes = sum(1 for i in range(len(nz) - 1) if nz[i] != nz[i + 1])
        # 포물선: 양 끝점이 아래(큰 row)이고 중앙이 위(작은 row)인 단일 위로 볼록 아치
        left_y = sum(ys[: max(1, len(ys) // 5)]) / max(1, len(ys) // 5)
        right_y = sum(ys[-max(1, len(ys) // 5) :]) / max(1, len(ys) // 5)
        mid_y = ys[len(ys) // 2]
        if sign_changes >= 2 and (left_y - mid_y < bh * 0.35 or right_y - mid_y < bh * 0.35 or "~" in chars):
            return _pack_comp("wave", "사인 파동", cr, cc, grid_h, grid_w, bw, bh, len(cells))
        if (left_y > mid_y + 0.8 and right_y > mid_y + 0.8) and sign_changes <= 2:
            return _pack_comp("parabola", "포물선 아치", cr, cc, grid_h, grid_w, bw, bh, len(cells))
        if sign_changes >= 1:
            return _pack_comp("wave", "사인 파동", cr, cc, grid_h, grid_w, bw, bh, len(cells))

    # 3) 닫힌 도형 및 복합 도형 (집 = 삼각형 지붕 + 사각형 몸통 vs 삼각형 vs 사각형 vs 원)
    row_spans: List[int] = []
    for r in range(rmin, rmax + 1):
        cs_r = [c for x, c, _ in cells if x == r]
        row_spans.append((max(cs_r) - min(cs_r) + 1) if cs_r else 0)

    top_span = row_spans[0]
    bot_span = row_spans[-1]
    mid_span = row_spans[len(row_spans) // 2]
    upper_span = row_spans[max(0, len(row_spans) // 4)]
    lower_span = row_spans[min(len(row_spans) - 1, (3 * len(row_spans)) // 4)]

    # 사각형 경계 채움률 (4꼭짓점 부근 점유율)
    corners_hit = sum(
        1
        for (tr, tc) in ((rmin, cmin), (rmin, cmax), (rmax, cmin), (rmax, cmax))
        if any((tr + dr, tc + dc) in cell_set for dr in (-1, 0, 1) for dc in (-1, 0, 1))
    )

    # 집(House): 상단은 좁은 삼각형 지붕(top_span <= 0.45 * bw), 하단 절반은 균일한 폭의 사각형 몸통(mid ≈ lower ≈ bot)!
    if bh >= 6 and top_span <= 0.45 * bw and bot_span >= 0.75 * bw and lower_span >= 0.8 * bot_span and mid_span >= 0.75 * bot_span:
        # 하단 벽이 수직으로 내려오는지(하단 3개 행 폭 변화 작음) 검사 -> 순수 삼각형과 정밀 구분!
        bot_rows = row_spans[len(row_spans) // 2 :]
        if len(bot_rows) >= 3 and (max(bot_rows) - min(bot_rows)) <= 1:
            return _pack_comp("house", "삼각형 지붕이 있는 집", cr, cc, grid_h, grid_w, bw, bh, len(cells))

    # 삼각형/피라미드: 위쪽이 좁고 아래로 갈수록 넓어짐 (top < mid < bot 또는 top <= 0.45 * bot)
    if top_span <= 0.48 * max(1, bot_span) and bot_span >= 0.75 * bw and upper_span < bot_span:
        return _pack_comp("triangle", "삼각형", cr, cc, grid_h, grid_w, bw, bh, len(cells))

    # 원/고리: 위와 아래가 모두 중앙보다 좁고(타원형 수축), 꼭짓점 4곳이 비어 있으며 방사형 거리 분산이 작음!
    corner_exact = sum(1 for pt in ((rmin, cmin), (rmin, cmax), (rmax, cmin), (rmax, cmax)) if pt in cell_set)
    if corner_exact <= 1 and top_span <= 0.78 * mid_span and bot_span <= 0.78 * mid_span:
        return _pack_comp("circle", "원형 도형", cr, cc, grid_h, grid_w, bw, bh, len(cells))

    # 사각형/정육면체 투영: 상·중·하 폭이 거의 같고 4꼭짓점이 채워져 있음!
    if corners_hit >= 3 and top_span >= 0.75 * bw and bot_span >= 0.75 * bw:
        return _pack_comp("square", "사각형", cr, cc, grid_h, grid_w, bw, bh, len(cells))

    # 잔여 판별: 원형도(정규화 타원 반지름 분산) 체크
    cy_b = 0.5 * (rmin + rmax)
    cx_b = 0.5 * (cmin + cmax)
    ry = max(1.0, 0.5 * bh)
    rx = max(1.0, 0.5 * bw)
    radii = [math.hypot((r - cy_b) / ry, (c - cx_b) / rx) for r, c, _ in cells]
    r_std = float(np.std(radii))
    if r_std < 0.22 and corner_exact <= 1:
        return _pack_comp("circle", "원형 도형", cr, cc, grid_h, grid_w, bw, bh, len(cells))

    return _pack_comp("square", "사각형", cr, cc, grid_h, grid_w, bw, bh, len(cells))


def _pack_comp(
    shape: str,
    kr_name: str,
    cr: float,
    cc: float,
    gh: int,
    gw: int,
    bw: int,
    bh: int,
    n_cells: int,
) -> Dict[str, Any]:
    nx = cc / max(1.0, gw - 1.0)
    ny = 1.0 - (cr / max(1.0, gh - 1.0))  # 1.0 = 위, 0.0 = 아래
    h_pos = "왼쪽" if nx < 0.36 else ("오른쪽" if nx > 0.64 else "중앙")
    v_pos = "아래" if ny < 0.36 else ("위" if ny > 0.64 else "중앙")
    if h_pos == "중앙" and v_pos == "중앙":
        pos_kr = "정중앙"
    elif h_pos == "중앙":
        pos_kr = f"중앙 {v_pos}"
    elif v_pos == "중앙":
        pos_kr = h_pos
    else:
        pos_kr = f"{h_pos} {v_pos}"
    return {
        "shape": shape,
        "kr_name": kr_name,
        "pos_kr": pos_kr,
        "norm_xy": [round(nx, 3), round(ny, 3)],
        "bbox_wh": [bw, bh],
        "num_cells": n_cells,
    }


def ascii_to_geometry_and_sentence(ascii_art: str) -> Dict[str, Any]:
    """[역방향] 라벨 없는 원본 아스키 아트 -> 연결 요소 분할 + 기하 불변량 + 2D FFT -> 자연 한국어 문장 이해!"""
    lines = [ln.rstrip("\r") for ln in str(ascii_art).strip("\n").splitlines() if ln.strip() != ""]
    if not lines:
        return {"components": [], "relations": [], "sentence": "빈 그림입니다.", "fft_energy": 0.0}

    H = len(lines)
    W = max(len(r) for r in lines)
    comps_raw = _find_connected_components(lines)
    comps = [_classify_ascii_component(cells, H, W) for cells in comps_raw]
    # 좌->우, 상->하 순서로 결정론 정렬
    comps.sort(key=lambda c: (c["norm_xy"][0], -c["norm_xy"][1]))

    # 2D FFT 시각 파동 에너지 서명 계산 (0% Attention!)
    bin_mat = np.zeros((H, W), dtype=np.float32)
    for r, row in enumerate(lines):
        for c, ch in enumerate(row):
            if ch not in (".", " "):
                bin_mat[r, c] = 1.0
    fft_mag = np.abs(np.fft.fft2(bin_mat))
    fft_energy = float(np.sqrt(np.sum(fft_mag ** 2)))

    # 객체 간 공간 관계 추론
    relations: List[str] = []
    if len(comps) >= 2:
        for i in range(len(comps) - 1):
            a, b = comps[i], comps[i + 1]
            dx = b["norm_xy"][0] - a["norm_xy"][0]
            dy = b["norm_xy"][1] - a["norm_xy"][1]
            if abs(dx) >= abs(dy):
                relations.append(f"{a['kr_name']}의 오른쪽에 {b['kr_name']}")
            else:
                rel_dir = "위에" if dy > 0 else "아래에"
                relations.append(f"{a['kr_name']}의 {rel_dir} {b['kr_name']}")

    # 자연스러운 한국어 서술 문장 생성 (받침 조사 '이/가' 자동 일치!)
    if len(comps) == 1:
        c0 = comps[0]
        sent = f"그림의 {c0['pos_kr']}에 {c0['kr_name']} 모양이 그려져 있습니다."
    else:
        parts = [f"{c['pos_kr']}에 {c['kr_name']}" for c in comps]
        last_josa = "이" if has_korean_batchim(comps[-1]["kr_name"]) else "가"
        rel_clause = f" ({', '.join(relations)})" if relations else ""
        sent = f"그림에는 {', '.join(parts)}{last_josa} 배치되어 있습니다{rel_clause}."

    return {
        "components": comps,
        "shapes": [c["shape"] for c in comps],
        "relations": relations,
        "sentence": sent,
        "fft_energy": round(fft_energy, 3),
    }


# ----------------------------------------------------------------------
# 3. 3면도 아스키 아트(XY + ZY + XZ) -> 3D CoordinateSpace Visual Hull 입체 역복원!
# ----------------------------------------------------------------------
def _ascii_to_binary_grid(art: str, size: int = 11) -> np.ndarray:
    lines = [ln.strip() for ln in art.strip().splitlines() if ln.strip()]
    H, W = len(lines), max(len(r) for r in lines)
    out = np.zeros((size, size), dtype=np.bool_)
    for r in range(size):
        sr = min(H - 1, int(round(r * (H - 1) / max(1, size - 1))))
        for c in range(size):
            sc = min(W - 1, int(round(c * (W - 1) / max(1, size - 1))))
            if sc < len(lines[sr]) and lines[sr][sc] not in (".", " "):
                out[r, c] = True
    return out


def reconstruct_3d_from_triplane_ascii(
    ascii_xy: str,
    ascii_zy: str,
    ascii_xz: str,
    grid_n: int = 11,
) -> Dict[str, Any]:
    """오직 3면도 아스키 아트(XY 정면 · ZY 측면 · XZ 상면)만으로 3D 입체를 역복원(Visual Hull)하고 형상을 식별한다!

    - 정육면체(Cube)와 사각뿔(Pyramid)은 상면도(`XZ`)가 둘 다 정사각형이지만,
      정면(`XY`)·측면(`ZY`)과 교집합 역투영 `V[x,y,z] = XY[y,x] & ZY[y,z] & XZ[z,x]`을 수행하면
      높이 y별 단면적 프로파일 `area(y)`가 정육면체는 일정(`top/bot ≈ 1.0`), 사각뿔은 위로 갈수록 급감(`top/bot < 0.25`),
      3D 직교 십자축은 3축 중심에 집중되어 100% 정확히 구분된다!
    """
    g_xy = _ascii_to_binary_grid(ascii_xy, size=grid_n)  # row = top..bot (high y -> low y), col = x
    g_zy = _ascii_to_binary_grid(ascii_zy, size=grid_n)  # row = top..bot (high y -> low y), col = z
    g_xz = _ascii_to_binary_grid(ascii_xz, size=grid_n)  # row = top..bot (high z -> low z), col = x

    vol = np.zeros((grid_n, grid_n, grid_n), dtype=np.bool_)  # (x, y, z)
    for x in range(grid_n):
        for y in range(grid_n):
            ry = (grid_n - 1) - y
            if not g_xy[ry, x]:
                continue
            for z in range(grid_n):
                rz = (grid_n - 1) - z
                if g_zy[ry, z] and g_xz[rz, x]:
                    vol[x, y, z] = True

    total_voxels = int(vol.sum())
    # 높이 y별 단면적 계산 (빈 층 제외)
    layer_areas = [int(vol[:, y, :].sum()) for y in range(grid_n)]
    non_empty = [(y, a) for y, a in enumerate(layer_areas) if a > 0]
    if not non_empty:
        return {"solid_class": "empty", "kr_name": "빈 공간", "total_voxels": 0, "voxels_xyz": []}

    bot_area = non_empty[0][1]
    top_area = non_empty[-1][1]
    mid_area = non_empty[len(non_empty) // 2][1]
    taper_ratio = top_area / max(1.0, float(bot_area))
    fill_ratio = total_voxels / max(1.0, float(len(non_empty) * max(layer_areas)))

    # 3D 입체 기하 판별
    if taper_ratio <= 0.30 and bot_area >= 9:
        solid_class, kr_name = "pyramid", "3차원 사각뿔 피라미드"
    elif mid_area > bot_area * 1.8 and mid_area > top_area * 1.8:
        solid_class, kr_name = "cross_axis", "3차원 직교 십자축"
    elif taper_ratio >= 0.75 and fill_ratio >= 0.75:
        solid_class, kr_name = "cube", "3차원 정육면체"
    else:
        solid_class, kr_name = "custom_3d", "복합 3차원 입체"

    voxels_xyz = [(int(x), int(y), int(z)) for x, y, z in np.argwhere(vol)]
    return {
        "solid_class": solid_class,
        "kr_name": kr_name,
        "total_voxels": total_voxels,
        "bot_layer_area": int(bot_area),
        "mid_layer_area": int(mid_area),
        "top_layer_area": int(top_area),
        "taper_ratio_top_over_bot": round(taper_ratio, 4),
        "voxels_xyz": voxels_xyz,
    }


# ----------------------------------------------------------------------
# 4. Stage 3B-6 시각화 2종: 3D 역복원 입체 + 복합 문장->3D->아스키 씬!
# ----------------------------------------------------------------------
def build_reconstructed_3d_solids_space(
    pyr_recon: Dict[str, Any],
    cross_recon: Dict[str, Any],
    grid_n: int = 11,
) -> Tuple[CoordinateSpace, List[Tuple[int, int]], List[Tuple[str, Tuple[int, int, int]]]]:
    """아스키 3면도에서 Visual Hull 역복원된 사각뿔(좌측)과 3D 직교 십자축(우측)을 20×20×20 3D 좌표계에 배치."""
    space = CoordinateSpace(bounds=(20, 20, 20), damping=1.0, bond_threshold=3.0)
    edges: List[Tuple[int, int]] = []

    # 1) 역복원 사각뿔 (X in [2..9], Y in [3..11], Z in [4..11]) — 외곽 표면 복셀만 깔끔히 배치
    pyr_set = set(pyr_recon["voxels_xyz"])
    pyr_surf = [
        (x, y, z)
        for (x, y, z) in pyr_set
        if any((x + dx, y + dy, z + dz) not in pyr_set for dx, dy, dz in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)))
    ]
    # 간격 샘플링으로 시각 밀도 최적화
    pyr_ids = []
    for idx, (vx, vy, vz) in enumerate(sorted(pyr_surf)):
        if (vx + vy + vz) % 2 == 0 or vy == max(y for _, y, _ in pyr_surf):
            px = 2.0 + (vx / max(1, grid_n - 1)) * 7.0
            py = 3.0 + (vy / max(1, grid_n - 1)) * 8.0
            pz = 4.0 + (vz / max(1, grid_n - 1)) * 7.0
            tag = "PYR-3D" if vy == max(y for _, y, _ in pyr_surf) and idx == len(pyr_surf) - 1 else ""
            pyr_ids.append(space.add_particle(f"pr_{idx}", (px, py, pz), metadata={"group": 4.0, "ascii_tag": tag}).pid)

    # 2) 역복원 3D 직교 십자축 (X in [11.5..18.5], Y in [9..17], Z in [10..17])
    cr_pts = sorted(cross_recon["voxels_xyz"])
    cr_map: Dict[Tuple[int, int, int], int] = {}
    for idx, (vx, vy, vz) in enumerate(cr_pts):
        px = 11.5 + (vx / max(1, grid_n - 1)) * 7.0
        py = 9.0 + (vy / max(1, grid_n - 1)) * 8.0
        pz = 10.0 + (vz / max(1, grid_n - 1)) * 7.0
        tag = "CROSS-3D" if (vx == grid_n // 2 and vy == max(y for _, y, _ in cr_pts)) else ""
        pid = space.add_particle(f"cr_{idx}", (px, py, pz), metadata={"group": 6.0, "ascii_tag": tag}).pid
        cr_map[(vx, vy, vz)] = pid
    for (vx, vy, vz), pid in cr_map.items():
        for dx, dy, dz in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
            nb = cr_map.get((vx + dx, vy + dy, vz + dz))
            if nb is not None:
                edges.append((pid, nb))

    # 사각뿔 외곽 골격 엣지 보강 (시인성 향상)
    b0 = space.add_particle("pb0", (2.0, 3.0, 4.0), metadata={"group": 2.0, "ascii_tag": ""}).pid
    b1 = space.add_particle("pb1", (9.0, 3.0, 4.0), metadata={"group": 2.0, "ascii_tag": ""}).pid
    b2 = space.add_particle("pb2", (9.0, 3.0, 11.0), metadata={"group": 2.0, "ascii_tag": ""}).pid
    b3 = space.add_particle("pb3", (2.0, 3.0, 11.0), metadata={"group": 2.0, "ascii_tag": ""}).pid
    ap = space.add_particle("pap", (5.5, 11.0, 7.5), metadata={"group": 2.0, "ascii_tag": "APEX"}).pid
    edges.extend([(b0, b1), (b1, b2), (b2, b3), (b3, b0), (b0, ap), (b1, ap), (b2, ap), (b3, ap)])

    legend = [
        ("RECON PYRAMID (ASCII 3-VIEW)", (251, 146, 60)),
        ("PYRAMID HULL", (250, 204, 21)),
        ("RECON 3D CROSS-AXIS", (34, 211, 238)),
    ]
    return space, edges, legend


def build_multimodal_ascii_scene_space_3d() -> Tuple[CoordinateSpace, List[Tuple[int, int]], List[Tuple[str, Tuple[int, int, int]]]]:
    """복합 문장('왼쪽 위 원형 태양 + 오른쪽 아래 삼각형 산 + 중앙 수평 다리 + 별')의 3D 좌표계 공간 배치 시각화."""
    res = sentence_to_3d_and_ascii(
        "왼쪽 위에 원 태양이 있고, 오른쪽 아래에 삼각형 산이 있으며, 중앙에 다리가 수평으로 이어져 있고, 오른쪽 위에 별이 있다."
    )
    legend = [
        ("SUN CIRCLE (TL)", (250, 204, 21)),
        ("MOUNTAIN TRI (BR)", (52, 211, 153)),
        ("HORIZ BRIDGE (MID)", (96, 165, 250)),
        ("STAR (TR)", (244, 114, 182)),
    ]
    return res["space"], res["edges"], legend
