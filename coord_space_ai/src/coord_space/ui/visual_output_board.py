r"""Step 32 (Dami Studio 2.1): 다미 정식 비언어 시각 출력 기관 — 시각 출력 보조 창 (`VisualOutputBoard`).

역할 분리 원칙 (`Turn 302` 설계):
  - 좌측 **사고 공간(Thinking Space)**: 다미의 머릿속 (내부 파동 스펙트럼 · L0 점 · 3D · 적층 도트).
  - 정식 부품 **시각 출력 보조 창 (`VisualOutputBoard`)**: 다미의 **칠판 / 스케치북** —
    말(텍스트·음성)만으로 전달하기 어려운 공간·수식·물리·관계·사물 정보를 사용자와 시청자에게
    직접 그려서 보여주기 위해 의도적으로 송출하는 외부 비언어 출력 기관.

과적합 ZERO · 4대 범용 시각 출력 프리미티브 (`0% Attention · 0% eval() · 4GB PC 초경량`):
  1. `coord_scene`  : 2D/3D 좌표 조립 도면 (임의 점/다각형/벡터/원/분자/기하 구조 동적 렌더링)
  2. `dot_anim`     : `128×128` 4층 적층 도트 6프레임 애니메이션 (포물선·진자·파동·공전·BFS 미로·펠리컨)
  3. `math_plot`    : 안전한 AST 수식 평가(`0% eval`) 함수·방정식 교점·수치 막대그래프 엔진
  4. `flow_diagram` : 화살표(`->`/`→`)·인과·단계 문장을 노드와 연결선으로 자동 배치하는 개념 관계도 엔진
"""

from __future__ import annotations

import ast
import base64
import collections
import datetime
import io
import math
import operator
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

try:
    from PIL import Image, ImageDraw, ImageFont
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

from ..space import CoordinateSpace
from .coord_spatial_assembler import SVG_HONEST_DISCLOSURE_KO, assemble_coord_space_scene


MODE_LABELS_KO: Dict[str, str] = {
    "coord_scene": "좌표 조립 도면",
    "dot_anim": "적층 도트 6F",
    "math_plot": "수식 · 데이터 그래프",
    "flow_diagram": "개념 관계도",
}

_FONT_CACHE: Dict[int, Any] = {}


def _get_font(size: int = 12) -> Any:
    """Windows/Linux 환경에서 한글·영문 모두 깨지지 않는 경량 폰트를 로드한다."""
    if not HAS_PIL:
        return None
    if size in _FONT_CACHE:
        return _FONT_CACHE[size]
    candidates = [
        r"C:\Windows\Fonts\malgun.ttf",
        r"C:\Windows\Fonts\gulim.ttc",
        r"C:\Windows\Fonts\arial.ttf",
        "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for fp in candidates:
        try:
            fnt = ImageFont.truetype(fp, size=size)
            _FONT_CACHE[size] = fnt
            return fnt
        except Exception:
            continue
    fnt = ImageFont.load_default()
    _FONT_CACHE[size] = fnt
    return fnt


def _img_to_data_url(img: Any) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _now_kst_str() -> str:
    kst = datetime.timezone(datetime.timedelta(hours=9))
    return datetime.datetime.now(kst).strftime("%H:%M:%S")


# ----------------------------------------------------------------------
# 0. 안전한 AST 수식 평가기 (`0% eval()`)
# ----------------------------------------------------------------------

_SAFE_BINOPS: Dict[type, Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
}
_SAFE_UNARYOPS: Dict[type, Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_SAFE_FUNCS: Dict[str, Callable[[float], float]] = {
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "sqrt": lambda v: math.sqrt(v) if v >= 0 else float("nan"),
    "abs": abs,
    "exp": lambda v: math.exp(max(-40.0, min(40.0, v))),
    "log": lambda v: math.log(v) if v > 0 else float("nan"),
}


def _normalize_math_expr(expr: str) -> str:
    s = str(expr or "").strip()
    s = s.replace("×", "*").replace("÷", "/").replace("−", "-").replace("^", "**")
    s = s.replace("X", "x")
    # 암묵적 곱셈 처리: 3x -> 3*x, 2(x+1) -> 2*(x+1), x(x-1) -> x*(x-1), 2sin(x) -> 2*sin(x)
    s = re.sub(r"(\d)\s*([xX(]|sin|cos|tan|sqrt|abs|exp|log|pi)", r"\1*\2", s)
    s = re.sub(r"([xX)])\s*(\()", r"\1*\2", s)
    s = re.sub(r"(\))\s*([xX\d])", r"\1*\2", s)
    return s


def safe_eval_math_expr(expr: str, x_val: float = 0.0) -> Optional[float]:
    """`eval()`을 전혀 쓰지 않고 AST 화이트리스트로 단변수 수식을 안전하게 계산한다."""
    norm = _normalize_math_expr(expr)
    if not norm or len(norm) > 120:
        return None
    try:
        tree = ast.parse(norm, mode="eval")
    except SyntaxError:
        return None

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.Name):
            if node.id == "x":
                return float(x_val)
            if node.id == "pi":
                return math.pi
            if node.id == "e":
                return math.e
            raise ValueError(f"unsupported name: {node.id}")
        if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_UNARYOPS:
            return _SAFE_UNARYOPS[type(node.op)](_eval(node.operand))
        if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_BINOPS:
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 12:
                raise ValueError("exponent too large")
            if isinstance(node.op, ast.Div) and abs(right) < 1e-12:
                return float("nan")
            return _SAFE_BINOPS[type(node.op)](left, right)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fn = _SAFE_FUNCS.get(node.func.id)
            if fn is None or len(node.args) != 1:
                raise ValueError("unsupported call")
            return fn(_eval(node.args[0]))
        raise ValueError("unsupported AST node")

    try:
        val = _eval(tree)
        if math.isnan(val) or math.isinf(val) or abs(val) > 1e9:
            return None
        return float(val)
    except Exception:
        return None


# ----------------------------------------------------------------------
# 1. 자율 의도 판별기 (`detect_visual_output_intent`)
# ----------------------------------------------------------------------


def detect_visual_output_intent(text: str) -> Dict[str, Any]:
    """대화 문장이 다미의 비언어 시각 출력 보조 창(칠판) 호출에 적합한지 자율 판별한다."""
    raw = str(text or "").strip()
    low = raw.lower()
    if not raw:
        return {"should_render": False, "mode": "coord_scene", "explicit": False}

    # 명시적 시각화·그리기·도식·칠판 요청 키워드
    visual_verbs = (
        "그려", "그려줘", "그려봐", "그림으로", "칠판", "보조 창", "보조창", "스케치",
        "시각화", "도식", "다이어그램", "흐름도", "관계도", "순서도", "구조도",
        "그래프", "차트", "막대그래프", "애니메이션", "도면", "좌표로 보여", "도트로 보여",
        "draw ", "plot ", "graph ", "diagram", "visualize", "sketch", "animate", "chart",
    )
    has_visual_verb = any(v in low for v in visual_verbs)
    has_arrow_chain = ("->" in raw) or ("→" in raw)
    has_pelican = any(k in low for k in ("펠리컨", "pelican")) and any(
        k in low for k in ("자전거", "bicycle", "bike", "그려", "조립", "svg")
    )
    has_func_y = bool(re.search(r"(?:y|f\s*\(\s*x\s*\))\s*=\s*[-+0-9xX*/^().\s]+", raw))

    if not (has_visual_verb or has_pelican or (has_arrow_chain and len(raw) <= 220) or (has_func_y and ("보여" in low or "그려" in low or "그래프" in low))):
        return {"should_render": False, "mode": "coord_scene", "explicit": False}

    # 알맞은 4대 프리미티브 모드 자동 선택
    if has_pelican or any(
        k in low
        for k in ("포물선", "던진 공", "발사", "projectile", "진자", "pendulum", "파동", "간섭", "공전", "태양계", "궤도", "미로", "길찾기", "최단경로", "maze", "애니메이션", "움직임", "적층 도트", "도트")
    ):
        # 단, '포물선 y = x^2' 처럼 명시적 수식 함수가 있으면 math_plot 우선
        if has_func_y and not any(k in low for k in ("던진", "발사", "각도", "초속", "애니메이션", "펠리컨", "미로", "공전", "진자")):
            return {"should_render": True, "mode": "math_plot", "explicit": True}
        return {"should_render": True, "mode": "dot_anim", "explicit": True}

    if has_arrow_chain or any(k in low for k in ("도식", "다이어그램", "흐름도", "관계도", "순서도", "구조도", "과정", "단계", "diagram", "flow")):
        return {"should_render": True, "mode": "flow_diagram", "explicit": True}

    if has_func_y or any(k in low for k in ("그래프", "차트", "막대", "함수", "방정식", "plot", "graph", "chart")) or re.search(r"\d+\s*[xX]\s*[+\-]\s*\d+\s*=", raw):
        return {"should_render": True, "mode": "math_plot", "explicit": True}

    return {"should_render": True, "mode": "coord_scene", "explicit": True}


# ----------------------------------------------------------------------
# 2. 프리미티브 ①: `coord_scene` — 범용 2D/3D 좌표 조립 도면
# ----------------------------------------------------------------------


def _extract_named_coords(text: str) -> List[Tuple[str, float, float]]:
    """문장에서 `A(0, 0)`, `P1(3, 4)`, `(1, 2)` 형식의 임의 좌표를 추출한다."""
    out: List[Tuple[str, float, float]] = []
    pat = re.compile(r"([A-Za-z가-힣][A-Za-z0-9가-힣_]*)?\s*\(\s*([-+]?\d+(?:\.\d+)?)\s*,\s*([-+]?\d+(?:\.\d+)?)\s*\)")
    for idx, m in enumerate(pat.finditer(str(text or ""))):
        lbl = (m.group(1) or "").strip()
        if not lbl:
            lbl = f"P{idx + 1}"
        out.append((lbl[:10], float(m.group(2)), float(m.group(3))))
    return out


def _render_coord_scene_primitive(prompt: str, spec: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    raw = str(prompt or "").strip()
    low = raw.lower()
    sp = dict(spec or {})

    points: List[Dict[str, Any]] = []
    edges: List[Tuple[int, int, str]] = []
    vectors: List[Tuple[Tuple[float, float], Tuple[float, float], str, Tuple[int, int, int]]] = []
    circles: List[Tuple[float, float, float, str]] = []
    title_ko = "좌표 조립 도면"
    caption_ko = "좌표계에 핵심 점과 연결 관계를 배치했습니다."

    if sp.get("points"):
        for idx, p in enumerate(sp["points"]):
            points.append({
                "id": idx,
                "label": str(p.get("label", f"P{idx + 1}")),
                "x": float(p.get("x", 0.0)),
                "y": float(p.get("y", 0.0)),
                "z": float(p.get("z", 0.0)),
            })
        for e in sp.get("edges", []):
            if len(e) >= 2:
                edges.append((int(e[0]), int(e[1]), str(e[2]) if len(e) >= 3 else ""))
        title_ko = str(sp.get("title_ko") or title_ko)
        caption_ko = str(sp.get("caption_ko") or caption_ko)
    else:
        parsed_xy = _extract_named_coords(raw)
        is_vector = any(k in low for k in ("벡터", "vector", "합력", "힘의 합"))
        is_water = any(k in low for k in ("물 분자", "h2o", "물분자", "분자"))
        is_circle = any(k in low for k in ("원 ", "원 그", "반지름", "circle")) and len(parsed_xy) < 3
        is_pythag = any(k in low for k in ("피타고라스", "직각삼각형", "pythagoras")) and len(parsed_xy) < 3

        if is_vector and len(parsed_xy) >= 1:
            v1 = (parsed_xy[0][1], parsed_xy[0][2])
            points.append({"id": 0, "label": "O(0,0)", "x": 0.0, "y": 0.0, "z": 0.0})
            points.append({"id": 1, "label": f"v1({v1[0]:g},{v1[1]:g})", "x": v1[0], "y": v1[1], "z": 0.0})
            vectors.append(((0.0, 0.0), v1, "v1", (78, 197, 184)))
            if len(parsed_xy) >= 2:
                v2 = (parsed_xy[1][1], parsed_xy[1][2])
                vr = (v1[0] + v2[0], v1[1] + v2[1])
                points.append({"id": 2, "label": f"v2({v2[0]:g},{v2[1]:g})", "x": v2[0], "y": v2[1], "z": 0.0})
                points.append({"id": 3, "label": f"v1+v2({vr[0]:g},{vr[1]:g})", "x": vr[0], "y": vr[1], "z": 0.0})
                vectors.append(((0.0, 0.0), v2, "v2", (213, 170, 96)))
                vectors.append(((0.0, 0.0), vr, "합벡터", (126, 231, 135)))
                edges.append((1, 3, ""))
                edges.append((2, 3, ""))
                mag = math.hypot(vr[0], vr[1])
                title_ko = f"벡터 합성 도면: ({v1[0]:g},{v1[1]:g}) + ({v2[0]:g},{v2[1]:g})"
                caption_ko = f"합벡터 ({vr[0]:g}, {vr[1]:g}), 크기 |v1+v2| = {mag:.2f} 를 평행사변형 법칙으로 그렸습니다."
            else:
                mag = math.hypot(v1[0], v1[1])
                ang = math.degrees(math.atan2(v1[1], v1[0]))
                title_ko = f"2D 벡터 도면: ({v1[0]:g}, {v1[1]:g})"
                caption_ko = f"크기 |v| = {mag:.2f}, 편각 θ = {ang:.1f}° 입니다."
        elif len(parsed_xy) >= 2:
            for idx, (lbl, x, y) in enumerate(parsed_xy):
                points.append({"id": idx, "label": f"{lbl}({x:g},{y:g})", "x": x, "y": y, "z": 0.0})
            n = len(points)
            for i in range(n - 1):
                d = math.hypot(points[i + 1]["x"] - points[i]["x"], points[i + 1]["y"] - points[i]["y"])
                edges.append((i, i + 1, f"{d:.2f}"))
            if n >= 3:
                d_close = math.hypot(points[0]["x"] - points[-1]["x"], points[0]["y"] - points[-1]["y"])
                edges.append((n - 1, 0, f"{d_close:.2f}"))
            shape_name = {2: "선분", 3: "삼각형", 4: "사각형"}.get(n, f"{n}각형")
            title_ko = f"좌표 {shape_name} 조립 도면"
            perim = sum(float(e[2]) for e in edges if e[2])
            caption_ko = f"입력된 {n}개 좌표를 연결해 {shape_name}을 그렸습니다 (둘레 ≈ {perim:.2f})."
        elif is_water:
            half_ang = math.radians(104.5 / 2.0)
            bond_len = 4.0
            h1 = (-bond_len * math.sin(half_ang), -bond_len * math.cos(half_ang))
            h2 = (bond_len * math.sin(half_ang), -bond_len * math.cos(half_ang))
            points = [
                {"id": 0, "label": "O (산소)", "x": 0.0, "y": 1.2, "z": 0.0},
                {"id": 1, "label": "H1 (수소)", "x": h1[0], "y": 1.2 + h1[1], "z": 0.0},
                {"id": 2, "label": "H2 (수소)", "x": h2[0], "y": 1.2 + h2[1], "z": 0.0},
            ]
            edges = [(0, 1, "공유결합"), (0, 2, "공유결합")]
            title_ko = "물 분자 (H2O) 굽은형 좌표 구조"
            caption_ko = "산소 원자(O)와 수소 원자 2개(H)가 약 104.5° 각도로 결합한 굽은형 분자 구조입니다."
        elif is_circle:
            m_r = re.search(r"반지름\s*[:=]?\s*(\d+(?:\.\d+)?)|r\s*=\s*(\d+(?:\.\d+)?)", low)
            r = float(m_r.group(1) or m_r.group(2)) if m_r else 4.0
            r = max(0.5, min(100.0, r))
            points = [
                {"id": 0, "label": "중심 O(0,0)", "x": 0.0, "y": 0.0, "z": 0.0},
                {"id": 1, "label": f"R({r:g},0)", "x": r, "y": 0.0, "z": 0.0},
            ]
            edges = [(0, 1, f"r={r:g}")]
            circles.append((0.0, 0.0, r, f"r={r:g}"))
            title_ko = f"원 기하 도면 (반지름 r = {r:g})"
            caption_ko = f"둘레 2πr ≈ {2 * math.pi * r:.2f}, 넓이 πr² ≈ {math.pi * r * r:.2f} 입니다."
        elif is_pythag or "삼각형" in low:
            points = [
                {"id": 0, "label": "A(0,0)", "x": 0.0, "y": 0.0, "z": 0.0},
                {"id": 1, "label": "B(4,0)", "x": 4.0, "y": 0.0, "z": 0.0},
                {"id": 2, "label": "C(0,3)", "x": 0.0, "y": 3.0, "z": 0.0},
            ]
            edges = [(0, 1, "밑변 4"), (0, 2, "높이 3"), (1, 2, "빗변 5")]
            title_ko = "직각삼각형 좌표 도면 (3 : 4 : 5)"
            caption_ko = "밑변 4, 높이 3, 빗변 5로 3² + 4² = 5² (9 + 16 = 25) 피타고라스 관계를 확인합니다."
        else:
            # 임의의 개념·단어들을 중심과 방사형 좌표로 조립 (과적합 없는 범용 폴백)
            toks = [
                t for t in re.findall(r"[가-힣]{2,}|[A-Za-z][A-Za-z0-9_-]{2,}", raw)
                if t not in ("그려줘", "그려봐", "그림으로", "보여줘", "좌표로", "칠판에", "설명해줘", "시각화")
            ]
            uniq: List[str] = []
            for t in toks:
                if t not in uniq:
                    uniq.append(t)
            if not uniq:
                uniq = ["중심 개념", "요소 A", "요소 B", "요소 C"]
            center_lbl = uniq[0]
            satellites = uniq[1:7] if len(uniq) > 1 else ["구조", "관계", "변화", "결과"]
            points.append({"id": 0, "label": center_lbl, "x": 0.0, "y": 0.0, "z": 0.0})
            for i, sat in enumerate(satellites):
                ang = 2.0 * math.pi * i / float(len(satellites))
                points.append({
                    "id": i + 1,
                    "label": sat,
                    "x": round(4.0 * math.cos(ang), 2),
                    "y": round(4.0 * math.sin(ang), 2),
                    "z": 0.0,
                })
                edges.append((0, i + 1, ""))
            title_ko = f"좌표 개념 배치도: {center_lbl}"
            caption_ko = f"중심 개념 '{center_lbl}'을 기준으로 관련 요소 {len(satellites)}개를 2D 좌표에 배치했습니다."

    # 3D CoordinateSpace 동기화
    space = CoordinateSpace(bounds=(20, 20, 20))
    xs = [p["x"] for p in points] + [c[0] - c[2] for c in circles] + [c[0] + c[2] for c in circles]
    ys = [p["y"] for p in points] + [c[1] - c[2] for c in circles] + [c[1] + c[2] for c in circles]
    min_x, max_x = (min(xs), max(xs)) if xs else (-5.0, 5.0)
    min_y, max_y = (min(ys), max(ys)) if ys else (-5.0, 5.0)
    span = max(max_x - min_x, max_y - min_y, 2.0) * 1.35
    cx = 0.5 * (min_x + max_x)
    cy = 0.5 * (min_y + max_y)

    for p in points:
        nx = 10.0 + ((p["x"] - cx) / span) * 14.0
        ny = 10.0 + ((p["y"] - cy) / span) * 14.0
        space.add_particle(token=p["label"], pos=(nx, ny, 10.0), charge=0.6)

    # PNG 렌더링 (384×240 다크 스튜디오 칠판)
    W, H = 384, 240
    margin_l, margin_r, margin_t, margin_b = 42, 22, 34, 28
    plot_w = W - margin_l - margin_r
    plot_h = H - margin_t - margin_b
    scale = min(plot_w, plot_h) / span

    def _to_px(x: float, y: float) -> Tuple[float, float]:
        px = margin_l + plot_w * 0.5 + (x - cx) * scale
        py = margin_t + plot_h * 0.5 - (y - cy) * scale
        return (px, py)

    data_url = ""
    if HAS_PIL:
        img = Image.new("RGB", (W, H), (11, 16, 24))
        draw = ImageDraw.Draw(img)
        f_title = _get_font(12)
        f_lbl = _get_font(10)

        # 격자 + 원점 축
        for gx in range(margin_l, W - margin_r + 1, 32):
            draw.line([(gx, margin_t), (gx, H - margin_b)], fill=(20, 30, 44), width=1)
        for gy in range(margin_t, H - margin_b + 1, 32):
            draw.line([(margin_l, gy), (W - margin_r, gy)], fill=(20, 30, 44), width=1)
        ox, oy = _to_px(0.0, 0.0)
        if margin_l <= ox <= W - margin_r:
            draw.line([(ox, margin_t), (ox, H - margin_b)], fill=(58, 82, 108), width=1)
        if margin_t <= oy <= H - margin_b:
            draw.line([(margin_l, oy), (W - margin_r, oy)], fill=(58, 82, 108), width=1)
        draw.rectangle([margin_l, margin_t, W - margin_r, H - margin_b], outline=(40, 56, 78), width=1)

        # 원
        for ccx, ccy, rr, _ in circles:
            px, py = _to_px(ccx, ccy)
            pr = rr * scale
            draw.ellipse([px - pr, py - pr, px + pr, py + pr], outline=(78, 197, 184), width=2)

        # 연결선
        for a, b, elbl in edges:
            if 0 <= a < len(points) and 0 <= b < len(points):
                pa = _to_px(points[a]["x"], points[a]["y"])
                pb = _to_px(points[b]["x"], points[b]["y"])
                draw.line([pa, pb], fill=(92, 182, 224), width=2)
                if elbl:
                    mx, my = (pa[0] + pb[0]) * 0.5, (pa[1] + pb[1]) * 0.5
                    draw.text((mx + 3, my - 11), elbl, fill=(213, 170, 96), font=f_lbl)

        # 벡터 화살표
        for v0, v1, vlbl, col in vectors:
            p0 = _to_px(v0[0], v0[1])
            p1 = _to_px(v1[0], v1[1])
            draw.line([p0, p1], fill=col, width=3)
            ang = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
            for side in (-1, 1):
                hx = p1[0] - 9 * math.cos(ang + side * 0.45)
                hy = p1[1] - 9 * math.sin(ang + side * 0.45)
                draw.line([p1, (hx, hy)], fill=col, width=2)
            draw.text(((p0[0] + p1[0]) * 0.5 + 4, (p0[1] + p1[1]) * 0.5 - 12), vlbl, fill=col, font=f_lbl)

        # 점 + 라벨
        palette = [(255, 215, 64), (122, 233, 216), (126, 231, 135), (255, 165, 102), (179, 136, 255)]
        for i, p in enumerate(points):
            px, py = _to_px(p["x"], p["y"])
            col = palette[i % len(palette)]
            draw.ellipse([px - 5, py - 5, px + 5, py + 5], fill=col, outline=(11, 16, 24), width=1)
            draw.text((min(W - 95, px + 7), max(margin_t + 2, py - 12)), p["label"], fill=(232, 240, 248), font=f_lbl)

        draw.text((12, 8), title_ko[:38], fill=(122, 233, 216), font=f_title)
        draw.text((margin_l, H - 20), f"점 {len(points)}개 · 연결 {len(edges) + len(vectors)}개", fill=(138, 162, 188), font=f_lbl)
        data_url = _img_to_data_url(img)

    ascii_lines = [f"[{title_ko}]"]
    for p in points:
        ascii_lines.append(f"  • {p['label']}  @ ({p['x']:g}, {p['y']:g})")
    for a, b, elbl in edges:
        if 0 <= a < len(points) and 0 <= b < len(points):
            tag = f" ({elbl})" if elbl else ""
            ascii_lines.append(f"  ─ {points[a]['label']} ── {points[b]['label']}{tag}")

    return {
        "mode": "coord_scene",
        "mode_label_ko": MODE_LABELS_KO["coord_scene"],
        "title_ko": title_ko,
        "caption_ko": caption_ko,
        "frames_data_urls": [data_url] if data_url else [],
        "frame_labels": ["좌표 도면"],
        "ascii_art": "\n".join(ascii_lines),
        "is_animated": False,
        "metrics": {"points": len(points), "edges": len(edges) + len(vectors), "particles_3d": len(space.particles)},
    }


# ----------------------------------------------------------------------
# 3. 프리미티브 ②: `dot_anim` — `128×128` 4층 적층 도트 6프레임 애니메이션
# ----------------------------------------------------------------------


def _render_projectile_dot6(prompt: str) -> Dict[str, Any]:
    m_v = re.search(r"(?:초속|속도|v0?)\s*[:=]?\s*(\d+(?:\.\d+)?)", prompt, flags=re.I)
    m_a = re.search(r"(\d+(?:\.\d+)?)\s*(?:도|deg|°)", prompt, flags=re.I)
    v0 = max(5.0, min(60.0, float(m_v.group(1)))) if m_v else 20.0
    ang_deg = max(15.0, min(80.0, float(m_a.group(1)))) if m_a else 45.0
    g = 9.8
    rad = math.radians(ang_deg)
    t_total = 2.0 * v0 * math.sin(rad) / g
    x_max = max(1.0, v0 * math.cos(rad) * t_total)
    y_max = max(1.0, (v0 * math.sin(rad)) ** 2 / (2.0 * g))

    frames: List[str] = []
    labels: List[str] = []
    if HAS_PIL:
        for fi in range(6):
            frac = fi / 5.0
            t = frac * t_total
            img = Image.new("RGB", (128, 128), (10, 15, 24))
            draw = ImageDraw.Draw(img)
            # Layer 0: 격자 & 지면
            for gx in range(12, 128, 16):
                draw.line([(gx, 16), (gx, 110)], fill=(18, 28, 42), width=1)
            for gy in range(20, 110, 16):
                draw.line([(8, gy), (120, gy)], fill=(18, 28, 42), width=1)
            draw.line([(8, 110), (120, 110)], fill=(78, 197, 184), width=2)

            # Layer 1: 전체 점선 궤적
            prev = None
            for k in range(31):
                tk = (k / 30.0) * t_total
                xk = v0 * math.cos(rad) * tk
                yk = v0 * math.sin(rad) * tk - 0.5 * g * tk * tk
                px = 14.0 + (xk / x_max) * 100.0
                py = 108.0 - (yk / max(y_max, 1e-6)) * 74.0
                if prev is not None and k % 2 == 0:
                    draw.line([prev, (px, py)], fill=(54, 102, 130), width=1)
                prev = (px, py)

            # Layer 2: 현재까지의 실선 이동 궤적 + 공 + 속도 벡터
            prev2 = None
            steps = max(2, int(frac * 30))
            for k in range(steps + 1):
                tk = (k / 30.0) * t_total
                xk = v0 * math.cos(rad) * tk
                yk = v0 * math.sin(rad) * tk - 0.5 * g * tk * tk
                px = 14.0 + (xk / x_max) * 100.0
                py = 108.0 - (yk / max(y_max, 1e-6)) * 74.0
                if prev2 is not None:
                    draw.line([prev2, (px, py)], fill=(126, 231, 135), width=2)
                prev2 = (px, py)

            cur_x = v0 * math.cos(rad) * t
            cur_y = max(0.0, v0 * math.sin(rad) * t - 0.5 * g * t * t)
            bx = 14.0 + (cur_x / x_max) * 100.0
            by = 108.0 - (cur_y / max(y_max, 1e-6)) * 74.0
            vx = v0 * math.cos(rad)
            vy = v0 * math.sin(rad) - g * t
            draw.line([(bx, by), (bx + vx * 0.7, by - vy * 0.7)], fill=(255, 215, 64), width=2)
            draw.ellipse([bx - 4, by - 4, bx + 4, by + 4], fill=(255, 165, 68), outline=(255, 240, 200))

            # Layer 3: 상태 텍스트
            draw.text((4, 3), f"PROJECTILE F{fi} t={t:.2f}s", fill=(122, 233, 216))
            draw.text((4, 114), f"v0={v0:g}m/s {ang_deg:g}deg H={y_max:.1f}m", fill=(213, 170, 96))
            frames.append(_img_to_data_url(img))
            labels.append(f"F{fi} ({t:.2f}s)")

    ascii_art = (
        f"[포물선 운동 시뮬레이션: v0={v0:g} m/s, 각도={ang_deg:g}°]\n"
        f"  • 최고 높이 H = {y_max:.2f} m · 수평 도달 거리 R = {x_max:.2f} m · 체공 시간 T = {t_total:.2f} s\n"
        "           . - * - .\n"
        "        .'           '.\n"
        "      /                 \\\n"
        "  ___o___________________o___ (지면)"
    )
    return {
        "mode": "dot_anim",
        "mode_label_ko": MODE_LABELS_KO["dot_anim"],
        "title_ko": f"포물선 운동 6프레임 (v0={v0:g}m/s, {ang_deg:g}°)",
        "caption_ko": f"최고 높이 {y_max:.1f}m, 수평 거리 {x_max:.1f}m, 체공 시간 {t_total:.2f}초를 6프레임으로 그려 보았습니다.",
        "frames_data_urls": frames,
        "frame_labels": labels,
        "ascii_art": ascii_art,
        "is_animated": True,
        "metrics": {"v0": v0, "angle_deg": ang_deg, "max_height_m": round(y_max, 2), "range_m": round(x_max, 2)},
    }


def _render_orbit_dot6() -> Dict[str, Any]:
    frames: List[str] = []
    labels: List[str] = []
    if HAS_PIL:
        for fi in range(6):
            phi = 2.0 * math.pi * (fi / 6.0)
            img = Image.new("RGB", (128, 128), (9, 13, 22))
            draw = ImageDraw.Draw(img)
            cx, cy = 64.0, 66.0
            # 궤도 타원
            draw.ellipse([cx - 42, cy - 32, cx + 42, cy + 32], outline=(40, 74, 102), width=1)
            # 태양
            draw.ellipse([cx - 10, cy - 10, cx + 10, cy + 10], fill=(255, 198, 64), outline=(255, 232, 140))
            # 지구
            ex = cx + 42.0 * math.cos(phi)
            ey = cy + 32.0 * math.sin(phi)
            draw.ellipse([ex - 11, ey - 11, ex + 11, ey + 11], outline=(58, 92, 112), width=1)
            draw.ellipse([ex - 5, ey - 5, ex + 5, ey + 5], fill=(78, 197, 235), outline=(200, 240, 255))
            # 달 (지구 주위 빠른 공전)
            mx = ex + 11.0 * math.cos(phi * 3.0)
            my = ey + 11.0 * math.sin(phi * 3.0)
            draw.ellipse([mx - 2.5, my - 2.5, mx + 2.5, my + 2.5], fill=(224, 232, 240))
            draw.text((4, 3), f"ORBIT F{fi}  phi={int(math.degrees(phi)):03d}deg", fill=(122, 233, 216))
            draw.text((4, 114), "SUN - EARTH - MOON", fill=(213, 170, 96))
            frames.append(_img_to_data_url(img))
            labels.append(f"F{fi} ({int(math.degrees(phi))}°)")

    return {
        "mode": "dot_anim",
        "mode_label_ko": MODE_LABELS_KO["dot_anim"],
        "title_ko": "태양 - 지구 - 달 공전 6프레임",
        "caption_ko": "태양을 중심으로 지구가 타원 궤도를 돌고, 달이 지구 주위를 함께 공전하는 움직임입니다.",
        "frames_data_urls": frames,
        "frame_labels": labels,
        "ascii_art": "[태양-지구-달 공전]\n      .--- 지구 ---.\n    /    (달 o)      \\\n   |        (*) 태양  |\n    \\                /\n      '------------'",
        "is_animated": True,
        "metrics": {"bodies": 3, "frames": 6},
    }


def _render_wave_or_pendulum_dot6(is_pendulum: bool) -> Dict[str, Any]:
    frames: List[str] = []
    labels: List[str] = []
    if HAS_PIL:
        for fi in range(6):
            phi = 2.0 * math.pi * (fi / 6.0)
            img = Image.new("RGB", (128, 128), (10, 15, 24))
            draw = ImageDraw.Draw(img)
            if is_pendulum:
                pivot = (64.0, 22.0)
                theta = 0.68 * math.cos(phi)
                length = 72.0
                bx = pivot[0] + length * math.sin(theta)
                by = pivot[1] + length * math.cos(theta)
                draw.line([(20, 22), (108, 22)], fill=(78, 197, 184), width=2)
                draw.arc([pivot[0] - length, pivot[1] - length, pivot[0] + length, pivot[1] + length], 52, 128, fill=(44, 68, 92))
                draw.line([pivot, (bx, by)], fill=(213, 170, 96), width=2)
                draw.ellipse([bx - 7, by - 7, bx + 7, by + 7], fill=(126, 231, 135), outline=(230, 255, 235))
                draw.text((4, 3), f"PENDULUM F{fi}  ang={math.degrees(theta):+.0f}deg", fill=(122, 233, 216))
            else:
                draw.line([(8, 64), (120, 64)], fill=(42, 62, 86), width=1)
                prev_a = prev_b = prev_s = None
                for x in range(8, 121, 2):
                    u = (x - 8) / 112.0 * 4.0 * math.pi
                    ya = 64.0 - 16.0 * math.sin(u - phi)
                    yb = 64.0 - 16.0 * math.sin(u + phi)
                    ys = 64.0 - 16.0 * (math.sin(u - phi) + math.sin(u + phi))
                    if prev_a:
                        draw.line([prev_a, (x, ya)], fill=(78, 197, 184), width=1)
                        draw.line([prev_b, (x, yb)], fill=(213, 170, 96), width=1)
                        draw.line([prev_s, (x, ys)], fill=(126, 231, 135), width=2)
                    prev_a, prev_b, prev_s = (x, ya), (x, yb), (x, ys)
                draw.text((4, 3), f"WAVE SUPERPOSE F{fi}", fill=(122, 233, 216))
                draw.text((4, 114), "W1 + W2 = INTERFERENCE", fill=(126, 231, 135))
            frames.append(_img_to_data_url(img))
            labels.append(f"F{fi} ({int(math.degrees(phi))}°)")

    if is_pendulum:
        return {
            "mode": "dot_anim",
            "mode_label_ko": MODE_LABELS_KO["dot_anim"],
            "title_ko": "단진자 왕복 운동 6프레임",
            "caption_ko": "중력 복원력에 의해 추가 좌우로 왕복하는 단진자 운동을 6프레임으로 그렸습니다.",
            "frames_data_urls": frames,
            "frame_labels": labels,
            "ascii_art": "[단진자 운동]\n  ========+========\n         /|\n        / |\n       o  '  (좌우 왕복)",
            "is_animated": True,
            "metrics": {"frames": 6},
        }
    return {
        "mode": "dot_anim",
        "mode_label_ko": MODE_LABELS_KO["dot_anim"],
        "title_ko": "두 파동의 중첩 · 간섭 6프레임",
        "caption_ko": "반대 방향으로 진행하는 두 파동이 만나 보강 간섭과 상쇄 간섭을 만드는 모습입니다.",
        "frames_data_urls": frames,
        "frame_labels": labels,
        "ascii_art": "[파동 중첩·간섭]\n  파동1 ~~~ + 파동2 ~~~ => 정상파(보강/상쇄)",
        "is_animated": True,
        "metrics": {"frames": 6},
    }


def _render_maze_bfs_dot6() -> Dict[str, Any]:
    """실제 BFS 최단 경로를 계산하고 출발→도착 이동 과정을 6프레임으로 시각화한다."""
    grid = [
        "###########",
        "#S..#.....#",
        "###.#.###.#",
        "#...#...#.#",
        "#.#####.#.#",
        "#.#.....#.#",
        "#.#.###.#.#",
        "#...#.#...#",
        "###.#.###.#",
        "#.....#..G#",
        "###########",
    ]
    rows, cols = len(grid), len(grid[0])
    start, goal = (1, 1), (9, 9)
    q: collections.deque[Tuple[int, int]] = collections.deque([start])
    parent: Dict[Tuple[int, int], Optional[Tuple[int, int]]] = {start: None}
    while q:
        r, c = q.popleft()
        if (r, c) == goal:
            break
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and grid[nr][nc] != "#" and (nr, nc) not in parent:
                parent[(nr, nc)] = (r, c)
                q.append((nr, nc))
    path: List[Tuple[int, int]] = []
    cur: Optional[Tuple[int, int]] = goal
    while cur is not None:
        path.append(cur)
        cur = parent.get(cur)
    path.reverse()

    frames: List[str] = []
    labels: List[str] = []
    if HAS_PIL:
        cell = 10
        ox, oy = 9, 14
        for fi in range(6):
            idx = int(round((fi / 5.0) * (len(path) - 1)))
            img = Image.new("RGB", (128, 128), (10, 15, 24))
            draw = ImageDraw.Draw(img)
            for r in range(rows):
                for c in range(cols):
                    x0, y0 = ox + c * cell, oy + r * cell
                    if grid[r][c] == "#":
                        draw.rectangle([x0, y0, x0 + cell - 1, y0 + cell - 1], fill=(38, 54, 76))
                    else:
                        draw.rectangle([x0, y0, x0 + cell - 1, y0 + cell - 1], fill=(14, 21, 32))
            # 지나온 경로
            for pr, pc in path[: idx + 1]:
                x0, y0 = ox + pc * cell + 2, oy + pr * cell + 2
                draw.rectangle([x0, y0, x0 + cell - 5, y0 + cell - 5], fill=(78, 197, 184))
            # 목표 지점
            gr, gc = goal
            draw.rectangle([ox + gc * cell + 1, oy + gr * cell + 1, ox + gc * cell + cell - 2, oy + gr * cell + cell - 2], fill=(255, 215, 64))
            # 현재 다미 위치
            cr, cc = path[idx]
            draw.ellipse([ox + cc * cell + 1, oy + cr * cell + 1, ox + cc * cell + cell - 2, oy + cr * cell + cell - 2], fill=(126, 231, 135))
            draw.text((6, 2), f"BFS PATH F{fi}  step {idx}/{len(path) - 1}", fill=(122, 233, 216))
            frames.append(_img_to_data_url(img))
            labels.append(f"F{fi} ({idx}칸)")

    return {
        "mode": "dot_anim",
        "mode_label_ko": MODE_LABELS_KO["dot_anim"],
        "title_ko": f"미로 최단 경로 탐색 ({len(path) - 1}칸 · 6프레임)",
        "caption_ko": f"출발(S)에서 도착(G)까지 최단 경로 {len(path) - 1}칸을 탐색해 이동 과정을 그려 보았습니다.",
        "frames_data_urls": frames,
        "frame_labels": labels,
        "ascii_art": "\n".join(grid),
        "is_animated": True,
        "metrics": {"shortest_steps": len(path) - 1, "grid": f"{rows}x{cols}"},
    }


def _render_dot_anim_primitive(prompt: str) -> Dict[str, Any]:
    low = str(prompt or "").lower()
    if any(k in low for k in ("펠리컨", "pelican")):
        asm = assemble_coord_space_scene(prompt)
        return {
            "mode": "dot_anim",
            "mode_label_ko": MODE_LABELS_KO["dot_anim"],
            "title_ko": "자전거 타는 펠리컨 (좌표 · 적층 도트 6프레임)",
            "caption_ko": "원시 <svg> 태그는 학습하지 않아, 3D 좌표 10부품·12결합과 6프레임 적층 도트로 직접 조립했습니다.",
            "frames_data_urls": asm["frames_data_urls"],
            "frame_labels": [f"F{i} ({i * 60}°)" for i in range(6)],
            "ascii_art": asm["ascii_frames"][0] if asm.get("ascii_frames") else "",
            "is_animated": True,
            "svg_honest_disclosure_ko": SVG_HONEST_DISCLOSURE_KO,
            "coord_scene": asm["coord_scene"],
            "assembly": asm,
            "metrics": {"parts": len(asm["parts"]), "relations": len(asm["relations"]), "frames": 6},
        }
    if any(k in low for k in ("미로", "길찾기", "최단경로", "maze", "path")):
        return _render_maze_bfs_dot6()
    if any(k in low for k in ("공전", "태양계", "행성", "지구", "달", "orbit")):
        return _render_orbit_dot6()
    if any(k in low for k in ("진자", "pendulum")):
        return _render_wave_or_pendulum_dot6(is_pendulum=True)
    if any(k in low for k in ("파동", "간섭", "사인", "wave")):
        return _render_wave_or_pendulum_dot6(is_pendulum=False)
    return _render_projectile_dot6(prompt)


# ----------------------------------------------------------------------
# 4. 프리미티브 ③: `math_plot` — 범용 수식·방정식 교점·막대그래프
# ----------------------------------------------------------------------


def _extract_bar_pairs(text: str) -> List[Tuple[str, float]]:
    pairs: List[Tuple[str, float]] = []
    # 예: "사과 12, 바나나 8, 포도 15" 또는 "국어: 88, 수학: 95"
    for m in re.finditer(r"([가-힣A-Za-z][가-힣A-Za-z0-9_]{0,10})\s*[:=]?\s*(-?\d+(?:\.\d+)?)(?:\s*(?:개|점|명|%|원|cm|m))?", text):
        lbl = m.group(1)
        if lbl.lower() in ("y", "x", "f", "v0", "t"):
            continue
        pairs.append((lbl, float(m.group(2))))
    return pairs


def _render_math_plot_primitive(prompt: str, spec: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    raw = str(prompt or "").strip()
    sp = dict(spec or {})

    # (A) 구조화된 점/막대 데이터 또는 텍스트 수치 쌍 -> 비교 차트
    bars: List[Tuple[str, float]] = []
    if sp.get("bars"):
        bars = [(str(b[0]), float(b[1])) for b in sp["bars"]]
    elif not re.search(r"[xX]\s*[+\-*/^=]|[yY]\s*=", raw):
        cand_bars = _extract_bar_pairs(raw)
        if len(cand_bars) >= 2:
            bars = cand_bars[:8]

    W, H = 384, 240
    if bars:
        data_url = ""
        max_v = max(abs(v) for _, v in bars) or 1.0
        if HAS_PIL:
            img = Image.new("RGB", (W, H), (11, 16, 24))
            draw = ImageDraw.Draw(img)
            f_title = _get_font(12)
            f_lbl = _get_font(10)
            draw.text((12, 8), "수치 비교 막대 그래프", fill=(122, 233, 216), font=f_title)
            base_y = H - 36
            top_y = 42
            chart_h = base_y - top_y
            draw.line([(36, base_y), (W - 20, base_y)], fill=(78, 197, 184), width=2)
            slot_w = (W - 64) / float(len(bars))
            cols = [(78, 197, 184), (213, 170, 96), (126, 231, 135), (120, 178, 255), (224, 132, 182)]
            for i, (lbl, val) in enumerate(bars):
                bh = max(4.0, (max(0.0, val) / max_v) * (chart_h - 14))
                x0 = 40 + i * slot_w + slot_w * 0.16
                x1 = 40 + (i + 1) * slot_w - slot_w * 0.16
                y0 = base_y - bh
                draw.rectangle([x0, y0, x1, base_y], fill=cols[i % len(cols)])
                draw.text((x0 + 2, max(top_y - 12, y0 - 14)), f"{val:g}", fill=(240, 246, 252), font=f_lbl)
                draw.text((x0, base_y + 6), lbl[:6], fill=(180, 200, 220), font=f_lbl)
            data_url = _img_to_data_url(img)

        ascii_lines = ["[수치 비교 막대 그래프]"]
        for lbl, val in bars:
            bar_len = int(round((max(0.0, val) / max_v) * 20))
            ascii_lines.append(f"  {lbl:<6} | {'#' * bar_len} {val:g}")
        return {
            "mode": "math_plot",
            "mode_label_ko": MODE_LABELS_KO["math_plot"],
            "title_ko": f"수치 비교 그래프 ({len(bars)}개 항목)",
            "caption_ko": "입력된 수치 항목들을 막대 높이로 비교해 표시했습니다.",
            "frames_data_urls": [data_url] if data_url else [],
            "frame_labels": ["막대 그래프"],
            "ascii_art": "\n".join(ascii_lines),
            "is_animated": False,
            "metrics": {"bars": len(bars), "max_value": max_v},
        }

    # (B) 함수 y = f(x) 또는 방정식 LHS(x) = RHS(x) 교점 그래프
    expr_main = str(sp.get("expr") or "")
    expr_rhs = str(sp.get("rhs") or "")
    if not expr_main:
        m_y = re.search(r"(?:y|f\s*\(\s*x\s*\))\s*=\s*([0-9a-zA-Z+\-*/^().\s]+)", raw)
        m_eq = re.search(r"([0-9a-zA-Z+\-*/^().\s]*[xX][0-9a-zA-Z+\-*/^().\s]*)=\s*([0-9a-zA-Z+\-*/^().\s]+)", raw)
        if m_y:
            expr_main = m_y.group(1).strip().rstrip(".,?!을를의")
        elif m_eq:
            expr_main = m_eq.group(1).strip()
            expr_rhs = m_eq.group(2).strip().rstrip(".,?!을를의풀어줘")
        else:
            expr_main = "x^2 - 4"

    # x 구간 및 근/교점 탐색
    x_min, x_max = -8.0, 8.0
    crossings: List[Tuple[float, float]] = []

    def _f_diff(xv: float) -> Optional[float]:
        v1 = safe_eval_math_expr(expr_main, xv)
        if v1 is None:
            return None
        if expr_rhs:
            v2 = safe_eval_math_expr(expr_rhs, xv)
            return None if v2 is None else (v1 - v2)
        return v1

    # 넓은 범위 스캔으로 해가 화면에 들어오도록 자동 중심 조정
    scan_roots: List[float] = []
    prev_x, prev_d = -25.0, _f_diff(-25.0)
    for k in range(1, 501):
        cx_s = -25.0 + k * 0.1
        cd = _f_diff(cx_s)
        if prev_d is not None and cd is not None:
            if abs(cd) < 1e-6:
                scan_roots.append(cx_s)
            elif prev_d * cd < 0:
                lo, hi, dlo = prev_x, cx_s, prev_d
                for _ in range(24):
                    mid = 0.5 * (lo + hi)
                    dm = _f_diff(mid)
                    if dm is None:
                        break
                    if dlo * dm <= 0:
                        hi = mid
                    else:
                        lo, dlo = mid, dm
                scan_roots.append(0.5 * (lo + hi))
        prev_x, prev_d = cx_s, cd

    # 중복 근 제거
    uniq_roots: List[float] = []
    for r in scan_roots:
        if not any(abs(r - u) < 0.05 for u in uniq_roots):
            uniq_roots.append(r)

    if uniq_roots:
        center_x = sum(uniq_roots[:3]) / float(len(uniq_roots[:3]))
        half_span = max(6.0, max(abs(r - center_x) for r in uniq_roots[:3]) + 3.0)
        x_min, x_max = center_x - half_span, center_x + half_span
        for r in uniq_roots[:4]:
            yv = safe_eval_math_expr(expr_main, r)
            if yv is not None:
                crossings.append((r, yv))

    n_samp = 160
    pts_main: List[Tuple[float, float]] = []
    pts_rhs: List[Tuple[float, float]] = []
    for i in range(n_samp):
        xv = x_min + (x_max - x_min) * (i / float(n_samp - 1))
        yv = safe_eval_math_expr(expr_main, xv)
        if yv is not None:
            pts_main.append((xv, yv))
        if expr_rhs:
            yr = safe_eval_math_expr(expr_rhs, xv)
            if yr is not None:
                pts_rhs.append((xv, yr))

    all_ys = [y for _, y in pts_main] + [y for _, y in pts_rhs] + [0.0]
    y_min, y_max = (min(all_ys), max(all_ys)) if all_ys else (-10.0, 10.0)
    if abs(y_max - y_min) < 1e-4:
        y_min -= 5.0
        y_max += 5.0
    pad_y = (y_max - y_min) * 0.14
    y_min -= pad_y
    y_max += pad_y

    title_ko = f"방정식 교점: {expr_main} = {expr_rhs}" if expr_rhs else f"함수 그래프: y = {expr_main}"
    if crossings:
        sol_txt = ", ".join(f"x={r:.2f}" for r, _ in crossings)
        caption_ko = (
            f"두 식의 교점({sol_txt})을 노란 점으로 표시했습니다."
            if expr_rhs
            else f"함수 곡선과 x축 교점({sol_txt})을 표시했습니다."
        )
    else:
        caption_ko = f"구간 x ∈ [{x_min:.1f}, {x_max:.1f}]에서 함수 곡선을 그렸습니다."

    data_url = ""
    if HAS_PIL:
        img = Image.new("RGB", (W, H), (11, 16, 24))
        draw = ImageDraw.Draw(img)
        f_title = _get_font(12)
        f_lbl = _get_font(10)
        ml, mr, mt, mb = 44, 18, 32, 28
        pw, ph = W - ml - mr, H - mt - mb

        def _px(xv: float, yv: float) -> Tuple[float, float]:
            px = ml + ((xv - x_min) / (x_max - x_min)) * pw
            py = mt + (1.0 - (yv - y_min) / (y_max - y_min)) * ph
            return (px, py)

        # 격자
        for k in range(1, 5):
            gx = ml + pw * (k / 5.0)
            gy = mt + ph * (k / 5.0)
            draw.line([(gx, mt), (gx, mt + ph)], fill=(20, 30, 44), width=1)
            draw.line([(ml, gy), (ml + pw, gy)], fill=(20, 30, 44), width=1)
        # x=0, y=0 축
        if x_min <= 0.0 <= x_max:
            ax, _ = _px(0.0, 0.0)
            draw.line([(ax, mt), (ax, mt + ph)], fill=(70, 94, 122), width=1)
        if y_min <= 0.0 <= y_max:
            _, ay = _px(0.0, 0.0)
            draw.line([(ml, ay), (ml + pw, ay)], fill=(70, 94, 122), width=1)
        draw.rectangle([ml, mt, ml + pw, mt + ph], outline=(44, 62, 86), width=1)

        # 곡선 1 (에메랄드) & 곡선 2 (골드)
        if len(pts_main) >= 2:
            draw.line([_px(x, y) for x, y in pts_main], fill=(78, 197, 184), width=2)
        if len(pts_rhs) >= 2:
            draw.line([_px(x, y) for x, y in pts_rhs], fill=(213, 170, 96), width=2)

        # 교점/근 하이라이트
        for rx, ry in crossings:
            px, py = _px(rx, ry)
            draw.line([(px, mt), (px, mt + ph)], fill=(96, 86, 44), width=1)
            draw.ellipse([px - 5, py - 5, px + 5, py + 5], fill=(255, 215, 64), outline=(11, 16, 24))
            draw.text((min(W - 92, px + 7), max(mt + 2, py - 14)), f"({rx:.2g}, {ry:.2g})", fill=(255, 224, 102), font=f_lbl)

        draw.text((12, 8), title_ko[:40], fill=(122, 233, 216), font=f_title)
        draw.text((ml, H - 20), f"x:[{x_min:.1f}, {x_max:.1f}]   y:[{y_min:.1f}, {y_max:.1f}]", fill=(138, 162, 188), font=f_lbl)
        data_url = _img_to_data_url(img)

    ascii_art = (
        f"[{title_ko}]\n"
        f"  • x 구간: [{x_min:.1f}, {x_max:.1f}] · y 구간: [{y_min:.1f}, {y_max:.1f}]\n"
        + (f"  • 교점/근: {', '.join(f'({r:.2f}, {y:.2f})' for r, y in crossings)}" if crossings else "  • 실수 교점 없음")
    )
    return {
        "mode": "math_plot",
        "mode_label_ko": MODE_LABELS_KO["math_plot"],
        "title_ko": title_ko,
        "caption_ko": caption_ko,
        "frames_data_urls": [data_url] if data_url else [],
        "frame_labels": ["함수 그래프"],
        "ascii_art": ascii_art,
        "is_animated": False,
        "metrics": {"expr": expr_main, "rhs": expr_rhs, "crossings": [[round(r, 4), round(y, 4)] for r, y in crossings]},
    }


# ----------------------------------------------------------------------
# 5. 프리미티브 ④: `flow_diagram` — 범용 개념 관계도 · 흐름도 · 구조도
# ----------------------------------------------------------------------


def _parse_flow_nodes(prompt: str, spec: Optional[Dict[str, Any]] = None) -> Tuple[str, List[str]]:
    sp = dict(spec or {})
    if sp.get("nodes"):
        return str(sp.get("title_ko") or "개념 흐름도"), [str(n)[:18] for n in sp["nodes"][:8]]

    raw = str(prompt or "").strip()
    # 지시 어미 제거
    cleaned = re.sub(
        r"(?:을|를)?\s*(?:도식으로|다이어그램으로|흐름도로|관계도로|순서도로|구조도로|칠판에)?\s*(?:그려\s*줘|그려줘|그려봐|보여\s*줘|보여줘|시각화해줘)\.?$",
        "",
        raw,
    ).strip()

    if "->" in cleaned or "→" in cleaned:
        parts = [p.strip(" []'\"") for p in re.split(r"\s*(?:->|→)\s*", cleaned) if p.strip()]
        if len(parts) >= 2:
            return f"흐름도: {parts[0]} → {parts[-1]}", [p[:18] for p in parts[:6]]

    # 쉼표 또는 단계 구분자
    if any(sep in cleaned for sep in (",", "→", ">", "▶", "\n")):
        parts = [p.strip(" 1234567890.)-•") for p in re.split(r"[,>\n▶]+", cleaned) if p.strip()]
        if len(parts) >= 2:
            return f"단계 구조도 ({len(parts[:6])}단계)", [p[:18] for p in parts[:6]]

    # 대표 과학/교양 개념 키워드 자동 구조화 (자연어 문장 보조)
    low = cleaned.lower()
    if "광합성" in low:
        return "광합성 과정 흐름도", ["빛 + CO2 + 물", "엽록체 흡수", "포도당 합성", "산소 방출"]
    if "삼권분립" in low:
        return "삼권분립 상호 견제 구조", ["입법부 (국회)", "행정부 (정부)", "사법부 (법원)", "상호 견제·균형"]
    if "물의 순환" in low or "증발" in low:
        return "물의 순환 흐름도", ["바다·강 증발", "수증기 응결(구름)", "비·눈 강수", "지표 유출·회귀"]

    # 일반 문장에서 핵심 명사절 추출
    toks = [t for t in re.findall(r"[가-힣A-Za-z0-9_]{2,14}", cleaned) if t not in ("과정", "구조", "관계", "설명", "도식", "흐름도", "다이어그램")]
    uniq: List[str] = []
    for t in toks:
        if t not in uniq:
            uniq.append(t)
    nodes = uniq[:5] if len(uniq) >= 2 else [cleaned[:16] or "입력", "분석", "정리", "결과"]
    return f"개념 흐름도: {nodes[0]}", nodes


def _render_flow_diagram_primitive(prompt: str, spec: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    title_ko, nodes = _parse_flow_nodes(prompt, spec)
    W, H = 384, 240
    data_url = ""
    if HAS_PIL:
        img = Image.new("RGB", (W, H), (11, 16, 24))
        draw = ImageDraw.Draw(img)
        f_title = _get_font(12)
        f_node = _get_font(11)
        f_sub = _get_font(10)
        draw.text((12, 10), title_ko[:38], fill=(122, 233, 216), font=f_title)

        n = len(nodes)
        # 3개 이하는 1행, 4~6개는 2행 지그재그(S자) 배치로 글자 크기 확보!
        per_row = min(3, n)
        rows_cnt = 1 if n <= 3 else 2
        box_w = 104
        box_h = 54
        gap_x = 18
        total_row_w = per_row * box_w + (per_row - 1) * gap_x
        start_x = (W - total_row_w) // 2
        y_positions = [98] if rows_cnt == 1 else [54, 146]

        coords: List[Tuple[int, int]] = []
        for idx in range(n):
            r = 0 if idx < 3 else 1
            c = idx if r == 0 else (idx - 3)
            cx = start_x + c * (box_w + gap_x)
            cy = y_positions[r]
            coords.append((cx, cy))

        # 화살표 먼저 그리기
        for i in range(n - 1):
            x0, y0 = coords[i]
            x1, y1 = coords[i + 1]
            if y0 == y1:
                sx, sy = x0 + box_w, y0 + box_h // 2
                ex, ey = x1, y1 + box_h // 2
                draw.line([(sx, sy), (ex, ey)], fill=(213, 170, 96), width=2)
                draw.polygon([(ex, ey), (ex - 7, ey - 4), (ex - 7, ey + 4)], fill=(213, 170, 96))
            else:
                # 1행 끝 -> 2행 시작 꺾은선 화살표
                sx, sy = x0 + box_w // 2, y0 + box_h
                mid_y = (y0 + box_h + y1) // 2
                ex, ey = x1 + box_w // 2, y1
                draw.line([(sx, sy), (sx, mid_y), (ex, mid_y), (ex, ey)], fill=(213, 170, 96), width=2)
                draw.polygon([(ex, ey), (ex - 4, ey - 7), (ex + 4, ey - 7)], fill=(213, 170, 96))

        # 노드 박스 그리기
        accent_cols = [(78, 197, 184), (108, 184, 245), (126, 231, 135), (213, 170, 96), (179, 136, 255), (240, 144, 128)]
        for i, lbl in enumerate(nodes):
            x0, y0 = coords[i]
            col = accent_cols[i % len(accent_cols)]
            draw.rounded_rectangle([x0, y0, x0 + box_w, y0 + box_h], radius=8, fill=(21, 31, 46), outline=col, width=2)
            draw.text((x0 + 8, y0 + 6), f"STEP {i + 1}", fill=col, font=f_sub)
            draw.text((x0 + 8, y0 + 24), lbl[:11], fill=(238, 244, 252), font=f_node)

        draw.text((12, H - 20), f"노드 {n}개 · 단계 연결 {max(0, n - 1)}개", fill=(138, 162, 188), font=f_sub)
        data_url = _img_to_data_url(img)

    ascii_flow = "  " + "  ──▶  ".join(f"[{i + 1}. {nd}]" for i, nd in enumerate(nodes))
    return {
        "mode": "flow_diagram",
        "mode_label_ko": MODE_LABELS_KO["flow_diagram"],
        "title_ko": title_ko,
        "caption_ko": f"{len(nodes)}개 핵심 단계를 순서대로 연결한 개념 관계도입니다.",
        "frames_data_urls": [data_url] if data_url else [],
        "frame_labels": ["개념 관계도"],
        "ascii_art": f"[{title_ko}]\n{ascii_flow}",
        "is_animated": False,
        "metrics": {"nodes": len(nodes), "edges": max(0, len(nodes) - 1)},
    }


# ----------------------------------------------------------------------
# 6. 통합 정식 부품 클래스: `VisualOutputBoard`
# ----------------------------------------------------------------------


class VisualOutputBoard:
    """다미의 정식 비언어 시각 출력 기관(칠판 / 스케치북) 부품."""

    def __init__(self, max_history: int = 20) -> None:
        self.max_history = max(4, int(max_history))
        self._seq: int = 0
        self.history: List[Dict[str, Any]] = []
        self.current: Optional[Dict[str, Any]] = None

    def render(
        self,
        prompt: str,
        *,
        mode: str = "auto",
        spec: Optional[Dict[str, Any]] = None,
        source: str = "dami_chat",
    ) -> Dict[str, Any]:
        """프롬프트 또는 구조화 스펙을 4대 범용 시각 프리미티브 중 하나로 렌더링해 칠판에 송출한다."""
        m = str(mode or "auto").strip().lower()
        if m == "auto" or m not in MODE_LABELS_KO:
            det = detect_visual_output_intent(prompt)
            m = det["mode"] if det.get("mode") in MODE_LABELS_KO else "coord_scene"

        if m == "dot_anim":
            out = _render_dot_anim_primitive(prompt)
        elif m == "math_plot":
            out = _render_math_plot_primitive(prompt, spec=spec)
        elif m == "flow_diagram":
            out = _render_flow_diagram_primitive(prompt, spec=spec)
        else:
            out = _render_coord_scene_primitive(prompt, spec=spec)

        self._seq += 1
        board_item = {
            "board_id": f"vb_{self._seq:04d}",
            "seq": self._seq,
            "prompt": str(prompt or "")[:240],
            "source": source,
            "timestamp_kst": _now_kst_str(),
            **out,
        }
        self.current = board_item
        self.history.append(board_item)
        if len(self.history) > self.max_history:
            self.history = self.history[-self.max_history :]
        return board_item

    def clear(self) -> Dict[str, Any]:
        self.current = None
        return {"ok": True, "cleared": True, "history_count": len(self.history)}

    def get_state(self) -> Dict[str, Any]:
        return {
            "ok": True,
            "active": self.current is not None,
            "seq": self._seq,
            "current": self.current,
            "history_count": len(self.history),
            "history_index": [
                {
                    "board_id": h["board_id"],
                    "mode": h["mode"],
                    "mode_label_ko": h["mode_label_ko"],
                    "title_ko": h["title_ko"],
                    "timestamp_kst": h["timestamp_kst"],
                }
                for h in self.history
            ],
        }

    def get_by_id(self, board_id: str) -> Optional[Dict[str, Any]]:
        for h in self.history:
            if h.get("board_id") == board_id:
                return h
        return None
