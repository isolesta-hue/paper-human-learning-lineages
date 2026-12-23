r"""Step 13 Phase 4 & Phase 5: 4층 흑백 도트 정비 시뮬레이션 사고엔진 + Google Genie/GameNGen 잠재행동 파동 학습기 + 6프레임 연속 도트 시범 예시 학습기.

구성 (`0% Attention · 0% Softmax · 0-BP 런타임 · 0% eval()/exec()/sympy · 0%` 봉인 유출):
  1. **`build_6frame_dot_sequence` (`128×128` 1-bit 흑백 적층 도트 6프레임 연속 시퀀스)**:
     임의의 문서·시험지·코드·과학 초록을 6단계 연속 도트 프레임
     `[F0 원본 적층 도면 → F1 발문·극성 커버 해체 → F2 본문 문장/예외 절 분해 → F3 소켓-근거 배선 체결 → F4 소크라테스 반례·180° ANC 불량 부품 제거 → F5 F0 앵커 고정 재조립]`
     으로 생성한다.
  2. **`GenieLatentActionWaveLearner` (Google DeepMind Genie / Genie 2 LAM + GameNGen Anti-Drift 파동 구현)**:
     - 연속 도트 프레임 쌍 `(F_t, F_{t+1})`의 `Wave-JEPA grid_2d` 출력 `(\Psi_t, \Psi_{t+1})`로부터
       비지도 **복소 잠재 행동 회전자** `\Delta\Psi_t = norm(\Psi_{t+1} \odot \Psi_t^*)` 를 **`0-BP`로 추출**한다.
     - 다단계 상상 롤아웃 시 매 스텝 불변 원본 프레임 `F_0`에 위상 앵커링(`\gamma = 0.18`, GameNGen Anti-Drift)을 걸어
       원문 이탈·환각 드리프트를 원천 차단한다.
  3. **`WorkedExampleDotDemonstrator` (못 풀었던 연습 문제 1건 → 6프레임 필름스트립 PNG & 애니메이션 GIF 시청 학습)**:
     - 봉인 유출 `0%` 가드(`sealed`/`blind` 즉시 `ValueError`) 아래, 다미가 놓쳤거나 기권했던 실제 **Practice** 문제 1건으로
       고해상도 6프레임 필름스트립 PNG + 연속 GIF 영상을 생성해 다미에게 순차 시청(`grid_2d` + `Genie` 5대 회전자 `0-BP` 각인)시킨다.
  4. **`DocumentMechanicThinkingEngine` (런타임 다단계 정비 시뮬레이션 사고엔진 — `Q9-Branch` & `HelixLivingRuntime` 직결!)**:
     - 단일 패스 패딩 0% Rust/CSR 배치 인코딩 + 예외 절 소켓 증폭 + Top-2 반사실 역전 대조(Multi-Step Elenchus) +
       소크라테스 6단계 자가 문답(사전계산 문단 재사용으로 재인코딩 0회!) + `F0` 앵커 재조립 검증(`D139_clean = True`).
  5. **`DocumentMechanicArena`**: 기존 Phase 4 4단계 정비 학습 아레나(하위 호환 + `Genie` 회전자 연동).
"""

from __future__ import annotations

import base64
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..agent.socratic_inquiry import SocraticSelfInquiryEngine
from ..compute_backend import get_compute_backend
from ..encoder.signal_wave_jepa import SignalWaveJEPACortex, generate_structural_counterfactuals


GENIE_ACTION_NAMES: Tuple[str, ...] = (
    "UNBOLT_ACTUATOR",      # F0 -> F1: 발문·극성 커버 해체
    "DISASSEMBLE_CHASSIS",  # F1 -> F2: 본문 절·예외 단서 부품 분해
    "SOCKET_WIRE_LINK",     # F2 -> F3: 보조모듈·발문 → 본문 근거 소켓 배선 체결
    "PRUNE_ANC_FAULT",      # F3 -> F4: 소크라테스 반례·180° ANC 불량 선지 밸브 제거
    "REASSEMBLE_ANCHOR",    # F4 -> F5: 검증 부품 재조립 + F0 불변 앵커 잠금
)

_EXCEPTION_CLAUSE_MARKERS: Tuple[str, ...] = (
    "단,", "다만", "제외", "그러나", "하지만", "반면", "그렇지 않", "아닌 경우", "불구하고",
    "however", "except", "unless", "although", "whereas", "nevertheless", "only if", "not ",
)


@dataclass
class DocumentPartSpec:
    """정비 시뮬레이션의 단일 분해 부품 명세(이름·역할·좌표·의존성)."""

    part_id: str          # "CHASSIS_PASSAGE" | "AUX_REF_TABLE" | "ACTUATOR_STEM" | "VALVE_CHOICE_1" ...
    role_ko: str
    bbox_128: Tuple[int, int, int, int]  # (x0, y0, x1, y1) in 128x128 monochrome dot canvas
    requires_unbolted: List[str]
    content_text: str
    subparts: List[str] = field(default_factory=list)
    linked_socket_idx: int = -1
    diagnostic_score: float = 0.0
    status: str = "MOUNTED"  # "MOUNTED" | "UNBOLTED" | "INSPECTED" | "FAULTY" | "VERIFIED"


@dataclass
class MechanicBlueprint:
    """적층 구조 `128×128` 흑백 도트 이미지 + 유니코드 점자 아스키 도면."""

    doc_id: str
    domain: str           # "PRACTICE_EXAM" | "CODE_DEBUG" | "SCIENCE_ABSTRACT" | "RUNTIME_THOUGHT"
    dot_canvas_128: np.ndarray  # (128, 128) uint8 {0, 1}
    braille_ascii: str
    parts: List[DocumentPartSpec]
    is_neg_actuator: bool = False


@dataclass
class MechanicRolloutResult:
    """4단계 정비 시뮬레이션 다단계 사고 롤아웃 최종 산출물 (`D139_clean = True`)."""

    choice_key: Optional[str]
    answer: Optional[str]
    confidence: float
    margin: float
    top_score: float
    cf_gap: float
    socratic_verdict: str
    anchor_coherence_f5_f0: float
    genie_rollout_coherence: float
    linked_socket_idx: int
    linked_socket_preview: str
    exception_clause_hits: int
    method_tag: str
    detail: str
    frames_128: List[np.ndarray] = field(default_factory=list)
    frame_labels: List[str] = field(default_factory=list)
    braille_summary: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "choice_key": self.choice_key,
            "answer": self.answer,
            "confidence": round(float(self.confidence), 4),
            "margin": round(float(self.margin), 4),
            "top_score": round(float(self.top_score), 4),
            "cf_gap": round(float(self.cf_gap), 4),
            "socratic_verdict": self.socratic_verdict,
            "anchor_coherence_f5_f0": round(float(self.anchor_coherence_f5_f0), 4),
            "genie_rollout_coherence": round(float(self.genie_rollout_coherence), 4),
            "linked_socket_idx": int(self.linked_socket_idx),
            "linked_socket_preview": self.linked_socket_preview,
            "exception_clause_hits": int(self.exception_clause_hits),
            "method_tag": self.method_tag,
            "detail": self.detail,
            "frame_labels": list(self.frame_labels),
            "frames_count": len(self.frames_128),
            "braille_summary": self.braille_summary,
        }


def render_dot_canvas_to_braille_ascii(canvas: np.ndarray, max_rows: int = 24, max_cols: int = 48) -> str:
    """`128×128` 흑백 도트 행렬을 고해상도 유니코드 점자(2×4 도트/셀) 아스키로 투영한다."""
    H, W = canvas.shape
    target_h = max(4, min(H, max_rows * 4))
    target_w = max(2, min(W, max_cols * 2))
    ys = np.linspace(0, H - 1, target_h).astype(int)
    xs = np.linspace(0, W - 1, target_w).astype(int)
    sub = (canvas[np.ix_(ys, xs)] > 0).astype(np.uint8)
    bit_map = (
        (0, 0, 0x01), (0, 1, 0x02), (0, 2, 0x04),
        (1, 0, 0x08), (1, 1, 0x10), (1, 2, 0x20),
        (0, 3, 0x40), (1, 3, 0x80),
    )
    lines: List[str] = []
    for r in range(0, target_h - 3, 4):
        row_chars: List[str] = []
        for c in range(0, target_w - 1, 2):
            code = 0x2800
            for dx, dy, bit in bit_map:
                if sub[r + dy, c + dx]:
                    code |= bit
            row_chars.append(chr(code))
        lines.append("".join(row_chars))
    return "\n".join(lines)


def _draw_rect_border(
    canvas: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    fill_density: float = 0.0,
    double_border: bool = False,
) -> None:
    H, W = canvas.shape
    x0, x1 = max(0, min(W - 1, x0)), max(0, min(W - 1, x1))
    y0, y1 = max(0, min(H - 1, y0)), max(0, min(H - 1, y1))
    canvas[y0, x0 : x1 + 1] = 1
    canvas[y1, x0 : x1 + 1] = 1
    canvas[y0 : y1 + 1, x0] = 1
    canvas[y0 : y1 + 1, x1] = 1
    if double_border and (x1 - x0) > 4 and (y1 - y0) > 4:
        canvas[y0 + 2, x0 + 2 : x1 - 1] = 1
        canvas[y1 - 2, x0 + 2 : x1 - 1] = 1
        canvas[y0 + 2 : y1 - 1, x0 + 2] = 1
        canvas[y0 + 2 : y1 - 1, x1 - 2] = 1
    if fill_density > 0.0 and (y1 - y0) > 4 and (x1 - x0) > 6:
        step_y = max(2, int(round(3.0 / max(0.2, min(1.0, fill_density)))))
        for yy in range(y0 + 3, y1 - 2, step_y):
            span = int((x1 - x0 - 6) * min(1.0, fill_density + 0.25))
            canvas[yy, x0 + 3 : x0 + 3 + max(2, span)] = 1


def _draw_dot_line(canvas: np.ndarray, x0: int, y0: int, x1: int, y1: int, thick: int = 1) -> None:
    H, W = canvas.shape
    steps = max(abs(x1 - x0), abs(y1 - y0), 1)
    xs = np.round(np.linspace(x0, x1, steps + 1)).astype(int)
    ys = np.round(np.linspace(y0, y1, steps + 1)).astype(int)
    for x, y in zip(xs, ys):
        for dy in range(-thick + 1, thick):
            for dx in range(-thick + 1, thick):
                xx, yy = x + dx, y + dy
                if 0 <= xx < W and 0 <= yy < H:
                    canvas[yy, xx] = 1


def _draw_bolt_square(canvas: np.ndarray, cx: int, cy: int, solid: bool = True) -> None:
    H, W = canvas.shape
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            xx, yy = cx + dx, cy + dy
            if 0 <= xx < W and 0 <= yy < H:
                if solid or (abs(dx) == 1 or abs(dy) == 1):
                    canvas[yy, xx] = 1


def _parse_document_into_parts(
    doc_id: str,
    raw_text: str,
    choices: Sequence[Dict[str, Any]],
    domain: str = "PRACTICE_EXAM",
    *,
    stem_override: Optional[str] = None,
    passage_override: Optional[str] = None,
    is_neg_override: Optional[bool] = None,
) -> MechanicBlueprint:
    """문서/시험지 원문을 적층 구조 `128×128` 흑백 도트 이미지와 부품 명세로 조립한다."""
    txt = str(raw_text or "").strip()
    is_neg = (
        bool(is_neg_override)
        if is_neg_override is not None
        else any(
            m in txt
            for m in ("않은 것", "틀린 것", "잘못된 것", "거리가 먼", "적절하지 않", "옳지 않", "NOT ", "EXCEPT", "least likely")
        )
    )

    ref_blocks: List[str] = []
    m_bogi = re.search(r"(<보기>[\s\S]{10,800}?)(?=\n\s*\n|###|$)", txt)
    if m_bogi:
        ref_blocks.append(m_bogi.group(1).strip())
    m_tab = re.search(r"(\\begin\{(?:tabular|array)\}[\s\S]{10,900}?\\end\{(?:tabular|array)\})", txt)
    if m_tab:
        ref_blocks.append(m_tab.group(1).strip())
    m_ref = re.search(r"(###\s*참고:?[\s\S]{10,600})", txt)
    if m_ref:
        ref_blocks.append(m_ref.group(1).strip())
    ref_text = "\n".join(ref_blocks).strip()

    if stem_override is not None and passage_override is not None:
        stem_text = str(stem_override).strip()
        passage_text = str(passage_override).strip()
    else:
        clean_body = txt
        for rb in ref_blocks:
            clean_body = clean_body.replace(rb, " ")
        sents = [s.strip() for s in re.split(r"(?<=[.!?。])\s+|\n+", clean_body) if len(s.strip()) >= 6]
        if len(sents) >= 2:
            stem_text = sents[-1]
            passage_text = " ".join(sents[:-1])
        else:
            stem_text = clean_body[-180:]
            passage_text = clean_body

    canvas = np.zeros((128, 128), dtype=np.uint8)
    _draw_rect_border(canvas, 2, 2, 125, 125, fill_density=0.0)
    for k in range(1, 5):
        canvas[2 + k, 2 + k] = 1
        canvas[2 + k, 125 - k] = 1

    parts: List[DocumentPartSpec] = []
    stem_box = (8, 8, 119, 26)
    _draw_rect_border(canvas, *stem_box, fill_density=min(0.9, len(stem_text) / 140.0))
    _draw_bolt_square(canvas, 11, 11, solid=True)
    _draw_bolt_square(canvas, 116, 11, solid=True)
    parts.append(
        DocumentPartSpec(
            part_id="ACTUATOR_STEM",
            role_ko="발문 구동기(요구 조건·긍정/부정 극성 지시자)",
            bbox_128=stem_box,
            requires_unbolted=[],
            content_text=stem_text,
            subparts=[f"POLARITY={'NEG' if is_neg else 'POS'}", stem_text[:100]],
        )
    )

    pass_box = (8, 30, 119, 68 if ref_text else 82)
    _draw_rect_border(canvas, *pass_box, fill_density=min(0.95, len(passage_text) / 450.0))
    pass_sents = [s.strip() for s in re.split(r"(?<=[.!?。])\s+|\n+", passage_text) if len(s.strip()) >= 8][:32]
    parts.append(
        DocumentPartSpec(
            part_id="CHASSIS_PASSAGE",
            role_ko="본문 섀시(핵심 명제·인과·예외 문장 부품 집합)",
            bbox_128=pass_box,
            requires_unbolted=["ACTUATOR_STEM"],
            content_text=passage_text,
            subparts=pass_sents or [passage_text[:120]],
        )
    )

    if ref_text:
        ref_box = (8, 72, 119, 92)
        _draw_rect_border(canvas, *ref_box, fill_density=0.75)
        ref_lines = [
            ln.strip()
            for ln in re.sub(r"\\(?:hline|begin\{[^}]+\}|end\{[^}]+\})", "\n", ref_text).replace("&", " | ").splitlines()
            if len(ln.strip()) >= 3
        ][:12]
        parts.append(
            DocumentPartSpec(
                part_id="AUX_REF_TABLE",
                role_ko="보조 참고·표·<보기> 모듈(본문 소켓 체결 대상)",
                bbox_128=ref_box,
                requires_unbolted=["ACTUATOR_STEM", "CHASSIS_PASSAGE"],
                content_text=ref_text,
                subparts=ref_lines or [ref_text[:100]],
            )
        )

    y_top = 96 if ref_text else 86
    n_ch = max(1, len(choices))
    slot_w = max(16, (112 // n_ch) - 2)
    deps_valves = ["ACTUATOR_STEM", "CHASSIS_PASSAGE"] + (["AUX_REF_TABLE"] if ref_text else [])
    for idx, ch in enumerate(choices[:5]):
        ck = str(ch.get("key") or (idx + 1))
        ct = str(ch.get("text") or "").strip()
        x0 = 8 + idx * (slot_w + 2)
        x1 = min(119, x0 + slot_w)
        v_box = (x0, y_top, x1, 120)
        _draw_rect_border(canvas, *v_box, fill_density=min(0.85, len(ct) / 80.0))
        parts.append(
            DocumentPartSpec(
                part_id=f"VALVE_CHOICE_{ck}",
                role_ko=f"선택지 밸브 {ck}(본문-발문 정합성 테스트 대상)",
                bbox_128=v_box,
                requires_unbolted=list(deps_valves),
                content_text=ct,
                subparts=[f"KEY={ck}", ct[:90]],
            )
        )

    braille = render_dot_canvas_to_braille_ascii(canvas, max_rows=20, max_cols=44)
    return MechanicBlueprint(
        doc_id=doc_id,
        domain=domain,
        dot_canvas_128=canvas,
        braille_ascii=braille,
        parts=parts,
        is_neg_actuator=is_neg,
    )


def build_6frame_dot_sequence(
    bp: MechanicBlueprint,
    *,
    linked_socket_idx: int = 0,
    exception_indices: Sequence[int] = (),
    faulty_keys: Sequence[str] = (),
    verified_key: Optional[str] = None,
) -> Tuple[List[np.ndarray], List[str]]:
    """단일 적층 도면 `MechanicBlueprint`로부터 6프레임 연속 흑백 도트(`128×128`) 작업 시퀀스를 생성한다."""
    actuator = next((p for p in bp.parts if p.part_id == "ACTUATOR_STEM"), None)
    chassis = next((p for p in bp.parts if p.part_id == "CHASSIS_PASSAGE"), None)
    aux = next((p for p in bp.parts if p.part_id == "AUX_REF_TABLE"), None)
    valves = [p for p in bp.parts if p.part_id.startswith("VALVE_CHOICE_")]
    exc_set = set(int(i) for i in exception_indices)
    fault_set = {str(k).strip().upper() for k in faulty_keys}
    ver_k = str(verified_key or "").strip().upper()

    # Frame 0: F0_RAW_BLUEPRINT (원본 적층 도면 — GameNGen 불변 앵커 기준!)
    f0 = bp.dot_canvas_128.copy()

    # Frame 1: F1_UNBOLT_ACTUATOR (상단 발문 구동기 볼트 해체 & 극성 파형 표시)
    f1 = bp.dot_canvas_128.copy()
    if actuator is not None:
        x0, y0, x1, y1 = actuator.bbox_128
        f1[y0 : y1 + 1, x0 : x1 + 1] = 0
        # 2픽셀 위로 부양된 해체 상태 + 빈 볼트 구멍
        lift_y0, lift_y1 = max(3, y0 - 2), max(10, y1 - 2)
        _draw_rect_border(f1, x0, lift_y0, x1, lift_y1, fill_density=0.0, double_border=True)
        _draw_bolt_square(f1, x0 + 4, lift_y0 + 4, solid=False)
        _draw_bolt_square(f1, x1 - 4, lift_y0 + 4, solid=False)
        # 극성 기호: 부정(NEG)이면 180° ANC 톱니 역위상 파형, 긍정(POS)이면 수평 동위상 바!
        mid_y = (lift_y0 + lift_y1) // 2
        if bp.is_neg_actuator:
            for xx in range(x0 + 12, x1 - 12, 4):
                _draw_dot_line(f1, xx, mid_y - 3, xx + 2, mid_y + 3)
                _draw_dot_line(f1, xx + 2, mid_y + 3, xx + 4, mid_y - 3)
        else:
            _draw_dot_line(f1, x0 + 14, mid_y, x1 - 14, mid_y, thick=2)
            _draw_dot_line(f1, (x0 + x1) // 2, mid_y - 4, (x0 + x1) // 2, mid_y + 4, thick=1)

    # Frame 2: F2_DISASSEMBLE_CHASSIS (본문 섀시를 개별 문장/예외 절 슬롯으로 분해!)
    f2 = f1.copy()
    clause_centers: List[Tuple[int, int]] = []
    if chassis is not None:
        cx0, cy0, cx1, cy1 = chassis.bbox_128
        f2[cy0 : cy1 + 1, cx0 : cx1 + 1] = 0
        _draw_rect_border(f2, cx0, cy0, cx1, cy1, fill_density=0.0)
        n_cl = max(2, min(8, len(chassis.subparts)))
        slot_h = max(4, (cy1 - cy0 - 6) // n_cl)
        for ci in range(n_cl):
            sy0 = cy0 + 3 + ci * slot_h
            sy1 = min(cy1 - 2, sy0 + max(2, slot_h - 2))
            sent_len = len(chassis.subparts[ci]) if ci < len(chassis.subparts) else 24
            bar_w = max(14, min(cx1 - cx0 - 16, int((cx1 - cx0 - 16) * min(1.0, sent_len / 70.0))))
            _draw_rect_border(f2, cx0 + 10, sy0, cx0 + 10 + bar_w, sy1, fill_density=0.5)
            # 예외/단서 절이면 좌측 마진에 이중 경고 노치 `||` 각인!
            if ci in exc_set:
                _draw_bolt_square(f2, cx0 + 5, (sy0 + sy1) // 2, solid=True)
            clause_centers.append((cx0 + 10 + bar_w // 2, (sy0 + sy1) // 2))

    # Frame 3: F3_SOCKET_WIRE_LINK (발문 & AUX 모듈 → 본문 활성 근거 소켓 배선 연결!)
    f3 = f2.copy()
    active_socket_pt = (64, 50)
    if clause_centers:
        si = max(0, min(len(clause_centers) - 1, int(linked_socket_idx)))
        active_socket_pt = clause_centers[si]
        sx, sy = active_socket_pt
        _draw_rect_border(f3, max(10, sx - 24), max(32, sy - 4), min(117, sx + 24), min(80, sy + 4), double_border=True)
        if actuator is not None:
            ax = (actuator.bbox_128[0] + actuator.bbox_128[2]) // 2
            ay = actuator.bbox_128[3] - 1
            _draw_dot_line(f3, ax, ay, sx, sy - 4, thick=1)
        if aux is not None:
            bx = (aux.bbox_128[0] + aux.bbox_128[2]) // 2
            by = aux.bbox_128[1]
            _draw_dot_line(f3, bx, by, sx, sy + 4, thick=1)

    # Frame 4: F4_SOCRATIC_FAULT_PRUNE (선지 밸브 점화 → 불량/ANC 모순 밸브 X 마킹 제거!)
    f4 = f3.copy()
    ver_valve_center: Optional[Tuple[int, int]] = None
    for v in valves:
        vk = v.part_id.replace("VALVE_CHOICE_", "").strip().upper()
        vx0, vy0, vx1, vy1 = v.bbox_128
        if vk in fault_set and vk != ver_k:
            # 불량 부품 X 교차 마킹 (소크라테스 반례·180° ANC 기각!)
            _draw_dot_line(f4, vx0 + 2, vy0 + 2, vx1 - 2, vy1 - 2, thick=1)
            _draw_dot_line(f4, vx1 - 2, vy0 + 2, vx0 + 2, vy1 - 2, thick=1)
        elif vk == ver_k and ver_k:
            # 생존·검증 후보 밸브 이중 테두리 점화!
            f4[vy0 + 1 : vy1, vx0 + 1 : vx1] = 0
            _draw_rect_border(f4, vx0, vy0, vx1, vy1, fill_density=0.9, double_border=True)
            ver_valve_center = ((vx0 + vx1) // 2, vy0)

    # Frame 5: F5_REASSEMBLE_ANCHORED (검증 밸브 ↔ 근거 소켓 체결 + 좌측 F0 불변 앵커 기둥 잠금!)
    f5 = f4.copy()
    if ver_valve_center is not None:
        _draw_dot_line(f5, ver_valve_center[0], ver_valve_center[1], active_socket_pt[0], active_socket_pt[1], thick=2)
    # GameNGen Anti-Drift 불변 앵커 척추(좌측 x=4..5 실선 잠금 + 우측 완료 마크!)
    _draw_dot_line(f5, 4, 6, 4, 121, thick=1)
    _draw_bolt_square(f5, 122, 64, solid=True)

    labels = [
        "F0 원본 적층 도면 (Anchor)",
        "F1 발문·극성 커버 해체",
        "F2 본문 절·예외 단서 분해",
        "F3 소켓-근거 배선 체결",
        "F4 소크라테스·ANC 불량 제거",
        "F5 앵커 고정 재조립 완료",
    ]
    return [f0, f1, f2, f3, f4, f5], labels


# ----------------------------------------------------------------------
# Google DeepMind Genie / Genie 2 LAM + GameNGen Anti-Drift 순수 파동 학습기 (0-BP!)
# ----------------------------------------------------------------------


class GenieLatentActionWaveLearner:
    """`0% Attention · 0% Softmax · 0-BP` 비지도 잠재 행동 회전자(`ΔΨ = norm(Ψ_{t+1} ⊙ Ψ_t*)`) + GameNGen 앵커 롤아웃 엔진."""

    def __init__(self, wave_jepa: Optional[SignalWaveJEPACortex] = None, anchor_gamma: float = 0.18) -> None:
        self.wave_jepa = wave_jepa
        self.anchor_gamma = float(anchor_gamma)
        self.action_rotors: Dict[str, np.ndarray] = {}
        self.action_counts: Dict[str, int] = {}
        self.watched_sequences: int = 0

    def attach_wave_jepa(self, wave_jepa: Optional[SignalWaveJEPACortex]) -> None:
        self.wave_jepa = wave_jepa

    @staticmethod
    def _c_unit(v: np.ndarray) -> np.ndarray:
        nrm = float(np.sqrt(np.sum(np.abs(v) ** 2) + 1e-8))
        return (v / np.float32(nrm)).astype(np.complex64)

    def encode_dot_frames(self, frames_128: Sequence[np.ndarray]) -> np.ndarray:
        """연속 `128×128` 도트 프레임들을 `Wave-JEPA grid_2d` 동일 복소 위상 공간 `ℂ^d`로 배치 인코딩한다."""
        if self.wave_jepa is None or not frames_128:
            return np.zeros((0, 1), dtype=np.complex64)
        proj_frames = [self.wave_jepa.projector.project_grid_2d(fr.astype(np.float32)) for fr in frames_128]
        return self.wave_jepa.encode_frames_batch(proj_frames).astype(np.complex64)

    def watch_frame_sequence(
        self,
        frames_128: Sequence[np.ndarray],
        action_names: Sequence[str] = GENIE_ACTION_NAMES,
        *,
        runtime: Any = None,
        demo_id: str = "DEMO",
        commit_0bp: bool = True,
    ) -> Dict[str, Any]:
        """연속 도트 시퀀스를 시청하고 `0-BP`로 5대 잠재 행동 파동 회전자(`ΔΨ_t`)를 추출·축적한다."""
        if self.wave_jepa is None or len(frames_128) < 2:
            return {"watched": False, "rotors_learned": 0, "mean_rollout_coherence": 0.0}

        psis = self.encode_dot_frames(frames_128)  # (K, d)
        psi_0 = psis[0]
        K = psis.shape[0]
        step_reports: List[Dict[str, Any]] = []
        coherences: List[float] = []

        for t in range(min(K - 1, len(action_names))):
            act = str(action_names[t])
            # 비지도 잠재 행동 추출(Genie LAM 파동 등가): `ΔΨ_t = norm(Ψ_{t+1} ⊙ conj(Ψ_t))` (역전파 0회!)
            raw_rotor = psis[t + 1] * np.conj(psis[t])
            # 단위 위상 회전자 정규화 (진폭 붕괴 방지 + 원형 합성곱 보존)
            rotor_unit = (raw_rotor / (np.abs(raw_rotor).astype(np.float32) + np.float32(1e-6))).astype(np.complex64)

            if act in self.action_rotors and self.action_rotors[act].shape == rotor_unit.shape:
                cnt = self.action_counts.get(act, 1)
                merged = (np.float32(cnt) * self.action_rotors[act] + rotor_unit)
                self.action_rotors[act] = (merged / (np.abs(merged).astype(np.float32) + np.float32(1e-6))).astype(np.complex64)
                self.action_counts[act] = cnt + 1
            else:
                self.action_rotors[act] = rotor_unit
                self.action_counts[act] = 1

            # GameNGen Anti-Drift 앵커 예측 정합성 측정: `Ψ̂_{t+1} = norm((1-γ)(Ψ_t ⊙ ΔΨ) + γ·Ψ_0)`
            pred_next = self.predict_next_frame_wave(psis[t], act, anchor_psi0=psi_0)
            coh = float(np.real(np.vdot(pred_next, psis[t + 1])))
            anc_sim = float(np.real(np.vdot(psis[t + 1], psi_0)))
            coherences.append(coh)
            step_reports.append({
                "step": t,
                "action": act,
                "rollout_coherence": round(coh, 4),
                "anchor_f0_sim": round(anc_sim, 4),
                "observations": self.action_counts[act],
            })

        self.watched_sequences += 1
        committed = False
        if commit_0bp and runtime is not None and hasattr(runtime, "observe"):
            q_res = runtime.observe(
                op="fact",
                scope="절차_월드모델",
                ent_a=f"도트정비_잠재행동::{demo_id[:24]}",
                ent_b_or_loc="발문해체->본문분해->소켓배선->ANC반례제거->F0앵커재조립",
                relation="procedure_chain",
                trust_level="verified",
                provenance="GENIE_LATENT_ACTION_0BP",
            )
            committed = bool(
                q_res.get("admitted")
                or q_res.get("applied")
                or q_res.get("observed")
                or (not q_res.get("quarantined", True))
                or q_res.get("status") in ("ADMITTED", "OBSERVED", "COMMITTED", "OK")
            )

        return {
            "watched": True,
            "demo_id": demo_id,
            "frames_encoded": int(K),
            "rotors_learned": len(self.action_rotors),
            "mean_rollout_coherence": round(float(np.mean(coherences)) if coherences else 0.0, 4),
            "f5_f0_anchor_coherence": round(float(np.real(np.vdot(psis[-1], psi_0))), 4),
            "committed_0bp": committed,
            "steps": step_reports,
        }

    def predict_next_frame_wave(
        self,
        cur_psi: np.ndarray,
        action_name: str,
        *,
        anchor_psi0: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """현재 도트 프레임 파동 `Ψ_t`에 잠재 행동 회전자 `ΔΨ_act`를 곱하고 `F_0` 앵커로 드리프트를 제어한다."""
        rotor = self.action_rotors.get(action_name)
        if rotor is None or rotor.shape != cur_psi.shape:
            base = cur_psi
        else:
            base = (cur_psi * rotor).astype(np.complex64)
        if anchor_psi0 is not None and anchor_psi0.shape == cur_psi.shape:
            g = np.float32(self.anchor_gamma)
            return self._c_unit((np.float32(1.0) - g) * base + g * anchor_psi0)
        return self._c_unit(base)

    def evaluate_rollout_coherence(self, frames_128: Sequence[np.ndarray]) -> Tuple[float, float]:
        """신규 문서의 6프레임 롤아웃이 학습된 `Genie` 행동 회전자 및 `F0` 앵커와 얼마나 정합하는지 반환한다."""
        if self.wave_jepa is None or len(frames_128) < 2:
            return 0.0, 0.0
        psis = self.encode_dot_frames(frames_128)
        psi_0 = psis[0]
        f5_f0 = float(np.real(np.vdot(psis[-1], psi_0)))
        if not self.action_rotors:
            return f5_f0, f5_f0
        cohs: List[float] = []
        for t in range(min(psis.shape[0] - 1, len(GENIE_ACTION_NAMES))):
            act = GENIE_ACTION_NAMES[t]
            if act in self.action_rotors and self.action_rotors[act].shape == psis[t].shape:
                pred = self.predict_next_frame_wave(psis[t], act, anchor_psi0=psi_0)
                cohs.append(float(np.real(np.vdot(pred, psis[t + 1]))))
        mean_coh = float(np.mean(cohs)) if cohs else f5_f0
        return f5_f0, mean_coh

    def summary(self) -> Dict[str, Any]:
        return {
            "watched_sequences": int(self.watched_sequences),
            "action_rotors_count": len(self.action_rotors),
            "action_counts": dict(self.action_counts),
            "anchor_gamma": self.anchor_gamma,
        }

    def export_state(self) -> Dict[str, Any]:
        """학습된 5대 `Genie 0-BP` 잠재 행동 회전자를 JSON 직렬화 가능한 경량 사전(`~12KB`, 0% pickle)으로 내보낸다."""
        rotors_b64: Dict[str, Dict[str, Any]] = {}
        for act, arr in self.action_rotors.items():
            c64 = np.asarray(arr, dtype=np.complex64).ravel()
            rotors_b64[str(act)] = {
                "dim": int(c64.shape[0]),
                "re_b64": base64.b64encode(c64.real.astype(np.float32).tobytes()).decode("ascii"),
                "im_b64": base64.b64encode(c64.imag.astype(np.float32).tobytes()).decode("ascii"),
            }
        return {
            "version": "genie_rotors_0bp_v1",
            "watched_sequences": int(self.watched_sequences),
            "anchor_gamma": float(self.anchor_gamma),
            "action_counts": {str(k): int(v) for k, v in self.action_counts.items()},
            "action_rotors": rotors_b64,
        }

    def import_state(self, state: Dict[str, Any]) -> bool:
        """저장된 `Genie 0-BP` 회전자 상태를 복원한다 (`D139` 무변이 복원!)."""
        if not isinstance(state, dict) or "action_rotors" not in state:
            return False
        restored: Dict[str, np.ndarray] = {}
        for act, spec in (state.get("action_rotors") or {}).items():
            try:
                dim = int(spec["dim"])
                re_arr = np.frombuffer(base64.b64decode(spec["re_b64"]), dtype=np.float32)
                im_arr = np.frombuffer(base64.b64decode(spec["im_b64"]), dtype=np.float32)
                if re_arr.size == dim and im_arr.size == dim:
                    restored[str(act)] = (re_arr + 1j * im_arr).astype(np.complex64)
            except Exception:
                continue
        if not restored and int(state.get("watched_sequences", 0)) <= 0:
            return False
        self.action_rotors = restored
        self.action_counts = {str(k): int(v) for k, v in (state.get("action_counts") or {}).items()}
        self.watched_sequences = int(state.get("watched_sequences", 0))
        if "anchor_gamma" in state:
            self.anchor_gamma = float(state["anchor_gamma"])
        return True

    def save_state(self, path: Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.export_state(), ensure_ascii=False, indent=2), encoding="utf-8")
        return p

    def load_state(self, path: Path) -> bool:
        p = Path(path)
        if not p.is_file():
            return False
        try:
            return self.import_state(json.loads(p.read_text(encoding="utf-8")))
        except Exception:
            return False


# ----------------------------------------------------------------------
# 못 풀었던 연습 문제 1건 → 6프레임 연속 적층 도트 시범 예시 PNG + GIF 생성·시청 학습기
# ----------------------------------------------------------------------


class WorkedExampleDotDemonstrator:
    """실제 Practice 미해결/오답 문제 1건의 6프레임 연속 도트 분해·추론 시범 영상(PNG+GIF) 생성 및 `0-BP` 시청 학습."""

    @staticmethod
    def _load_font(size: int = 16) -> Any:
        from PIL import ImageFont  # type: ignore

        font_cands = [
            "C:/Windows/Fonts/malgunbd.ttf",
            "C:/Windows/Fonts/malgun.ttf",
            "/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        ]
        for fp in font_cands:
            if Path(fp).is_file():
                try:
                    return ImageFont.truetype(fp, size=size)
                except Exception:
                    pass
        return ImageFont.load_default()

    @classmethod
    def render_filmstrip_and_gif(
        cls,
        *,
        frames_128: Sequence[np.ndarray],
        frame_labels: Sequence[str],
        stage_notes: Sequence[str],
        header_title: str,
        footer_summary: str,
        out_png_path: Path,
        out_gif_path: Path,
    ) -> Dict[str, Any]:
        """6개 `128×128` 흑백 적층 도트 프레임을 고해상도 3×2 필름스트립 PNG + 연속 GIF 애니메이션으로 렌더링한다."""
        from PIL import Image, ImageDraw  # type: ignore

        out_png_path = Path(out_png_path)
        out_gif_path = Path(out_gif_path)
        out_png_path.parent.mkdir(parents=True, exist_ok=True)
        out_gif_path.parent.mkdir(parents=True, exist_ok=True)

        f_title = cls._load_font(20)
        f_sub = cls._load_font(15)
        f_small = cls._load_font(13)

        # 다크 테마 도트 매트릭스 팔레트 (Dami Studio 어두운 테마 통일!)
        bg_col = (14, 17, 23)
        panel_bg = (22, 27, 36)
        dot_on = (126, 231, 135)      # 선명한 에메랄드-모노크롬 도트 (시인성 극대화)
        dot_off = (18, 22, 30)
        accent = (88, 166, 255)
        text_hi = (230, 237, 243)
        text_dim = (155, 168, 184)

        def _upscale_dot(mat128: np.ndarray, size: int = 384) -> Any:
            rgb = np.zeros((128, 128, 3), dtype=np.uint8)
            rgb[:, :] = dot_off
            mask = mat128 > 0
            rgb[mask] = dot_on
            im = Image.fromarray(rgb, mode="RGB")
            return im.resize((size, size), resample=Image.Resampling.NEAREST)

        # 1) 3×2 고해상도 필름스트립 PNG (`1320 × 1040`)
        cols, rows = 3, 2
        tile_sz = 384
        pad_x, pad_y = 26, 24
        top_h, bot_h = 74, 52
        cell_w = tile_sz + 24
        cell_h = tile_sz + 76
        full_w = pad_x * 2 + cols * cell_w + (cols - 1) * 18
        full_h = top_h + rows * cell_h + (rows - 1) * 18 + bot_h

        sheet = Image.new("RGB", (full_w, full_h), bg_col)
        dr = ImageDraw.Draw(sheet)
        dr.text((pad_x, 18), header_title, fill=text_hi, font=f_title)
        dr.text((pad_x, 46), "128x128 Layered Monochrome Dot-Matrix -> Wave-JEPA grid_2d -> Genie 0-BP Latent Action Rotors", fill=accent, font=f_small)

        gif_frames: List[Any] = []
        for idx, mat in enumerate(frames_128[:6]):
            r_i, c_i = divmod(idx, cols)
            x0 = pad_x + c_i * (cell_w + 18)
            y0 = top_h + r_i * (cell_h + 18)
            dr.rectangle([x0, y0, x0 + cell_w, y0 + cell_h], fill=panel_bg, outline=(48, 54, 61), width=2)
            lbl = frame_labels[idx] if idx < len(frame_labels) else f"Frame {idx}"
            note = stage_notes[idx] if idx < len(stage_notes) else ""
            dr.text((x0 + 12, y0 + 8), lbl, fill=accent, font=f_sub)
            dot_im = _upscale_dot(mat, size=tile_sz)
            sheet.paste(dot_im, (x0 + 12, y0 + 34))
            dr.text((x0 + 12, y0 + 34 + tile_sz + 10), note[:54], fill=text_dim, font=f_small)

            # 개별 GIF 프레임 (`520 × 580`)
            g_im = Image.new("RGB", (520, 580), bg_col)
            gd = ImageDraw.Draw(g_im)
            gd.text((20, 14), header_title[:46], fill=text_hi, font=f_sub)
            gd.text((20, 38), f"[{idx + 1}/6] {lbl}", fill=accent, font=f_sub)
            dot_big = _upscale_dot(mat, size=448)
            g_im.paste(dot_big, (36, 68))
            gd.text((20, 528), note[:62], fill=text_hi, font=f_small)
            gd.text((20, 550), footer_summary[:64], fill=text_dim, font=f_small)
            gif_frames.append(g_im)

        dr.text((pad_x, full_h - 36), footer_summary, fill=text_hi, font=f_sub)
        sheet.save(out_png_path, format="PNG", optimize=True)
        if gif_frames:
            gif_frames[0].save(
                out_gif_path,
                save_all=True,
                append_images=gif_frames[1:],
                duration=1350,
                loop=0,
                optimize=True,
            )

        return {
            "filmstrip_png": str(out_png_path),
            "filmstrip_bytes": int(out_png_path.stat().st_size),
            "animation_gif": str(out_gif_path),
            "animation_gif_bytes": int(out_gif_path.stat().st_size),
            "frames_rendered": len(gif_frames),
        }

    @classmethod
    def demonstrate_and_teach_practice_item(
        cls,
        *,
        runtime: Any,
        genie_learner: GenieLatentActionWaveLearner,
        practice_item: Dict[str, Any],
        split_name: str = "practice_only",
        out_png_path: Path,
        out_gif_path: Path,
        commit_0bp: bool = True,
    ) -> Dict[str, Any]:
        """봉인 `0%` 가드 아래 못 풀었던 Practice 1문항의 6프레임 연속 시범 예시를 렌더링하고 다미에게 시청 학습시킨다."""
        if "sealed" in str(split_name).lower() or "blind" in str(split_name).lower() or bool(practice_item.get("is_sealed")):
            raise ValueError("SECURITY GUARD: Sealed/Blind 문항은 시범 예시 학습에 절대 사용할 수 없습니다!")

        q_txt = str(practice_item.get("question") or "").strip()
        choices = list(practice_item.get("choices") or [])
        gold_key = str(practice_item.get("answer_key") or practice_item.get("gold_key") or practice_item.get("gold") or "").strip().upper()
        subj = str(practice_item.get("subject") or "PRACTICE")
        doc_id = f"WORKED_DEMO_{subj[:14]}"

        bp = _parse_document_into_parts(doc_id, q_txt, choices, domain="PRACTICE_WORKED_DEMO")
        chassis = next((p for p in bp.parts if p.part_id == "CHASSIS_PASSAGE"), None)
        pass_sents = chassis.subparts if chassis else [q_txt[:160]]
        exc_idxs = [i for i, s in enumerate(pass_sents) if any(m in s.lower() for m in _EXCEPTION_CLAUSE_MARKERS)]

        # 근거 소켓 연결: 정답 선지(연습 문제 전용!)가 본문 어느 절에 체결되는지 시범 배선!
        jepa = getattr(getattr(runtime, "q9_branch", None), "signal_wave_jepa", None)
        gold_choice = next((c for c in choices if str(c.get("key", "")).strip().upper() == gold_key), choices[0] if choices else None)
        linked_idx = 0
        if jepa is not None and pass_sents and gold_choice is not None:
            _, s_ctx, _ = jepa.encode_passage_doc(pass_sents[:24])
            s_gold, _ = jepa.encode_text(str(gold_choice.get("text") or "empty"))
            res_v = get_compute_backend().complex_sonar_resonance(s_ctx, s_gold)
            linked_idx = int(np.argmin(res_v) if bp.is_neg_actuator else np.argmax(res_v))

        faulty_keys = [
            str(c.get("key", "")).strip().upper()
            for c in choices
            if str(c.get("key", "")).strip().upper() != gold_key
        ]
        frames_128, labels = build_6frame_dot_sequence(
            bp,
            linked_socket_idx=linked_idx,
            exception_indices=exc_idxs,
            faulty_keys=faulty_keys,
            verified_key=gold_key or None,
        )

        # 다미가 6프레임 연속 시범 영상을 시청하고 5대 잠재 행동 회전자(`ΔΨ_0..4`)를 `0-BP`로 체득!
        genie_learner.attach_wave_jepa(jepa)
        watch_rep = genie_learner.watch_frame_sequence(
            frames_128,
            GENIE_ACTION_NAMES,
            runtime=runtime,
            demo_id=doc_id,
            commit_0bp=commit_0bp,
        )

        stage_notes = [
            f"Raw doc: {len(pass_sents)} clauses, {len(choices)} valves bolted",
            f"Unbolted stem -> {'NEG (180 ANC)' if bp.is_neg_actuator else 'POS (Constructive)'}",
            f"Disassembled {len(pass_sents)} clauses (exceptions: {len(exc_idxs)})",
            f"Wired stem/aux -> Evidence socket #{linked_idx + 1}",
            f"Pruned {len(faulty_keys)} faulty valves (Socratic + 180 ANC)",
            f"Locked valve [{gold_key}] + F0 anchor ({watch_rep['f5_f0_anchor_coherence']:+.2f})",
        ]
        render_rep = cls.render_filmstrip_and_gif(
            frames_128=frames_128,
            frame_labels=labels,
            stage_notes=stage_notes,
            header_title=f"Dami Worked-Example Dot Mechanic [{subj}] (Practice 0% Sealed)",
            footer_summary=(
                f"Genie 0-BP Rotors={watch_rep['rotors_learned']}/5 | "
                f"Rollout Coh={watch_rep['mean_rollout_coherence']:+.3f} | "
                f"F5<->F0 Anchor={watch_rep['f5_f0_anchor_coherence']:+.3f}"
            ),
            out_png_path=out_png_path,
            out_gif_path=out_gif_path,
        )
        return {
            "doc_id": doc_id,
            "subject": subj,
            "gold_key": gold_key,
            "is_neg_actuator": bp.is_neg_actuator,
            "clauses_count": len(pass_sents),
            "exception_clauses": len(exc_idxs),
            "linked_socket_idx": linked_idx,
            "linked_socket_preview": (pass_sents[linked_idx][:80] if linked_idx < len(pass_sents) else ""),
            "genie_watch": watch_rep,
            "media": render_rep,
        }


# ----------------------------------------------------------------------
# 런타임 승격: 다단계 4층 적층 도트 정비 사고엔진 (`DocumentMechanicThinkingEngine`)
# ----------------------------------------------------------------------


class DocumentMechanicThinkingEngine:
    """정비 시뮬레이션을 다미의 런타임 다단계 사고 로직(`MECHANIC_DOT_ROLLOUT`)으로 승격한 범용 엔진.

    작동 원리 (`0% Attention · 0% Softmax · 0-BP · D139_clean = True`):
      1. **Stage 1 (`UNBOLT_ACTUATOR`)**: 발문·극성·예외 절·참고`<보기>`/표 분리.
      2. **Stage 2 (`DISASSEMBLE_CHASSIS` & `SOCKET_WIRE_LINK`)**: 단일 Rust/CSR 배치 인코딩으로 본문 문장 소켓,
         발문/보조모듈 체결 가중치, 예외 절 가중치(`+0.25`)를 계산.
      3. **Stage 3 (`FAULT_DIAGNOSIS` & Multi-Step Counterfactual Elenchus)**:
         각 선지 밸브의 소켓 보강공명 + 무분기 `180° ANC` 반박 감점을 산출하고, 상위 2개 밸브에 대해 구조 반사실
         (`주어↔목적어·극성 반전`)을 생성해 `orig_res - cf_res` 다단계 반례 마진을 직접 검증한 뒤 소크라테스 6단계 감사 수행.
      4. **Stage 4 (`REASSEMBLE_ANCHORED`)**: 6프레임 연속 `128×128` 도트 롤아웃을 생성해 `F0` 불변 앵커 정합도 및
         `Genie` 잠재 행동 회전자 일치도를 확인 후 정밀 게이트 통과 시 최종 답안 확정!
    """

    def __init__(
        self,
        wave_jepa: Optional[SignalWaveJEPACortex] = None,
        socratic_engine: Optional[SocraticSelfInquiryEngine] = None,
        genie_learner: Optional[GenieLatentActionWaveLearner] = None,
    ) -> None:
        self.wave_jepa = wave_jepa
        self.socratic = socratic_engine or SocraticSelfInquiryEngine(wave_jepa=wave_jepa)
        self.genie = genie_learner or GenieLatentActionWaveLearner(wave_jepa=wave_jepa)
        # Practice 전용 보정 정밀도 문턱 (봉인 유출 0%!)
        self.mech_pos_min_top: float = 0.44
        self.mech_pos_min_margin: float = 0.13
        self.mech_neg_min_margin: float = 0.15
        self.mech_min_cf_gap: float = 0.04
        self.total_rollouts: int = 0
        self.total_confirmed: int = 0
        self.last_rollout: Optional[MechanicRolloutResult] = None

    def attach_wave_jepa(self, wave_jepa: Optional[SignalWaveJEPACortex]) -> None:
        self.wave_jepa = wave_jepa
        self.socratic.attach_wave_jepa(wave_jepa)
        self.genie.attach_wave_jepa(wave_jepa)

    def solve_multistep_rollout(
        self,
        *,
        question_text: str,
        passage_text: str,
        choices: Sequence[Dict[str, Any]],
        is_neg: bool = False,
        rejected_choice_keys: Optional[set[str]] = None,
        max_sentences: int = 48,
        force_pick: bool = False,
        render_dot_frames: bool = False,
        domain: str = "RUNTIME_THOUGHT",
        learn_genie_0bp: bool = False,
    ) -> Optional[MechanicRolloutResult]:
        """다단계 정비 시뮬레이션 롤아웃으로 문서를 분해·소켓연결·반례진단·재조립하여 해답을 도출한다 (`D139_clean`).

        주의: `learn_genie_0bp`는 기본값 `False`로, 블라인드 평가 시 `D139_clean = True`(파라미터·회전자 0% 변이)를
        절대 보장한다. 오직 명시적 연습/자율학습 세션에서만 `learn_genie_0bp=True`로 `Genie` 5대 회전자를 `0-BP` 강화한다.
        """
        jepa = self.wave_jepa
        if jepa is None or not jepa.frozen or jepa.train_steps <= 0:
            return None
        rej = rejected_choice_keys or set()
        alive = [c for c in choices if str(c.get("key", "")) not in rej]
        if len(alive) < 2:
            return None
        p_raw = str(passage_text or "").strip()
        if len(p_raw) < 36:
            return None

        self.total_rollouts += 1
        bp = _parse_document_into_parts(
            doc_id=f"ROLLOUT_{self.total_rollouts}",
            raw_text=f"{p_raw}\n{question_text}",
            choices=alive,
            domain=domain,
            stem_override=str(question_text or p_raw[:120]),
            passage_override=p_raw,
            is_neg_override=is_neg,
        )
        chassis = next((p for p in bp.parts if p.part_id == "CHASSIS_PASSAGE"), None)
        aux = next((p for p in bp.parts if p.part_id == "AUX_REF_TABLE"), None)
        actuator = next((p for p in bp.parts if p.part_id == "ACTUATOR_STEM"), None)

        sents = [s.strip() for s in re.split(r"(?<=[.!?。])\s+|\n+", p_raw) if len(s.strip()) >= 8]
        if not sents:
            sents = [p_raw]
        sents = sents[: max(4, int(max_sentences))]
        exc_idxs = [i for i, s in enumerate(sents) if any(m in s.lower() for m in _EXCEPTION_CLAUSE_MARKERS)]

        # Stage 2: 단일 패딩 0% Rust/CSR 배치 인코딩: [발문] + ([AUX]) + [본문 M문장] + [선지 C개]
        backend = get_compute_backend()
        has_aux = bool(aux is not None and len(aux.content_text) >= 12)
        stem_str = (actuator.content_text if actuator else question_text) or p_raw[:120]
        choice_strs = [str(c.get("text", "")).strip() or "empty" for c in alive]

        batch_texts: List[str] = [stem_str]
        if has_aux and aux is not None:
            batch_texts.append(aux.content_text[:320])
        sent_start = len(batch_texts)
        batch_texts.extend(sents)
        ch_start = len(batch_texts)
        batch_texts.extend(choice_strs)

        all_w = jepa.encode_texts_batch(batch_texts)
        s_stem = all_w[0]
        s_aux = all_w[1] if has_aux else None
        sent_raw = all_w[sent_start:ch_start]
        ch_mat = all_w[ch_start:]
        sent_ctx, s_doc = jepa._apply_doc_layers(sent_raw)

        # 소켓 초점 가중치: 발문 공명 + AUX 모듈 체결 공명 + 예외 단서 절 미세 증폭 (0% Softmax!)
        stem_res = 0.55 * backend.complex_sonar_resonance(sent_raw, s_stem) + 0.45 * backend.complex_sonar_resonance(sent_ctx, s_stem)
        focus_w = (0.52 + 0.40 * np.clip(np.maximum(0.0, stem_res) ** 2, 0.0, 1.0)).astype(np.float32)
        if s_aux is not None:
            aux_res = backend.complex_sonar_resonance(sent_ctx, s_aux)
            focus_w = focus_w + np.float32(0.18) * np.clip(np.maximum(0.0, aux_res) ** 2, 0.0, 1.0)
        if exc_idxs:
            # Phase 10: 조건-정합 예외 절 가중치 (발문과 무관한 반대 조건분기 절을 무조건 증폭하지 않고,
            # 발문 공명이 양수인 예외 절에만 비례 증폭하여 조건분기 착시를 범용 해소!)
            exc_mask = np.zeros(len(sents), dtype=np.float32)
            exc_mask[exc_idxs] = 1.0
            stem_pos_gate = np.clip(np.maximum(np.float32(0.0), stem_res), np.float32(0.0), np.float32(1.0))
            focus_w = focus_w + np.float32(0.12) * exc_mask * (np.float32(0.25) + np.float32(0.75) * stem_pos_gate)

        # Stage 3: 선지 밸브 점화 & 무분기 180° ANC 결함 진단 (+ v9.0 2-홉 연역 체인 합성!)
        r_local = backend.complex_sonar_resonance_batch(sent_raw, ch_mat)  # (M, C)
        r_ctx = backend.complex_sonar_resonance_batch(sent_ctx, ch_mat)    # (M, C)
        r_doc = backend.complex_sonar_resonance(ch_mat, s_doc)             # (C,)
        if (getattr(jepa, "has_deductive_head", False) or getattr(jepa, "has_unitary_ops", False)) and sent_ctx.shape[0] >= 1:
            # Phase 7 (v10.0): 2-홉 논리 가교 전제쌍 라우터(순환 중복 억제!) + 단일 연역 2-홉 추론!
            if hasattr(jepa, "route_premise_pair") and sent_ctx.shape[0] >= 2:
                p1_idx, p2_idx, _, _ = jepa.route_premise_pair(sent_ctx, s_stem, exc_indices=exc_idxs, s_aux=s_aux)
                s_p1 = sent_ctx[p1_idx]
                s_p2 = s_aux if (s_aux is not None and p1_idx == p2_idx) else sent_ctx[p2_idx]
            else:
                sock_ord = np.argsort(-focus_w)
                s_p1 = sent_ctx[int(sock_ord[0])]
                s_p2 = s_aux if s_aux is not None else (sent_ctx[int(sock_ord[1])] if sent_ctx.shape[0] >= 2 else s_doc)
            s_chain = jepa.deduce_wave(s_p1, s_p2)
            s_q_ans = jepa.deduce_wave(s_chain, s_stem)
            r_ded = backend.complex_sonar_resonance(ch_mat, s_q_ans)  # (C,)
            r_mat = 0.42 * r_local + 0.30 * r_ctx + 0.08 * r_doc[None, :] + 0.20 * r_ded[None, :]
        else:
            r_mat = 0.50 * r_local + 0.40 * r_ctx + 0.10 * r_doc[None, :]
        weighted_r = r_mat * focus_w[:, None]

        raw_peaks = np.max(weighted_r, axis=0).astype(np.float32)
        raw_troughs = np.min(weighted_r, axis=0).astype(np.float32)
        best_sock_idxs = np.argmax(weighted_r, axis=0)
        worst_sock_idxs = np.argmin(weighted_r, axis=0)
        anc_pen = (raw_troughs < np.float32(-0.22)).astype(np.float32) * (np.float32(0.90) * raw_troughs)
        net_scores = (raw_peaks + anc_pen).astype(np.float32)
        adj_scores = (net_scores - np.float32(0.35) * np.mean(net_scores)).astype(np.float32)

        # Phase 10: 범용 최소쌍(Minimal-Pair) 조건분기 정밀 대조 (`0% Attention · 0% Softmax · 0%` 도메인 하드코딩!)
        # 상위 2개 선지가 표면 어절의 50% 이상을 공유하고 핵심 결과/값 토큰만 다를 때(코드·법률·의학·과학·독해 공통!),
        # 공유 전제와 가장 강하게 체결되는 본문 활성 조건 절(Active Clause)에서 차별 토큰의 파동 공명 및 원문 근거를 대조한다.
        pre_ord = np.argsort(adj_scores) if is_neg else np.argsort(-adj_scores)
        p0_i, p1_i = int(pre_ord[0]), int(pre_ord[1])
        c0_txt = str(alive[p0_i].get("text", ""))
        c1_txt = str(alive[p1_i].get("text", ""))

        def _mp_content_toks(s_in: str) -> List[str]:
            raw = re.findall(r"[가-힣]{2,}|[A-Za-z]{2,}|-?\d+(?:\.\d+)?", s_in.lower())
            cleaned: List[str] = []
            for t in raw:
                if re.fullmatch(r"-?\d+(?:\.\d+)?", t):
                    cleaned.append(t)
                else:
                    # 한국어 공통 조사·어미 꼬리 정규화 (범용 형태소 근사)
                    t_c = re.sub(r"(이므로|이면|이라면|에서|에게|으로|부터|까지|처럼|보다|이다|한다|된다|은|는|이|가|을|를|의|로|에)$", "", t)
                    cleaned.append(t_c if len(t_c) >= 2 else t)
            return cleaned

        t0_set = set(_mp_content_toks(c0_txt))
        t1_set = set(_mp_content_toks(c1_txt))
        shared_mp = t0_set & t1_set
        uniq0 = t0_set - t1_set
        uniq1 = t1_set - t0_set
        min_sz = min(len(t0_set), len(t1_set))
        if min_sz >= 2 and (len(shared_mp) / float(min_sz)) >= 0.50 and uniq0 and uniq1:
            # 1) 공유 전제 + 발문이 지목하는 본문 활성 조건분기 절(Active Branch Clause) 탐색
            sent_tok_sets = [set(_mp_content_toks(s)) for s in sents]
            shared_phrase = " ".join(sorted(shared_mp))
            diff_waves = jepa.encode_texts_batch([shared_phrase, " ".join(sorted(uniq0)), " ".join(sorted(uniq1))])
            s_sh_w, s_u0_w, s_u1_w = diff_waves[0], diff_waves[1], diff_waves[2]
            sh_wave_res = 0.60 * backend.complex_sonar_resonance(sent_raw, s_sh_w) + 0.40 * backend.complex_sonar_resonance(sent_ctx, s_sh_w)
            branch_sc = np.zeros(len(sents), dtype=np.float32)
            for si_b, st_set in enumerate(sent_tok_sets):
                ov_cnt = sum(
                    1 for tk in shared_mp
                    if tk in st_set or any((len(tk) >= 2 and (tk in st or st in tk)) for st in st_set if not re.fullmatch(r"-?\d+(?:\.\d+)?", st))
                )
                ov_ratio = float(ov_cnt) / float(max(1, len(shared_mp)))
                branch_sc[si_b] = np.float32(0.55 * ov_ratio + 0.30 * float(sh_wave_res[si_b]) + 0.15 * float(stem_res[si_b]))
            act_bi = int(np.argmax(branch_sc))
            act_tok_set = sent_tok_sets[act_bi]

            def _ground_ratio(u_set: set[str]) -> float:
                hits = 0
                for tk in u_set:
                    if re.fullmatch(r"-?\d+(?:\.\d+)?", tk):
                        if tk in act_tok_set:
                            hits += 1
                    elif tk in act_tok_set or any((len(tk) >= 2 and (tk in st or st in tk)) for st in act_tok_set if not re.fullmatch(r"-?\d+(?:\.\d+)?", st)):
                        hits += 1
                return float(hits) / float(max(1, len(u_set)))

            g0 = _ground_ratio(uniq0)
            g1 = _ground_ratio(uniq1)
            r_act_0 = float(r_mat[act_bi, p0_i])
            r_act_1 = float(r_mat[act_bi, p1_i])
            w0 = float(np.real(np.vdot(sent_raw[act_bi], s_u0_w)))
            w1 = float(np.real(np.vdot(sent_raw[act_bi], s_u1_w)))
            # 공유 전제가 지목한 활성 조건분기 절(`act_bi`) 기준 파동 공명 차 + 원문 근거 차로 반대 분기 편승 차단!
            delta_mp = np.float32(0.32 * (r_act_0 - r_act_1) + 0.22 * (g0 - g1) + 0.08 * (w0 - w1))
            net_scores[p0_i] += delta_mp
            net_scores[p1_i] -= delta_mp
            adj_scores[p0_i] += delta_mp
            adj_scores[p1_i] -= delta_mp
            if delta_mp > 0.02:
                best_sock_idxs[p0_i] = act_bi
            elif delta_mp < -0.02:
                best_sock_idxs[p1_i] = act_bi

        order = np.argsort(adj_scores) if is_neg else np.argsort(-adj_scores)
        top_i = int(order[0])
        sec_i = int(order[1])
        top_ch = alive[top_i]
        sec_ch = alive[sec_i]
        top_k = str(top_ch.get("key", ""))
        top_t = str(top_ch.get("text", ""))
        sec_k = str(sec_ch.get("key", ""))
        sec_t = str(sec_ch.get("text", ""))

        # 다단계 반사실 역전 대조(Top-2 구조 반사실의 공명 차이를 직접 계산하여 역할 치환 착시 제거!)
        cf_gap = 0.0
        cfs_top = generate_structural_counterfactuals(top_t)
        cf_top_txt = cfs_top.get("role_swap") or cfs_top.get("polarity_flip") or cfs_top.get("causal_reverse")
        if cf_top_txt and cf_top_txt != top_t:
            s_cf_top = jepa.encode_texts_batch([cf_top_txt])[0]
            r_cf = 0.50 * backend.complex_sonar_resonance(sent_raw, s_cf_top) + 0.50 * backend.complex_sonar_resonance(sent_ctx, s_cf_top)
            cf_pk = float(np.max(r_cf * focus_w))
            cf_gap = float(raw_peaks[top_i]) - cf_pk

        # 부정형이면 180° ANC 최심 골짜기 소켓, 긍정형이면 최강 보강 소켓을 연결!
        linked_idx = int(worst_sock_idxs[top_i] if is_neg else best_sock_idxs[top_i])
        margin = float(adj_scores[sec_i] - adj_scores[top_i]) if is_neg else float(adj_scores[top_i] - adj_scores[sec_i])
        top_net = float(net_scores[top_i])
        top_tr = float(raw_troughs[top_i])
        sec_net = float(net_scores[sec_i])

        # 사전계산 문단 파동 (`0.55*sent_raw + 0.45*sent_ctx`, `s_doc`) + 체결 근거 소켓 `linked_idx` 재사용으로 재인코딩 0회 소크라테스 6단계 감사!
        sent_blend = (np.float32(0.55) * sent_raw + np.float32(0.45) * sent_ctx).astype(np.complex64)
        s_nrm = np.sqrt(np.sum(np.abs(sent_blend) ** 2, axis=-1, keepdims=True) + np.float32(1e-8))
        sent_blend = (sent_blend / s_nrm).astype(np.complex64)
        soc = self.socratic.audit_candidate(
            question_text=stem_str,
            passage_text=p_raw,
            choices=alive,
            proposed_key=top_k,
            proposed_text=top_t,
            proposed_confidence=max(0.45, min(0.92, 0.58 + max(0.0, margin))),
            is_neg=is_neg,
            runner_up_key=sec_k,
            runner_up_text=sec_t,
            score_margin=margin,
            precomputed_passage=(sent_blend, s_doc),
            anchor_socket_idx=linked_idx,
        )

        # 정직 모드(force_pick=False) 정밀도 게이트 / 전면풀이(force_pick=True) Elenchus 반례 탈락 교체!
        if soc.final_choice_key:
            final_key = soc.final_choice_key
            final_ans = soc.final_answer_text or top_t
        elif force_pick and (not soc.elenchus_passed) and sec_k:
            final_key = sec_k
            final_ans = sec_t
        else:
            final_key = top_k
            final_ans = top_t
        if not force_pick:
            if soc.verdict == "HONEST_ABSTAIN":
                return None
            if is_neg:
                if margin < self.mech_neg_min_margin or (sec_net < 0.20 and top_tr > -0.25):
                    return None
            else:
                if top_net < self.mech_pos_min_top or margin < self.mech_pos_min_margin:
                    return None
                if cf_top_txt and (cf_gap < -0.10):
                    return None

        # Stage 4: 선택적 6프레임 연속 `128×128` 도트 시퀀스 생성 + F0 앵커 & Genie 회전자 정합 검증
        frames_128: List[np.ndarray] = []
        frame_labels: List[str] = []
        f5_f0_coh = 1.0
        genie_coh = 1.0
        braille_sm = ""
        if render_dot_frames:
            faulty_ks = [str(c.get("key", "")) for c in alive if str(c.get("key", "")) != str(final_key)]
            frames_128, frame_labels = build_6frame_dot_sequence(
                bp,
                linked_socket_idx=linked_idx,
                exception_indices=exc_idxs,
                faulty_keys=faulty_ks,
                verified_key=final_key,
            )
            # Phase 10: 명시적 학습 세션(`learn_genie_0bp=True`) & 소크라테스 검증 통과 시에만 Genie 5대 회전자 0-BP 실학습!
            # 블라인드 평가(`learn_genie_0bp=False`)에서는 회전자·기억 0% 변이(`D139_clean = True`)를 엄격히 유지!
            if learn_genie_0bp and len(frames_128) >= 2 and soc.verdict in ("CONFIRMED", "REVISED_TO_ALT"):
                w_rep = self.genie.watch_frame_sequence(
                    frames_128,
                    GENIE_ACTION_NAMES,
                    runtime=None,
                    demo_id=f"ROLLOUT_{self.total_rollouts}",
                    commit_0bp=False,
                )
                f5_f0_coh = float(w_rep.get("f5_f0_anchor_coherence", 0.0))
                genie_coh = float(w_rep.get("mean_rollout_coherence", 0.0))
            else:
                f5_f0_coh, genie_coh = self.genie.evaluate_rollout_coherence(frames_128)
            braille_sm = "\n".join(render_dot_canvas_to_braille_ascii(frames_128[-1], max_rows=14, max_cols=36).splitlines()[:10])

        self.total_confirmed += 1
        conf = min(0.93, 0.58 + min(0.18, max(0.0, top_net) * 0.30) + min(0.15, max(0.0, margin) * 0.85) + max(0.0, soc.confidence_delta))
        res = MechanicRolloutResult(
            choice_key=str(final_key),
            answer=str(final_ans),
            confidence=conf,
            margin=margin,
            top_score=top_net,
            cf_gap=cf_gap,
            socratic_verdict=soc.verdict,
            anchor_coherence_f5_f0=f5_f0_coh,
            genie_rollout_coherence=genie_coh,
            linked_socket_idx=linked_idx,
            linked_socket_preview=(sents[linked_idx][:72] if 0 <= linked_idx < len(sents) else ""),
            exception_clause_hits=len(exc_idxs),
            method_tag="MECHANIC_DOT_ROLLOUT_NEG" if is_neg else "MECHANIC_DOT_ROLLOUT_POS",
            detail=(
                f"4층 도트 정비 롤아웃(선지 {final_key}, 소켓#{linked_idx+1}, net={top_net:+.2f}, "
                f"margin={margin:.2f}, cf_gap={cf_gap:+.2f}, Socratic={soc.verdict})"
            ),
            frames_128=frames_128,
            frame_labels=frame_labels,
            braille_summary=braille_sm,
        )
        self.last_rollout = res
        return res


# ----------------------------------------------------------------------
# 기존 Phase 4 정비 시뮬레이션 게임 아레나 (`DocumentMechanicArena` — Genie 연동 확장)
# ----------------------------------------------------------------------


class DocumentMechanicArena:
    """정비 시뮬레이션 방식 4단계 분해·검수·진단·재조립 학습 아레나 (`0%` 봉인 시험 유출!)."""

    def __init__(self, runtime: Any) -> None:
        self.runtime = runtime
        jepa = getattr(getattr(runtime, "q9_branch", None), "signal_wave_jepa", None)
        self.socratic = SocraticSelfInquiryEngine(wave_jepa=jepa)
        self.genie = getattr(getattr(runtime, "q9_branch", None), "mechanic_thinker", None)
        self.genie_learner: GenieLatentActionWaveLearner = (
            self.genie.genie if (self.genie is not None and hasattr(self.genie, "genie")) else GenieLatentActionWaveLearner(wave_jepa=jepa)
        )

    def _sync_jepa(self) -> Any:
        jepa = getattr(getattr(self.runtime, "q9_branch", None), "signal_wave_jepa", None)
        self.socratic.attach_wave_jepa(jepa)
        self.genie_learner.attach_wave_jepa(jepa)
        return jepa

    def run_single_blueprint(
        self,
        *,
        doc_id: str,
        raw_text: str,
        choices: Sequence[Dict[str, Any]],
        gold_key: Optional[str] = None,
        domain: str = "PRACTICE_EXAM",
        commit_0bp: bool = False,
        learn_genie_rotors: bool = True,
    ) -> Dict[str, Any]:
        """단일 문서/문제 적층 도면에 대해 4단계 정비 시뮬레이션 + 6프레임 Genie 잠재행동 추출을 수행한다."""
        jepa = self._sync_jepa()
        bp = _parse_document_into_parts(doc_id, raw_text, choices, domain=domain)
        unbolted: set[str] = set()
        dependency_violations = 0

        for p in bp.parts:
            missing_deps = [d for d in p.requires_unbolted if d not in unbolted]
            if missing_deps:
                dependency_violations += 1
                continue
            p.status = "UNBOLTED"
            unbolted.add(p.part_id)

        dot_grid_wave_norm = 0.0
        if jepa is not None:
            w_grid, _ = jepa.encode_grid_2d(bp.dot_canvas_128.astype(np.float32))
            dot_grid_wave_norm = float(np.linalg.norm(w_grid))

        chassis = next((p for p in bp.parts if p.part_id == "CHASSIS_PASSAGE"), None)
        aux = next((p for p in bp.parts if p.part_id == "AUX_REF_TABLE"), None)
        actuator = next((p for p in bp.parts if p.part_id == "ACTUATOR_STEM"), None)
        valves = [p for p in bp.parts if p.part_id.startswith("VALVE_CHOICE_")]
        passage_sents = chassis.subparts if chassis else [raw_text[:160]]
        exc_idxs = [i for i, s in enumerate(passage_sents) if any(m in s.lower() for m in _EXCEPTION_CLAUSE_MARKERS)]

        sent_ctx = None
        s_doc = None
        backend = get_compute_backend()
        if jepa is not None and passage_sents:
            _, sent_ctx, s_doc = jepa.encode_passage_doc(passage_sents[:24])
            if aux is not None and aux.content_text:
                s_aux, _ = jepa.encode_text(aux.content_text[:240])
                r_aux = backend.complex_sonar_resonance(sent_ctx, s_aux)
                aux.linked_socket_idx = int(np.argmax(r_aux))
                aux.diagnostic_score = float(np.max(r_aux))
                aux.status = "INSPECTED"

        valve_scores: List[Tuple[float, DocumentPartSpec]] = []
        if jepa is not None and sent_ctx is not None and s_doc is not None and valves:
            v_mat = jepa.encode_texts_batch([v.content_text or "empty" for v in valves])
            r_mat = backend.complex_sonar_resonance_batch(sent_ctx, v_mat)  # (M, V)
            r_doc_v = backend.complex_sonar_resonance(v_mat, s_doc)         # (V,)
            for vi, v in enumerate(valves):
                rv = r_mat[:, vi]
                best_idx = int(np.argmax(rv))
                pk = float(np.max(rv))
                tr = float(np.min(rv))
                anc_pen = 0.80 * tr if tr < -0.22 else 0.0
                v.linked_socket_idx = best_idx
                v.diagnostic_score = 0.70 * pk + 0.30 * float(r_doc_v[vi]) + anc_pen
                valve_scores.append((v.diagnostic_score, v))
        else:
            p_toks = set(re.findall(r"[가-힣]{2,}|[A-Za-z]{3,}", (chassis.content_text if chassis else raw_text).lower()))
            for v in valves:
                v_toks = set(re.findall(r"[가-힣]{2,}|[A-Za-z]{3,}", v.content_text.lower()))
                v.diagnostic_score = float(len(v_toks & p_toks)) / max(1.0, float(len(v_toks)))
                valve_scores.append((v.diagnostic_score, v))

        if bp.is_neg_actuator:
            valve_scores.sort(key=lambda x: x[0])
        else:
            valve_scores.sort(key=lambda x: x[0], reverse=True)

        top_v = valve_scores[0][1] if valve_scores else None
        alt_v = valve_scores[1][1] if len(valve_scores) >= 2 else None
        margin = abs(valve_scores[0][0] - valve_scores[1][0]) if len(valve_scores) >= 2 else 0.25

        top_key = top_v.part_id.replace("VALVE_CHOICE_", "") if top_v else None
        alt_key = alt_v.part_id.replace("VALVE_CHOICE_", "") if alt_v else None
        soc = self.socratic.audit_candidate(
            question_text=actuator.content_text if actuator else raw_text[-160:],
            passage_text=chassis.content_text if chassis else raw_text,
            choices=choices,
            proposed_key=top_key,
            proposed_text=top_v.content_text if top_v else None,
            proposed_confidence=max(0.35, min(0.92, 0.55 + margin)),
            is_neg=bp.is_neg_actuator,
            runner_up_key=alt_key,
            runner_up_text=alt_v.content_text if alt_v else None,
            score_margin=margin,
            precomputed_passage=((sent_ctx, s_doc) if (sent_ctx is not None and s_doc is not None) else None),
        )

        final_key = soc.final_choice_key or top_key
        for _, v in valve_scores:
            vk = v.part_id.replace("VALVE_CHOICE_", "")
            v.status = "VERIFIED" if vk == final_key else "FAULTY"

        correct: Optional[bool] = None
        if gold_key is not None:
            correct = bool(final_key and str(final_key).strip().upper() == str(gold_key).strip().upper())

        test_drive_ok = (dependency_violations == 0) and (soc.verdict in ("CONFIRMED", "REVISED_TO_ALT")) and (correct is not False)

        genie_coh = 0.0
        if learn_genie_rotors and jepa is not None and test_drive_ok:
            faulty_ks = [v.part_id.replace("VALVE_CHOICE_", "") for v in valves if v.part_id.replace("VALVE_CHOICE_", "") != str(final_key)]
            fr6, _ = build_6frame_dot_sequence(
                bp,
                linked_socket_idx=(top_v.linked_socket_idx if top_v else 0),
                exception_indices=exc_idxs,
                faulty_keys=faulty_ks,
                verified_key=final_key,
            )
            w_rep = self.genie_learner.watch_frame_sequence(fr6, runtime=None, demo_id=doc_id, commit_0bp=False)
            genie_coh = float(w_rep.get("mean_rollout_coherence", 0.0))

        committed = False
        if commit_0bp and test_drive_ok and hasattr(self.runtime, "observe") and top_v is not None and chassis is not None:
            ev_sent = passage_sents[max(0, min(len(passage_sents) - 1, top_v.linked_socket_idx))]
            q_res = self.runtime.observe(
                op="fact",
                scope="현실",
                ent_a=f"정비원리::{doc_id[:20]}",
                ent_b_or_loc=f"{ev_sent[:60]} -> {top_v.content_text[:48]}",
                relation="structural_assembly",
                trust_level="verified",
                provenance="DOCUMENT_MECHANIC_SIM_V1",
            )
            committed = bool(
                q_res.get("admitted")
                or (not q_res.get("quarantined", True))
                or str(q_res.get("action", "")).startswith("COMMITTED")
                or q_res.get("status") in ("ADMITTED", "OBSERVED", "COMMITTED")
            )

        return {
            "doc_id": doc_id,
            "domain": domain,
            "parts_total": len(bp.parts),
            "parts_unbolted": len(unbolted),
            "dependency_violations": dependency_violations,
            "dot_grid_128_wave_norm": round(dot_grid_wave_norm, 4),
            "braille_preview_lines": len(bp.braille_ascii.splitlines()),
            "is_neg_actuator": bp.is_neg_actuator,
            "socratic_verdict": soc.verdict,
            "genie_rollout_coherence": round(genie_coh, 4),
            "selected_key": final_key,
            "gold_key": gold_key,
            "correct": correct,
            "test_drive_ok": test_drive_ok,
            "committed_0bp": committed,
            "braille_ascii_sample": "\n".join(bp.braille_ascii.splitlines()[:8]),
        }

    def run_practice_repair_campaign(
        self,
        practice_items: Sequence[Dict[str, Any]],
        *,
        split_name: str = "practice_only",
        max_items: int = 40,
        commit_0bp: bool = True,
    ) -> Dict[str, Any]:
        """오직 Practice(봉인 0%!) 미해결·오답 문항을 대상으로 정비 시뮬레이션 캠페인을 주행한다."""
        if "sealed" in str(split_name).lower() or "blind" in str(split_name).lower():
            raise ValueError("SECURITY GUARD: Sealed/Blind 문항은 DocumentMechanicArena에 절대 투입할 수 없습니다!")

        t0 = time.perf_counter()
        ev_before = len(self.runtime.agent.event_log)
        results: List[Dict[str, Any]] = []
        n_ok = n_td = n_com = 0
        for idx, it in enumerate(list(practice_items)[: int(max_items)]):
            ch = it.get("choices") or []
            gold = str(it.get("answer_key") or it.get("gold_key") or it.get("gold") or "").strip().upper()
            q = str(it.get("question") or "")
            if not ch or len(q) < 40:
                continue
            r = self.run_single_blueprint(
                doc_id=f"PRAC_{idx+1}_{str(it.get('subject') or 'doc')[:12]}",
                raw_text=q,
                choices=ch,
                gold_key=gold or None,
                domain="PRACTICE_EXAM",
                commit_0bp=commit_0bp,
            )
            results.append(r)
            if r["correct"]:
                n_ok += 1
            if r["test_drive_ok"]:
                n_td += 1
            if r["committed_0bp"]:
                n_com += 1

        ev_after = len(self.runtime.agent.event_log)
        return {
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "blueprints_repaired": len(results),
            "dependency_violations_total": sum(r["dependency_violations"] for r in results),
            "correct_count": n_ok,
            "correct_rate": round(n_ok / max(1, len(results)), 4),
            "test_drive_pass": n_td,
            "committed_0bp": n_com,
            "events_added": ev_after - ev_before,
            "genie_summary": self.genie_learner.summary(),
            "sample_braille_blueprint": results[0]["braille_ascii_sample"] if results else "",
        }
