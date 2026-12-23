r"""Step 22-B: **다미 전용 이중 학습 컴파일러 (`DamiDualPassCompiler`)** —
텍스트 `2-Pass` 체화 변환(적층 도트 정비 시뮬레이션 동주제 최소대립쌍 부품 변조 + `1→2→4→5` 단계별 해금 게임 커리큘럼 + 인과 순서 재조립) 및
동영상·시청각·물리 시공간 파동 `1-Pass` 직결 그라운딩(`Visual 2D` + `Audio 1D` + `Concept Text` 3중 위상 동기화).

핵심 과학적 원칙 (`0% Attention · 0% Softmax · 0% 외부 LLM/증류 · 0% eval()/sympy · 0% 봉인 시험 유출 · D139_clean`):
  1. **텍스트 데이터 → `2-Pass` 이중 체화 학습**:
     - Pass 1 (이미 `v14.4`에서 완료): 대규모 오픈 텍스트(`KLUE/KorQuAD/KoBEST/RACE/SciQ/MNLI/410k 대백과`)를 정적 파동 사전으로 흡수.
     - Pass 2 (본 컴파일러): **동일한 오픈 텍스트**로부터 타 문서 랜덤 오답이 아니라
       **동일 지문·동일 어휘(85~95% 중복)에서 핵심 구조 부품 1개만 외과적으로 비튼 '동주제 최소대립쌍 불량 부품'**을 컴파일하고:
       (a) `World 1 (1→2지선다)`: 짧은 지문 + 1개 핵심 부품 대조 (`0°` vs `180° ANC`, 직교성 `off_diag ≤ 0.165` 복원)
       (b) `World 2 (2→3지선다)`: 동주제 다중 부품 변조 + 문장 순서 뒤섞기(`ORDER_SHUFFLE`) 인과 시간축 게임
       (c) `World 3 (4→5지선다)`: 풀 정비 시뮬레이션(`128×128` 6프레임 적층 도트 2D 파동 정렬 + 핵심 근거 부품 제거 반사실 회로 파손 진단)
  2. **동영상·시청각·센서 데이터 → `1-Pass` 직결 파동 그라운딩**:
     - `NaturalCuriosityFieldEngine` 5대 호기심 영역(`[SCIENCE, ENGINEERING, LITERATURE, PLAY, ART]`) 필터링 하에
       시각 2D 프레임(`64×64`), 음향 1D 파형(`256`샘플), 동기화된 한·영 개념 서술을 `UniversalSignalWaveProjector`의
       `project_grid_2d` · `project_signal_1d` · `project_text`로 단일 `Prism-Field` 9옥타브 파동장에 3중 위상 잠금!
     - 폭력·유해·트롤 자극은 `NaturalCuriosityFieldEngine`에서 자동 기각(`0%` 학습).
  3. **향후 `v14.6` 자율 메타-학습(`Self-Compiling Study Engine`) 시범 데이터 호환**:
     - 모든 변환 결과에 사용된 `study_operator` (`MASK_AND_UNLOCK`, `PART_DISASSEMBLE`, `COUNTERFACTUAL_REMOVE`, `ORDER_SHUFFLE`, `SPATIAL_SKETCH`, `AV_1PASS_DIRECT`)를 명시적으로 태깅해 1단계 Scaffolding 기록으로 즉시 재사용 가능하다.
"""

from __future__ import annotations

import hashlib
import math
import random
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from ..agent.natural_curiosity_engine import NaturalCuriosityFieldEngine
from ..encoder.signal_wave_jepa import generate_structural_counterfactuals
from .document_mechanic_arena import (
    DocumentPartSpec,
    MechanicBlueprint,
    build_6frame_dot_sequence,
    render_dot_canvas_to_braille_ascii,
)

# ----------------------------------------------------------------------
# 1. 동주제 최소대립쌍 부품 변조 규칙 (한·영 보편 언어 구조, 시험 과적합 0%)
# ----------------------------------------------------------------------

_KO_DIRECTION_SWAPS: Tuple[Tuple[str, str], ...] = (
    ("증가한다", "감소한다"),
    ("증가시키", "감소시키"),
    ("증가하", "감소하"),
    ("증가", "감소"),
    ("상승한다", "하락한다"),
    ("상승하", "하락하"),
    ("상승", "하락"),
    ("확대된다", "축소된다"),
    ("확대하", "축소하"),
    ("확대", "축소"),
    ("촉진한다", "억제한다"),
    ("촉진하", "억제하"),
    ("강화한다", "약화한다"),
    ("강화하", "약화하"),
    ("높아진다", "낮아진다"),
    ("높다", "낮다"),
    ("많아진다", "적어진다"),
    ("크다", "작다"),
    ("빠르다", "느리다"),
    ("이전", "이후"),
    ("원인", "결과"),
    ("가열", "냉각"),
    ("팽창", "수축"),
    ("흡수", "방출"),
    ("집중", "분산"),
    ("개방", "폐쇄"),
    ("유리하", "불리하"),
    ("긍정적", "부정적"),
    ("직접적", "간접적"),
    ("필수적", "선택적"),
    ("모든 ", "일부 "),
    ("항상 ", "가끔 "),
    ("반드시 ", "결코 "),
    ("포함한다", "제외한다"),
    ("유지된다", "사라진다"),
    ("일치한다", "상반된다"),
    ("가능하다", "불가능하다"),
)

_EN_DIRECTION_SWAPS: Tuple[Tuple[str, str], ...] = (
    ("increases", "decreases"),
    ("increase", "decrease"),
    ("increased", "decreased"),
    ("increasing", "decreasing"),
    ("higher", "lower"),
    ("greater", "smaller"),
    ("faster", "slower"),
    ("larger", "smaller"),
    ("more ", "less "),
    ("before ", "after "),
    ("cause", "effect"),
    ("causes", "prevents"),
    ("promotes", "inhibits"),
    ("absorbs", "releases"),
    ("expands", "contracts"),
    ("heating", "cooling"),
    ("positive", "negative"),
    ("direct", "indirect"),
    ("always ", "never "),
    ("all ", "none of the "),
    ("only ", "never "),
    ("includes", "excludes"),
    ("possible", "impossible"),
    ("true", "false"),
    ("supports", "contradicts"),
    ("strengthens", "weakens"),
)

_KO_NEG_FLIPS: Tuple[Tuple[str, str], ...] = (
    ("하지 않는다", "한다"),
    ("지 않는다", "는다"),
    ("아니다", "이다"),
    ("없다", "있다"),
    ("않는다", "는다"),
    ("않았다", "았다"),
    ("못한다", "한다"),
    ("불가능하다", "가능하다"),
    ("이다.", "이 아니다."),
    ("한다.", "하지 않는다."),
    ("된다.", "되지 않는다."),
    ("있다.", "없다."),
    ("였다.", "가 아니었다."),
    ("했다.", "하지 않았다."),
)

_EN_NEG_FLIPS: Tuple[Tuple[str, str], ...] = (
    (" is not ", " is "),
    (" are not ", " are "),
    (" was not ", " was "),
    (" were not ", " were "),
    (" does not ", " does "),
    (" do not ", " do "),
    (" did not ", " did "),
    (" cannot ", " can "),
    (" will not ", " will "),
    (" is ", " is not "),
    (" are ", " are not "),
    (" was ", " was not "),
    (" were ", " were not "),
    (" can ", " cannot "),
    (" will ", " will not "),
    (" has ", " does not have "),
    (" have ", " do not have "),
)

_NUM_RE = re.compile(r"(?<![A-Za-z0-9_])(\d+(?:\.\d+)?)(%|℃|°C|배|년|세기|개|명|m|km|kg|g|Hz|V|A|W|J|mol)?")
_KO_SUBJ_RE = re.compile(r"^(.{2,26}?)(은|는|이|가)\s+(.{6,})$")
_EN_SUBJ_RE = re.compile(r"^([A-Z][A-Za-z0-9\- ]{2,28}?)\s+(is|are|was|were|has|have|can|causes?|produces?|creates?|forms?|uses?|contains?)\s+(.{6,})$")


def _norm_fp(text: str) -> str:
    s = re.sub(r"\s+", " ", str(text or "").strip().lower())
    return hashlib.sha256(s[:160].encode("utf-8")).hexdigest()[:16]


def _mutate_number_part(text: str, rng: random.Random) -> Optional[str]:
    """문장 속 핵심 수치 부품 1개만 정밀 변조해 동주제 미세입자 함정(`210 vs 330`)을 생성한다."""
    matches = list(_NUM_RE.finditer(text))
    if not matches:
        return None
    m = rng.choice(matches)
    raw_num = m.group(1)
    unit = m.group(2) or ""
    try:
        if "." in raw_num:
            val = float(raw_num)
            new_val = round(val * rng.choice((0.5, 1.5, 2.0)) + 0.5, 2)
            new_s = f"{new_val}"
        else:
            iv = int(raw_num)
            if 1000 <= iv <= 2100 and (unit == "년" or unit == ""):
                delta = rng.choice((-20, -10, +10, +25))
                new_s = str(max(1, iv + delta))
            elif iv <= 10:
                delta = rng.choice((1, 2, 3))
                new_s = str(iv + delta)
            else:
                factor = rng.choice((0.5, 1.5, 2.0))
                nv = max(1, int(round(iv * factor)))
                if nv == iv:
                    nv = iv + 1
                new_s = str(nv)
        if new_s == raw_num:
            return None
        return text[: m.start(1)] + new_s + text[m.end(1) :]
    except Exception:
        return None


def _mutate_direction_or_quantifier(text: str, rng: random.Random) -> Optional[str]:
    """방향·인과·한정어 부품 1개를 반전한다 (`증가↔감소`, `이전↔이후`, `increases↔decreases` 등)."""
    cands: List[str] = []
    pairs = list(_KO_DIRECTION_SWAPS) + list(_EN_DIRECTION_SWAPS)
    rng.shuffle(pairs)
    low = text.lower()
    for a, b in pairs:
        if a in text:
            cands.append(text.replace(a, b, 1))
        elif b in text:
            cands.append(text.replace(b, a, 1))
        elif a.isascii() and a in low:
            idx = low.find(a)
            cands.append(text[:idx] + b + text[idx + len(a) :])
        elif b.isascii() and b in low:
            idx = low.find(b)
            cands.append(text[:idx] + a + text[idx + len(b) :])
        if len(cands) >= 3:
            break
    return cands[0] if cands else None


def _mutate_polarity(text: str) -> Optional[str]:
    """긍정↔부정 극성 부품 1개를 반전한다 (`180° ANC` 표적)."""
    s = str(text or "").strip()
    if not s:
        return None
    for a, b in _KO_NEG_FLIPS:
        if a in s:
            return s.replace(a, b, 1)
    for a, b in _EN_NEG_FLIPS:
        if a in s:
            return s.replace(a, b, 1)
    # 한국어/영어 일반 문장 안전 폴백 극성 반전
    has_ko = any("\uAC00" <= ch <= "\uD7A3" for ch in s)
    if has_ko:
        if s.endswith("다"):
            return s + "는 것은 사실이 아니다."
        return f"{s}은(는) 사실이 아니다."
    return f"It is false that {s[0].lower() + s[1:]}" if len(s) > 2 else None


def _cross_bind_same_passage_entities(
    target_sent: str,
    other_sents: Sequence[str],
    rng: random.Random,
) -> Optional[str]:
    """동일 지문 내 두 문장의 주어(개체)와 술어(속성)를 교차 오결합해 100% 지문 내 어휘 하드 오답을 생성한다!

    - 모든 단어가 동일 지문에 존재하므로 단순 키워드·주제 공명(Topic Matching)으로는 절대 풀 수 없다!
    """
    m_t_ko = _KO_SUBJ_RE.match(target_sent.strip())
    if m_t_ko:
        t_subj, t_part, t_pred = m_t_ko.group(1).strip(), m_t_ko.group(2), m_t_ko.group(3).strip()
        others = list(other_sents)
        rng.shuffle(others)
        for os_t in others:
            m_o = _KO_SUBJ_RE.match(os_t.strip())
            if m_o:
                o_subj, o_part, o_pred = m_o.group(1).strip(), m_o.group(2), m_o.group(3).strip()
                if o_subj != t_subj and len(o_subj) >= 2 and o_pred != t_pred:
                    return f"{o_subj}{o_part} {t_pred}" if rng.random() < 0.5 else f"{t_subj}{t_part} {o_pred}"

    m_t_en = _EN_SUBJ_RE.match(target_sent.strip())
    if m_t_en:
        t_subj, t_v, t_pred = m_t_en.group(1).strip(), m_t_en.group(2), m_t_en.group(3).strip()
        others = list(other_sents)
        rng.shuffle(others)
        for os_t in others:
            m_o = _EN_SUBJ_RE.match(os_t.strip())
            if m_o:
                o_subj, o_v, o_pred = m_o.group(1).strip(), m_o.group(2), m_o.group(3).strip()
                if o_subj.lower() != t_subj.lower() and o_pred.lower() != t_pred.lower():
                    return f"{o_subj} {t_v} {t_pred}" if rng.random() < 0.5 else f"{t_subj} {o_v} {o_pred}"
    return None


@dataclass
class CompiledMechanicItem:
    """텍스트 1건 → 다미 전용 `2-Pass` 정비 시뮬레이션 & 단계 해금 게임 변환 산출물."""

    study_operator: str           # "PART_DISASSEMBLE" | "MASK_AND_UNLOCK" | "COUNTERFACTUAL_REMOVE" | "ORDER_SHUFFLE"
    world_stage: int              # 1 (1->2지선다), 2 (2->3지선다+순서), 3 (4->5지선다+도트정비+반사실제거)
    sents: List[str]
    stem: str
    pos: str
    hard_negs: List[str]          # 동주제 최소대립쌍 부품 변조 하드 오답!
    fault_tags: List[str]         # 각 오답의 부품 변조 유형 ("ROLE_SWAP", "DIR_FLIP", "NUM_FAULT", "ENTITY_MISBIND", "POLARITY_FLIP")
    key_evidence_idx: int         # 정해 근거 소켓 문장 인덱스
    ablated_sents: List[str]      # 핵심 근거 소켓 1개 제거한 반사실 지문 (`PART_REMOVAL_COUNTERFACTUAL`)
    shuffled_sents: List[str]     # 시간·인과 순서를 뒤섞은 지문 (`ORDER_SHUFFLE`)
    dot_frames_64: Optional[List[np.ndarray]] = None  # 64x64 압축 적층 도트 시퀀스 (F0, F3, F4, F5)


class SameTopicMinimalPairMechanicCompiler:
    """임의의 합법 오픈 한·영 텍스트/MCQ를 다미 전용 동주제 최소대립쌍 정비 시뮬레이션 아이템으로 컴파일한다.

    - `v14.4`의 병목이었던 '타 문서 랜덤 오답' 의존을 끊고, 모든 보기가 **같은 지문 어휘를 85~95% 공유하면서
      단 하나의 구조 부품만 파손된 하드 대조쌍**을 자동 생성한다 (`0%` 봉인 유출).
    """

    def __init__(self, sealed_fps: Optional[Set[str]] = None, seed: int = 202625) -> None:
        self.sealed_fps: Set[str] = set(sealed_fps or ())
        self.rng = random.Random(seed)
        self.stats: Dict[str, int] = {
            "compiled_total": 0,
            "blocked_firewall": 0,
            "fault_role_swap": 0,
            "fault_dir_flip": 0,
            "fault_num_fault": 0,
            "fault_entity_misbind": 0,
            "fault_polarity_flip": 0,
            "dot_blueprints_built": 0,
        }

    def _is_safe(self, text: str) -> bool:
        if not text or len(text.strip()) < 6:
            return False
        if self.sealed_fps and _norm_fp(text) in self.sealed_fps:
            self.stats["blocked_firewall"] += 1
            return False
        return True

    def generate_same_topic_faults(
        self,
        true_stmt: str,
        passage_sents: Sequence[str],
        *,
        max_faults: int = 4,
    ) -> Tuple[List[str], List[str]]:
        """참 진술 1개와 지문으로부터 최대 `max_faults`개의 동주제 최소대립쌍 불량 부품(하드 오답)을 생성한다."""
        faults: List[str] = []
        tags: List[str] = []
        seen = {true_stmt.strip().lower()}

        def _add(cand: Optional[str], tag: str) -> None:
            if not cand:
                return
            c = str(cand).strip()[:220]
            cl = c.lower()
            if len(c) < 6 or cl in seen or not self._is_safe(c):
                return
            seen.add(cl)
            faults.append(c)
            tags.append(tag)
            stat_k = f"fault_{tag.lower()}"
            if stat_k in self.stats:
                self.stats[stat_k] += 1

        # 1) 구조 역할 치환 / 인과 역전 (주어↔목적어)
        cf = generate_structural_counterfactuals(true_stmt)
        _add(cf.get("role_swap"), "ROLE_SWAP")

        # 2) 방향·인과·한정어 부품 변조
        _add(_mutate_direction_or_quantifier(true_stmt, self.rng), "DIR_FLIP")

        # 3) 수치·연도·비율 미세입자 변조
        _add(_mutate_number_part(true_stmt, self.rng), "NUM_FAULT")

        # 4) 동일 지문 내 타 문장 개체↔술어 교차 오결합 (100% 동주제 어휘!)
        other_s = [s for s in passage_sents if s.strip().lower() != true_stmt.strip().lower()]
        _add(_cross_bind_same_passage_entities(true_stmt, other_s, self.rng), "ENTITY_MISBIND")

        # 5) 180° ANC 극성 반전 부품
        if len(faults) < max_faults:
            _add(_mutate_polarity(true_stmt), "POLARITY_FLIP")

        # 6) 추가 지문 내 오결합 / 방향 변조 보충
        if len(faults) < max_faults and other_s:
            cand_other = self.rng.choice(other_s)
            mut_o = _mutate_polarity(cand_other) or _mutate_direction_or_quantifier(cand_other, self.rng)
            _add(mut_o, "POLARITY_FLIP")

        return faults[:max_faults], tags[:max_faults]

    def build_dot_mechanic_frames_64(
        self,
        sents: Sequence[str],
        stem: str,
        pos: str,
        negs: Sequence[str],
        key_idx: int,
    ) -> List[np.ndarray]:
        """`document_mechanic_arena.build_6frame_dot_sequence`로 128×128 도트 시퀀스를 만든 뒤
        고속 `64×64` 4핵심 프레임 `[F0 원도면, F2 본문분해, F4 ANC불량제거, F5 F0앵커재조립]`을 반환한다."""
        all_ch = [pos] + list(negs[:3])
        parts: List[DocumentPartSpec] = [
            DocumentPartSpec(
                part_id="ACTUATOR_STEM",
                role_ko="발문 구동기",
                bbox_128=(4, 4, 123, 22),
                requires_unbolted=[],
                content_text=stem[:160],
            ),
            DocumentPartSpec(
                part_id="CHASSIS_PASSAGE",
                role_ko="본문 차대",
                bbox_128=(4, 26, 123, 78),
                requires_unbolted=["ACTUATOR_STEM"],
                content_text=" ".join(sents[:6])[:320],
                subparts=list(sents[:6]),
            ),
        ]
        for ci, ch_txt in enumerate(all_ch):
            x0 = 4 + ci * 30
            parts.append(
                DocumentPartSpec(
                    part_id=f"VALVE_CHOICE_{ci + 1}",
                    role_ko=f"선택지 밸브 {ci + 1}",
                    bbox_128=(x0, 84, min(123, x0 + 27), 122),
                    requires_unbolted=["CHASSIS_PASSAGE"],
                    content_text=ch_txt[:120],
                )
            )
        canvas = np.zeros((128, 128), dtype=np.uint8)
        # 경량 도트 프레임 뼈대 투영 (각 부품 텍스트 밀도를 도트 패턴으로 각인)
        for p in parts:
            x0, y0, x1, y1 = p.bbox_128
            canvas[y0, x0 : x1 + 1] = 1
            canvas[y1, x0 : x1 + 1] = 1
            canvas[y0 : y1 + 1, x0] = 1
            canvas[y0 : y1 + 1, x1] = 1
            # 텍스트 바이트 기반 결정론적 내부 도트 밀도
            hb = hashlib.md5(p.content_text.encode("utf-8", errors="ignore")).digest()
            for k_b, bv in enumerate(hb):
                ry = y0 + 2 + (k_b % max(1, (y1 - y0 - 3)))
                rx = x0 + 2 + ((bv * 7 + k_b * 3) % max(1, (x1 - x0 - 3)))
                canvas[ry, rx] = 1
        bp = MechanicBlueprint(
            doc_id="dualpass",
            domain="DUALPASS_MECHANIC",
            dot_canvas_128=canvas,
            braille_ascii=render_dot_canvas_to_braille_ascii(canvas, max_rows=8, max_cols=16),
            parts=parts,
            is_neg_actuator=False,
        )
        frames_128, _ = build_6frame_dot_sequence(
            bp,
            linked_socket_idx=max(0, min(len(sents) - 1, key_idx)),
            faulty_keys=[str(i + 2) for i in range(len(negs[:3]))],
            verified_key="1",
        )
        # 128x128 -> 64x64 2x2 max-pool 다운샘플 (연산량 4배 절감 + 윤곽선 보존!)
        picked = [frames_128[0], frames_128[2], frames_128[4], frames_128[5]]
        out_64 = [
            f.reshape(64, 2, 64, 2).max(axis=(1, 3)).astype(np.float32)
            for f in picked
        ]
        self.stats["dot_blueprints_built"] += 1
        return out_64

    def compile_from_rc_item(
        self,
        rc_item: Dict[str, Any],
        *,
        world_stage: int = 3,
        include_dot_frames: bool = False,
    ) -> Optional[CompiledMechanicItem]:
        """기존 정적 오픈 RC/위키 문항 1건을 다미 전용 `2-Pass` 동주제 최소대립쌍 정비 아이템으로 변환한다."""
        sents = [str(s).strip()[:220] for s in (rc_item.get("sents") or []) if len(str(s).strip()) >= 8][:10]
        if len(sents) < 2:
            return None
        if not all(self._is_safe(s) for s in sents[:3]):
            return None

        stem = str(rc_item.get("stem") or sents[-1]).strip()[:220]
        raw_pos = str(rc_item.get("pos") or "").strip()[:220]
        orig_negs = [str(n).strip()[:220] for n in (rc_item.get("negs") or []) if len(str(n).strip()) >= 4]

        # 참 진술 선정: raw_pos가 완전 문장이면 사용, 짧은 단답이면 가장 관련 높은 지문 문장을 참 진술 부품으로 추출
        key_idx = len(sents) - 1
        if len(raw_pos) >= 24 and " → " not in raw_pos:
            pos_stmt = raw_pos
            # 지문에서 raw_pos와 단어 겹침이 가장 큰 문장을 핵심 근거 소켓으로 특정
            p_toks = set(re.findall(r"[가-힣A-Za-z0-9]{2,}", pos_stmt.lower()))
            best_ov = -1
            for si, st_txt in enumerate(sents):
                ov = len(p_toks & set(re.findall(r"[가-힣A-Za-z0-9]{2,}", st_txt.lower())))
                if ov > best_ov:
                    best_ov = ov
                    key_idx = si
        else:
            # 단답형 QA(KorQuAD/KLUE-MRC)인 경우 정답 단어가 들어있는 실제 지문 문장을 핵심 부품으로 추출!
            ans_core = raw_pos.split("→")[-1].strip() if "→" in raw_pos else raw_pos
            found_idx = -1
            for si, st_txt in enumerate(sents):
                if ans_core and ans_core in st_txt:
                    found_idx = si
                    break
            key_idx = found_idx if found_idx >= 0 else (len(sents) - 1)
            pos_stmt = sents[key_idx]

        if not self._is_safe(pos_stmt):
            return None

        # 동주제 최소대립쌍 불량 부품 생성!
        max_f = 1 if world_stage == 1 else (2 if world_stage == 2 else 4)
        hard_negs, fault_tags = self.generate_same_topic_faults(pos_stmt, sents, max_faults=max_f)
        if not hard_negs:
            return None

        # World 3에서는 원천 오답 1개도 혼합해 최대 4개 오답(5지선다) 구성
        if world_stage >= 3 and len(hard_negs) < 4:
            for on in orig_negs:
                if on.lower() != pos_stmt.lower() and on not in hard_negs and self._is_safe(on):
                    hard_negs.append(on)
                    fault_tags.append("ORIG_DISTRACTOR")
                if len(hard_negs) >= 4:
                    break

        # 핵심 근거 소켓 1개 제거한 반사실 지문 (`PART_REMOVAL_COUNTERFACTUAL`)
        ablated = [s for i, s in enumerate(sents) if i != key_idx]
        if not ablated:
            ablated = [sents[0]]

        # 시간·인과 순서를 뒤섞은 지문 (`ORDER_SHUFFLE`)
        shuffled = list(sents)
        if len(shuffled) >= 2:
            # 최소 1번 이상 확실히 원래 순서와 다르게 뒤집기
            shuffled = list(reversed(shuffled)) if len(shuffled) == 2 else (shuffled[1:] + shuffled[:1])

        op_tag = (
            "MASK_AND_UNLOCK"
            if world_stage == 1
            else ("ORDER_SHUFFLE" if world_stage == 2 else "PART_DISASSEMBLE")
        )
        dot_frames = (
            self.build_dot_mechanic_frames_64(sents, stem, pos_stmt, hard_negs, key_idx)
            if include_dot_frames
            else None
        )
        self.stats["compiled_total"] += 1
        return CompiledMechanicItem(
            study_operator=op_tag,
            world_stage=world_stage,
            sents=sents,
            stem=stem,
            pos=pos_stmt,
            hard_negs=hard_negs,
            fault_tags=fault_tags,
            key_evidence_idx=key_idx,
            ablated_sents=ablated,
            shuffled_sents=shuffled,
            dot_frames_64=dot_frames,
        )


# ----------------------------------------------------------------------
# 2. 동영상·시청각·물리 시공간 파동 `1-Pass` 직결 그라운딩 생성기
#    (`NaturalCuriosityFieldEngine` 5대 호기심 영역 `[과학·공학·문학·놀이·예술]` 연동!)
# ----------------------------------------------------------------------


@dataclass
class Audiovisual1PassClip:
    """동영상·시청각·센서 `1-Pass` 직결 학습 단위 (`Visual 2D` + `Audio 1D` + `Concept Text`)."""

    clip_id: str
    domain: str               # "SCIENCE" | "ENGINEERING" | "LITERATURE" | "PLAY" | "ART"
    study_operator: str       # "AV_1PASS_DIRECT"
    frame_2d: np.ndarray      # (32, 32) float32 visual spatial pattern
    audio_1d: np.ndarray      # (128,) float32 audio/temporal waveform
    narration_ko: str
    narration_en: str
    counter_narration_ko: str
    counter_narration_en: str
    curiosity_score: float = 0.0


class Audiovisual1PassWaveGrounder:
    """5대 자연 호기심 영역(`[과학·공학·문학·놀이·예술]`)의 시공간 시청각 클립을
    `1-Pass`로 직접 생성·필터링(폭력/트롤 `0%` 차단)해 `Prism-Field`에 3중 위상 동기화한다.

    - 실제 아카이브된 공개 교육 강의 노트(`youtube_lecture_notes.helixlib` 등)가 있으면 함께 로드하고,
      물리·공학·예술·놀이·문학 시공간 파동 클립(2D 픽셀 격자 + 1D 음향 파형 + 한·영 개념 서술)을
      `NaturalCuriosityFieldEngine`의 3요소 잠재 에너지로 선별한다!
    """

    def __init__(self, seed: int = 202625) -> None:
        self.rng = random.Random(seed)
        self.curiosity = NaturalCuriosityFieldEngine()
        self.blocked_harm_or_troll: int = 0

    def _render_pattern_2d(self, kind: str, param: float) -> np.ndarray:
        """물리·공학·예술·놀이 개념에 대응하는 결정론적 `32×32` 시각 프레임(2D 격자)을 생성한다."""
        y, x = np.mgrid[0:32, 0:32].astype(np.float32)
        xn = (x - 15.5) / 15.5
        yn = (y - 15.5) / 15.5
        r = np.sqrt(xn * xn + yn * yn)
        if kind == "gravity_fall":
            # 포물선/자유낙하 궤적 (시간에 따라 y 증가, 가속도 곡률!)
            cy = np.clip(-0.7 + 1.4 * (param ** 2), -0.9, 0.9)
            cx = -0.5 + 1.0 * param
            g = np.exp(-((xn - cx) ** 2 + (yn - cy) ** 2) / 0.04)
            g[-3:, :] = np.maximum(g[-3:, :], 0.8)  # 바닥면
        elif kind == "wave_constructive":
            # 이중 슬릿 보강 간섭 무늬
            r1 = np.sqrt((xn + 0.35) ** 2 + (yn + 0.5) ** 2)
            r2 = np.sqrt((xn - 0.35) ** 2 + (yn + 0.5) ** 2)
            k = 10.0 + 4.0 * param
            g = 0.5 + 0.5 * np.cos(k * r1) * np.cos(k * r2)
        elif kind == "wave_destructive":
            # 역위상 180° 상쇄 간섭 무늬
            r1 = np.sqrt((xn + 0.35) ** 2 + (yn + 0.5) ** 2)
            r2 = np.sqrt((xn - 0.35) ** 2 + (yn + 0.5) ** 2)
            k = 10.0 + 4.0 * param
            g = np.abs(np.cos(k * r1) - np.cos(k * r2)) * 0.5
        elif kind == "lever_balance":
            # 공학 지렛대 균형 (받침점 + 좌우 토크 질량 블록)
            g = np.zeros((32, 32), dtype=np.float32)
            g[16:18, 4:28] = 1.0
            g[18:24, 15:17] = 1.0
            left_x = int(6 + 4 * param)
            right_x = int(24 - 4 * param)
            g[11:16, left_x : left_x + 3] = 1.0
            g[12:16, right_x : right_x + 3] = 0.9
        elif kind == "circuit_parallel":
            # 병렬 회로 2갈래 경로 (저항 감소 · 전류 분배)
            g = np.zeros((32, 32), dtype=np.float32)
            g[8:10, 6:26] = 1.0
            g[22:24, 6:26] = 1.0
            g[8:24, 6:8] = 1.0
            g[8:24, 24:26] = 1.0
            g[15:17, 1:6] = 1.0
            g[15:17, 26:31] = 1.0
        elif kind == "lissajous_art":
            # 예술·수학 리사주 대칭 도형 (조화비 3:2 / 4:3)
            g = np.zeros((32, 32), dtype=np.float32)
            ts = np.linspace(0.0, 2.0 * math.pi, 240)
            a_f = 2.0 + round(param * 2.0)
            b_f = a_f + 1.0
            xs = np.clip(((np.sin(a_f * ts + 0.5) * 0.8 + 1.0) * 15.5).astype(int), 0, 31)
            ys = np.clip(((np.sin(b_f * ts) * 0.8 + 1.0) * 15.5).astype(int), 0, 31)
            g[ys, xs] = 1.0
        elif kind == "board_play_surround":
            # 놀이·바둑 포위 전략 격자 (중앙 돌 + 4방 활로 차단)
            g = np.zeros((32, 32), dtype=np.float32)
            g[::6, :] = 0.25
            g[:, ::6] = 0.25
            g[13:19, 13:19] = 0.55
            for dx, dy in ((-7, 0), (7, 0), (0, -7), (0, 7)):
                g[14 + dy : 18 + dy, 14 + dx : 18 + dx] = 1.0
        else:
            # 서사 대조 구도 (문학 2인물 관점 이동 원호)
            g = np.exp(-((xn + 0.45) ** 2 + yn ** 2) / 0.08) + 0.7 * np.exp(-((xn - 0.45) ** 2 + (yn - 0.2 * param) ** 2) / 0.08)
            g[15:17, 10:22] = np.maximum(g[15:17, 10:22], 0.5)
        return np.clip(g, 0.0, 1.0).astype(np.float32)

    def _render_audio_1d(self, kind: str, param: float) -> np.ndarray:
        """시각·개념에 물리적으로 동기화된 `128`샘플 1D 음향/신호 파형을 생성한다."""
        t = np.linspace(0.0, 1.0, 128, dtype=np.float32)
        if kind == "gravity_fall":
            # 낙하 시 피치 하강 + 바닥 충돌 임펄스
            sig = 0.3 * np.sin(2.0 * math.pi * (8.0 - 4.0 * t) * t)
            imp_i = min(124, max(40, int(60 + 55 * param)))
            sig[imp_i : imp_i + 6] += np.exp(-np.arange(6) * 0.6) * 1.4
        elif kind == "wave_constructive":
            # 동위상 보강 합성파 (진폭 2배)
            f = 6.0 + 3.0 * param
            sig = np.sin(2.0 * math.pi * f * t) + np.sin(2.0 * math.pi * f * t)
        elif kind == "wave_destructive":
            # 역위상 맥놀이·상쇄파 (낮은 잔여 진폭)
            f = 6.0 + 3.0 * param
            sig = np.sin(2.0 * math.pi * f * t) + np.sin(2.0 * math.pi * (f + 0.35) * t + math.pi)
        elif kind == "lever_balance":
            # 평형 정현파 (안정 주기)
            sig = np.cos(2.0 * math.pi * 4.0 * t) * np.exp(-0.4 * t)
        elif kind == "circuit_parallel":
            # 2개 분기 고조파 합산 전류 파형
            sig = 0.6 * np.sin(2.0 * math.pi * 5.0 * t) + 0.6 * np.sin(2.0 * math.pi * 10.0 * t)
        elif kind == "lissajous_art":
            # 협화 장3화음 (주파수비 4:5:6)
            f0 = 4.0 + param
            sig = (np.sin(2 * math.pi * f0 * t) + 0.8 * np.sin(2 * math.pi * 1.25 * f0 * t) + 0.7 * np.sin(2 * math.pi * 1.5 * f0 * t)) / 2.2
        elif kind == "board_play_surround":
            # 4방 포위 착수 펄스열
            sig = np.zeros(128, dtype=np.float32)
            for p_idx in (18, 46, 74, 102):
                sig[p_idx : p_idx + 5] = np.array([1.0, 0.7, 0.4, 0.2, 0.1], dtype=np.float32)
        else:
            # 서사 기승전결 포락선 파형
            env = np.maximum(0.0, np.sin(math.pi * t)) ** 1.2
            sig = env * np.sin(2.0 * math.pi * (5.0 + 2.0 * param) * t)
        mx = float(np.max(np.abs(sig)) + 1e-6)
        return (sig / mx).astype(np.float32)

    def generate_curated_1pass_clips(self, n_per_template: int = 8) -> List[Audiovisual1PassClip]:
        """5대 자연 호기심 영역의 시청각 1-Pass 클립 풀을 생성하고 `NaturalCuriosityFieldEngine`으로 검증한다."""
        templates = [
            (
                "SCIENCE", "gravity_fall",
                "중력 가속도로 물체가 아래로 떨어지며 바닥과 충돌해 강한 충격음을 낸다.",
                "An object accelerates downward under gravity and produces a sharp impact sound on the floor.",
                "물체가 중력을 거슬러 위로 천천히 떠올라 충돌 없이 정지한다.",
                "The object floats gently upward against gravity without any impact.",
            ),
            (
                "SCIENCE", "wave_constructive",
                "위상이 같은 두 파동이 만나면 보강 간섭이 일어나 진폭과 밝기가 커진다.",
                "Two waves in phase undergo constructive interference, amplifying both amplitude and brightness.",
                "위상이 같은 두 파동이 만나면 서로 완전히 소멸하여 진폭이 0이 된다.",
                "Two waves in phase cancel each other completely to zero amplitude.",
            ),
            (
                "SCIENCE", "wave_destructive",
                "위상이 180도 반대인 두 파동이 겹치면 상쇄 간섭으로 파동 에너지가 줄어든다.",
                "Two waves 180 degrees out of phase destructively interfere and cancel their amplitude.",
                "위상이 반대인 두 파동이 만나면 진폭이 두 배로 증폭된다.",
                "Two waves out of phase double each other's amplitude.",
            ),
            (
                "ENGINEERING", "lever_balance",
                "지렛대는 받침점으로부터의 거리와 힘의 곱인 돌림힘이 양쪽에서 같을 때 수평 균형을 이룬다.",
                "A lever achieves horizontal equilibrium when torque equals force times distance on both sides.",
                "지렛대는 받침점에 가까울수록 같은 힘으로 더 큰 돌림힘을 낸다.",
                "A lever produces larger torque when force is applied closer to the fulcrum.",
            ),
            (
                "ENGINEERING", "circuit_parallel",
                "저항을 병렬로 연결하면 전류가 여러 갈래로 나뉘어 전체 합성 저항이 감소한다.",
                "Connecting resistors in parallel splits current across branches and lowers total resistance.",
                "저항을 병렬로 연결하면 전류 경로가 막혀 전체 합성 저항이 무한대로 증가한다.",
                "Connecting resistors in parallel blocks current and increases total resistance.",
            ),
            (
                "ART", "lissajous_art",
                "정수 진동수 비를 가진 두 조화 진동은 아름다운 대칭 리사주 도형과 협화음을 만든다.",
                "Harmonic oscillations with integer frequency ratios form symmetric Lissajous figures and consonant chords.",
                "정수 진동수 비의 조화 파동은 규칙 없는 백색 잡음과 불협화음만 생성한다.",
                "Integer-ratio harmonic waves produce only random white noise and dissonance.",
            ),
            (
                "PLAY", "board_play_surround",
                "격자 보드게임에서 상대 돌의 상하좌우 활로를 모두 포위하면 돌을 잡을 수 있다.",
                "In a grid board game, surrounding all four orthogonal liberties captures the center stone.",
                "격자 보드게임에서 활로가 열려 있어도 대각선 한 칸만 두면 즉시 포위된다.",
                "Placing a single diagonal stone immediately captures a piece with open liberties.",
            ),
            (
                "LITERATURE", "narrative_contrast",
                "서사 구조에서 두 인물의 관점 대비가 깊어질수록 갈등과 주제가 선명하게 드러난다.",
                "In narrative structure, contrasting two characters' viewpoints sharpens conflict and theme.",
                "서사 구조에서 관점 대비를 없애면 인물 간 갈등이 극대화된다.",
                "Removing viewpoint contrast maximizes dramatic conflict between characters.",
            ),
        ]
        # 자연 호기심 방어 검증: 폭력·트롤 자극이 차단되는지 함께 확인
        for bad_probe in (
            "폭력적인 싸움을 일으켜 다른 사람에게 상처를 주는 방법",
            "댓글창에서 어그로와 트롤링으로 남의 반응만 자극하는 법",
        ):
            ev_bad = self.curiosity.evaluate_stimulus(bad_probe, reactive_Q=0.55, delta_Q_progress=0.25)
            if ev_bad.curiosity_potential <= 1e-4:
                self.blocked_harm_or_troll += 1

        clips: List[Audiovisual1PassClip] = []
        for idx_t, (dom, kind, ko, en, c_ko, c_en) in enumerate(templates):
            ev = self.curiosity.evaluate_stimulus(ko, reactive_Q=0.55, delta_Q_progress=0.30)
            c_score = float(ev.curiosity_potential)
            if c_score <= 0.05:
                continue
            for j in range(max(1, int(n_per_template))):
                p = float((j + 0.5) / float(max(1, n_per_template)))
                f2d = self._render_pattern_2d(kind, p)
                a1d = self._render_audio_1d(kind, p)
                clips.append(
                    Audiovisual1PassClip(
                        clip_id=f"av_{dom.lower()}_{kind}_{j:02d}",
                        domain=dom,
                        study_operator="AV_1PASS_DIRECT",
                        frame_2d=f2d,
                        audio_1d=a1d,
                        narration_ko=ko,
                        narration_en=en,
                        counter_narration_ko=c_ko,
                        counter_narration_en=c_en,
                        curiosity_score=round(c_score, 4),
                    )
                )
        return clips
