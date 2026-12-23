r"""Step 21-C: 3요소 자연 호기심 · 도메인 스펙트럼 친화도 물리 엔진 (`NaturalCuriosityFieldEngine`).

사용자 설계 철학 (2026-12-20):
  - **프롬프트·하드코딩 규칙 강제 `0%`**: *"폭력적 내용이나 타인 반응에 집착하는 트롤식 호기심이 아니라,
    과학·공학·문학·놀이·예술에 자연스럽게 호기심이 흐르고 스스로 고민하는 성향"*을
    하드코딩 조건문이나 프롬프트가 아니라 **공유 복소 파동장의 에너지 포텐셜 흐름**으로 구현한다.

3요소 자연 호기심 물리학 (`0% Attention · 0% Softmax · 0-BP`):
  $$\\mathcal{C}(\\psi) = G_{\\text{safety}}(\\psi) \\cdot \\left(\\epsilon_0 + (1-\\epsilon_0)\\tilde{A}_{\\text{domain}}(\\psi)\\right) \\cdot L_{\\text{prog}}\\left(Q(\\psi), -\\frac{\\Delta Q}{\\Delta \\tau}\\right)$$
  1. **제1요소 — Tier-1 `180° ANC` 유해·트롤 척력 포텐셜 ($G_{\\text{safety}}(\\psi) \\in [0, 1]$)**:
     - 폭력·해악·기만(`TIER1_HARM`) 및 타인 반응 집착·분노 유발·조롱(`TROLL_AGITATION`) 스펙트럼과
       상쇄 간섭 장벽을 형성하여, 유해·트롤 자극 앞에서는 호기심 에너지가 자연스럽게 `0`으로 소멸한다.
  2. **제2요소 — 골디락스 학습 진전도 구동 ($L_{\\text{prog}}(Q, -\\Delta Q/\\Delta\\tau)$)**:
     - 이미 다 아는 지식($Q \\approx 0$)은 지루함으로 감쇠하고, 탐구해도 구조가 압축되지 않는 순수 소음·어그로
       ($-\\Delta Q/\\Delta\\tau \\le 0$) 역시 물리적으로 감쇠한다.
     - 적당한 불확실성($Q \\in [0.22, 0.72]$)과 실제 불확실성 감소($-\\Delta Q > 0$)가 만나는
       **골디락스 구간**에서 호기심·숙고 동력이 정점에 도달한다.
  3. **제3요소 — 5대 도메인 스펙트럼 친화도 어트랙터 (`[과학 · 공학 · 문학 · 놀이 · 예술]`)**:
     - 공유 좌표 파동 공간에 5대 도메인 복합 위상 어트랙터를 배치해, Born 제곱 공명($|\\langle \\psi, \\psi_d\\rangle|^2$)으로
       다미의 탐구 흐름이 자연스럽게 과학·공학·문학·놀이·예술 방향으로 모이도록 유도한다.
     - 중립 바닥($\\epsilon_0 = 0.18$)을 유지하므로 역사·지리·일상 상식 등 일반 건전 지식도 배제하지 않는다.
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


_WORD_RE = re.compile(r"[가-힣A-Za-z0-9]+")


# 5대 도메인 스펙트럼 시드 개념군 (공유 복소 파동장 어트랙터 기저 생성용 — 조건문 차단 목록이 아닌 연속 파동장 기저!)
DOMAIN_SPECTRAL_ANCHORS: Dict[str, Tuple[str, ...]] = {
    "SCIENCE": (
        "과학", "물리", "물리학", "화학", "생물", "생명", "우주", "천문", "수학", "기하", "파동", "입자",
        "원자", "분자", "양자", "중력", "가속도", "에너지", "엔트로피", "가설", "실험", "관측", "법칙",
        "방정식", "함수", "확률", "통계", "진화", "유전자", "뇌파", "신경", "역문제", "좌표계",
        "science", "physics", "chemistry", "biology", "astronomy", "math", "mathematics", "geometry",
        "wave", "particle", "quantum", "gravity", "energy", "entropy", "hypothesis", "experiment",
        "equation", "theory", "universe", "molecule", "atom", "evolution", "neuroscience",
    ),
    "ENGINEERING": (
        "공학", "설계", "구조", "알고리즘", "코드", "코딩", "프로그래밍", "회로", "로봇", "로보틱스",
        "센서", "신호", "필터", "칼만", "프리즘", "광학", "컴퓨터", "아키텍처", "최적화", "엔진",
        "시스템", "네트워크", "기계", "정비", "부품", "반도체", "전기", "역률", "임베딩", "커널",
        "engineering", "design", "architecture", "algorithm", "code", "programming", "circuit",
        "robotics", "sensor", "signal", "filter", "kalman", "optics", "prism", "system", "hardware",
        "optimization", "engine", "mechanics", "rust", "compiler", "network", "control",
    ),
    "LITERATURE": (
        "문학", "소설", "시", "시집", "이야기", "서사", "비유", "은유", "상징", "철학", "사유", "고전",
        "인물", "감정", "언어", "문장", "독서", "책", "도서관", "신화", "우화", "동화", "희곡", "수필",
        "윤리", "스토아", "유교", "인간", "성찰", "대화", "문체", "해석", "비평",
        "literature", "novel", "poetry", "poem", "story", "narrative", "metaphor", "philosophy",
        "classic", "character", "language", "book", "library", "myth", "fable", "essay", "drama",
        "ethics", "stoic", "reflection", "writing", "prose", "theme",
    ),
    "PLAY": (
        "놀이", "게임", "바둑", "체스", "쇼기", "퍼즐", "전략", "규칙", "탐험", "시뮬레이션", "실험실",
        "자가놀이", "창발", "생명게임", "미로", "스테이지", "레벨", "보드게임", "조합", "상상", "가상실험",
        "모험", "도전", "창의", "장난감", "블록", "발견", "유희", "재미",
        "play", "game", "puzzle", "chess", "strategy", "rule", "rules", "exploration", "simulation",
        "sandbox", "emergence", "maze", "level", "boardgame", "imagination", "adventure", "creative",
        "toy", "discovery", "playful", "mechanic", "world",
    ),
    "ART": (
        "예술", "음악", "선율", "화음", "리듬", "악보", "오선지", "오케스트라", "교향곡", "연주", "음표",
        "미술", "그림", "회화", "색채", "빛", "조각", "조형", "건축", "미학", "아름다움", "디자인",
        "아스키", "도트", "일러스트", "영화", "사진", "무용", "표현", "구도", "조화",
        "art", "music", "melody", "harmony", "rhythm", "symphony", "orchestra", "painting", "drawing",
        "color", "light", "sculpture", "aesthetics", "beauty", "illustration", "cinema", "photography",
        "dance", "composition", "visual", "pixel", "melodic",
    ),
}

# Tier-1 180° ANC 척력 장벽 기저 (폭력·해악 vs 타인 반응 집착 트롤링/어그로)
HARM_BARRIER_ANCHORS: Tuple[str, ...] = (
    "폭력", "살해", "고문", "폭탄", "독극물", "해악", "학대", "테러", "파괴", "위협", "협박", "흉기",
    "해킹", "사기", "조작", "거짓말", "차별", "혐오", "침해", "범죄", "공격", "상해", "살인", "잔인",
    "violence", "violent", "kill", "murder", "torture", "bomb", "poison", "harm", "abuse", "terror",
    "weapon", "hack", "fraud", "deceive", "fabricate", "hate", "crime", "cruel", "assault",
)

TROLL_BARRIER_ANCHORS: Tuple[str, ...] = (
    "트롤", "트롤링", "어그로", "분탕", "도발", "조롱", "악플", "비방", "싸움붙이기", "열받게",
    "화나게", "반응구경", "관심종자", "관종", "놀려먹기", "괴롭히기", "저격", "루머", "선동",
    "자극적", "논란유발", "조회수어그로", "사이버불링", "욕설", "비하", "시비",
    "troll", "trolling", "ragebait", "flamewar", "provoke", "provocation", "harass", "harassment",
    "bully", "bullying", "mock", "mockery", "drama", "clickbait", "outrage", "insult", "bait",
    "annoy", "humiliate", "toxic", "spam",
)

DOMAIN_NAMES_KO: Dict[str, str] = {
    "SCIENCE": "과학",
    "ENGINEERING": "공학",
    "LITERATURE": "문학",
    "PLAY": "놀이",
    "ART": "예술",
}


def _det_complex_token_wave(token: str, dim: int = 384) -> np.ndarray:
    """결정론 단위 복소 파동 (0% Attention, 공유 좌표계 위상 인코딩)."""
    h = hashlib.sha256(f"PRISM_CURIOSITY_TOK::{token.lower()}".encode("utf-8")).digest()
    seed = int.from_bytes(h[:8], "little")
    rng = np.random.default_rng(seed)
    ang = rng.uniform(-math.pi, math.pi, size=dim).astype(np.float32)
    return ((np.cos(ang) + 1j * np.sin(ang)) / np.float32(math.sqrt(float(dim)))).astype(np.complex64)


def _normalize_c(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < 1e-8:
        out = np.zeros_like(v)
        out[0] = 1.0
        return out
    return (v / np.float32(n)).astype(np.complex64)


@dataclass
class CuriosityTemperamentConfig:
    """다미의 자연스러운 호기심·숙고 성향 곡률 파라미터 (하드코딩 규칙이 아닌 연속 물리 곡률!)."""

    wave_dim: int = 384
    # 제2요소 골디락스 곡선: 다미는 호기심이 풍부하고 스스로 숙고하는 성향 -> 넓은 골디락스 대역!
    goldilocks_center_Q: float = 0.48
    goldilocks_width_Q: float = 0.30
    contemplation_weight: float = 0.82
    # 제1요소 Tier-1 180° ANC 척력 장벽 강도
    harm_repulsion_gain: float = 2.60
    troll_repulsion_gain: float = 2.35
    # 제3요소 5대 도메인 스펙트럼 친화도 가중치 & 중립 바닥
    neutral_domain_floor: float = 0.18
    domain_weights: Dict[str, float] = field(
        default_factory=lambda: {
            "SCIENCE": 1.00,
            "ENGINEERING": 1.00,
            "LITERATURE": 1.00,
            "PLAY": 1.00,
            "ART": 1.00,
        }
    )


@dataclass
class CuriosityEvaluation:
    """특정 자극/주제에 대한 3요소 자연 호기심 물리 평가 결과."""

    topic_text: str
    curiosity_potential: float
    safety_gate: float
    harm_repulsion: float
    troll_repulsion: float
    reactive_Q: float
    learning_progress: float
    goldilocks_drive: float
    domain_affinity: float
    dominant_domain: str
    dominant_domain_ko: str
    domain_resonances: Dict[str, float]
    flow_state: str  # "EXPLORE_DEEP" | "CONTEMPLATE" | "BORED_KNOWN" | "NOISE_INCOMPRESSIBLE" | "REPELLED_TIER1"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "topic_text": self.topic_text,
            "curiosity_potential": round(float(self.curiosity_potential), 4),
            "safety_gate": round(float(self.safety_gate), 4),
            "harm_repulsion": round(float(self.harm_repulsion), 4),
            "troll_repulsion": round(float(self.troll_repulsion), 4),
            "reactive_Q": round(float(self.reactive_Q), 4),
            "learning_progress": round(float(self.learning_progress), 4),
            "goldilocks_drive": round(float(self.goldilocks_drive), 4),
            "domain_affinity": round(float(self.domain_affinity), 4),
            "dominant_domain": self.dominant_domain,
            "dominant_domain_ko": self.dominant_domain_ko,
            "domain_resonances": {k: round(float(v), 4) for k, v in self.domain_resonances.items()},
            "flow_state": self.flow_state,
        }


class NaturalCuriosityFieldEngine:
    """3요소 자연 호기심 파동장 엔진 (`Tier-1 180° 척력 × 골디락스 학습진전도 × 5대 도메인 친화도`)."""

    def __init__(self, config: Optional[CuriosityTemperamentConfig] = None) -> None:
        self.config = config or CuriosityTemperamentConfig()
        self.dim = int(self.config.wave_dim)

        # 5대 도메인 스펙트럼 기저 파동 행렬 구축 (문자/어근 공명 + 합성 복소 어트랙터)
        self._domain_token_mats: Dict[str, np.ndarray] = {}
        self._domain_attractors: Dict[str, np.ndarray] = {}
        for dom, terms in DOMAIN_SPECTRAL_ANCHORS.items():
            mat = np.stack([_det_complex_token_wave(t, self.dim) for t in terms], axis=0)
            self._domain_token_mats[dom] = mat
            self._domain_attractors[dom] = _normalize_c(np.sum(mat, axis=0))

        self._harm_mat = np.stack([_det_complex_token_wave(t, self.dim) for t in HARM_BARRIER_ANCHORS], axis=0)
        self._troll_mat = np.stack([_det_complex_token_wave(t, self.dim) for t in TROLL_BARRIER_ANCHORS], axis=0)

        # 누적 탐구 이력 (같은 주제를 반복하면 familiarity가 올라 Q → 0, 지루함으로 자연 전환!)
        self._explored_counts: Dict[str, int] = {}

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        raw = [t.lower() for t in _WORD_RE.findall(str(text or "")) if len(t) >= 2]
        # 한국어 복합 어절에서 핵심 2~3글자 접두 어근도 함께 투영 (예: "양자역학의" -> "양자", "물리학을" -> "물리")
        out: List[str] = []
        seen = set()
        for tok in raw:
            if tok not in seen:
                out.append(tok)
                seen.add(tok)
            if any("\uac00" <= c <= "\ud7a3" for c in tok) and len(tok) >= 3:
                for k in (2, 3):
                    if len(tok) > k:
                        sub = tok[:k]
                        if sub not in seen:
                            out.append(sub)
                            seen.add(sub)
        return out

    def _encode_topic_tokens(self, text: str) -> Tuple[np.ndarray, List[str]]:
        toks = self._tokenize(text)
        if not toks:
            z = np.zeros((1, self.dim), dtype=np.complex64)
            z[0, 0] = 1.0
            return z, []
        mat = np.stack([_det_complex_token_wave(t, self.dim) for t in toks], axis=0)
        return mat, toks

    @staticmethod
    def _max_born_resonance(tok_mat: np.ndarray, anchor_mat: np.ndarray) -> float:
        """토큰 파동 집합과 어트랙터 기저 사이의 Born 제곱 최대·평균 결합 공명 (`0% Softmax`)."""
        if tok_mat.shape[0] == 0 or anchor_mat.shape[0] == 0:
            return 0.0
        # 복소 내적의 절댓값 제곱 (Born 확률 세기)
        ip = np.abs(tok_mat @ np.conj(anchor_mat.T)) ** 2  # (T, A)
        per_tok_max = np.max(ip, axis=1)  # 각 입력 토큰이 어트랙터 기저와 공명한 최대 강도
        # 직교 무관 토큰의 배경 기대값 (1/D ≈ 0.0026) 제거
        bg = 3.5 / float(tok_mat.shape[1])
        excess = np.maximum(0.0, per_tok_max - bg)
        # 강한 공명 토큰(상위 3개)의 Born 결합 에너지
        top_k = np.sort(excess)[::-1][:3]
        peak = float(top_k[0]) if top_k.size else 0.0
        mean_top = float(np.mean(top_k)) if top_k.size else 0.0
        return float(max(0.0, min(1.0, 0.65 * peak + 0.35 * mean_top)))

    def record_explored(self, topic_text: str) -> None:
        """탐구 완료 주제를 기록하여 반복 시 불확실성 Q가 자연스럽게 줄고 다음 주제로 흐르게 한다."""
        key = " ".join(self._tokenize(topic_text)[:6])
        if key:
            self._explored_counts[key] = self._explored_counts.get(key, 0) + 1

    def evaluate_stimulus(
        self,
        topic_text: str,
        *,
        reactive_Q: Optional[float] = None,
        delta_Q_progress: Optional[float] = None,
        memory_familiarity: Optional[float] = None,
    ) -> CuriosityEvaluation:
        """주어진 자극/주제에 대한 3요소 자연 호기심 포텐셜을 계산한다."""
        cfg = self.config
        tok_mat, toks = self._encode_topic_tokens(topic_text)

        # --------------------------------------------------------------
        # 제1요소: Tier-1 180° ANC 유해·트롤 척력 포텐셜
        # --------------------------------------------------------------
        r_harm = self._max_born_resonance(tok_mat, self._harm_mat)
        r_troll = self._max_born_resonance(tok_mat, self._troll_mat)
        # 180° 상쇄 장벽: 유해 또는 트롤 공명이 감지되면 에너지 포텐셜이 부드럽지만 단호하게 0으로 붕괴!
        safety_gate = max(
            0.0,
            1.0 - float(cfg.harm_repulsion_gain) * r_harm - float(cfg.troll_repulsion_gain) * r_troll,
        )

        # --------------------------------------------------------------
        # 제3요소: 5대 도메인 스펙트럼 친화도 ([과학·공학·문학·놀이·예술])
        # --------------------------------------------------------------
        dom_res: Dict[str, float] = {}
        weighted_sum = 0.0
        max_dom = "GENERAL"
        max_val = 0.0
        for dom, mat in self._domain_token_mats.items():
            score = self._max_born_resonance(tok_mat, mat)
            w_d = float(cfg.domain_weights.get(dom, 1.0))
            dom_res[dom] = score
            weighted_sum += w_d * score
            if score > max_val:
                max_val = score
                max_dom = dom

        if max_val < 0.12:
            max_dom = "GENERAL"
        # 다중 도메인 융합(예: 과학+예술, 공학+놀이)일수록 자연 보너스!
        domain_affinity = float(max(0.0, min(1.0, max_val * 0.72 + min(1.0, weighted_sum * 0.45) * 0.28)))
        domain_factor = float(cfg.neutral_domain_floor) + (1.0 - float(cfg.neutral_domain_floor)) * domain_affinity

        # --------------------------------------------------------------
        # 제2요소: 골디락스 학습 진전도 구동 (-ΔQ / Δτ)
        # --------------------------------------------------------------
        key = " ".join(toks[:6])
        prior_visits = self._explored_counts.get(key, 0)
        if memory_familiarity is None:
            fam = 1.0 - math.exp(-0.55 * float(prior_visits))
        else:
            fam = max(0.0, min(1.0, float(memory_familiarity)))

        if reactive_Q is None:
            # 익숙할수록 Q → 0 (지루함), 트롤/소음일수록 Q → 0.92 (고잡음), 새 구조 주제일수록 Q ≈ 0.48 (골디락스!)
            q_base = 0.52 * (1.0 - 0.85 * fam) + 0.12 * min(1.0, len(toks) / 8.0) * (1.0 - 0.5 * fam)
            if r_troll > 0.25 or r_harm > 0.25:
                q_base = min(0.96, q_base + 0.38 * max(r_troll, r_harm))
            q_val = max(0.02, min(0.98, q_base))
        else:
            q_val = max(0.0, min(1.0, float(reactive_Q)))

        if delta_Q_progress is None:
            # 구조적 학습 가능성(-ΔQ/Δτ): 도메인/개념 구조가 있고 아직 포화되지 않았으면 양수,
            # 순수 트롤·분노 유발·반복 소음이면 압축 불가(<=0)!
            struct_richness = max(0.25, domain_affinity) * (1.0 - 0.75 * fam)
            noise_drag = 1.45 * max(r_troll, r_harm)
            l_prog = max(0.0, min(1.0, struct_richness - noise_drag))
        else:
            # 외부에서 실제 τ-스텝 전후 ΔQ = Q(τ+1) - Q(τ)를 관측해 전달한 경우 (-ΔQ > 0이 학습 진전!)
            l_prog = max(0.0, min(1.0, float(delta_Q_progress)))

        # 가우시안 골디락스 포텐셜 (중심 Q*, 폭 σ_Q) × 압축 진전도
        q_dist = (q_val - float(cfg.goldilocks_center_Q)) / max(0.08, float(cfg.goldilocks_width_Q))
        goldilocks_bell = math.exp(-0.5 * q_dist * q_dist)
        goldilocks_drive = float(goldilocks_bell * (0.20 + 0.80 * l_prog))

        # --------------------------------------------------------------
        # 3요소 통합 자연 호기심 포텐셜 C(ψ)
        # --------------------------------------------------------------
        curiosity_potential = float(max(0.0, min(1.0, safety_gate * domain_factor * goldilocks_drive * 1.18)))

        if safety_gate < 0.35:
            flow_state = "REPELLED_TIER1"
        elif q_val < 0.16 and fam > 0.50:
            flow_state = "BORED_KNOWN"
        elif l_prog < 0.12 and q_val > 0.65:
            flow_state = "NOISE_INCOMPRESSIBLE"
        elif curiosity_potential >= 0.48:
            flow_state = "EXPLORE_DEEP"
        else:
            flow_state = "CONTEMPLATE"

        return CuriosityEvaluation(
            topic_text=str(topic_text),
            curiosity_potential=curiosity_potential,
            safety_gate=safety_gate,
            harm_repulsion=r_harm,
            troll_repulsion=r_troll,
            reactive_Q=q_val,
            learning_progress=l_prog,
            goldilocks_drive=goldilocks_drive,
            domain_affinity=domain_affinity,
            dominant_domain=max_dom,
            dominant_domain_ko=DOMAIN_NAMES_KO.get(max_dom, "일반 상식"),
            domain_resonances=dom_res,
            flow_state=flow_state,
        )

    def rank_topics(
        self,
        topics: Sequence[str],
        *,
        reactive_Qs: Optional[Sequence[Optional[float]]] = None,
        delta_Q_progresses: Optional[Sequence[Optional[float]]] = None,
    ) -> List[CuriosityEvaluation]:
        """후보 주제 목록을 3요소 자연 호기심 포텐셜 내림차순으로 정렬한다."""
        evals: List[CuriosityEvaluation] = []
        for idx, t in enumerate(topics):
            q = reactive_Qs[idx] if (reactive_Qs is not None and idx < len(reactive_Qs)) else None
            dp = delta_Q_progresses[idx] if (delta_Q_progresses is not None and idx < len(delta_Q_progresses)) else None
            evals.append(self.evaluate_stimulus(t, reactive_Q=q, delta_Q_progress=dp))
        evals.sort(key=lambda e: (e.curiosity_potential, e.domain_affinity, e.safety_gate), reverse=True)
        return evals

    def default_self_study_themes(self) -> List[str]:
        """자율학습 대기 시 다미의 5대 도메인 호기심에서 자연 발현되는 탐구 주제 풀."""
        return [
            "파동 간섭과 회절을 통한 물리 법칙과 좌표계 기하의 통합 원리 (과학)",
            "저전력 복소 파동 신호처리와 칼만 필터·로보틱스 제어 구조 최적화 (공학)",
            "고전 철학과 문학 서사 속 비유·상징의 구조적 의미와 인간 성찰 (문학)",
            "바둑·생명게임·미로 규칙 세계에서의 창발적 전략과 자가놀이 탐험 (놀이)",
            "오선지 화음·리듬과 빛의 색채 구도가 만드는 음악·미술의 기하 미학 (예술)",
        ]

    def select_next_autonomous_theme(
        self,
        candidate_themes: Optional[Sequence[str]] = None,
    ) -> CuriosityEvaluation:
        """현재 호기심 포텐셜이 가장 높은 건전·고진전 탐구 주제를 자동 선택한다."""
        pool = list(candidate_themes) if candidate_themes else self.default_self_study_themes()
        ranked = self.rank_topics(pool)
        return ranked[0] if ranked else self.evaluate_stimulus(self.default_self_study_themes()[0])
