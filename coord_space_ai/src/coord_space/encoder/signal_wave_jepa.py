r"""Step 13 (Phase 1): `Helix Signal-Wave JEPA` (`0% Attention · 0% Softmax · 0% eval/sympy`).

사용자 핵심 3대 착상 + 이전 다미 아이디어 창고(`D176·D179·D190·D193·아라 L78`) + 광학 시간 반사(`5rDm9etscUM`,
Technion & Penn State *Science* / Moussa & Alù *Nature Physics*)를 하나로 융합한 차세대 범용 파동 지각 피질:

1. **보편 디지털 신호 → 복소 파동장 직투영 (`UniversalSignalWaveProjector`, 아이디어 1 + `D179` + `D193`)**:
   - 연속 1D 신호(음성·곡선·센서)와 2D 격자(영상·아스키)를 `D179`(매끄러운 추세 + 주기 진동)와 `D193`(24단계 로그-진폭 세기)로
     분해해 `L0` 복소 파동장 `Ψ_0 ∈ ℂ^{L×D}`로 직투영한다.
   - 기호 스트림(한·영 언어·수식·코드)은 어근 스펙트럼 파동에 **문법 역할 위상(`φ_SUBJ · φ_OBJ · φ_NEG · φ_CAUSE`)** 과
     **위치 반송파(`e^{i ω·t}`)** 를 복소 곱셈(`⊗`, Plate 1995 HRR 원형 합성곱)으로 결합해 동일한 `L0` 복소 파동장으로 통합한다.
2. **광학 시간 반사 양방향 파동 혼합기 (`OpticalTimeReflectionWaveMixer`, `5rDm9etscUM`)**:
   - 순방향 장거리 FFT 파동 전파(`Ψ_fwd`, `O(L log L)`)에 더해, 문장 끝 시간 경계(`t=T`)에서 굴절률 급변을 모사한
     **시간 반사 역재생 켤레 파동(`Ψ_refl = IFFT(FFT(conj(X[::-1])) · H_refl) · e^{i Δω t}`)** 을 생성한다.
   - 공간 파수(`k`, 개념 본질)는 보존하면서 시간 순서(`T-t`)를 뒤집고 반송파 주파수(`Δω`)를 천이시켜,
     한국어 SOV 문장 끝 부정(`"유발하지 않는다"`)·결론이 `0% Attention`으로 문두까지 역전파·자가 초점 수렴한다!
3. **자기지도 `Wave-JEPA` + `180°` ANC 반사실 대조 (`SignalWaveJEPACortex`, 아이디어 2 + `D176` + `D190` + `아라 L78`)**:
   - Context Encoder `E_θ`, EMA Target Encoder `E_ξ`, Latent Wave Predictor `P_φ`로 표면 글자가 아닌 추상 `L1` 복소 파동을 예측.
   - **Born-Rule 파동 에너지 풀링(`|ψ[t]|² / Σ|ψ|²`, `0% Softmax`!)** 으로 파고가 높은 공명봉만 입자 승격.
   - **복소 초구면 위상 분산(`L_disp`, 붕괴 0%)** + **자동 반사실 `180°` ANC 대조(`L_anc`: 주어↔목적어 치환 · 극성 반전 · 인과 역전을
     정반대 위상 `-1`로 밀어냄)** 로 Step 12 Bag-of-Waves의 주제 함정 선지 천장(`17.95%`)을 근본 돌파한다.
   - 1회 사전학습 완료 후 `freeze()` 영구 동결 → 런타임 **`0-BP` · `D139` 무변이** 보장 (`prior-dami` 인코더 간섭 방지 교훈 계승).
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, field
from functools import lru_cache
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..compute_backend import get_compute_backend
from ..rust_accel import get_rust_core

# ----------------------------------------------------------------------
# 보편 다국어(한국어 최우선 · 영어 · G20 14개 언어) UTF-8 스크립트 파서 (0% Attention, UNK = 0%)
# 지원 언어: ko, en, ja, zh, es, fr, de, pt, it, ru, ar, hi, id, tr
# ----------------------------------------------------------------------
SUPPORTED_G20_LANGUAGES: Tuple[str, ...] = (
    "ko", "en", "ja", "zh", "es", "fr", "de", "pt", "it", "ru", "ar", "hi", "id", "tr",
)

_KO_SUBJ_RE = re.compile(r"^([가-힣A-Za-z0-9]{1,18}?)(께서|에서가|이가|은|는|이|가)$")
_KO_OBJ_RE = re.compile(r"^([가-힣A-Za-z0-9]{1,18}?)(을|를)$")
_KO_IOBJ_RE = re.compile(r"^([가-힣A-Za-z0-9]{1,18}?)(에게서|에게|한테|으로|로|에|에서)$")
_KO_GEN_RE = re.compile(r"^([가-힣A-Za-z0-9]{1,18}?)(의)$")

# 일본어 SOV 조사 분리
_JA_SUBJ_RE = re.compile(r"^([\u3040-\u30FF\u4E00-\u9FFFA-Za-z0-9]{1,18}?)(は|が)$")
_JA_OBJ_RE = re.compile(r"^([\u3040-\u30FF\u4E00-\u9FFFA-Za-z0-9]{1,18}?)(を)$")
_JA_IOBJ_RE = re.compile(r"^([\u3040-\u30FF\u4E00-\u9FFFA-Za-z0-9]{1,18}?)(に|で|へ|から|まで)$")
_JA_GEN_RE = re.compile(r"^([\u3040-\u30FF\u4E00-\u9FFFA-Za-z0-9]{1,18}?)(の)$")

_NEG_STEMS = frozenset({
    # 한국어 · 영어
    "않는다", "않았다", "않다", "않음", "않고", "않아", "아니", "아니다", "아니라", "없다", "없음", "못한다", "못했다",
    "불가능", "금지", "부정", "거부", "반대", "배제", "무효",
    "not", "never", "no", "cannot", "can't", "don't", "doesn't", "didn't", "without", "neither", "deny", "denies", "fail", "fails",
    # G20 다국어 보편 부정 연산자 (ja, zh, es, fr, de, pt, it, ru, ar, hi, id, tr)
    "ない", "ません", "なかった", "ではない", "ず",
    "不", "没", "没有", "非", "无", "并非",
    "nunca", "jamás", "tampoco", "ningún", "ninguno",
    "ne", "pas", "jamais", "aucun", "sans",
    "nicht", "kein", "keine", "niemals", "ohne",
    "não", "nao", "nenhum",
    "non", "mai", "nessuno", "senza",
    "не", "нет", "никогда", "без",
    "لا", "لم", "لن", "ليس", "غير",
    "नहीं", "न", "मत", "बिना",
    "tidak", "bukan", "belum", "tanpa",
    "değil", "degil", "hayır", "hayir", "yok",
})
_CAUSE_MARKERS = frozenset({
    # 한국어 · 영어
    "때문에", "인해", "결과로", "유발", "유발한다", "유발하는", "초래", "초래한다", "야기", "이끈다",
    "because", "since", "causes", "cause", "caused", "leads", "triggers", "induces", "results", "produces",
    # G20 다국어 인과 표지
    "ため", "によって", "引き起こす", "もたらす", "原因",
    "因为", "导致", "引起", "造成", "促使",
    "porque", "causa", "provoca", "produce", "origina",
    "parce", "provoque", "entraîne", "entraine",
    "weil", "verursacht", "führt", "fuehrt", "bewirkt",
    "perché", "perche", "causa",
    "потому", "вызывает", "приводит", "причина",
    "لأن", "يسبب", "يؤدي",
    "क्योंकि", "कारण", "उत्पन्न",
    "karena", "menyebabkan", "memicu",
    "çünkü", "cunku", "neden", "yol",
})
_DIR_POS_STEMS = frozenset({
    "증가", "증가시킨다", "증가한다", "상승", "확대", "강화", "촉진", "향상", "성장", "옹호", "지지", "찬성", "허용",
    "increase", "increases", "increased", "rise", "rises", "expand", "expands", "promote", "promotes", "support", "supports", "favor", "favors",
    "増加", "上昇", "拡大", "促進", "增加", "提高", "促进", "增长",
    "aumenta", "incrementa", "augmente", "erhöht", "steigt", "увеличивает", "повышает",
    "يزيد", "يرفع", "बढ़ाता", "meningkatkan", "artırır", "artirir",
})
_DIR_NEG_STEMS = frozenset({
    "감소", "감소시킨다", "감소한다", "하락", "축소", "약화", "억제", "저하", "쇠퇴", "비판", "반박", "제한", "금지", "불신임", "탄핵",
    "decrease", "decreases", "decreased", "decline", "declines", "reduce", "reduces", "inhibit", "inhibits", "oppose", "opposes", "restrict", "restricts", "prevent", "prevents",
    "減少", "低下", "抑制", "制限", "减少", "降低", "抑制", "阻止",
    "disminuye", "reduce", "diminue", "réduit", "verringert", "senkt", "уменьшает", "снижает",
    "يقلل", "يخفض", "घटाता", "mengurangi", "azaltır", "azaltir",
})
_EN_PREP_OBJ = frozenset({"by", "from", "to", "into", "against", "over", "under", "with", "de", "en", "con", "por", "para", "dans", "avec", "mit", "von", "zu", "в", "на", "с", "di", "da"})
_TOKEN_RE = re.compile(
    r"[가-힣]+"
    r"|[\u3040-\u30FF]+"
    r"|[\u4E00-\u9FFF]+"
    r"|[\u0400-\u04FF]+"
    r"|[\u0600-\u06FF]+"
    r"|[\u0900-\u097F]+"
    r"|[A-Za-zÀ-ÖØ-öø-ÿĀ-žİıŞşĞğÇçÖöÜü]+(?:'[A-Za-zÀ-ÖØ-öø-ÿ]+)?"
    r"|\d+(?:\.\d+)?"
    r"|[+\-*/=<>]"
)

# Step 29 (Prism-Field 2.0 Clean L0): 구조 경계([Q]/[C]/문장마침표)·음수·부등호 보존 + 한국어 1글자 오절단/영어 SVO 납치 원천 차단!
_TOKEN_RE_V2 = re.compile(
    r"\[Q\]|\[C\]"
    r"|[.?!;]+"
    r"|[가-힣]+"
    r"|[\u3040-\u30FF]+"
    r"|[\u4E00-\u9FFF]+"
    r"|[\u0400-\u04FF]+"
    r"|[\u0600-\u06FF]+"
    r"|[\u0900-\u097F]+"
    r"|[A-Za-zÀ-ÖØ-öø-ÿĀ-žİıŞşĞğÇçÖöÜü]+(?:'[A-Za-zÀ-ÖØ-öø-ÿ]+)?"
    r"|-\d+(?:\.\d+)?"
    r"|\d+(?:\.\d+)?"
    r"|≤|≥|≠|[+\-*/=<>]"
)
_KO_PROTECTED_WORDS = frozenset({
    "물가", "국가", "정의", "평가", "주가", "원가", "참가", "단가", "시가", "고가", "저가", "휴가", "허가", "인가",
    "추가", "부가", "작가", "화가", "대가", "지가", "세가", "부가", "증가", "출가", "귀가", "분가",
    "문제", "과제", "주제", "체제", "경제", "국제", "실제", "현재", "존재", "규제", "제재", "통제", "세제", "해제",
    "부재", "소재", "자료", "원료", "의료", "무료", "유료", "치료", "완료", "종료", "동료", "통로", "경로", "도로",
    "선로", "회로", "항로", "수로", "마을", "가을", "겨울", "하늘", "마음", "구름", "처음", "의미", "취지", "지위",
    "범위", "행위", "권위", "단위", "순위", "지대", "세대", "시대", "토대", "반대", "연대", "확대", "최대", "기대",
    "어린이", "옳은", "작은", "많은", "적은", "높은", "낮은", "같은", "다른", "모든", "어떤", "이런", "그런", "저런",
    "없는", "있는", "아닌", "것은", "것이", "것을", "것의", "수는", "수가", "수를", "경우", "대로", "서로", "바로",
    "따로", "새로", "스스로", "모두", "매우", "비로소", "이로써", "때문에", "의해", "위해", "대해", "관해", "통해",
    "무효", "금지", "부정", "거부", "배제", "불가능", "예외", "제외", "사례", "조례", "판례", "비례",
})
_KO_PROTECTED_UI_SUFFIXES = (
    "주의", "정의", "회의", "협의", "동의", "임의", "선의", "악의", "고의", "이의",
    "강의", "토의", "심의", "발의", "건의", "의의", "명의", "예의", "편의", "권의", "대의",
)
_KO_1CHAR_PARTICLE_ALLOW = frozenset({
    "갑", "을", "병", "정", "무", "기", "나", "너", "그", "법", "죄", "형", "권", "당", "값", "점", "선", "면", "각", "변", "항", "근",
})
_EN_COMMON_VERBS = frozenset({
    "is", "are", "was", "were", "be", "been", "has", "have", "had", "do", "does", "did",
    "can", "could", "will", "would", "shall", "should", "may", "might", "must",
    "makes", "make", "made", "takes", "take", "took", "gives", "give", "gave",
    "shows", "show", "showed", "suggests", "suggest", "explains", "explain", "argues", "argue",
    "claims", "claim", "demonstrates", "demonstrate", "indicates", "indicate", "reveals", "reveal",
    "requires", "require", "allows", "allow", "prevents", "prevent", "contains", "contain",
    "equals", "equal", "represents", "represent", "uses", "use", "used", "passes", "pass", "passed",
    "means", "mean", "becomes", "become", "remains", "remain", "depends", "depend", "differs", "differ",
    "affects", "affect", "changes", "change", "defines", "define", "defined", "measures", "measure",
    "finds", "find", "found", "concludes", "conclude", "describes", "describe", "supports", "support",
})


@lru_cache(maxsize=65536)
def _stem_hash_pair(stem: str, n_buckets: int = 8192) -> Tuple[int, int]:
    """2-해시 Bloom/복합 버킷 주소 `(h1, h2)` (OOV=0%, 충돌 극소화, 결정론적 불변)."""
    d = hashlib.blake2b(f"PF2LEX::{stem}".encode("utf-8"), digest_size=16).digest()
    nb = max(64, int(n_buckets))
    h1 = int.from_bytes(d[:8], "little") % nb
    h2 = int.from_bytes(d[8:16], "little") % nb
    return h1, h2

_CHO_BASE = 0xAC00
_JUNG_CNT = 21
_JONG_CNT = 28


def _hangul_jamo_signature(word: str) -> List[str]:
    """한글 음절을 초·중·종성 자모 시퀀스로 분해해 미등록 굴절/파생어에도 0% UNK 스펙트럼을 제공한다."""
    jamos: List[str] = []
    for ch in word:
        code = ord(ch)
        if 0xAC00 <= code <= 0xD7A3:
            off = code - _CHO_BASE
            cho = off // (_JUNG_CNT * _JONG_CNT)
            jung = (off % (_JUNG_CNT * _JONG_CNT)) // _JONG_CNT
            jong = off % _JONG_CNT
            jamos.append(f"C{cho}")
            jamos.append(f"V{jung}")
            if jong > 0:
                jamos.append(f"F{jong}")
    return jamos


def _subword_ngrams(stem: str) -> List[str]:
    """UTF-8 스크립트 보편 서브워드(한글 자모 3-gram + 다국어 문자 3-gram) 추출 — 고정 어휘 사전 없이 0% UNK!"""
    if len(stem) < 3:
        return []
    if any("\uAC00" <= c <= "\uD7A3" for c in stem):
        j = _hangul_jamo_signature(stem)
        if len(j) >= 3:
            return [f"JM:{j[i]}{j[i+1]}{j[i+2]}" for i in range(min(12, len(j) - 2))]
    padded = f"<{stem}>"
    return [f"NG:{padded[i:i+3]}" for i in range(min(12, len(padded) - 2))]


def detect_script_language(text: str) -> str:
    """UTF-8 유니코드 스크립트 분포로 주요 언어군을 경량 탐지한다 (한국어 최우선)."""
    s = str(text or "")
    if re.search(r"[가-힣]", s):
        return "ko"
    if re.search(r"[\u3040-\u30FF]", s):
        return "ja"
    if re.search(r"[\u4E00-\u9FFF]", s):
        return "zh"
    if re.search(r"[\u0400-\u04FF]", s):
        return "ru"
    if re.search(r"[\u0600-\u06FF]", s):
        return "ar"
    if re.search(r"[\u0900-\u097F]", s):
        return "hi"
    return "latin"


@lru_cache(maxsize=65536)
def _det_unit_complex_wave(key: str, dim: int) -> np.ndarray:
    """임의 키(어근·역할·모달리티)에 대해 결정론적 단위 복소 기저파 `φ(k) ∈ ℂ^dim (||φ||=1)`을 생성한다."""
    h = hashlib.blake2b(f"SWJEPA::{key}".encode("utf-8"), digest_size=32).digest()
    seed = int.from_bytes(h[:8], "little")
    rng = np.random.default_rng(seed)
    ang = rng.uniform(-math.pi, math.pi, size=dim)
    return (np.exp(1j * ang) / math.sqrt(float(dim))).astype(np.complex64)


@lru_cache(maxsize=256)
def _det_phase_rotor(key: str, dim: int) -> np.ndarray:
    """위상 회전 전용 단위 모듈러스 회전자 `r(k) = exp(i θ) ∈ ℂ^dim (|r_j|=1)` (원형 합성곱 바인딩용!)."""
    h = hashlib.blake2b(f"ROTOR::{key}".encode("utf-8"), digest_size=32).digest()
    seed = int.from_bytes(h[:8], "little")
    rng = np.random.default_rng(seed)
    ang = rng.uniform(-math.pi, math.pi, size=dim)
    return np.exp(1j * ang).astype(np.complex64)


def _quantize_d193_log_amplitude(mag: np.ndarray, levels: int = 24) -> np.ndarray:
    """`D193` 24단계 로그 눈금 진폭 정규화: 신호의 유무(0/1)가 아닌 연속 세기를 보존한다."""
    m = np.maximum(0.0, np.asarray(mag, dtype=np.float32))
    mx = float(np.max(m)) + 1e-8
    log_s = np.log1p(m / mx * 15.0) / math.log(16.0)
    q = np.round(log_s * float(levels)) / float(levels)
    return np.clip(q, 0.08, 1.0).astype(np.float32)


def _c_norm(z: np.ndarray, axis: int = -1, eps: float = 1e-8) -> np.ndarray:
    nrm = np.sqrt(np.sum(np.abs(z) ** 2, axis=axis, keepdims=True) + eps)
    return (z / nrm).astype(np.complex64)


def _phase_gated_nonlin(z: np.ndarray) -> np.ndarray:
    """위상 보존 진폭 게이팅 (`tanh(|z|) · z / (|z| + ε)`) — 복소 위상 정보 손실 0%."""
    mag = np.abs(z).astype(np.float32)
    scale = np.tanh(mag) / (mag + 1e-6)
    return (z * scale).astype(np.complex64)


def _phase_gated_nonlin_grad(z: np.ndarray, dout: np.ndarray) -> np.ndarray:
    """`f(z) = (tanh(r)/r) z` 의 Wirtinger 실수-등가 기울기 `∂L/∂z*`."""
    r = np.abs(z).astype(np.float32) + 1e-6
    th = np.tanh(r)
    sech2 = 1.0 - th * th
    s = th / r
    # 방향(접선) 성분과 방사(진폭) 성분 분해
    u = z / r
    radial_dot = np.real(np.conj(u) * dout).astype(np.float32)
    return (s * dout + (sech2 - s) * radial_dot * u).astype(np.complex64)


# ----------------------------------------------------------------------
# 1. 보편 디지털 신호 → L0 복소 파동장 투영기 (`UniversalSignalWaveProjector`)
# ----------------------------------------------------------------------


@dataclass
class WaveFieldFrame:
    """단일 입력(텍스트·1D 신호·2D 격자)이 `L0` 복소 파동장으로 투영된 통합 표현."""

    modality: str                      # "text" | "signal_1d" | "grid_2d"
    seq_waves: np.ndarray              # (L, D) complex64 — 시간/위치 축 복소 파동 시퀀스
    trend_wave: np.ndarray             # (D,) complex64 — D179 저주파 추세 성분
    osc_wave: np.ndarray               # (D,) complex64 — D179 고주파 주기·진동 성분
    d193_amplitudes: np.ndarray        # (L,) float32 — D193 24단계 로그 세기 프로파일
    bare_waves: Optional[np.ndarray] = None  # (L, D) complex64 — 역할 회전자 적용 전 순수 어근/신호 파동 (포인팅 위상 기울기 J=Im(ψ*∇ψ)용!)
    boundary_phase_sign: float = 1.0   # 자유단 반사(+1.0) vs 고정단 부정 경계 반사(-1.0 = e^{iπ}, 이중부정 (-1)^2 = +1.0!)
    role_summary: List[Tuple[str, str]] = field(default_factory=list)
    token_hash_ids: Optional[np.ndarray] = None  # (L, 2) int32 — Prism-Field 2.0 학습 가능 서브워드 해시 주소


class UniversalSignalWaveProjector:
    """아이디어 1 (`값→파고, 주기→파형`) + `D179` + `D193` + HRR 역할-충전자 결합(`φ_ROLE ⊗ Ψ_stem`)."""

    def __init__(
        self,
        wave_dim: int = 64,
        max_seq_len: int = 32,
        synonym_lexicon: Any = None,
        *,
        clean_l0: bool = False,
        use_rope_pos: bool = False,
        disable_global_bsign: bool = False,
        lex_buckets: int = 8192,
    ) -> None:
        self.wave_dim = int(wave_dim)
        self.max_seq_len = int(max_seq_len)
        self.synonym_lexicon = synonym_lexicon
        self.clean_l0: bool = bool(clean_l0)
        self.use_rope_pos: bool = bool(use_rope_pos)
        self.disable_global_bsign: bool = bool(disable_global_bsign)
        self.lex_buckets: int = int(max(64, lex_buckets))
        self.lex_table: Optional[np.ndarray] = None  # (lex_buckets, R_lex) complex64
        self.lex_proj: Optional[np.ndarray] = None   # (R_lex, wave_dim) complex64
        self.lex_alpha: float = 0.0
        from collections import OrderedDict as _OrderedDict

        self._stem_cache: Dict[str, np.ndarray] = {}
        self._pos_rot_cache: Any = _OrderedDict()
        self._pos_rot_bytes: int = 0
        self._pos_rot_max_bytes: int = 64 * 1024 * 1024
        # 위치 반송파 주파수 `ω_pos ∈ ℝ^D` (레거시 t/L vs Prism-Field 2.0 길이-불변 RoPE 로그 옥타브!)
        octaves = np.linspace(0.08, 2.8, self.wave_dim, dtype=np.float32)
        self.pos_omega = octaves
        self.rope_omega = (
            0.55 * (10000.0 ** (-np.arange(self.wave_dim, dtype=np.float32) / float(max(1, self.wave_dim))))
        ).astype(np.float32)
        # 모달리티 식별 위상 회전자 (같은 파동 공간 안에서 모달리티 간 직교 채널 유지)
        self._mod_rotors = {
            "text": _det_phase_rotor("MOD::text", self.wave_dim),
            "signal_1d": _det_phase_rotor("MOD::signal_1d", self.wave_dim),
            "grid_2d": _det_phase_rotor("MOD::grid_2d", self.wave_dim),
        }

    def set_learned_lexicon(
        self,
        lex_table: Optional[np.ndarray],
        lex_proj: Optional[np.ndarray],
        lex_alpha: float,
    ) -> None:
        self.lex_table = lex_table
        self.lex_proj = lex_proj
        self.lex_alpha = float(lex_alpha)
        if lex_table is not None:
            self.lex_buckets = int(lex_table.shape[0])

    def _pos_rot_matrix(self, L: int) -> np.ndarray:
        """길이 `L`에 대한 위치 반송파 행렬 `(L, D)`를 64 MB 바이트-예산 LRU로 반환한다 (무상한 초장문 RAM 누수 0%!)."""
        key = (L, self.use_rope_pos)
        cached = self._pos_rot_cache.get(key)
        if cached is not None:
            self._pos_rot_cache.move_to_end(key)
            return cached
        if self.use_rope_pos:
            # Prism-Field 2.0 길이-불변 RoPE: 상대 위치 차(Δt)의 위상차가 시퀀스 길이 L에 무관하게 1.0000 불변!
            t_abs = np.arange(L, dtype=np.float32)[:, None]
            mat = np.exp(1j * t_abs * self.rope_omega[None, :]).astype(np.complex64)
        else:
            t_rel = (np.arange(L, dtype=np.float32) / np.float32(max(1.0, float(L))))[:, None]
            mat = np.exp(1j * t_rel * self.pos_omega[None, :]).astype(np.complex64)
        mb = int(mat.nbytes)
        if mb <= self._pos_rot_max_bytes:
            self._pos_rot_cache[key] = mat
            self._pos_rot_bytes += mb
            while self._pos_rot_bytes > self._pos_rot_max_bytes and len(self._pos_rot_cache) > 1:
                _, old_m = self._pos_rot_cache.popitem(last=False)
                self._pos_rot_bytes = max(0, self._pos_rot_bytes - int(old_m.nbytes))
        return mat

    def _expand_cjk_tokens(self, raw_toks: List[str], max_len: Optional[int] = None) -> List[str]:
        """중국어·일본어 연속 한자열(띄어쓰기 없음)을 의미 단위 2자 슬라이딩·부정 표지로 안전 분절한다."""
        cap = int(max_len) if (max_len is not None and int(max_len) > 0) else self.max_seq_len
        expanded: List[str] = []
        for tk in raw_toks:
            if len(tk) >= 3 and re.fullmatch(r"[\u4E00-\u9FFF]+", tk):
                # 중국어 부정자('不','没','非','无')가 포함되면 독립 토큰으로 먼저 분리
                parts = re.split(r"([不没非无])", tk)
                for p in parts:
                    if not p:
                        continue
                    if len(p) <= 2:
                        expanded.append(p)
                    else:
                        for i in range(0, len(p), 2):
                            expanded.append(p[i : i + 2])
            else:
                expanded.append(tk)
        return expanded[:cap]

    def _tokenize_with_roles_v2(self, text: str, max_len: Optional[int] = None) -> List[Tuple[str, str, float]]:
        """Step 29 (`Prism-Field 2.0` Clean L0): 입력 오염 정화 · 경계토큰 보존 · 한국어 1글자 오절단 차단 · 영어 문장별 SVO 분석."""
        from ..agent.wave_proprioception import sanitize_wave_input_text

        clean_s, _ = sanitize_wave_input_text(str(text or ""))
        raw_toks = self._expand_cjk_tokens(_TOKEN_RE_V2.findall(clean_s), max_len=max_len)
        if not raw_toks:
            return [("empty", "CONTENT", 0.2)]

        lang_fam = detect_script_language(clean_s)
        has_ko = (lang_fam == "ko")
        has_ja = (lang_fam == "ja")

        # 영어/유럽어: 문장 경계([.?!;], [Q], [C])마다 독립적으로 진짜 동사만 탐색 (복수명사 -s 납치 0%!)
        en_roles: Optional[List[Tuple[str, float]]] = None
        if not has_ko and not has_ja:
            en_roles = [("CONTENT", 0.65)] * len(raw_toks)
            seg_start = 0
            for idx_e in range(len(raw_toks) + 1):
                is_sep = (idx_e == len(raw_toks)) or (
                    raw_toks[idx_e] in ("[Q]", "[C]") or bool(re.fullmatch(r"[.?!;]+", raw_toks[idx_e]))
                )
                if not is_sep:
                    continue
                seg_end = idx_e
                if seg_end > seg_start:
                    v_idx = -1
                    for j in range(seg_start, seg_end):
                        tl_j = raw_toks[j].lower()
                        prev_art = (j > seg_start and raw_toks[j - 1].lower() in ("the", "a", "an", "this", "that", "these", "those", "my", "our", "their", "its", "of", "in", "on", "for"))
                        if (
                            tl_j in _CAUSE_MARKERS
                            or tl_j in _DIR_POS_STEMS
                            or tl_j in _DIR_NEG_STEMS
                            or tl_j in _EN_COMMON_VERBS
                            or (tl_j.isascii() and len(tl_j) >= 4 and tl_j.endswith("ed") and (not prev_art) and j > seg_start)
                        ):
                            v_idx = j
                            break
                    for j in range(seg_start, seg_end):
                        tl_j = raw_toks[j].lower()
                        if tl_j in ("the", "a", "an", "el", "la", "los", "las", "le", "les", "der", "die", "das", "o", "il"):
                            en_roles[j] = ("ROLE_ART", 0.12)
                        elif v_idx != -1:
                            if j < v_idx:
                                en_roles[j] = ("ROLE_SUBJ", 0.90)
                            elif j == v_idx:
                                en_roles[j] = ("ROLE_PRED", 0.86)
                            elif tl_j not in _EN_PREP_OBJ:
                                en_roles[j] = ("ROLE_OBJ", 0.88)
                seg_start = idx_e + 1

        out: List[Tuple[str, str, float]] = []
        n_toks = len(raw_toks)
        for idx, tk in enumerate(raw_toks):
            if tk == "[Q]":
                out.append(("<SEP_Q>", "ROLE_SEP_Q", 0.95))
                continue
            if tk == "[C]":
                out.append(("<SEP_C>", "ROLE_SEP_C", 0.95))
                continue
            if re.fullmatch(r"[.?!;]+", tk):
                out.append(("<SEP_SENT>", "ROLE_SEP_SENT", 0.55))
                continue

            tl = tk.lower()
            stem = tl
            role = "CONTENT"
            amp = 0.65

            if (
                tl in _NEG_STEMS
                or any(ns in tl for ns in ("않는", "않았", "않다", "못한", "없다", "아니라", "ない", "ません", "なかった"))
            ):
                # Prism-Field 2.0: 부정어 어근 의미를 삭제('NEG_OP')하지 않고 원 어근 + ROLE_NEG 위상 동시 보존!
                role = "ROLE_NEG"
                stem = tl
                amp = 1.00
            elif tl in _CAUSE_MARKERS:
                role = "ROLE_CAUSE"
                amp = 0.92
            elif tl in _DIR_POS_STEMS:
                role = "ROLE_DIR_POS"
                amp = 0.90
            elif tl in _DIR_NEG_STEMS:
                role = "ROLE_DIR_NEG"
                amp = 0.90
            elif has_ko:
                if tk in _KO_PROTECTED_WORDS:
                    stem = tl
                    role = "CONTENT"
                    amp = 0.85
                else:
                    m_s = _KO_SUBJ_RE.match(tk)
                    m_o = _KO_OBJ_RE.match(tk)
                    m_i = _KO_IOBJ_RE.match(tk)
                    m_g = _KO_GEN_RE.match(tk)

                    def _safe_ko_stem(m_obj: Any, is_gen: bool = False) -> Optional[str]:
                        if not m_obj:
                            return None
                        st_cand = m_obj.group(1).lower()
                        if is_gen and any(tk.endswith(sfx) for sfx in _KO_PROTECTED_UI_SUFFIXES):
                            return None
                        if len(st_cand) == 1 and re.fullmatch(r"[가-힣]", st_cand):
                            if st_cand not in _KO_1CHAR_PARTICLE_ALLOW:
                                return None
                        return st_cand

                    st_s = _safe_ko_stem(m_s)
                    st_o = _safe_ko_stem(m_o)
                    st_i = _safe_ko_stem(m_i)
                    st_g = _safe_ko_stem(m_g, is_gen=True)
                    if st_s:
                        stem, role, amp = st_s, "ROLE_SUBJ", 0.95
                    elif st_o:
                        stem, role, amp = st_o, "ROLE_OBJ", 0.95
                    elif st_i:
                        stem, role, amp = st_i, "ROLE_IOBJ", 0.85
                    elif st_g:
                        stem, role, amp = st_g, "ROLE_MOD", 0.72
                    elif idx == n_toks - 1 or (idx + 1 < n_toks and bool(re.fullmatch(r"[.?!;]+", raw_toks[idx + 1]))):
                        role, amp = "ROLE_PRED", 0.92
            elif has_ja:
                m_s = _JA_SUBJ_RE.match(tk)
                m_o = _JA_OBJ_RE.match(tk)
                m_i = _JA_IOBJ_RE.match(tk)
                m_g = _JA_GEN_RE.match(tk)
                if m_s and len(m_s.group(1)) >= 1:
                    stem, role, amp = m_s.group(1).lower(), "ROLE_SUBJ", 0.95
                elif m_o and len(m_o.group(1)) >= 1:
                    stem, role, amp = m_o.group(1).lower(), "ROLE_OBJ", 0.95
                elif m_i and len(m_i.group(1)) >= 1:
                    stem, role, amp = m_i.group(1).lower(), "ROLE_IOBJ", 0.85
                elif m_g and len(m_g.group(1)) >= 1:
                    stem, role, amp = m_g.group(1).lower(), "ROLE_MOD", 0.72
                elif idx == n_toks - 1:
                    role, amp = "ROLE_PRED", 0.92
            elif en_roles is not None:
                role, amp = en_roles[idx]

            if re.fullmatch(r"-?\d+(?:\.\d+)?", tl):
                role = "ROLE_NUM"
                amp = 0.88

            out.append((stem, role, amp))
        return out

    def _tokenize_with_roles(self, text: str, max_len: Optional[int] = None) -> List[Tuple[str, str, float]]:
        """한·영·G20 14개 언어 문장에서 `(어근, 문법역할, D193 세기)` 시퀀스를 추출한다 (`UNK = 0%`)."""
        if self.clean_l0:
            return self._tokenize_with_roles_v2(text, max_len=max_len)
        raw_toks = self._expand_cjk_tokens(_TOKEN_RE.findall(str(text or "")), max_len=max_len)
        if not raw_toks:
            return [("empty", "CONTENT", 0.2)]

        lang_fam = detect_script_language(text)
        has_ko = (lang_fam == "ko")
        has_ja = (lang_fam == "ja")
        out: List[Tuple[str, str, float]] = []

        # SVO(영어·유럽어·러시아어·인도네시아어·중국어 등) 동사 위치 탐지
        svo_verb_idx = -1
        if not has_ko and not has_ja:
            for idx, tk in enumerate(raw_toks):
                tl = tk.lower()
                if (
                    tl in _CAUSE_MARKERS
                    or tl in _DIR_POS_STEMS
                    or tl in _DIR_NEG_STEMS
                    or (tl.isascii() and tl.endswith(("ed", "es", "s")) and idx >= 1 and tl not in ("this", "his", "its", "is", "was"))
                ):
                    svo_verb_idx = idx
                    break
            # G20 비영어 SVO 문장에서도 핵심 동사 후보가 없을 때 중앙 술어 축을 안전 추정(최소 3토큰)
            if svo_verb_idx == -1 and len(raw_toks) >= 3 and lang_fam in ("zh", "ru", "ar", "hi"):
                svo_verb_idx = len(raw_toks) // 2

        for idx, tk in enumerate(raw_toks):
            tl = tk.lower()
            stem = tl
            role = "CONTENT"
            amp = 0.65

            if (
                tl in _NEG_STEMS
                or any(ns in tl for ns in ("않는", "않았", "않다", "못한", "없다", "아니라", "ない", "ません", "なかった"))
            ):
                role = "ROLE_NEG"
                stem = "NEG_OP"
                amp = 1.00
            elif tl in _CAUSE_MARKERS:
                role = "ROLE_CAUSE"
                amp = 0.92
            elif tl in _DIR_POS_STEMS:
                role = "ROLE_DIR_POS"
                amp = 0.90
            elif tl in _DIR_NEG_STEMS:
                role = "ROLE_DIR_NEG"
                amp = 0.90
            elif has_ko:
                m_s = _KO_SUBJ_RE.match(tk)
                m_o = _KO_OBJ_RE.match(tk)
                m_i = _KO_IOBJ_RE.match(tk)
                m_g = _KO_GEN_RE.match(tk)
                if m_s and len(m_s.group(1)) >= 1:
                    stem = m_s.group(1).lower()
                    role = "ROLE_SUBJ"
                    amp = 0.95
                elif m_o and len(m_o.group(1)) >= 1:
                    stem = m_o.group(1).lower()
                    role = "ROLE_OBJ"
                    amp = 0.95
                elif m_i and len(m_i.group(1)) >= 1:
                    stem = m_i.group(1).lower()
                    role = "ROLE_IOBJ"
                    amp = 0.85
                elif m_g and len(m_g.group(1)) >= 1:
                    stem = m_g.group(1).lower()
                    role = "ROLE_MOD"
                    amp = 0.72
                elif idx == len(raw_toks) - 1:
                    role = "ROLE_PRED"
                    amp = 0.92
            elif has_ja:
                m_s = _JA_SUBJ_RE.match(tk)
                m_o = _JA_OBJ_RE.match(tk)
                m_i = _JA_IOBJ_RE.match(tk)
                m_g = _JA_GEN_RE.match(tk)
                if m_s and len(m_s.group(1)) >= 1:
                    stem = m_s.group(1).lower()
                    role = "ROLE_SUBJ"
                    amp = 0.95
                elif m_o and len(m_o.group(1)) >= 1:
                    stem = m_o.group(1).lower()
                    role = "ROLE_OBJ"
                    amp = 0.95
                elif m_i and len(m_i.group(1)) >= 1:
                    stem = m_i.group(1).lower()
                    role = "ROLE_IOBJ"
                    amp = 0.85
                elif m_g and len(m_g.group(1)) >= 1:
                    stem = m_g.group(1).lower()
                    role = "ROLE_MOD"
                    amp = 0.72
                elif idx == len(raw_toks) - 1:
                    role = "ROLE_PRED"
                    amp = 0.92
            else:
                if svo_verb_idx != -1:
                    if tl in ("the", "a", "an", "el", "la", "los", "las", "le", "les", "der", "die", "das", "o", "il"):
                        role = "ROLE_ART"
                        amp = 0.08
                    elif idx < svo_verb_idx:
                        role = "ROLE_SUBJ"
                        amp = 0.95
                    elif idx == svo_verb_idx:
                        role = "ROLE_PRED"
                        amp = 0.78
                    elif tl not in _EN_PREP_OBJ:
                        role = "ROLE_OBJ"
                        amp = 0.95

            if re.fullmatch(r"\d+(?:\.\d+)?", tl):
                role = "ROLE_NUM"
                amp = 0.88

            out.append((stem, role, amp))
        return out

    def _stem_wave(self, stem: str) -> np.ndarray:
        """어근 복소 파동 + UTF-8 자모/서브워드 스펙트럼(len>=3, UNK=0%) + 유의어(+0.45)/반의어 180° ANC(-0.48) 보강 (O(1) 캐시)."""
        cached = self._stem_cache.get(stem)
        if cached is not None:
            return cached
        w = _det_unit_complex_wave(stem, self.wave_dim).copy()
        if stem != "NEG_OP" and len(stem) >= 3:
            ngs = _subword_ngrams(stem)
            if ngs:
                sub = np.zeros(self.wave_dim, dtype=np.complex64)
                for ng in ngs:
                    sub += _det_unit_complex_wave(ng, self.wave_dim)
                if float(np.linalg.norm(sub)) > 1e-6:
                    w = np.float32(0.80) * w + np.float32(0.20) * _c_norm(sub)
        if self.synonym_lexicon is not None and len(stem) >= 2 and stem != "NEG_OP":
            try:
                # Step 13 Phase 4 결정성 고정: PYTHONHASHSEED 프로세스 변동에 따른 set 슬라이싱 위상 교란 원천 차단!
                syns = sorted(
                    {str(s).strip().lower() for s in self.synonym_lexicon.get_synonyms(stem) if s and str(s).strip().lower() != stem}
                )[:5]
                if syns:
                    ss = np.zeros(self.wave_dim, dtype=np.complex64)
                    for s in syns:
                        ss += _det_unit_complex_wave(s, self.wave_dim)
                    if float(np.linalg.norm(ss)) > 1e-6:
                        w = w + np.float32(0.45) * _c_norm(ss)
                ants = sorted(
                    {str(a).strip().lower() for a in self.synonym_lexicon.get_antonyms(stem) if a and str(a).strip().lower() != stem}
                )[:4]
                if ants:
                    aa = np.zeros(self.wave_dim, dtype=np.complex64)
                    for a in ants:
                        aa += _det_unit_complex_wave(a, self.wave_dim)
                    if float(np.linalg.norm(aa)) > 1e-6:
                        w = w - np.float32(0.48) * _c_norm(aa)
            except Exception:
                pass
        res = _c_norm(w)
        if len(self._stem_cache) < 32768:
            self._stem_cache[stem] = res
        return res

    def project_text_with_parsed(
        self,
        text: str,
        max_len: Optional[int] = None,
    ) -> Tuple[WaveFieldFrame, List[Tuple[str, str, float]]]:
        """자연어/수식/코드 문장을 `L0` 역할-위상 결합 복소 파동장 `(L, D)`로 1회 토크나이징 + 직투영한다."""
        parsed = self._tokenize_with_roles(text, max_len=max_len)
        L = len(parsed)
        stems = [p[0] for p in parsed]
        roles = [p[1] for p in parsed]
        raw_amps = np.fromiter((p[2] for p in parsed), dtype=np.float32, count=L)

        base_mat = np.stack([self._stem_wave(s) for s in stems], axis=0).astype(np.complex64)
        token_hash_ids: Optional[np.ndarray] = None
        if self.clean_l0 or self.lex_table is not None:
            nb = self.lex_buckets
            token_hash_ids = np.asarray([_stem_hash_pair(s, nb) for s in stems], dtype=np.int32)
            if self.lex_table is not None and self.lex_proj is not None and abs(float(self.lex_alpha)) >= 1e-8:
                h_sum = (self.lex_table[token_hash_ids[:, 0]] + self.lex_table[token_hash_ids[:, 1]]).astype(np.complex64)
                lex_delta = (h_sum @ self.lex_proj).astype(np.complex64)
                base_mat = _c_norm(base_mat + np.float32(self.lex_alpha) * lex_delta, axis=-1)
        rot_mat = np.stack([_det_phase_rotor(r, self.wave_dim) for r in roles], axis=0).astype(np.complex64)
        pos_mat = self._pos_rot_matrix(L)

        amps_q = _quantize_d193_log_amplitude(raw_amps, levels=24)
        # Prism-Field 2.0: 전역 b_sign 패리티 폭탄 제거(`disable_global_bsign=True` → 1.0 고정, 국소 ROLE_NEG + 양방향 SD 처리!)
        if self.disable_global_bsign:
            b_sign = 1.0
        else:
            neg_cnt = sum(1 for r in roles if r == "ROLE_NEG")
            b_sign = 1.0 - 2.0 * float(neg_cnt & 1)

        amp_eff = (raw_amps * amps_q)[:, None]
        bare = (base_mat * amp_eff).astype(np.complex64)
        seq = (bare * rot_mat * pos_mat * self._mod_rotors["text"][None, :]).astype(np.complex64)
        seq_mean = np.mean(seq, axis=0)
        trend = _c_norm(seq_mean)
        osc = _c_norm(np.mean(seq - seq_mean[None, :], axis=0) if L > 1 else seq[0])
        frame = WaveFieldFrame(
            modality="text",
            seq_waves=seq,
            trend_wave=trend,
            osc_wave=osc,
            d193_amplitudes=amps_q,
            bare_waves=bare,
            boundary_phase_sign=b_sign,
            role_summary=list(zip(stems, roles)),
            token_hash_ids=token_hash_ids,
        )
        return frame, parsed

    def project_text(self, text: str, max_len: Optional[int] = None) -> WaveFieldFrame:
        """자연어/수식/코드 문장을 `L0` 역할-위상 결합 복소 파동장 `(L, D)`로 무분기 행렬 직투영한다."""
        frame, _ = self.project_text_with_parsed(text, max_len=max_len)
        return frame

    def project_signal_1d(self, signal: Sequence[float]) -> WaveFieldFrame:
        """연속 1D 디지털 신호(음향·곡선·센서)를 값=파고(`D193`), 주기=파형(`D179` 추세+진동 FFT) 복소 파동장으로 직투영."""
        x = np.asarray(signal, dtype=np.float32).ravel()
        if x.size < 4:
            x = np.pad(x, (0, max(0, 4 - x.size)))
        # D179: 매끄러운 추세(이동평균) + 주기 진동 성분 분리
        win = max(2, min(7, x.size // 4))
        kernel = np.ones(win, dtype=np.float32) / float(win)
        trend_sig = np.convolve(x, kernel, mode="same")
        osc_sig = x - trend_sig

        # L개 시간 프레임으로 분할 (고정 16 상한 제거 — 입력 신호 해상도 그대로 가변 수용!)
        L = max(4, min(max(self.max_seq_len, 64), x.size // 2))
        chunks = np.array_split(x, L)
        seq = np.zeros((L, self.wave_dim), dtype=np.complex64)
        raw_amps = np.zeros(L, dtype=np.float32)
        for t, ch in enumerate(chunks):
            spec = np.fft.fft(ch, n=self.wave_dim).astype(np.complex64)
            energy = float(np.sqrt(np.mean(ch * ch)) + 1e-6)
            raw_amps[t] = energy
            pos_rot = np.exp(1j * self.pos_omega * np.float32(t / float(L))).astype(np.complex64)
            seq[t] = _c_norm(spec) * pos_rot

        amps_q = _quantize_d193_log_amplitude(raw_amps, levels=24)
        seq = seq * amps_q[:, None] * self._mod_rotors["signal_1d"][None, :]
        trend_w = _c_norm(np.fft.fft(trend_sig, n=self.wave_dim).astype(np.complex64))
        osc_w = _c_norm(np.fft.fft(osc_sig, n=self.wave_dim).astype(np.complex64))
        return WaveFieldFrame(
            modality="signal_1d",
            seq_waves=seq,
            trend_wave=trend_w,
            osc_wave=osc_w,
            d193_amplitudes=amps_q,
        )

    def project_grid_2d(self, grid: Sequence[Sequence[float]]) -> WaveFieldFrame:
        """2D 시각·좌표 격자를 2D FFT 공간 주파수 + 행/열 파동 스캔으로 `L0` 복소 파동장에 직투영."""
        g = np.asarray(grid, dtype=np.float32)
        if g.ndim != 2 or g.size == 0:
            g = np.zeros((4, 4), dtype=np.float32)
        H, W = g.shape
        # 고정 16행 상한 제거 — 시각/도트 격자 높이 그대로 가변 수용!
        L = max(1, min(max(self.max_seq_len, 64), H))
        row_groups = [rg for rg in np.array_split(g, L, axis=0) if rg.size > 0]
        L = len(row_groups)
        seq = np.zeros((L, self.wave_dim), dtype=np.complex64)
        raw_amps = np.zeros(L, dtype=np.float32)
        for t, rg in enumerate(row_groups):
            flat = rg.ravel()
            spec = np.fft.fft(flat, n=self.wave_dim).astype(np.complex64)
            raw_amps[t] = float(np.sqrt(np.mean(flat * flat)) + 1e-6)
            pos_rot = np.exp(1j * self.pos_omega * np.float32(t / float(L))).astype(np.complex64)
            seq[t] = _c_norm(spec) * pos_rot

        amps_q = _quantize_d193_log_amplitude(raw_amps, levels=24)
        seq = seq * amps_q[:, None] * self._mod_rotors["grid_2d"][None, :]
        f2d = np.fft.fft2(g)
        low = f2d[: max(1, H // 2), : max(1, W // 2)].ravel()
        high = f2d[max(1, H // 2) :, :].ravel()
        trend_w = _c_norm(np.fft.fft(np.abs(low), n=self.wave_dim).astype(np.complex64))
        osc_w = _c_norm(np.fft.fft(np.abs(high) if high.size else np.abs(low), n=self.wave_dim).astype(np.complex64))
        return WaveFieldFrame(
            modality="grid_2d",
            seq_waves=seq,
            trend_wave=trend_w,
            osc_wave=osc_w,
            d193_amplitudes=amps_q,
        )


# ----------------------------------------------------------------------
# 2. 광학 시간 반사 양방향 파동 혼합기 (`OpticalTimeReflectionWaveMixer`, 5rDm9etscUM)
# ----------------------------------------------------------------------


class OpticalTimeReflectionWaveMixer:
    """`0% Attention · 0% Softmax` 순방향 FFT 파동 + 시간 반사(Time Reflection) 역재생 켤레 파동 혼합기.

    물리 원리 (`Technion & Penn State, Science` · `Moussa & Alù, Nature Physics`):
      - **순방향 파동 (`Ψ_fwd`)**: 시간 순으로 전파되는 인과 지수 감쇠 파동 (`O(L log L)`).
      - **시간 반사 파동 (`Ψ_refl`)**: 문장 종결 순간(`t=T`) 매질 굴절률 급변으로 발생하는 **역시간 켤레 파동**:
          1) 공간 파수(`k`, 어근·개념 패턴) 보존,
          2) 시간 역재생(`T - t`)으로 문장 끝 부정/결론을 문두까지 즉시 역전파,
          3) 주파수 천이(`e^{i Δω · t}`)로 순방향 파동과 직교 채널 유지,
          4) **위상 켤레 교차 간섭(`Ψ_fwd * conj(Ψ_refl)`)** 으로 방해 잡음 상쇄 및 원인 발원지 자가 초점 수렴!
    """

    def __init__(
        self,
        wave_dim: int = 64,
        decay_fwd: float = 0.72,
        decay_refl: float = 0.76,
        freq_shift: float = 0.45,
        *,
        decay_long: float = 0.0,
        mix_weights: Tuple[float, float, float, float] = (0.34, 0.22, 0.22, 0.72),
    ) -> None:
        self.wave_dim = int(wave_dim)
        self.decay_fwd = float(decay_fwd)
        self.decay_refl = float(decay_refl)
        self.decay_long = float(decay_long)
        self.mix_weights: Tuple[float, float, float, float] = (
            float(mix_weights[0]),
            float(mix_weights[1]),
            float(mix_weights[2]),
            float(mix_weights[3]),
        )
        self.is_v2: bool = bool(
            self.decay_long > 1e-6
            or any(abs(a - b) > 1e-4 for a, b in zip(self.mix_weights, (0.34, 0.22, 0.22, 0.72)))
        )
        # 시간 반사 시 반송파 주파수 천이 Δω (채널마다 미세 분산 → 광대역 시간 결정 효과)
        self.delta_omega = np.linspace(freq_shift * 0.6, freq_shift * 1.4, self.wave_dim, dtype=np.float32)

    def _build_kernel(self, L: int, decay: float) -> np.ndarray:
        """단일 감쇠(v1: L1 정규화) 또는 이중 시간척도 감쇠(v2: Parseval L2 에너지 보존 정규화) 복소 파동 커널."""
        tau = np.arange(L, dtype=np.float32)
        if self.decay_long > 1e-6:
            mag = np.float32(0.5) * (decay ** tau) + np.float32(0.5) * (self.decay_long ** tau)
            kern = (mag * np.exp(1j * 0.35 * tau)).astype(np.complex64)
            # Parseval L2 에너지 정규화: 장거리 커널(decay_long=0.94)에서도 ||psi_fwd|| ≈ ||X|| 보존!
            return kern / np.float32(math.sqrt(float(np.sum(mag * mag))) + 1e-8)
        mag = decay ** tau
        kern = (mag * np.exp(1j * 0.35 * tau)).astype(np.complex64)
        return kern / np.float32(float(np.sum(np.abs(kern))) + 1e-8)

    def _causal_wave_propagate(self, X: np.ndarray, decay: float) -> np.ndarray:
        """`O(L log L)` FFT 장거리 인과 합성곱 (0% Attention · 최대전력 모드 cuFFT 자동 오프로드!)."""
        L, D = X.shape
        if L <= 1:
            return X.copy()
        n_fft = 1 << int(math.ceil(math.log2(2 * L)))
        kern = self._build_kernel(L, decay)
        K_f = np.fft.fft(kern, n=n_fft).astype(np.complex64)[:, None]
        return get_compute_backend().complex_fft_convolve(X, K_f, n_fft)

    def forward_only(self, X: np.ndarray) -> np.ndarray:
        """대조군(절제 실험용): 시간 반사 없이 순방향 인과 파동만 전파한다."""
        return self._causal_wave_propagate(X, self.decay_fwd)

    def time_reflect(self, X: np.ndarray) -> np.ndarray:
        """시간 경계(`t=T`) 굴절률 급변 → 역재생 켤레 파동 + `Δω` 주파수 천이."""
        L = X.shape[0]
        if L <= 1:
            return np.conj(X).astype(np.complex64)
        # 1) 시간 역전(`X[::-1]`) + 위상 켤레(`conj`) → 역방향 전파 후 원 시간축 복원
        X_rev_conj = np.conj(X[::-1]).astype(np.complex64)
        refl_prop = self._causal_wave_propagate(X_rev_conj, self.decay_refl)[::-1]
        # 2) 시간 반사 고유 특성: 공간 파수 k 보존 + 시간 주파수 천이 `exp(i Δω t)`
        t_idx = np.arange(L, dtype=np.float32)[:, None] / max(1.0, float(L))
        d_in = int(X.shape[-1])
        shift = np.exp(1j * t_idx * self.delta_omega[None, :d_in]).astype(np.complex64)
        return (refl_prop * shift).astype(np.complex64)

    def mix(
        self,
        X: np.ndarray,
        bare_waves: Optional[np.ndarray] = None,
        boundary_phase_sign: float = 1.0,
        gate_fwd: Optional[np.ndarray] = None,
        gate_refl: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """순방향 파동(`Ψ_fwd`) + 시간 반사 역재생 파동(`Ψ_refl`, 고정단 부정 시 `e^{iπ}` 위상 반전!) + 광학 위상 기울기 전류(`J = Im(ψ* ∇ψ)`) 통합."""
        psi_fwd = self.forward_only(X)
        psi_refl = self.time_reflect(X)
        if gate_fwd is not None:
            psi_fwd = (psi_fwd * gate_fwd[None, :]).astype(np.complex64)
        if gate_refl is not None:
            psi_refl = (psi_refl * gate_refl[None, :]).astype(np.complex64)
        # 물리적 확률/포인팅 위상 기울기 흐름 `J[t] = 2i · Σ_{d=1..2} w_d Im(ψ_bare[t] · conj(ψ_bare[t+d]))`:
        # 미학습 OOD 단어 A, B의 순서가 A→B 에서 B→A 로 뒤집히면 `Im(ψ_A · conj(ψ_B))` 의 부호가 정확히 180°(-1) 반전된다!
        src_b = bare_waves if (bare_waves is not None and bare_waves.shape == X.shape) else X
        L = src_b.shape[0]
        j_grad = np.zeros_like(X)
        if L >= 2:
            # 직인접(d=1) 및 2-칸(d=2, 영어 SVO A-verb-B 포착!) 순수 반대칭 위상 기울기 흐름 (임의 마트료시카 슬라이스 차원 D 정합!)
            sqrt_d_in = np.float32(math.sqrt(float(X.shape[-1])))
            p1 = sqrt_d_in * (src_b[:-1] * np.conj(src_b[1:]))
            j1 = (p1 - np.conj(p1)).astype(np.complex64)  # 2i · Im(ψ[t]·ψ*[t+1])
            j_grad[:-1] += 0.65 * j1
            j_grad[1:] += 0.35 * j1
            if L >= 3:
                p2 = sqrt_d_in * (src_b[:-2] * np.conj(src_b[2:]))
                j2 = (p2 - np.conj(p2)).astype(np.complex64)
                j_grad[:-2] += 0.55 * j2
                j_grad[2:] += 0.30 * j2
        # 고정단 반사(`ROLE_NEG`, boundary_phase_sign = -1.0 = e^{iπ}): 시간 반사파와 방향 흐름 전체를 180° 위상 반전!
        sgn = np.float32(boundary_phase_sign)
        wx, wf, wr, wj = self.mix_weights
        mixed = (
            (np.float32(wx) * sgn) * X
            + (np.float32(wf) * sgn) * psi_fwd
            + (np.float32(wr) * sgn) * psi_refl
            + (np.float32(wj) * sgn) * _phase_gated_nonlin(j_grad)
        ).astype(np.complex64)
        return mixed, psi_fwd, psi_refl

    def mix_packed(
        self,
        X_packed: np.ndarray,
        offsets: np.ndarray,
        b_signs: np.ndarray,
        *,
        bare_packed: Optional[np.ndarray] = None,
        gate_fwd: Optional[np.ndarray] = None,
        gate_refl: Optional[np.ndarray] = None,
        use_time_reflection: bool = True,
    ) -> np.ndarray:
        """패딩 낭비 `0%` CSR 압축 `(total_tokens, D)` 광학 시간 반사 + 포인팅 `J_grad` 혼합기.

        - 네이티브 Rust 코어(`helix_core_rs.dll`/`.so`) 가용 시: 단일 C-ABI `rustfft` + 삼각 점화 SIMD 실행.
        - 미가용 시: 동일 길이 버킷 무패딩 배치 FFT (L2/L3 캐시 상주, 28MB 캐시 스래싱 0%!) 로 투명 폴백.
        - 순차 `mix()` 와 `< 1e-5` 비트 동등성 보장!
        """
        D_in = int(X_packed.shape[1])
        d_omega_act = self.delta_omega[:D_in]
        backend = get_compute_backend()
        # Prism-Field 2.0 (`is_v2`): 이중 감쇠 + 균형 가중치(0.40/0.26/0.26/0.22)는 구 ABI 8090 상수 대신 정확 벡터화 경로 사용!
        if backend.use_rust() and (not self.is_v2):
            return get_rust_core().optical_mix_packed(
                X_packed,
                offsets,
                b_signs,
                d_omega_act,
                self.decay_fwd,
                self.decay_refl,
                bare_packed=bare_packed,
                gate_fwd=gate_fwd,
                gate_refl=gate_refl,
                use_time_reflection=use_time_reflection,
            )

        X_c = np.asarray(X_packed, dtype=np.complex64)
        off_arr = np.asarray(offsets, dtype=np.int32)
        sgn_arr = np.asarray(b_signs, dtype=np.float32)
        B = int(off_arr.shape[0] - 1)
        D = int(X_c.shape[1])
        out = np.empty_like(X_c)

        # 동일 길이 시퀀스끼리 묶어 0% 패딩 · L2/L3 캐시 친화적 무분기 배치 FFT 실행!
        groups: Dict[int, List[int]] = {}
        for b in range(B):
            lb = int(off_arr[b + 1] - off_arr[b])
            if lb > 0:
                groups.setdefault(lb, []).append(b)

        sqrt_d = np.float32(math.sqrt(float(D)))
        for lb, idxs in groups.items():
            # 미니배치 16개 제한으로 complex128 FFT 작업 버퍼를 2MB 미만 캐시 안에 가둠!
            for c0 in range(0, len(idxs), 16):
                chunk = idxs[c0 : c0 + 16]
                G = len(chunk)
                x_g = np.empty((G, lb, D), dtype=np.complex64)
                bare_g = np.empty((G, lb, D), dtype=np.complex64) if (bare_packed is not None) else None
                sgn_g = np.empty((G, 1, 1), dtype=np.float32)
                for gi, b in enumerate(chunk):
                    s0, s1 = int(off_arr[b]), int(off_arr[b + 1])
                    x_g[gi] = X_c[s0:s1]
                    if bare_g is not None and bare_packed is not None:
                        bare_g[gi] = bare_packed[s0:s1]
                    sgn_g[gi, 0, 0] = sgn_arr[b]

                wx_f, wf_f, wr_f, wj_f = (np.float32(v) for v in self.mix_weights)
                if lb == 1:
                    if not use_time_reflection:
                        res_g = x_g
                    else:
                        pf = x_g if gate_fwd is None else (x_g * gate_fwd[None, None, :]).astype(np.complex64)
                        pr = np.conj(x_g).astype(np.complex64)
                        if gate_refl is not None:
                            pr = (pr * gate_refl[None, None, :]).astype(np.complex64)
                        res_g = (sgn_g * (wx_f * x_g + wf_f * pf + wr_f * pr)).astype(np.complex64)
                else:
                    n_fft = 1 << int(math.ceil(math.log2(2 * lb)))
                    kf_raw = self._build_kernel(lb, self.decay_fwd)
                    Kf = np.fft.fft(kf_raw, n=n_fft).astype(np.complex64)[None, :, None]
                    psi_fwd = np.fft.ifft(np.fft.fft(x_g, n=n_fft, axis=1) * Kf, axis=1)[:, :lb, :].astype(np.complex64)
                    if not use_time_reflection:
                        res_g = psi_fwd
                    else:
                        x_rc = np.conj(x_g[:, ::-1, :]).astype(np.complex64)
                        kr_raw = self._build_kernel(lb, self.decay_refl)
                        Kr = np.fft.fft(kr_raw, n=n_fft).astype(np.complex64)[None, :, None]
                        refl_p = np.fft.ifft(np.fft.fft(x_rc, n=n_fft, axis=1) * Kr, axis=1)[:, :lb, :].astype(np.complex64)[:, ::-1, :]
                        t_rel = (np.arange(lb, dtype=np.float32)[:, None] / np.float32(lb))
                        shift = np.exp(1j * t_rel * d_omega_act[None, :]).astype(np.complex64)[None, :, :]
                        psi_refl = (refl_p * shift).astype(np.complex64)
                        if gate_fwd is not None:
                            psi_fwd = (psi_fwd * gate_fwd[None, None, :]).astype(np.complex64)
                        if gate_refl is not None:
                            psi_refl = (psi_refl * gate_refl[None, None, :]).astype(np.complex64)

                        src_b = bare_g if bare_g is not None else x_g
                        j_grad = np.zeros_like(x_g)
                        p1 = sqrt_d * (src_b[:, :-1, :] * np.conj(src_b[:, 1:, :]))
                        j1 = (p1 - np.conj(p1)).astype(np.complex64)
                        j_grad[:, :-1, :] += np.float32(0.65) * j1
                        j_grad[:, 1:, :] += np.float32(0.35) * j1
                        if lb >= 3:
                            p2 = sqrt_d * (src_b[:, :-2, :] * np.conj(src_b[:, 2:, :]))
                            j2 = (p2 - np.conj(p2)).astype(np.complex64)
                            j_grad[:, :-2, :] += np.float32(0.55) * j2
                            j_grad[:, 2:, :] += np.float32(0.30) * j2
                        res_g = (
                            sgn_g
                            * (
                                wx_f * x_g
                                + wf_f * psi_fwd
                                + wr_f * psi_refl
                                + wj_f * _phase_gated_nonlin(j_grad)
                            )
                        ).astype(np.complex64)

                for gi, b in enumerate(chunk):
                    s0, s1 = int(off_arr[b]), int(off_arr[b + 1])
                    out[s0:s1] = res_g[gi]

        return out


# ----------------------------------------------------------------------
# 2B. Step 16 (`v12.0`): 선택적 광학-델타 파동 혼합기 (`SelectiveOpticalDeltaLayer`)
#     Mamba 선택적 복소 감쇠 λ_t(x_t) + RWKV-7 복소 하우스홀더-델타 2D 상태 + 다미 양방향 시간반사
# ----------------------------------------------------------------------


def _sigmoid_f32(x: np.ndarray) -> np.ndarray:
    xc = np.clip(np.asarray(x, dtype=np.float32), np.float32(-12.0), np.float32(12.0))
    return (np.float32(1.0) / (np.float32(1.0) + np.exp(-xc))).astype(np.float32)


class SelectiveOpticalDeltaLayer:
    """`0% Attention · 0% Softmax` Mamba × RWKV-7 × Helix 시간반사 2D 멀티헤드 복소 상태 계층.

    수학적 불변량:
      - **RWKV 토큰 시프트**: `x̃_t = μ ⊙ x_t + (1 - μ) ⊙ x_{t-1}` (`O(D)` 국소 어구 결합)
      - **Mamba 입력 의존 선택적 복소 감쇠**: `λ_t(x_t) = ρ_t · exp(i ω_t)`, `ρ_t ∈ (0.25, 0.98)`
      - **RWKV-7 복소 하우스홀더-델타 2D 상태 (`S_t ∈ ℂ^{d_h×d_h}`, `||k_t||=1`, `β_t ∈ (0,1)`)**:
        `S_t = λ_t (S_{t-1} - β_t (S_{t-1} k_t) k_t^H) + η_t v_t k_t^H`
        → `S_t k_t = λ_t (1 - β_t) S_{t-1} k_t + η_t v_t` (수축 사상 보장 · 직교 키 간섭 `0%`!)
      - **Helix 양방향 시간 반사**: 역방향(`t = L-1 → 0`) 위상 켤레 델타 전파로 SOV 부정·문말 예외절 역추적!
      - **마트료시카 헤드 슬라이싱**: `max_scale(16H × 32×32)` ↔ `standard(8H × 32×32)` 단일 가중치 무손실 공유!
    """

    def __init__(
        self,
        wave_dim: int,
        head_dim: int = 32,
        seed: int = 42,
        init_alpha: float = 0.16,
        bwd_weight: float = 1.0,
        *,
        rho_min: float = 0.25,
        rho_span: float = 0.73,
    ) -> None:
        self.wave_dim = int(wave_dim)
        self.head_dim = int(head_dim)
        if self.wave_dim % self.head_dim != 0:
            self.head_dim = 16 if (self.wave_dim % 16 == 0) else max(1, math.gcd(self.wave_dim, 32))
        self.n_heads = self.wave_dim // self.head_dim
        self.alpha: float = float(init_alpha)
        self.bwd_weight: float = float(bwd_weight)
        self.rho_min: float = float(rho_min)
        self.rho_span: float = float(rho_span)

        rng = np.random.default_rng(seed)
        dh = self.head_dim
        nh = self.n_heads
        scale = 0.14 / math.sqrt(float(max(1, dh)))
        eye = np.eye(dh, dtype=np.complex64)[None, :, :]

        def _init_proj() -> np.ndarray:
            noise = scale * (rng.standard_normal((nh, dh, dh)) + 1j * rng.standard_normal((nh, dh, dh)))
            return (np.float32(0.86) * eye + noise).astype(np.complex64)

        def _init_gate() -> np.ndarray:
            gs = 0.25 / math.sqrt(float(max(1, dh)))
            return (gs * (rng.standard_normal((nh, dh)) + 1j * rng.standard_normal((nh, dh)))).astype(np.complex64)

        self.mu_shift: np.ndarray = np.full((self.wave_dim,), 0.85, dtype=np.float32)
        self.W_q: np.ndarray = _init_proj()
        self.W_k: np.ndarray = _init_proj()
        self.W_v: np.ndarray = _init_proj()
        self.W_out: np.ndarray = _init_proj()

        self.g_decay_fwd: np.ndarray = _init_gate()
        self.b_decay_fwd: np.ndarray = np.full((nh,), 1.0, dtype=np.float32)
        self.g_omega_fwd: np.ndarray = _init_gate()
        self.b_omega_fwd: np.ndarray = np.full((nh,), 0.30, dtype=np.float32)
        self.g_beta_fwd: np.ndarray = _init_gate()
        self.b_beta_fwd: np.ndarray = np.full((nh,), -0.75, dtype=np.float32)
        self.g_eta_fwd: np.ndarray = _init_gate()
        self.b_eta_fwd: np.ndarray = np.full((nh,), 0.40, dtype=np.float32)

        self.g_decay_bwd: np.ndarray = _init_gate()
        self.b_decay_bwd: np.ndarray = np.full((nh,), 1.0, dtype=np.float32)
        self.g_omega_bwd: np.ndarray = _init_gate()
        self.b_omega_bwd: np.ndarray = np.full((nh,), -0.35, dtype=np.float32)
        self.g_beta_bwd: np.ndarray = _init_gate()
        self.b_beta_bwd: np.ndarray = np.full((nh,), -0.75, dtype=np.float32)
        self.g_eta_bwd: np.ndarray = _init_gate()
        self.b_eta_bwd: np.ndarray = np.full((nh,), 0.40, dtype=np.float32)

    def init_multiscale_halflives(self, min_hl: float = 4.0, max_hl: float = 320.0) -> None:
        """Step 29 (`Prism-Field 2.0`): 마트료시카 균형 로그-옥타브 다중 기억 반감기(4 ~ 320토큰)로 헤드별 감쇠 바이어스를 초기화한다.

        - Standard(앞 12헤드)와 Max-Scale(전체 32헤드) 모두 단기(4~16)·중기(32~64)·장기(128~320토큰) 헤드를 고르게 보유!
        """
        nh = self.n_heads
        # 8개 로그-옥타브 반감기 순환 배치 → 어떤 마트료시카 접두사(8H/12H/16H/32H)에서도 전 시간척도 100% 커버!
        oct_hls = np.geomspace(float(min_hl), float(max_hl), num=8)
        b_vals = np.zeros((nh,), dtype=np.float32)
        for h_i in range(nh):
            hl = float(oct_hls[h_i % len(oct_hls)])
            target_rho = math.exp(-math.log(2.0) / max(1.0, hl))
            # rho = rho_min + rho_span * sigmoid(b) -> b = logit((target_rho - rho_min) / rho_span)
            p = (target_rho - self.rho_min) / max(1e-6, self.rho_span)
            p = max(1e-4, min(1.0 - 1e-4, p))
            b_vals[h_i] = float(math.log(p / (1.0 - p)))
        self.b_decay_fwd = b_vals.copy()
        self.b_decay_bwd = b_vals.copy()

    @staticmethod
    def _real_dot_heads(xh: np.ndarray, g: np.ndarray) -> np.ndarray:
        return np.sum(xh.real * g.real[None, :, :] + xh.imag * g.imag[None, :, :], axis=-1).astype(np.float32)

    def forward_packed(self, x_packed: np.ndarray, offsets: np.ndarray) -> np.ndarray:
        """CSR 압축 시퀀스 `(total_tokens, d_act)`에 양방향 선택적 광학-델타 2D 상태 변환을 적용한다."""
        x_c = np.asarray(x_packed, dtype=np.complex64)
        off = np.asarray(offsets, dtype=np.int32)
        total_tokens, d_act = x_c.shape
        dh = self.head_dim
        if total_tokens == 0 or d_act < dh or (d_act % dh != 0):
            return x_c
        h_act = d_act // dh
        b_sz = int(off.shape[0] - 1)

        # 1) RWKV 토큰 시프트 (CSR 경계 존중!)
        x_prev = np.zeros_like(x_c)
        for b in range(b_sz):
            s0, s1 = int(off[b]), int(off[b + 1])
            if s1 - s0 > 1:
                x_prev[s0 + 1 : s1] = x_c[s0 : s1 - 1]
        mu = self.mu_shift[:d_act]
        x_tilde = (mu[None, :] * x_c + (np.float32(1.0) - mu[None, :]) * x_prev).astype(np.complex64)

        # 2) 헤드별 Q, K, V 투영 (`||Q|| = ||K|| = 1`, `V = phase_gate(...)`)
        xh = x_tilde.reshape(total_tokens, h_act, dh)
        q_h = _c_norm(np.einsum("thd,hde->the", xh, self.W_q[:h_act]), axis=-1)
        k_h = _c_norm(np.einsum("thd,hde->the", xh, self.W_k[:h_act]), axis=-1)
        v_h = _phase_gated_nonlin(np.einsum("thd,hde->the", xh, self.W_v[:h_act]))

        # 3) Mamba 선택적 복소 감쇠 λ_t(x_t) + RWKV-7 델타 β_t + 입력 게이트 η_t (순방향 & 시간반사 역방향)
        r_min = np.float32(self.rho_min)
        r_spn = np.float32(self.rho_span)
        rho_f = (r_min + r_spn * _sigmoid_f32(self._real_dot_heads(xh, self.g_decay_fwd[:h_act]) + self.b_decay_fwd[:h_act][None, :])).astype(np.float32)
        omg_f = (self.b_omega_fwd[:h_act][None, :] + np.float32(0.50) * np.tanh(self._real_dot_heads(xh, self.g_omega_fwd[:h_act]))).astype(np.float32)
        lam_f = (rho_f * np.exp(1j * omg_f)).astype(np.complex64)
        beta_f = _sigmoid_f32(self._real_dot_heads(xh, self.g_beta_fwd[:h_act]) + self.b_beta_fwd[:h_act][None, :])
        eta_f = _sigmoid_f32(self._real_dot_heads(xh, self.g_eta_fwd[:h_act]) + self.b_eta_fwd[:h_act][None, :])

        rho_b = (r_min + r_spn * _sigmoid_f32(self._real_dot_heads(xh, self.g_decay_bwd[:h_act]) + self.b_decay_bwd[:h_act][None, :])).astype(np.float32)
        omg_b = (self.b_omega_bwd[:h_act][None, :] + np.float32(0.50) * np.tanh(self._real_dot_heads(xh, self.g_omega_bwd[:h_act]))).astype(np.float32)
        lam_b = (rho_b * np.exp(1j * omg_b)).astype(np.complex64)
        beta_b = _sigmoid_f32(self._real_dot_heads(xh, self.g_beta_bwd[:h_act]) + self.b_beta_bwd[:h_act][None, :])
        eta_b = _sigmoid_f32(self._real_dot_heads(xh, self.g_eta_bwd[:h_act]) + self.b_eta_bwd[:h_act][None, :])

        # 4) 선택적 복소 하우스홀더-델타 2D 상태 커널 (Rust ABI 8070 즉시 가속!)
        #    Step 17 (v12.1): 인과 순방향 전용(`bwd_weight <= 1e-6`) 시 역방향 패스 완전 생략 → 2배 고속 + 시간 대칭 덮어쓰기 상쇄 0%!
        backend = get_compute_backend()
        y_fwd = backend.selective_delta_packed(q_h, k_h, v_h, off, lam_f, beta_f, eta_f, reverse=False)
        bw = float(self.bwd_weight)
        if bw > 1e-6:
            y_bwd = backend.selective_delta_packed(q_h, k_h, v_h, off, lam_b, beta_b, eta_b, reverse=True)
            y_sum = (y_fwd + (y_bwd if abs(bw - 1.0) < 1e-6 else np.float32(bw) * y_bwd)).astype(np.complex64)
        else:
            y_sum = y_fwd.astype(np.complex64)
        y_mix = np.einsum("thd,hde->the", y_sum, self.W_out[:h_act]).reshape(total_tokens, d_act).astype(np.complex64)
        return backend.phase_gate_res_norm(x_c, y_mix, float(self.alpha))

    def forward_single(self, x_seq: np.ndarray) -> np.ndarray:
        off = np.array([0, int(x_seq.shape[0])], dtype=np.int32)
        return self.forward_packed(x_seq, off)

    def to_npz_dict(self, prefix: str) -> Dict[str, np.ndarray]:
        out = {
            f"{prefix}_head_dim": np.array([self.head_dim], dtype=np.int32),
            f"{prefix}_alpha": np.array([self.alpha], dtype=np.float32),
            f"{prefix}_bwd_weight": np.array([self.bwd_weight], dtype=np.float32),
            f"{prefix}_rho_min": np.array([self.rho_min], dtype=np.float32),
            f"{prefix}_rho_span": np.array([self.rho_span], dtype=np.float32),
            f"{prefix}_mu_shift": self.mu_shift.astype(np.float32),
            f"{prefix}_W_q": self.W_q.astype(np.complex64),
            f"{prefix}_W_k": self.W_k.astype(np.complex64),
            f"{prefix}_W_v": self.W_v.astype(np.complex64),
            f"{prefix}_W_out": self.W_out.astype(np.complex64),
            f"{prefix}_g_decay_fwd": self.g_decay_fwd.astype(np.complex64),
            f"{prefix}_b_decay_fwd": self.b_decay_fwd.astype(np.float32),
            f"{prefix}_g_omega_fwd": self.g_omega_fwd.astype(np.complex64),
            f"{prefix}_b_omega_fwd": self.b_omega_fwd.astype(np.float32),
            f"{prefix}_g_beta_fwd": self.g_beta_fwd.astype(np.complex64),
            f"{prefix}_b_beta_fwd": self.b_beta_fwd.astype(np.float32),
            f"{prefix}_g_eta_fwd": self.g_eta_fwd.astype(np.complex64),
            f"{prefix}_b_eta_fwd": self.b_eta_fwd.astype(np.float32),
            f"{prefix}_g_decay_bwd": self.g_decay_bwd.astype(np.complex64),
            f"{prefix}_b_decay_bwd": self.b_decay_bwd.astype(np.float32),
            f"{prefix}_g_omega_bwd": self.g_omega_bwd.astype(np.complex64),
            f"{prefix}_b_omega_bwd": self.b_omega_bwd.astype(np.float32),
            f"{prefix}_g_beta_bwd": self.g_beta_bwd.astype(np.complex64),
            f"{prefix}_b_beta_bwd": self.b_beta_bwd.astype(np.float32),
            f"{prefix}_g_eta_bwd": self.g_eta_bwd.astype(np.complex64),
            f"{prefix}_b_eta_bwd": self.b_eta_bwd.astype(np.float32),
        }
        return out

    @classmethod
    def from_npz_dict(cls, data: Any, prefix: str, wave_dim: int) -> "SelectiveOpticalDeltaLayer":
        hd = int(data[f"{prefix}_head_dim"][0]) if f"{prefix}_head_dim" in data else 32
        alpha = float(data[f"{prefix}_alpha"][0]) if f"{prefix}_alpha" in data else 0.16
        bw = float(data[f"{prefix}_bwd_weight"][0]) if f"{prefix}_bwd_weight" in data else 1.0
        r_min = float(data[f"{prefix}_rho_min"][0]) if f"{prefix}_rho_min" in data else 0.25
        r_spn = float(data[f"{prefix}_rho_span"][0]) if f"{prefix}_rho_span" in data else 0.73
        obj = cls(wave_dim=wave_dim, head_dim=hd, init_alpha=alpha, bwd_weight=bw, rho_min=r_min, rho_span=r_spn)
        obj.mu_shift = data[f"{prefix}_mu_shift"].astype(np.float32)
        obj.W_q = data[f"{prefix}_W_q"].astype(np.complex64)
        obj.W_k = data[f"{prefix}_W_k"].astype(np.complex64)
        obj.W_v = data[f"{prefix}_W_v"].astype(np.complex64)
        obj.W_out = data[f"{prefix}_W_out"].astype(np.complex64)
        for nm in (
            "g_decay_fwd", "g_omega_fwd", "g_beta_fwd", "g_eta_fwd",
            "g_decay_bwd", "g_omega_bwd", "g_beta_bwd", "g_eta_bwd",
        ):
            setattr(obj, nm, data[f"{prefix}_{nm}"].astype(np.complex64))
        for nm in (
            "b_decay_fwd", "b_omega_fwd", "b_beta_fwd", "b_eta_fwd",
            "b_decay_bwd", "b_omega_bwd", "b_beta_bwd", "b_eta_bwd",
        ):
            setattr(obj, nm, data[f"{prefix}_{nm}"].astype(np.float32))
        return obj


# ----------------------------------------------------------------------
# 3. 자동 반사실 생성기 (`0%` 시험 유출 — 임의 일반 문장 구조 변조)
# ----------------------------------------------------------------------


def generate_structural_counterfactuals(text: str) -> Dict[str, Optional[str]]:
    """임의 한·영·G20 14개 언어 일반 문장으로부터 0% 시험 유출 구조 반사실(역할치환·극성반전·인과역전)을 자동 생성한다."""
    s = str(text or "").strip()
    out: Dict[str, Optional[str]] = {"role_swap": None, "polarity_flip": None, "causal_reverse": None}

    # 1) 한국어 주어(이/가/은/는) ↔ 목적어(을/를) 역할 치환
    m_ko = re.search(r"([가-힣A-Za-z0-9]{1,14})(이|가|은|는)\s+([가-힣A-Za-z0-9]{1,14})(을|를)", s)
    if m_ko:
        a, pa, b, pb = m_ko.group(1), m_ko.group(2), m_ko.group(3), m_ko.group(4)
        if a != b:
            swapped = s[: m_ko.start()] + f"{b}{pa} {a}{pb}" + s[m_ko.end() :]
            out["role_swap"] = swapped
            if any(k in s for k in ("유발", "초래", "야기", "증가시키", "감소시키", "이끈다")):
                out["causal_reverse"] = swapped
    else:
        # 일본어 SOV 역할 치환 ("AはBを..." -> "BはAを...")
        m_ja = re.search(r"([\u3040-\u30FF\u4E00-\u9FFF]{1,10})(は|が)\s*([\u3040-\u30FF\u4E00-\u9FFF]{1,10})(を)", s)
        if m_ja and m_ja.group(1) != m_ja.group(3):
            a, pa, b, pb = m_ja.group(1), m_ja.group(2), m_ja.group(3), m_ja.group(4)
            swapped = s[: m_ja.start()] + f"{b}{pa}{a}{pb}" + s[m_ja.end() :]
            out["role_swap"] = swapped
            out["causal_reverse"] = swapped
        else:
            # 중국어 인과/동사 치환 ("A导致B" / "A增加B")
            m_zh = re.search(r"([\u4E00-\u9FFF]{2,6})(导致|引起|增加|减少|促进|抑制)([\u4E00-\u9FFF]{2,6})", s)
            if m_zh and m_zh.group(1) != m_zh.group(3):
                a, vb, b = m_zh.group(1), m_zh.group(2), m_zh.group(3)
                swapped = s[: m_zh.start()] + f"{b}{vb}{a}" + s[m_zh.end() :]
                out["role_swap"] = swapped
                out["causal_reverse"] = swapped
            else:
                # 영어 및 G20 유럽어/러시아어/인도네시아어 SVO 역할 치환
                m_en = re.search(
                    r"\b([A-Za-zÀ-ÖØ-öø-ÿ\u0400-\u04FF]{3,16})\s+"
                    r"(increases?|decreases?|causes?|triggers?|impeached|dissolved|blocks?|promotes?|reduces?|"
                    r"aumenta|causa|provoca|augmente|erhöht|verursacht|увеличивает|вызывает|menyebabkan)\s+"
                    r"(?:the\s+|el\s+|la\s+|le\s+|der\s+|die\s+|das\s+)?([A-Za-zÀ-ÖØ-öø-ÿ\u0400-\u04FF]{3,16})\b",
                    s,
                    flags=re.I,
                )
                if m_en:
                    a, vb, b = m_en.group(1), m_en.group(2), m_en.group(3)
                    if a.lower() != b.lower():
                        swapped = s[: m_en.start()] + f"{b} {vb} {a}" + s[m_en.end() :]
                        out["role_swap"] = swapped
                        out["causal_reverse"] = swapped

    # 2) 극성 반전 (한국어 · 영어 · G20 보편 부정 삽입/제거)
    if "않는다" in s:
        out["polarity_flip"] = s.replace("지 않는다", "다").replace("않는다", "한다")
    elif "했다" in s:
        out["polarity_flip"] = s.replace("했다", "하지 않았다")
    elif "한다" in s:
        out["polarity_flip"] = s.replace("한다", "하지 않는다")
    elif "된다" in s:
        out["polarity_flip"] = s.replace("된다", "되지 않는다")
    elif "시킨다" in s:
        out["polarity_flip"] = s.replace("시킨다", "시키지 않는다")
    elif "있다" in s and "없다" not in s:
        out["polarity_flip"] = s.replace("있다", "없다", 1)
    elif "이다" in s and "아니다" not in s:
        out["polarity_flip"] = s.replace("이다", "아니다", 1)
    elif "ない" in s:
        out["polarity_flip"] = s.replace("ない", "る", 1)
    elif "する" in s:
        out["polarity_flip"] = s.replace("する", "しない", 1)
    elif re.search(r"[\u4E00-\u9FFF]", s) and not re.search(r"[\u3040-\u30FF]", s):
        if "不" in s:
            out["polarity_flip"] = s.replace("不", "", 1)
        elif re.search(r"(导致|引起|增加|减少|促进|是)", s):
            out["polarity_flip"] = re.sub(r"(导致|引起|增加|减少|促进|是)", r"不\1", s, count=1)
    elif re.search(r"\bnot\b", s, flags=re.I):
        out["polarity_flip"] = re.sub(r"\b(?:does|do|did)\s+not\s+|\bnot\s+", "", s, count=1, flags=re.I)
    elif re.search(r"\b(increases?|decreases?|causes?|triggers?|promotes?|supports?|is|are|was|were)\b", s, flags=re.I):
        if re.search(r"\b(is|are|was|were)\b", s, flags=re.I):
            out["polarity_flip"] = re.sub(r"\b(is|are|was|were)\b", r"\1 not", s, count=1, flags=re.I)
        else:
            out["polarity_flip"] = re.sub(r"\b(increases?|decreases?|causes?|triggers?|promotes?|supports?)\b", r"does not \1", s, count=1, flags=re.I)
    elif re.search(r"\b(no|nicht|pas|não|non|не|tidak)\b", s, flags=re.I):
        out["polarity_flip"] = re.sub(r"\b(no|nicht|pas|não|non|не|tidak)\s+", "", s, count=1, flags=re.I)
    elif re.search(r"\b(aumenta|causa|provoca|augmente|erhöht|verursacht|увеличивает|вызывает|menyebabkan)\b", s, flags=re.I):
        lang_neg = "не " if re.search(r"[\u0400-\u04FF]", s) else ("tidak " if "menyebabkan" in s.lower() else ("nicht " if re.search(r"(erhöht|verursacht)", s, flags=re.I) else "no "))
        out["polarity_flip"] = re.sub(
            r"\b(aumenta|causa|provoca|augmente|erhöht|verursacht|увеличивает|вызывает|menyebabkan)\b",
            rf"{lang_neg}\1",
            s,
            count=1,
            flags=re.I,
        )

    return out


# ----------------------------------------------------------------------
# 4. `0% Attention · 0% Softmax` Signal-Wave JEPA 지각 피질 (`SignalWaveJEPACortex`)
# ----------------------------------------------------------------------


class SignalWaveJEPACortex:
    """`0% Attention · 0% Softmax` 복소 파동 JEPA 지각 피질 (순수 NumPy 학습·동결 추론 완비).

    구성:
      - `projector`: `UniversalSignalWaveProjector` (`text` · `signal_1d` · `grid_2d` 단일 파동장 직투영)
      - `mixer`: `OpticalTimeReflectionWaveMixer` (순방향 FFT + 시간 반사 역재생 켤레 파동)
      - `W1, b1, W2` (Context Encoder `E_θ`, 복소 선형 투영 + 위상 보존 진폭 게이트 + Born-Rule `|ψ|²` 풀링)
      - `W1_ema, b1_ema, W2_ema` (EMA Target Encoder `E_ξ`, stop-gradient)
      - `Wp, bp` (Latent Wave Predictor `P_φ` — 가려진 파동 문맥에서 추상 목표 파동 예측!)
      - 학습 완료 후 `freeze()` 호출 시 가중치 영구 잠금 → 런타임 **`0-BP` · `D139` 0% 변이** 보장!
    """

    def __init__(
        self,
        wave_dim: int = 64,
        n_layers: int = 1,
        max_seq_len: int = 48,
        seed: int = 42,
        synonym_lexicon: Any = None,
        *,
        std_dim: int = 0,
        std_layers: int = 0,
        n_doc_layers: int = 0,
        use_ffn: bool = False,
        single_boundary_neg: bool = False,
        has_selective_delta: bool = False,
        sd_head_dim: int = 32,
        use_sd_deep: bool = True,
        causal_doc_delta: bool = False,
        causal_final_mix: float = 0.38,
        has_unified_field: bool = False,
        uwf_scales: Optional[Sequence[float]] = None,
        uwf_couple_alpha: float = 0.0,
        uwf_adaptive_kernel: bool = False,
        uwf_causal_wavelet: bool = False,
        uwf_dc_ortho_gamma: float = 0.0,
        has_prism_dynamics: bool = False,
        mb_alpha: float = 0.0,
        mb_keep_ratio: float = 0.18,
        rubik_alpha: float = 0.0,
        has_deductive_bridge: bool = False,
        deductive_bridge_rank: int = 16,
        deductive_bridge_alpha: float = 0.28,
        causal_doc_layers: bool = False,
        prism_v2: bool = False,
        lex_buckets: int = 8192,
        lex_rank: int = 64,
        lex_alpha: float = 0.0,
    ) -> None:
        self.wave_dim = int(wave_dim)
        self.n_layers = max(1, int(n_layers))
        self.max_seq_len = int(max_seq_len)
        self.seed = int(seed)
        self.prism_v2: bool = bool(prism_v2)
        self.disable_global_bsign: bool = bool(prism_v2)
        self.std_dim = int(std_dim) if (int(std_dim) > 0 and int(std_dim) < self.wave_dim) else 0
        self.std_layers = int(std_layers) if (int(std_layers) > 0 and int(std_layers) < self.n_layers) else 0
        self.elastic_enabled: bool = bool(self.std_dim > 0 and self.std_layers > 0 and self.n_layers >= 2)
        self.active_elastic_mode: str = "standard" if self.elastic_enabled else "max_scale"
        self.n_doc_layers: int = max(0, int(n_doc_layers))
        self.use_ffn: bool = bool(use_ffn)
        # Step 15 (v11.0+): 단일 경계 e^{iπ} 부정 반전 모드.
        self.single_boundary_neg: bool = bool(single_boundary_neg)

        self.projector = UniversalSignalWaveProjector(
            wave_dim=wave_dim,
            max_seq_len=self.max_seq_len,
            synonym_lexicon=synonym_lexicon,
            clean_l0=self.prism_v2,
            use_rope_pos=self.prism_v2,
            disable_global_bsign=self.prism_v2,
            lex_buckets=int(lex_buckets),
        )
        # Step 29 (`Prism-Field 2.0`): 이중 시간척도 Parseval L2 감쇠(0.72 + 0.94) & 균형 가중치(0.36/0.24/0.24/0.16!)
        mx_kw = (
            {"decay_long": 0.94, "mix_weights": (0.36, 0.24, 0.24, 0.16)}
            if self.prism_v2
            else {}
        )
        self.mixer = OpticalTimeReflectionWaveMixer(wave_dim=wave_dim, **mx_kw)
        self.mixer_std = OpticalTimeReflectionWaveMixer(wave_dim=self.std_dim, **mx_kw) if self.elastic_enabled else None
        self.mixer_doc = OpticalTimeReflectionWaveMixer(wave_dim=wave_dim, decay_fwd=0.78, decay_refl=0.82, freq_shift=0.35) if self.n_doc_layers > 0 else None
        self.mixer_doc_std = (
            OpticalTimeReflectionWaveMixer(wave_dim=self.std_dim, decay_fwd=0.78, decay_refl=0.82, freq_shift=0.35)
            if (self.n_doc_layers > 0 and self.elastic_enabled)
            else None
        )

        # Step 29 (`Prism-Field 2.0`): 학습 가능 경량 2-해시 서브워드 복소 위상 보정 테이블 (`8192 × 64 → wave_dim`)
        self.lex_buckets: int = int(max(64, lex_buckets))
        self.lex_rank: int = int(max(16, lex_rank))
        self.lex_alpha: float = float(lex_alpha)
        self.lex_table: Optional[np.ndarray] = None
        self.lex_proj: Optional[np.ndarray] = None
        if self.prism_v2:
            rng_lex = np.random.default_rng(seed + 29001)
            ls_t = 0.08 / math.sqrt(float(self.lex_rank))
            ls_p = 0.14 / math.sqrt(float(wave_dim))
            self.lex_table = (
                ls_t * (rng_lex.standard_normal((self.lex_buckets, self.lex_rank)) + 1j * rng_lex.standard_normal((self.lex_buckets, self.lex_rank)))
            ).astype(np.complex64)
            self.lex_proj = (
                ls_p * (rng_lex.standard_normal((self.lex_rank, wave_dim)) + 1j * rng_lex.standard_normal((self.lex_rank, wave_dim)))
            ).astype(np.complex64)
            self.projector.set_learned_lexicon(self.lex_table, self.lex_proj, self.lex_alpha)

        rng = np.random.default_rng(seed)
        scale = 1.0 / math.sqrt(float(wave_dim))
        # 잔차 항등 초기화(Identity + 소량 복소 섭동) → 초기에도 위상 결합 기하를 보존하며 안정 수렴!
        eye = np.eye(wave_dim, dtype=np.complex64)
        self.W1 = (0.85 * eye + 0.15 * scale * (rng.standard_normal((wave_dim, wave_dim)) + 1j * rng.standard_normal((wave_dim, wave_dim)))).astype(np.complex64)
        self.b1 = np.zeros(wave_dim, dtype=np.complex64)
        self.W2 = (0.85 * eye + 0.15 * scale * (rng.standard_normal((wave_dim, wave_dim)) + 1j * rng.standard_normal((wave_dim, wave_dim)))).astype(np.complex64)

        # EMA Target Encoder `E_ξ`
        self.W1_ema = self.W1.copy()
        self.b1_ema = self.b1.copy()
        self.W2_ema = self.W2.copy()

        # Phase 2/3/4 다층 Wave-JEPA-Base & Elastic v8.0 파라미터 (`n_layers >= 2` 활성!)
        # v8.0 ReZero 심층 항등 게이팅: 하위 슬라이스(0..std_layers-1)는 0.45/0.30,
        # 심층 확장층(std_layers..n_layers-1)은 0.05/0.05 근사 항등으로 초기화해 교차언어 위상 다양체 반전을 원천 차단!
        self.W_layers: List[np.ndarray] = []
        self.b_layers: List[np.ndarray] = []
        self.W_ffn: List[np.ndarray] = []
        self.b_ffn: List[np.ndarray] = []
        self.spec_gate_fwd: List[np.ndarray] = []
        self.spec_gate_refl: List[np.ndarray] = []
        self.res_alpha: List[float] = []
        self.ffn_alpha: List[float] = []
        for l_idx in range(self.n_layers):
            is_deep = bool(self.elastic_enabled and l_idx >= self.std_layers)
            wl = (0.92 * eye + 0.08 * scale * (rng.standard_normal((wave_dim, wave_dim)) + 1j * rng.standard_normal((wave_dim, wave_dim)))).astype(np.complex64)
            self.W_layers.append(wl)
            self.b_layers.append(np.zeros(wave_dim, dtype=np.complex64))
            if self.use_ffn:
                wf = (0.94 * eye + 0.06 * scale * (rng.standard_normal((wave_dim, wave_dim)) + 1j * rng.standard_normal((wave_dim, wave_dim)))).astype(np.complex64)
                self.W_ffn.append(wf)
                self.b_ffn.append(np.zeros(wave_dim, dtype=np.complex64))
            self.spec_gate_fwd.append(np.ones(wave_dim, dtype=np.complex64))
            self.spec_gate_refl.append(np.ones(wave_dim, dtype=np.complex64))
            self.res_alpha.append(0.05 if is_deep else 0.45)
            self.ffn_alpha.append(0.05 if is_deep else 0.30)

        self.W_out = (0.95 * eye + 0.05 * scale * (rng.standard_normal((wave_dim, wave_dim)) + 1j * rng.standard_normal((wave_dim, wave_dim)))).astype(np.complex64)
        self.b_out = np.zeros(wave_dim, dtype=np.complex64)

        # Phase 3/4 마트료시카 일반 모드 조기 탈출 헤드 (`W_out` 좌상단 블록과 동일 위상으로 초기화!)
        if self.elastic_enabled:
            self.W_out_std = self.W_out[: self.std_dim, : self.std_dim].copy().astype(np.complex64)
            self.b_out_std = np.zeros(self.std_dim, dtype=np.complex64)
        else:
            self.W_out_std = np.zeros((0, 0), dtype=np.complex64)
            self.b_out_std = np.zeros((0,), dtype=np.complex64)

        # Phase 3/4 계층형 문단 광학 시간 반사 스택 (`n_doc_layers`, ReZero 항등 게이트 `doc_alpha = 0.12`)
        self.W_doc: List[np.ndarray] = []
        self.b_doc: List[np.ndarray] = []
        self.doc_gate_fwd: List[np.ndarray] = []
        self.doc_gate_refl: List[np.ndarray] = []
        self.doc_alpha: List[float] = []
        for _ in range(self.n_doc_layers):
            wd = (0.94 * eye + 0.06 * scale * (rng.standard_normal((wave_dim, wave_dim)) + 1j * rng.standard_normal((wave_dim, wave_dim)))).astype(np.complex64)
            self.W_doc.append(wd)
            self.b_doc.append(np.zeros(wave_dim, dtype=np.complex64))
            self.doc_gate_fwd.append(np.ones(wave_dim, dtype=np.complex64))
            self.doc_gate_refl.append(np.ones(wave_dim, dtype=np.complex64))
            self.doc_alpha.append(0.12)

        # Latent Wave Predictor `P_φ`
        self.Wp = (0.90 * eye + 0.10 * scale * (rng.standard_normal((wave_dim, wave_dim)) + 1j * rng.standard_normal((wave_dim, wave_dim)))).astype(np.complex64)
        self.bp = np.zeros(wave_dim, dtype=np.complex64)

        # Phase 6 (v9.0): 다중 전제 연역 결합 헤드 (`Ψ(P1) ⊗ Ψ(P2) → Ψ(연역 결론)`, 0% Attention · 0% Softmax · Rust 즉시 호환!)
        # 구 v7.0/v7.5/v8.0 파일 로드 시에는 `has_deductive_head = False`로 100% 하위 호환 유지!
        self.has_deductive_head: bool = False
        self.W_deduct_bind: np.ndarray = (0.50 * eye + 0.08 * scale * (rng.standard_normal((wave_dim, wave_dim)) + 1j * rng.standard_normal((wave_dim, wave_dim)))).astype(np.complex64)
        self.W_deduct_diff: np.ndarray = (0.25 * eye + 0.08 * scale * (rng.standard_normal((wave_dim, wave_dim)) + 1j * rng.standard_normal((wave_dim, wave_dim)))).astype(np.complex64)
        self.b_deduct: np.ndarray = np.zeros(wave_dim, dtype=np.complex64)
        self.deduct_alpha: float = 0.18

        # Phase 7 (v10.0): 하우스홀더 유니터리 가역 파동층 (`U = Φ H_K ... H_1`, `U†U = I`, O(KD) 초고속!)
        # 정방향 `U`(연역·문단 문맥) ↔ 정확 역변환 `U†`(시간 반전 가추 추론 · 원인 역추적 · 오차 < 1e-6!)
        self.has_unitary_ops: bool = False
        self.n_unitary_deduct_reflections: int = 16
        self.n_unitary_doc_reflections: int = 12
        self.U_deduct_vecs: np.ndarray = (
            rng.standard_normal((self.n_unitary_deduct_reflections, wave_dim))
            + 1j * rng.standard_normal((self.n_unitary_deduct_reflections, wave_dim))
        ).astype(np.complex64)
        self.U_deduct_phase: np.ndarray = np.zeros(wave_dim, dtype=np.float32)
        self.U_doc_vecs: np.ndarray = (
            rng.standard_normal((self.n_unitary_doc_reflections, wave_dim))
            + 1j * rng.standard_normal((self.n_unitary_doc_reflections, wave_dim))
        ).astype(np.complex64)
        self.U_doc_phase: np.ndarray = np.zeros(wave_dim, dtype=np.float32)
        self.unitary_doc_alpha: float = 0.16
        self.unitary_only_deduct: bool = False

        # Phase 8 (v10.5): 하이브리드 `유니터리 + 저랭크 비등거리 잔차(R=64)` 연역 헤드 (`O((K+R)·d)`!)
        # 유니터리(`U_deduct`)는 100% 에너지 보존·정확 가역(`U†`)을 담당하고,
        # 저랭크 병목(`U_lr · V_lr`, R=64)은 삼단논법 중매항 B 소거(비등거리 투영)를 담당해 양 모드 연역력을 동시 극대화!
        self.has_lowrank_deduct: bool = False
        self.deduct_lowrank_rank: int = 64
        r_dim = min(self.deduct_lowrank_rank, wave_dim)
        lr_s = 0.12 / math.sqrt(float(max(1, r_dim)))
        self.U_ded_bind_lr: np.ndarray = (lr_s * (rng.standard_normal((wave_dim, r_dim)) + 1j * rng.standard_normal((wave_dim, r_dim)))).astype(np.complex64)
        self.V_ded_bind_lr: np.ndarray = (lr_s * (rng.standard_normal((r_dim, wave_dim)) + 1j * rng.standard_normal((r_dim, wave_dim)))).astype(np.complex64)
        self.U_ded_diff_lr: np.ndarray = (lr_s * (rng.standard_normal((wave_dim, r_dim)) + 1j * rng.standard_normal((wave_dim, r_dim)))).astype(np.complex64)
        self.V_ded_diff_lr: np.ndarray = (lr_s * (rng.standard_normal((r_dim, wave_dim)) + 1j * rng.standard_normal((r_dim, wave_dim)))).astype(np.complex64)
        self.deduct_lr_beta: float = 0.42

        # Phase 10 (v10.6): 대칭 하이브리드 가추 헤드 (`U_deduct†` 정확 역변환 + 저랭크 비등거리 인과 투영 잔차 `R=64`!)
        # 연역(`deduce_wave`)과 대칭으로, 가추(`abduce_cause_wave`)에도 다대일(many-to-one) 원인 필터링 자유도를 부여하되
        # `U_deduct` 자체의 완전 유니터리 가역성(`||U†(Ux)-x|| < 1e-7`)은 100% 보존한다 (0% Attention · 0% Softmax)!
        self.has_lowrank_abduct: bool = False
        self.abduct_lowrank_rank: int = 64
        r_abd = min(self.abduct_lowrank_rank, wave_dim)
        lr_as = 0.12 / math.sqrt(float(max(1, r_abd)))
        self.U_abd_eff_lr: np.ndarray = (lr_as * (rng.standard_normal((wave_dim, r_abd)) + 1j * rng.standard_normal((wave_dim, r_abd)))).astype(np.complex64)
        self.V_abd_eff_lr: np.ndarray = (lr_as * (rng.standard_normal((r_abd, wave_dim)) + 1j * rng.standard_normal((r_abd, wave_dim)))).astype(np.complex64)
        self.U_abd_ctx_lr: np.ndarray = (lr_as * (rng.standard_normal((wave_dim, r_abd)) + 1j * rng.standard_normal((wave_dim, r_abd)))).astype(np.complex64)
        self.V_abd_ctx_lr: np.ndarray = (lr_as * (rng.standard_normal((r_abd, wave_dim)) + 1j * rng.standard_normal((r_abd, wave_dim)))).astype(np.complex64)
        self.b_abduct: np.ndarray = np.zeros(wave_dim, dtype=np.complex64)
        self.abduct_lr_gamma: float = 0.38
        self.abduct_alpha: float = 0.35

        # Step 16/17 (v12.0/v12.1): Mamba 선택적 복소 감쇠 + RWKV-7 복소 하우스홀더-델타 2D 상태 혼합기 (구버전 v7~v11 100% 하위 호환!)
        # Step 17 (v12.1-CausalDelta):
        #   - `use_sd_deep=False`: Max-Scale 전용 비대칭 이중 델타 과평활을 제거해 Matryoshka 스케일 불변성 확립!
        #   - `causal_doc_delta=True`: 문단층 `sd_doc`를 순수 인과 순방향(`bwd_weight=0.0`) + 최종 상태 혼합(`causal_final_mix`)으로 전환해
        #     시간 화살표(덮어쓰기) 보존 및 2배 고속 추론 실현!
        self.has_selective_delta: bool = bool(has_selective_delta)
        self.sd_head_dim: int = int(sd_head_dim)
        self.use_sd_deep: bool = bool(use_sd_deep)
        self.causal_doc_delta: bool = bool(causal_doc_delta)
        self.causal_final_mix: float = float(causal_final_mix)
        if self.has_selective_delta:
            eff_hd = self.sd_head_dim if (wave_dim % self.sd_head_dim == 0 and (self.std_dim == 0 or self.std_dim % self.sd_head_dim == 0)) else 16
            self.sd_head_dim = eff_hd
            sd_rho_span = 0.7485 if self.prism_v2 else 0.73
            self.sd_tok: Optional[SelectiveOpticalDeltaLayer] = SelectiveOpticalDeltaLayer(
                wave_dim=wave_dim, head_dim=eff_hd, seed=seed + 12001, init_alpha=0.16, bwd_weight=1.0, rho_span=sd_rho_span
            )
            self.sd_deep: Optional[SelectiveOpticalDeltaLayer] = (
                SelectiveOpticalDeltaLayer(
                    wave_dim=wave_dim, head_dim=eff_hd, seed=seed + 12002, init_alpha=0.14, bwd_weight=1.0, rho_span=sd_rho_span
                )
                if (self.use_sd_deep or self.prism_v2)
                else None
            )
            if self.prism_v2:
                self.use_sd_deep = True
            self.sd_doc: Optional[SelectiveOpticalDeltaLayer] = SelectiveOpticalDeltaLayer(
                wave_dim=wave_dim,
                head_dim=eff_hd,
                seed=seed + 12003,
                init_alpha=0.22,
                bwd_weight=(0.0 if self.causal_doc_delta else 1.0),
                rho_span=sd_rho_span,
            )
            if self.prism_v2:
                self.sd_tok.init_multiscale_halflives(4.0, 320.0)
                if self.sd_deep is not None:
                    self.sd_deep.init_multiscale_halflives(4.0, 320.0)
                self.sd_doc.init_multiscale_halflives(4.0, 128.0)
        else:
            self.sd_tok = None
            self.sd_deep = None
            self.sd_doc = None

        # Step 20/21-A (`Prism-Field v14.0/v14.1`): 단일 연속 파동장 + 가변·인과 옥타브 + 곤충 버섯체 직교화 + 루빅스-지니 비가환 상태 동역학
        self.has_unified_field: bool = bool(has_unified_field)
        self.uwf_scales: Tuple[float, ...] = tuple(
            float(s) for s in (uwf_scales if uwf_scales else (1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 16.0, 32.0))
        )
        self.uwf_coupler: Any = None
        self._uwf_lens_bank: Any = None
        self._uwf_lens_cache: Dict[Tuple[float, ...], Any] = {}
        self._uwf_engine_cache: Any = None
        if self.has_unified_field:
            from .unified_wave_field import (
                CausalTelescopingWaveletBank,
                CrossScaleWaveCoupler,
                DyadicWaveletLensBank,
            )

            self._uwf_lens_bank = (
                CausalTelescopingWaveletBank(scales=self.uwf_scales)
                if uwf_causal_wavelet
                else DyadicWaveletLensBank(scales=self.uwf_scales)
            )
            self._uwf_lens_cache[self._uwf_lens_bank.scales] = self._uwf_lens_bank
            self.uwf_coupler = CrossScaleWaveCoupler(
                n_scales=self._uwf_lens_bank.n_scales,
                wave_dim=wave_dim,
                init_alpha=(max(0.12, float(uwf_couple_alpha)) if self.prism_v2 else float(uwf_couple_alpha)),
                seed=seed + 20001,
                adaptive_kernel=bool(uwf_adaptive_kernel),
                causal_wavelet=bool(uwf_causal_wavelet),
                dc_ortho_gamma=float(uwf_dc_ortho_gamma),
            )

        self.has_prism_dynamics: bool = bool(has_prism_dynamics)
        self.mushroom_ortho: Any = None
        self.rubik_genie_doc: Any = None
        if self.has_prism_dynamics:
            from .prism_field_dynamics import MushroomBodySparseOrtho, RubikGenieStateLayer

            self.mushroom_ortho = MushroomBodySparseOrtho(
                wave_dim=wave_dim,
                keep_ratio=float(mb_keep_ratio),
                init_alpha=float(mb_alpha),
                seed=seed + 21001,
            )
            self.rubik_genie_doc = RubikGenieStateLayer(
                wave_dim=wave_dim,
                head_dim=int(sd_head_dim),
                init_alpha=float(rubik_alpha),
                seed=seed + 21002,
            )

        # Step 21-B (`Prism-Field v14.2-DeductiveBridge`): 비대칭 중매항 소거 연역 · Prim-CFAR 다중홉 · 인과 doc_layers!
        self.has_deductive_bridge: bool = bool(has_deductive_bridge)
        self.deductive_bridge_rank: int = int(max(4, deductive_bridge_rank))
        self.causal_doc_layers: bool = bool(causal_doc_layers)
        self.deductive_bridge: Any = None
        if self.has_deductive_bridge:
            from .prism_deductive_bridge import AsymmetricDeductiveBridge

            self.deductive_bridge = AsymmetricDeductiveBridge(
                dim=wave_dim,
                rank=self.deductive_bridge_rank,
                seed=seed + 21201,
                alpha=float(deductive_bridge_alpha),
            )

        # 연습 기출 기반 정밀도 문턱 (Practice 보정 후 .helixjepa.npz에 영구 보관!)
        self.mcq_pos_min_top: float = 0.42
        self.mcq_pos_min_margin: float = 0.12
        self.mcq_neg_min_margin: float = 0.14
        self.mcq_neg_enabled: bool = True

        self.frozen: bool = False
        self.train_steps: int = 0
        self.last_train_metrics: Dict[str, float] = {}
        self.metadata: Dict[str, Any] = {
            "version": "helix-swjepa-7.5-elastic" if self.elastic_enabled else "helix-swjepa-7.0",
            "languages": list(SUPPORTED_G20_LANGUAGES),
        }

        # Step 23/30: 호스트 RAM 적응 결정론 유계 LRU 캐시 (4GB PC 엄격 보호, 16GB+ 클라우드 대용량 적중률 100%!)
        from collections import OrderedDict as _OrderedDict
        from .wave_math_opt import _detect_host_ram_gb

        _host_ram = _detect_host_ram_gb()
        self._encode_lru_cache: Any = _OrderedDict()
        self._encode_lru_max: int = 32768 if _host_ram > 12.0 else 4096
        self._encode_cache_hits: int = 0
        self._encode_cache_misses: int = 0
        # Step 26-A/27-A/30: 연속 토큰 파동장(`encode_token_fields_batch`) 바이트-예산 인식 유계 LRU 캐시 (`0.00e+00` 변동)
        self._tokfield_lru_cache: Any = _OrderedDict()
        self._tokfield_lru_max: int = 4096 if _host_ram > 12.0 else 512
        self._tokfield_lru_bytes: int = 0
        self._tokfield_lru_max_bytes: int = (2048 if _host_ram > 12.0 else 384) * 1024 * 1024
        self._tokfield_cache_hits: int = 0
        self._tokfield_cache_misses: int = 0
        self._gpu_accel: Any = None
        # Step 24/27: 4축 가변 탄력성 토글 (True 시 `hard_cap=None`이면 인공 상한 0% 무상한 확장!)
        self.adaptive_token_horizon: bool = False
        self.adaptive_token_hard_cap: Optional[int] = None
        # Step 27-B: 결합 공진기 교차 간섭 (`Joint Coupled-Cavity Wave Interference`, `+0%` 파라미터!)
        self.has_joint_cavity: bool = False
        self.joint_cavity_mix: float = 0.62
        self._cavity_truth_pilot_cache: Dict[int, np.ndarray] = {}

    def set_adaptive_token_horizon(self, enabled: bool = True, hard_cap: Optional[int] = None) -> None:
        self.adaptive_token_horizon = bool(enabled)
        self.adaptive_token_hard_cap = (
            max(48, int(hard_cap)) if (hard_cap is not None and int(hard_cap) > 0) else None
        )

    def get_cavity_truth_pilot(self, dim: Optional[int] = None) -> np.ndarray:
        """Step 27-B (`+0%` 파라미터): 불변 `'나'` (`0°`) 파일럿과 정확 직교하고 마트료시카 접두사 불변인 결합 공진기 진위 참조 파동 `φ_TRUE ∈ ℂ^d`."""
        d_act = int(dim) if (dim is not None and int(dim) > 0) else int(self.wave_dim)
        hit = self._cavity_truth_pilot_cache.get(d_act)
        if hit is not None:
            return hit
        # 전체 차원 wave_dim에서 결정론 생성 후 앞 d_act 슬라이스 → Standard(384d) == Max(1024d)[:384] 마트료시카 정합!
        h_t = hashlib.sha256(b"HELIX_JOINT_CAVITY_TRUTH_PILOT_V27").digest()
        rng_t = np.random.default_rng(int.from_bytes(h_t[:8], "little"))
        ang_t = rng_t.uniform(-math.pi, math.pi, size=self.wave_dim).astype(np.float32)
        phi_full = (np.cos(ang_t) + 1j * np.sin(ang_t)).astype(np.complex64)
        # '나' 파일럿(`HELIX_SELF_PILOT`)과 정확히 직교화(Gram-Schmidt)해 원점 앵커 SNR 표류 0.0000 보장!
        h_s = hashlib.sha256(b"HELIX_SELF_PILOT").digest()
        rng_s = np.random.default_rng(int.from_bytes(h_s[:8], "little"))
        ang_s = rng_s.uniform(-math.pi, math.pi, size=self.wave_dim).astype(np.float32)
        self_full = (np.cos(ang_s) + 1j * np.sin(ang_s)).astype(np.complex64)
        phi_d = phi_full[:d_act].copy()
        self_d = _c_norm(self_full[:d_act])
        proj = np.vdot(self_d, phi_d)
        phi_ortho = _c_norm(phi_d - proj * self_d)
        self._cavity_truth_pilot_cache[d_act] = phi_ortho
        return phi_ortho

    @staticmethod
    def format_joint_cavity_text(evidence_text: str, stem_text: str, choice_text: str) -> str:
        """지문·기억·백과 통합 파동장 + 발문 + 선지를 단 하나의 연속 공진기 입력으로 결합한다."""
        ev = str(evidence_text or "").strip()
        st = str(stem_text or "").strip()
        ch = str(choice_text or "").strip()
        if ev and st and (st not in ev):
            return f"{ev} [Q] {st} [C] {ch}"
        if ev:
            return f"{ev} [C] {ch}"
        if st:
            return f"[Q] {st} [C] {ch}"
        return ch

    def score_joint_cavity_choices(
        self,
        evidence_text: str,
        stem_text: str,
        choice_texts: Sequence[str],
        *,
        elastic_mode: Optional[str] = None,
        use_time_reflection: bool = True,
        max_tokens: Optional[int] = None,
        use_choice_span: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Step 27-B / Step 29 (`Prism-Field 2.0`): `[통합 근거 ⊕ [Q] 발문 ⊕ [C] 선지 c_j]` 단일 12층 공진기 교차 간섭 판독 (`+0%` 파라미터!).

        - `Prism-Field 2.0` (`use_choice_span=True`): `[C]` 경계 이후 선지 토큰 구간(`H[span_start:]`)만 Born 풀링해
          기존 92.9% 동일 지문 희석(`off_diag=0.963`)을 0%로 제거하고 5.2배 선명한 선지 분리도(`~0.18`)를 달성!
        """
        cav_texts = [self.format_joint_cavity_text(evidence_text, stem_text, ct) for ct in choice_texts]
        if not cav_texts:
            return {
                "complex_scores": np.zeros((0,), dtype=np.complex64),
                "real_scores": np.zeros((0,), dtype=np.float32),
                "imag_scores": np.zeros((0,), dtype=np.float32),
                "cavity_waves": np.zeros((0, self.wave_dim), dtype=np.complex64),
                "used_choice_span": False,
                "choice_offdiag_cos": 0.0,
            }

        eff_span = bool(self.prism_v2) if use_choice_span is None else bool(use_choice_span)
        if eff_span:
            eff_mode = elastic_mode or self.active_elastic_mode
            if max_tokens is not None and int(max_tokens) > 0:
                cap_tag = int(max_tokens)
            elif self.adaptive_token_horizon:
                cap_tag = int(self.adaptive_token_hard_cap) if self.adaptive_token_hard_cap is not None else 0
            else:
                cap_tag = int(self.projector.max_seq_len)

            def _proj_span_one(ct_s: str) -> Tuple[WaveFieldFrame, int]:
                if max_tokens is not None and int(max_tokens) > 0:
                    lim_i = int(max_tokens)
                elif self.adaptive_token_horizon:
                    from .elastic_prism_context import AdaptiveTokenHorizon

                    lim_i = AdaptiveTokenHorizon.choose_horizon(
                        ct_s, min_tokens=int(self.projector.max_seq_len), hard_cap=self.adaptive_token_hard_cap
                    )[0]
                else:
                    lim_i = int(self.projector.max_seq_len)
                fr_i, parsed_i = self.projector.project_text_with_parsed(ct_s, max_len=lim_i)
                c_pos = -1
                for ti, (_, r_tok, _) in enumerate(parsed_i):
                    if r_tok == "ROLE_SEP_C":
                        c_pos = ti + 1
                if c_pos < 0 or c_pos >= len(parsed_i):
                    c_pos = max(0, len(parsed_i) - max(4, len(parsed_i) // 5))
                return fr_i, int(min(max(0, c_pos), max(0, fr_i.seq_waves.shape[0] - 1)))

            use_sp_cache = bool(self.frozen and self._encode_lru_max > 0)
            if use_sp_cache:
                t_tag = int(self.train_steps)
                cache = self._encode_lru_cache
                sp_keys: List[Tuple[Any, ...]] = []
                miss_map_sp: Dict[Tuple[Any, ...], str] = {}
                miss_order_sp: List[Tuple[Any, ...]] = []
                for ct in cav_texts:
                    ck = (eff_mode, bool(use_time_reflection), "span_c", cap_tag, t_tag, ct)
                    sp_keys.append(ck)
                    if ck in cache:
                        self._encode_cache_hits += 1
                        cache.move_to_end(ck)
                    else:
                        self._encode_cache_misses += 1
                        if ck not in miss_map_sp:
                            miss_map_sp[ck] = ct
                            miss_order_sp.append(ck)
                if miss_order_sp:
                    m_frames: List[WaveFieldFrame] = []
                    m_spans: List[int] = []
                    for ck in miss_order_sp:
                        fr_m, sp_m = _proj_span_one(miss_map_sp[ck])
                        m_frames.append(fr_m)
                        m_spans.append(sp_m)
                    m_waves = self.encode_frames_batch(
                        m_frames,
                        use_time_reflection=use_time_reflection,
                        elastic_mode=eff_mode,
                        span_starts=m_spans,
                    )
                    for idx_m, ck in enumerate(miss_order_sp):
                        cache[ck] = m_waves[idx_m].copy()
                        if len(cache) > self._encode_lru_max:
                            cache.popitem(last=False)
                cav_waves = np.stack([cache[ck] for ck in sp_keys], axis=0).astype(np.complex64)
            else:
                frames = []
                span_starts = []
                for ct in cav_texts:
                    fr_i, sp_i = _proj_span_one(ct)
                    frames.append(fr_i)
                    span_starts.append(sp_i)
                cav_waves = self.encode_frames_batch(
                    frames,
                    use_time_reflection=use_time_reflection,
                    elastic_mode=eff_mode,
                    span_starts=span_starts,
                )
        else:
            cav_waves = self.encode_texts_batch(
                cav_texts,
                use_time_reflection=use_time_reflection,
                elastic_mode=elastic_mode,
                max_tokens=max_tokens,
            )
        if cav_waves.shape[0] == 0:
            return {
                "complex_scores": np.zeros((0,), dtype=np.complex64),
                "real_scores": np.zeros((0,), dtype=np.float32),
                "imag_scores": np.zeros((0,), dtype=np.float32),
                "cavity_waves": cav_waves,
                "used_choice_span": eff_span,
                "choice_offdiag_cos": 0.0,
            }
        d_act = int(cav_waves.shape[1])
        phi_true = self.get_cavity_truth_pilot(d_act)
        # 복소 내적 <ψ_cav, φ_TRUE>: 실수부 P (+1=보강 진실, -1=180° 상쇄 모순), 허수부 Q (직교 불확실 위상!)
        c_scores = (cav_waves @ np.conj(phi_true)).astype(np.complex64)
        off_c = 0.0
        if cav_waves.shape[0] >= 2:
            sim_c = np.real(cav_waves @ np.conj(cav_waves.T))
            off_c = float(np.mean(sim_c[~np.eye(cav_waves.shape[0], dtype=bool)]))
        return {
            "complex_scores": c_scores,
            "real_scores": np.real(c_scores).astype(np.float32),
            "imag_scores": np.imag(c_scores).astype(np.float32),
            "cavity_waves": cav_waves,
            "used_choice_span": eff_span,
            "choice_offdiag_cos": round(off_c, 4),
        }

    def encode_elastic_document(
        self,
        text: str,
        *,
        hardware_profile: Optional[str] = None,
        has_choices: bool = False,
        active_budget: int = 32,
        use_adaptive_dim: bool = False,
    ) -> Dict[str, Any]:
        """Step 24: 4축 가변 탄력성(가변 토큰·가변 절·가변 복소 차원·역-헤비안 압축) 통합 문단 인코딩."""
        from .elastic_prism_context import (
            AdaptiveClauseSegmenter,
            ElasticDimensionRouter,
            ReverseHebbianContextEngine,
        )

        hw = hardware_profile or self.active_elastic_mode
        plan = ElasticDimensionRouter.route(
            text,
            full_dim=self.wave_dim,
            full_layers=self.n_layers,
            std_dim=self.std_dim or self.wave_dim,
            std_layers=self.std_layers or self.n_layers,
            head_dim=max(16, int(getattr(self, "sd_head_dim", 32))),
            hardware_profile=hw,
            has_choices=has_choices,
        )
        clauses = AdaptiveClauseSegmenter.segment(
            text,
            target_clause_tokens=min(64, max(32, plan.max_tokens // 4)),
            max_clauses=max(plan.max_clauses, active_budget * 2),
        )
        if not clauses:
            clauses = [str(text or "").strip() or "empty"]

        dim_ov = plan.target_dim if use_adaptive_dim else None
        lay_ov = plan.target_layers if use_adaptive_dim else None
        clause_cap = (
            max(self.max_seq_len, min(int(self.adaptive_token_hard_cap), plan.max_tokens))
            if self.adaptive_token_hard_cap is not None
            else max(self.max_seq_len, plan.max_tokens)
        )

        S_raw = self.encode_texts_batch(
            clauses,
            elastic_mode=hw,
            max_tokens=clause_cap,
            dim_override=dim_ov,
            layers_override=lay_ov,
        )
        comp = ReverseHebbianContextEngine.compact_context_waves(
            S_raw,
            clauses,
            active_budget=active_budget,
            n_summary_slots=4,
        )
        S_active = comp.active_waves
        # _apply_doc_layers는 d_act == std_dim 또는 wave_dim일 때 풀스택 적용, 중간 차원이면 안전 슬라이스 지원
        if S_active.shape[1] in (self.wave_dim, self.std_dim):
            S_ctx, s_doc = self._apply_doc_layers(
                S_active,
                elastic_mode=("standard" if S_active.shape[1] == self.std_dim and self.elastic_enabled else "max_scale"),
            )
        else:
            pooled, _ = self._pool_born_energy(S_active)
            S_ctx, s_doc = S_active, _c_norm(pooled)
        return {
            "plan": plan,
            "clauses": comp.active_texts,
            "archived_raw_chunks": comp.archived_raw_chunks,
            "compaction": comp,
            "S_raw": S_active,
            "S_ctx": S_ctx,
            "s_doc": s_doc,
        }

    def _get_gpu_accelerator(self) -> Any:
        backend = get_compute_backend()
        if (not backend.use_gpu()) or self.n_layers < 2:
            return None
        dev = getattr(backend, "_torch_device", None)
        if dev is None:
            return None
        if self._gpu_accel is not None:
            if (
                getattr(self._gpu_accel, "train_steps_tag", -1) == int(self.train_steps)
                and getattr(self._gpu_accel, "device", None) == dev
            ):
                return self._gpu_accel
            try:
                self._gpu_accel.release()
            except Exception:
                pass
            self._gpu_accel = None
        try:
            from .gpu_prism_engine import PersistentGPUPrismAccelerator

            self._gpu_accel = PersistentGPUPrismAccelerator(self, dev)
            return self._gpu_accel
        except Exception:
            self._gpu_accel = None
            return None

    def clear_runtime_caches(self, release_gpu: bool = False) -> None:
        self._encode_lru_cache.clear()
        self._encode_cache_hits = 0
        self._encode_cache_misses = 0
        self._tokfield_lru_cache.clear()
        self._tokfield_lru_bytes = 0
        self._tokfield_cache_hits = 0
        self._tokfield_cache_misses = 0
        if release_gpu and self._gpu_accel is not None:
            try:
                self._gpu_accel.release()
            except Exception:
                pass
            self._gpu_accel = None

    def cache_stats(self) -> Dict[str, Any]:
        tot = self._encode_cache_hits + self._encode_cache_misses
        tf_tot = self._tokfield_cache_hits + self._tokfield_cache_misses
        return {
            "lru_entries": len(self._encode_lru_cache),
            "lru_max": self._encode_lru_max,
            "hits": self._encode_cache_hits,
            "misses": self._encode_cache_misses,
            "hit_rate": round(self._encode_cache_hits / max(1, tot), 4),
            "tokfield_lru_entries": len(self._tokfield_lru_cache),
            "tokfield_lru_max": self._tokfield_lru_max,
            "tokfield_lru_mb": round(self._tokfield_lru_bytes / (1024.0 * 1024.0), 2),
            "tokfield_hits": self._tokfield_cache_hits,
            "tokfield_misses": self._tokfield_cache_misses,
            "tokfield_hit_rate": round(self._tokfield_cache_hits / max(1, tf_tot), 4),
            "persistent_gpu_loaded": self._gpu_accel is not None,
            "persistent_gpu_vram_mb": float(getattr(self._gpu_accel, "vram_mb", 0.0)) if self._gpu_accel is not None else 0.0,
        }

    def _resolve_active_slice(
        self,
        elastic_mode: Optional[str] = None,
        dim_override: Optional[int] = None,
        layers_override: Optional[int] = None,
    ) -> Any:
        """5단계 마트료시카 체급(`tier1_standard..tier5_scale16x`) 및 레거시(`standard`/`max_scale`) 요청을 실제 `(d_act, l_act)`로 해석한다."""
        from ..power_tiers import resolve_slice_for_cortex

        eff_mode = elastic_mode if elastic_mode is not None else self.active_elastic_mode
        return resolve_slice_for_cortex(
            eff_mode,
            full_dim=self.wave_dim,
            full_layers=self.n_layers,
            std_dim=self.std_dim,
            std_layers=self.std_layers,
            elastic_enabled=self.elastic_enabled,
            dim_override=dim_override,
            layers_override=layers_override,
        )

    def set_elastic_mode(self, mode: str) -> Dict[str, Any]:
        """단일 동결 피질의 5단계 마트료시카 체급(`1단계 일반 ~ 5단계 1.0B` / `standard` / `max_scale`)을 즉시 전환한다."""
        from ..power_tiers import normalize_power_tier

        norm = normalize_power_tier(mode)
        if norm == "tier1_standard":
            self.active_elastic_mode = "standard" if self.elastic_enabled else "max_scale"
        elif norm == "max_scale":
            self.active_elastic_mode = "max_scale"
        else:
            self.active_elastic_mode = norm
        spec = self.active_elastic_spec()
        return spec

    def active_elastic_spec(self) -> Dict[str, Any]:
        """현재 활성화된 5단계 탄력 체급 스펙(차원·층수·문단층·가용 5티어 목록)을 반환한다."""
        from ..power_tiers import infer_native_tier, list_tiers_for_cortex

        sl = self._resolve_active_slice()
        native_top = infer_native_tier(self.wave_dim, self.n_layers)
        return {
            "elastic_enabled": self.elastic_enabled,
            "active_mode": self.active_elastic_mode,
            "requested_tier": sl.requested_mode,
            "effective_tier": sl.effective_tier_id,
            "effective_level": sl.effective_level,
            "native_top_tier": native_top.tier_id,
            "native_top_level": native_top.level,
            "clamped": bool(sl.clamped),
            "note_ko": sl.note_ko,
            "available_tiers": list_tiers_for_cortex(self.wave_dim, self.n_layers, active_mode=self.active_elastic_mode),
            "active_dim": sl.d_act,
            "active_layers": sl.l_act,
            "full_dim": self.wave_dim,
            "full_layers": self.n_layers,
            "n_doc_layers": self.n_doc_layers,
            "use_ffn": self.use_ffn,
            "has_deductive_head": bool(self.has_deductive_head),
            "has_unitary_ops": bool(self.has_unitary_ops),
            "unitary_only_deduct": bool(self.unitary_only_deduct),
            "has_lowrank_deduct": bool(self.has_lowrank_deduct),
            "deduct_lowrank_rank": int(self.U_ded_bind_lr.shape[1]) if self.has_lowrank_deduct else 0,
            "has_lowrank_abduct": bool(self.has_lowrank_abduct),
            "abduct_lowrank_rank": int(self.U_abd_eff_lr.shape[1]) if self.has_lowrank_abduct else 0,
            "single_boundary_neg": bool(self.single_boundary_neg),
            "has_selective_delta": bool(self.has_selective_delta),
            "use_sd_deep": bool(self.use_sd_deep and self.sd_deep is not None),
            "causal_doc_delta": bool(self.causal_doc_delta),
            "causal_final_mix": round(float(self.causal_final_mix), 4),
            "sd_head_dim": int(self.sd_head_dim) if self.has_selective_delta else 0,
            "has_unified_field": bool(self.has_unified_field),
            "uwf_n_scales": int(len(self.uwf_scales)) if self.has_unified_field else 0,
            "uwf_scales": list(self.uwf_scales) if self.has_unified_field else [],
            "uwf_alpha": round(float(self.uwf_coupler.alpha_couple), 4) if (self.has_unified_field and self.uwf_coupler is not None) else 0.0,
            "uwf_adaptive_kernel": bool(getattr(self.uwf_coupler, "adaptive_kernel", False)) if (self.has_unified_field and self.uwf_coupler is not None) else False,
            "uwf_causal_wavelet": bool(getattr(self.uwf_coupler, "causal_wavelet", False)) if (self.has_unified_field and self.uwf_coupler is not None) else False,
            "uwf_dc_ortho_gamma": round(float(getattr(self.uwf_coupler, "dc_ortho_gamma", 0.0)), 4) if (self.has_unified_field and self.uwf_coupler is not None) else 0.0,
            "has_prism_dynamics": bool(self.has_prism_dynamics),
            "mb_alpha": round(float(self.mushroom_ortho.alpha), 4) if (self.has_prism_dynamics and self.mushroom_ortho is not None) else 0.0,
            "rubik_alpha": round(float(self.rubik_genie_doc.alpha), 4) if (self.has_prism_dynamics and self.rubik_genie_doc is not None) else 0.0,
            "has_deductive_bridge": bool(self.has_deductive_bridge),
            "ded_bridge_rank": int(self.deductive_bridge.rank) if (self.has_deductive_bridge and self.deductive_bridge is not None) else 0,
            "ded_bridge_alpha": round(float(self.deductive_bridge.alpha), 4) if (self.has_deductive_bridge and self.deductive_bridge is not None) else 0.0,
            "causal_doc_layers": bool(self.causal_doc_layers),
        }

    def get_unified_field_engine(self) -> Any:
        """Step 20/21-A: 이 피질의 훈련된 옥타브·가변 커널·인과 웨이블릿을 공유하는 `UnifiedWaveFieldEngine` 핸들 반환."""
        if self._uwf_engine_cache is None:
            from .unified_wave_field import DecisionControlConfig, UnifiedWaveFieldEngine

            use_adapt = bool(getattr(self.uwf_coupler, "adaptive_kernel", False)) if (self.has_unified_field and self.uwf_coupler is not None) else False
            use_causal = bool(getattr(self.uwf_coupler, "causal_wavelet", False)) if (self.has_unified_field and self.uwf_coupler is not None) else False
            dc_g = float(getattr(self.uwf_coupler, "dc_ortho_gamma", 0.0)) if (self.has_unified_field and self.uwf_coupler is not None) else 0.0
            eng = UnifiedWaveFieldEngine(
                wave_dim=self.wave_dim,
                scales=self.uwf_scales,
                control_config=DecisionControlConfig(enable_poincare_scale_prior=bool(self.has_prism_dynamics)),
                couple_alpha=(float(self.uwf_coupler.alpha_couple) if (self.has_unified_field and self.uwf_coupler is not None) else 0.0),
                adaptive_scales=use_adapt,
                causal_wavelet=use_causal,
                dc_ortho_gamma=dc_g,
            )
            if self.has_unified_field and self.uwf_coupler is not None:
                eng.coupler = self.uwf_coupler
            self._uwf_engine_cache = eng
        return self._uwf_engine_cache

    def _apply_uwf_coupler_single(self, H_seq: np.ndarray) -> np.ndarray:
        """단일 연속 파동장 `H_seq (T, d)`에 학습된 가변/인과 다중 옥타브 비파괴 층간 간섭을 적용한다."""
        if (not self.has_unified_field) or self.uwf_coupler is None or self._uwf_lens_bank is None:
            return H_seq
        if abs(float(self.uwf_coupler.alpha_couple)) < 1e-8:
            return H_seq
        use_adapt = bool(getattr(self.uwf_coupler, "adaptive_kernel", False))
        use_causal = bool(getattr(self.uwf_coupler, "causal_wavelet", False))
        if use_adapt:
            from .unified_wave_field import (
                CausalTelescopingWaveletBank,
                DyadicWaveletLensBank,
                build_adaptive_scales,
            )

            sc = build_adaptive_scales(int(H_seq.shape[0]), base_scales=self.uwf_scales)
            lb = self._uwf_lens_cache.get(sc)
            if lb is None or isinstance(lb, CausalTelescopingWaveletBank) != use_causal:
                lb = CausalTelescopingWaveletBank(scales=sc) if use_causal else DyadicWaveletLensBank(scales=sc)
                if len(self._uwf_lens_cache) < 32:
                    self._uwf_lens_cache[sc] = lb
        else:
            lb = self._uwf_lens_bank
        sw, _ = lb.observe_all_scales(H_seq)
        _, psi_c = self.uwf_coupler.couple(sw, lb, H_seq)
        return psi_c

    def freeze(self) -> None:
        """사전학습 완료 후 지각 피질을 영구 동결한다 (런타임 0-BP · D139 보호 · Gauss 3M 읽기전용 캐시 활성화)."""
        self.frozen = True
        for arr in (
            *self.W_layers,
            *self.W_ffn,
            *self.W_doc,
            self.W_out,
            self.W_out_std,
            self.W1,
            self.W2,
            self.W1_ema,
            self.W2_ema,
        ):
            if isinstance(arr, np.ndarray) and arr.size > 0:
                try:
                    arr.flags.writeable = False
                except Exception:
                    pass

    def _pool_born_energy(self, H: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """`0% Softmax` Born-Rule 파동 에너지 밀도(`|ψ[t]|² / Σ|ψ|²`) 기반 파고-입자 승격 풀링."""
        energies = np.sum(np.abs(H) ** 2, axis=-1).astype(np.float32)  # (L,)
        w = energies / (float(np.sum(energies)) + 1e-8)
        pooled = np.sum(H * w[:, None], axis=0).astype(np.complex64)
        return pooled, w

    def _encode_seq_forward(
        self,
        seq_waves: np.ndarray,
        use_ema: bool = False,
        use_time_reflection: bool = True,
        bare_waves: Optional[np.ndarray] = None,
        boundary_phase_sign: float = 1.0,
        elastic_mode: Optional[str] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """단일 파동 시퀀스 `(L, D)`를 추상 `L1` 단위 복소 파동 `s ∈ ℂ^d`로 인코딩한다 (`PoC · Base · Elastic` 통합)."""
        backend = get_compute_backend()
        if self.n_layers >= 2:
            sl = self._resolve_active_slice(elastic_mode=elastic_mode)
            use_std_slice = sl.use_std_slice
            d_act = sl.d_act
            l_act = sl.l_act
            mixer_use = self.mixer_std if (use_std_slice and self.mixer_std is not None and d_act == self.std_dim) else self.mixer

            if d_act < self.wave_dim:
                # 마트료시카 주파수 슬라이스 정규화: 앞 d_act 빈의 에너지를 단위 구면에 보존!
                gain = np.float32(math.sqrt(float(self.wave_dim) / float(d_act)))
                H = (seq_waves[:, :d_act] * gain).astype(np.complex64)
                bare_act = (bare_waves[:, :d_act] * gain).astype(np.complex64) if (bare_waves is not None) else None
            else:
                H = seq_waves.astype(np.complex64)
                bare_act = bare_waves

            psi_fwd_last = H
            psi_refl_last = np.zeros_like(H)
            inner_b_sign = 1.0 if self.single_boundary_neg else boundary_phase_sign
            for l_idx in range(l_act):
                gf = self.spec_gate_fwd[l_idx][:d_act]
                gr = self.spec_gate_refl[l_idx][:d_act]
                if use_time_reflection:
                    mixed_l, psi_fwd_last, psi_refl_last = mixer_use.mix(
                        H,
                        bare_waves=(bare_act if l_idx == 0 else H),
                        boundary_phase_sign=(inner_b_sign if l_idx == 0 else 1.0),
                        gate_fwd=gf,
                        gate_refl=gr,
                    )
                else:
                    mixed_l = mixer_use.forward_only(H)
                    psi_fwd_last = mixed_l
                    psi_refl_last = np.zeros_like(mixed_l)
                W_l = self.W_layers[l_idx][:d_act, :d_act]
                b_l = self.b_layers[l_idx][:d_act]
                Z_l = backend.complex_linear_batch(mixed_l, W_l, b_l)
                base_h = mixed_l if l_idx == 0 else H
                H = backend.phase_gate_res_norm(base_h, Z_l, float(self.res_alpha[l_idx]))
                if self.use_ffn and l_idx < len(self.W_ffn):
                    Wf = self.W_ffn[l_idx][:d_act, :d_act]
                    bf = self.b_ffn[l_idx][:d_act]
                    Z_f = backend.complex_linear_batch(H, Wf, bf)
                    fa = float(self.ffn_alpha[l_idx]) if l_idx < len(self.ffn_alpha) else 0.35
                    H = backend.phase_gate_res_norm(H, Z_f, fa)
                if self.has_selective_delta:
                    if self.sd_tok is not None and l_idx == (self.std_layers - 1 if self.elastic_enabled else l_act - 1):
                        H = self.sd_tok.forward_single(H)
                    if (not use_std_slice) and self.sd_deep is not None and l_idx == (l_act - 1) and (self.elastic_enabled and l_act > self.std_layers):
                        H = self.sd_deep.forward_single(H)

            if self.has_unified_field and self.uwf_coupler is not None:
                H = self._apply_uwf_coupler_single(H)

            pooled, born_w = self._pool_born_energy(H)
            if use_std_slice and self.W_out_std.size > 0:
                u_out = (pooled @ self.W_out_std + self.b_out_std).astype(np.complex64)
            else:
                u_out = (pooled @ self.W_out[:d_act, :d_act] + self.b_out[:d_act]).astype(np.complex64)
            nrm = float(np.sqrt(np.sum(np.abs(u_out) ** 2) + 1e-8))
            s_unit = (u_out / nrm).astype(np.complex64)
            # Step 21-A: 곤충 버섯체(Kenyon Cells) 0-파라미터 희소 확장 + 전역 APL k-WTA (기함수 → 180° ANC 무손상!)
            if self.has_prism_dynamics and self.mushroom_ortho is not None and abs(float(self.mushroom_ortho.alpha)) >= 1e-8:
                s_unit = self.mushroom_ortho.forward_batch(s_unit)
            # 다층 이중선형 J_grad((-1)^2=+1) 상쇄 방지: 고정단 부정 경계 반사(e^{iπ·n_neg})를 최종 경계 판독에 보존!
            s = (s_unit * np.float32(boundary_phase_sign)).astype(np.complex64)
            return s, {
                "mixed": H,
                "psi_fwd": psi_fwd_last,
                "psi_refl": psi_refl_last,
                "born_w": born_w,
                "pooled": pooled,
                "u2": u_out,
                "nrm": nrm,
                "s": s,
                "active_dim": d_act,
                "active_layers": l_act,
            }

        if use_time_reflection:
            mixed, psi_fwd, psi_refl = self.mixer.mix(seq_waves, bare_waves=bare_waves, boundary_phase_sign=boundary_phase_sign)
        else:
            mixed = self.mixer.forward_only(seq_waves)
            psi_fwd, psi_refl = mixed, np.zeros_like(mixed)

        W1 = self.W1_ema if use_ema else self.W1
        b1 = self.b1_ema if use_ema else self.b1
        W2 = self.W2_ema if use_ema else self.W2

        # Layer 1: 복소 스펙트럼 선형 변환 + 위상 보존 진폭 게이트
        Z1 = backend.complex_linear_batch(mixed, W1, b1)
        A1 = _phase_gated_nonlin(Z1)
        # Born-Rule 파동 에너지 풀링 (0% Softmax!)
        pooled, born_w = self._pool_born_energy(A1)
        # Layer 2: L1 추상 월드상태 복소 투영 + 단위 초구면 정규화 (`||s|| = 1`)
        u2 = (pooled @ W2).astype(np.complex64)
        nrm = float(np.sqrt(np.sum(np.abs(u2) ** 2) + 1e-8))
        s = (u2 / nrm).astype(np.complex64)
        cache = {
            "mixed": mixed,
            "psi_fwd": psi_fwd,
            "psi_refl": psi_refl,
            "Z1": Z1,
            "A1": A1,
            "born_w": born_w,
            "pooled": pooled,
            "u2": u2,
            "nrm": nrm,
            "s": s,
        }
        return s, cache

    def _backward_encode(self, cache: Dict[str, Any], ds: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """단일 시퀀스 인코딩에 대한 정확한 Wirtinger 해석적 기울기 `(dW1, db1, dW2)`."""
        s = cache["s"]
        nrm = cache["nrm"]
        # 단위 초구면 투영 기울기: `du2 = (ds - Re<ds, s> * s) / ||u2||`
        proj = float(np.real(np.vdot(s, ds)))
        du2 = ((ds - proj * s) / nrm).astype(np.complex64)

        pooled = cache["pooled"]
        dW2 = np.outer(np.conj(pooled), du2).astype(np.complex64)
        dpooled = (du2 @ np.conj(self.W2.T)).astype(np.complex64)

        # Born-rule 가중 풀링 역전파 (가중치 stop-grad 근사 + 직접 경로)
        born_w = cache["born_w"]
        dA1 = (born_w[:, None] * dpooled[None, :]).astype(np.complex64)
        dZ1 = _phase_gated_nonlin_grad(cache["Z1"], dA1)

        mixed = cache["mixed"]
        dW1 = (np.conj(mixed.T) @ dZ1).astype(np.complex64)
        db1 = np.sum(dZ1, axis=0).astype(np.complex64)
        return dW1, db1, dW2

    def predict_latent_wave(self, s_ctx: np.ndarray, mask_tag: str = "SPAN_MASK") -> Tuple[np.ndarray, Dict[str, Any]]:
        """JEPA Predictor `P_φ(s_ctx, z_pos) → ŝ_tgt ∈ ℂ^D` (표면 단어 생성 없이 추상 파동만 예측!)."""
        z_pos = _det_phase_rotor(mask_tag, self.wave_dim)
        inp = (s_ctx * z_pos).astype(np.complex64)
        u = (inp @ self.Wp + self.bp).astype(np.complex64)
        nrm = float(np.sqrt(np.sum(np.abs(u) ** 2) + 1e-8))
        pred = (u / nrm).astype(np.complex64)
        return pred, {"inp": inp, "z_pos": z_pos, "u": u, "nrm": nrm, "pred": pred}

    def encode_text(
        self,
        text: str,
        *,
        use_time_reflection: bool = True,
        elastic_mode: Optional[str] = None,
    ) -> Tuple[np.ndarray, WaveFieldFrame]:
        """텍스트를 `L0` 파동장 → `L1` 추상 복소 파동 `s ∈ ℂ^d`로 인코딩한다 (런타임 `0-BP` 읽기 전용)."""
        frame = self.projector.project_text(text)
        s, _ = self._encode_seq_forward(
            frame.seq_waves,
            use_ema=False,
            use_time_reflection=use_time_reflection,
            bare_waves=frame.bare_waves,
            boundary_phase_sign=frame.boundary_phase_sign,
            elastic_mode=elastic_mode,
        )
        return s, frame

    def encode_frames_batch(
        self,
        frames: Sequence[WaveFieldFrame],
        *,
        use_time_reflection: bool = True,
        elastic_mode: Optional[str] = None,
        dim_override: Optional[int] = None,
        layers_override: Optional[int] = None,
        span_starts: Optional[Sequence[int]] = None,
    ) -> np.ndarray:
        """`B`개 `WaveFieldFrame`을 패딩 `0%` CSR 압축 `(total_tokens, d_act)` + 영속 GPU 또는 Rust SIMD/BLAS3 행렬곱으로 일괄 인코딩한다.

        - `span_starts`가 지정되면 각 시퀀스 `i`에 대해 `H[span_starts[i]:]` 구간(예: `[C]` 선지 구간)에서만 Born 풀링을 수행한다!
        """
        if not frames:
            sl0 = self._resolve_active_slice(elastic_mode=elastic_mode, dim_override=dim_override, layers_override=layers_override)
            return np.zeros((0, sl0.d_act), dtype=np.complex64)

        gpu_acc = self._get_gpu_accelerator()
        if gpu_acc is not None and self.n_layers >= 2:
            return gpu_acc.encode_frames_batch(
                self,
                frames,
                use_time_reflection=use_time_reflection,
                elastic_mode=elastic_mode,
                dim_override=dim_override,
                layers_override=layers_override,
                span_starts=span_starts,
            )

        B = len(frames)
        if B == 1 and dim_override is None and layers_override is None and span_starts is None:
            fr = frames[0]
            s, _ = self._encode_seq_forward(
                fr.seq_waves,
                use_ema=False,
                use_time_reflection=use_time_reflection,
                bare_waves=fr.bare_waves,
                boundary_phase_sign=fr.boundary_phase_sign,
                elastic_mode=elastic_mode,
            )
            return s[None, :].astype(np.complex64)

        backend = get_compute_backend()
        use_rust = backend.use_rust()
        sl = self._resolve_active_slice(elastic_mode=elastic_mode, dim_override=dim_override, layers_override=layers_override)
        use_std_slice = sl.use_std_slice
        d_act = sl.d_act
        l_act = sl.l_act
        mixer_use = self.mixer_std if (use_std_slice and self.mixer_std is not None and d_act == self.std_dim) else self.mixer

        lengths = np.fromiter((fr.seq_waves.shape[0] for fr in frames), dtype=np.int32, count=B)
        offsets = np.empty(B + 1, dtype=np.int32)
        offsets[0] = 0
        np.cumsum(lengths, out=offsets[1:])
        total_tokens = int(offsets[B])
        b_signs = np.fromiter((float(fr.boundary_phase_sign) for fr in frames), dtype=np.float32, count=B)
        ones_signs = np.ones(B, dtype=np.float32)
        inner_b_signs = ones_signs if self.single_boundary_neg else b_signs

        gain = np.float32(math.sqrt(float(self.wave_dim) / float(d_act))) if d_act < self.wave_dim else np.float32(1.0)
        H = np.empty((total_tokens, d_act), dtype=np.complex64)
        has_bare = any(fr.bare_waves is not None for fr in frames)
        bare_b = np.empty((total_tokens, d_act), dtype=np.complex64) if has_bare else None
        for i, fr in enumerate(frames):
            s0, s1 = int(offsets[i]), int(offsets[i + 1])
            if d_act < self.wave_dim:
                H[s0:s1] = fr.seq_waves[:, :d_act] * gain
                if bare_b is not None:
                    src = fr.bare_waves if fr.bare_waves is not None else fr.seq_waves
                    bare_b[s0:s1] = src[:, :d_act] * gain
            else:
                H[s0:s1] = fr.seq_waves[:, :d_act]
                if bare_b is not None:
                    src = fr.bare_waves if fr.bare_waves is not None else fr.seq_waves
                    bare_b[s0:s1] = src[:, :d_act]

        if self.n_layers >= 2:
            for l_idx in range(l_act):
                gf = self.spec_gate_fwd[l_idx][:d_act]
                gr = self.spec_gate_refl[l_idx][:d_act]
                mixed_l = mixer_use.mix_packed(
                    H,
                    offsets,
                    inner_b_signs if l_idx == 0 else ones_signs,
                    bare_packed=(bare_b if l_idx == 0 else H),
                    gate_fwd=gf,
                    gate_refl=gr,
                    use_time_reflection=use_time_reflection,
                )
                W_l = self.W_layers[l_idx][:d_act, :d_act]
                b_l = self.b_layers[l_idx][:d_act]
                Z_l = backend.complex_linear_batch(mixed_l, W_l, b_l)
                base_h = mixed_l if l_idx == 0 else H
                H = backend.phase_gate_res_norm(base_h, Z_l, float(self.res_alpha[l_idx]))
                if self.use_ffn and l_idx < len(self.W_ffn):
                    Wf = self.W_ffn[l_idx][:d_act, :d_act]
                    bf = self.b_ffn[l_idx][:d_act]
                    Z_f = backend.complex_linear_batch(H, Wf, bf)
                    fa = float(self.ffn_alpha[l_idx]) if l_idx < len(self.ffn_alpha) else 0.35
                    H = backend.phase_gate_res_norm(H, Z_f, fa)
                if self.has_selective_delta:
                    if self.sd_tok is not None and l_idx == (self.std_layers - 1 if self.elastic_enabled else l_act - 1):
                        H = self.sd_tok.forward_packed(H, offsets)
                    if (not use_std_slice) and self.sd_deep is not None and l_idx == (l_act - 1) and (self.elastic_enabled and l_act > self.std_layers):
                        H = self.sd_deep.forward_packed(H, offsets)

            if self.has_unified_field and self.uwf_coupler is not None and abs(float(self.uwf_coupler.alpha_couple)) >= 1e-8:
                for i_u in range(B):
                    s0, s1 = int(offsets[i_u]), int(offsets[i_u + 1])
                    H[s0:s1] = self._apply_uwf_coupler_single(H[s0:s1])

            if span_starts is not None:
                pooled = np.empty((B, d_act), dtype=np.complex64)
                for i_sp in range(B):
                    s0, s1 = int(offsets[i_sp]), int(offsets[i_sp + 1])
                    st_rel = max(0, min(int(span_starts[i_sp]), max(0, (s1 - s0) - 1)))
                    seg_sp = H[s0 + st_rel : s1]
                    en_sp = np.sum(np.abs(seg_sp) ** 2, axis=-1).astype(np.float32)
                    w_sp = en_sp / (np.float32(float(np.sum(en_sp))) + np.float32(1e-8))
                    pooled[i_sp] = np.sum(seg_sp * w_sp[:, None], axis=0).astype(np.complex64)
            elif use_rust:
                pooled = get_rust_core().born_pool_packed(H, offsets)
            else:
                energies = np.sum(np.abs(H) ** 2, axis=-1).astype(np.float32)
                seg_sum = np.add.reduceat(energies, offsets[:-1]) + np.float32(1e-8)
                w_born = energies / np.repeat(seg_sum, lengths)
                pooled = np.add.reduceat((H * w_born[:, None]).astype(np.complex64), offsets[:-1], axis=0).astype(np.complex64)

            if use_std_slice and self.W_out_std.size > 0:
                u_out = backend.complex_linear_batch(pooled, self.W_out_std, self.b_out_std)
            else:
                u_out = backend.complex_linear_batch(pooled, self.W_out[:d_act, :d_act], self.b_out[:d_act])

            use_mb = bool(
                self.has_prism_dynamics
                and self.mushroom_ortho is not None
                and abs(float(self.mushroom_ortho.alpha)) >= 1e-8
            )
            if use_rust and not use_mb:
                return get_rust_core().norm_sign_batch(u_out, b_signs)
            nrm = np.sqrt(np.sum(np.abs(u_out) ** 2, axis=-1, keepdims=True) + np.float32(1e-8))
            u_unit = (u_out / nrm).astype(np.complex64)
            if use_mb:
                u_unit = self.mushroom_ortho.forward_batch(u_unit)
            return (u_unit * b_signs[:, None]).astype(np.complex64)

        # 1-layer PoC 하위 호환 배치 경로
        mixed = self.mixer.mix_packed(
            H, offsets, b_signs, bare_packed=bare_b, use_time_reflection=use_time_reflection
        )
        Z1 = backend.complex_linear_batch(mixed, self.W1, self.b1)
        A1 = _phase_gated_nonlin(Z1)
        if use_rust:
            pooled = get_rust_core().born_pool_packed(A1, offsets)
        else:
            energies = np.sum(np.abs(A1) ** 2, axis=-1).astype(np.float32)
            seg_sum = np.add.reduceat(energies, offsets[:-1]) + np.float32(1e-8)
            w_born = energies / np.repeat(seg_sum, lengths)
            pooled = np.add.reduceat((A1 * w_born[:, None]).astype(np.complex64), offsets[:-1], axis=0).astype(np.complex64)
        u2 = backend.complex_linear_batch(pooled, self.W2, None)
        nrm = np.sqrt(np.sum(np.abs(u2) ** 2, axis=-1, keepdims=True) + np.float32(1e-8))
        return (u2 / nrm).astype(np.complex64)

    def encode_texts_batch(
        self,
        texts: Sequence[str],
        *,
        use_time_reflection: bool = True,
        elastic_mode: Optional[str] = None,
        max_tokens: Optional[int] = None,
        dim_override: Optional[int] = None,
        layers_override: Optional[int] = None,
    ) -> np.ndarray:
        """다수 문장을 결정론적 유계 LRU 캐시 + 영속 GPU 또는 Rust/BLAS3 커널로 일괄 인코딩한다 (`D139_clean = True`)."""
        if not texts:
            sl0 = self._resolve_active_slice(elastic_mode=elastic_mode, dim_override=dim_override, layers_override=layers_override)
            return np.zeros((0, sl0.d_act), dtype=np.complex64)

        eff_mode = elastic_mode or self.active_elastic_mode
        if max_tokens is not None and int(max_tokens) > 0:
            cache_cap_tag = int(max_tokens)
            per_text_dyn = False
        elif self.adaptive_token_horizon:
            # Step 27: 배치 내 다른 문장 길이와 무관한 캐시 키(unbounded=0 또는 hard_cap)로 크로스-배치 100% 적중 보장!
            cache_cap_tag = int(self.adaptive_token_hard_cap) if self.adaptive_token_hard_cap is not None else 0
            per_text_dyn = True
        else:
            cache_cap_tag = int(self.projector.max_seq_len)
            per_text_dyn = False
        use_cache = bool(self.frozen and self._encode_lru_max > 0)

        def _proj_one_text(txt_val: str) -> WaveFieldFrame:
            if per_text_dyn:
                from .elastic_prism_context import AdaptiveTokenHorizon

                lim_i = AdaptiveTokenHorizon.choose_horizon(
                    txt_val, min_tokens=int(self.projector.max_seq_len), hard_cap=self.adaptive_token_hard_cap
                )[0]
                return self.projector.project_text(txt_val, max_len=lim_i)
            return self.projector.project_text(txt_val, max_len=cache_cap_tag)

        if not use_cache:
            frames = [_proj_one_text(str(t or "")) for t in texts]
            return self.encode_frames_batch(
                frames,
                use_time_reflection=use_time_reflection,
                elastic_mode=eff_mode,
                dim_override=dim_override,
                layers_override=layers_override,
            )

        t_tag = int(self.train_steps)
        cache = self._encode_lru_cache
        keys: List[Tuple[Any, ...]] = []
        miss_map: Dict[Tuple[Any, ...], str] = {}
        miss_keys_order: List[Tuple[Any, ...]] = []
        for raw_t in texts:
            s_t = str(raw_t or "")
            ck = (eff_mode, bool(use_time_reflection), cache_cap_tag, dim_override, layers_override, t_tag, s_t)
            keys.append(ck)
            if ck in cache:
                self._encode_cache_hits += 1
                cache.move_to_end(ck)
            else:
                self._encode_cache_misses += 1
                if ck not in miss_map:
                    miss_map[ck] = s_t
                    miss_keys_order.append(ck)

        if miss_keys_order:
            miss_frames = [_proj_one_text(miss_map[ck]) for ck in miss_keys_order]
            miss_waves = self.encode_frames_batch(
                miss_frames,
                use_time_reflection=use_time_reflection,
                elastic_mode=eff_mode,
                dim_override=dim_override,
                layers_override=layers_override,
            )
            for idx_m, ck in enumerate(miss_keys_order):
                cache[ck] = miss_waves[idx_m].copy()
                if len(cache) > self._encode_lru_max:
                    cache.popitem(last=False)

        return np.stack([cache[ck] for ck in keys], axis=0).astype(np.complex64)

    def encode_token_fields_batch(
        self,
        texts: Sequence[str],
        *,
        use_time_reflection: bool = True,
        elastic_mode: Optional[str] = None,
        max_tokens: Optional[int] = None,
        dim_override: Optional[int] = None,
        layers_override: Optional[int] = None,
    ) -> Tuple[List[np.ndarray], List[List[Tuple[str, str, float]]], np.ndarray]:
        """Step 20/23/26/27: 1회 토크나이징 + 결정론적 유계 LRU 캐시 + 영속 GPU/Rust SIMD로 무상한 12층 연속 파동장 `H_i ∈ ℂ^{T_i×d}`를 반환한다."""
        if not texts:
            return [], [], np.zeros((0,), dtype=np.float32)

        eff_mode = elastic_mode or self.active_elastic_mode
        if max_tokens is not None and int(max_tokens) > 0:
            eff_max_tf = int(max_tokens)
        elif self.adaptive_token_horizon:
            from .elastic_prism_context import AdaptiveTokenHorizon

            eff_max_tf = max(
                max(128, int(self.projector.max_seq_len)),
                max(
                    (AdaptiveTokenHorizon.choose_horizon(str(t or ""), min_tokens=max(128, int(self.projector.max_seq_len)), hard_cap=self.adaptive_token_hard_cap)[0] for t in texts),
                    default=max(128, int(self.projector.max_seq_len)),
                ),
            )
        else:
            eff_max_tf = max(128, int(self.projector.max_seq_len))
        use_tf_cache = bool(self.frozen and self._tokfield_lru_max > 0)
        if use_tf_cache:
            t_tag = int(self.train_steps)
            tf_cache = self._tokfield_lru_cache
            unbounded_tf = bool(max_tokens is None and self.adaptive_token_horizon and self.adaptive_token_hard_cap is None)
            cache_mt_tf = 0 if unbounded_tf else int(eff_max_tf)
            keys_tf: List[Tuple[Any, ...]] = []
            res_map_tf: Dict[Tuple[Any, ...], Tuple[np.ndarray, List[str], float]] = {}
            miss_map_tf: Dict[Tuple[Any, ...], str] = {}
            miss_order_tf: List[Tuple[Any, ...]] = []
            for raw_t in texts:
                s_t = str(raw_t or "")
                ck = (eff_mode, bool(use_time_reflection), cache_mt_tf, dim_override, layers_override, t_tag, s_t)
                keys_tf.append(ck)
                if ck in tf_cache:
                    self._tokfield_cache_hits += 1
                    tf_cache.move_to_end(ck)
                    res_map_tf[ck] = tf_cache[ck]
                else:
                    self._tokfield_cache_misses += 1
                    if ck not in miss_map_tf:
                        miss_map_tf[ck] = s_t
                        miss_order_tf.append(ck)
            if miss_order_tf:
                miss_txts = [miss_map_tf[ck] for ck in miss_order_tf]
                m_fields, m_parsed, m_bs = self._encode_token_fields_batch_uncached(
                    miss_txts,
                    use_time_reflection=use_time_reflection,
                    elastic_mode=eff_mode,
                    max_tokens=eff_max_tf,
                    dim_override=dim_override,
                    layers_override=layers_override,
                )
                max_b = int(getattr(self, "_tokfield_lru_max_bytes", 0) or 0)
                for idx_m, ck in enumerate(miss_order_tf):
                    entry = (m_fields[idx_m], m_parsed[idx_m], float(m_bs[idx_m]))
                    res_map_tf[ck] = entry
                    eb = int(entry[0].nbytes)
                    if max_b <= 0 or eb <= max_b:
                        if ck in tf_cache:
                            self._tokfield_lru_bytes = max(0, self._tokfield_lru_bytes - int(tf_cache[ck][0].nbytes))
                        tf_cache[ck] = entry
                        self._tokfield_lru_bytes += eb
                        while len(tf_cache) > self._tokfield_lru_max or (max_b > 0 and self._tokfield_lru_bytes > max_b and len(tf_cache) > 1):
                            _, old_e = tf_cache.popitem(last=False)
                            self._tokfield_lru_bytes = max(0, self._tokfield_lru_bytes - int(old_e[0].nbytes))
            out_f = [res_map_tf[ck][0] for ck in keys_tf]
            out_p = [res_map_tf[ck][1] for ck in keys_tf]
            out_b = np.asarray([res_map_tf[ck][2] for ck in keys_tf], dtype=np.float32)
            return out_f, out_p, out_b

        return self._encode_token_fields_batch_uncached(
            texts,
            use_time_reflection=use_time_reflection,
            elastic_mode=eff_mode,
            max_tokens=eff_max_tf,
            dim_override=dim_override,
            layers_override=layers_override,
        )

    def _encode_token_fields_batch_uncached(
        self,
        texts: Sequence[str],
        *,
        use_time_reflection: bool = True,
        elastic_mode: Optional[str] = None,
        max_tokens: int = 128,
        dim_override: Optional[int] = None,
        layers_override: Optional[int] = None,
    ) -> Tuple[List[np.ndarray], List[List[Tuple[str, str, float]]], np.ndarray]:
        """캐시 미스 시 실제 1회 토크나이징 + 영속 GPU/Rust SIMD 연속 토큰 파동장 계산."""
        if not texts:
            return [], [], np.zeros((0,), dtype=np.float32)

        frames: List[WaveFieldFrame] = []
        parsed_list: List[List[Tuple[str, str, float]]] = []
        for t in texts:
            fr, pr = self.projector.project_text_with_parsed(t, max_len=max_tokens)
            frames.append(fr)
            parsed_list.append(pr)

        gpu_acc = self._get_gpu_accelerator()
        if gpu_acc is not None and self.n_layers >= 2:
            out_fields, b_signs = gpu_acc.encode_token_fields_batch(
                self,
                frames,
                use_time_reflection=use_time_reflection,
                elastic_mode=elastic_mode,
                dim_override=dim_override,
                layers_override=layers_override,
            )
            return out_fields, parsed_list, b_signs

        B = len(frames)
        backend = get_compute_backend()
        sl = self._resolve_active_slice(elastic_mode=elastic_mode, dim_override=dim_override, layers_override=layers_override)
        use_std_slice = sl.use_std_slice
        d_act = sl.d_act
        l_act = sl.l_act
        mixer_use = self.mixer_std if (use_std_slice and self.mixer_std is not None and d_act == self.std_dim) else self.mixer

        lengths = np.fromiter((fr.seq_waves.shape[0] for fr in frames), dtype=np.int32, count=B)
        offsets = np.empty(B + 1, dtype=np.int32)
        offsets[0] = 0
        np.cumsum(lengths, out=offsets[1:])
        total_tokens = int(offsets[B])
        b_signs = np.fromiter((float(fr.boundary_phase_sign) for fr in frames), dtype=np.float32, count=B)
        ones_signs = np.ones(B, dtype=np.float32)
        inner_b_signs = ones_signs if self.single_boundary_neg else b_signs

        gain = np.float32(math.sqrt(float(self.wave_dim) / float(d_act))) if d_act < self.wave_dim else np.float32(1.0)
        H = np.empty((total_tokens, d_act), dtype=np.complex64)
        has_bare = any(fr.bare_waves is not None for fr in frames)
        bare_b = np.empty((total_tokens, d_act), dtype=np.complex64) if has_bare else None
        for i, fr in enumerate(frames):
            s0, s1 = int(offsets[i]), int(offsets[i + 1])
            if d_act < self.wave_dim:
                H[s0:s1] = fr.seq_waves[:, :d_act] * gain
                if bare_b is not None:
                    src = fr.bare_waves if fr.bare_waves is not None else fr.seq_waves
                    bare_b[s0:s1] = src[:, :d_act] * gain
            else:
                H[s0:s1] = fr.seq_waves[:, :d_act]
                if bare_b is not None:
                    src = fr.bare_waves if fr.bare_waves is not None else fr.seq_waves
                    bare_b[s0:s1] = src[:, :d_act]

        if self.n_layers >= 2:
            for l_idx in range(l_act):
                gf = self.spec_gate_fwd[l_idx][:d_act]
                gr = self.spec_gate_refl[l_idx][:d_act]
                mixed_l = mixer_use.mix_packed(
                    H,
                    offsets,
                    inner_b_signs if l_idx == 0 else ones_signs,
                    bare_packed=(bare_b if l_idx == 0 else H),
                    gate_fwd=gf,
                    gate_refl=gr,
                    use_time_reflection=use_time_reflection,
                )
                W_l = self.W_layers[l_idx][:d_act, :d_act]
                b_l = self.b_layers[l_idx][:d_act]
                Z_l = backend.complex_linear_batch(mixed_l, W_l, b_l)
                base_h = mixed_l if l_idx == 0 else H
                H = backend.phase_gate_res_norm(base_h, Z_l, float(self.res_alpha[l_idx]))
                if self.use_ffn and l_idx < len(self.W_ffn):
                    Wf = self.W_ffn[l_idx][:d_act, :d_act]
                    bf = self.b_ffn[l_idx][:d_act]
                    Z_f = backend.complex_linear_batch(H, Wf, bf)
                    fa = float(self.ffn_alpha[l_idx]) if l_idx < len(self.ffn_alpha) else 0.35
                    H = backend.phase_gate_res_norm(H, Z_f, fa)
                if self.has_selective_delta:
                    if self.sd_tok is not None and l_idx == (self.std_layers - 1 if self.elastic_enabled else l_act - 1):
                        H = self.sd_tok.forward_packed(H, offsets)
                    if (not use_std_slice) and self.sd_deep is not None and l_idx == (l_act - 1) and (self.elastic_enabled and l_act > self.std_layers):
                        H = self.sd_deep.forward_packed(H, offsets)
            if self.has_unified_field and self.uwf_coupler is not None and abs(float(self.uwf_coupler.alpha_couple)) >= 1e-8:
                for i_u in range(B):
                    s0, s1 = int(offsets[i_u]), int(offsets[i_u + 1])
                    H[s0:s1] = self._apply_uwf_coupler_single(H[s0:s1])
            # 토큰별 정규화 + 단일 경계 부정 부호는 각 시퀀스에 1회 보존(점 압축 없음!)
            nrm = np.sqrt(np.sum(np.abs(H) ** 2, axis=-1, keepdims=True) + np.float32(1e-8))
            H = (H / nrm).astype(np.complex64)
        else:
            mixed = self.mixer.mix_packed(H, offsets, b_signs, bare_packed=bare_b, use_time_reflection=use_time_reflection)
            Z1 = backend.complex_linear_batch(mixed, self.W1, self.b1)
            H = _c_norm(_phase_gated_nonlin(Z1), axis=-1)

        out_fields: List[np.ndarray] = []
        for i in range(B):
            s0, s1 = int(offsets[i]), int(offsets[i + 1])
            seg = H[s0:s1]
            if self.single_boundary_neg and float(b_signs[i]) < 0.0:
                seg = (seg * np.float32(-1.0)).astype(np.complex64)
            out_fields.append(seg)
        return out_fields, parsed_list, b_signs

    def encode_token_field(
        self,
        text: str,
        *,
        use_time_reflection: bool = True,
        elastic_mode: Optional[str] = None,
        max_tokens: Optional[int] = None,
    ) -> Tuple[np.ndarray, List[Tuple[str, str, float]], float]:
        """단일 문장/지문의 연속 토큰 파동장 `(H ∈ ℂ^{T×d}, parsed, b_sign)` 반환."""
        fields, parsed_list, b_signs = self.encode_token_fields_batch(
            [text],
            use_time_reflection=use_time_reflection,
            elastic_mode=elastic_mode,
            max_tokens=max_tokens,
        )
        return fields[0], parsed_list[0], float(b_signs[0])

    def _apply_doc_layers(
        self,
        S_raw: np.ndarray,
        *,
        elastic_mode: Optional[str] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """문장 파동 행렬 `S_raw (M, d)`에 계층형 문단 광학 시간 반사 스택을 적용해 `(S_ctx, s_doc)` 반환."""
        if self.n_doc_layers <= 0 or S_raw.shape[0] <= 1:
            pooled, _ = self._pool_born_energy(S_raw)
            return S_raw, _c_norm(pooled)

        gpu_acc = self._get_gpu_accelerator()
        if gpu_acc is not None and hasattr(gpu_acc, "apply_doc_layers_gpu"):
            gpu_res = gpu_acc.apply_doc_layers_gpu(self, S_raw, elastic_mode=elastic_mode)
            if gpu_res is not None:
                return gpu_res

        sl_d = self._resolve_active_slice(elastic_mode=elastic_mode)
        use_std_slice = sl_d.use_std_slice
        d_act = S_raw.shape[1]
        mixer_d = self.mixer_doc_std if (use_std_slice and self.mixer_doc_std is not None and d_act == self.std_dim) else self.mixer_doc
        assert mixer_d is not None
        backend = get_compute_backend()
        doc_off = np.array([0, S_raw.shape[0]], dtype=np.int32)
        one_sgn = np.array([1.0], dtype=np.float32)

        H_d = S_raw
        doc_use_refl = not bool(self.causal_doc_layers)
        for dl in range(self.n_doc_layers):
            gf = self.doc_gate_fwd[dl][:d_act]
            gr = self.doc_gate_refl[dl][:d_act]
            mixed_d = mixer_d.mix_packed(
                H_d,
                doc_off,
                one_sgn,
                bare_packed=H_d,
                gate_fwd=gf,
                gate_refl=gr,
                use_time_reflection=doc_use_refl,
            )
            Z_d = backend.complex_linear_batch(mixed_d, self.W_doc[dl][:d_act, :d_act], self.b_doc[dl][:d_act])
            da = float(self.doc_alpha[dl]) if dl < len(self.doc_alpha) else 0.40
            H_d = backend.phase_gate_res_norm(H_d, Z_d, da)

        # Phase 7 (v10.0): 하우스홀더 유니터리 문단 정합 변환 (`||U_doc ψ|| == ||ψ||`, 에너지 감쇠 0% · O(KD)!)
        if self.has_unitary_ops and self.U_doc_vecs.size > 0:
            u_doc_h = self._apply_unitary_householder(H_d, self.U_doc_vecs, self.U_doc_phase, inverse=False)
            H_d = backend.phase_gate_res_norm(H_d, u_doc_h, float(self.unitary_doc_alpha))

        # Step 16/17 (v12.0/v12.1): 문단 2D 멀티헤드 선택적 광학-델타 상태 추적 (`Mamba λ_t + RWKV-7 Delta`)!
        if self.has_selective_delta and self.sd_doc is not None:
            H_d = self.sd_doc.forward_packed(H_d, doc_off)

        # Step 21-A (`Prism-Field v14.1`): 비가환 루빅스 하우스홀더 교환자 + Genie 5대 잠재행동 인과 상태 동역학!
        if self.has_prism_dynamics and self.rubik_genie_doc is not None and abs(float(self.rubik_genie_doc.alpha)) >= 1e-8:
            H_d = self.rubik_genie_doc.forward_seq(H_d)

        doc_pooled, _ = self._pool_born_energy(H_d)
        if self.causal_doc_delta and H_d.shape[0] > 1:
            k_fin = np.float32(max(0.0, min(0.85, float(self.causal_final_mix))))
            s_doc = _c_norm((np.float32(1.0) - k_fin) * _c_norm(doc_pooled) + k_fin * _c_norm(H_d[-1]))
            return H_d, s_doc
        return H_d, _c_norm(doc_pooled)

    def encode_passage_doc(
        self,
        sentences: Sequence[str],
        *,
        elastic_mode: Optional[str] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Phase 3/5 계층형 2단계 광학 시간 반사 문단 인코더 (단일 무분기 배치 + Rust 가속, `0% Attention · 0% Softmax`).

        Returns:
          - `S_raw`: `(M, d)` 각 문장의 독립 복소 파동
          - `S_ctx`: `(M, d)` 문단 전체 전방향+시간반사 역전파 문맥이 결합된 문장 파동
          - `s_doc`: `(d,)` Born-Rule `|ψ|²` 풀링 전체 지문 요지 파동
        """
        sents = [str(s or "").strip() for s in sentences if str(s or "").strip()] or ["empty"]
        S_raw = self.encode_texts_batch(sents, elastic_mode=elastic_mode).astype(np.complex64)
        S_ctx, s_doc = self._apply_doc_layers(S_raw, elastic_mode=elastic_mode)
        return S_raw, S_ctx, s_doc

    @staticmethod
    def _apply_unitary_householder(
        x: np.ndarray,
        vecs: np.ndarray,
        phase: np.ndarray,
        *,
        inverse: bool = False,
    ) -> np.ndarray:
        """Phase 7/8 (v10.0/v10.5): 복소 하우스홀더 유니터리 변환 `U = Φ H_K ... H_1` 및 정확 역변환 `U† = H_1 ... H_K Φ*`.

        수학적 불변량:
          - `||U x||₂ == ||x||₂` (완전 유니터리 · 에너지 100% 보존)
          - `U†(U x) == x` (완전 가역 · 시간 반전 가추 추론 오차 `< 1e-6`)
          - `O(K·d)` 복잡도 + **Rust `ABI 8060` L1-캐시 네이티브 SIMD 즉시 가속**!
        """
        return get_compute_backend().unitary_householder(x, vecs, phase, inverse=inverse)

    def deduce_wave(
        self,
        psi_a: np.ndarray,
        psi_b: np.ndarray,
        *,
        elastic_mode: Optional[str] = None,
    ) -> np.ndarray:
        """Phase 6/7/8 (v9.0/v10.0/v10.5): 두 복소 파동 `(Ψ_a, Ψ_b)`로부터 연역 결론 파동 `Ψ̂_concl ∈ ℂ^d`을 배치 합성한다.

        `0% Attention · 0% Softmax · Rust ABI 8060 즉시 가속`:
          - `v10.5` 하이브리드 활성 시(`has_unitary_ops` & `has_lowrank_deduct`):
            정확 유니터리 `U_deduct(combo)` (`1-β`) + 저랭크 비등거리 중매항 소거 잔차 `(bind·U_b)V_b + (diff·U_d)V_d` (`β`) 결합!
          - `v10.0` 순수 유니터리 및 `v9.0` 밀집 헤드 체크포인트 100% 하위 호환.
        """
        a = np.asarray(psi_a, dtype=np.complex64)
        b = np.asarray(psi_b, dtype=np.complex64)
        single = (a.ndim == 1)
        if single:
            a = a[None, :]
            b = b[None, :]
        d_act = int(a.shape[-1])
        if (not self.has_deductive_head) and (not self.has_unitary_ops):
            out = _c_norm(a + np.float32(0.35) * b, axis=-1)
            return out[0] if single else out
        backend = get_compute_backend()
        use_bridge = bool(self.has_deductive_bridge and self.deductive_bridge is not None)
        if use_bridge:
            # Step 21-B: 비가환 켤레 결합 `a ⊙ conj(R_ω ⊙ b)` + Skinning-UV 중매항 절제 외항 보존 `outer_keep`!
            bind, diff, _ = self.deductive_bridge.compute_features(a, b)
        else:
            bind = (a * b * np.float32(math.sqrt(float(d_act)))).astype(np.complex64)
            diff = (a - b).astype(np.complex64)
        if self.has_unitary_ops and self.U_deduct_vecs.size > 0:
            combo = _c_norm(np.float32(0.65) * bind + np.float32(0.35) * diff, axis=-1)
            z_u = self._apply_unitary_householder(combo, self.U_deduct_vecs, self.U_deduct_phase, inverse=False)
            if self.has_lowrank_deduct and self.U_ded_bind_lr.size > 0:
                Ub = self.U_ded_bind_lr[:d_act, :]
                Vb = self.V_ded_bind_lr[:, :d_act]
                Ud = self.U_ded_diff_lr[:d_act, :]
                Vd = self.V_ded_diff_lr[:, :d_act]
                z_lr = (
                    backend.complex_linear_batch(backend.complex_linear_batch(bind, Ub, None), Vb, None)
                    + backend.complex_linear_batch(backend.complex_linear_batch(diff, Ud, None), Vd, None)
                ).astype(np.complex64)
                beta = np.float32(self.deduct_lr_beta)
                z_d = ((np.float32(1.0) - beta) * z_u + beta * z_lr + self.b_deduct[:d_act][None, :]).astype(np.complex64)
            elif self.unitary_only_deduct or (not self.has_deductive_head):
                z_d = (z_u + self.b_deduct[:d_act][None, :]).astype(np.complex64)
            else:
                Wb = self.W_deduct_bind[:d_act, :d_act]
                Wd = self.W_deduct_diff[:d_act, :d_act]
                bd = self.b_deduct[:d_act]
                z_lin = (backend.complex_linear_batch(bind, Wb, None) + backend.complex_linear_batch(diff, Wd, bd)).astype(np.complex64)
                z_d = (np.float32(0.60) * z_u + np.float32(0.40) * z_lin).astype(np.complex64)
        else:
            Wb = self.W_deduct_bind[:d_act, :d_act]
            Wd = self.W_deduct_diff[:d_act, :d_act]
            bd = self.b_deduct[:d_act]
            z_d = (backend.complex_linear_batch(bind, Wb, None) + backend.complex_linear_batch(diff, Wd, bd)).astype(np.complex64)
        if use_bridge:
            base_out = backend.phase_gate_res_norm(diff, z_d, float(self.deduct_alpha))
            out, _, _ = self.deductive_bridge.forward_batch(a, b, base_deduced=base_out)
        else:
            out = backend.phase_gate_res_norm(a, z_d, float(self.deduct_alpha))
        return out[0] if single else out

    def abduce_cause_wave(
        self,
        psi_effect: np.ndarray,
        psi_context: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Phase 7/10 (v10.0/v10.6): 결과 파동 `Ψ_effect`에서 정확 유니터리 역변환 `U_deduct†` (+ v10.6 대칭 저랭크 인과 투영 잔차 `R=64`)으로 최선의 원인 가설 파동 `Ψ̂_cause`을 역추적한다."""
        eff = np.asarray(psi_effect, dtype=np.complex64)
        single = (eff.ndim == 1)
        if single:
            eff = eff[None, :]
        d_act = int(eff.shape[-1])
        if self.has_unitary_ops and self.U_deduct_vecs.size > 0:
            rev = self._apply_unitary_householder(eff, self.U_deduct_vecs, self.U_deduct_phase, inverse=True)
        else:
            # 유니터리 미탑재 구버전 폴백: 시간 반전 켤레 투영
            rev = np.conj(eff).astype(np.complex64)
        if psi_context is not None:
            ctx = np.asarray(psi_context, dtype=np.complex64)
            if ctx.ndim == 1:
                ctx = ctx[None, :]
            unbound = (rev * np.conj(ctx) * np.float32(math.sqrt(float(d_act)))).astype(np.complex64)
            base_rev = _c_norm(np.float32(0.62) * unbound + np.float32(0.38) * rev, axis=-1)
            ctx_feat = unbound
        else:
            base_rev = _c_norm(rev, axis=-1)
            ctx_feat = rev

        if self.has_lowrank_abduct and self.U_abd_eff_lr.size > 0:
            backend = get_compute_backend()
            Ue = self.U_abd_eff_lr[:d_act, :]
            Ve = self.V_abd_eff_lr[:, :d_act]
            Uc = self.U_abd_ctx_lr[:d_act, :]
            Vc = self.V_abd_ctx_lr[:, :d_act]
            z_lr = (
                backend.complex_linear_batch(backend.complex_linear_batch(rev, Ue, None), Ve, None)
                + backend.complex_linear_batch(backend.complex_linear_batch(ctx_feat, Uc, None), Vc, None)
                + self.b_abduct[:d_act][None, :]
            ).astype(np.complex64)
            gamma = np.float32(self.abduct_lr_gamma)
            z_abd = ((np.float32(1.0) - gamma) * base_rev + gamma * z_lr).astype(np.complex64)
            out = backend.phase_gate_res_norm(base_rev, z_abd, float(self.abduct_alpha))
        else:
            out = base_rev
        return out[0] if single else out

    def induce_rule_wave(
        self,
        obs_waves: np.ndarray,
        *,
        counter_waves: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """Phase 7 (v10.0): 개별 관측 파동 `(K, d)`의 Born 에너지 중첩으로 일반 경향 파동을 귀납하되 표본 수 `K`와 `180° ANC` 반례로 성급한 일반화를 차단한다."""
        obs = np.asarray(obs_waves, dtype=np.complex64)
        if obs.ndim == 1:
            obs = obs[None, :]
        k_cnt = int(obs.shape[0])
        if k_cnt == 0:
            return {"rule_wave": np.zeros((self.wave_dim,), dtype=np.complex64), "sample_count": 0, "coherence": 0.0, "confidence": 0.0, "hasty_generalization_risk": True, "counterexample_min_res": 0.0}
        pooled, _ = self._pool_born_energy(obs)
        rule_w = _c_norm(pooled)
        sims = get_compute_backend().complex_sonar_resonance(obs, rule_w)
        mean_coh = float(np.mean(sims))
        min_coh = float(np.min(sims))
        # 표본 수 K 캡 (`K / (K + 3.0)`): 1건=0.25, 2건=0.40, 10건=0.77 → 소표본 과신 원천 차단!
        sample_cap = min(0.95, float(k_cnt) / (float(k_cnt) + 3.0))
        counter_min = 0.0
        counter_hit = False
        if counter_waves is not None:
            cw = np.asarray(counter_waves, dtype=np.complex64)
            if cw.ndim == 1:
                cw = cw[None, :]
            if cw.shape[0] > 0:
                c_res = get_compute_backend().complex_sonar_resonance(cw, rule_w)
                counter_min = float(np.min(c_res))
                counter_hit = bool(counter_min < -0.20)
        # 관측 내부 반례 존재 시에도 신뢰도 대폭 감쇠
        if min_coh < -0.20:
            counter_hit = True
            counter_min = min(counter_min, min_coh)
        conf = max(0.0, sample_cap * max(0.0, mean_coh) * (0.15 if counter_hit else 1.0))
        return {
            "rule_wave": rule_w,
            "sample_count": k_cnt,
            "coherence": round(mean_coh, 4),
            "min_obs_coherence": round(min_coh, 4),
            "counterexample_min_res": round(counter_min, 4),
            "counterexample_detected": counter_hit,
            "hasty_generalization_risk": bool(k_cnt < 3),
            "confidence": round(conf, 4),
        }

    def route_premise_pair(
        self,
        sent_ctx: np.ndarray,
        s_stem: np.ndarray,
        *,
        exc_indices: Optional[Sequence[int]] = None,
        s_aux: Optional[np.ndarray] = None,
    ) -> Tuple[int, int, float, bool]:
        """Phase 7 (v10.0): 장문 지문(15~30문장)에서 단순 상위 2문장이 아닌 2-홉 논리 가교 전제쌍 `(P1, P2)`을 라우팅한다.

        - `P1 = argmax Re⟨S_ctx, s_stem⟩` (발문과 가장 밀접한 앵커 전제)
        - `G = Re(S_ctx @ conj(S_ctx.T))` (문장-문장 파동 정합 행렬, 단일 BLAS/Rust 호출)
        - `P2 = argmax_{j≠P1} (0.50*max(0, G[P1,j]) + 0.35*max(0, r_stem[j]) + 0.15*exc_aux[j] - 0.50*I(G[P1,j]>0.90))`
          → `G > 0.90` 자기복제·순환 중복 전제를 억제하고 실제 개념 다리(Bridging Premise)를 선택!
        """
        m_cnt = int(sent_ctx.shape[0])
        if m_cnt <= 1:
            return 0, 0, 1.0, False
        if self.has_deductive_bridge:
            from .prism_deductive_bridge import PrimCFARMultiHopRouter

            routed = PrimCFARMultiHopRouter.route_multihop_chain(
                sent_ctx, s_stem, max_hops=2, exc_indices=exc_indices, s_aux=s_aux
            )
            ch = routed["chain"]
            if len(ch) >= 2:
                coh = float(routed["hop_coherences"][0]) if routed["hop_coherences"] else 0.0
                return int(ch[0]), int(ch[1]), coh, bool(routed["circular_warn"])
        backend = get_compute_backend()
        r_stem = backend.complex_sonar_resonance(sent_ctx, s_stem)  # (M,)
        p1 = int(np.argmax(r_stem))
        g_row = backend.complex_sonar_resonance(sent_ctx, sent_ctx[p1])  # (M,)
        aux_exc = np.zeros(m_cnt, dtype=np.float32)
        if exc_indices:
            for ei in exc_indices:
                if 0 <= int(ei) < m_cnt:
                    aux_exc[int(ei)] = 1.0
        if s_aux is not None:
            r_aux = backend.complex_sonar_resonance(sent_ctx, s_aux)
            aux_exc = np.maximum(aux_exc, np.clip(r_aux, 0.0, 1.0))
        dup_pen = (g_row > np.float32(0.90)).astype(np.float32) * np.float32(0.50)
        bridge_sc = (
            np.float32(0.50) * np.maximum(np.float32(0.0), g_row)
            + np.float32(0.35) * np.maximum(np.float32(0.0), r_stem)
            + np.float32(0.15) * aux_exc
            - dup_pen
        )
        bridge_sc[p1] = np.float32(-9.0)
        p2 = int(np.argmax(bridge_sc))
        bridge_coh = float(g_row[p2])
        circular_warn = bool(bridge_coh > 0.92)
        return p1, p2, bridge_coh, circular_warn

    def route_multihop_chain(
        self,
        sent_ctx: np.ndarray,
        s_stem: np.ndarray,
        *,
        max_hops: Optional[int] = None,
        exc_indices: Optional[Sequence[int]] = None,
        s_aux: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """Step 21-B/27: `Prim-CFAR` 단조 확장 섬 기반 무상한 가변 다중 전제 체인 라우터 (`0% Attention`)."""
        from .prism_deductive_bridge import PrimCFARMultiHopRouter

        return PrimCFARMultiHopRouter.route_multihop_chain(
            sent_ctx, s_stem, max_hops=max_hops, exc_indices=exc_indices, s_aux=s_aux
        )

    def deduce_multihop_chain(
        self,
        sent_ctx: np.ndarray,
        s_stem: np.ndarray,
        *,
        max_hops: Optional[int] = None,
        exc_indices: Optional[Sequence[int]] = None,
        s_aux: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Step 21-B: `Prim-CFAR`로 탐색된 다중홉 전제 체인 `[P1, P2, ..., Pk]`를 순차 연역 결합한다."""
        routed = self.route_multihop_chain(
            sent_ctx, s_stem, max_hops=max_hops, exc_indices=exc_indices, s_aux=s_aux
        )
        chain = routed["chain"]
        if not chain:
            return _c_norm(s_stem), routed
        acc = sent_ctx[int(chain[0])].astype(np.complex64)
        for nxt_idx in chain[1:]:
            acc = self.deduce_wave(acc, sent_ctx[int(nxt_idx)])
        return _c_norm(acc), routed

    def encode_signal_1d(self, signal: Sequence[float]) -> Tuple[np.ndarray, WaveFieldFrame]:
        """1D 연속 신호(음향·곡선·센서)를 동일 `L1` 복소 파동 공간 `ℂ^D`로 인코딩한다."""
        frame = self.projector.project_signal_1d(signal)
        s, _ = self._encode_seq_forward(frame.seq_waves, use_ema=False, use_time_reflection=True)
        return s, frame

    def encode_grid_2d(self, grid: Sequence[Sequence[float]]) -> Tuple[np.ndarray, WaveFieldFrame]:
        """2D 시각·좌표 격자를 동일 `L1` 복소 파동 공간 `ℂ^D`로 인코딩한다."""
        frame = self.projector.project_grid_2d(grid)
        s, _ = self._encode_seq_forward(frame.seq_waves, use_ema=False, use_time_reflection=True)
        return s, frame

    def compare_propositions(self, text_a: str, text_b: str, *, use_time_reflection: bool = True) -> Dict[str, Any]:
        """두 문장의 `L1` 복소 위상 공명도 `Re⟨Ψ_a, Ψ_b⟩ ∈ [-1, 1]`과 위상 판정 라벨을 반환한다."""
        sa, fa = self.encode_text(text_a, use_time_reflection=use_time_reflection)
        sb, fb = self.encode_text(text_b, use_time_reflection=use_time_reflection)
        res = float(np.real(np.vdot(sa, sb)))
        if res >= 0.45:
            verdict = "CONSTRUCTIVE_ENTAILMENT"
        elif res <= -0.18:
            verdict = "ANC_180_CONTRADICTION"
        else:
            verdict = "ORTHOGONAL_UNRELATED"
        return {
            "resonance": round(res, 4),
            "verdict": verdict,
            "roles_a": fa.role_summary,
            "roles_b": fb.role_summary,
        }

    def score_mcq_choices(
        self,
        stem_text: str,
        passage_text: str,
        choices: Sequence[Dict[str, Any]],
        *,
        is_neg: bool = False,
        min_top: Optional[float] = None,
        min_margin: Optional[float] = None,
        max_sentences: int = 48,
    ) -> Optional[Dict[str, Any]]:
        """동결 `Signal-Wave JEPA` (`0% Attention · 0% Softmax · 0-BP`) 기반 산문 객관식 계층형 문단·문장 위상 공명 & 180° ANC 채점기."""
        if not choices or len(choices) < 2:
            return None
        if is_neg and (min_margin is None) and (not self.mcq_neg_enabled):
            return None
        p_raw = str(passage_text or "").strip()
        if len(p_raw) < 24:
            return None
        eff_min_top = float(self.mcq_pos_min_top if min_top is None else min_top)
        eff_min_margin = float((self.mcq_neg_min_margin if is_neg else self.mcq_pos_min_margin) if min_margin is None else min_margin)

        # 문장 단위 분할 (줄바꿈 · 마침표 · 물음표 · 느낌표 · 다국어 문장부호 `。`)
        raw_sents = [s.strip() for s in re.split(r"(?<=[.!?。])\s+|\n+", p_raw) if len(s.strip()) >= 8]
        if not raw_sents:
            raw_sents = [p_raw]
        if self.has_deductive_bridge:
            from .prism_deductive_bridge import peel_logical_clauses

            raw_sents = peel_logical_clauses(raw_sents, max_total=max(8, int(max_sentences)))
        sents = raw_sents[: max(4, int(max_sentences))]

        backend = get_compute_backend()
        # 단일 무분기 배치 인코딩: [발문] + [지문 M문장] + [선지 C개] 를 1회 Rust/BLAS3 패스로 일괄 처리!
        choice_texts = [str(ch.get("text", "")).strip() or "empty" for ch in choices]
        all_texts = [str(stem_text or p_raw[:120])] + sents + choice_texts
        all_waves = self.encode_texts_batch(all_texts)
        m_cnt = len(sents)
        s_stem = all_waves[0]
        sent_raw = all_waves[1 : 1 + m_cnt]
        ch_mat = all_waves[1 + m_cnt :]
        sent_ctx, s_doc = self._apply_doc_layers(sent_raw)

        # Born-Rule 질의 초점 가중치 (0% Softmax!)
        stem_res = 0.60 * backend.complex_sonar_resonance(sent_raw, s_stem) + 0.40 * backend.complex_sonar_resonance(sent_ctx, s_stem)
        focus_w = (0.55 + 0.45 * np.clip(np.maximum(0.0, stem_res) ** 2, 0.0, 1.0)).astype(np.float32)

        # 단일 BLAS3/Rust 실수 투영 행렬곱 `(M, C)` + 100% 무분기 180° ANC 페널티 연산!
        r_local_mat = backend.complex_sonar_resonance_batch(sent_raw, ch_mat)  # (M, C)
        use_doc_hier = (self.n_doc_layers > 0 and m_cnt > 1)
        if use_doc_hier:
            r_ctx_mat = backend.complex_sonar_resonance_batch(sent_ctx, ch_mat)  # (M, C)
            r_doc_vec = backend.complex_sonar_resonance(ch_mat, s_doc)  # (C,)
            if self.has_deductive_head or self.has_unitary_ops:
                # Phase 7 (v10.0): 2-홉 전제쌍 라우터 `(P1, P2)` + Born 초점 `s_focus`를 단일 배치 `deduce_wave`로 1회 호출!
                q_born = np.maximum(np.float32(0.0), stem_res + np.float32(0.15)) ** 2
                w_q = q_born / (np.float32(float(np.sum(q_born))) + np.float32(1e-8))
                s_focus = _c_norm(np.sum(sent_ctx * w_q[:, None], axis=0))
                if self.has_deductive_bridge and m_cnt > 1:
                    s_chain, r_meta = self.deduce_multihop_chain(sent_ctx, s_stem, max_hops=4)
                    s_focus_ded = self.deduce_wave(s_focus, s_stem)
                    hop_cohs = r_meta.get("hop_coherences") or []
                    if len(r_meta.get("chain") or []) >= 2 and hop_cohs and not r_meta.get("circular_warn", False):
                        mean_coh = float(np.mean(hop_cohs))
                        cfar_t = float(r_meta.get("cfar_thresh", 0.15))
                        g_chain = float(max(0.0, min(0.52, (mean_coh - max(0.18, cfar_t * 0.85)) / 0.34)))
                    else:
                        g_chain = 0.0
                    s_deduced = _c_norm(np.float32(g_chain) * s_chain + np.float32(1.0 - g_chain) * s_focus_ded)
                else:
                    p1_idx, p2_idx, _, _ = self.route_premise_pair(sent_ctx, s_stem)
                    if p1_idx != p2_idx:
                        # 단일 배치 호출: [P1⊗P2, s_focus⊗s_stem] (2행 1패스!)
                        ded_pair = self.deduce_wave(
                            np.stack([sent_ctx[p1_idx], s_focus], axis=0),
                            np.stack([sent_ctx[p2_idx], s_stem], axis=0),
                        )
                        s_deduced = _c_norm(np.float32(0.45) * ded_pair[0] + np.float32(0.55) * ded_pair[1])
                    else:
                        s_deduced = self.deduce_wave(s_focus, s_stem)
                r_deduct = backend.complex_sonar_resonance(ch_mat, s_deduced)  # (C,)
                r_mat = 0.44 * r_local_mat + 0.28 * r_ctx_mat + 0.08 * r_doc_vec[None, :] + 0.20 * r_deduct[None, :]
            else:
                r_mat = 0.55 * r_local_mat + 0.35 * r_ctx_mat + 0.10 * r_doc_vec[None, :]
        else:
            if self.has_deductive_head:
                s_deduced = self.deduce_wave(sent_raw[0], s_stem)
                r_deduct = backend.complex_sonar_resonance(ch_mat, s_deduced)
                r_mat = 0.72 * r_local_mat + 0.28 * r_deduct[None, :]
            else:
                r_mat = r_local_mat

        weighted_r = r_mat * focus_w[:, None]  # (M, C)
        raw_peaks = np.max(weighted_r, axis=0).astype(np.float32)
        raw_troughs = np.min(weighted_r, axis=0).astype(np.float32)
        # 무분기(Branchless) 180° ANC 반박 페널티: `(neg_tr < -0.22) * (0.85 * neg_tr)` (if/else 0회!)
        anc_pen = (raw_troughs < np.float32(-0.22)).astype(np.float32) * (np.float32(0.85) * raw_troughs)
        net_scores = (raw_peaks + anc_pen).astype(np.float32)

        # 선지 간 공통 주제 배경 상쇄(Discriminative Contrast)
        adj_scores = (net_scores - np.float32(0.35) * np.mean(net_scores)).astype(np.float32)
        scored: List[Tuple[float, float, float, str, str]] = [
            (
                float(adj_scores[idx]),
                float(net_scores[idx]),
                float(raw_troughs[idx]),
                str(ch.get("key", "")),
                str(ch.get("text", "")),
            )
            for idx, ch in enumerate(choices)
        ]

        self._last_mcq_passage_waves: Optional[Tuple[np.ndarray, np.ndarray]] = (sent_ctx, s_doc)
        if is_neg:
            # 부정형(틀린 것/적절하지 않은 것): 가장 낮은 점수(또는 가장 깊은 180° ANC 역위상!) 선택
            scored.sort(key=lambda x: x[0])
            best_adj, best_net, best_tr, best_k, best_t = scored[0]
            sec_adj, sec_net, _, sec_k, sec_t = scored[1]
            margin = sec_adj - best_adj
            # 부정형은 타 선지가 어느 정도 지지되거나(>=0.18) 본 선지가 뚜렷한 ANC 역위상(<-0.24)일 때만 발화
            if margin < eff_min_margin or (sec_net < 0.18 and best_tr > -0.24):
                return None
            conf = min(0.92, 0.58 + min(0.20, margin * 0.85) + (0.12 if best_tr < -0.24 else 0.0))
            return {
                "choice_key": best_k,
                "answer": best_t,
                "runner_up_key": sec_k,
                "runner_up_text": sec_t,
                "confidence": round(float(conf), 4),
                "margin": round(float(margin), 4),
                "top_score": round(float(best_net), 4),
                "method_tag": "SIGNAL_WAVE_JEPA_NEG",
                "detail": f"동결 Wave-JEPA 부정/역위상 판별(선지 {best_k}, net={best_net:+.2f}, ANC={best_tr:+.2f}, margin={margin:.2f})",
            }
        else:
            scored.sort(key=lambda x: x[0], reverse=True)
            best_adj, best_net, best_tr, best_k, best_t = scored[0]
            sec_adj, sec_net, _, sec_k, sec_t = scored[1]
            margin = best_adj - sec_adj
            if best_net < eff_min_top or margin < eff_min_margin:
                return None
            conf = min(0.94, 0.60 + min(0.20, best_net * 0.35) + min(0.14, margin * 0.85))
            return {
                "choice_key": best_k,
                "answer": best_t,
                "runner_up_key": sec_k,
                "runner_up_text": sec_t,
                "confidence": round(float(conf), 4),
                "margin": round(float(margin), 4),
                "top_score": round(float(best_net), 4),
                "method_tag": "SIGNAL_WAVE_JEPA_POS",
                "detail": f"동결 Wave-JEPA 보강간섭 판별(선지 {best_k}, net={best_net:+.2f}, 2위={sec_net:+.2f}, margin={margin:.2f})",
            }

    def train_self_supervised(
        self,
        corpus_texts: Sequence[str],
        *,
        paraphrase_pairs: Optional[Sequence[Tuple[str, str]]] = None,
        epochs: int = 18,
        lr: float = 0.06,
        ema_decay: float = 0.94,
        w_jepa: float = 1.0,
        w_disp: float = 0.70,
        w_anc: float = 1.35,
        seed: int = 42,
    ) -> Dict[str, float]:
        """오픈 일반 텍스트 코퍼스(`0%` 봉인 시험 유출!)만으로 `Signal-Wave JEPA`를 자기지도 사전학습한다.

        3대 동시 손실:
          1. `L_jepa`: 마스킹된 문맥 파동 `E_θ(x_mask)` → Predictor `P_φ` → `sg(E_ξ(x_full))` 추상 파동 정렬
          2. `L_disp`: 복소 초구면 위상 분산(`mean_{i≠j} |⟨s_i, s_j⟩|²`) — 표현 붕괴 0% 수학적 보장!
          3. `L_anc`: 자동 생성 반사실(주어↔목적어 치환 · 극성 반전 · 인과 역전) `180°` ANC 역위상(`Re→-0.85`)
                      + (선택) 환언 쌍 동위상(`Re→+0.90`) 보강!
        """
        if self.frozen:
            raise PermissionError("동결(frozen=True)된 SignalWaveJEPACortex는 런타임에서 역전파 학습할 수 없습니다 (0-BP 보호).")

        rng = np.random.default_rng(seed)
        # 사전 투영(L0 복소 파동장 + 자동 반사실 구축 — 0% 시험 유출!)
        samples: List[Dict[str, Any]] = []
        for txt in corpus_texts:
            fr = self.projector.project_text(txt)
            cfs_txt = generate_structural_counterfactuals(txt)
            cf_frames = [
                self.projector.project_text(v)
                for v in cfs_txt.values()
                if v and v != txt
            ]
            samples.append({"text": txt, "frame": fr, "cfs": cf_frames})

        para_proj: List[Tuple[WaveFieldFrame, WaveFieldFrame]] = []
        for pa, pb in (paraphrase_pairs or []):
            para_proj.append((self.projector.project_text(pa), self.projector.project_text(pb)))

        n = max(1, len(samples))
        last_jepa = last_disp = last_anc = 0.0

        for ep in range(int(epochs)):
            gW1 = np.zeros_like(self.W1)
            gb1 = np.zeros_like(self.b1)
            gW2 = np.zeros_like(self.W2)
            gWp = np.zeros_like(self.Wp)
            gbp = np.zeros_like(self.bp)

            ep_jepa = ep_disp = ep_anc = 0.0
            n_anc = 0
            all_s: List[np.ndarray] = []
            all_caches: List[Dict[str, Any]] = []

            for sp in samples:
                seq = sp["frame"].seq_waves
                bare_s = sp["frame"].bare_waves
                b_sgn = sp["frame"].boundary_phase_sign
                L = seq.shape[0]
                # (1) JEPA 마스킹 예측 손실: 토큰 1~2개 구간을 마스킹해 문맥 → 전체 추상 파동 예측
                s_tgt, _ = self._encode_seq_forward(seq, use_ema=True, use_time_reflection=True, bare_waves=bare_s, boundary_phase_sign=b_sgn)
                s_full, c_full = self._encode_seq_forward(seq, use_ema=False, use_time_reflection=True, bare_waves=bare_s, boundary_phase_sign=b_sgn)
                all_s.append(s_full)
                all_caches.append(c_full)

                seq_m = seq.copy()
                bare_m = bare_s.copy() if bare_s is not None else None
                if L >= 3:
                    m_idx = int(rng.integers(0, L))
                    seq_m[m_idx] = 0.0
                    if bare_m is not None:
                        bare_m[m_idx] = 0.0
                s_ctx, c_ctx = self._encode_seq_forward(seq_m, use_ema=False, use_time_reflection=True, bare_waves=bare_m, boundary_phase_sign=b_sgn)
                pred, c_pred = self.predict_latent_wave(s_ctx, mask_tag="SPAN_MASK")
                cos_j = float(np.real(np.vdot(pred, s_tgt)))
                ep_jepa += (1.0 - cos_j)

                # dL_jepa / dpred = -w_jepa * s_tgt / n
                dpred = (-w_jepa / float(n)) * s_tgt
                p_proj = float(np.real(np.vdot(pred, dpred)))
                du_p = ((dpred - p_proj * pred) / c_pred["nrm"]).astype(np.complex64)
                gWp += np.outer(np.conj(c_pred["inp"]), du_p)
                gbp += du_p
                dinp = (du_p @ np.conj(self.Wp.T)).astype(np.complex64)
                ds_ctx = (dinp * np.conj(c_pred["z_pos"])).astype(np.complex64)
                d1, db, d2 = self._backward_encode(c_ctx, ds_ctx)
                gW1 += d1; gb1 += db; gW2 += d2

                # (3) 자동 구조 반사실 180° ANC 손실: `Re<s_full, s_cf>` → -0.85!
                for cf_fr in sp["cfs"]:
                    s_cf, c_cf = self._encode_seq_forward(
                        cf_fr.seq_waves,
                        use_ema=False,
                        use_time_reflection=True,
                        bare_waves=cf_fr.bare_waves,
                        boundary_phase_sign=cf_fr.boundary_phase_sign,
                    )
                    sim_cf = float(np.real(np.vdot(s_full, s_cf)))
                    target_cf = -0.85
                    diff = sim_cf - target_cf
                    if diff > 0.0:
                        ep_anc += diff * diff
                        n_anc += 1
                        coeff = np.float32(w_anc * 2.0 * diff / float(n))
                        d1a, dba, d2a = self._backward_encode(c_full, coeff * s_cf)
                        d1b, dbb, d2b = self._backward_encode(c_cf, coeff * s_full)
                        gW1 += (d1a + d1b); gb1 += (dba + dbb); gW2 += (d2a + d2b)

            # (3B) 환언 쌍 동위상(+0.90) 보강
            for fa, fb in para_proj:
                sa, ca = self._encode_seq_forward(fa.seq_waves, use_ema=False, use_time_reflection=True, bare_waves=fa.bare_waves, boundary_phase_sign=fa.boundary_phase_sign)
                sb, cb = self._encode_seq_forward(fb.seq_waves, use_ema=False, use_time_reflection=True, bare_waves=fb.bare_waves, boundary_phase_sign=fb.boundary_phase_sign)
                sim_p = float(np.real(np.vdot(sa, sb)))
                diff_p = 0.90 - sim_p
                if diff_p > 0.0:
                    coeff_p = np.float32(-w_anc * 1.2 * diff_p / max(1.0, float(len(para_proj))))
                    d1a, dba, d2a = self._backward_encode(ca, coeff_p * sb)
                    d1b, dbb, d2b = self._backward_encode(cb, coeff_p * sa)
                    gW1 += (d1a + d1b); gb1 += (dba + dbb); gW2 += (d2a + d2b)

            # (2) 복소 초구면 위상 분산 손실 (`L_disp`: 서로 다른 문맥 간 직교성 강제 → 붕괴 0%!)
            if len(all_s) >= 2:
                S_mat = np.stack(all_s, axis=0)  # (N, D)
                G = S_mat @ np.conj(S_mat.T)     # (N, N) Gram matrix
                np.fill_diagonal(G, 0.0)
                ep_disp = float(np.mean(np.abs(G) ** 2))
                denom = float(len(all_s) * (len(all_s) - 1))
                # `∂(Σ_{i≠j}|G_ij|^2)/∂s_i* = 2 Σ_{j≠i} G_ij s_j`
                dS = (2.0 * w_disp / denom) * (G @ S_mat)
                for i_c, c_i in enumerate(all_caches):
                    d1, db, d2 = self._backward_encode(c_i, dS[i_c].astype(np.complex64))
                    gW1 += d1; gb1 += db; gW2 += d2

            # 기울기 클리핑 + 업데이트 + EMA 갱신
            step_lr = float(lr) * (0.96 ** ep)
            for param, grad in ((self.W1, gW1), (self.b1, gb1), (self.W2, gW2), (self.Wp, gWp), (self.bp, gbp)):
                gn = float(np.linalg.norm(grad))
                if gn > 2.5:
                    grad = grad * np.float32(2.5 / gn)
                param -= np.float32(step_lr) * grad

            self.W1_ema = (ema_decay * self.W1_ema + (1.0 - ema_decay) * self.W1).astype(np.complex64)
            self.b1_ema = (ema_decay * self.b1_ema + (1.0 - ema_decay) * self.b1).astype(np.complex64)
            self.W2_ema = (ema_decay * self.W2_ema + (1.0 - ema_decay) * self.W2).astype(np.complex64)
            self.train_steps += 1

            last_jepa = ep_jepa / float(n)
            last_disp = ep_disp
            last_anc = ep_anc / max(1, n_anc)

        # 학습 후 붕괴 점검: 전체 코퍼스 비대각 평균 공명도
        S_eval = np.stack([self.encode_text(sp["text"])[0] for sp in samples], axis=0)
        G_eval = np.abs(S_eval @ np.conj(S_eval.T))
        np.fill_diagonal(G_eval, 0.0)
        off_diag_mean = float(np.sum(G_eval) / max(1, n * (n - 1)))

        self.last_train_metrics = {
            "epochs": float(epochs),
            "loss_jepa": round(last_jepa, 4),
            "loss_disp": round(last_disp, 4),
            "loss_anc": round(last_anc, 4),
            "off_diag_mean_abs_sim": round(off_diag_mean, 4),
        }
        return dict(self.last_train_metrics)

    def save_frozen(self, path: Path, *, storage_dtype: str = "fp32") -> str:
        """동결된 `Signal-Wave JEPA` 가중치를 `.npz`로 영구 저장하고 SHA-256 지문을 반환한다 (`fp32` 또는 경량 `fp16` 지원)."""
        self.freeze()
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        sdtype = "fp16" if str(storage_dtype or "fp32").strip().lower() in ("fp16", "float16", "half") else "fp32"
        meta_out = dict(self.metadata)
        meta_out["storage_precision"] = sdtype
        meta_out["calibrated_gates"] = {
            "mcq_pos_min_top": float(self.mcq_pos_min_top),
            "mcq_pos_min_margin": float(self.mcq_pos_min_margin),
            "mcq_neg_min_margin": float(self.mcq_neg_min_margin),
            "mcq_neg_enabled": bool(self.mcq_neg_enabled),
        }
        payload: Dict[str, Any] = {
            "wave_dim": np.array([self.wave_dim], dtype=np.int32),
            "n_layers": np.array([self.n_layers], dtype=np.int32),
            "std_dim": np.array([self.std_dim], dtype=np.int32),
            "std_layers": np.array([self.std_layers], dtype=np.int32),
            "n_doc_layers": np.array([self.n_doc_layers], dtype=np.int32),
            "use_ffn": np.array([1 if self.use_ffn else 0], dtype=np.int32),
            "single_boundary_neg": np.array([1 if self.single_boundary_neg else 0], dtype=np.int32),
            "max_seq_len": np.array([self.max_seq_len], dtype=np.int32),
            "seed": np.array([self.seed], dtype=np.int32),
            "train_steps": np.array([self.train_steps], dtype=np.int32),
            "storage_precision": np.array([sdtype]),
            "metadata_json": np.array([json.dumps(meta_out, ensure_ascii=False)]),
            "W1": self.W1,
            "b1": self.b1,
            "W2": self.W2,
            "W1_ema": self.W1_ema,
            "b1_ema": self.b1_ema,
            "W2_ema": self.W2_ema,
            "Wp": self.Wp,
            "bp": self.bp,
        }
        if self.n_layers >= 2:
            payload["W_layers"] = np.stack(self.W_layers, axis=0).astype(np.complex64)
            payload["b_layers"] = np.stack(self.b_layers, axis=0).astype(np.complex64)
            payload["spec_gate_fwd"] = np.stack(self.spec_gate_fwd, axis=0).astype(np.complex64)
            payload["spec_gate_refl"] = np.stack(self.spec_gate_refl, axis=0).astype(np.complex64)
            payload["res_alpha"] = np.asarray(self.res_alpha, dtype=np.float32)
            payload["ffn_alpha"] = np.asarray(self.ffn_alpha, dtype=np.float32)
            payload["W_out"] = self.W_out.astype(np.complex64)
            payload["b_out"] = self.b_out.astype(np.complex64)
            if self.use_ffn and self.W_ffn:
                payload["W_ffn"] = np.stack(self.W_ffn, axis=0).astype(np.complex64)
                payload["b_ffn"] = np.stack(self.b_ffn, axis=0).astype(np.complex64)
            if self.elastic_enabled and self.W_out_std.size > 0:
                payload["W_out_std"] = self.W_out_std.astype(np.complex64)
                payload["b_out_std"] = self.b_out_std.astype(np.complex64)
            if self.n_doc_layers > 0 and self.W_doc:
                payload["W_doc"] = np.stack(self.W_doc, axis=0).astype(np.complex64)
                payload["b_doc"] = np.stack(self.b_doc, axis=0).astype(np.complex64)
                payload["doc_gate_fwd"] = np.stack(self.doc_gate_fwd, axis=0).astype(np.complex64)
                payload["doc_gate_refl"] = np.stack(self.doc_gate_refl, axis=0).astype(np.complex64)
                payload["doc_alpha"] = np.asarray(self.doc_alpha, dtype=np.float32)
            if self.has_deductive_head:
                payload["has_deductive_head"] = np.array([1], dtype=np.int32)
                payload["W_deduct_bind"] = self.W_deduct_bind.astype(np.complex64)
                payload["W_deduct_diff"] = self.W_deduct_diff.astype(np.complex64)
                payload["b_deduct"] = self.b_deduct.astype(np.complex64)
                payload["deduct_alpha"] = np.array([self.deduct_alpha], dtype=np.float32)
            if self.has_unitary_ops:
                payload["has_unitary_ops"] = np.array([1], dtype=np.int32)
                payload["unitary_only_deduct"] = np.array([1 if self.unitary_only_deduct else 0], dtype=np.int32)
                payload["U_deduct_vecs"] = self.U_deduct_vecs.astype(np.complex64)
                payload["U_deduct_phase"] = self.U_deduct_phase.astype(np.float32)
                payload["U_doc_vecs"] = self.U_doc_vecs.astype(np.complex64)
                payload["U_doc_phase"] = self.U_doc_phase.astype(np.float32)
                payload["unitary_doc_alpha"] = np.array([self.unitary_doc_alpha], dtype=np.float32)
                payload["b_deduct"] = self.b_deduct.astype(np.complex64)
                payload["deduct_alpha"] = np.array([self.deduct_alpha], dtype=np.float32)
            if self.has_lowrank_deduct:
                payload["has_lowrank_deduct"] = np.array([1], dtype=np.int32)
                payload["U_ded_bind_lr"] = self.U_ded_bind_lr.astype(np.complex64)
                payload["V_ded_bind_lr"] = self.V_ded_bind_lr.astype(np.complex64)
                payload["U_ded_diff_lr"] = self.U_ded_diff_lr.astype(np.complex64)
                payload["V_ded_diff_lr"] = self.V_ded_diff_lr.astype(np.complex64)
                payload["deduct_lr_beta"] = np.array([self.deduct_lr_beta], dtype=np.float32)
            if self.has_lowrank_abduct:
                payload["has_lowrank_abduct"] = np.array([1], dtype=np.int32)
                payload["U_abd_eff_lr"] = self.U_abd_eff_lr.astype(np.complex64)
                payload["V_abd_eff_lr"] = self.V_abd_eff_lr.astype(np.complex64)
                payload["U_abd_ctx_lr"] = self.U_abd_ctx_lr.astype(np.complex64)
                payload["V_abd_ctx_lr"] = self.V_abd_ctx_lr.astype(np.complex64)
                payload["b_abduct"] = self.b_abduct.astype(np.complex64)
                payload["abduct_lr_gamma"] = np.array([self.abduct_lr_gamma], dtype=np.float32)
                payload["abduct_alpha"] = np.array([self.abduct_alpha], dtype=np.float32)
            if self.has_selective_delta:
                payload["has_selective_delta"] = np.array([1], dtype=np.int32)
                payload["sd_head_dim"] = np.array([self.sd_head_dim], dtype=np.int32)
                payload["use_sd_deep"] = np.array([1 if (self.use_sd_deep and self.sd_deep is not None) else 0], dtype=np.int32)
                payload["causal_doc_delta"] = np.array([1 if self.causal_doc_delta else 0], dtype=np.int32)
                payload["causal_final_mix"] = np.array([self.causal_final_mix], dtype=np.float32)
                if self.sd_tok is not None:
                    payload.update(self.sd_tok.to_npz_dict("sd_tok"))
                if self.use_sd_deep and self.sd_deep is not None:
                    payload.update(self.sd_deep.to_npz_dict("sd_deep"))
                if self.sd_doc is not None:
                    payload.update(self.sd_doc.to_npz_dict("sd_doc"))
            if self.has_unified_field and self.uwf_coupler is not None:
                payload["has_unified_field"] = np.array([1], dtype=np.int32)
                payload["uwf_scales"] = np.asarray(self.uwf_scales, dtype=np.float32)
                payload.update(self.uwf_coupler.to_npz_dict("uwf"))
            if self.has_prism_dynamics:
                payload["has_prism_dynamics"] = np.array([1], dtype=np.int32)
                if self.mushroom_ortho is not None:
                    payload.update(self.mushroom_ortho.to_npz_dict("mb"))
                if self.rubik_genie_doc is not None:
                    payload.update(self.rubik_genie_doc.to_npz_dict("rg"))
            if self.causal_doc_layers:
                payload["causal_doc_layers"] = np.array([1], dtype=np.int32)
            if self.has_deductive_bridge and self.deductive_bridge is not None:
                payload["has_deductive_bridge"] = np.array([1], dtype=np.int32)
                payload["deductive_bridge_rank"] = np.array([int(self.deductive_bridge.rank)], dtype=np.int32)
                payload.update(self.deductive_bridge.to_npz_dict("ded_bridge_"))
            if self.prism_v2:
                payload["prism_v2"] = np.array([1], dtype=np.int32)
                payload["mixer_decay_long"] = np.array([float(self.mixer.decay_long)], dtype=np.float32)
                payload["mixer_mix_weights"] = np.asarray(self.mixer.mix_weights, dtype=np.float32)
                if self.lex_table is not None and self.lex_proj is not None:
                    payload["lex_table"] = self.lex_table.astype(np.complex64)
                    payload["lex_proj"] = self.lex_proj.astype(np.complex64)
                    payload["lex_alpha"] = np.array([float(self.lex_alpha)], dtype=np.float32)
        if sdtype == "fp16":
            packed: Dict[str, Any] = {}
            for k_p, v_p in payload.items():
                if isinstance(v_p, np.ndarray) and np.iscomplexobj(v_p) and v_p.ndim >= 2 and v_p.size >= 4096:
                    packed[f"{k_p}__f16re"] = np.clip(v_p.real, -65000.0, 65000.0).astype(np.float16)
                    packed[f"{k_p}__f16im"] = np.clip(v_p.imag, -65000.0, 65000.0).astype(np.float16)
                else:
                    packed[k_p] = v_p
            np.savez(p, **packed)
        else:
            np.savez_compressed(p, **payload)
        h_sha = hashlib.sha256()
        with p.open("rb") as f_chk:
            for chunk in iter(lambda: f_chk.read(1024 * 1024), b""):
                h_sha.update(chunk)
        return h_sha.hexdigest()[:16]

    @classmethod
    def load_frozen(cls, path: Path, synonym_lexicon: Any = None) -> "SignalWaveJEPACortex":
        """저장된 동결 `.npz` 가중치(`fp32` 또는 경량 `fp16`)를 로드해 즉시 `0-BP` 추론 상태로 복원한다."""
        raw_data = np.load(Path(path), allow_pickle=False)

        class _CompatNpzView:
            """`fp16` 분할 키(`key__f16re`/`key__f16im`)를 기존 `complex64` 키처럼 투명하게 복원하는 읽기 래퍼."""

            def __init__(self, z: Any) -> None:
                self._z = z
                self._files = set(z.files)

            def __contains__(self, k: str) -> bool:
                return (k in self._files) or (f"{k}__f16re" in self._files and f"{k}__f16im" in self._files)

            def __getitem__(self, k: str) -> np.ndarray:
                if k in self._files:
                    return self._z[k]
                if f"{k}__f16re" in self._files and f"{k}__f16im" in self._files:
                    re_a = self._z[f"{k}__f16re"].astype(np.float32)
                    im_a = self._z[f"{k}__f16im"].astype(np.float32)
                    return (re_a + 1j * im_a).astype(np.complex64)
                raise KeyError(k)

        data: Any = _CompatNpzView(raw_data)
        n_layers = int(data["n_layers"][0]) if "n_layers" in data else 1
        std_dim = int(data["std_dim"][0]) if "std_dim" in data else 0
        std_layers = int(data["std_layers"][0]) if "std_layers" in data else 0
        n_doc_layers = int(data["n_doc_layers"][0]) if "n_doc_layers" in data else 0
        use_ffn = bool(int(data["use_ffn"][0])) if "use_ffn" in data else False
        single_boundary_neg = bool(int(data["single_boundary_neg"][0])) if "single_boundary_neg" in data else False
        has_selective_delta = bool(int(data["has_selective_delta"][0])) if "has_selective_delta" in data else False
        sd_head_dim = int(data["sd_head_dim"][0]) if "sd_head_dim" in data else 32
        use_sd_deep = bool(int(data["use_sd_deep"][0])) if "use_sd_deep" in data else ("sd_deep_W_q" in data)
        causal_doc_delta = bool(int(data["causal_doc_delta"][0])) if "causal_doc_delta" in data else False
        causal_final_mix = float(data["causal_final_mix"][0]) if "causal_final_mix" in data else 0.38
        has_unified_field = bool(int(data["has_unified_field"][0])) if "has_unified_field" in data else False
        uwf_scales = tuple(float(x) for x in data["uwf_scales"]) if "uwf_scales" in data else None
        uwf_adaptive_kernel = bool(int(data["uwf_adaptive_kernel"][0])) if "uwf_adaptive_kernel" in data else False
        uwf_causal_wavelet = bool(int(data["uwf_causal_wavelet"][0])) if "uwf_causal_wavelet" in data else False
        uwf_dc_ortho_gamma = float(data["uwf_dc_ortho_gamma"][0]) if "uwf_dc_ortho_gamma" in data else 0.0
        has_prism_dynamics = bool(int(data["has_prism_dynamics"][0])) if "has_prism_dynamics" in data else False
        has_deductive_bridge = bool(int(data["has_deductive_bridge"][0])) if "has_deductive_bridge" in data else False
        deductive_bridge_rank = int(data["deductive_bridge_rank"][0]) if "deductive_bridge_rank" in data else 16
        causal_doc_layers = bool(int(data["causal_doc_layers"][0])) if "causal_doc_layers" in data else False
        prism_v2 = bool(int(data["prism_v2"][0])) if "prism_v2" in data else False
        lex_buckets = int(data["lex_table"].shape[0]) if "lex_table" in data else 8192
        lex_rank = int(data["lex_table"].shape[1]) if "lex_table" in data else 64
        lex_alpha = float(data["lex_alpha"][0]) if "lex_alpha" in data else 0.0
        max_seq_len = int(data["max_seq_len"][0]) if "max_seq_len" in data else 48
        obj = cls(
            wave_dim=int(data["wave_dim"][0]),
            n_layers=n_layers,
            max_seq_len=max_seq_len,
            seed=int(data["seed"][0]),
            synonym_lexicon=synonym_lexicon,
            std_dim=std_dim,
            std_layers=std_layers,
            n_doc_layers=n_doc_layers,
            use_ffn=use_ffn,
            single_boundary_neg=single_boundary_neg,
            has_selective_delta=has_selective_delta,
            sd_head_dim=sd_head_dim,
            use_sd_deep=use_sd_deep,
            causal_doc_delta=causal_doc_delta,
            causal_final_mix=causal_final_mix,
            has_unified_field=has_unified_field,
            uwf_scales=uwf_scales,
            uwf_adaptive_kernel=uwf_adaptive_kernel,
            uwf_causal_wavelet=uwf_causal_wavelet,
            uwf_dc_ortho_gamma=uwf_dc_ortho_gamma,
            has_prism_dynamics=has_prism_dynamics,
            has_deductive_bridge=has_deductive_bridge,
            deductive_bridge_rank=deductive_bridge_rank,
            causal_doc_layers=causal_doc_layers,
            prism_v2=prism_v2,
            lex_buckets=lex_buckets,
            lex_rank=lex_rank,
            lex_alpha=lex_alpha,
        )
        obj.train_steps = int(data["train_steps"][0])
        if "metadata_json" in data:
            try:
                obj.metadata = json.loads(str(data["metadata_json"][0]))
                cg = obj.metadata.get("calibrated_gates") or {}
                if "mcq_pos_min_top" in cg:
                    obj.mcq_pos_min_top = float(cg["mcq_pos_min_top"])
                if "mcq_pos_min_margin" in cg:
                    obj.mcq_pos_min_margin = float(cg["mcq_pos_min_margin"])
                if "mcq_neg_min_margin" in cg:
                    obj.mcq_neg_min_margin = float(cg["mcq_neg_min_margin"])
                if "mcq_neg_enabled" in cg:
                    obj.mcq_neg_enabled = bool(cg["mcq_neg_enabled"])
                if obj.metadata.get("adaptive_token_horizon"):
                    raw_hc = obj.metadata.get("adaptive_token_hard_cap", None)
                    obj.set_adaptive_token_horizon(
                        True, hard_cap=(int(raw_hc) if (raw_hc is not None and int(raw_hc) > 0) else None)
                    )
                if obj.metadata.get("has_joint_cavity"):
                    obj.has_joint_cavity = True
                    obj.joint_cavity_mix = float(obj.metadata.get("joint_cavity_mix", 0.62))
            except Exception:
                pass
        if "W1" in data:
            obj.W1 = data["W1"].astype(np.complex64)
            obj.b1 = data["b1"].astype(np.complex64)
            obj.W2 = data["W2"].astype(np.complex64)
        if "W1_ema" in data:
            obj.W1_ema = data["W1_ema"].astype(np.complex64)
            obj.b1_ema = data["b1_ema"].astype(np.complex64)
            obj.W2_ema = data["W2_ema"].astype(np.complex64)
        if "Wp" in data:
            obj.Wp = data["Wp"].astype(np.complex64)
            obj.bp = data["bp"].astype(np.complex64)
        if n_layers >= 2 and "W_layers" in data:
            wl = data["W_layers"].astype(np.complex64)
            bl = data["b_layers"].astype(np.complex64)
            gf = data["spec_gate_fwd"].astype(np.complex64)
            gr = data["spec_gate_refl"].astype(np.complex64)
            ra = data["res_alpha"].astype(np.float32)
            obj.W_layers = [wl[i] for i in range(n_layers)]
            obj.b_layers = [bl[i] for i in range(n_layers)]
            obj.spec_gate_fwd = [gf[i] for i in range(n_layers)]
            obj.spec_gate_refl = [gr[i] for i in range(n_layers)]
            obj.res_alpha = [float(ra[i]) for i in range(n_layers)]
            if "ffn_alpha" in data:
                fa = data["ffn_alpha"].astype(np.float32)
                obj.ffn_alpha = [float(fa[i]) for i in range(n_layers)]
            else:
                # 구 v7.5 호환 폴백 (기존 0.35 고정값 보존)
                obj.ffn_alpha = [0.35 for _ in range(n_layers)]
            obj.W_out = data["W_out"].astype(np.complex64)
            obj.b_out = data["b_out"].astype(np.complex64)
            if use_ffn and "W_ffn" in data:
                wf = data["W_ffn"].astype(np.complex64)
                bf = data["b_ffn"].astype(np.complex64)
                obj.W_ffn = [wf[i] for i in range(n_layers)]
                obj.b_ffn = [bf[i] for i in range(n_layers)]
            if obj.elastic_enabled and "W_out_std" in data:
                obj.W_out_std = data["W_out_std"].astype(np.complex64)
                obj.b_out_std = data["b_out_std"].astype(np.complex64)
            if n_doc_layers > 0 and "W_doc" in data:
                wd = data["W_doc"].astype(np.complex64)
                bd = data["b_doc"].astype(np.complex64)
                dgf = data["doc_gate_fwd"].astype(np.complex64)
                dgr = data["doc_gate_refl"].astype(np.complex64)
                obj.W_doc = [wd[i] for i in range(n_doc_layers)]
                obj.b_doc = [bd[i] for i in range(n_doc_layers)]
                obj.doc_gate_fwd = [dgf[i] for i in range(n_doc_layers)]
                obj.doc_gate_refl = [dgr[i] for i in range(n_doc_layers)]
                if "doc_alpha" in data:
                    da = data["doc_alpha"].astype(np.float32)
                    obj.doc_alpha = [float(da[i]) for i in range(n_doc_layers)]
                else:
                    obj.doc_alpha = [0.40 for _ in range(n_doc_layers)]
            if "has_deductive_head" in data and int(data["has_deductive_head"][0]) == 1 and "W_deduct_bind" in data:
                obj.has_deductive_head = True
                obj.W_deduct_bind = data["W_deduct_bind"].astype(np.complex64)
                obj.W_deduct_diff = data["W_deduct_diff"].astype(np.complex64)
                obj.b_deduct = data["b_deduct"].astype(np.complex64)
                obj.deduct_alpha = float(data["deduct_alpha"][0]) if "deduct_alpha" in data else 0.18
            if "has_unitary_ops" in data and int(data["has_unitary_ops"][0]) == 1 and "U_deduct_vecs" in data:
                obj.has_unitary_ops = True
                obj.unitary_only_deduct = bool(int(data["unitary_only_deduct"][0])) if "unitary_only_deduct" in data else False
                obj.U_deduct_vecs = data["U_deduct_vecs"].astype(np.complex64)
                obj.U_deduct_phase = data["U_deduct_phase"].astype(np.float32)
                obj.U_doc_vecs = data["U_doc_vecs"].astype(np.complex64)
                obj.U_doc_phase = data["U_doc_phase"].astype(np.float32)
                obj.unitary_doc_alpha = float(data["unitary_doc_alpha"][0]) if "unitary_doc_alpha" in data else 0.16
                if "b_deduct" in data:
                    obj.b_deduct = data["b_deduct"].astype(np.complex64)
                if "deduct_alpha" in data:
                    obj.deduct_alpha = float(data["deduct_alpha"][0])
            if "has_lowrank_deduct" in data and int(data["has_lowrank_deduct"][0]) == 1 and "U_ded_bind_lr" in data:
                obj.has_lowrank_deduct = True
                obj.U_ded_bind_lr = data["U_ded_bind_lr"].astype(np.complex64)
                obj.V_ded_bind_lr = data["V_ded_bind_lr"].astype(np.complex64)
                obj.U_ded_diff_lr = data["U_ded_diff_lr"].astype(np.complex64)
                obj.V_ded_diff_lr = data["V_ded_diff_lr"].astype(np.complex64)
                obj.deduct_lowrank_rank = int(obj.U_ded_bind_lr.shape[1])
                if "deduct_lr_beta" in data:
                    obj.deduct_lr_beta = float(data["deduct_lr_beta"][0])
            if "has_lowrank_abduct" in data and int(data["has_lowrank_abduct"][0]) == 1 and "U_abd_eff_lr" in data:
                obj.has_lowrank_abduct = True
                obj.U_abd_eff_lr = data["U_abd_eff_lr"].astype(np.complex64)
                obj.V_abd_eff_lr = data["V_abd_eff_lr"].astype(np.complex64)
                obj.U_abd_ctx_lr = data["U_abd_ctx_lr"].astype(np.complex64)
                obj.V_abd_ctx_lr = data["V_abd_ctx_lr"].astype(np.complex64)
                obj.abduct_lowrank_rank = int(obj.U_abd_eff_lr.shape[1])
                if "b_abduct" in data:
                    obj.b_abduct = data["b_abduct"].astype(np.complex64)
                if "abduct_lr_gamma" in data:
                    obj.abduct_lr_gamma = float(data["abduct_lr_gamma"][0])
                if "abduct_alpha" in data:
                    obj.abduct_alpha = float(data["abduct_alpha"][0])
            if has_selective_delta:
                obj.has_selective_delta = True
                obj.use_sd_deep = use_sd_deep
                obj.causal_doc_delta = causal_doc_delta
                obj.causal_final_mix = causal_final_mix
                if "sd_tok_W_q" in data:
                    obj.sd_tok = SelectiveOpticalDeltaLayer.from_npz_dict(data, "sd_tok", obj.wave_dim)
                if use_sd_deep and "sd_deep_W_q" in data:
                    obj.sd_deep = SelectiveOpticalDeltaLayer.from_npz_dict(data, "sd_deep", obj.wave_dim)
                else:
                    obj.sd_deep = None
                if "sd_doc_W_q" in data:
                    obj.sd_doc = SelectiveOpticalDeltaLayer.from_npz_dict(data, "sd_doc", obj.wave_dim)
            if has_unified_field and "uwf_M_scale" in data:
                from .unified_wave_field import (
                    CausalTelescopingWaveletBank,
                    CrossScaleWaveCoupler,
                    DyadicWaveletLensBank,
                )

                obj.has_unified_field = True
                obj.uwf_scales = tuple(float(x) for x in data["uwf_scales"]) if "uwf_scales" in data else obj.uwf_scales
                obj.uwf_coupler = CrossScaleWaveCoupler.from_npz_dict(data, obj.wave_dim, prefix="uwf")
                obj._uwf_lens_bank = (
                    CausalTelescopingWaveletBank(scales=obj.uwf_scales)
                    if obj.uwf_coupler.causal_wavelet
                    else DyadicWaveletLensBank(scales=obj.uwf_scales)
                )
                obj._uwf_lens_cache = {obj._uwf_lens_bank.scales: obj._uwf_lens_bank}
            if has_prism_dynamics:
                from .prism_field_dynamics import MushroomBodySparseOrtho, RubikGenieStateLayer

                obj.has_prism_dynamics = True
                if "mb_alpha" in data:
                    obj.mushroom_ortho = MushroomBodySparseOrtho.from_npz_dict(data, obj.wave_dim, prefix="mb")
                if "rg_alpha" in data:
                    obj.rubik_genie_doc = RubikGenieStateLayer.from_npz_dict(data, obj.wave_dim, prefix="rg")
            if has_deductive_bridge:
                from .prism_deductive_bridge import AsymmetricDeductiveBridge

                obj.has_deductive_bridge = True
                obj.deductive_bridge = AsymmetricDeductiveBridge(dim=obj.wave_dim, rank=deductive_bridge_rank)
                obj.deductive_bridge.load_npz_dict(data, prefix="ded_bridge_")
            if prism_v2:
                obj.prism_v2 = True
                obj.disable_global_bsign = True
                if "mixer_decay_long" in data:
                    dl_v = float(data["mixer_decay_long"][0])
                    mw_v = tuple(float(x) for x in data["mixer_mix_weights"]) if "mixer_mix_weights" in data else (0.36, 0.24, 0.24, 0.16)
                    obj.mixer = OpticalTimeReflectionWaveMixer(wave_dim=obj.wave_dim, decay_long=dl_v, mix_weights=mw_v)
                    if obj.elastic_enabled:
                        obj.mixer_std = OpticalTimeReflectionWaveMixer(wave_dim=obj.std_dim, decay_long=dl_v, mix_weights=mw_v)
                if "lex_table" in data and "lex_proj" in data:
                    obj.lex_table = data["lex_table"].astype(np.complex64)
                    obj.lex_proj = data["lex_proj"].astype(np.complex64)
                    obj.lex_alpha = float(data["lex_alpha"][0]) if "lex_alpha" in data else 0.0
                    obj.projector.set_learned_lexicon(obj.lex_table, obj.lex_proj, obj.lex_alpha)
        obj.freeze()
        return obj
