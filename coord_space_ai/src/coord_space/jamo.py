"""순수 Python 한국어 자모 쿼크 분해기 및 방향성 슬롯 인코더 (PyTorch 무의존).

설계 원칙 (docs/PHYSICS_LANGUAGE_MAPPING.md 기준):
  1. 한국어 음절(가~힣, U+AC00~U+D7A3)을 3개 방향성 퍼즐 슬롯 (초성, 중성, 종성)으로 분해한다.
  2. 초성과 단받침 종성은 동일한 기본 자음 쿼크 ID(예: ㄱ=1, ㄴ=3)를 공유하되,
     3개 슬롯의 위치 순서 (초성, 중성, 종성) 자체를 보존함으로써
     '간'(1, 31, 3)과 '낙'(3, 31, 1)의 방향성 퍼즐 차이를 완벽히 구분한다.
  3. 특수 토큰([MASK]), 문장부호, 숫자, 영문 소문자(향후 확장용)까지 단일 100개 쿼크 사전으로 수용한다.
"""

from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

PAD_QUARK_ID: int = 0

# 1~19: 19개 단일 자음 (초성 및 단받침 공용)
SINGLE_CONSONANTS: Tuple[str, ...] = (
    "ㄱ", "ㄲ", "ㄴ", "ㄷ", "ㄸ", "ㄹ", "ㅁ", "ㅂ", "ㅃ", "ㅅ",
    "ㅆ", "ㅇ", "ㅈ", "ㅉ", "ㅊ", "ㅋ", "ㅌ", "ㅍ", "ㅎ",
)

# 20~30: 11개 겹받침(복합 종성)
COMPOUND_CODAS: Tuple[str, ...] = (
    "ㄳ", "ㄵ", "ㄶ", "ㄺ", "ㄻ", "ㄼ", "ㄽ", "ㄾ", "ㄿ", "ㅀ", "ㅄ",
)

# 31~51: 21개 모음 (중성)
VOWELS: Tuple[str, ...] = (
    "ㅏ", "ㅐ", "ㅑ", "ㅒ", "ㅓ", "ㅔ", "ㅕ", "ㅖ", "ㅗ", "ㅘ",
    "ㅙ", "ㅚ", "ㅛ", "ㅜ", "ㅝ", "ㅞ", "ㅟ", "ㅠ", "ㅡ", "ㅢ", "ㅣ",
)

# 52: 특수 질문 슬롯 쿼크
MASK_TOKEN: str = "[MASK]"

# 53~62: 문장부호 (10개)
PUNCTUATIONS: Tuple[str, ...] = (".", ",", "?", "!", ":", ";", "-", "(", ")", "/")

# 63~72: 숫자 (10개)
DIGITS: Tuple[str, ...] = tuple("0123456789")

# 73~98: 영문 소문자 (26개, 추후 알파벳 확장용 예약)
LATIN_LOWER: Tuple[str, ...] = tuple("abcdefghijklmnopqrstuvwxyz")

UNK_TOKEN: str = "<UNK>"

# 유니코드 표준 한글 초성/중성/종성 테이블
_UNICODE_CHO: Tuple[str, ...] = SINGLE_CONSONANTS
_UNICODE_JUNG: Tuple[str, ...] = VOWELS
_UNICODE_JONG: Tuple[str, ...] = (
    "", "ㄱ", "ㄲ", "ㄳ", "ㄴ", "ㄵ", "ㄶ", "ㄷ", "ㄹ", "ㄺ",
    "ㄻ", "ㄼ", "ㄽ", "ㄾ", "ㄿ", "ㅀ", "ㅁ", "ㅂ", "ㅄ", "ㅅ",
    "ㅆ", "ㅇ", "ㅈ", "ㅊ", "ㅋ", "ㅌ", "ㅍ", "ㅎ",
)

# 0~99 정규 쿼크 목록 (총 100개)
ID_TO_QUARK: Tuple[str, ...] = (
    ("<PAD>",)
    + SINGLE_CONSONANTS
    + COMPOUND_CODAS
    + VOWELS
    + (MASK_TOKEN,)
    + PUNCTUATIONS
    + DIGITS
    + LATIN_LOWER
    + (UNK_TOKEN,)
)

QUARK_TO_ID: Dict[str, int] = {q: i for i, q in enumerate(ID_TO_QUARK)}
NUM_QUARKS: int = len(ID_TO_QUARK)  # 100
MASK_QUARK_ID: int = QUARK_TO_ID[MASK_TOKEN]
UNK_QUARK_ID: int = QUARK_TO_ID[UNK_TOKEN]

_CONSONANT_SET = set(SINGLE_CONSONANTS) | set(COMPOUND_CODAS)
_VOWEL_SET = set(VOWELS)
_CHO_TO_IDX = {ch: i for i, ch in enumerate(_UNICODE_CHO)}
_JUNG_TO_IDX = {ch: i for i, ch in enumerate(_UNICODE_JUNG)}
_JONG_TO_IDX = {ch: i for i, ch in enumerate(_UNICODE_JONG)}


def decompose_char_to_jamo_ids(ch: str) -> Tuple[int, int, int]:
    """단일 문자 하나를 방향성 3-슬롯 (초성 ID, 중성 ID, 종성 ID)로 분해한다."""
    code = ord(ch)
    if 0xAC00 <= code <= 0xD7A3:
        offset = code - 0xAC00
        cho_idx = offset // 588
        jung_idx = (offset % 588) // 28
        jong_idx = offset % 28
        cho_id = QUARK_TO_ID[_UNICODE_CHO[cho_idx]]
        jung_id = QUARK_TO_ID[_UNICODE_JUNG[jung_idx]]
        jong_id = QUARK_TO_ID[_UNICODE_JONG[jong_idx]] if jong_idx > 0 else PAD_QUARK_ID
        return (cho_id, jung_id, jong_id)

    if ch in _CONSONANT_SET:
        return (QUARK_TO_ID[ch], PAD_QUARK_ID, PAD_QUARK_ID)
    if ch in _VOWEL_SET:
        return (PAD_QUARK_ID, QUARK_TO_ID[ch], PAD_QUARK_ID)

    low = ch.lower()
    if low in QUARK_TO_ID:
        return (QUARK_TO_ID[low], PAD_QUARK_ID, PAD_QUARK_ID)
    return (UNK_QUARK_ID, PAD_QUARK_ID, PAD_QUARK_ID)


def encode_word_to_jamo_slots(
    word: str,
    max_syllables: int = 6,
) -> List[Tuple[int, int, int]]:
    """단어(어절) 하나를 고정 길이 max_syllables의 (초성, 중성, 종성) 쿼크 슬롯 배열로 인코딩한다."""
    slots: List[Tuple[int, int, int]] = []
    if word == MASK_TOKEN:
        slots.append((MASK_QUARK_ID, PAD_QUARK_ID, PAD_QUARK_ID))
    else:
        for ch in word[:max_syllables]:
            slots.append(decompose_char_to_jamo_ids(ch))

    while len(slots) < max_syllables:
        slots.append((PAD_QUARK_ID, PAD_QUARK_ID, PAD_QUARK_ID))
    return slots


def encode_tokens_to_jamo_ids(
    tokens: Sequence[str],
    max_syllables: int = 6,
) -> List[List[Tuple[int, int, int]]]:
    """토큰 시퀀스 전체를 (N, max_syllables, 3) 쿼크 ID 리스트로 인코딩한다."""
    return [encode_word_to_jamo_slots(tok, max_syllables=max_syllables) for tok in tokens]


def decode_jamo_slots_to_word(slots: Sequence[Sequence[int]]) -> str:
    """(초성, 중성, 종성) 쿼크 슬롯 배열을 다시 사람이 읽을 수 있는 문자열로 복원한다(검증용)."""
    chars: List[str] = []
    for cho_id, jung_id, jong_id in slots:
        if cho_id == PAD_QUARK_ID and jung_id == PAD_QUARK_ID and jong_id == PAD_QUARK_ID:
            continue
        if cho_id == MASK_QUARK_ID and jung_id == PAD_QUARK_ID and jong_id == PAD_QUARK_ID:
            chars.append(MASK_TOKEN)
            continue
        cho_q = ID_TO_QUARK[cho_id] if 0 < cho_id < NUM_QUARKS else ""
        jung_q = ID_TO_QUARK[jung_id] if 0 < jung_id < NUM_QUARKS else ""
        jong_q = ID_TO_QUARK[jong_id] if 0 < jong_id < NUM_QUARKS else ""
        if cho_q in _CHO_TO_IDX and jung_q in _JUNG_TO_IDX and jong_q in _JONG_TO_IDX:
            code = 0xAC00 + _CHO_TO_IDX[cho_q] * 588 + _JUNG_TO_IDX[jung_q] * 28 + _JONG_TO_IDX[jong_q]
            chars.append(chr(code))
        else:
            chars.append(cho_q or jung_q or jong_q)
    return "".join(chars)


# ---------------------------------------------------------------------------
# Helix v3.0 비랜덤 지형 초기화 (훈민정음 조음 지형 + 천지인 모음 지형 + D13 수직선)
# ---------------------------------------------------------------------------

# 단일 자음 조음 좌표: (조음위치[아/설/순/치/후 0..4], 기식/경음[0=예사,0.5=된,1=거센], 공명도[비음/유음], 마찰/파찰)
_CONSONANT_TOPO: Dict[str, Tuple[int, float, float, float]] = {
    "ㄱ": (0, 0.0, 0.0, 0.0),
    "ㄲ": (0, 0.5, 0.0, 0.0),
    "ㅋ": (0, 1.0, 0.0, 0.0),
    "ㄴ": (1, 0.0, 1.0, 0.0),
    "ㄷ": (1, 0.0, 0.0, 0.0),
    "ㄸ": (1, 0.5, 0.0, 0.0),
    "ㅌ": (1, 1.0, 0.0, 0.0),
    "ㄹ": (1, 0.2, 0.85, 0.2),
    "ㅁ": (2, 0.0, 1.0, 0.0),
    "ㅂ": (2, 0.0, 0.0, 0.0),
    "ㅃ": (2, 0.5, 0.0, 0.0),
    "ㅍ": (2, 1.0, 0.0, 0.0),
    "ㅅ": (3, 0.0, 0.0, 1.0),
    "ㅆ": (3, 0.5, 0.0, 1.0),
    "ㅈ": (3, 0.0, 0.0, 0.65),
    "ㅉ": (3, 0.5, 0.0, 0.65),
    "ㅊ": (3, 1.0, 0.0, 0.65),
    "ㅇ": (4, 0.0, 0.9, 0.0),
    "ㅎ": (4, 1.0, 0.0, 0.8),
}

_COMPOUND_PARTS: Dict[str, Tuple[str, str]] = {
    "ㄳ": ("ㄱ", "ㅅ"),
    "ㄵ": ("ㄴ", "ㅈ"),
    "ㄶ": ("ㄴ", "ㅎ"),
    "ㄺ": ("ㄹ", "ㄱ"),
    "ㄻ": ("ㄹ", "ㅁ"),
    "ㄼ": ("ㄹ", "ㅂ"),
    "ㄽ": ("ㄹ", "ㅅ"),
    "ㄾ": ("ㄹ", "ㅌ"),
    "ㄿ": ("ㄹ", "ㅍ"),
    "ㅀ": ("ㄹ", "ㅎ"),
    "ㅄ": ("ㅂ", "ㅅ"),
}

# 모음 지형: (양성/음성[+1=양,-1=음,0=중], 전설/후설[-1..+1], 고저[-1=저,+1=고], 원순[0/1], 반모음글라이드[0/1])
_VOWEL_TOPO: Dict[str, Tuple[float, float, float, float, float]] = {
    "ㅏ": (+1.0, 0.0, -1.0, 0.0, 0.0),
    "ㅐ": (+0.8, +0.8, -0.5, 0.0, 0.3),
    "ㅑ": (+1.0, +0.2, -0.8, 0.0, 1.0),
    "ㅒ": (+0.8, +0.9, -0.4, 0.0, 1.0),
    "ㅓ": (-1.0, -0.4, 0.0, 0.0, 0.0),
    "ㅔ": (-0.6, +0.8, +0.1, 0.0, 0.3),
    "ㅕ": (-1.0, -0.2, 0.0, 0.0, 1.0),
    "ㅖ": (-0.6, +0.9, +0.2, 0.0, 1.0),
    "ㅗ": (+1.0, -0.8, +0.4, 1.0, 0.0),
    "ㅘ": (+1.0, -0.3, -0.3, 0.7, 1.0),
    "ㅙ": (+0.9, +0.4, -0.1, 0.7, 1.0),
    "ㅚ": (+0.6, +0.6, +0.4, 0.9, 0.4),
    "ㅛ": (+1.0, -0.6, +0.5, 1.0, 1.0),
    "ㅜ": (-1.0, -0.9, +0.9, 1.0, 0.0),
    "ㅝ": (-1.0, -0.5, +0.3, 0.7, 1.0),
    "ㅞ": (-0.7, +0.4, +0.4, 0.7, 1.0),
    "ㅟ": (-0.6, +0.8, +0.9, 0.9, 0.4),
    "ㅠ": (-1.0, -0.7, +0.9, 1.0, 1.0),
    "ㅡ": (0.0, -0.5, +0.9, 0.0, 0.0),
    "ㅢ": (0.0, +0.2, +0.9, 0.0, 0.8),
    "ㅣ": (0.0, +1.0, +1.0, 0.0, 0.0),
}


def build_topographic_quark_coords(d_q: int = 24) -> List[List[float]]:
    """인간 감각 지형(훈민정음 조음 좌표 + 천지인 모음 지형 + D13 수직선)을 반영한 비랜덤 쿼크 초기 좌표.

    반환: (NUM_QUARKS, d_q) 2D float 리스트 (id=0은 영벡터, 1..99는 단위 L2 노름 정규화).
    """
    if d_q < 20:
        raise ValueError(f"지형 초기화를 위해 d_q >= 20 이어야 합니다 (입력: {d_q}).")

    coords: List[List[float]] = []

    def _fill_consonant(vec: List[float], ch: str, weight: float = 1.0) -> None:
        place, asp, son, fric = _CONSONANT_TOPO[ch]
        vec[0] += weight * 1.0  # 자음 범주 축
        vec[1 + place] += weight * 1.1  # 조음 위치 5축 (1..5)
        vec[6] += weight * asp          # 기식/경음 축
        vec[7] += weight * son          # 비음/유음 공명 축
        vec[8] += weight * fric         # 마찰/파찰 축

    for qid, token in enumerate(ID_TO_QUARK):
        vec = [0.0] * d_q
        if qid == PAD_QUARK_ID:
            coords.append(vec)
            continue

        if token in _CONSONANT_TOPO:
            _fill_consonant(vec, token, 1.0)
        elif token in _COMPOUND_PARTS:
            c1, c2 = _COMPOUND_PARTS[token]
            _fill_consonant(vec, c1, 0.55)
            _fill_consonant(vec, c2, 0.55)
            vec[9] = 0.9  # 겹받침 결합 축
        elif token in _VOWEL_TOPO:
            yinyang, front, height, rnd, glide = _VOWEL_TOPO[token]
            vec[10] = 1.0         # 모음 범주 축
            vec[11] = yinyang     # 양성/음성 축
            vec[12] = front       # 전설/후설 축
            vec[13] = height      # 고모음/저모음 축
            vec[14] = rnd         # 원순성 축
            vec[15] = glide       # 이중모음 글라이드 축
        elif token in DIGITS:
            v = float(int(token))
            frac = v / 9.0
            vec[16] = 1.0                        # 숫자 범주 축 (D13 수직선)
            vec[17] = (frac - 0.5) * 2.0         # 연속 수직선 위치 [-1, +1]
            vec[18] = math.sin(math.pi * frac)   # 연속 곡률 좌표 1
            vec[19] = math.cos(math.pi * frac)   # 연속 곡률 좌표 2
            if d_q > 20:
                vec[20] = 0.45 if int(v) % 2 == 1 else -0.45  # 홀/짝 위상
        elif token == MASK_TOKEN:
            vec[16] = -0.8
            vec[17] = 1.2
            vec[18] = 1.2
        elif token in PUNCTUATIONS:
            idx = PUNCTUATIONS.index(token)
            ang = 2.0 * math.pi * idx / max(1, len(PUNCTUATIONS))
            vec[16] = -0.5
            vec[18] = math.cos(ang)
            vec[19] = math.sin(ang)
        elif token in LATIN_LOWER:
            idx = LATIN_LOWER.index(token)
            ang = 2.0 * math.pi * idx / 26.0
            vec[10] = -0.5
            vec[17] = (idx / 25.0 - 0.5) * 2.0
            vec[18] = math.cos(ang)
            vec[19] = math.sin(ang)
        else:  # <UNK>
            vec[16] = -1.0
            vec[17] = -1.0

        # 미세한 결정론적 고주파 위상을 남은 축(20..d_q-1)에 부여해 99개 쿼크가 초기부터 유일하게 분리되도록 보장
        for k in range(20, d_q):
            phase = (qid * 1.61803398875 + (k - 19) * 0.73) * math.pi
            vec[k] += 0.28 * math.sin(phase)

        norm = math.sqrt(sum(x * x for x in vec)) + 1e-8
        coords.append([x / norm for x in vec])
    return coords
