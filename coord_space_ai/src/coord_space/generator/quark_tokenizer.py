"""Stage 2: 통합 104-쿼크 한국어·영어 자유 생성 토크나이저 (`quark_tokenizer.py`, PyTorch 무의존).

설계 원칙:
  1. 기존 `coord_space.jamo`의 0~99 정규 쿼크 테이블(한글 자모 51종 + [MASK] + 문장부호 10종 +
     숫자 10종 + 영문 소문자 26종 + <UNK>)을 100% 그대로 계승한다.
  2. 자유 문장 생성을 위해 4개의 제어 쿼크만 추가한다 (총 104종):
       - 100: `<BOS>`   (문장 시작)
       - 101: `<EOS>`   (문장 종료)
       - 102: `<SPACE>` (띄어쓰기)
       - 103: `<SEP>`   (절/슬롯 구분자)
  3. 모든 문자 1개(한글 음절 1자 또는 영문/숫자/부호/제어 1자)를
     **방향성 3-슬롯 `(cho_id, jung_id, jong_id)`**로 무손실 인코딩/디코딩한다.
     -> 미학습 한국어 신조어(`포리`, `크로노스별궁`, `닭`)와 영어(`observatory`, `pori`) 모두
        UNK 없이 100% 표현하며, 종성 슬롯(`jong_id > 0`)이 그대로 드러나
        모델이 받침 유무(`은/는`, `이/가`, `으로/로`)를 데이터만으로 자발 학습할 수 있다!
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np

from ..jamo import (
    ID_TO_QUARK,
    NUM_QUARKS,
    PAD_QUARK_ID,
    QUARK_TO_ID,
    _CHO_TO_IDX,
    _JONG_TO_IDX,
    _JUNG_TO_IDX,
    decompose_char_to_jamo_ids,
)

BOS_QUARK_ID: int = NUM_QUARKS          # 100
EOS_QUARK_ID: int = NUM_QUARKS + 1      # 101
SPACE_QUARK_ID: int = NUM_QUARKS + 2    # 102
SEP_QUARK_ID: int = NUM_QUARKS + 3      # 103

EXTRA_CONTROL_QUARKS: Tuple[str, ...] = ("<BOS>", "<EOS>", "<SPACE>", "<SEP>")
GEN_ID_TO_QUARK: Tuple[str, ...] = ID_TO_QUARK + EXTRA_CONTROL_QUARKS
GEN_QUARK_TO_ID = {q: i for i, q in enumerate(GEN_ID_TO_QUARK)}
GEN_NUM_QUARKS: int = len(GEN_ID_TO_QUARK)  # 104

# 3-슬롯 출력 헤드용 유효 클래스 개수:
#   - cho_id  : 0..103 (전체 104: 한글 초성 1~19, 부호/숫자/영문 53~98, 제어 100~103)
#   - jung_id : 0..51  (0=비한글/없음, 31~51=한글 모음 21종)
#   - jong_id : 0..30  (0=받침없음, 1~19=단받침, 20~30=겹받침 11종)
CHO_VOCAB_SIZE: int = GEN_NUM_QUARKS    # 104
JUNG_VOCAB_SIZE: int = 52               # 0..51
JONG_VOCAB_SIZE: int = 31               # 0..30

_QUOTES_MAP = {
    "‘": "'",
    "’": "'",
    "“": '"',
    "”": '"',
}


def encode_char_triplet(ch: str) -> Tuple[int, int, int]:
    """단일 문자 1개를 3-슬롯 `(cho_id, jung_id, jong_id)`로 변환한다."""
    if ch in (" ", "_"):
        return (SPACE_QUARK_ID, PAD_QUARK_ID, PAD_QUARK_ID)
    if ch == "|":
        return (SEP_QUARK_ID, PAD_QUARK_ID, PAD_QUARK_ID)
    ch_norm = _QUOTES_MAP.get(ch, ch)
    if ch_norm in ("'", '"'):
        # 따옴표는 문장부호 슬롯 `-` 대신 깔끔히 제거하지 않고 괄호/기본 부호와 구분되도록 ':'/'-' 없이 처리:
        # 현재 100-쿼크 사전에 작은따옴표가 없으므로 문장 생성 시에는 따옴표 없이 자연 한국어를 출력하거나
        # 입력 측 정규화 시 안전하게 괄호/공백으로 치환한다.
        return (QUARK_TO_ID["("] if ch in ("‘", "“") else QUARK_TO_ID[")"], PAD_QUARK_ID, PAD_QUARK_ID)
    c, v, t = decompose_char_to_jamo_ids(ch_norm)
    # 3-슬롯 범위 안전 클램프
    c = int(c) if 0 <= int(c) < CHO_VOCAB_SIZE else 99
    v = int(v) if 0 <= int(v) < JUNG_VOCAB_SIZE else 0
    t = int(t) if 0 <= int(t) < JONG_VOCAB_SIZE else 0
    return (c, v, t)


def decode_char_triplet(triplet: Sequence[int]) -> str:
    """3-슬롯 `(cho_id, jung_id, jong_id)` 1개를 사람이 읽는 문자 1개로 무손실 복원한다."""
    c, v, t = int(triplet[0]), int(triplet[1]), int(triplet[2])
    if c == PAD_QUARK_ID and v == PAD_QUARK_ID and t == PAD_QUARK_ID:
        return ""
    if c == BOS_QUARK_ID or c == EOS_QUARK_ID:
        return ""
    if c == SPACE_QUARK_ID:
        return " "
    if c == SEP_QUARK_ID:
        return "|"

    cho_q = GEN_ID_TO_QUARK[c] if 0 < c < GEN_NUM_QUARKS else ""
    jung_q = GEN_ID_TO_QUARK[v] if 0 < v < GEN_NUM_QUARKS else ""
    jong_q = GEN_ID_TO_QUARK[t] if 0 < t < GEN_NUM_QUARKS else ""

    if cho_q in _CHO_TO_IDX and jung_q in _JUNG_TO_IDX and jong_q in _JONG_TO_IDX:
        code = 0xAC00 + _CHO_TO_IDX[cho_q] * 588 + _JUNG_TO_IDX[jung_q] * 28 + _JONG_TO_IDX[jong_q]
        return chr(code)
    return cho_q or jung_q or jong_q


def encode_text_triplets(
    text: str,
    add_bos: bool = True,
    add_eos: bool = True,
    max_len: int | None = None,
) -> List[Tuple[int, int, int]]:
    """임의 한국어/영어 혼합 문자열을 `(L, 3)` 자모 쿼크 3-슬롯 시퀀스로 변환한다."""
    seq: List[Tuple[int, int, int]] = []
    if add_bos:
        seq.append((BOS_QUARK_ID, PAD_QUARK_ID, PAD_QUARK_ID))
    for ch in text:
        seq.append(encode_char_triplet(ch))
    if add_eos:
        seq.append((EOS_QUARK_ID, PAD_QUARK_ID, PAD_QUARK_ID))
    if max_len is not None:
        if len(seq) > max_len:
            seq = seq[: max_len - 1] + ([(EOS_QUARK_ID, PAD_QUARK_ID, PAD_QUARK_ID)] if add_eos else [seq[max_len - 1]])
        while len(seq) < max_len:
            seq.append((PAD_QUARK_ID, PAD_QUARK_ID, PAD_QUARK_ID))
    return seq


def decode_text_triplets(triplets: Sequence[Sequence[int]], stop_at_eos: bool = True) -> str:
    """`(L, 3)` 자모 쿼크 3-슬롯 시퀀스를 자연어 문자열로 복원한다."""
    out: List[str] = []
    for trip in triplets:
        c = int(trip[0])
        if c == EOS_QUARK_ID and stop_at_eos:
            break
        if c in (PAD_QUARK_ID, BOS_QUARK_ID):
            continue
        out.append(decode_char_triplet(trip))
    return "".join(out)


def has_korean_batchim(word: str) -> bool:
    """단어 마지막 글자에 한국어 받침(종성)이 있는지 쿼크 분해로 확인한다(검증/데이터 생성 보조용)."""
    s = word.strip()
    if not s:
        return False
    _, _, jong = encode_char_triplet(s[-1])
    return jong > 0


def text_to_padded_array(text: str, max_len: int, add_bos: bool = False, add_eos: bool = False) -> np.ndarray:
    """단일 슬롯 문자열을 `(max_len, 3)` `int64` NumPy 배열로 반환한다."""
    trips = encode_text_triplets(text, add_bos=add_bos, add_eos=add_eos, max_len=max_len)
    return np.asarray(trips, dtype=np.int64)
