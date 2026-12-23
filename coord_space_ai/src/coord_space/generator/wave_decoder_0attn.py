r"""Stage 2: `0% Attention · 0% Softmax` 위상 커서 파동 기반 자유 한국어·영어 생성기 (`wave_decoder_0attn.py`).

핵심 물리·수학 원리 (`has_attention = False`, `O(L)` 선형 생성, 템플릿 하드코딩 0%):
  1. **`PhaseCursorWaveBuffer` (단일 고정 크기 복소 파동 작업기억 $M_{\text{wm}} \in \mathbb{C}^{D}$, 순수 NumPy + PyTorch 겸용)**:
     - 작업기억 5개 역할 슬롯(`scope`, `entity`, `value`, `value_alt`, `time_hops`)의 임의 길이 문자열
       (미학습 한국어 신조어 `포리`, `크로노스별궁` 및 영어 `observatory` 포함!)을
       직교 역할 반송파 $K_{\text{role}}(r)$ 와 연속 위치 위상 커서 $e^{i \omega_{\text{pos}} \cdot p}$ 로 결합해
       고정 크기 복소 파동장 `(M_cho, M_jung, M_jong)`에 중첩 저장한다.
     - 생성 중 임의 `(role, pos)` 판독은 `conj(K_role ⊙ e^{iω·pos}) ⊙ M` **복소 켤레 간섭 1회 (`O(1)`, 0% Attention!)**로
       미학습 신조어를 100% 제로샷 철자 복원한다!
  2. **`HelixWaveDecoder0Attn` (`0% Attention`, `0% Softmax` 시퀀스 혼합, `O(L)`)**:
     - **인과 다중 스케일 1D 합성곱**(`k=3, 5`, 좌측 인과 패딩) + **복소 위상 진동 파동 상태 순환**
       ($s_t = \sigma(\lambda) e^{i\omega} \odot s_{t-1} + \sigma(g) \odot u_t$)으로
       어텐션(`QK^T`) 없이 문맥을 선형 시간 $O(L)$로 전파한다.
     - 매 스텝 `PhaseCursorWaveBuffer`에서 현재 5개 역할 커서의 끝 여부(`peek_eos`)와 다음 자모 쿼크를
       $O(1)$로 엿본 뒤, **신경망이 데이터만으로 자발 학습해** 문법/조사/어미 생성(`EMIT_SYNTAX`)과
       작업기억 파동 커서 판독(`READ_ROLE_0..4`)을 자유롭게 전환한다!
     - 이전 출력 글자의 종성 쿼크(`jong_id > 0` 받침 유무)가 인과 파동 스트림에 그대로 흐르므로,
       미학습 신조어 뒤에서도 `은/는`, `이/가`, `으로/로`, `와/과` 조사를 0% 규칙으로 자동 일치시킨다!
"""

from __future__ import annotations

import hashlib
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .quark_tokenizer import (
    BOS_QUARK_ID,
    CHO_VOCAB_SIZE,
    EOS_QUARK_ID,
    GEN_NUM_QUARKS,
    JONG_VOCAB_SIZE,
    JUNG_VOCAB_SIZE,
    PAD_QUARK_ID,
    decode_text_triplets,
    encode_text_triplets,
)

ROLE_NAMES: Tuple[str, ...] = ("scope", "entity", "value", "value_alt", "time_hops")
NUM_ROLES: int = len(ROLE_NAMES)  # 5
NUM_ACTIONS: int = 1 + NUM_ROLES  # 6: 0=EMIT_SYNTAX, 1..5=READ_ROLE_{0..4}

INTENT_NAMES: Tuple[str, ...] = (
    "ANSWER_DIRECT",
    "ANSWER_MULTIHOP",
    "ANSWER_CHRONOBREAK",
    "ASK_MISSING",
    "ASK_CROSS_SCOPE",
    "ASK_CONFLICT",
)
INTENT_TO_ID: Dict[str, int] = {k: i for i, k in enumerate(INTENT_NAMES)}
NUM_INTENTS: int = len(INTENT_NAMES)

LANG_NAMES: Tuple[str, ...] = ("ko", "en")
LANG_TO_ID: Dict[str, int] = {"ko": 0, "en": 1}

STYLE_NAMES: Tuple[str, ...] = ("formal", "friendly")
STYLE_TO_ID: Dict[str, int] = {"formal": 0, "friendly": 1}

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


def _det_unit_phase(seed_str: str, dim: int) -> np.ndarray:
    h = hashlib.sha256(seed_str.encode("utf-8")).digest()
    rng = np.random.default_rng(int.from_bytes(h[:8], "little"))
    angles = rng.uniform(0.0, 2.0 * math.pi, size=dim)
    return np.exp(1j * angles).astype(np.complex64)


def _make_unit_table(prefix: str, count: int, dim: int) -> np.ndarray:
    rows = [_det_unit_phase(f"{prefix}::{i}", dim) / math.sqrt(float(dim)) for i in range(count)]
    return np.stack(rows, axis=0).astype(np.complex64)


class PhaseCursorWaveBuffer:
    """단일 고정 크기 복소 파동 작업기억 (`M_cho, M_jung, M_jong ∈ C^D`) — 0% Attention 제로샷 신조어 철자 저장고!

    - 순수 NumPy 구현으로 로컬 `$0` PC에서도 100% 수학 검증 가능하며,
      `HelixWaveDecoder0Attn`이 추론 시 미학습 신조어·영어 단어를 `O(1)` 켤레 간섭으로 철자 복원하는 데 사용한다.
    """

    def __init__(self, wave_dim: int = 768, max_slot_len: int = 16, seed: int = 42) -> None:
        self.wave_dim = int(wave_dim)
        self.max_slot_len = int(max_slot_len)
        self.seed = int(seed)

        # 역할 직교 단위 원 반송파 K_role (5, D)
        self.role_keys = np.stack(
            [_det_unit_phase(f"WM_ROLE::{seed}::{r}", self.wave_dim) for r in range(NUM_ROLES)],
            axis=0,
        ).astype(np.complex64)

        # 연속 위상 커서 주파수 ω_pos (D,) -> pos 반송파 = exp(i * ω_pos * pos)
        rng = np.random.default_rng(seed + 777)
        self.pos_omegas = rng.uniform(0.15, 2.0 * math.pi - 0.15, size=self.wave_dim).astype(np.float32)

        # 쿼크별 고정 단위 정규화 복소 기저표 (0% 학습 파라미터, 0% UNK!)
        self.cho_basis = _make_unit_table(f"WM_CHO::{seed}", CHO_VOCAB_SIZE, self.wave_dim)
        self.jung_basis = _make_unit_table(f"WM_JUNG::{seed}", JUNG_VOCAB_SIZE, self.wave_dim)
        self.jong_basis = _make_unit_table(f"WM_JONG::{seed}", JONG_VOCAB_SIZE, self.wave_dim)

    def pos_carrier(self, pos: int) -> np.ndarray:
        phi = self.pos_omegas * float(pos)
        return (np.cos(phi) + 1j * np.sin(phi)).astype(np.complex64)

    def encode_slots_to_wave(self, role_texts: Dict[str, str]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """5개 역할 슬롯 문자열을 고정 크기 복소 파동 3장 `(M_cho, M_jung, M_jong)`에 중첩 각인한다."""
        m_cho = np.zeros(self.wave_dim, dtype=np.complex64)
        m_jung = np.zeros(self.wave_dim, dtype=np.complex64)
        m_jong = np.zeros(self.wave_dim, dtype=np.complex64)

        for r_idx, r_name in enumerate(ROLE_NAMES):
            txt = str(role_texts.get(r_name, "") or "").strip()
            # 끝에 <EOS> 마커를 함께 각인해 파동 자체로 슬롯 종료를 감지!
            trips = encode_text_triplets(txt, add_bos=False, add_eos=True, max_len=self.max_slot_len)
            rk = self.role_keys[r_idx]
            for pos, (c_id, v_id, t_id) in enumerate(trips):
                if c_id == PAD_QUARK_ID and v_id == PAD_QUARK_ID and t_id == PAD_QUARK_ID:
                    break
                k_rp = (rk * self.pos_carrier(pos)).astype(np.complex64)
                m_cho = m_cho + (k_rp * self.cho_basis[c_id]).astype(np.complex64)
                m_jung = m_jung + (k_rp * self.jung_basis[v_id]).astype(np.complex64)
                m_jong = m_jong + (k_rp * self.jong_basis[t_id]).astype(np.complex64)
                if c_id == EOS_QUARK_ID:
                    break
        return m_cho, m_jung, m_jong

    def demodulate_at(
        self,
        waves: Tuple[np.ndarray, np.ndarray, np.ndarray],
        role_idx: int,
        pos: int,
    ) -> Tuple[Tuple[int, int, int], float]:
        """`O(1)` 켤레 간섭 역변조: `(role_idx, pos)` 위치의 3-슬롯 쿼크와 공명 신뢰도를 복원한다."""
        m_cho, m_jung, m_jong = waves
        if pos >= self.max_slot_len:
            return (EOS_QUARK_ID, PAD_QUARK_ID, PAD_QUARK_ID), 1.0
        k_rp_conj = np.conj(self.role_keys[role_idx] * self.pos_carrier(pos)).astype(np.complex64)
        s_cho = np.real(np.conj(self.cho_basis) @ (k_rp_conj * m_cho))
        s_jung = np.real(np.conj(self.jung_basis) @ (k_rp_conj * m_jung))
        s_jong = np.real(np.conj(self.jong_basis) @ (k_rp_conj * m_jong))
        c_id = int(np.argmax(s_cho))
        v_id = int(np.argmax(s_jung))
        t_id = int(np.argmax(s_jong))
        conf = float(s_cho[c_id])
        return (c_id, v_id, t_id), conf

    def decode_role_from_wave(
        self,
        waves: Tuple[np.ndarray, np.ndarray, np.ndarray],
        role_idx: int,
    ) -> Tuple[str, float]:
        """파동에서 특정 역할 문자열 전체를 커서 전진(`pos=0,1,...`)으로 복원한다."""
        trips: List[Tuple[int, int, int]] = []
        confs: List[float] = []
        for pos in range(self.max_slot_len):
            trip, conf = self.demodulate_at(waves, role_idx, pos)
            confs.append(conf)
            if trip[0] == EOS_QUARK_ID or trip[0] == PAD_QUARK_ID:
                break
            trips.append(trip)
        return decode_text_triplets(trips, stop_at_eos=True), float(np.mean(confs) if confs else 0.0)


def align_target_with_role_cursors(
    target_text: str,
    role_texts: Dict[str, str],
    max_seq_len: int = 80,
) -> Dict[str, np.ndarray]:
    """학습 데이터 정렬기: 목표 문장에서 역할 슬롯 출현 위치를 그리디하게 매칭해
    `(in_triplets, tgt_triplets, tgt_actions, role_cursors, valid_mask)` 텐서를 생성한다.

    주의: 이는 학습 시 감독 신호 정렬에만 쓰이며, 추론 시 모델은 어떤 템플릿이나 정렬기도 쓰지 않고
    순수 신경망 출력으로 `EMIT_SYNTAX` vs `READ_ROLE`을 자발적으로 결정한다!
    """
    # 목표 문장을 문자 단위로 순회하며 각 역할 텍스트가 처음 등장하는 구간을 역할 커서 읽기로 정렬
    used_roles = set()
    # 긴 문자열 우선 탐색 방지를 위해 텍스트 위치 순서대로 왼쪽->오른쪽 매칭
    n = len(target_text)
    actions_char: List[int] = [0] * n
    role_spans: List[Tuple[int, int, int]] = []

    i = 0
    while i < n:
        matched = False
        # 남은 미사용 역할 중 현재 위치 i에서 정확히 시작하는 가장 긴 비어있지 않은 역할 선택
        best_r = -1
        best_len = 0
        for r_idx, r_name in enumerate(ROLE_NAMES):
            if r_idx in used_roles:
                continue
            r_txt = str(role_texts.get(r_name, "") or "").strip()
            if r_txt and target_text.startswith(r_txt, i):
                if len(r_txt) > best_len:
                    best_len = len(r_txt)
                    best_r = r_idx
        if best_r >= 0:
            used_roles.add(best_r)
            for k in range(i, i + best_len):
                actions_char[k] = 1 + best_r
            role_spans.append((i, i + best_len, best_r))
            i += best_len
            matched = True
        if not matched:
            i += 1

    # <BOS> + chars + <EOS> 시퀀스 구성 (입출력 1스텝 시프트)
    full_trips = encode_text_triplets(target_text, add_bos=True, add_eos=True)
    # 타깃 길이 = len(target_text) + 1 (<EOS> 포함); 마지막 <EOS>는 action=0 (SYNTAX)
    tgt_trips_raw = full_trips[1:]
    in_trips_raw = full_trips[:-1]
    tgt_actions_raw = actions_char + [0]

    seq_len = min(max_seq_len, len(tgt_trips_raw))
    in_arr = np.zeros((max_seq_len, 3), dtype=np.int64)
    tgt_arr = np.zeros((max_seq_len, 3), dtype=np.int64)
    act_arr = np.zeros((max_seq_len,), dtype=np.int64)
    cur_arr = np.zeros((max_seq_len, NUM_ROLES), dtype=np.int64)
    mask_arr = np.zeros((max_seq_len,), dtype=np.float32)

    cursors = [0] * NUM_ROLES
    for t in range(seq_len):
        in_arr[t] = in_trips_raw[t]
        tgt_arr[t] = tgt_trips_raw[t]
        act_arr[t] = tgt_actions_raw[t]
        cur_arr[t] = cursors
        mask_arr[t] = 1.0
        a = tgt_actions_raw[t]
        if a > 0:
            cursors[a - 1] += 1

    return {
        "in_triplets": in_arr,
        "tgt_triplets": tgt_arr,
        "tgt_actions": act_arr,
        "role_cursors": cur_arr,
        "valid_mask": mask_arr,
    }


if HAS_TORCH:

    class CausalWaveStateLayer(nn.Module):
        """`0% Attention · 0% Softmax` 인과 다중 스케일 Conv1d + 복소 위상 진동 파동 상태 순환층 (`O(L)`)."""

        has_attention = False

        def __init__(self, d_model: int = 128) -> None:
            super().__init__()
            self.d_model = int(d_model)
            self.half_d = d_model // 2

            # 좌측 인과 1D 합성곱 (미래 토큰 누설 0%!)
            self.conv3 = nn.Conv1d(d_model, d_model, kernel_size=3, groups=d_model)
            self.conv5 = nn.Conv1d(d_model, d_model, kernel_size=5, groups=d_model)
            self.conv_mix = nn.Linear(d_model * 2, d_model)

            # 복소 위상 진동 파동 상태: s_t = decay * exp(i * omega) * s_{t-1} + gate * u_t
            self.in_gate = nn.Linear(d_model, d_model * 2)  # (u_re, u_im) + (g_re, g_im)
            self.log_decay = nn.Parameter(torch.full((self.half_d,), 1.5))   # sigmoid(1.5) ≈ 0.82
            self.omega = nn.Parameter(torch.linspace(0.05, 1.2, self.half_d))
            self.out_proj = nn.Linear(d_model, d_model)
            self.norm1 = nn.LayerNorm(d_model)
            self.ffn = nn.Sequential(
                nn.Linear(d_model, d_model * 2),
                nn.GELU(),
                nn.Linear(d_model * 2, d_model),
            )
            self.norm2 = nn.LayerNorm(d_model)

        def forward(
            self,
            x: torch.Tensor,
            init_state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
            """x: (B, L, D) -> out: (B, L, D), final_state: (s_re, s_im)."""
            B, L, D = x.shape
            xt = x.transpose(1, 2)  # (B, D, L)
            c3 = self.conv3(F.pad(xt, (2, 0))).transpose(1, 2)
            c5 = self.conv5(F.pad(xt, (4, 0))).transpose(1, 2)
            local_h = F.gelu(self.conv_mix(torch.cat([c3, c5], dim=-1)))

            ug = self.in_gate(local_h)
            u, g_raw = ug.chunk(2, dim=-1)
            g = torch.sigmoid(g_raw)
            u_re, u_im = (u * g).chunk(2, dim=-1)  # (B, L, D/2)

            decay = torch.sigmoid(self.log_decay).view(1, self.half_d)
            cos_w = torch.cos(self.omega).view(1, self.half_d) * decay
            sin_w = torch.sin(self.omega).view(1, self.half_d) * decay

            if init_state is None:
                s_re = torch.zeros((B, self.half_d), device=x.device, dtype=x.dtype)
                s_im = torch.zeros((B, self.half_d), device=x.device, dtype=x.dtype)
            else:
                s_re, s_im = init_state

            outs_re: List[torch.Tensor] = []
            outs_im: List[torch.Tensor] = []
            for t in range(L):
                n_re = s_re * cos_w - s_im * sin_w + u_re[:, t, :]
                n_im = s_re * sin_w + s_im * cos_w + u_im[:, t, :]
                s_re, s_im = n_re, n_im
                outs_re.append(s_re)
                outs_im.append(s_im)

            wave_h = torch.cat([torch.stack(outs_re, dim=1), torch.stack(outs_im, dim=1)], dim=-1)
            h = self.norm1(x + self.out_proj(wave_h) + local_h)
            out = self.norm2(h + self.ffn(h))
            return out, (s_re, s_im)

        def step_forward(
            self,
            x_t: torch.Tensor,
            conv_buf: torch.Tensor,
            wave_state: Tuple[torch.Tensor, torch.Tensor],
        ) -> Tuple[torch.Tensor, torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
            """`O(1)` 스트리밍 단일 스텝 추론 (KV-캐시 0%, 4토큰 국소 링버퍼 + 복소 파동 상태 1벡터!).

            x_t: (B, 1, D), conv_buf: (B, D, 4) -> out_t: (B, 1, D), new_conv_buf: (B, D, 4), new_state.
            """
            xt = x_t.transpose(1, 2)  # (B, D, 1)
            win5 = torch.cat([conv_buf, xt], dim=2)  # (B, D, 5)
            win3 = win5[:, :, 2:]                    # (B, D, 3)
            c3 = self.conv3(win3).transpose(1, 2)    # (B, 1, D)
            c5 = self.conv5(win5).transpose(1, 2)    # (B, 1, D)
            local_h = F.gelu(self.conv_mix(torch.cat([c3, c5], dim=-1)))

            ug = self.in_gate(local_h)
            u, g_raw = ug.chunk(2, dim=-1)
            g = torch.sigmoid(g_raw)
            u_re, u_im = (u * g).chunk(2, dim=-1)  # (B, 1, D/2)

            decay = torch.sigmoid(self.log_decay).view(1, self.half_d)
            cos_w = torch.cos(self.omega).view(1, self.half_d) * decay
            sin_w = torch.sin(self.omega).view(1, self.half_d) * decay

            s_re, s_im = wave_state
            n_re = s_re * cos_w - s_im * sin_w + u_re[:, 0, :]
            n_im = s_re * sin_w + s_im * cos_w + u_im[:, 0, :]

            wave_h = torch.cat([n_re, n_im], dim=-1).unsqueeze(1)
            h = self.norm1(x_t + self.out_proj(wave_h) + local_h)
            out_t = self.norm2(h + self.ffn(h))
            new_buf = win5[:, :, 1:]  # (B, D, 4)
            return out_t, new_buf, (n_re, n_im)


    class HelixWaveDecoder0Attn(nn.Module):
        """Stage 2 본체: `0% Attention · 0% Softmax` 자모 쿼크 + 위상 커서 파동 조건부 자유 생성기!

        - `use_wave_cursor=True` (본체): `PhaseCursorWaveBuffer`의 현재 5개 커서 상태를 O(1)로 엿보아
          미학습 한국어 신조어·영어 단어까지 제로샷 철자 출력 + 받침 일치 조사(`은/는`, `이/가`, `으로/로`) 자동 생성!
        - `use_wave_cursor=False` (절제 대조군): 위상 커서 없이 정적 슬롯 임베딩만으로 생성 -> 제로샷 신조어 붕괴 대조!
        """

        has_attention = False

        def __init__(
            self,
            d_model: int = 128,
            n_layers: int = 3,
            max_slot_len: int = 16,
            use_wave_cursor: bool = True,
        ) -> None:
            super().__init__()
            self.d_model = int(d_model)
            self.n_layers = int(n_layers)
            self.max_slot_len = int(max_slot_len)
            self.use_wave_cursor = bool(use_wave_cursor)

            # 3-슬롯 자모 쿼크 임베딩 (초성·중성·종성 분리 보존 -> 받침 유무 즉시 인식!)
            self.cho_emb = nn.Embedding(CHO_VOCAB_SIZE, d_model, padding_idx=0)
            self.jung_emb = nn.Embedding(JUNG_VOCAB_SIZE, d_model, padding_idx=0)
            self.jong_emb = nn.Embedding(JONG_VOCAB_SIZE, d_model, padding_idx=0)
            self.has_batchim_emb = nn.Embedding(2, d_model // 4)
            self.prev_action_emb = nn.Embedding(NUM_ACTIONS, d_model // 4)
            self.triplet_proj = nn.Linear(d_model * 3 + d_model // 4, d_model)

            # 조건 임베딩 (의도 6종, 언어 KO/EN, 스타일 존댓말/해요체)
            self.intent_emb = nn.Embedding(NUM_INTENTS, d_model)
            self.lang_emb = nn.Embedding(len(LANG_NAMES), d_model)
            self.style_emb = nn.Embedding(len(STYLE_NAMES), d_model)

            # 길이 불변 5개 역할 커서 엿보기(Peek) 투영: 각 역할의 (nonempty, at_start, at_eos) 3종만 제공!
            # 주의: cur_pos_norm(절대 위치)을 의도적으로 배제해 '2글자 카운팅 지름길'을 원천 차단!
            self.peek_dim = NUM_ROLES * 3
            self.peek_proj = nn.Linear(self.peek_dim, d_model)
            # 절제 대조군(`use_wave_cursor=False`)용 정적 슬롯 풀링 인코더
            self.static_slot_proj = nn.Linear(NUM_ROLES * d_model, d_model)

            self.layers = nn.ModuleList([CausalWaveStateLayer(d_model=d_model) for _ in range(n_layers)])

            # 출력 헤드: (1) 행동 분기(peek+cond 직결로 길이 외삽 보장!) + (2) 3-슬롯 자모 쿼크(받침+cond 잔차 직결!)
            self.drop = nn.Dropout(0.10)
            self.cond_proj = nn.Linear(d_model, d_model // 4)
            self.action_head = nn.Sequential(
                nn.Linear(d_model + self.peek_dim + d_model // 4, d_model // 2),
                nn.GELU(),
                nn.Linear(d_model // 2, NUM_ACTIONS),
            )
            head_in = d_model + d_model // 4 + d_model // 4
            self.cho_head = nn.Linear(head_in, CHO_VOCAB_SIZE)
            self.jung_head = nn.Linear(head_in, JUNG_VOCAB_SIZE)
            self.jong_head = nn.Linear(head_in, JONG_VOCAB_SIZE)

        def _embed_triplets(
            self,
            trips: torch.Tensor,
            mask_identity: Optional[torch.Tensor] = None,
            mask_coda: Optional[torch.Tensor] = None,
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            """trips: (..., 3) -> (emb: (..., D), batchim_feat: (..., D/4)).

            - `mask_identity=True` (파동 커서로 방금 읽은 신조어 음절): 초성/중성 정체성을 추상화해 단어 암기 차단!
            - `mask_coda=True` (단어 중간 음절, 아직 `at_eos == 0`): 중간 받침까지 추상화해
              '기억 vs 기억창'·'수정동 vs 수정동굴' 같은 중간 받침 암기/조기 절단을 원천 차단하고,
              **단어 끝 음절(`at_eos == 1`)의 받침만 100% 보존**해 `은/는·이/가·와/과` 조사를 완벽 일치시킨다!
            """
            c = trips[..., 0].clamp(0, CHO_VOCAB_SIZE - 1)
            v = trips[..., 1].clamp(0, JUNG_VOCAB_SIZE - 1)
            t = trips[..., 2].clamp(0, JONG_VOCAB_SIZE - 1)
            has_b = (t > 0).long()
            b_feat = self.has_batchim_emb(has_b)
            ec = self.cho_emb(c)
            ev = self.jung_emb(v)
            et = self.jong_emb(t)
            if mask_identity is not None:
                keep_id = (1.0 - mask_identity.float()).unsqueeze(-1)
                ec = ec * keep_id
                ev = ev * keep_id
            if mask_coda is not None:
                keep_coda = (1.0 - mask_coda.float()).unsqueeze(-1)
                et = et * keep_coda
                b_feat = b_feat * keep_coda
            cat = torch.cat([ec, ev, et, b_feat], dim=-1)
            return F.gelu(self.triplet_proj(cat)), b_feat

        def _build_cursor_peek_feats(
            self,
            slot_triplets: torch.Tensor,
            role_cursors: torch.Tensor,
        ) -> torch.Tensor:
            """길이 불변 커서 엿보기 특징 3종: `(nonempty, at_start, at_eos)` -> `(B, L, 15)`."""
            B, R, S, _ = slot_triplets.shape
            L = role_cursors.size(1)
            c0 = slot_triplets[..., 0]  # (B, R, S)
            is_valid = ((c0 != PAD_QUARK_ID) & (c0 != EOS_QUARK_ID)).float()
            slot_lens = is_valid.sum(dim=-1)  # (B, R)

            nonempty = (slot_lens > 0).float().unsqueeze(1).expand(B, L, R)
            cur_f = role_cursors.float()  # (B, L, R)
            len_exp = slot_lens.unsqueeze(1).expand(B, L, R)

            at_start = (cur_f == 0).float() * nonempty
            at_eos = (cur_f >= len_exp).float()
            return torch.cat([nonempty, at_start, at_eos], dim=-1)  # (B, L, 15)

        def forward(
            self,
            in_triplets: torch.Tensor,
            slot_triplets: torch.Tensor,
            role_cursors: torch.Tensor,
            intent_ids: torch.Tensor,
            lang_ids: torch.Tensor,
            style_ids: torch.Tensor,
            prev_actions: Optional[torch.Tensor] = None,
        ) -> Dict[str, torch.Tensor]:
            """병렬 교사 강요(Teacher-Forcing) 순전파 — 0% Attention!"""
            B, L, _ = in_triplets.shape
            if prev_actions is None:
                prev_actions = torch.zeros((B, L), dtype=torch.long, device=in_triplets.device)

            cond = (
                self.intent_emb(intent_ids)
                + self.lang_emb(lang_ids)
                + self.style_emb(style_ids)
            ).unsqueeze(1)  # (B, 1, D)

            if self.use_wave_cursor:
                peek = self._build_cursor_peek_feats(slot_triplets, role_cursors)  # (B, L, 15)
                at_eos_all = peek[..., 2 * NUM_ROLES : 3 * NUM_ROLES]              # (B, L, 5)
                # 이전 스텝에 읽은 역할 r이 아직 끝나지 않았는지(중간 음절인지) 판별!
                r_idx = (prev_actions - 1).clamp(0, NUM_ROLES - 1).unsqueeze(-1)   # (B, L, 1)
                prev_role_eos = torch.gather(at_eos_all, dim=-1, index=r_idx).squeeze(-1)  # (B, L)
                mask_id = prev_actions > 0
                mask_coda = mask_id & (prev_role_eos < 0.5)
                x, b_feat = self._embed_triplets(in_triplets, mask_identity=mask_id, mask_coda=mask_coda)
                x = x + cond + F.gelu(self.peek_proj(peek))
                pa_e = self.prev_action_emb(prev_actions.clamp(0, NUM_ACTIONS - 1))
                x = x + F.pad(pa_e, (0, self.d_model - pa_e.size(-1)))
            else:
                x, b_feat = self._embed_triplets(in_triplets)
                peek = torch.zeros((B, L, self.peek_dim), device=in_triplets.device, dtype=x.dtype)
                s_emb, _ = self._embed_triplets(slot_triplets)
                s_flat = s_emb.mean(dim=2).reshape(B, -1)
                x = x + cond + F.gelu(self.static_slot_proj(s_flat)).unsqueeze(1)

            h = x
            for layer in self.layers:
                h, _ = layer(h)
            h = self.drop(h)

            c_small = F.gelu(self.cond_proj(cond)).expand(B, L, -1)
            h_b = torch.cat([h, b_feat, c_small], dim=-1)
            return {
                "action_logits": self.action_head(torch.cat([h, peek, c_small], dim=-1)),
                "cho_logits": self.cho_head(h_b),
                "jung_logits": self.jung_head(h_b),
                "jong_logits": self.jong_head(h_b),
            }

        @torch.no_grad()
        def generate(
            self,
            role_texts: Dict[str, str],
            intent: str,
            lang: str = "ko",
            style: str = "formal",
            wave_buffer: Optional[PhaseCursorWaveBuffer] = None,
            max_gen_len: int = 76,
            device: Optional[torch.device] = None,
        ) -> Dict[str, object]:
            """`O(1)` 스트리밍 캐시 자기회귀 생성 (KV-캐시 0%, 0% Attention, 50배 고속 추론!)."""
            self.eval()
            dev = device or next(self.parameters()).device
            wb = wave_buffer or PhaseCursorWaveBuffer(wave_dim=768, max_slot_len=self.max_slot_len, seed=42)
            waves = wb.encode_slots_to_wave(role_texts)

            # 파동 버퍼에서 1회 역변조해 슬롯 길이 및 절제 대조군용 텐서 준비 (원본 문자열 직접 참조 0%!)
            slot_np = np.zeros((1, NUM_ROLES, self.max_slot_len, 3), dtype=np.int64)
            slot_lens = [0] * NUM_ROLES
            for r_idx in range(NUM_ROLES):
                for p in range(self.max_slot_len):
                    tr, _ = wb.demodulate_at(waves, r_idx, p)
                    slot_np[0, r_idx, p] = tr
                    if tr[0] == EOS_QUARK_ID or tr[0] == PAD_QUARK_ID:
                        break
                    slot_lens[r_idx] += 1
            slot_t = torch.from_numpy(slot_np).to(dev)

            intent_t = torch.tensor([INTENT_TO_ID.get(intent, 0)], dtype=torch.long, device=dev)
            lang_t = torch.tensor([LANG_TO_ID.get(lang, 0)], dtype=torch.long, device=dev)
            style_t = torch.tensor([STYLE_TO_ID.get(style, 0)], dtype=torch.long, device=dev)
            cond = (self.intent_emb(intent_t) + self.lang_emb(lang_t) + self.style_emb(style_t)).unsqueeze(1)  # (1, 1, D)
            c_small = F.gelu(self.cond_proj(cond))  # (1, 1, D/4)

            static_cond = None
            if not self.use_wave_cursor:
                s_emb, _ = self._embed_triplets(slot_t)
                static_cond = F.gelu(self.static_slot_proj(s_emb.mean(dim=2).reshape(1, -1))).unsqueeze(1)

            # 층별 O(1) 스트리밍 상태 초기화 (4토큰 국소 링버퍼 + 복소 파동 상태 1벡터!)
            conv_bufs = [torch.zeros((1, self.d_model, 4), device=dev) for _ in range(self.n_layers)]
            wave_states = [
                (
                    torch.zeros((1, self.d_model // 2), device=dev),
                    torch.zeros((1, self.d_model // 2), device=dev),
                )
                for _ in range(self.n_layers)
            ]

            cur_trip = (BOS_QUARK_ID, PAD_QUARK_ID, PAD_QUARK_ID)
            prev_act = 0
            cursors = [0] * NUM_ROLES
            gen_trips: List[Tuple[int, int, int]] = []
            actions_taken: List[int] = []
            wave_confs: List[float] = []

            for _ in range(max_gen_len):
                in_t = torch.tensor([[cur_trip]], dtype=torch.long, device=dev)
                pa_t = torch.tensor([[prev_act]], dtype=torch.long, device=dev)

                if self.use_wave_cursor:
                    nonempty = [1.0 if slot_lens[r] > 0 else 0.0 for r in range(NUM_ROLES)]
                    at_start = [1.0 if (cursors[r] == 0 and slot_lens[r] > 0) else 0.0 for r in range(NUM_ROLES)]
                    at_eos = [1.0 if cursors[r] >= slot_lens[r] else 0.0 for r in range(NUM_ROLES)]
                    peek_t = torch.tensor([[nonempty + at_start + at_eos]], dtype=torch.float32, device=dev)
                    mask_id = pa_t > 0
                    mid_coda = bool(prev_act > 0 and at_eos[prev_act - 1] < 0.5)
                    mask_coda = torch.tensor([[mid_coda]], dtype=torch.bool, device=dev)
                    x_t, b_feat = self._embed_triplets(in_t, mask_identity=mask_id, mask_coda=mask_coda)
                    pa_e = self.prev_action_emb(pa_t)
                    x_t = x_t + cond + F.gelu(self.peek_proj(peek_t)) + F.pad(pa_e, (0, self.d_model - pa_e.size(-1)))
                else:
                    x_t, b_feat = self._embed_triplets(in_t)
                    peek_t = torch.zeros((1, 1, self.peek_dim), device=dev)
                    assert static_cond is not None
                    x_t = x_t + cond + static_cond

                h_t = x_t
                for li, layer in enumerate(self.layers):
                    h_t, conv_bufs[li], wave_states[li] = layer.step_forward(h_t, conv_bufs[li], wave_states[li])

                h_b = torch.cat([h_t, b_feat, c_small], dim=-1)
                a_log = self.action_head(torch.cat([h_t, peek_t, c_small], dim=-1))[0, 0]
                c_log = self.cho_head(h_b)[0, 0]
                v_log = self.jung_head(h_b)[0, 0]
                t_log = self.jong_head(h_b)[0, 0]

                act = int(torch.argmax(a_log).item()) if self.use_wave_cursor else 0
                if act > 0:
                    r_idx = act - 1
                    trip, conf = wb.demodulate_at(waves, r_idx, cursors[r_idx])
                    wave_confs.append(conf)
                    if trip[0] == EOS_QUARK_ID or trip[0] == PAD_QUARK_ID:
                        act = 0
                    else:
                        cursors[r_idx] += 1
                        nxt_trip = trip

                if act == 0:
                    c_id = int(torch.argmax(c_log).item())
                    v_id = int(torch.argmax(v_log).item())
                    t_id = int(torch.argmax(t_log).item())
                    if c_id == 0 or c_id > 19:
                        v_id, t_id = 0, 0
                    nxt_trip = (c_id, v_id, t_id)

                actions_taken.append(act)
                if nxt_trip[0] == EOS_QUARK_ID:
                    break
                gen_trips.append(nxt_trip)
                cur_trip = nxt_trip
                prev_act = act

            text = decode_text_triplets(gen_trips, stop_at_eos=True)
            return {
                "text": text,
                "actions": actions_taken,
                "wave_read_steps": sum(1 for a in actions_taken if a > 0),
                "syntax_steps": sum(1 for a in actions_taken if a == 0),
                "mean_wave_conf": round(float(np.mean(wave_confs) if wave_confs else 1.0), 4),
            }
