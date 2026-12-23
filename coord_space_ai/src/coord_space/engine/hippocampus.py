"""Helix v4.5 (Phase 4.5-A): 해마 원샷 에피소드 기억 엔진 (층위 1 + 층위 1.5).

이전 연구(바이오넷 BatonNet + 다미 1판/3판)와 기억 청사진의 4대 실증 원리를 단일 경량 모듈(~17k params)로 구현:
  1. 바이오넷 E 07 / E 10 (치아이랑 DG 1/96 Top-1 초압축 원샷 기억):
     - 고정 시드 투영 행렬 W_dg (16블록 x 96폭, 학습 파라미터 0개, #92 시드 재생성)로
       패턴 분리 후 블록마다 가장 큰 칸 딱 1개(Top-1, 1/96 희소도, 16x7=112비트)만 저장!
     - 값은 Phase 4에서 검증된 5비트 VQ-VAE 코드북 ID(0..31)로 표준화 -> 슬롯당 총 132비트
       (표준 Dense Float32 4,096비트 대비 ~31배 초압축!).
  2. 층위 1 LSM-Tree 단기->장기 승격 게이트 (PromoteScore):
     - 모든 경험을 먼저 단기 MemTable(링 버퍼)에 기록하고,
       PromoteScore = 0.50*Salience + 0.25*Surprise + 0.15*Frequency - 0.35*Redundancy
       임계치를 통과한 의미 있는 경험만 유한 용량 장기 SSTable로 승격(잡담·중복 차단!).
  3. 다미 3판 D188 (25단계 시냅스 재응고화) + D190 (취소 표지):
     - 수정/취소 턴이 들어오면 동일 개체·동일 범위의 기존 기억만 '취소(cancelled)' 표지로 마스킹하고
       다른 개체·다른 범위 기억은 동결 보호 -> 가중치 재학습(역전파) 0회로 즉시 지식 갱신!
  4. 다미 1판 D22/D25 (범위 꼬리표 격리) + D55 (골라 잊기 선택적 마스킹):
     - 현실(0)/동화(1)/상상(2) 범위 꼬리표를 신경망이 자체 추론해(문자열 규칙 0%!)
       동화 기억이 현실 기억을 오염시키는 환각을 원천 차단하고, 추론 시 선택적으로 가려 집중한다.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .resolution import CosineEMACodebookQuantizer


def _encode_log_level(p: float) -> int:
    """D188 25단계(5비트) 로그 시냅스 강도 양자화: p in [0.0025, 1.0] -> 정수 0..24 (스케일 불변!)."""
    p_c = max(0.0025, min(1.0, float(p)))
    lvl = int(round(24.0 + 4.0 * math.log(p_c)))
    return max(0, min(24, lvl))


def _decode_log_level(level: int) -> float:
    """5비트 정수 0..24 -> 연속 생존도/강도 [0.0025, 1.0] 복원."""
    lvl = max(0, min(24, int(level)))
    return math.exp(-0.25 * float(24 - lvl))


def _quantize_scope_4bit(probs: Tuple[float, ...]) -> Tuple[int, ...]:
    """3-범위 확률을 4비트 정수(합 15, 실제 저장 2x4=8비트)로 양자화."""
    n = len(probs)
    scaled = [max(0.0, float(v)) * 15.0 for v in probs]
    ints = [int(math.floor(v)) for v in scaled]
    rem = 15 - sum(ints)
    if rem > 0:
        fracs = sorted(range(n), key=lambda i: scaled[i] - ints[i], reverse=True)
        for idx in fracs[:rem]:
            ints[idx] += 1
    elif rem < 0:
        fracs = sorted(range(n), key=lambda i: ints[i], reverse=True)
        for idx in fracs[: -rem]:
            if ints[idx] > 0:
                ints[idx] -= 1
    return tuple(ints)


@dataclass
class EpisodicSlot:
    """단일 장기 에피소드 기억 패킷 (압축 모드 = 143비트/슬롯 vs Dense = 4,096비트/슬롯, 28.6배 압축!)."""

    dg_top1_idx: Tuple[int, ...]         # 16블록 x 7비트 = 112비트 (BatonNet E 10 1/96 Top-1!)
    vq_code_id: int                      # 5비트 (0..31, Phase 4 VQ-VAE 기억 코드!)
    scope_q4: Tuple[int, ...]            # 2x4 = 8비트 (4비트 양자화 3-범위 확률, D22 범위 꼬리표!)
    scope_id: int                        # argmax(scope_q4), 0 추가 비트
    init_level: int                      # 5비트 (0..24, 초기 쓰기 p_write 로그 양자화!)
    strength_level: int                  # 5비트 (0..24, D188 25단계 시냅스 생존도!)
    cancelled: bool                      # 1비트 (D190 취소 표지 / D55 선택적 마스킹!)
    timestamp: int                       # 7비트 (D80 시간 도장)
    # Dense 비교/연속 대조군(ablation) 전용 선택 필드 (기본 압축 모드에서는 None!)
    dense_key: Optional[torch.Tensor] = None
    dense_val: Optional[torch.Tensor] = None
    # 감사(Audit) 및 시간축 t 코덱 메타데이터 (모델 추론 누수 0%)
    is_noise_gt: bool = False
    entity_gt: str = ""
    frame_type: str = "I"    # "I" (키프레임 신규) / "P" (차분 갱신, 이전 키프레임 연결)
    parent_tick: int = -1    # P-Frame일 때 덮어쓰거나 이어받은 이전 슬롯의 시간 도장 t
    source_id: str = "default"  # D60 출처 신뢰도 표지 (학습 시 사용 안 함, 런타임 출처 가중 전용)

    def scope_probs(self) -> Tuple[float, ...]:
        tot = max(1, sum(self.scope_q4))
        return tuple(float(v) / float(tot) for v in self.scope_q4)

    def decode_init_salience(self) -> float:
        return _decode_log_level(self.init_level)

    def decode_survival(self) -> float:
        return _decode_log_level(self.strength_level)


class HippocampalMemoryBank:
    """층위 1(단기 MemTable) + 층위 1.5(적응형 유한 용량 장기 SSTable) 이산 런타임 기억고 (역전파 0회!)."""

    def __init__(
        self,
        capacity: int = 32,
        memtable_size: int = 8,
        dg_blocks: int = 16,
        dg_width: int = 96,
        d_h: int = 64,
        use_dg_compression: bool = True,
        use_vq_codebook: bool = True,
    ) -> None:
        self.capacity = max(4, int(capacity))
        self.memtable_size = max(2, int(memtable_size))
        self.dg_blocks = dg_blocks
        self.dg_width = dg_width
        self.d_h = d_h
        self.use_dg_compression = use_dg_compression
        self.use_vq_codebook = use_vq_codebook

        self.memtable: List[Tuple[Tuple[int, ...], int]] = []
        self.recent_p_writes: List[float] = []
        self.sstable: List[EpisodicSlot] = []
        self.tick: int = 0

        # 정직한 진단 카운터
        self.n_total_seen: int = 0
        self.n_promoted: int = 0
        self.n_dedup_reinforced: int = 0
        self.n_filtered_out: int = 0
        self.n_cancelled: int = 0
        self.n_evicted: int = 0
        self.n_noise_seen: int = 0
        self.n_noise_rejected: int = 0
        self.n_real_seen: int = 0
        self.n_real_promoted: int = 0
        self.pw_real_sum: float = 0.0
        self.pw_noise_sum: float = 0.0
        self.sup_ptr_max_sum: float = 0.0
        self.sup_ptr_count: int = 0
        self.role_counts: Dict[str, int] = {}
        self.role_pw_sum: Dict[str, float] = {}
        self.role_ps_sum: Dict[str, float] = {}
        # 유튜브 코덱식 시간축 t 프레임 통계 (I-Frame / P-Frame / Cut / Skip)
        self.n_iframes: int = 0
        self.n_pframes: int = 0
        self.n_cut_frames: int = 0
        self.n_skip_frames: int = 0

    def bits_per_episode(self) -> int:
        """슬롯 1개당 실제 저장 비트 수 계산 (DG 1/96 112b + VQ 5b + 4b-scope 8b + D188 10b + meta 8b = 143b)."""
        key_bits = (
            self.dg_blocks * int(math.ceil(math.log2(self.dg_width)))
            if self.use_dg_compression
            else self.d_h * 32
        )
        val_bits = 5 if (self.use_dg_compression and self.use_vq_codebook) else (self.d_h * 32)
        meta_bits = 8 + 5 + 5 + 1 + 7 if self.use_dg_compression else 0
        return key_bits + val_bits + meta_bits

    def dg_active_ratio(self) -> float:
        return (1.0 / float(self.dg_width)) if self.use_dg_compression else 1.0

    def memtable_hit_count(self, dg_idx: Tuple[int, ...], scope_id: int) -> int:
        hits = 0
        for prev_idx, prev_sc in self.memtable:
            if prev_sc != scope_id:
                continue
            matches = sum(1 for a, b in zip(prev_idx, dg_idx) if a == b)
            if matches >= max(2, self.dg_blocks // 3):
                hits += 1
        return hits

    def push_memtable(self, dg_idx: Tuple[int, ...], scope_id: int) -> None:
        self.memtable.append((dg_idx, scope_id))
        if len(self.memtable) > self.memtable_size:
            self.memtable.pop(0)

    def evict_one_if_full(self) -> None:
        if len(self.sstable) < self.capacity:
            return
        # 1순위: 이미 취소(D190) 표지가 붙은 가장 오래된 슬롯 회수
        cancelled_idx = [i for i, sl in enumerate(self.sstable) if sl.cancelled]
        if cancelled_idx:
            drop_i = min(cancelled_idx, key=lambda i: self.sstable[i].timestamp)
        else:
            # 2순위: 가장 약하고 오래된(강도 x 최근성 최소) 슬롯 퇴출
            drop_i = min(
                range(len(self.sstable)),
                key=lambda i: self.sstable[i].strength_level * 0.6 + self.sstable[i].timestamp * 0.15,
            )
        self.sstable.pop(drop_i)
        self.n_evicted += 1

    def stats(self) -> Dict[str, object]:
        active_slots = [sl for sl in self.sstable if not sl.cancelled]
        active_real = sum(1 for sl in active_slots if not sl.is_noise_gt)
        active_noise = sum(1 for sl in active_slots if sl.is_noise_gt)
        bpe = self.bits_per_episode()
        dense_bpe = self.d_h * 2 * 32
        role_pw = {
            r: round(self.role_pw_sum.get(r, 0.0) / max(1, c), 4)
            for r, c in sorted(self.role_counts.items())
        }
        role_ps = {
            r: round(self.role_ps_sum.get(r, 0.0) / max(1, c), 4)
            for r, c in sorted(self.role_counts.items())
        }
        return {
            "capacity": self.capacity,
            "stored_total": len(self.sstable),
            "active_slots": len(active_slots),
            "active_real_slots": active_real,
            "active_noise_slots": active_noise,
            "n_total_seen": self.n_total_seen,
            "n_promoted": self.n_promoted,
            "n_dedup_reinforced": self.n_dedup_reinforced,
            "n_filtered_out": self.n_filtered_out,
            "n_cancelled": self.n_cancelled,
            "n_evicted": self.n_evicted,
            "noise_rejection_rate": round(self.n_noise_rejected / max(1, self.n_noise_seen), 4),
            "mean_p_write_real": round(self.pw_real_sum / max(1, self.n_real_seen), 4),
            "mean_p_write_noise": round(self.pw_noise_sum / max(1, self.n_noise_seen), 4),
            "sup_ptr_max_mean": round(self.sup_ptr_max_sum / max(1, self.sup_ptr_count), 4),
            "p_write_by_role": role_pw,
            "p_suppress_by_role": role_ps,
            "codec_frames": {
                "I": self.n_iframes,
                "P": self.n_pframes,
                "Cut": self.n_cut_frames,
                "Skip": self.n_skip_frames,
            },
            "bits_per_episode": bpe,
            "compression_vs_dense": round(dense_bpe / max(1, bpe), 2),
            "dg_active_ratio": round(self.dg_active_ratio(), 5),
        }


class HippocampalEpisodicMemory(nn.Module):
    """Helix v5.1.1 / v5.2-CodecMemory 해마 에피소드 기억 모듈 (~17k~21k params, W_dg 0 params!).

    - `use_codec_ca1=False` (`v5.1.1-Memory`): 2단계 발달 개방(블랙홀 원천 차단) + 순수 열역학 2x2 분리.
    - `use_codec_ca1=True` (`v5.2-CodecMemory`): 위 구조 + 파동장 개체 문맥 결합(`ent_ctx_proj`) +
      유튜브 영상 코덱식 CA1 예측 오차 비교기(`I-Frame / P-Frame / Cut / Skip`, 학습·84턴 1:1 동형!).
    """

    def __init__(
        self,
        d_h: int = 64,
        n_scopes: int = 3,
        n_codes: int = 32,
        dg_blocks: int = 16,
        dg_width: int = 96,
        dg_seed: int = 2026045,
        use_codec_ca1: bool = False,
    ) -> None:
        super().__init__()
        self.d_h = d_h
        self.n_scopes = n_scopes
        self.n_codes = n_codes
        self.dg_blocks = dg_blocks
        self.dg_width = dg_width
        self.dg_seed = dg_seed
        self.use_codec_ca1 = bool(use_codec_ca1)

        # 1) 바이오넷 E 10 고정 시드 DG 투영 행렬 (16블록 x 96폭, 학습 파라미터 0개!)
        gen = torch.Generator().manual_seed(dg_seed)
        w_dg = torch.randn((d_h, dg_blocks, dg_width), generator=gen)
        w_dg = F.normalize(w_dg, dim=0, eps=1e-6)
        self.register_buffer("W_dg", w_dg)

        # 2) 문맥 기반 개체 포인터 (100% 신경망, 문자열 규칙 0%! LayerNorm으로 스케일 불변화)
        self.entity_ptr = nn.Sequential(
            nn.LayerNorm(d_h),
            nn.Linear(d_h, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )
        # 자모 쿼크 직교성을 0에폭부터 보존하는 항등 잔차 키 보정기
        self.key_delta = nn.Linear(d_h, d_h)
        nn.init.normal_(self.key_delta.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.key_delta.bias)

        # 2.5) v5.2.1-Memory (A+B 융합): 파동장 개체 문맥 결합기(val/scope 전용, ptr_w.detach로 포인터 보호!)
        #      + 무편향(bias=False, Zero-at-Zero) CA1 불일치 억제 증폭기 (write_logit 무간섭 -> A의 90.5% 잡담 차단 보존!)
        if self.use_codec_ca1:
            self.ent_ctx_proj: Optional[nn.Sequential] = nn.Sequential(
                nn.LayerNorm(d_h),
                nn.Linear(d_h, d_h),
            )
            nn.init.normal_(self.ent_ctx_proj[1].weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.ent_ctx_proj[1].bias)
            # 입력: [prev_match_max, prev_val_cos, val_surprise] -> 출력: Δsuppress_logit (1D, bias=False!)
            # prev_match_max == 0 (신규 I-Frame/잡담)이면 수학적으로 정확히 0.0 -> 상수 오폭 100% 차단!
            self.ca1_mod: Optional[nn.Sequential] = nn.Sequential(
                nn.Linear(3, 16, bias=False),
                nn.GELU(),
                nn.Linear(16, 1, bias=False),
            )
            nn.init.normal_(self.ca1_mod[2].weight, mean=0.0, std=0.05)
        else:
            self.ent_ctx_proj = None
            self.ca1_mod = None

        # 3) Phase 4.5.1 코사인 EMA + 0-파라미터 QR 직교 회전 + Dead-Code 부활 5비트 VQ 코드북
        self.val_encoder = nn.Linear(d_h, d_h)
        self.val_quantizer = CosineEMACodebookQuantizer(d_h=d_h, n_codes=n_codes, ema_decay=0.90)
        self.vq_active: bool = True  # 학습 초반 Warmup 제어용 (평가 시 항상 True)

        # 4) 다미 D22 범위 꼬리표 분류기 + D188/D190/LSM 쓰기·억제(취소) 비선형 2-게이트 MLP
        self.scope_head = nn.Linear(d_h, n_scopes)
        self.op_head = nn.Sequential(
            nn.Linear(d_h, 32),
            nn.GELU(),
            nn.Linear(32, 2),  # [write_logit, suppress_logit]
        )
        with torch.no_grad():
            self.op_head[-1].bias[0] = 0.8   # 개방 초기 write ~0.69 -> 워밍업 중 기억 고속도로 완전 개방!
            self.op_head[-1].bias[1] = -0.4  # 활성 초기 suppress ~0.40 -> 워밍업부터 수정/취소 기울기 풍부히 수신!

        # 5) 기억 인출 프로젝션 · NMDA 장벽 · 대각 마할라노비스 가중(2-33/4-2) · 칼만 읽기 이득(2-4)
        self.mem_read_proj = nn.Linear(d_h, d_h)
        self.log_dg_weight = nn.Parameter(torch.zeros(dg_blocks))  # 16블록 대각 마할라노비스 정밀도 가중 (평균=1.0)
        self.raw_s_key = nn.Parameter(torch.tensor(2.2))   # NMDA 불감대 tanh 기울기 (건강한 기울기 확보)
        self.b_key = nn.Parameter(torch.tensor(1.50))      # 1/96 DG 강화 에너지 장벽 (신조어 오폭 억제 차단!)
        self.raw_s_ret = nn.Parameter(torch.tensor(3.8))   # 인출 softmax 온도
        self.null_logit = nn.Parameter(torch.tensor(-2.0)) # 기억 없음(null) 안전 슬롯 (상한 -1.2 고정 -> 블랙홀 차단!)
        self.mem_gate_logit = nn.Parameter(torch.tensor(1.6))
        self.kalman_slope = nn.Parameter(torch.tensor(3.0))  # 2-4 칼만 이득 확신도 기울기
        self.kalman_mid = nn.Parameter(torch.tensor(0.25))   # 2-4 칼만 이득 확신도 기준점

    def _dg_block_weights(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """2-33/4-2 대각 마할라노비스 16블록 정밀도 가중치 (평균=1.0 정규화, Softmax 0%!)."""
        raw_wg = F.softplus(self.log_dg_weight).clamp(min=0.25).to(device=device, dtype=dtype)
        return raw_wg / raw_wg.mean().clamp(min=1e-5)

    def _kalman_read_gain(self, p_peak: torch.Tensor) -> torch.Tensor:
        """2-4 불확실성 기반 대각 칼만 읽기 이득 K_t (확신 높으면 최대 개방, 모호하면 환각 감쇠!)."""
        slope = self.kalman_slope.clamp(0.5, 10.0)
        mid = self.kalman_mid.clamp(0.05, 0.70)
        k_cert = torch.sigmoid(slope * (p_peak - mid))
        return torch.sigmoid(self.mem_gate_logit) * (0.25 + 0.75 * k_cert)

    def _dg_project(self, k_vec: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """키 벡터 (..., d_h) -> (정규화 키, 원시 DG 응답 u, 블록 z-정규화 응답 u_z)."""
        k_hat = F.normalize(k_vec, dim=-1, eps=1e-5)
        w = self.W_dg.to(device=k_vec.device, dtype=k_vec.dtype)
        u = torch.einsum("...d,dgw->...gw", k_hat, w)  # (..., G, 96)
        u_mean = u.mean(dim=-1, keepdim=True)
        u_std = u.std(dim=-1, keepdim=True, unbiased=False).clamp(min=1e-5)
        u_z = (u - u_mean) / u_std
        return k_hat, u, u_z

    def encode_turn(
        self,
        x_obs: torch.Tensor,
        h_ctx: torch.Tensor,
        valid_ext: torch.Tensor,
        valence: torch.Tensor,
        disable_codebook: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """단일 경험/질문 턴의 Helix 표현을 해마 기억 패킷 요소들로 인코딩한다."""
        ptr_logits = self.entity_ptr(h_ctx).squeeze(-1)  # (B, L)
        ptr_logits = ptr_logits.masked_fill(~valid_ext, -1e4)
        ptr_w = F.softmax(ptr_logits, dim=-1)  # (B, L)

        # 문맥 무관 자모 원형 x_obs에서 개체 정체성 추출 + 0-평균 중심화로 미학습 신조어 직교성 극대화!
        k_raw = torch.einsum("bl,bld->bd", ptr_w, x_obs)
        k_vec = k_raw + 0.25 * self.key_delta(k_raw)
        k_vec = k_vec - k_vec.mean(dim=-1, keepdim=True)
        k_hat, u_dg, u_z = self._dg_project(k_vec)
        dg_top1_idx = u_dg.argmax(dim=-1)  # (B, G) in [0..95]

        # v5.2.1-Memory (A+B 융합): ptr_w.detach()로 개체 포인터 선명도를 100% 보호하면서
        # 파동장 수렴 개체 문맥 h_ent를 val_encoder/scope_head에만 공급하고, op_head는 A의 순수 valence 유지!
        if self.use_codec_ca1 and self.ent_ctx_proj is not None:
            h_ent = torch.einsum("bl,bld->bd", ptr_w.detach(), h_ctx)
            val_scope_ctx = valence + 0.5 * self.ent_ctx_proj(h_ent)
        else:
            val_scope_ctx = valence

        # 5비트 VQ-VAE 값 양자화 (Warmup 기간에는 연속 val_raw 통과 후 8-클러스터 형성 시 VQ 스냅!)
        val_raw = self.val_encoder(val_scope_ctx)
        eff_disable_cb = disable_codebook or (not self.vq_active)
        val_q, vq_loss, vq_perp, code_ids = self.val_quantizer(
            val_raw.unsqueeze(1), disable_codebook=eff_disable_cb
        )
        val_q = val_q.squeeze(1)
        code_ids = code_ids.squeeze(1)

        scope_logits = self.scope_head(val_scope_ctx)
        scope_probs = F.softmax(scope_logits, dim=-1)  # (B, 3)

        op_raw = self.op_head(valence)
        p_write = torch.sigmoid(op_raw[..., 0])     # (B,)
        p_suppress = torch.sigmoid(op_raw[..., 1])  # (B,)

        ptr_max = ptr_w.max(dim=-1).values
        return {
            "k_hat": k_hat,
            "u_dg": u_dg,
            "u_z": u_z,
            "dg_top1_idx": dg_top1_idx,
            "val_raw": val_raw,
            "val_q": val_q,
            "vq_loss": vq_loss,
            "vq_perp": vq_perp,
            "code_ids": code_ids,
            "scope_probs": scope_probs,
            "op_raw": op_raw,
            "p_write": p_write,
            "p_suppress": p_suppress,
            "ptr_w": ptr_w,
            "ptr_max": ptr_max,
        }

    def forward_episode(
        self,
        sup_enc: Dict[str, torch.Tensor],
        qry_enc: Dict[str, torch.Tensor],
        support_valid: torch.Tensor,
        valence_q: torch.Tensor,
        batch_size: int,
        n_support: int,
        disable_hippocampus: bool = False,
        disable_scope_tag: bool = False,
        disable_cancel_reconsol: bool = False,
        dense_key_no_dg: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """종단간 미분 가능 에피소드 기억 처리 (학습 및 배치 평가용, 턴별 정답 라벨 0%!)."""
        B, M = batch_size, n_support
        G, W = self.dg_blocks, self.dg_width
        device = valence_q.device

        if disable_hippocampus:
            zero = valence_q.sum() * 0.0
            return {
                "z_out": valence_q,
                "vq_loss": zero,
                "mem_sparsity_loss": zero,
                "vq_perp": valence_q.new_tensor(0.0),
                "mean_p_write": valence_q.new_tensor(0.0),
                "mean_p_suppress": valence_q.new_tensor(0.0),
                "mean_survival": valence_q.new_tensor(0.0),
                "ptr_max": qry_enc["ptr_max"].mean(),
                "attn_m": valence_q.new_zeros((B, M)),
                "survival_m": valence_q.new_zeros((B, M)),
            }

        k_m = sup_enc["k_hat"].view(B, M, self.d_h)
        u_m = sup_enc["u_dg"].view(B, M, G, W)
        u_m_z = sup_enc["u_z"].view(B, M, G, W)
        val_m = sup_enc["val_q"].view(B, M, self.d_h)
        sc_m = sup_enc["scope_probs"].view(B, M, self.n_scopes)
        pw_m = sup_enc["p_write"].view(B, M)
        ps_m = sup_enc["p_suppress"].view(B, M)

        k_q = qry_enc["k_hat"]
        u_q_z = qry_enc["u_z"]
        sc_q = qry_enc["scope_probs"]

        # 1) 바이오넷 E 10 1/96 Top-1 STE 키 유사도 + 2-33/4-2 대각 마할라노비스 블록 정밀도 가중
        if dense_key_no_dg:
            sim_mm = torch.einsum("bmd,bnd->bmn", k_m, k_m) * 2.4
            sim_qm = torch.einsum("bd,bmd->bm", k_q, k_m) * 2.4
        else:
            hard_m = F.one_hot(u_m.argmax(dim=-1), num_classes=W).to(u_m.dtype)
            soft_m = F.softmax(u_m / 0.20, dim=-1)
            dg_m_ste = hard_m + (soft_m - soft_m.detach())  # 순전파=정확한 1/96 Top-1, 역전파=부드러운 STE!
            w_g = self._dg_block_weights(device=device, dtype=u_m.dtype)
            sim_mm = torch.einsum("bmgw,bngw,g->bmn", u_m_z, dg_m_ste, w_g) / float(G)
            sim_qm = torch.einsum("bgw,bmgw,g->bm", u_q_z, dg_m_ste, w_g) / float(G)

        # 2) 다미 D22 범위 꼬리표 일치도
        if disable_scope_tag:
            match_sc_mm = torch.ones((B, M, M), device=device, dtype=valence_q.dtype)
            match_sc_qm = torch.ones((B, M), device=device, dtype=valence_q.dtype)
        else:
            match_sc_mm = torch.einsum("bms,bns->bmn", sc_m, sc_m).clamp(0.0, 1.0)
            match_sc_qm = torch.einsum("bs,bms->bm", sc_q, sc_m).clamp(0.0, 1.0)

        # 3) 워밍업->NMDA 에너지 장벽 전이 + v5.2.1 무편향 CA1 불일치 억제 게이트 (학습·84턴 1:1 동형!)
        vf = support_valid.float()
        s_key = F.softplus(self.raw_s_key).clamp(1.0, 12.0)
        b_key = self.b_key.clamp(1.45, 2.25)
        if self.training and (not self.vq_active):
            match_key_mm = torch.tanh(s_key * F.softplus(sim_mm - b_key, beta=4.0))
        else:
            match_key_mm = torch.tanh(s_key * F.relu(sim_mm - b_key))
        later_mask = torch.tril(torch.ones((M, M), device=device, dtype=valence_q.dtype), diagonal=-1).unsqueeze(0)

        if self.use_codec_ca1 and self.ca1_mod is not None and ("op_raw" in sup_enc):
            # prior_aff[b, t, j]: 턴 t가 자신보다 앞선 유효 턴 j < t 와 얼마나 일치하는가 (인과 100% 준수!)
            prior_aff = (later_mask * match_key_mm * match_sc_mm * vf.unsqueeze(1)).detach()  # (B, M, M)
            prev_match_max, best_j = prior_aff.max(dim=-1)                                    # (B, M)
            val_unit = F.normalize(val_m.detach(), dim=-1, eps=1e-5)                          # (B, M, d_h)
            best_prev_val = torch.gather(val_unit, 1, best_j.unsqueeze(-1).expand(B, M, self.d_h))
            raw_val_cos = (val_unit * best_prev_val).sum(dim=-1)                              # (B, M)
            prev_val_cos = raw_val_cos * prev_match_max
            val_surprise = prev_match_max * (1.0 - raw_val_cos).clamp(0.0, 2.0) * 0.5
            ca1_feat = torch.stack([prev_match_max, prev_val_cos, val_surprise], dim=-1)      # (B, M, 3)
            op_raw_m = sup_enc["op_raw"].view(B, M, 2)
            # Zero-at-Zero 불일치 억제: prev_match_max == 0 이면 delta_sup == 0.0 (write_logit 완전 무간섭!)
            delta_sup = (self.ca1_mod(ca1_feat).squeeze(-1) * prev_match_max).clamp(-4.0, 4.0)
            pw_m = torch.sigmoid(op_raw_m[..., 0])
            ps_m = torch.sigmoid(op_raw_m[..., 1] + delta_sup)

        if disable_cancel_reconsol:
            cancel_survival = torch.ones((B, M), device=device, dtype=valence_q.dtype)
        else:
            # sup_by_later[b, t_later, t_earlier]
            sup_by_later = later_mask * match_key_mm * match_sc_mm * ps_m.unsqueeze(2) * vf.unsqueeze(2)
            log_keep = torch.log(1.0 - sup_by_later.clamp(0.0, 0.995)).sum(dim=1)  # (B, M)
            cancel_survival = torch.exp(log_keep)

        survival = pw_m * cancel_survival * vf  # (B, M)

        # 4) 다미 D55 선택적 마스킹 인출 (null_logit 상한 -1.2 고정 -> 기억 블랙홀 차단!)
        s_ret = F.softplus(self.raw_s_ret).clamp(1.0, 14.0)
        eff_mask = (survival * match_sc_qm).clamp(min=1e-6)
        attn_logits = s_ret * sim_qm + torch.log(eff_mask)
        attn_logits = attn_logits.masked_fill(~support_valid, -1e4)

        null_col = self.null_logit.clamp(-3.0, -1.2).view(1, 1).expand(B, 1)
        attn_full = F.softmax(torch.cat([attn_logits, null_col], dim=-1), dim=-1)
        attn_m = attn_full[:, :M]

        v_mem = torch.einsum("bm,bmd->bd", attn_m, val_m)
        p_peak = attn_m.max(dim=-1, keepdim=True).values
        kalman_gain = self._kalman_read_gain(p_peak)
        z_out = valence_q + kalman_gain * self.mem_read_proj(v_mem)

        # 5) Helix v5.2.2 2단계 발달 개방 열역학 + D41 타개체 전용 ArcFace 여백 (블랙홀 100% 불가!):
        #    - Stage 1 Warmup(vq_active=False): 대사/란다우어 0 + 개방 하한선(pw>=0.55, ps>=0.20)
        #    - Stage 2 Main(vq_active=True): ATP(0.020)+철벽 하한(0.35, 최악 균형점 0.3375!)
        #      + 란다우어(0.050) + 포인터 응축(0.025)으로 잡담 차단(80%+)과 수정(55%+) 동시 달성!
        denom_v = vf.sum().clamp(min=1.0)
        pw_mean = (pw_m * vf).sum() / denom_v
        ps_mean = (ps_m * vf).sum() / denom_v

        if self.vq_active:
            deadband_pw = 0.80 * (F.relu(0.35 - pw_mean) ** 2)
            deadband_ps = valence_q.sum() * 0.0
            # DNA 고정 황금 균형점: v5.2.1(0.012, 91.1%/59.2%)과 v5.2.2(0.020, 94.5% 잡담차단)의 중위값 0.015!
            write_cost = 0.015 * pw_mean
            landauer_ps = 0.050 * ps_mean
        else:
            deadband_pw = 0.50 * (F.relu(0.55 - pw_mean) ** 2)
            deadband_ps = 0.20 * (F.relu(0.20 - ps_mean) ** 2)
            write_cost = valence_q.sum() * 0.0
            landauer_ps = valence_q.sum() * 0.0

        # D41 타개체 전용 ArcFace 각도 여백 (동일 개체 반복 cos>=0.85는 보호하고 서로 다른 개체 붐빔만 분리!)
        k_valid = k_m[support_valid]
        if k_valid.size(0) > 2:
            k_sub = k_valid[:64]
            cos_k = torch.matmul(k_sub, k_sub.t())
            n_k = k_sub.size(0)
            distinct_mask = (~torch.eye(n_k, device=device, dtype=torch.bool)) & (cos_k.detach() < 0.85)
            if bool(distinct_mask.any().item()):
                key_uniformity = 0.06 * (F.relu(cos_k[distinct_mask].abs() - 0.12) ** 2).mean()
            else:
                key_uniformity = valence_q.sum() * 0.0
        else:
            key_uniformity = valence_q.sum() * 0.0

        # 상호정보량(SwAV/MoE) 범위 균형: KL(avg_sc || Uniform) >= 0 (모드 붕괴 차단 + 턴별 범위 선명화!)
        avg_sc = (sc_m * vf.unsqueeze(-1)).sum(dim=(0, 1)) / denom_v  # (n_scopes,)
        scope_balance = 0.08 * (
            (avg_sc * torch.log(avg_sc.clamp(min=1e-6))).sum() + math.log(float(self.n_scopes))
        )
        sc_ent_m = -(sc_m * torch.log(sc_m.clamp(min=1e-6))).sum(dim=-1)
        sc_ent_q = -(sc_q * torch.log(sc_q.clamp(min=1e-6))).sum(dim=-1)
        scope_sharp = 0.015 * (0.5 * (sc_ent_m * vf).sum() / denom_v + 0.5 * sc_ent_q.mean())

        if self.vq_active:
            sup_ptr_w = sup_enc["ptr_w"].view(B, M, -1)
            qry_ptr_w = qry_enc["ptr_w"]
            sup_ptr_ent = -(sup_ptr_w * torch.log(sup_ptr_w.clamp(min=1e-6))).sum(dim=-1)
            qry_ptr_ent = -(qry_ptr_w * torch.log(qry_ptr_w.clamp(min=1e-6))).sum(dim=-1)
            ptr_sharp = 0.025 * (0.5 * (sup_ptr_ent * vf).sum() / denom_v + 0.5 * qry_ptr_ent.mean())
        else:
            ptr_sharp = valence_q.sum() * 0.0

        mem_sparsity_loss = (
            deadband_pw
            + deadband_ps
            + write_cost
            + landauer_ps
            + key_uniformity
            + scope_balance
            + scope_sharp
            + ptr_sharp
        )

        return {
            "z_out": z_out,
            "vq_loss": sup_enc["vq_loss"],
            "mem_sparsity_loss": mem_sparsity_loss,
            "vq_perp": sup_enc["vq_perp"],
            "mean_p_write": (pw_m * vf).sum() / vf.sum().clamp(min=1.0),
            "mean_p_suppress": (ps_m * vf).sum() / vf.sum().clamp(min=1.0),
            "mean_survival": survival.sum() / vf.sum().clamp(min=1.0),
            "ptr_max": 0.5 * (sup_enc["ptr_max"].mean() + qry_enc["ptr_max"].mean()),
            "attn_m": attn_m,
            "survival_m": survival,
        }

    @torch.no_grad()
    def _slot_key_sim(
        self,
        slot: EpisodicSlot,
        u_z_single: torch.Tensor,
        k_hat_single: torch.Tensor,
        use_dg_compression: bool = True,
    ) -> float:
        """단일 저장 슬롯과 입력 턴 키 사이의 유사도(1/96 Top-1 인덱스 직접 gather!)."""
        if use_dg_compression:
            idx = torch.tensor(slot.dg_top1_idx, device=u_z_single.device, dtype=torch.long)
            g_arange = torch.arange(self.dg_blocks, device=u_z_single.device)
            w_g = self._dg_block_weights(device=u_z_single.device, dtype=u_z_single.dtype)
            return float((u_z_single[g_arange, idx] * w_g).mean().item())
        assert slot.dense_key is not None
        dk = slot.dense_key.to(device=k_hat_single.device, dtype=k_hat_single.dtype)
        return float((k_hat_single * dk).sum().item() * 2.4)

    @torch.no_grad()
    def write_turn_to_bank(
        self,
        bank: HippocampalMemoryBank,
        enc: Dict[str, torch.Tensor],
        use_promote_gate: bool = True,
        use_scope_tag: bool = True,
        use_cancel_reconsol: bool = True,
        use_dg_compression: bool = True,
        disable_codebook: bool = False,
        is_noise_gt: bool = False,
        entity_gt: str = "",
        role_gt: str = "",
        mode_entry_offset: float = 0.0,
        allow_unbounded_drift_control: bool = False,
        mean_cut_base: float = 0.78,
        max_cut_base: float = 0.58,
        cancel_drop_levels: int = 10,
        source_id: str = "default",
        source_trust_val: float = 1.0,
    ) -> Dict[str, object]:
        """0-역전파 테스트 타임 단건 경험 쓰기 (MemTable -> PromoteScore -> SSTable + NMDA/D188/D190/D22)."""
        bank.tick += 1
        bank.n_total_seen += 1
        if is_noise_gt:
            bank.n_noise_seen += 1
        else:
            bank.n_real_seen += 1

        u_z = enc["u_z"][0]
        k_hat = enc["k_hat"][0]
        val_raw_0 = enc["val_raw"][0]
        dg_idx = tuple(int(v) for v in enc["dg_top1_idx"][0].detach().cpu().tolist())
        vq_id = int(enc["code_ids"][0].item())
        sc_probs_list = tuple(float(v) for v in enc["scope_probs"][0].detach().cpu().tolist())
        sc_q4 = _quantize_scope_4bit(sc_probs_list)
        sc_id = int(max(range(len(sc_q4)), key=lambda i: sc_q4[i]))
        ptr_max_val = float(enc["ptr_max"][0].item())

        s_key = float(F.softplus(self.raw_s_key).clamp(1.0, 12.0).item())
        b_key = float(self.b_key.clamp(1.45, 2.25).item())

        def _match_prob(sim_val: float) -> float:
            # 생물학적 NMDA 불감대: sim <= b_key 인 타 개체는 정확히 0.0! (1 - 0)^N = 1.0!
            excess = sim_val - b_key
            if excess <= 0.0:
                return 0.0
            return math.tanh(min(20.0, s_key * excess))

        def _scope_dot(a: Tuple[float, ...], b: Tuple[float, ...]) -> float:
            return max(0.0, min(1.0, sum(x * y for x, y in zip(a, b))))

        # 0) v5.2 유튜브 코덱 CA1 비교기: 기존 기억고(SSTable)와 현재 입력의 일치도·예측오차 계산 (학습과 1:1 동형!)
        best_aff = 0.0
        best_prev_sl: Optional[EpisodicSlot] = None
        for sl in bank.sstable:
            if sl.cancelled:
                continue
            sim_0 = self._slot_key_sim(sl, u_z, k_hat, use_dg_compression=use_dg_compression)
            mk_0 = _match_prob(sim_0)
            if mk_0 <= 0.0:
                continue
            ms_0 = _scope_dot(sc_probs_list, sl.scope_probs()) if use_scope_tag else 1.0
            aff_0 = mk_0 * ms_0
            if aff_0 > best_aff:
                best_aff = aff_0
                best_prev_sl = sl

        parent_tick_cand = best_prev_sl.timestamp if (best_prev_sl is not None and best_aff > 0.35) else -1
        if self.use_codec_ca1 and self.ca1_mod is not None and ("op_raw" in enc):
            op_raw_0 = enc["op_raw"][0]
            if best_prev_sl is not None and best_aff > 0.0:
                val_new_v = enc["val_raw"][0] if disable_codebook else enc["val_q"][0]
                val_new_u = F.normalize(val_new_v, dim=-1, eps=1e-5)
                if best_prev_sl.dense_val is not None and ((not use_dg_compression) or disable_codebook):
                    val_prev_v = best_prev_sl.dense_val.to(device=val_new_u.device, dtype=val_new_u.dtype)
                else:
                    cid_p = torch.tensor(best_prev_sl.vq_code_id, device=val_new_u.device, dtype=torch.long)
                    val_prev_v = self.val_quantizer.decode_code_ids(cid_p).to(
                        device=val_new_u.device, dtype=val_new_u.dtype
                    )
                val_prev_u = F.normalize(val_prev_v, dim=-1, eps=1e-5)
                raw_cos = float((val_new_u * val_prev_u).sum().item())
                prev_val_cos = raw_cos * best_aff
                val_surprise = best_aff * max(0.0, min(2.0, 1.0 - raw_cos)) * 0.5
            else:
                prev_val_cos = 0.0
                val_surprise = 0.0
            ca1_in = op_raw_0.new_tensor([best_aff, prev_val_cos, val_surprise]).unsqueeze(0)
            delta_sup_0 = float((self.ca1_mod(ca1_in).squeeze() * best_aff).clamp(-4.0, 4.0).item())
            p_write = float(torch.sigmoid(op_raw_0[0]).item())
            p_suppress = float(torch.sigmoid(op_raw_0[1] + delta_sup_0).item())
        else:
            p_write = float(enc["p_write"][0].item())
            p_suppress = float(enc["p_suppress"][0].item())

        # D60 출처 신뢰도 게이트: 신뢰도가 낮은 출처(소문/거짓)는 기존 신뢰 기억을 함부로 취소·덮어쓰지 못함!
        st_w = max(0.05, min(1.0, float(source_trust_val)))
        if st_w < 0.999:
            p_write = p_write * (0.20 + 0.80 * st_w)
            p_suppress = p_suppress * st_w

        bank.sup_ptr_max_sum += ptr_max_val
        bank.sup_ptr_count += 1
        if is_noise_gt:
            bank.pw_noise_sum += p_write
        else:
            bank.pw_real_sum += p_write
        if role_gt:
            bank.role_counts[role_gt] = bank.role_counts.get(role_gt, 0) + 1
            bank.role_pw_sum[role_gt] = bank.role_pw_sum.get(role_gt, 0.0) + p_write
            bank.role_ps_sum[role_gt] = bank.role_ps_sum.get(role_gt, 0.0) + p_suppress
        bank.recent_p_writes.append(p_write)
        if len(bank.recent_p_writes) > 32:
            bank.recent_p_writes.pop(0)

        # 1) D188/D190 학습(forward_episode)과 1:1 동일 NMDA 불감대 연속 생존도 감쇠 (절대 level<=2 즉사 버그 제거!)
        n_cancelled_now = 0
        if use_cancel_reconsol:
            for sl in bank.sstable:
                if sl.cancelled:
                    continue
                sim = self._slot_key_sim(sl, u_z, k_hat, use_dg_compression=use_dg_compression)
                mk = _match_prob(sim)
                if mk <= 0.0:
                    continue
                ms = _scope_dot(sc_probs_list, sl.scope_probs()) if use_scope_tag else 1.0
                sup = min(0.995, max(0.0, mk * ms * p_suppress))
                if sup > 1e-4:
                    new_surv = sl.decode_survival() * (1.0 - sup)
                    sl.strength_level = _encode_log_level(new_surv)
                    # 초기 강도(init_level) 대비 실제 cancel_drop_levels(기본 5단계=~71.4%) 이상 억제 시 D190 취소 표지!
                    # (정상 사실·잡담은 0~1단계 미만 변동, 순수 '취소' 턴은 5~8단계 하락 -> D193 순수 취소 환각 차단!)
                    drop_req = max(2, int(cancel_drop_levels))
                    if sl.strength_level < sl.init_level and sl.strength_level <= max(0, sl.init_level - drop_req):
                        sl.cancelled = True
                        bank.n_cancelled += 1
                        n_cancelled_now += 1
                        if parent_tick_cand < 0:
                            parent_tick_cand = sl.timestamp

        # 2) 층위 1 단기 MemTable 기록 + 중복도(Redundancy) 검사
        bank.push_memtable(dg_idx, sc_id)
        in_level = _encode_log_level(p_write)

        best_dup_slot: Optional[EpisodicSlot] = None
        best_dup_score = 0.0
        val_raw_unit = F.normalize(val_raw_0, dim=-1, eps=1e-5)
        if use_promote_gate:
            for sl in bank.sstable:
                if sl.cancelled:
                    continue
                sim = self._slot_key_sim(sl, u_z, k_hat, use_dg_compression=use_dg_compression)
                mk = _match_prob(sim)
                ms = _scope_dot(sc_probs_list, sl.scope_probs()) if use_scope_tag else 1.0
                comb = mk * ms
                if comb < 0.75:
                    continue
                if disable_codebook and sl.dense_val is not None:
                    sl_unit = F.normalize(
                        sl.dense_val.to(device=val_raw_unit.device, dtype=val_raw_unit.dtype), dim=-1, eps=1e-5
                    )
                    same_val = float((val_raw_unit * sl_unit).sum().item()) >= 0.85
                else:
                    same_val = sl.vq_code_id == vq_id
                if same_val and comb > best_dup_score:
                    best_dup_score = comb
                    best_dup_slot = sl

        # 3) 완전 스케일 불변·적응형 우선순위 큐 LSM-Tree 승격 게이트 (고정 0.45 문턱 0개!)
        if use_promote_gate:
            # 3-A) 이미 같은 (개체, 범위, VQ값)이 있으면 중복 슬롯 낭비 대신 시냅스 강도 1단계 강화(Skip-Reinforce)!
            if best_dup_slot is not None:
                best_dup_slot.strength_level = min(24, max(best_dup_slot.strength_level, in_level) + 1)
                best_dup_slot.init_level = max(best_dup_slot.init_level, best_dup_slot.strength_level)
                best_dup_slot.timestamp = bank.tick
                bank.n_dedup_reinforced += 1
                bank.n_skip_frames += 1
                if not is_noise_gt:
                    bank.n_real_promoted += 1
                return {
                    "action": "reinforce_existing",
                    "promote_score": round(p_write, 3),
                    "cancelled_prev": n_cancelled_now,
                }

            # 3-B) DNA 고정 기준선(0.78 / 0.58) + D165 감정-모드 유계 조절(±0.10):
            #      기준 자(DNA)는 절대 표류하지 않고, 탐색(-0.08)/지키기(+0.08) 모드만 안전 범위 내 조절!
            #      (allow_unbounded_drift_control=True 는 오직 Test 3-C "자유 표류 대조군" 계측 전용)
            if len(bank.recent_p_writes) >= 6:
                pw_mean = sum(bank.recent_p_writes) / float(len(bank.recent_p_writes))
                pw_max = max(bank.recent_p_writes)
                if allow_unbounded_drift_control:
                    off = max(-0.45, min(0.45, float(mode_entry_offset)))
                else:
                    off = max(-0.10, min(0.10, float(mode_entry_offset)))
                mean_cut = max(0.05, float(mean_cut_base) + off)
                max_cut = max(0.05, float(max_cut_base) + off)
                if p_write < mean_cut * pw_mean and p_write < max_cut * pw_max:
                    bank.n_filtered_out += 1
                    if n_cancelled_now > 0:
                        bank.n_cut_frames += 1
                    else:
                        bank.n_skip_frames += 1
                    if is_noise_gt:
                        bank.n_noise_rejected += 1
                    return {
                        "action": "filtered_adaptive_tail",
                        "promote_score": round(p_write, 3),
                        "cancelled_prev": n_cancelled_now,
                    }

            # 3-C) 유한 용량(32슬롯) 포화 시: 취소 슬롯 우선 회수 -> #83 유지 히스테리시스(+1레벨 보호!) 비교!
            if len(bank.sstable) >= bank.capacity:
                cancelled_idx = [i for i, sl in enumerate(bank.sstable) if sl.cancelled]
                if cancelled_idx:
                    drop_i = min(cancelled_idx, key=lambda i: bank.sstable[i].timestamp)
                    bank.sstable.pop(drop_i)
                    bank.n_evicted += 1
                else:
                    min_i = min(
                        range(len(bank.sstable)),
                        key=lambda i: (bank.sstable[i].strength_level, bank.sstable[i].timestamp),
                    )
                    if in_level <= bank.sstable[min_i].strength_level + 1:
                        bank.n_filtered_out += 1
                        if n_cancelled_now > 0:
                            bank.n_cut_frames += 1
                        else:
                            bank.n_skip_frames += 1
                        if is_noise_gt:
                            bank.n_noise_rejected += 1
                        return {
                            "action": "rejected_by_priority_queue",
                            "promote_score": round(p_write, 3),
                            "cancelled_prev": n_cancelled_now,
                        }
                    bank.sstable.pop(min_i)
                    bank.n_evicted += 1
        else:
            # PromoteGate OFF 대조군: 무분별 FIFO 저장 (잡담이 32슬롯 범람)
            if len(bank.sstable) >= bank.capacity:
                bank.sstable.pop(0)
                bank.n_evicted += 1

        # 4) 장기 SSTable 기록 (143비트 초압축 패킷 + I-Frame / P-Frame 시간축 t 연결!)
        store_dense = (not use_dg_compression) or disable_codebook
        is_pframe = (n_cancelled_now > 0) or (parent_tick_cand >= 0)
        f_type = "P" if is_pframe else "I"
        if is_pframe:
            bank.n_pframes += 1
        else:
            bank.n_iframes += 1
        new_slot = EpisodicSlot(
            dg_top1_idx=dg_idx,
            vq_code_id=vq_id,
            scope_q4=sc_q4,
            scope_id=sc_id,
            init_level=in_level,
            strength_level=in_level,
            cancelled=False,
            timestamp=bank.tick,
            dense_key=k_hat.detach().cpu().clone() if (not use_dg_compression) else None,
            dense_val=(enc["val_raw"][0] if disable_codebook else enc["val_q"][0]).detach().cpu().clone()
            if store_dense
            else None,
            is_noise_gt=is_noise_gt,
            entity_gt=entity_gt,
            frame_type=f_type,
            parent_tick=parent_tick_cand if is_pframe else -1,
            source_id=source_id,
        )
        bank.sstable.append(new_slot)
        bank.n_promoted += 1
        if not is_noise_gt:
            bank.n_real_promoted += 1
        return {
            "action": "promoted_sstable",
            "promote_score": round(p_write, 3),
            "cancelled_prev": n_cancelled_now,
        }

    @torch.no_grad()
    def query_bank(
        self,
        bank: HippocampalMemoryBank,
        enc_q: Dict[str, torch.Tensor],
        valence_q: torch.Tensor,
        use_scope_tag: bool = True,
        use_cancel_reconsol: bool = True,
        use_dg_compression: bool = True,
        disable_codebook: bool = False,
        disable_hippocampus: bool = False,
        source_trust: Optional[Dict[str, float]] = None,
    ) -> Tuple[torch.Tensor, Dict[str, object]]:
        """0-역전파 단건 질의 회상: forward_episode와 1:1 동일 수학 + D60 출처 신뢰 + D193 확신도 계측."""
        if disable_hippocampus or not bank.sstable:
            return valence_q, {
                "n_candidates": 0.0,
                "top_attn": 0.0,
                "top_sim": -9.0,
                "second_sim": -9.0,
                "sim_gap": 0.0,
                "top_survival_ratio": 0.0,
                "top_source": "none",
                "kalman_gain": 0.0,
                "null_prob": 1.0,
            }

        device = valence_q.device
        dtype = valence_q.dtype
        u_z_q = enc_q["u_z"][0]
        k_hat_q = enc_q["k_hat"][0]
        q_sc_probs = tuple(float(v) for v in enc_q["scope_probs"][0].detach().cpu().tolist())

        cand_logits: List[float] = []
        cand_vals: List[torch.Tensor] = []
        cand_sims: List[float] = []
        cand_surv_ratios: List[float] = []
        cand_sources: List[str] = []
        s_ret = float(F.softplus(self.raw_s_ret).clamp(1.0, 14.0).item())

        for sl in bank.sstable:
            # D55 선택적 마스킹: 취소 표지(D190)가 달린 슬롯은 원본은 두되 추론에서 가림!
            if use_cancel_reconsol and sl.cancelled:
                continue

            sim = self._slot_key_sim(sl, u_z_q, k_hat_q, use_dg_compression=use_dg_compression)
            ms = (
                max(0.0, min(1.0, sum(a * b for a, b in zip(q_sc_probs, sl.scope_probs()))))
                if use_scope_tag
                else 1.0
            )
            surv = sl.decode_survival() if use_cancel_reconsol else sl.decode_init_salience()
            init_sal = max(1e-4, sl.decode_init_salience())
            surv_ratio = max(0.0, min(1.0, surv / init_sal))
            trust_w = (
                max(0.05, min(1.0, float(source_trust.get(sl.source_id, 1.0))))
                if source_trust is not None
                else 1.0
            )
            eff_mask = max(1e-6, surv * ms * trust_w)
            # 학습(forward_episode)과 100% 동일한 인출 로짓 공식 (+ D60 출처 신뢰도 가중)!
            cand_logits.append(s_ret * sim + math.log(eff_mask))
            cand_sims.append(sim)
            cand_surv_ratios.append(surv_ratio)
            cand_sources.append(sl.source_id)

            if sl.dense_val is not None and ((not use_dg_compression) or disable_codebook):
                val_vec = sl.dense_val.to(device=device, dtype=dtype)
            else:
                # 오직 저장된 5비트 VQ 코드 ID(0..31)만으로 QR 역회전해 기억 값 벡터 즉시 복원!
                cid = torch.tensor(sl.vq_code_id, device=device, dtype=torch.long)
                val_vec = self.val_quantizer.decode_code_ids(cid).to(device=device, dtype=dtype)
            cand_vals.append(val_vec)

        if not cand_logits:
            return valence_q, {
                "n_candidates": 0.0,
                "top_attn": 0.0,
                "top_sim": -9.0,
                "second_sim": -9.0,
                "sim_gap": 0.0,
                "top_survival_ratio": 0.0,
                "top_source": "none",
                "kalman_gain": 0.0,
                "null_prob": 1.0,
            }

        logits_t = torch.tensor(cand_logits, device=device, dtype=dtype)
        null_t = self.null_logit.clamp(-3.0, -1.2).to(device=device, dtype=dtype).view(1)
        weights_full = F.softmax(torch.cat([logits_t, null_t], dim=0), dim=0)
        weights = weights_full[:-1]  # (K,)
        vals_t = torch.stack(cand_vals, dim=0)  # (K, d_h)
        v_mem = torch.einsum("k,kd->d", weights, vals_t).unsqueeze(0)  # (1, d_h)

        top_idx = int(weights.argmax().item())
        top_sim_v = float(cand_sims[top_idx])
        other_sims = [s for j, s in enumerate(cand_sims) if j != top_idx]
        second_sim_v = max(other_sims) if other_sims else 0.0
        sim_gap_v = top_sim_v - second_sim_v

        p_peak = weights.max().view(1, 1)
        kalman_gain = self._kalman_read_gain(p_peak)
        z_out = valence_q + kalman_gain * self.mem_read_proj(v_mem)
        return z_out, {
            "n_candidates": float(len(cand_logits)),
            "top_attn": float(weights[top_idx].item()),
            "top_sim": top_sim_v,
            "second_sim": second_sim_v,
            "sim_gap": sim_gap_v,
            "top_survival_ratio": float(cand_surv_ratios[top_idx]),
            "top_source": cand_sources[top_idx],
            "kalman_gain": float(kalman_gain.item()),
            "null_prob": float(weights_full[-1].item()),
        }
