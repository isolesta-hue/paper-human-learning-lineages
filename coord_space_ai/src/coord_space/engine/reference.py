"""기판 2(EmbeddingDiffSubstrate): RoPE 복소 회전 위상 + 중성 레지스터 + 시간 인과 차분 어텐션.

Helix v3.1 핵심 업그레이드:
  - RoPE (Rotary Position Embedding, zWea7mHBm5w): 고정 길이 pos_emb 덧셈 대신 Q/K를 연속 시간축
    time_t에 따라 복소 평면 회전시켜 상대 거리(t_j - t_i)만 보존 & 무한 길이 외삽 확보!
  - 중성 작업대 레지스터 토큰 (ViT Registers, 5-q4G7_zV6E): 입력 의미 없는 빈 스크래치패드 토큰
    3개를 앞에 배치해 다중 개체·부정·수량 임시 상태를 일반 단어 오염 없이 보관!
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def apply_rope_1d(x: torch.Tensor, time_t: torch.Tensor, base: float = 100.0) -> torch.Tensor:
    """연속 시간축 time_t: (B, N, 1)로 헤드 텐서 x: (B, H, N, d_head)에 복소 평면 회전(RoPE)을 적용한다."""
    d_head = x.size(-1)
    half = d_head // 2
    if half == 0:
        return x
    device = x.device
    dtype = x.dtype
    idx = torch.arange(0, half, device=device, dtype=dtype)
    freqs = torch.exp(-math.log(base) * idx / float(half))  # (half,)
    angles = time_t.to(dtype).unsqueeze(1) * freqs.view(1, 1, 1, half)  # (B, 1, N, half)
    cos_a = torch.cos(angles)
    sin_a = torch.sin(angles)

    x1 = x[..., 0 : half * 2 : 2]
    x2 = x[..., 1 : half * 2 : 2]
    rot1 = x1 * cos_a - x2 * sin_a
    rot2 = x1 * sin_a + x2 * cos_a
    rotated = torch.stack([rot1, rot2], dim=-1).flatten(-2)
    if half * 2 < d_head:
        return torch.cat([rotated, x[..., half * 2 :]], dim=-1)
    return rotated


@dataclass
class EmbeddingSubstrateOutput:
    """기판 2(임베딩 + RoPE 차분 어텐션)의 독립 출력 묶음."""

    h_seq: torch.Tensor          # (B, N_full, d_h) 레지스터 포함 시퀀스 상태
    z_emb: torch.Tensor          # (B, d_h) 질문·전역·레지스터 통합 요약 출력
    fingerprint: torch.Tensor    # (B, 4) 차분 과정 지문 [pos_peak, neg_peak, diff_tv, net_balance]
    verifier_feat: torch.Tensor  # (B, 4) 자체 일관성·신뢰도 검증 특징


class DifferentialAttentionLayer(nn.Module):
    """RoPE 복소 회전 + 시간 인과 바이어스가 결합된 단일 차분 어텐션(유사도 - lambda * 불일치도) 층."""

    def __init__(self, d_h: int = 64, n_heads: int = 4) -> None:
        super().__init__()
        if d_h % n_heads != 0:
            raise ValueError(f"d_h({d_h})는 n_heads({n_heads})의 배수여야 합니다.")
        self.d_h = d_h
        self.n_heads = n_heads
        self.d_head = d_h // n_heads
        self.scale = 1.0 / math.sqrt(self.d_head)

        self.norm1 = nn.LayerNorm(d_h)
        self.q_pos = nn.Linear(d_h, d_h)
        self.k_pos = nn.Linear(d_h, d_h)
        self.q_neg = nn.Linear(d_h, d_h)
        self.k_neg = nn.Linear(d_h, d_h)
        self.v_proj = nn.Linear(d_h, d_h)
        self.out_proj = nn.Linear(d_h, d_h)

        self.lambda_logit = nn.Parameter(torch.zeros(n_heads))
        self.time_past_bias = nn.Parameter(torch.zeros(n_heads))
        self.time_future_bias = nn.Parameter(torch.zeros(n_heads))
        self.head_norm = nn.LayerNorm(self.d_head)

        self.norm2 = nn.LayerNorm(d_h)
        self.ffn = nn.Sequential(
            nn.Linear(d_h, d_h * 2),
            nn.GELU(),
            nn.Linear(d_h * 2, d_h),
        )

    def _split_heads(self, t: torch.Tensor) -> torch.Tensor:
        B, N, _ = t.shape
        return t.view(B, N, self.n_heads, self.d_head).transpose(1, 2)

    def forward(
        self,
        x: torch.Tensor,
        valid_mask: torch.Tensor,
        time_t: Optional[torch.Tensor] = None,
        bounds: float = 20.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, N, _ = x.shape
        vm_f = valid_mask.unsqueeze(-1).float()
        key_mask = (~valid_mask).view(B, 1, 1, N)

        xn = self.norm1(x)
        qp = self._split_heads(self.q_pos(xn))
        kp = self._split_heads(self.k_pos(xn))
        qn = self._split_heads(self.q_neg(xn))
        kn = self._split_heads(self.k_neg(xn))
        v = self._split_heads(self.v_proj(xn))

        # RoPE 복소 회전 적용: 절대 위치 없이 상대 시간차 (t_j - t_i)를 내적에 직접 반영!
        if time_t is not None:
            qp = apply_rope_1d(qp, time_t)
            kp = apply_rope_1d(kp, time_t)
            qn = apply_rope_1d(qn, time_t)
            kn = apply_rope_1d(kn, time_t)

        logits_pos = torch.matmul(qp, kp.transpose(-1, -2)) * self.scale
        logits_neg = torch.matmul(qn, kn.transpose(-1, -2)) * self.scale

        if time_t is not None:
            rel_t = (time_t.unsqueeze(1) - time_t.unsqueeze(2)).squeeze(-1) / bounds
            past_w = self.time_past_bias.view(1, self.n_heads, 1, 1)
            fut_w = self.time_future_bias.view(1, self.n_heads, 1, 1)
            t_bias = past_w * F.relu(-rel_t).unsqueeze(1) + fut_w * F.relu(rel_t).unsqueeze(1)
            logits_pos = logits_pos + t_bias
            logits_neg = logits_neg - 0.5 * t_bias

        logits_pos = logits_pos.masked_fill(key_mask, -1e4)
        logits_neg = logits_neg.masked_fill(key_mask, -1e4)

        attn_pos = torch.softmax(logits_pos, dim=-1)
        attn_neg = torch.softmax(logits_neg, dim=-1)

        pair_f = valid_mask.view(B, 1, N, 1).float() * valid_mask.view(B, 1, 1, N).float()
        attn_pos = attn_pos * pair_f
        attn_neg = attn_neg * pair_f

        lam = torch.sigmoid(self.lambda_logit).view(1, self.n_heads, 1, 1)
        attn_diff = attn_pos - lam * attn_neg

        out_h = torch.matmul(attn_diff, v)
        out_h = self.head_norm(out_h) * (1.0 - lam)
        out_cat = out_h.transpose(1, 2).reshape(B, N, self.d_h)
        h = (x + self.out_proj(out_cat)) * vm_f
        h = (h + self.ffn(self.norm2(h))) * vm_f

        pos_peak = attn_pos.max(dim=-1).values.mean(dim=1).unsqueeze(-1)
        neg_peak = attn_neg.max(dim=-1).values.mean(dim=1).unsqueeze(-1)
        diff_tv = 0.5 * (attn_pos - attn_neg).abs().sum(dim=-1).mean(dim=1).unsqueeze(-1)
        net_bal = attn_diff.sum(dim=-1).mean(dim=1).unsqueeze(-1)
        fp = torch.cat([pos_peak, neg_peak, diff_tv, net_bal], dim=-1) * vm_f
        return h, fp


class EmbeddingDiffSubstrate(nn.Module):
    """완전 분리된 기판 2: RoPE 임베딩 공간 + 중성 레지스터 + 시간 인과 차분 어텐션 규칙."""

    def __init__(self, d_h: int = 64, n_heads: int = 4, n_steps: int = 2, n_registers: int = 3) -> None:
        super().__init__()
        self.d_h = d_h
        self.n_steps = n_steps
        self.n_registers = max(0, n_registers)
        if self.n_registers > 0:
            self.reg_tokens = nn.Parameter(torch.randn(1, self.n_registers, d_h) * (1.0 / math.sqrt(d_h)))
        else:
            self.reg_tokens = None

        self.layer = DifferentialAttentionLayer(d_h=d_h, n_heads=n_heads)
        self.bc_norm = nn.LayerNorm(d_h)
        self.bc_gate = nn.Linear(d_h * 2, d_h)
        # [q_h, g_h, reg_h, fp_q] = d_h * 3 + 4
        self.summary_proj = nn.Sequential(
            nn.Linear(d_h * 3 + 4, d_h),
            nn.GELU(),
            nn.LayerNorm(d_h),
        )

    def prepend_registers(
        self,
        x_obs: torch.Tensor,
        valid_mask: torch.Tensor,
        query_mask: torch.Tensor,
        time_t: torch.Tensor,
        bounds: float = 20.0,
        disable_registers: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
        """중성 작업대 레지스터 토큰 R개를 시퀀스 앞에 부착한다 (NH 166 제거 탐침 시 0개)."""
        R = self.n_registers if (self.reg_tokens is not None and not disable_registers) else 0
        if R == 0:
            return x_obs, valid_mask, query_mask, time_t, 0
        B = x_obs.size(0)
        device = x_obs.device
        dtype = x_obs.dtype
        regs = self.reg_tokens.expand(B, R, self.d_h)
        reg_v = torch.ones((B, R), device=device, dtype=torch.bool)
        reg_q = torch.zeros((B, R), device=device, dtype=query_mask.dtype)
        reg_t = torch.full((B, R, 1), bounds, device=device, dtype=dtype)
        return (
            torch.cat([regs, x_obs], dim=1),
            torch.cat([reg_v, valid_mask], dim=1),
            torch.cat([reg_q, query_mask], dim=1),
            torch.cat([reg_t, time_t], dim=1),
            R,
        )

    def step_once(
        self,
        h: torch.Tensor,
        valid_mask: torch.Tensor,
        time_t: Optional[torch.Tensor] = None,
        bounds: float = 20.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.layer(h, valid_mask, time_t=time_t, bounds=bounds)

    def receive_broadcast(
        self,
        h: torch.Tensor,
        bc_vec: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        """공용 게시판(GlobalWorkspace)의 1차 인식 방송을 시퀀스에 부드럽게 반영한다."""
        vm_f = valid_mask.unsqueeze(-1).float()
        bc_exp = bc_vec.unsqueeze(1).expand_as(h)
        delta = self.bc_gate(torch.cat([h, bc_exp], dim=-1))
        return self.bc_norm(h + 0.35 * delta) * vm_f

    def summarize(
        self,
        h: torch.Tensor,
        prev_h: torch.Tensor,
        fp_mean: torch.Tensor,
        valid_mask: torch.Tensor,
        query_mask: torch.Tensor,
        n_reg: int = 0,
    ) -> EmbeddingSubstrateOutput:
        vm_f = valid_mask.unsqueeze(-1).float()
        v_cnt = vm_f.sum(dim=1).clamp(min=1.0)
        qm = query_mask.unsqueeze(-1)
        q_sum = qm.sum(dim=1).clamp(min=1e-4)

        q_h = (qm * h).sum(dim=1) / q_sum
        g_h = (vm_f * h).sum(dim=1) / v_cnt
        reg_h = h[:, :n_reg].mean(dim=1) if n_reg > 0 else h.new_zeros((h.size(0), self.d_h))
        fp_q = (qm * fp_mean).sum(dim=1) / q_sum

        z_emb = self.summary_proj(torch.cat([q_h, g_h, reg_h, fp_q], dim=-1))

        step_delta = torch.sqrt(((h - prev_h) ** 2).sum(dim=-1, keepdim=True) + 1e-6) / math.sqrt(self.d_h)
        mean_delta = (vm_f * step_delta).sum(dim=1) / v_cnt
        stability = 1.0 / (1.0 + mean_delta)
        verifier_feat = torch.cat([fp_q[:, 0:1], fp_q[:, 2:3], 1.0 - fp_q[:, 1:2], stability], dim=-1)

        return EmbeddingSubstrateOutput(
            h_seq=h,
            z_emb=z_emb,
            fingerprint=fp_q,
            verifier_feat=verifier_feat,
        )

    def forward(
        self,
        x_obs: torch.Tensor,
        valid_mask: torch.Tensor,
        query_mask: torch.Tensor,
        time_t: Optional[torch.Tensor] = None,
        bounds: float = 20.0,
    ) -> EmbeddingSubstrateOutput:
        t_in = time_t if time_t is not None else x_obs.new_zeros((x_obs.size(0), x_obs.size(1), 1))
        h, v_full, q_full, t_full, n_reg = self.prepend_registers(x_obs, valid_mask, query_mask, t_in, bounds=bounds)
        fp_acc = h.new_zeros((h.size(0), h.size(1), 4))
        prev_h = h
        for _ in range(self.n_steps):
            prev_h = h
            h, fp = self.step_once(h, v_full, time_t=t_full, bounds=bounds)
            fp_acc = fp_acc + fp
        return self.summarize(h, prev_h, fp_acc / max(1, self.n_steps), v_full, q_full, n_reg=n_reg)
