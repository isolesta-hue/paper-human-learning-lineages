"""Helix v3.2.1: 층위 2 초경량 천체 판단 좌표계 (CelestialMacroLayer / PatternMovementIntegrator).

사용자 핵심 통찰(재규격화 · 분자 층위 -> 천체 층위) + v3.2 GPU 3-Seed Ablation 승자 반영:
  - 하위 층위(층위 1: 4D 분자 물리 + CT 3면도 XY/ZY/XZ + 시퀀스 규칙)가 만들어낸 5개 패턴 요약을
    층위 2 거시 좌표계 위의 '천체(거시 점) 5개'로 올려놓고, 천체물리학 유효 법칙으로 통합한다:
      1) 천체 질량 M_k : 신호 선명도 + 1->2라운드 궤적 안정성(#133 모션 매칭) + 경량 질량 투영
      2) 위상 간섭      : 천체 간 코사인 위상 공명(합의=보강, 모순=상쇄; 파라미터 0)
      3) 선택적 발화    : 질량 상위 K=3개 천체에만 발화 토큰(#73) 부여 후 중력 무게중심(Barycenter) 수렴!

v3.2 GPU 진단 외과수술 3종 완치:
  1. 이중 LayerNorm 버그 완전 제거: z_phys 본체에 LayerNorm을 다시 씌우지 않고 순수 잔차
     `z_out = z_phys + gate * LN(delta_celestial)` 적용 -> gate=0일 때 100% 항등 보존!
  2. 과체중 파라미터 다이어트: 12k~19k -> 단 ~1.7k 초경량 (v3.1 241k 코어의 폭발력·속도 유지!)
  3. 부드러운 비영 시작 게이트 (gate_init=0.15): Task A/D에서 게이트가 0.0004로 잠기는 현상 해소!
  4. v3.2에서 Task D 물리 붕괴(0.156)를 낸 flow_field 퇴역, 승자 celestial_macro(#73/#133) 중심 단순화.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def sinkhorn_log_matching(log_scores: torch.Tensor, n_iters: int = 3) -> torch.Tensor:
    """#122 슬롯·헝가리안 알고리즘의 미분 가능 로그 공간 Sinkhorn 1:1 소프트 매칭."""
    M_log = log_scores
    for _ in range(n_iters):
        M_log = M_log - torch.logsumexp(M_log, dim=-1, keepdim=True)
        M_log = M_log - torch.logsumexp(M_log, dim=-2, keepdim=True)
    return torch.exp(M_log)


class CelestialMacroLayer(nn.Module):
    """층위 2 초경량 천체 판단 좌표계: 질량(선명도·궤적 안정성) · 위상 간섭 · 상위 K 발화 토큰 (~1.7k)."""

    VALID_MODES = ("celestial_macro", "token_motion", "slot_matching", "none")

    def __init__(
        self,
        d_h: int = 64,
        n_views: int = 5,
        n_slots: int = 3,
        top_k_tokens: int = 3,
        mode: str = "celestial_macro",
        gate_init: float = 0.15,
    ) -> None:
        super().__init__()
        if mode not in self.VALID_MODES:
            raise ValueError(f"integrator_mode는 {self.VALID_MODES} 중 하나여야 합니다: {mode}")
        self.d_h = d_h
        self.n_views = n_views
        self.n_slots = max(1, n_slots)
        self.top_k_tokens = min(n_views, max(1, top_k_tokens))
        self.mode = mode

        self.view_norm = nn.LayerNorm(d_h)
        self.view_logits = nn.Parameter(torch.zeros(n_views))

        # 초경량 천체 질량 계측기 (celestial_macro / token_motion 공용: 64+3 -> 16 -> 1, 단 ~1.1k!)
        if mode in ("celestial_macro", "token_motion"):
            self.mass_head = nn.Sequential(
                nn.Linear(d_h + 3, 16),
                nn.GELU(),
                nn.Linear(16, 1),
            )
            # 천체 위상 보강/상쇄 결합 강도 (스칼라 1개)
            self.phase_couple = nn.Parameter(torch.tensor(0.35))

        # #122 슬롯 매칭 (Task D 카운팅 특화 대조군 보존, 초경량 저랭크)
        if mode == "slot_matching":
            d_k = 16
            self.slot_proto = nn.Parameter(torch.randn(self.n_slots, d_h) * (1.0 / math.sqrt(d_h)))
            self.slot_q = nn.Linear(d_h, d_k)
            self.slot_k = nn.Linear(d_h, d_k)

        # 잔차 델타 쪽만 정규화 (z_phys 본체에는 이중 LayerNorm 절대 적용 금지!)
        self.delta_norm = nn.LayerNorm(d_h)
        # 부드러운 비영 시작 게이트: 0.15 -> tanh(0.15)*0.5 ≈ 0.074 (기울기 생존 + 안전 개방)
        self.out_gate = nn.Parameter(torch.tensor(float(gate_init)))

    def _run_celestial_macro(
        self,
        views: torch.Tensor,
        anchor: torch.Tensor,
        prev_views: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """층위 2 천체 좌표계: 질량 M_k + 천체 간 위상 공명(보강/상쇄) + 상위 K 발화 토큰 무게중심."""
        B, M, D = views.shape
        a_exp = anchor.unsqueeze(1).expand_as(views)

        # 1) 물리 관측량 3종 (파라미터 0): 궤적 안정성(#133), 앵커 위상 일치도, 신호 선명도
        if prev_views is not None:
            motion_align = F.cosine_similarity(views, prev_views, dim=-1).unsqueeze(-1)
        else:
            motion_align = F.cosine_similarity(views, a_exp, dim=-1).unsqueeze(-1)
        anchor_cos = F.cosine_similarity(views, a_exp, dim=-1).unsqueeze(-1)
        sig_mag = torch.sqrt((views ** 2).sum(dim=-1, keepdim=True) + 1e-6) / math.sqrt(D)

        # 2) 천체 간 상호 위상 공명(보강=+합의, 상쇄=-모순; 파라미터 0)
        vn = F.normalize(views, dim=-1, eps=1e-5)
        pair_cos = torch.bmm(vn, vn.transpose(1, 2))  # (B, M, M)
        eye = torch.eye(M, device=views.device, dtype=views.dtype).unsqueeze(0)
        consensus = (pair_cos * (1.0 - eye)).sum(dim=-1, keepdim=True) / float(max(1, M - 1))  # (B, M, 1)

        # 3) 천체 질량 로그 점수: [천체 상태 - 앵커, 궤적 안정성, 앵커 일치도, 신호 선명도]
        mass_in = torch.cat([views - a_exp, motion_align, anchor_cos, sig_mag], dim=-1)  # (B, M, D+3)
        raw_mass = self.mass_head(mass_in).squeeze(-1)  # (B, M)
        if self.mode == "celestial_macro":
            raw_mass = raw_mass + self.phase_couple.clamp(-1.0, 2.0) * consensus.squeeze(-1)

        # 4) #73 선택적 발화 토큰 (질량 상위 K개 천체만 무게중심 형성, 잡음 천체 탈락!)
        k = min(self.top_k_tokens, M)
        topk_vals, topk_idx = torch.topk(raw_mass, k=k, dim=-1)
        topk_w = torch.softmax(topk_vals, dim=-1)
        mass_w = torch.zeros_like(raw_mass).scatter(-1, topk_idx, topk_w)  # (B, M)

        # 중력 무게중심(Barycenter) 변위: sum_k M_k * (p_k - anchor)
        barycenter_delta = (mass_w.unsqueeze(-1) * (views - a_exp)).sum(dim=1)
        mean_agree = (mass_w * consensus.squeeze(-1)).sum(dim=-1, keepdim=True)
        return barycenter_delta, mean_agree

    def _run_slot_matching(
        self,
        views: torch.Tensor,
        anchor: torch.Tensor,
        reg_slots: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """#122 슬롯·Sinkhorn 1:1 배치 (대조군용 초경량 버전)."""
        B, M, D = views.shape
        if reg_slots is not None and reg_slots.size(1) >= self.n_slots:
            slots = reg_slots[:, : self.n_slots]
        else:
            slots = self.slot_proto.unsqueeze(0).expand(B, self.n_slots, D)

        q = F.normalize(self.slot_q(views), dim=-1, eps=1e-5)
        k = F.normalize(self.slot_k(slots), dim=-1, eps=1e-5)
        sim = torch.bmm(q, k.transpose(1, 2)) * 3.0
        overflow = torch.zeros((B, M, 1), device=views.device, dtype=views.dtype)
        alloc = sinkhorn_log_matching(torch.cat([sim, overflow], dim=-1), n_iters=3)
        slot_alloc = alloc[..., : self.n_slots]

        filled = torch.bmm(slot_alloc.transpose(1, 2), views - anchor.unsqueeze(1))
        slot_occ = slot_alloc.sum(dim=1)
        slot_w = slot_occ / slot_occ.sum(dim=-1, keepdim=True).clamp(min=1e-4)
        delta = (slot_w.unsqueeze(-1) * filled).sum(dim=1)
        diversity = 1.0 - (slot_w ** 2).sum(dim=-1, keepdim=True)
        return delta, diversity

    def forward(
        self,
        z_phys: torch.Tensor,
        z_xy: torch.Tensor,
        z_zy: torch.Tensor,
        z_xz: torch.Tensor,
        z_seq: torch.Tensor,
        reg_slots: Optional[torch.Tensor] = None,
        prev_views: Optional[torch.Tensor] = None,
        disable_integrator: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """5개 거시 천체를 통합해 순수 잔차 보강된 z_phys(이중 LayerNorm 없음!)를 반환한다."""
        views = self.view_norm(torch.stack([z_phys, z_xy, z_zy, z_xz, z_seq], dim=1))  # (B, 5, d_h)
        zero = z_phys.new_zeros((z_phys.size(0), 1))

        if disable_integrator:
            return z_phys, views.detach(), {"int_gate": zero, "int_metric": zero}

        if self.mode == "none":
            w = torch.softmax(self.view_logits, dim=0).view(1, self.n_views, 1)
            delta = (w * (views - z_phys.unsqueeze(1))).sum(dim=1)
            metric = w.max().expand(z_phys.size(0), 1)
        elif self.mode == "slot_matching":
            delta, metric = self._run_slot_matching(views, z_phys, reg_slots)
        else:
            delta, metric = self._run_celestial_macro(views, z_phys, prev_views)

        # 핵심 수정: z_phys 본체에 이중 LayerNorm 금지! delta만 정규화해 순수 잔차 가산!
        gate = 0.55 * torch.tanh(self.out_gate)
        z_out = z_phys + gate * self.delta_norm(delta)
        return z_out, views.detach(), {
            "int_gate": gate.abs().expand(z_phys.size(0), 1),
            "int_metric": metric,
        }


# 하위 호환 별칭
PatternMovementIntegrator = CelestialMacroLayer
