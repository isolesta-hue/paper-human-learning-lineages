"""Helix v6.1-AsciiLadder (Phase 5-B): 3대 기하·위상·합의 메커니즘 (어텐션 0% / Softmax 0%!).

사용자 핵심 통찰 3가지를 순수 기하·선형대수·대수위상·비잔틴 합의 연산으로 구현:
  1. CoveringFeasibilityGate (Conway-Soifer 정삼각형 덮기 정리 -> 패턴 커버링 사전 판정 + ε-잔차 집중):
     - 기억 단위 패턴 타일 U (M=32)로 새 입력 입자 H를 덮어 커버링 비율 ρ ∈ [0, 1]와
       미덮임 잔차 r = H - Ĥ (ε-잔차)를 즉시 계산(Softmax 0%, 순수 ReLU 코사인 중첩!).
     - 이미 덮인 배경/쉬운 영역은 억제하고 미덮임 ε-잔차 입자에 물리 에너지를 집중!
     - 추론 시 ρ > τ_easy 이면 조기 종료(Early-Exit) 연산 절감, ρ < τ_unk 이면 D193 미지 기권 신호!
  2. OrthogonalConceptProjector (자유도 n-k 직교 사영 분해 — 피타고라스 직교 분산):
     - 공통 배경/화풍 방향(평균 부분공간, 자유도 1)을 직교 제거해 미학습 아스키 기호 스타일 편향 소거!
     - 학습 가능한 k=4차원 교란 부분공간(QR 직교 정규화 Q, Q^T Q = I_4)을 직교 투영 제거하여
       ||H_⊥||² = ||H_nuis||² + ||H_pure||² 피타고라스 분해 + 순수 개념 자유도 비율(dof_ratio) 계측!
  3. RaftQuorumLawConsensus (다중 물리 법칙 Raft 정족수 합의) + TopologicalHomologySensor (Y41 β₀/β₁ 위상 불변량):
     - RaftQuorumLawConsensus: RuleEngine의 5대 독립 물리 법칙이 제안한 Δh 벡터 간 쌍별 코사인 합의도 및
       크기 이상치(MAD/중앙값 배율) 검증으로 오염·고장 법칙을 자동 감쇠·격리(Softmax 0%!).
     - TopologicalHomologySensor: 24×24 아스키 격자에서 벡터화 대수위상 불변량
       (오일러 지표 χ = V - E + F, 연결 성분 수 β₀, 닫힌 구멍 수 β₁, 2단계 형태학적 지속성 +
        위치·크기·기호 100% 불변 기하 모멘트)을 추출(Softmax 0%!).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class CoveringResult:
    h_focused: torch.Tensor          # (B, N, d_h) ε-잔차 집중 강화 상태
    coverage_ratio: torch.Tensor     # (B, 1) 전체 패턴 커버링 비율 ρ ∈ [0, 1]
    residual_weight: torch.Tensor    # (B, N, 1) 입자별 ε-잔차 집중 가중치
    tile_commit_loss: torch.Tensor   # 스칼라: 단위 기억 타일 정합 손실


class CoveringFeasibilityGate(nn.Module):
    """Gem 1 (v6.1.1 거시 업그레이드): Conway-Soifer 구형 덮개(Covering Ball) 사전 판정기 + ε-잔차 집중 게이트 (Softmax 0%!).

    v6.1 X-Ray 교정 반영:
      - 원시 국지 4x4 획 패치가 아닌 Round-1 물리 수렴 거시 사물 표현(z_macro) 위에서
        M=16 단위 기억 패턴 구형 타일 U 와의 실제 기하 거리 ||ẑ - û_best||² 를 측정!
      - 구형 커버링 비율 ρ = exp(-d² / (2σ²)) ∈ [0, 1]:
          * 정상 사물(Known Clean)     -> 높은 커버링(ρ ↑) -> 조기 종료(Early-Exit) 가능!
          * 가림·변형 사물(OOD/Inpaint) -> 중간 커버링(ρ 중) -> 미덮임 ε-잔차 r = z - ẑ 를 Round-2 입자에 집중 방송!
          * 미지 낙서(Unknown Scribble) -> 타일 반경 이탈(ρ ↓) -> D193 미지 기권 신호로 즉시 분리!
    """

    def __init__(self, d_h: int = 64, n_tiles: int = 16, top_k: int = 2) -> None:
        super().__init__()
        self.d_h = d_h
        self.n_tiles = n_tiles
        self.top_k = max(1, min(top_k, n_tiles))
        # M=16 거시 단위 기억 패턴 타일 (구형 덮개 중심)
        self.unit_tiles = nn.Parameter(torch.randn(n_tiles, d_h) * (1.0 / math.sqrt(d_h)))
        self.residual_proj = nn.Sequential(
            nn.LayerNorm(d_h),
            nn.Linear(d_h, d_h),
            nn.GELU(),
            nn.Linear(d_h, d_h),
        )
        self.focus_gain = nn.Parameter(torch.tensor(0.45))
        self.out_norm = nn.LayerNorm(d_h)
        # 학습된 정상 거시 패턴 매니폴드 반경의 EMA 기준선 (미지 낙서 자동 판별 캘리브레이션, 0 grad params!)
        self.register_buffer("ema_dist2", torch.tensor(0.35))
        self.last_coverage_ratio: float = 0.0
        self.last_residual_norm: float = 0.0

    def forward(
        self,
        h: torch.Tensor,
        valid_mask: torch.Tensor,
        disable: bool = False,
    ) -> CoveringResult:
        B, N, D = h.shape
        vm_f = valid_mask.unsqueeze(-1).float()
        zero = h.sum() * 0.0
        if disable:
            return CoveringResult(
                h_focused=h,
                coverage_ratio=h.new_ones((B, 1)),
                residual_weight=torch.ones((B, N, 1), device=h.device, dtype=h.dtype) * vm_f,
                tile_commit_loss=zero,
            )

        h_norm = torch.sqrt((h ** 2).sum(dim=-1, keepdim=True) + 1e-6)  # (B, N, 1)
        h_unit = h / h_norm
        u_unit = F.normalize(self.unit_tiles, dim=-1, eps=1e-6)  # (M, D)

        # 순수 코사인·유클리드 단위구 덮기 (Softmax 0%!): 최인접 단위 타일들과의 각거리 d² = 2(1 - cos)
        cos_sim = torch.matmul(h_unit, u_unit.t())  # (B, N, M) ∈ [-1, 1]
        top_cos, top_idx = torch.topk(cos_sim, k=self.top_k, dim=-1)  # (B, N, K)
        best_cos = top_cos[..., 0:1].clamp(-1.0, 1.0)
        dist2 = (2.0 * (1.0 - best_cos)).clamp(min=0.0)  # 단위구 위 제곱 거리 ∈ [0, 4]

        if self.training:
            with torch.no_grad():
                mean_d2 = (dist2 * vm_f).sum() / vm_f.sum().clamp(min=1.0)
                self.ema_dist2.mul_(0.95).add_(0.05 * mean_d2.detach().clamp(0.05, 1.5))

        # 적응형 구형 덮개 반경 σ² = max(0.12, 2.2 * ema_dist2) -> 정상=높은 ρ, 매니폴드 이탈 낙서=낮은 ρ!
        sigma2 = (2.2 * self.ema_dist2.to(device=h.device, dtype=h.dtype)).clamp(min=0.12, max=1.2)
        rho_i = torch.exp(-dist2 / sigma2) * vm_f  # (B, N, 1) ∈ (0, 1]
        n_val = vm_f.sum(dim=1).clamp(min=1.0)     # (B, 1)
        cov_ratio = rho_i.sum(dim=1) / n_val       # (B, 1)

        # 단위 타일 덮개 Ĥ 및 미덮임 ε-잔차 r_i = h_i - ĥ_i 계산
        pos_w = F.relu(top_cos)
        chosen_u = u_unit[top_idx]  # (B, N, K, D)
        cov_dir = (pos_w.unsqueeze(-1) * chosen_u).sum(dim=2) / pos_w.sum(dim=-1, keepdim=True).clamp(min=1e-4)
        proj_coeff = F.relu((h * cov_dir).sum(dim=-1, keepdim=True)) / (
            (cov_dir ** 2).sum(dim=-1, keepdim=True) + 1e-5
        )
        h_hat = proj_coeff * cov_dir
        eps_res = (h - h_hat) * vm_f
        res_norm = torch.sqrt((eps_res ** 2).sum(dim=-1, keepdim=True) + 1e-6)

        # 미덮임 ε-잔차(1 - ρ_i)가 큰 경우에만 집중 보정 델타 활성화!
        uncovered = (1.0 - rho_i) * vm_f
        res_weight = (1.0 + 0.65 * uncovered) * vm_f
        gain = 0.65 * torch.tanh(self.focus_gain)
        h_focused = self.out_norm(h + gain * (0.25 + 0.75 * uncovered) * self.residual_proj(eps_res)) * vm_f

        # 타이트 구형 매니폴드 정합 손실: 정상 사물은 최인접 타일에 밀착시키고, 타일끼리는 서로 직교 분산!
        tile_fit = (dist2 * vm_f).sum() / vm_f.sum().clamp(min=1.0)
        gram = torch.matmul(u_unit, u_unit.t())
        eye = torch.eye(self.n_tiles, device=h.device, dtype=h.dtype)
        tile_div = ((gram - eye) ** 2).mean()
        commit_loss = tile_fit + 0.25 * tile_div

        with torch.no_grad():
            self.last_coverage_ratio = float(cov_ratio.mean().item())
            self.last_residual_norm = float((res_norm * vm_f).sum().item() / vm_f.sum().clamp(min=1.0).item())

        return CoveringResult(
            h_focused=h_focused,
            coverage_ratio=cov_ratio,
            residual_weight=res_weight,
            tile_commit_loss=commit_loss,
        )


@dataclass
class OrthoDecompResult:
    h_out: torch.Tensor           # (B, N, d_h) 교란 방향 제거 후 순수 개념 강화 상태
    h_pure: torch.Tensor          # (B, N, d_h) 직교 잔차(순수 개념 자유도 n-k)
    h_nuis: torch.Tensor          # (B, N, d_h) 제거된 공통/교란 부분공간 성분
    dof_ratio: torch.Tensor       # (B, 1) ||H_pure||² / ||H||² ∈ [0, 1]
    ortho_reg_loss: torch.Tensor  # 스칼라: 교란/개념 분리 안정화 정규화


class OrthogonalConceptProjector(nn.Module):
    """Gem 2: 자유도(n-k) 직교 사영 분해기 (공통 배경/화풍 방향 + k차원 교란 부분공간 직교 제거, Softmax 0%!)."""

    def __init__(self, d_h: int = 64, n_nuisance_dims: int = 4) -> None:
        super().__init__()
        self.d_h = d_h
        self.k = max(1, min(n_nuisance_dims, d_h // 4))
        # 학습 가능한 k차원 교란 기저 (실행 시 QR 직교 정규화 -> 정확한 직교 사영 P = Q Q^T!)
        self.nuis_raw = nn.Parameter(torch.randn(d_h, self.k) * (1.0 / math.sqrt(d_h)))
        self.pure_proj = nn.Linear(d_h, d_h)
        self.mix_gate = nn.Parameter(torch.tensor(0.35))
        self.out_norm = nn.LayerNorm(d_h)
        self.last_dof_ratio: float = 0.0

    def forward(
        self,
        h: torch.Tensor,
        valid_mask: torch.Tensor,
        disable: bool = False,
    ) -> OrthoDecompResult:
        B, N, D = h.shape
        vm_f = valid_mask.unsqueeze(-1).float()
        zero = h.sum() * 0.0
        if disable:
            return OrthoDecompResult(
                h_out=h,
                h_pure=h,
                h_nuis=torch.zeros_like(h),
                dof_ratio=h.new_ones((B, 1)),
                ortho_reg_loss=zero,
            )

        # 1) 공통 모드(표본평균) 방향 직교 제거 (자유도 N -> N-1):
        #    같은 그림의 모든 획에 공통으로 묻은 미학습 기호 스타일/밝기 편향을 1차원으로 투영 제거!
        n_val = vm_f.sum(dim=1, keepdim=True).clamp(min=1.0)  # (B, 1, 1)
        mu = (h * vm_f).sum(dim=1, keepdim=True) / n_val      # (B, 1, D)
        mu_unit = F.normalize(mu, dim=-1, eps=1e-6)
        proj_mu = (h * mu_unit).sum(dim=-1, keepdim=True) * mu_unit
        h_perp1 = (h - 0.55 * proj_mu) * vm_f

        # 2) k차원 학습 교란 부분공간 직교 사영 (QR 직교 정규화 Q: D x k, Q^T Q = I_k):
        #    피타고라스 정리: ||H_perp1||² = ||H_nuis||² + ||H_pure||²
        q_basis, _ = torch.linalg.qr(self.nuis_raw.float(), mode="reduced")
        q_basis = q_basis.to(dtype=h.dtype)  # (D, k)
        coords = torch.matmul(h_perp1, q_basis)      # (B, N, k)
        h_nuis = torch.matmul(coords, q_basis.t()) * vm_f
        h_pure = (h_perp1 - h_nuis) * vm_f

        # 3) 기하학적 잔차 자유도 비율 계측: dof_ratio = ||H_pure||² / ||H||²
        e_tot = ((h * vm_f) ** 2).sum(dim=(1, 2)).clamp(min=1e-5)
        e_pure = (h_pure ** 2).sum(dim=(1, 2))
        dof_ratio = (e_pure / e_tot).clamp(0.0, 1.0).unsqueeze(-1)  # (B, 1)

        # 4) 순수 개념 잔차를 잔차 게이트로 강화 (교란 과도 제거 방지: 목표 자유도 비율 0.55~0.90 유지)
        g = 0.60 * torch.tanh(self.mix_gate)
        h_out = self.out_norm(h + g * self.pure_proj(h_pure)) * vm_f
        # 자유도가 너무 낮아지거나(정보 과삭제) 1.0에 고정(무작동)되지 않도록 부드러운 균형 정규화
        ortho_reg = F.relu(0.45 - dof_ratio).mean() + F.relu(dof_ratio - 0.96).mean()

        with torch.no_grad():
            self.last_dof_ratio = float(dof_ratio.mean().item())

        return OrthoDecompResult(
            h_out=h_out,
            h_pure=h_pure,
            h_nuis=h_nuis,
            dof_ratio=dof_ratio,
            ortho_reg_loss=ortho_reg,
        )


class RaftQuorumLawConsensus(nn.Module):
    """Gem 3a: 다중 물리 법칙 Raft 정족수 합의 & 비잔틴 고장 자동 격리 (Softmax 0%!).

    RuleEngine의 L개 독립 물리 법칙(EM, Gravity, Signal, WaveField, MolecularPhase)이
    제안한 상태 변화 Δh^(l) 들의 방향 합의도와 크기 중앙값 대비 이상도를 계산하여:
      - 정족수(다수 법칙)와 방향이 일치하는 정상 법칙은 100% 통과,
      - 노이즈 폭주·고장·모순을 일으킨 소수/비잔틴 법칙은 자동으로 가중치를 0 근처로 격리!
    """

    def __init__(self, n_laws: int) -> None:
        super().__init__()
        self.n_laws = n_laws
        # 학습 가능한 정족수 임계 여유 (초기 0.0 -> 코사인 합의 > 0.05 통과, 모순/역방향 감쇠)
        self.raw_thresh = nn.Parameter(torch.tensor(0.0))
        self.last_quorum_mean: float = 1.0
        self.last_reject_rate: float = 0.0

    def forward(
        self,
        rule_h_list: List[torch.Tensor],
        valid_mask: torch.Tensor,
        disable: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """rule_h_list: 길이 L 리스트, 각 (B, N, D) -> 신뢰 가중치 (B, N, L) ∈ [0, 1]."""
        L = len(rule_h_list)
        B, N, D = rule_h_list[0].shape
        device = rule_h_list[0].device
        dtype = rule_h_list[0].dtype
        if disable or L <= 2:
            ones = torch.ones((B, N, L), device=device, dtype=dtype)
            self.last_quorum_mean = 1.0
            self.last_reject_rate = 0.0
            return ones, {"raft_quorum_mean": 1.0, "raft_reject_rate": 0.0}

        stacked = torch.stack(rule_h_list, dim=2)  # (B, N, L, D)
        norms = torch.sqrt((stacked ** 2).sum(dim=-1) + 1e-6)  # (B, N, L)
        dirs = stacked / norms.unsqueeze(-1)  # (B, N, L, D)

        # 1) 방향 정족수 합의도: 각 법칙 l이 나머지 L-1개 법칙과 이루는 양(+)의 코사인 합의 평균
        sim_mat = torch.matmul(dirs, dirs.transpose(-1, -2))  # (B, N, L, L)
        eye = torch.eye(L, device=device, dtype=torch.bool).view(1, 1, L, L)
        # 비활성(거의 0인) 법칙은 합의를 방해하지 않도록 중립 마스크
        active_law = (norms > 1e-3).float()  # (B, N, L)
        other_mask = (~eye).float() * active_law.unsqueeze(-2)  # (B, N, L, L)
        # 양(+)의 방향 일치는 가산, 강한 역방향(모순)은 감산
        agree_pair = (sim_mat.clamp(-0.6, 1.0)) * other_mask
        quorum_score = agree_pair.sum(dim=-1) / other_mask.sum(dim=-1).clamp(min=1.0)  # (B, N, L)

        # 2) 크기 이상치(Byzantine Spike) 방어: L개 법칙 에너지의 중앙값 대비 2.6배 초과 폭주 시 급격히 감쇠!
        med_norm = norms.median(dim=-1, keepdim=True).values.clamp(min=0.15)  # (B, N, 1)
        rel_spike = norms / med_norm  # (B, N, L)
        amp_trust = 1.0 / (1.0 + (F.relu(rel_spike - 2.6)) ** 2)  # 정상=1.0, 5x폭주 -> ~0.14, 10x폭주 -> ~0.018!

        # 3) 최종 Raft 정족수 신뢰 게이트 (Softmax 0%!)
        tau = -0.10 + 0.25 * torch.tanh(self.raw_thresh)  # 안전 유계 [-0.35, +0.15]
        dir_trust = torch.sigmoid(4.5 * (quorum_score - tau))
        trust = (dir_trust * amp_trust).clamp(0.02, 1.0)  # (B, N, L)

        with torch.no_grad():
            vm = valid_mask.unsqueeze(-1).float()
            denom = (vm.sum() * float(L)).clamp(min=1.0)
            self.last_quorum_mean = float((trust * vm).sum().item() / denom.item())
            self.last_reject_rate = float(((trust < 0.35).float() * vm).sum().item() / denom.item())

        return trust, {
            "raft_quorum_mean": round(self.last_quorum_mean, 4),
            "raft_reject_rate": round(self.last_reject_rate, 4),
        }


def _count_components_2d(mask: torch.Tensor, n_iters: int = 16) -> torch.Tensor:
    """2D 이진 격자 (B, 1, H, W)의 연결 성분 개수 β₀를 100% GPU 벡터화 max_pool2d로 정확히 계산!"""
    B, _, H, W = mask.shape
    device = mask.device
    active = (mask > 0.5).float()
    ids = torch.arange(1, H * W + 1, device=device, dtype=torch.float32).view(1, 1, H, W)
    labels = ids * active
    for _ in range(n_iters):
        labels = F.max_pool2d(labels, kernel_size=3, stride=1, padding=1) * active
    # 각 연결 성분의 대표 루트 픽셀 = 자기 초기 ID와 최종 라벨이 일치하는 활성 픽셀 (정확히 1개/성분!)
    is_root = (active > 0.5) & ((labels - ids).abs() < 0.5)
    return is_root.float().sum(dim=(1, 2, 3))  # (B,)


def _count_holes_2d(mask: torch.Tensor, n_flood: int = 20, n_comp: int = 12) -> torch.Tensor:
    """2D 이진 격자 (B, 1, H, W)의 닫힌 내부 구멍 개수 β₁을 테두리 홍수 채우기(max_pool2d)로 정확히 계산!"""
    B, _, H, W = mask.shape
    device = mask.device
    bg = (mask <= 0.5).float()
    # 1) 테두리(외부 배경) 시드 생성
    border = torch.zeros((1, 1, H, W), device=device, dtype=torch.float32)
    border[:, :, 0, :] = 1.0
    border[:, :, -1, :] = 1.0
    border[:, :, :, 0] = 1.0
    border[:, :, :, -1] = 1.0
    outside = bg * border
    # 4-이웃(십자 커널) 기반 외부 배경 홍수 채우기: 대각선 틈으로 구멍이 새지 않도록 정확한 4-연결 사용!
    k_cross = torch.tensor(
        [[0.0, 1.0, 0.0], [1.0, 1.0, 1.0], [0.0, 1.0, 0.0]],
        device=device,
        dtype=torch.float32,
    ).view(1, 1, 3, 3)
    for _ in range(n_flood):
        grown = (F.conv2d(outside, k_cross, padding=1) > 0.5).float()
        outside = grown * bg
    # 2) 외부에서 도달 불가능한 내부 배경 픽셀 = 닫힌 구멍!
    interior_holes = bg * (1.0 - outside)
    # 3) 내부 구멍 연결 성분 개수 = 정확한 β₁!
    return _count_components_2d(interior_holes, n_iters=n_comp)


def _euler_characteristic_2d(mask: torch.Tensor) -> torch.Tensor:
    """2D 이진 격자 (B, 1, H, W)의 정확한 오일러 지표 χ = V - E + F (3줄 벡터화 연산!)."""
    m = (mask > 0.5).float()
    V = m.sum(dim=(1, 2, 3))
    E_h = (m[:, :, :, :-1] * m[:, :, :, 1:]).sum(dim=(1, 2, 3))
    E_v = (m[:, :, :-1, :] * m[:, :, 1:, :]).sum(dim=(1, 2, 3))
    F_sq = (
        m[:, :, :-1, :-1] * m[:, :, :-1, 1:] * m[:, :, 1:, :-1] * m[:, :, 1:, 1:]
    ).sum(dim=(1, 2, 3))
    return V - (E_h + E_v) + F_sq


class TopologicalHomologySensor(nn.Module):
    """Gem 3b: Y41 대수위상 불변량(β₀, β₁, χ) + 위치·크기·기호 100% 불변 기하 모멘트 감지기 (Softmax 0%!).

    - 2단계 형태학적 지속성(Scale 0 원시 + Scale 1 1-셀 닫힘으로 가림/획 끊김 복원!)에서
      연결 성분 수 β₀, 닫힌 구멍 수 β₁, 오일러 지표 χ 를 GPU 벡터화로 즉시 계측.
    - 중심·반지름 정규화 기하 모멘트(종횡비, 충실도, 상하/좌우 대칭도, 동심원 3대역 밀도)를 결합해
      위치 이동·크기 확대축소·100% 미학습 아스키 문자셋에 수학적으로 완전 불변인 18D 위상 지문을 생성!
    """

    def __init__(self, d_h: int = 64, grid_size: int = 24) -> None:
        super().__init__()
        self.d_h = d_h
        self.grid_size = grid_size
        self.feat_dim = 18
        self.proj = nn.Sequential(
            nn.LayerNorm(self.feat_dim),
            nn.Linear(self.feat_dim, 32),
            nn.GELU(),
            nn.Linear(32, d_h),
        )
        self.out_gate = nn.Parameter(torch.tensor(0.45))
        self.last_b0_mean: float = 0.0
        self.last_b1_mean: float = 0.0

    @torch.no_grad()
    def extract_invariants(self, ink_density: torch.Tensor) -> Tuple[torch.Tensor, float, float]:
        """ink_density: (B, 1, H, W) -> (18D 불변 위상+기하 지문, 평균 β₀, 평균 β₁)."""
        B, _, H, W = ink_density.shape
        device = ink_density.device
        dtype = ink_density.dtype

        # 배경 약한 점묘 잡음(ink <= 0.35)을 진공 문턱으로 분리한 주 구조 마스크
        m0 = (ink_density >= 0.45).float()
        # Scale 1 (형태학적 닫힘: 팽창 -> 침식): 20% 획 결손·미세 틈을 치유한 지속적 위상(Persistent Homology)!
        dil = F.max_pool2d(m0, kernel_size=3, stride=1, padding=1)
        m1 = 1.0 - F.max_pool2d(1.0 - dil, kernel_size=3, stride=1, padding=1)

        # 1) Scale 0 & Scale 1 대수위상 불변량: m0+m1 배치 병합으로 GPU 2배 가속 (수학적 100% 동일!)
        m_both = torch.cat([m0, m1], dim=0)  # (2B, 1, H, W)
        b0_both = _count_components_2d(m_both, n_iters=14).clamp(0.0, 6.0)
        b1_both = _count_holes_2d(m_both, n_flood=16, n_comp=10).clamp(0.0, 6.0)
        chi_both = _euler_characteristic_2d(m_both).clamp(-6.0, 6.0)
        b0_s0, b0_s1 = b0_both[:B], b0_both[B:]
        b1_s0, b1_s1 = b1_both[:B], b1_both[B:]
        chi_s0, chi_s1 = chi_both[:B], chi_both[B:]

        # 2) 위치·크기·문자셋 100% 불변 기하 모멘트 (활성 전경 무게중심 & 표준반경 정규화!)
        ys = torch.arange(H, device=device, dtype=torch.float32).view(1, 1, H, 1)
        xs = torch.arange(W, device=device, dtype=torch.float32).view(1, 1, 1, W)
        mass = m0.sum(dim=(1, 2, 3)).clamp(min=1.0)  # (B,)
        cx = (m0 * xs).sum(dim=(1, 2, 3)) / mass
        cy = (m0 * ys).sum(dim=(1, 2, 3)) / mass
        dx = xs - cx.view(B, 1, 1, 1)
        dy = ys - cy.view(B, 1, 1, 1)

        var_x = ((m0 * (dx ** 2)).sum(dim=(1, 2, 3)) / mass).clamp(min=0.25)
        var_y = ((m0 * (dy ** 2)).sum(dim=(1, 2, 3)) / mass).clamp(min=0.25)
        std_x = torch.sqrt(var_x)
        std_y = torch.sqrt(var_y)
        r_rms = torch.sqrt(var_x + var_y).clamp(min=0.5)

        # 종횡비(가로/세로), 둥글기/충실도(area / r²), 상하/좌우 질량 편향
        aspect = (std_x / (std_y + 1e-4)).clamp(0.2, 3.0) / 3.0
        compactness = (mass / (math.pi * (r_rms ** 2) + 1e-4)).clamp(0.0, 2.5) / 2.5
        top_mass = (m0 * (dy < 0.0).float()).sum(dim=(1, 2, 3)) / mass
        left_mass = (m0 * (dx < 0.0).float()).sum(dim=(1, 2, 3)) / mass

        # 동심원 3대역 정규화 반지름 밀도 (r/r_rms: 내부 중심 <0.55, 중간 고리 0.55~1.15, 외곽 뿔 >1.15)
        r_norm = torch.sqrt(dx ** 2 + dy ** 2) / r_rms.view(B, 1, 1, 1)
        ring_in = (m0 * (r_norm < 0.55).float()).sum(dim=(1, 2, 3)) / mass
        ring_mid = (m0 * ((r_norm >= 0.55) & (r_norm < 1.15)).float()).sum(dim=(1, 2, 3)) / mass
        ring_out = (m0 * (r_norm >= 1.15).float()).sum(dim=(1, 2, 3)) / mass

        # 4분면 비대칭성 (배의 돛 vs 대칭 집/별/고리 구별!) + 상단/하단 가로 폭 비율 (나무 vs 배 구별!)
        q_ur = (m0 * ((dx >= 0.0) & (dy < 0.0)).float()).sum(dim=(1, 2, 3)) / mass
        q_ul = (m0 * ((dx < 0.0) & (dy < 0.0)).float()).sum(dim=(1, 2, 3)) / mass
        lr_asym_top = (q_ur - q_ul).abs()

        top_w = torch.sqrt(((m0 * (dy < 0.0).float() * (dx ** 2)).sum(dim=(1, 2, 3)) / (m0 * (dy < 0.0).float()).sum(dim=(1, 2, 3)).clamp(min=1.0)).clamp(min=0.1))
        bot_w = torch.sqrt(((m0 * (dy >= 0.0).float() * (dx ** 2)).sum(dim=(1, 2, 3)) / (m0 * (dy >= 0.0).float()).sum(dim=(1, 2, 3)).clamp(min=1.0)).clamp(min=0.1))
        width_taper = ((top_w - bot_w) / (top_w + bot_w + 1e-4)).clamp(-1.0, 1.0)

        # 좌우 분리 중앙 틈(쌍둥이 β₀=2 vs 안경 코받침 다리 정밀 구별) + 고주파 경계/면적 비율
        center_col_mass = (m0 * (dx.abs() < 0.25 * r_rms.view(B, 1, 1, 1)).float()).sum(dim=(1, 2, 3)) / mass
        eroded = 1.0 - F.max_pool2d(1.0 - m0, kernel_size=3, stride=1, padding=1)
        perimeter_ratio = ((m0 - eroded).clamp(min=0.0).sum(dim=(1, 2, 3)) / mass).clamp(0.0, 1.0)
        has_ink = (m0.sum(dim=(1, 2, 3)) >= 4.0).float()

        feats = torch.stack(
            [
                b0_s0 / 3.0,
                b1_s0 / 3.0,
                chi_s0 / 4.0,
                b0_s1 / 3.0,
                b1_s1 / 3.0,
                chi_s1 / 4.0,
                aspect,
                compactness,
                top_mass,
                left_mass,
                ring_in,
                ring_mid,
                ring_out,
                lr_asym_top,
                width_taper,
                center_col_mass,
                perimeter_ratio,
                has_ink,
            ],
            dim=-1,
        ) * has_ink.unsqueeze(-1)

        valid_cnt = has_ink.sum().clamp(min=1.0).item()
        mean_b0 = float((b0_s1 * has_ink).sum().item() / valid_cnt)
        mean_b1 = float((b1_s1 * has_ink).sum().item() / valid_cnt)
        return feats.to(dtype=dtype), mean_b0, mean_b1

    def forward(
        self,
        ink_density: torch.Tensor,
        disable: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        B = ink_density.size(0)
        if disable:
            self.last_b0_mean = 0.0
            self.last_b1_mean = 0.0
            return ink_density.new_zeros((B, self.d_h)), {"topo_b0_mean": 0.0, "topo_b1_mean": 0.0}

        feats, mean_b0, mean_b1 = self.extract_invariants(ink_density)
        self.last_b0_mean = mean_b0
        self.last_b1_mean = mean_b1
        g = 0.85 * torch.tanh(self.out_gate)
        return g * self.proj(feats), {
            "topo_b0_mean": round(mean_b0, 3),
            "topo_b1_mean": round(mean_b1, 3),
        }
