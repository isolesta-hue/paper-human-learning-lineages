"""단일 발화 모듈(연속 / 25단계 다치 STE / 이진) + GPU 비동기 발화 항상성(Homeostasis) 정규화.

v2.0 개선:
  - compute_homeostasis_loss 내부의 .item() CUDA 동기화 장벽을 완전 제거하고
    순수 GPU 텐서 연산으로 교체하여 학습 파이프라인 정체를 없앴다.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiLevelFiring(nn.Module):
    """continuous / multilevel_25 / binary 3종 모드를 지원하는 다중 의미 발화 모듈."""

    VALID_MODES = ("continuous", "multilevel_25", "binary")

    def __init__(
        self,
        mode: str = "multilevel_25",
        num_levels: int = 25,
        level_dim: int = 16,
        silence_threshold: float = 0.02,
    ) -> None:
        super().__init__()
        if mode not in self.VALID_MODES:
            raise ValueError(f"mode는 {self.VALID_MODES} 중 하나여야 합니다: {mode}")
        self.mode = mode
        self.num_levels = num_levels
        self.max_level = max(1, num_levels - 1)
        self.level_dim = level_dim
        self.silence_threshold = silence_threshold

        centers = torch.linspace(0.04, 1.0, level_dim)
        self.centers = nn.Parameter(centers)
        self.log_sigma = nn.Parameter(torch.full((level_dim,), -2.2))

    def level_embedding(self, intensity: torch.Tensor, active_gate: torch.Tensor) -> torch.Tensor:
        """주어진 발화 세기 및 활성 게이트에 대응하는 다중 의미 RBF 기저를 계산한다."""
        sigma = torch.exp(self.log_sigma).clamp(0.03, 0.5)
        diff = intensity - self.centers.view(1, 1, -1)
        return torch.exp(-0.5 * (diff / sigma.view(1, 1, -1)) ** 2) * active_gate

    def forward(
        self,
        raw_drive: torch.Tensor,
        valid_mask: torch.Tensor,
        noise_std: float = 0.0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """raw_drive: (B, N, 1) -> (intensity, active_gate, level_emb)."""
        if noise_std > 0.0:
            raw_drive = raw_drive + torch.randn_like(raw_drive) * noise_std

        prob = torch.sigmoid(raw_drive)

        if self.mode == "multilevel_25":
            scaled = prob * self.max_level
            quant = torch.round(scaled) / self.max_level
            intensity = prob + (quant - prob).detach()
            hard_active = (quant > 0.0).float()
            soft_active = torch.sigmoid((prob - (0.5 / self.max_level)) * 30.0)
            active_gate = soft_active + (hard_active - soft_active).detach()
        elif self.mode == "binary":
            hard = (prob >= 0.5).float()
            intensity = prob + (hard - prob).detach()
            active_gate = intensity
        else:
            shifted = torch.relu(prob - self.silence_threshold) / (1.0 - self.silence_threshold)
            intensity = shifted.clamp(0.0, 1.0)
            hard_active = (intensity > 1e-4).float()
            soft_active = torch.sigmoid((prob - self.silence_threshold) * 25.0)
            active_gate = soft_active + (hard_active - soft_active).detach()

        vm = valid_mask.unsqueeze(-1).float()
        intensity = intensity * vm
        active_gate = active_gate * vm

        level_emb = self.level_embedding(intensity, active_gate)
        return intensity, active_gate, level_emb


def compute_homeostasis_loss(
    intensity: torch.Tensor,
    valid_mask: torch.Tensor,
    self_mask: Optional[torch.Tensor] = None,
    target_mean: float = 0.45,
    target_std: float = 0.18,
) -> torch.Tensor:
    """순수 GPU 텐서 연산(.item() 없음)으로 외부 입자 발화 항상성을 유지한다."""
    ext_mask = (valid_mask & (~self_mask)) if self_mask is not None else valid_mask
    ext_f = ext_mask.unsqueeze(-1).float()
    cnt = ext_f.sum().clamp(min=1.0)
    has_ext = (ext_f.sum() > 0.0).float()

    mean_v = (intensity * ext_f).sum() / cnt
    var_v = (((intensity - mean_v) ** 2) * ext_f).sum() / cnt
    std_v = torch.sqrt(var_v + 1e-6)
    mean_pen = (mean_v - target_mean) ** 2
    std_pen = F.relu(target_std - std_v) ** 2
    return (mean_pen + std_pen) * has_ext
