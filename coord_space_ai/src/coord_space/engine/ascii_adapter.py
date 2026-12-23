"""Helix v6.1-AsciiLadder (Phase 5-B): 공백 진공 절삭 24×24 아스키 감각 어댑터 & 4D 점 -> 아스키 복원기 (어텐션 0%!).

핵심 구성 (N×N Softmax 0줄!):
  1. AsciiStrokeAdapter (층위 0 시·촉각 아스키 감각 경계):
     - 입력: (ascii_char_ids: [B, 24, 24], ascii_ink_feats: [B, 5, 24, 24]) — Transformer 기준선과 100% 동일 입력!
     - 공백 진공 절삭 (#94/#100/2-47): 24×24 격자의 ~75~85%를 차지하는 빈 공백(' ')과 약한 점묘 잡음은
       연산 0으로 소거하고, 실제 잉크 획이 응집된 상위 K=16개 활성 획 패치만 3D 물리 입자로 추출!
     - 생물학적 중심화·정규화 투영: 추출된 K=16개 획 입자를 활성 전경 무게중심 & 반지름 기준으로
       20×20×20 좌표계 중앙(Self [10,10,10] 주변 [3..17])에 실제 상대 배치 + 실제 획 방향(orient)을 부여!
       -> 크기·위치 이동·100% 미학습 아스키 문자셋에서도 동일한 3D 분자/결정 구조로 파동장·분자법칙에 진입!
  2. ParticleToAsciiDecoder (양방향 업샘플링: 4D 압축 점 [3D 좌표 + 5비트 VQ] -> 24×24 정준 아스키 아트!):
     - 단일 4D 압축 점(그림에서 압축했든 한국어 단어에서 떠올렸든!)으로부터 24×24 정준 아스키 점유 확률 맵 복원·생성!
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..tasks.ascii_ladder import NUM_ASCII_CHARS
from .activation import MultiLevelFiring
from .state import ParticleState


def _fourier_encode_3d_local(pos_xyz: torch.Tensor, bounds: float = 20.0, n_freqs: int = 3) -> torch.Tensor:
    u = ((pos_xyz / bounds) * 2.0 - 1.0).clamp(-1.0, 1.0)
    feats = []
    for k in range(n_freqs):
        freq = (2.0 ** k) * math.pi
        feats.append(torch.sin(freq * u))
        feats.append(torch.cos(freq * u))
    return torch.cat(feats, dim=-1)


def _apply_rope_phase_local(base_phase: torch.Tensor, time_t: torch.Tensor, base: float = 100.0) -> torch.Tensor:
    d_c = base_phase.size(2)
    idx = torch.arange(0, d_c, device=base_phase.device, dtype=base_phase.dtype)
    freqs = torch.exp(-math.log(base) * idx / float(max(1, d_c)))
    ang = time_t.to(base_phase.dtype) * freqs.view(1, 1, d_c)
    cos_a = torch.cos(ang)
    sin_a = torch.sin(ang)
    re = base_phase[..., 0]
    im = base_phase[..., 1]
    return torch.stack([re * cos_a - im * sin_a, re * sin_a + im * cos_a], dim=-1)


class AsciiStrokeAdapter(nn.Module):
    """24×24 아스키 아트 -> 공백 진공 절삭(#94/#100/2-47) -> K=16 3D 획 입자 어댑터 (Softmax 0%!)."""

    def __init__(
        self,
        num_chars: int = NUM_ASCII_CHARS,
        n_particles: int = 16,
        d_h: int = 64,
        d_sig: int = 32,
        d_c: int = 16,
        d_ch: int = 16,
        bounds: float = 20.0,
        n_registers: int = 3,
    ) -> None:
        super().__init__()
        self.num_chars = num_chars
        self.n_particles = n_particles
        self.d_h = d_h
        self.d_c = d_c
        self.bounds = bounds
        self.n_registers = max(0, n_registers)

        # 약한 문자 보조 임베딩 (학습 중 50% 드롭아웃 -> 미학습 문자셋 OOD 과적합 원천 차단!)
        self.char_emb = nn.Embedding(num_chars, 8, padding_idx=0)
        # 초경량 2D 획 컨볼루션 (5D 시각 글리프 잉크/방향 + 8D 보조 문자 = 13D -> 32D -> 4x4 패치 풀링)
        self.conv_stem = nn.Sequential(
            nn.Conv2d(13, 32, kernel_size=3, padding=1, groups=1),
            nn.GELU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1, groups=4),
            nn.GELU(),
        )
        # 패치 특징(32D) + 정규화 3D 푸리에 고조파(18D) + 국소 잉크·방향 요약(6D) = 56D -> d_h
        self.patch_proj = nn.Sequential(
            nn.LayerNorm(56),
            nn.Linear(56, d_h),
            nn.GELU(),
            nn.Linear(d_h, d_h),
        )

        # 고정 Self & 중성 레지스터 초기 상태
        self.self_h_init = nn.Parameter(torch.randn(d_h) * (1.0 / math.sqrt(d_h)))
        self.self_channel_init = nn.Parameter(torch.randn(d_ch) * (1.0 / math.sqrt(d_ch)))
        self.self_emitter_init = nn.Parameter(torch.randn(d_sig) * (1.0 / math.sqrt(d_sig)))
        self.self_receptor_init = nn.Parameter(torch.randn(d_sig) * (1.0 / math.sqrt(d_sig)))

        if self.n_registers > 0:
            self.reg_h_init: Optional[nn.Parameter] = nn.Parameter(
                torch.randn(self.n_registers, d_h) * (1.0 / math.sqrt(d_h))
            )
            self.reg_channel_init: Optional[nn.Parameter] = nn.Parameter(
                torch.randn(self.n_registers, d_ch) * (1.0 / math.sqrt(d_ch))
            )
            self.reg_emitter_init: Optional[nn.Parameter] = nn.Parameter(
                torch.randn(self.n_registers, d_sig) * (1.0 / math.sqrt(d_sig))
            )
            self.reg_receptor_init: Optional[nn.Parameter] = nn.Parameter(
                torch.randn(self.n_registers, d_sig) * (1.0 / math.sqrt(d_sig))
            )
        else:
            self.reg_h_init = None
            self.reg_channel_init = None
            self.reg_emitter_init = None
            self.reg_receptor_init = None

        self.to_phase = nn.Linear(d_h, d_c * 2)
        self.to_charge = nn.Linear(d_h, 1)
        self.to_mass = nn.Linear(d_h, 1)
        self.to_channel = nn.Linear(d_h, d_ch)
        self.to_emitter = nn.Linear(d_h, d_sig)
        self.to_receptor = nn.Linear(d_h, d_sig)
        self.to_drive = nn.Linear(d_h, 1)
        nn.init.constant_(self.to_drive.bias, 0.35)

        self.last_pruned_ratio: float = 0.0

    def encode_external(
        self,
        ascii_char_ids: torch.Tensor,   # (B, 24, 24) long
        ascii_ink_feats: torch.Tensor,  # (B, 5, 24, 24) float
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """24×24 아스키 격자 -> 공백 진공 절삭 -> K=16 활성 획 입자 외부 표현 + (정규화 3D 좌표, 획 방향)."""
        B, _, H, W = ascii_ink_feats.shape
        device = ascii_ink_feats.device
        dtype = ascii_ink_feats.dtype

        # 1) 문자 보조 임베딩(학습 시 50% 랜덤 드롭아웃 -> 미학습 기호 일반화 촉진!) + 시각 글리프 채널 결합
        c_emb = self.char_emb(ascii_char_ids.clamp(0, self.num_chars - 1)).permute(0, 3, 1, 2)  # (B, 8, 24, 24)
        if self.training:
            drop_mask = (torch.rand((B, 1, 1, 1), device=device) > 0.5).to(dtype)
            c_emb = c_emb * drop_mask * 0.35
        else:
            c_emb = c_emb * 0.35
        x_in = torch.cat([ascii_ink_feats, c_emb], dim=1)  # (B, 13, 24, 24)
        feat_map = self.conv_stem(x_in)  # (B, 32, 24, 24)

        # 2) 6×6 패치 그리드 (각 4×4 셀 = 36 후보 패치) + 잉크 가중 중심 좌표 계산
        #    전경 주 잉크(ink >= 0.45) 기준 중심화 -> 위치 이동 & 크기 변화 & 점묘 잡음에 강인!
        ink = ascii_ink_feats[:, 0:1]  # (B, 1, 24, 24)
        strong_ink = (ink >= 0.45).to(dtype) * ink
        ys = torch.arange(H, device=device, dtype=dtype).view(1, 1, H, 1)
        xs = torch.arange(W, device=device, dtype=dtype).view(1, 1, 1, W)

        tot_mass = strong_ink.sum(dim=(2, 3), keepdim=True).clamp(min=1e-4)  # (B, 1, 1, 1)
        cx_obj = (strong_ink * xs).sum(dim=(2, 3), keepdim=True) / tot_mass
        cy_obj = (strong_ink * ys).sum(dim=(2, 3), keepdim=True) / tot_mass
        rad_obj = torch.sqrt(
            ((strong_ink * ((xs - cx_obj) ** 2 + (ys - cy_obj) ** 2)).sum(dim=(2, 3), keepdim=True) / tot_mass).clamp(min=1.5)
        )  # (B, 1, 1, 1)

        # 6×6 패치별 잉크 에너지, 특징 평균, 실제 획 방향, 중심 좌표
        patch_ink = F.avg_pool2d(ink, kernel_size=4, stride=4)  # (B, 1, 6, 6)
        patch_strong = F.avg_pool2d(strong_ink, kernel_size=4, stride=4)  # (B, 1, 6, 6)
        patch_feat = F.avg_pool2d(feat_map, kernel_size=4, stride=4)  # (B, 32, 6, 6)
        patch_stroke = F.avg_pool2d(ascii_ink_feats, kernel_size=4, stride=4)  # (B, 5, 6, 6)

        py_grid = (torch.arange(6, device=device, dtype=dtype) * 4.0 + 1.5).view(1, 1, 6, 1).expand(B, 1, 6, 6)
        px_grid = (torch.arange(6, device=device, dtype=dtype) * 4.0 + 1.5).view(1, 1, 1, 6).expand(B, 1, 6, 6)
        # 전경 무게중심 & 반지름으로 정규화된 20×20×20 공간 좌표 ([2.5..17.5])
        nx_grid = (10.0 + 3.6 * ((px_grid - cx_obj) / rad_obj)).clamp(2.0, self.bounds - 2.0)
        ny_grid = (10.0 + 3.6 * ((py_grid - cy_obj) / rad_obj)).clamp(2.0, self.bounds - 2.0)
        nz_grid = (8.0 + 5.0 * patch_ink).clamp(2.0, self.bounds - 2.0)

        # 36개 후보 패치 평탄화 후 공백 진공 절삭 (#94/#100/2-47): 상위 K=16개 활성 획 패치만 선별!
        P = 36
        K = min(self.n_particles, P)
        # 잡음 점묘(patch_strong == 0)보다 주 구조 잉크 패치가 우선 선별되도록 가중 점수화
        score = (patch_strong * 2.0 + patch_ink * 0.5).view(B, P)
        top_scores, top_idx = torch.topk(score, k=K, dim=-1)  # (B, K)

        # 유효 마스크: 진공 문턱 이하(완전 공백 패치)는 연산 0(False)!
        valid_ext = top_scores > 0.025  # (B, K) bool
        # 완전히 빈 그림(Word-only 샘플)에서도 최소 1개 슬롯 0-나눗셈 방지 (단, 외부 has_ascii로 마스킹됨)
        with torch.no_grad():
            n_empty_cells = (ink <= 0.05).float().mean().item()
            self.last_pruned_ratio = float(n_empty_cells)

        def _gather_k(t_36: torch.Tensor) -> torch.Tensor:
            # t_36: (B, C, 6, 6) -> (B, K, C)
            C = t_36.size(1)
            flat = t_36.view(B, C, P).transpose(1, 2)  # (B, P, C)
            idx_e = top_idx.unsqueeze(-1).expand(B, K, C)
            return torch.gather(flat, dim=1, index=idx_e)

        pf_k = _gather_k(patch_feat)        # (B, K, 32)
        ps_k = _gather_k(patch_stroke)      # (B, K, 5) [ink, horiz, vert, d+, d-]
        px_k = _gather_k(nx_grid)           # (B, K, 1)
        py_k = _gather_k(ny_grid)           # (B, K, 1)
        pz_k = _gather_k(nz_grid)           # (B, K, 1)
        pos_ext = torch.cat([px_k, py_k, pz_k], dim=-1)  # (B, K, 3)

        # 실제 획 방향 벡터 orient_ext: MolecularPhaseLaw 결정 질서도(Q_i)가 직선/곡선 획 정렬을 직접 감지!
        ox = ps_k[..., 1] - ps_k[..., 2] + 0.15
        oy = ps_k[..., 3] - ps_k[..., 4]
        oz = ps_k[..., 0] - 0.3
        orient_ext = F.normalize(torch.stack([ox, oy, oz], dim=-1), dim=-1, eps=1e-5)

        # 3D 푸리에 고조파(18D) + 패치 특징(32D) + 획 잉크·방향(5D) + 중심거리(1D) = 56D -> d_h
        fourier_k = _fourier_encode_3d_local(pos_ext, bounds=self.bounds, n_freqs=3)  # (B, K, 18)
        r_center = torch.sqrt(((pos_ext[..., :2] - 10.0) ** 2).sum(dim=-1, keepdim=True) + 1e-4) / 10.0
        vm_f = valid_ext.unsqueeze(-1).float()
        x_obs = self.patch_proj(torch.cat([pf_k, fourier_k, ps_k, r_center], dim=-1)) * vm_f

        time_t_ext = torch.linspace(1.0, self.bounds - 1.0, K, device=device, dtype=dtype).view(1, K, 1).expand(B, K, 1) * vm_f
        query_ext = vm_f.squeeze(-1) / vm_f.sum(dim=1).clamp(min=1.0)
        return x_obs, valid_ext, query_ext, time_t_ext, (pos_ext * vm_f, orient_ext * vm_f)

    def build_internal_state(
        self,
        h_ext: torch.Tensor,
        valid_ext: torch.Tensor,
        query_ext: torch.Tensor,
        time_t_ext: torch.Tensor,
        firing: MultiLevelFiring,
        phys_meta: Tuple[torch.Tensor, torch.Tensor],
        noise_std: float = 0.0,
        disable_registers: bool = False,
    ) -> ParticleState:
        from .model import _prepend_self_and_registers

        B, K, _ = h_ext.shape
        vm_f = valid_ext.unsqueeze(-1).float()
        pos_ext, orient_ext = phys_meta
        vel_ext = torch.zeros_like(pos_ext)

        raw_ph = self.to_phase(h_ext).view(B, K, self.d_c, 2)
        ph_re = 1.0 + 0.2 * torch.tanh(raw_ph[..., 0])
        ph_im = 0.2 * torch.tanh(raw_ph[..., 1])
        base_phase = torch.stack([ph_re, ph_im], dim=-1)
        base_phase = base_phase / torch.sqrt((base_phase ** 2).sum(dim=-1, keepdim=True) + 1e-6)
        phase_ext = _apply_rope_phase_local(base_phase, time_t_ext) * vm_f.unsqueeze(-1)

        charge_ext = torch.tanh(self.to_charge(h_ext)) * vm_f
        mass_ext = (0.4 + 1.6 * torch.sigmoid(self.to_mass(h_ext))) * vm_f
        channel_ext = F.normalize(self.to_channel(h_ext), dim=-1, eps=1e-5) * vm_f
        emitter_ext = self.to_emitter(h_ext) * vm_f
        receptor_ext = self.to_receptor(h_ext) * vm_f
        intensity_ext, active_gate_ext, _ = firing(self.to_drive(h_ext), valid_ext, noise_std=noise_std)

        return _prepend_self_and_registers(
            pos_ext=pos_ext,
            vel_ext=vel_ext,
            time_t_ext=time_t_ext,
            orient_ext=orient_ext,
            intensity_ext=intensity_ext,
            active_gate_ext=active_gate_ext,
            phase_ext=phase_ext,
            charge_ext=charge_ext,
            mass_ext=mass_ext,
            channel_ext=channel_ext,
            emitter_ext=emitter_ext,
            receptor_ext=receptor_ext,
            h_ext=h_ext * vm_f,
            valid_ext=valid_ext,
            query_ext=query_ext,
            self_h_init=self.self_h_init,
            self_channel_init=self.self_channel_init,
            self_emitter_init=self.self_emitter_init,
            self_receptor_init=self.self_receptor_init,
            reg_h_init=self.reg_h_init,
            reg_channel_init=self.reg_channel_init,
            reg_emitter_init=self.reg_emitter_init,
            reg_receptor_init=self.reg_receptor_init,
            firing=firing,
            bounds=self.bounds,
            disable_registers=disable_registers,
        )


class ParticleToAsciiDecoder(nn.Module):
    """2계단 양방향 복원·생성기: 단일 4D 압축 점([3D 좌표 + 5비트 VQ 코드]) -> 24×24 정준 아스키 점유 맵!"""

    def __init__(self, d_h: int = 64, grid_size: int = 24) -> None:
        super().__init__()
        self.d_h = d_h
        self.grid_size = grid_size
        # 4D 점(d_h + 3D pos) -> 3×3 저해상도 뼈대 -> 6×6 -> 12×12 -> 24×24 고해상도 아스키 업샘플링!
        self.seed_proj = nn.Sequential(
            nn.LayerNorm(d_h + 3),
            nn.Linear(d_h + 3, 28 * 3 * 3),
            nn.GELU(),
        )
        self.up1 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),  # 6x6
            nn.Conv2d(28, 24, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.up2 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),  # 12x12
            nn.Conv2d(24, 16, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.up3 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),  # 24x24
            nn.Conv2d(16, 12, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(12, 1, kernel_size=3, padding=1),
        )

    def forward(self, h_4d: torch.Tensor, pos_3d: torch.Tensor) -> torch.Tensor:
        """h_4d: (B, d_h), pos_3d: (B, 3) -> prob_grid: (B, 24, 24) ∈ (0, 1)."""
        B = h_4d.size(0)
        p_norm = (pos_3d / 20.0) * 2.0 - 1.0
        x = self.seed_proj(torch.cat([h_4d, p_norm], dim=-1)).view(B, 28, 3, 3)
        x = self.up1(x)
        x = self.up2(x)
        logits = self.up3(x).squeeze(1)  # (B, 24, 24)
        return torch.sigmoid(logits)
