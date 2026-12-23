"""Helix v4.0 (Phase 4): 양방향 해상도 변환 (3면도 도트 ↔ 4D ParticleState ↔ VQ-VAE 기억 코드북).

핵심 구성 3종:
  1. DNAVisionPatchAdapter (압축 Down-projection, 층위 0 시·촉각 어댑터):
     - 3면도 10x10 2D 도트 그림 (XY, ZY, XZ)을 공유 2D Depthwise-Separable Conv로 읽고,
     - #112 정사영 역투영(3면 교차 Soft-Argmax)으로 3D 객체 입자 K=4개의 (x, y, z) 좌표와
       2D 광학흐름 -> 3D 속도(vx, vy, vz)를 미분 가능하게 복원해 ParticleState로 압축!
     - 가려진 면(예: 상면 XZ가 전부 0으로 마스킹된 D17 시험)은 에너지 신뢰도가 자동으로 0이 되어,
       나머지 두 면(XY + ZY)의 교차만으로 3D 좌표를 손실 없이 복원한다!

  2. ParticleCodebookQuantizer (Y09 VQ-VAE 기억 포맷 표준화, Phase 4.5 기억 엔진 초석):
     - 입자의 64D 연속 의미 상태를 32개 이산 코드북 원형으로 STE 양자화해
       [3D 좌표 + 5비트 코드 ID] 초경량 기억 패킷으로 표준화한다.

  3. ParticleToTriPlaneDecoder (복원·업샘플링 Up-projection):
     - 모델 머릿속의 ParticleState(초기 입자 + 물리 추론 후 미래 이동 입자)를
       #112 정사영 + Y08 미분 가능 가우시안 KDE 스플래팅 + 초경량 2D 셰이핑 Conv로
       정면(XY)·측면(ZY)·상면(XZ) 10x10 3면도 도트 그림으로 되살려낸다!
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .activation import MultiLevelFiring
from .state import ParticleState


def _fourier_3d(pos_xyz: torch.Tensor, bounds: float = 20.0, n_freqs: int = 3) -> torch.Tensor:
    u = ((pos_xyz / bounds) * 2.0 - 1.0).clamp(-1.0, 1.0)
    feats = []
    for k in range(n_freqs):
        freq = (2.0 ** k) * math.pi
        feats.append(torch.sin(freq * u))
        feats.append(torch.cos(freq * u))
    return torch.cat(feats, dim=-1)


class ParticleCodebookQuantizer(nn.Module):
    """Y09 VQ-VAE 이산 기억 코드북: 연속 입자 상태를 이산 원형(32개 = 5비트/입자)으로 양자화."""

    def __init__(self, d_h: int = 64, n_codes: int = 32, beta_commit: float = 0.25) -> None:
        super().__init__()
        self.d_h = d_h
        self.n_codes = n_codes
        self.beta_commit = beta_commit
        self.codebook = nn.Embedding(n_codes, d_h)
        nn.init.uniform_(self.codebook.weight, -1.0 / math.sqrt(d_h), 1.0 / math.sqrt(d_h))

    def forward(
        self,
        h: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
        disable_codebook: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """반환: (h_quantized, vq_loss, perplexity, code_ids)."""
        B, K, D = h.shape
        if disable_codebook:
            zero = h.sum() * 0.0
            ids = torch.zeros((B, K), device=h.device, dtype=torch.long)
            return h, zero, h.new_tensor(0.0), ids

        flat = h.reshape(-1, D)
        cb = self.codebook.weight  # (C, D)
        # ||z - e||^2 = ||z||^2 + ||e||^2 - 2 z·e
        dist2 = (
            (flat ** 2).sum(dim=-1, keepdim=True)
            + (cb ** 2).sum(dim=-1).unsqueeze(0)
            - 2.0 * torch.matmul(flat, cb.t())
        )
        ids_flat = dist2.argmin(dim=-1)
        q_flat = self.codebook(ids_flat)
        q = q_flat.view(B, K, D)
        ids = ids_flat.view(B, K)

        if valid_mask is not None:
            vm = valid_mask.unsqueeze(-1).float()
            denom = vm.sum().clamp(min=1.0) * float(D)
            loss_cb = (((q - h.detach()) ** 2) * vm).sum() / denom
            loss_cm = (((h - q.detach()) ** 2) * vm).sum() / denom
        else:
            loss_cb = F.mse_loss(q, h.detach())
            loss_cm = F.mse_loss(h, q.detach())
        vq_loss = loss_cb + self.beta_commit * loss_cm

        # 코드북 활용도(Perplexity): 높을수록 코드북 붕괴 없이 다양한 기억 원형 활용
        with torch.no_grad():
            onehot = F.one_hot(ids_flat, num_classes=self.n_codes).float()
            avg_p = onehot.mean(dim=0)
            ent = -(avg_p * torch.log(avg_p.clamp(min=1e-8))).sum()
            perplexity = torch.exp(ent)

        # Straight-Through Estimator (STE): 순전파는 이산 코드, 역전파는 연속 기울기 통과
        h_ste = h + (q - h).detach()
        return h_ste, vq_loss, perplexity, ids


class CosineEMACodebookQuantizer(nn.Module):
    """Helix v4.5.1 코사인 단위구 + 0-파라미터 QR 직교 회전 + EMA/Dead-Code 부활 VQ-VAE (붕괴 원천 차단!).

    유튜브 114편 핵심 처방 반영:
      - 양자화 직전 고정 시드 직교 행렬 Q (QR 분해, κ=1, 0 trainable params)로 회전해 이상치(Outlier) 분산!
      - 단위구 코사인 매칭 + EMA 클러스터 추적 + 죽은 코드(Dead-Code) 자동 부활로 32개 5비트 코드북 붕괴 방지!
      - 저장 비트는 여전히 정확히 5비트(code_id 0..31) — decode_code(code_id)로 즉시 원래 공간 복원!
    """

    def __init__(
        self,
        d_h: int = 64,
        n_codes: int = 32,
        beta_commit: float = 0.25,
        ema_decay: float = 0.90,
        rot_seed: int = 2026451,
    ) -> None:
        super().__init__()
        self.d_h = d_h
        self.n_codes = n_codes
        self.beta_commit = beta_commit
        self.ema_decay = ema_decay

        # 0-파라미터 고정 시드 직교 회전 행렬 Q (QR 분해 -> 조건수 κ = 1.0, 이상치 전 축 분산!)
        gen = torch.Generator().manual_seed(rot_seed)
        raw_m = torch.randn((d_h, d_h), generator=gen)
        q_mat, _ = torch.linalg.qr(raw_m)
        self.register_buffer("rot_q", q_mat)

        cb_init = F.normalize(torch.randn((n_codes, d_h), generator=gen), dim=-1, eps=1e-6)
        self.register_buffer("codebook", cb_init)
        self.register_buffer("code_norms", torch.ones(n_codes))
        self.register_buffer("ema_count", torch.ones(n_codes))
        self.register_buffer("ema_sum", cb_init.clone())
        self.register_buffer("initialized", torch.tensor(False, dtype=torch.bool))

    @torch.no_grad()
    def _init_from_batch(self, z_rot: torch.Tensor) -> None:
        """Warmup 직후 실제 인코더 벡터 분포에서 Farthest-Point(K-means++ 스타일)으로 32개 원형 초기화."""
        flat = z_rot.reshape(-1, self.d_h)
        n = flat.size(0)
        if n == 0:
            return
        norms = flat.norm(dim=-1).clamp(min=1e-4)
        unit = flat / norms.unsqueeze(-1)
        chosen = [0]
        min_d = 1.0 - torch.matmul(unit, unit[0])
        for _ in range(1, self.n_codes):
            if n > len(chosen):
                nxt = int(min_d.argmax().item())
                chosen.append(nxt)
                d_new = 1.0 - torch.matmul(unit, unit[nxt])
                min_d = torch.minimum(min_d, d_new)
            else:
                chosen.append(len(chosen) % n)
        idx = torch.tensor(chosen, device=flat.device, dtype=torch.long)
        sel_unit = unit[idx]
        sel_norm = norms[idx]
        # 중복 시 미세 섭동으로 서로 다른 방향 유지
        if n < self.n_codes:
            sel_unit = F.normalize(sel_unit + 0.02 * torch.randn_like(sel_unit), dim=-1, eps=1e-6)
        self.codebook.copy_(sel_unit)
        self.code_norms.copy_(sel_norm)
        self.ema_count.fill_(1.0)
        self.ema_sum.copy_(sel_unit)
        self.initialized.fill_(True)

    def decode_code_ids(self, code_ids: torch.Tensor) -> torch.Tensor:
        """저장된 5비트 정수 code_id(0..31)만으로 직교 역회전(Q^T)해 원래 d_h 기억 값 벡터 즉시 복원!"""
        cb = F.normalize(self.codebook, dim=-1, eps=1e-6)
        q_rot = cb[code_ids] * self.code_norms[code_ids].unsqueeze(-1)
        return torch.matmul(q_rot, self.rot_q.t().to(device=q_rot.device, dtype=q_rot.dtype))

    def forward(
        self,
        h: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
        disable_codebook: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """반환: (h_quantized, vq_loss, perplexity, code_ids)."""
        B, K, D = h.shape
        if disable_codebook:
            zero = h.sum() * 0.0
            ids = torch.zeros((B, K), device=h.device, dtype=torch.long)
            return h, zero, h.new_tensor(0.0), ids

        q_mat = self.rot_q.to(device=h.device, dtype=h.dtype)
        z_rot = torch.matmul(h, q_mat)  # 직교 회전으로 이상치 분산!
        flat = z_rot.reshape(-1, D)

        if self.training and not bool(self.initialized.item()):
            self._init_from_batch(flat.detach())

        norms = flat.norm(dim=-1, keepdim=True).clamp(min=1e-4)
        z_unit = flat / norms
        cb_unit = F.normalize(self.codebook.to(device=h.device, dtype=h.dtype), dim=-1, eps=1e-6)

        # 코사인 유사도 기반 최인접 5비트 코드 선택
        sims = torch.matmul(z_unit, cb_unit.t())  # (N, C)
        ids_flat = sims.argmax(dim=-1)

        if self.training:
            with torch.no_grad():
                onehot = F.one_hot(ids_flat, num_classes=self.n_codes).to(flat.dtype)
                counts = onehot.sum(dim=0)  # (C,)
                z_sum = torch.matmul(onehot.t(), z_unit.detach())  # (C, D)
                n_sum = torch.matmul(onehot.t(), norms.detach()).squeeze(-1)  # (C,)

                dec = self.ema_decay
                self.ema_count.mul_(dec).add_(counts * (1.0 - dec))
                self.ema_sum.mul_(dec).add_(z_sum * (1.0 - dec))

                used = counts > 0
                if bool(used.any().item()):
                    avg_norm = n_sum[used] / counts[used].clamp(min=1.0)
                    self.code_norms[used] = dec * self.code_norms[used] + (1.0 - dec) * avg_norm

                updated_cb = F.normalize(self.ema_sum, dim=-1, eps=1e-6)
                # Dead-Code 자동 부활: 거의 쓰이지 않는 코드를 현재 배치의 활성 벡터로 재활성화!
                dead = self.ema_count < 0.15
                if bool(dead.any().item()) and flat.size(0) > 0:
                    n_dead = int(dead.sum().item())
                    rand_idx = torch.randint(0, flat.size(0), (n_dead,), device=flat.device)
                    revived = F.normalize(
                        z_unit.detach()[rand_idx] + 0.03 * torch.randn((n_dead, D), device=flat.device, dtype=flat.dtype),
                        dim=-1,
                        eps=1e-6,
                    )
                    updated_cb[dead] = revived
                    self.ema_sum[dead] = revived
                    self.ema_count[dead] = 1.0
                    self.code_norms[dead] = norms.detach()[rand_idx].squeeze(-1)
                self.codebook.copy_(updated_cb)
                cb_unit = F.normalize(self.codebook.to(device=h.device, dtype=h.dtype), dim=-1, eps=1e-6)

        q_rot_flat = cb_unit[ids_flat] * self.code_norms.to(device=h.device, dtype=h.dtype)[ids_flat].unsqueeze(-1)
        q_orig = torch.matmul(q_rot_flat, q_mat.t()).view(B, K, D)
        ids = ids_flat.view(B, K)

        if valid_mask is not None:
            vm = valid_mask.unsqueeze(-1).float()
            denom = vm.sum().clamp(min=1.0) * float(D)
            vq_loss = self.beta_commit * (((h - q_orig.detach()) ** 2) * vm).sum() / denom
        else:
            vq_loss = self.beta_commit * F.mse_loss(h, q_orig.detach())

        with torch.no_grad():
            onehot_p = F.one_hot(ids_flat, num_classes=self.n_codes).float()
            avg_p = onehot_p.mean(dim=0)
            ent = -(avg_p * torch.log(avg_p.clamp(min=1e-8))).sum()
            perplexity = torch.exp(ent)

        h_ste = h + (q_orig - h).detach()
        return h_ste, vq_loss, perplexity, ids


class DNAVisionPatchAdapter(nn.Module):
    """층위 0 시·촉각 어댑터: 3면도 10x10 2D 도트 그림 -> 3면 교차 역투영 3D ParticleState 압축."""

    def __init__(
        self,
        in_channels: int = 7,
        n_objects: int = 4,
        grid_size: int = 10,
        d_h: int = 64,
        d_sig: int = 32,
        d_c: int = 16,
        d_ch: int = 16,
        bounds: float = 20.0,
        n_registers: int = 3,
        view_dropout: float = 0.20,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.n_objects = n_objects
        self.grid_size = grid_size
        self.d_h = d_h
        self.d_c = d_c
        self.bounds = bounds
        self.n_registers = max(0, n_registers)
        self.view_dropout = max(0.0, min(0.5, float(view_dropout)))

        self.register_buffer("coord_1d", torch.linspace(0.0, bounds, grid_size))

        # DNA 고정 성향의 초경량 공유 2D 패치 인코더 (3면 공통 가중치)
        c_mid = 20
        self.conv2d = nn.Sequential(
            nn.Conv2d(in_channels, c_mid, kernel_size=3, padding=1),
            nn.GELU(),
            nn.GroupNorm(4, c_mid),
            nn.Conv2d(c_mid, c_mid, kernel_size=3, padding=1),
            nn.GELU(),
        )
        # 객체별 2D 특징(3면 x 20ch = 60) + 복원 3D 좌표/속도(6) + 푸리에 3D(18) + 원시 채널 통계(9) -> d_h
        self.obj_type_emb = nn.Embedding(n_objects, d_h)
        self.feat_proj = nn.Sequential(
            nn.Linear(c_mid * 3 + 6 + 18 + 9, d_h),
            nn.GELU(),
            nn.LayerNorm(d_h),
        )
        self.fuse = nn.Sequential(nn.Linear(d_h * 2, d_h), nn.GELU(), nn.Linear(d_h, d_h))

        # 고정 Self 및 중성 작업대 레지스터 초기 상태 (텍스트·물리 어댑터와 100% 동일 규격)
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

        self.to_orient = nn.Linear(d_h, 3)
        self.to_phase = nn.Linear(d_h, d_c * 2)
        self.to_charge = nn.Linear(d_h, 1)
        self.to_mass = nn.Linear(d_h, 1)
        self.to_channel = nn.Linear(d_h, d_ch)
        self.to_emitter = nn.Linear(d_h, d_sig)
        self.to_receptor = nn.Linear(d_h, d_sig)
        self.to_drive = nn.Linear(d_h, 1)
        nn.init.constant_(self.to_drive.bias, 0.35)

    def _plane_object_soft_coords(
        self,
        occ_map: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """단일 2D 평면의 객체 점유 맵 (B, K, G, G)에서 미분 가능 좌표 (u, v), 신뢰도, 가중치 맵 추출."""
        B, K, G, _ = occ_map.shape
        # 가려진 면(전부 0) 감지: 면 내 객체 최대 에너지가 0이면 신뢰도 conf = 0!
        energy = occ_map.clamp(min=0.0).sum(dim=(2, 3))  # (B, K)
        conf = (energy / (energy + 0.15)).clamp(0.0, 1.0)  # 가림면이면 정확히 0.0!

        # 뾰족한 소프트 가중치 분포 (픽셀 점유 최대점 중심)
        w = occ_map.clamp(min=0.0) ** 2
        w_sum = w.sum(dim=(2, 3), keepdim=True).clamp(min=1e-6)
        prob = w / w_sum  # (B, K, G, G)

        c1d = self.coord_1d.to(device=occ_map.device, dtype=occ_map.dtype)  # (G,)
        # grid[row_v, col_u]: col(dim=-1)=u, row(dim=-2)=v
        u_exp = (prob.sum(dim=2) * c1d.view(1, 1, G)).sum(dim=-1)  # (B, K)
        v_exp = (prob.sum(dim=3) * c1d.view(1, 1, G)).sum(dim=-1)  # (B, K)
        return u_exp, v_exp, conf, prob

    def encode_external(
        self,
        batch: Dict[str, torch.Tensor],
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        Tuple[torch.Tensor, torch.Tensor],
    ]:
        """입력 batch['init_views']: (B, 3, 7, G, G) -> 3D 역투영 객체 입자 (K=4) 압축 인코딩."""
        views = batch["init_views"]  # (B, 3, 7, G, G)
        B, P, C, G, _ = views.shape
        device = views.device
        dtype = views.dtype
        K = self.n_objects

        # Phase 4.5 보강: 학습 중 20% 확률로 3면 중 1면(XY/ZY/XZ)을 무작위 차폐해 D17 가림면 분류 강건성 극대화!
        if self.training and self.view_dropout > 0.0 and P == 3:
            drop_sample = torch.rand((B,), device=device) < self.view_dropout
            if bool(drop_sample.any().item()):
                views = views.clone()
                drop_plane = torch.randint(0, 3, (B,), device=device)
                idx_drop = torch.nonzero(drop_sample, as_tuple=False).squeeze(-1)
                views[idx_drop, drop_plane[idx_drop]] = 0.0

        # 1) 3개 평면에서 K=4개 객체의 2D 좌표 및 신뢰도(가림면 자동 0!) 추출
        # XY(0): (x, y), ZY(1): (z, y), XZ(2): (x, z)
        x_xy, y_xy, c_xy, prob_xy = self._plane_object_soft_coords(views[:, 0, :K])
        z_zy, y_zy, c_zy, prob_zy = self._plane_object_soft_coords(views[:, 1, :K])
        x_xz, z_xz, c_xz, prob_xz = self._plane_object_soft_coords(views[:, 2, :K])

        # 2) #112 정사영 3면 교차 역투영 -> 가려진 면이 있어도 나머지 두 면으로 3D (x, y, z) 완전 복원!
        x_3d = (c_xy * x_xy + c_xz * x_xz) / (c_xy + c_xz).clamp(min=1e-5)
        y_3d = (c_xy * y_xy + c_zy * y_zy) / (c_xy + c_zy).clamp(min=1e-5)
        z_3d = (c_zy * z_zy + c_xz * z_xz) / (c_zy + c_xz).clamp(min=1e-5)
        pos_3d = torch.stack([x_3d, y_3d, z_3d], dim=-1).clamp(0.0, self.bounds)  # (B, K, 3)

        # 3) 각 평면의 2D 광학 흐름(채널 5, 6) + 성질(채널 4) 샘플링 -> 3D 속도 (vx, vy, vz) 역투영!
        def _sample_ch(plane_tensor: torch.Tensor, prob: torch.Tensor) -> torch.Tensor:
            # plane_tensor: (B, C_s, G, G), prob: (B, K, G, G) -> (B, K, C_s)
            return torch.einsum("bcgh,bkgh->bkc", plane_tensor, prob)

        raw_xy = _sample_ch(views[:, 0, 4:7], prob_xy)  # [prop, vx, vy]
        raw_zy = _sample_ch(views[:, 1, 4:7], prob_zy)  # [prop, vz, vy]
        raw_xz = _sample_ch(views[:, 2, 4:7], prob_xz)  # [prop, vx, vz]

        vx_3d = (c_xy * raw_xy[..., 1] + c_xz * raw_xz[..., 1]) / (c_xy + c_xz).clamp(min=1e-5)
        vy_3d = (c_xy * raw_xy[..., 2] + c_zy * raw_zy[..., 2]) / (c_xy + c_zy).clamp(min=1e-5)
        vz_3d = (c_zy * raw_zy[..., 1] + c_xz * raw_xz[..., 2]) / (c_zy + c_xz).clamp(min=1e-5)
        vel_3d = torch.stack([vx_3d, vy_3d, vz_3d], dim=-1) * 4.5  # (B, K, 3)

        # 4) 공유 2D Conv 특징 추출 후 객체 위치에서 샘플링
        feat_all = self.conv2d(views.reshape(B * P, C, G, G)).view(B, P, -1, G, G)  # (B, 3, 20, G, G)
        f_xy = _sample_ch(feat_all[:, 0], prob_xy) * c_xy.unsqueeze(-1)
        f_zy = _sample_ch(feat_all[:, 1], prob_zy) * c_zy.unsqueeze(-1)
        f_xz = _sample_ch(feat_all[:, 2], prob_xz) * c_xz.unsqueeze(-1)

        fourier_pos = _fourier_3d(pos_3d, bounds=self.bounds, n_freqs=3)  # (B, K, 18)
        cont = torch.cat(
            [
                f_xy,
                f_zy,
                f_xz,
                pos_3d / self.bounds,
                vel_3d / 5.0,
                fourier_pos,
                raw_xy,
                raw_zy,
                raw_xz,
            ],
            dim=-1,
        )  # (B, K, 93)

        obj_ids = torch.arange(K, device=device).unsqueeze(0).expand(B, K)
        x_obs = self.fuse(torch.cat([self.obj_type_emb(obj_ids), self.feat_proj(cont)], dim=-1))

        valid_ext = torch.ones((B, K), device=device, dtype=torch.bool)
        query_ext = torch.zeros((B, K), device=device, dtype=dtype)
        query_ext[:, 0] = 1.0  # 채널 0 = Q-블록 (질문 대상)
        time_t_ext = torch.zeros((B, K, 1), device=device, dtype=dtype)
        return x_obs, valid_ext, query_ext, time_t_ext, (pos_3d, vel_3d)

    def build_internal_state(
        self,
        h_ext: torch.Tensor,
        valid_ext: torch.Tensor,
        query_ext: torch.Tensor,
        time_t_ext: torch.Tensor,
        firing: MultiLevelFiring,
        phys_meta: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        noise_std: float = 0.0,
        disable_registers: bool = False,
    ) -> ParticleState:
        from .model import _prepend_self_and_registers

        assert phys_meta is not None
        pos_3d, vel_3d = phys_meta
        B, K, _ = h_ext.shape
        device = h_ext.device
        vm_f = valid_ext.unsqueeze(-1).float()

        pos_ext = pos_3d.clamp(0.0, self.bounds) * vm_f
        vel_ext = vel_3d * vm_f
        mass_ext = (0.3 + 2.0 * torch.sigmoid(self.to_mass(h_ext))) * vm_f

        raw_ori = self.to_orient(h_ext) + 0.5 * vel_ext + torch.tensor([0.1, 0.0, 0.0], device=device)
        orient_ext = F.normalize(raw_ori, dim=-1, eps=1e-5) * vm_f

        raw_ph = self.to_phase(h_ext).view(B, K, self.d_c, 2)
        ph_re = 1.0 + 0.2 * torch.tanh(raw_ph[..., 0])
        ph_im = 0.2 * torch.tanh(raw_ph[..., 1])
        phase_ext = torch.stack([ph_re, ph_im], dim=-1)
        phase_ext = (phase_ext / torch.sqrt((phase_ext ** 2).sum(dim=-1, keepdim=True) + 1e-6)) * vm_f.unsqueeze(-1)

        charge_ext = torch.tanh(self.to_charge(h_ext)) * vm_f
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


class ParticleToTriPlaneDecoder(nn.Module):
    """복원·업샘플링 (Up-projection): 4D ParticleState (+ VQ 코드북) -> 3면도 10x10 도트/ASCII 그림 생성."""

    def __init__(
        self,
        d_h: int = 64,
        n_objects: int = 4,
        grid_size: int = 10,
        bounds: float = 20.0,
        n_codes: int = 32,
        sigma_init: float = 0.65,
    ) -> None:
        super().__init__()
        self.d_h = d_h
        self.n_objects = n_objects
        self.grid_size = grid_size
        self.bounds = bounds

        self.quantizer = ParticleCodebookQuantizer(d_h=d_h, n_codes=n_codes)
        self.log_sigma = nn.Parameter(torch.tensor(math.log(sigma_init)))
        self.register_buffer("grid_coords", torch.arange(grid_size, dtype=torch.float32))

        # 물리 추론 완료 후 각 입자의 미래 3D 좌표 변위 Δpos 예측기 ([입자 상태, 전역 판단 valence, 현재 좌표] -> 3D 변위)
        self.future_delta_head = nn.Sequential(
            nn.Linear(d_h * 2 + 3, d_h),
            nn.GELU(),
            nn.Linear(d_h, 3),
        )
        # 초경량 2D 셰이핑 잔차 (스플래팅된 순수 기하 도트를 선명하게 보정; Zero-Init로 기하 우선 보존!)
        self.refine_conv = nn.Sequential(
            nn.Conv2d(n_objects, 12, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(12, n_objects, kernel_size=3, padding=1),
        )
        self.refine_gate = nn.Parameter(torch.zeros(1))

    def _render_positions_to_triplane(
        self,
        pos_3d: torch.Tensor,
        amp: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """입자 3D 좌표 (B, K, 3) -> #112 정사영 + Y08 가우시안 KDE 3면도 도트 격자 (B, 3, K, G, G)."""
        B, K, _ = pos_3d.shape
        G = self.grid_size
        sigma = torch.exp(self.log_sigma).clamp(0.4, 1.5)
        g = self.grid_coords.to(device=pos_3d.device, dtype=pos_3d.dtype)  # (G,)
        scale = float(G - 1) / max(1e-4, float(self.bounds))

        gx = (pos_3d[..., 0] * scale).clamp(0.0, float(G - 1))  # (B, K)
        gy = (pos_3d[..., 1] * scale).clamp(0.0, float(G - 1))
        gz = (pos_3d[..., 2] * scale).clamp(0.0, float(G - 1))

        def _k1d(c: torch.Tensor) -> torch.Tensor:
            d = (c.unsqueeze(-1) - g.view(1, 1, G)) / sigma
            return torch.exp(-0.5 * d * d)  # (B, K, G) peak = 1.0

        kx, ky, kz = _k1d(gx), _k1d(gy), _k1d(gz)
        # grid[row_v, col_u]: XY=(row=y, col=x), ZY=(row=y, col=z), XZ=(row=z, col=x)
        xy = torch.einsum("bky,bkx->bkyx", ky, kx)
        zy = torch.einsum("bky,bkz->bkyz", ky, kz)
        xz = torch.einsum("bkz,bkx->bkzx", kz, kx)

        raw = torch.stack([xy, zy, xz], dim=1)  # (B, 3, K, G, G)
        if amp is not None:
            raw = raw * amp.view(B, 1, K, 1, 1)

        gate = 0.25 * torch.tanh(self.refine_gate)
        ref = self.refine_conv(raw.reshape(B * 3, K, G, G)).view(B, 3, K, G, G)
        return (raw + gate * ref).clamp(0.0, 1.0)

    def forward(
        self,
        init_pos: torch.Tensor,
        final_state: ParticleState,
        valence: torch.Tensor,
        disable_codebook: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """초기 좌표 자기복원 + VQ-VAE 양자화 + 미래 이동 3면도 도트 생성을 한 번에 수행한다."""
        off = final_state.ext_offset
        K = self.n_objects
        h_ext = final_state.h[:, off : off + K]            # (B, K, d_h)
        valid_ext = final_state.valid_mask[:, off : off + K]

        # 1) Y09 VQ-VAE 기억 코드북 양자화 (Phase 4.5 기억 포맷 표준화)
        h_q, vq_loss, perplexity, code_ids = self.quantizer(
            h_ext, valid_mask=valid_ext, disable_codebook=disable_codebook
        )

        # 2) 현재(초기) 3면도 자가 복원 (가려진 면 XZ도 3D 좌표에서 자동 복원!)
        recon_init = self._render_positions_to_triplane(init_pos[:, :K])

        # 3) 미래 3D 좌표 예측: 양자화 기억 h_q + 전역 판단 valence -> 각 물체의 미래 이동 변위 Δpos
        val_exp = valence.unsqueeze(1).expand_as(h_q)
        delta_xyz = torch.tanh(
            self.future_delta_head(torch.cat([h_q, val_exp, init_pos[:, :K] / self.bounds], dim=-1))
        ) * self.bounds
        pred_future_pos_all = (init_pos[:, :K] + delta_xyz).clamp(0.0, self.bounds)  # (B, K, 3)

        # 4) 미래 3면도 도트 그림 업샘플링 생성!
        pred_future = self._render_positions_to_triplane(pred_future_pos_all)

        return {
            "recon_init_views": recon_init,          # (B, 3, 4, 10, 10)
            "pred_future_views": pred_future,        # (B, 3, 4, 10, 10)
            "pred_future_pos_all": pred_future_pos_all,  # (B, 4, 3)
            "pred_pos": pred_future_pos_all[:, 0],   # (B, 3) Q-블록 최종 3D 좌표
            "vq_loss": vq_loss,
            "codebook_perplexity": perplexity,
            "code_ids": code_ids,
        }
