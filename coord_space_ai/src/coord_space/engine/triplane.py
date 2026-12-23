"""Helix v3.2 (Phase 3-B): CT 3면도 정사영·커널 격자 플러그인 & 악보/차트 시퀀스 규칙 플러그인.

핵심 원리 번역 (데브조생 게임 기법 × 수리물리 유튜브 시너지):
  1. TriPlaneCTPlugin (#112 3D->도트 정사영·픽셀 스냅 + Y08 가우시안 KDE + Y06 발산/회전 + #101 2D 파동 + #140 플로우 필드):
     - 단일 20x20x20 3D 입자 상태를 원근 왜곡 없이 정면(XY)·측면(ZY)·상면(XZ) 3개의 8x8 도트/바둑판 격자로
       100% 미분 가능한 분리 가우시안 커널(KDE) 정사영 투영.
     - 각 평면의 2D 속도장에서 파라미터 0개의 순수 미적분 물리량(발산 div=결합 중심, 회전 curl=순환 고리,
       라플라시안 Δ=2D 파동 곡률)을 즉시 산출해 경량 공유 2D Depthwise-Separable Conv(바둑/격자 패턴)에 통과.
     - 3개 평면에서 추출한 2D 플로우 필드(#140)를 다시 입자 3D 좌표로 쌍선형 역투영(Back-Projection)하여
       Zero-Init 안전 게이트를 거쳐 자연스러운 3D 복원력으로 환류!

  2. SequenceRulePlugin (악보 화음·긴장/해소 + 주가 차트 다중 스케일·임계 돌파 + Y32 rFFT + #132 상대 간격 + #85 불응기):
     - #132 팩토리오 상대 간격: 인접 시점 변화량(Δh, Δpos, Δintensity)으로 긴장/해소 변곡점 포착.
     - 주가 차트 다중 타임프레임: 단기(window 2) vs 장기(window 5) 이동 평균 괴리 및 임계 돌파 검출.
     - Y32 rFFT: 발화·위상·변화율 시퀀스의 저/중/고주파 파워 스펙트럼 추출.
     - #85 7-Bag/PRD 불응기: 직전 국소 창 내 유사 입자 과밀 반복 정도를 계측해 억제 특징 생성.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .state import ParticleState


@dataclass
class TriPlaneOutput:
    """CT 3면도 2D 규칙 플러그인 출력 묶음."""

    z_xy: torch.Tensor              # (B, d_h) 정면도(XY) 2D 격자·바둑·벡터장 패턴
    z_zy: torch.Tensor              # (B, d_h) 측면도(ZY) 2D 격자·바둑·벡터장 패턴
    z_xz: torch.Tensor              # (B, d_h) 상면도(XZ) 2D 격자·바둑·벡터장 패턴
    flow_force_3d: torch.Tensor     # (B, N, 3) 3면도 플로우 필드 역투영 3D 보정 힘 (Zero-Init 게이트 적용)
    div_curl_stats: torch.Tensor    # (B, 6) 3면 평균 |div|, |curl| 진단 통계


class _DepthwiseSep2D(nn.Module):
    """초경량 2D 바둑·격자 국소 패턴 인식 블록 (3x3 Depthwise + 1x1 Pointwise)."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.dw = nn.Conv2d(in_ch, in_ch, kernel_size=3, padding=1, groups=in_ch, bias=False)
        self.pw = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=True)
        self.norm = nn.GroupNorm(num_groups=min(4, out_ch), num_channels=out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(self.norm(self.pw(self.dw(x))))


class TriPlaneCTPlugin(nn.Module):
    """#112 정사영·픽셀 스냅 + Y08 KDE + Y06 발산/회전 + #140 플로우 필드 역투영 초경량 CT 3면도 플러그인 (~3.8k)."""

    def __init__(
        self,
        d_h: int = 64,
        grid_size: int = 8,
        hidden_ch: int = 16,
        sigma_init: float = 0.85,
    ) -> None:
        super().__init__()
        self.d_h = d_h
        self.grid_size = grid_size
        self.hidden_ch = hidden_ch

        # 학습 가능한 KDE 커널 폭 (픽셀 스냅 선명도 조절)
        self.log_sigma = nn.Parameter(torch.tensor(math.log(sigma_init)))
        self.register_buffer("grid_coords", torch.arange(grid_size, dtype=torch.float32))

        # 입력 채널 9 = [density, charge, phase_vs_self, query, vel_u, vel_v, div, curl, laplacian]
        # 초경량 1층 Depthwise-Separable 2D Conv (v3.2.1 다이어트: 3D 물리 성능 유지 + 텍스트 과체중 해소)
        self.conv1 = _DepthwiseSep2D(9, hidden_ch)

        # 3개 평면의 시점 고유 임베딩 (XY, ZY, XZ 구분)
        self.plane_emb = nn.Parameter(torch.randn(3, d_h) * (1.0 / math.sqrt(d_h)))

        # 평면 특징 요약: [global_avg(C), global_max(C), query_sampled(C)] = 3*C -> d_h
        self.plane_proj = nn.Sequential(
            nn.Linear(hidden_ch * 3, d_h),
            nn.LayerNorm(d_h),
        )

        # #140 2D 플로우 필드 헤드 (각 평면에서 (du, dv) 방향장 추출 후 3D 역투영)
        self.flow_head = nn.Conv2d(hidden_ch, 2, kernel_size=1)
        # Zero-Init 역투영 게이트: 초반 물리 궤적 오염 원천 차단, 3D 물리 등 유익할 때만 서서히 개방!
        self.flow_gate = nn.Parameter(torch.zeros(1))

    def _splat_and_process_plane(
        self,
        u_coord: torch.Tensor,
        v_coord: torch.Tensor,
        base_feats: torch.Tensor,
        vel_u: torch.Tensor,
        vel_v: torch.Tensor,
        ext_f: torch.Tensor,
        qm: torch.Tensor,
        q_sum: torch.Tensor,
        plane_idx: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """단일 정사영 평면(XY/ZY/XZ)에 KDE 스플래팅 -> div/curl/파동 -> 2D Conv -> 2D 플로우 역투영."""
        B, N = u_coord.shape
        G = self.grid_size
        sigma = torch.exp(self.log_sigma).clamp(0.45, 2.0)
        g = self.grid_coords.to(device=u_coord.device, dtype=u_coord.dtype)  # (G,)

        # #112 픽셀 스냅 + Y08 미분 가능 가우시안 KDE 커널
        du = (u_coord.unsqueeze(-1) - g.view(1, 1, G)) / sigma  # (B, N, G)
        dv = (v_coord.unsqueeze(-1) - g.view(1, 1, G)) / sigma  # (B, N, G)
        ku = torch.exp(-0.5 * du * du)
        kv = torch.exp(-0.5 * dv * dv)
        # 각 입자의 커널 총합을 1로 정규화해 격자 경계 에너지 손실 방지
        ku = ku / ku.sum(dim=-1, keepdim=True).clamp(min=1e-5)
        kv = kv / kv.sum(dim=-1, keepdim=True).clamp(min=1e-5)

        feats6 = torch.cat([base_feats, vel_u, vel_v], dim=-1) * ext_f  # (B, N, 6)
        # (B, N, G) x (B, N, G) x (B, N, 6) -> (B, 6, G, G)
        grid6 = torch.einsum("bnx,bny,bnc->bcxy", ku, kv, feats6)
        ext_cnt = ext_f.sum(dim=1).clamp(min=1.0).view(B, 1, 1, 1)
        grid6 = grid6 / (ext_cnt * 0.25 + 1.0)

        # Y06 벡터장 미적분: 2D 발산(div = du/dx + dv/dy) & 2D 회전(curl = dv/dx - du/dy)
        vu_map = grid6[:, 4:5]  # (B, 1, G, G)
        vv_map = grid6[:, 5:6]
        du_dx = F.pad(vu_map[:, :, 1:, :] - vu_map[:, :, :-1, :], (0, 0, 0, 1))
        dv_dy = F.pad(vv_map[:, :, :, 1:] - vv_map[:, :, :, :-1], (0, 1, 0, 0))
        dv_dx = F.pad(vv_map[:, :, 1:, :] - vv_map[:, :, :-1, :], (0, 0, 0, 1))
        du_dy = F.pad(vu_map[:, :, :, 1:] - vu_map[:, :, :, :-1], (0, 1, 0, 0))
        div_map = du_dx + dv_dy
        curl_map = dv_dx - du_dy

        # #101 2D 높이장 파동 곡률(이산 라플라시안 Δ density)
        dens = grid6[:, 0:1]
        dens_avg = F.avg_pool2d(dens, kernel_size=3, stride=1, padding=1)
        lap_map = 4.0 * (dens_avg - dens)

        grid9 = torch.cat([grid6, div_map, curl_map, lap_map], dim=1)  # (B, 9, G, G)
        feat_map = self.conv1(grid9)  # (B, C, G, G)

        # 평면 전역 요약 (평균 + 최대 + 질문 입자 위치 샘플링)
        g_avg = feat_map.mean(dim=(2, 3))  # (B, C)
        g_max = feat_map.amax(dim=(2, 3))  # (B, C)
        # 질문 입자 위치의 커널 가중 샘플링
        q_ku = (qm * ku).sum(dim=1) / q_sum  # (B, G)
        q_kv = (qm * kv).sum(dim=1) / q_sum  # (B, G)
        g_q = torch.einsum("bcxy,bx,by->bc", feat_map, q_ku, q_kv)  # (B, C)

        z_plane = self.plane_proj(torch.cat([g_avg, g_max, g_q], dim=-1)) + self.plane_emb[plane_idx].unsqueeze(0)

        # #140 플로우 필드 역투영: 2D (du, dv) 장을 각 입자 위치로 샘플링해 되돌림
        flow2d = torch.tanh(self.flow_head(feat_map))  # (B, 2, G, G)
        f_uv = torch.einsum("bcxy,bnx,bny->bnc", flow2d, ku, kv) * ext_f  # (B, N, 2)

        div_mean = div_map.abs().mean(dim=(1, 2, 3))  # (B,)
        curl_mean = curl_map.abs().mean(dim=(1, 2, 3))  # (B,)
        return z_plane, f_uv[..., 0], f_uv[..., 1], div_mean, curl_mean

    def forward(self, state: ParticleState, disable_triplane: bool = False) -> TriPlaneOutput:
        B, N, _ = state.pos.shape
        device = state.pos.device
        dtype = state.h.dtype

        if disable_triplane:
            z0 = torch.zeros((B, self.d_h), device=device, dtype=dtype)
            return TriPlaneOutput(
                z_xy=z0,
                z_zy=z0,
                z_xz=z0,
                flow_force_3d=torch.zeros_like(state.pos),
                div_curl_stats=torch.zeros((B, 6), device=device, dtype=dtype),
            )

        ext_f = state.external_mask().unsqueeze(-1).float()  # (B, N, 1)
        qm = state.query_mask.unsqueeze(-1)  # (B, N, 1)
        q_sum = qm.sum(dim=1).clamp(min=1e-4)  # (B, 1)

        # [0, bounds] -> [0, G-1] 정사영 정규화 좌표
        scale = float(self.grid_size - 1) / max(1e-4, float(state.bounds))
        px = (state.pos[..., 0] * scale).clamp(0.0, float(self.grid_size - 1))
        py = (state.pos[..., 1] * scale).clamp(0.0, float(self.grid_size - 1))
        pz = (state.pos[..., 2] * scale).clamp(0.0, float(self.grid_size - 1))

        vx = (state.vel[..., 0:1] * 0.25).clamp(-2.0, 2.0)
        vy = (state.vel[..., 1:2] * 0.25).clamp(-2.0, 2.0)
        vz = (state.vel[..., 2:3] * 0.25).clamp(-2.0, 2.0)

        p_vs_self = state.phase_coherence_vs_self()
        base4 = torch.cat([state.intensity, state.charge, p_vs_self, qm], dim=-1)  # (B, N, 4)

        # 3면 정사영 실행: 정면(XY), 측면(ZY), 상면(XZ)
        z_xy, fx_xy, fy_xy, d_xy, c_xy = self._splat_and_process_plane(
            px, py, base4, vx, vy, ext_f, qm, q_sum, plane_idx=0
        )
        z_zy, fz_zy, fy_zy, d_zy, c_zy = self._splat_and_process_plane(
            pz, py, base4, vz, vy, ext_f, qm, q_sum, plane_idx=1
        )
        z_xz, fx_xz, fz_xz, d_xz, c_xz = self._splat_and_process_plane(
            px, pz, base4, vx, vz, ext_f, qm, q_sum, plane_idx=2
        )

        # 3면 교차 역투영 3D 플로우 힘 (Zero-Init 게이트, Self=0 고정)
        raw_fx = 0.5 * (fx_xy + fx_xz)
        raw_fy = 0.5 * (fy_xy + fy_zy)
        raw_fz = 0.5 * (fz_zy + fz_xz)
        gate = 0.6 * torch.tanh(self.flow_gate)
        flow_force_3d = gate * torch.stack([raw_fx, raw_fy, raw_fz], dim=-1) * ext_f

        div_curl = torch.stack([d_xy, c_xy, d_zy, c_zy, d_xz, c_xz], dim=-1)  # (B, 6)
        return TriPlaneOutput(
            z_xy=z_xy,
            z_zy=z_zy,
            z_xz=z_xz,
            flow_force_3d=flow_force_3d,
            div_curl_stats=div_curl,
        )


class SequenceRulePlugin(nn.Module):
    """초경량 악보(긴장/해소·리듬) + 주가 차트(다중 스케일·돌파) + Y32 rFFT + #132 상대 간격 + #85 불응기 (~3.6k)."""

    def __init__(self, d_h: int = 64) -> None:
        super().__init__()
        self.d_h = d_h
        d_sub = max(12, d_h // 4)  # 16D 저랭크 투영으로 v3.2 대비 파라미터 75% 다이어트!

        # 시간축 1차 차분(상대 간격 #132) 요약 및 다중 스케일 추세 투영
        self.delta_proj = nn.Linear(d_h, d_sub)
        self.trend_proj = nn.Linear(d_h, d_sub)

        # 저랭크 시퀀스 통합: [delta(16), trend(16), scalar(22)] = 54 -> 24 -> 64
        in_dim = d_sub * 2 + 22
        mid = max(24, d_h // 3)
        self.seq_fuse = nn.Sequential(
            nn.Linear(in_dim, mid),
            nn.GELU(),
            nn.Linear(mid, d_h),
            nn.LayerNorm(d_h),
        )
        # #85 7-Bag/PRD 불응기 강도 (반복 과밀 입자의 발화 에너지 억제 조절용 스칼라)
        self.refractory_gain = nn.Parameter(torch.zeros(1))

    def forward(
        self,
        state: ParticleState,
        disable_seq_rule: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """반환: (z_seq (B, d_h), refractory_penalty (B, N, 1))."""
        B, N_tot, _ = state.h.shape
        device = state.h.device
        dtype = state.h.dtype

        if disable_seq_rule or N_tot <= state.ext_offset + 1:
            return (
                torch.zeros((B, self.d_h), device=device, dtype=dtype),
                torch.zeros((B, N_tot, 1), device=device, dtype=dtype),
            )

        off = state.ext_offset
        h_ext = state.h[:, off:]                 # (B, L, d_h)
        pos_ext = state.pos[:, off:]             # (B, L, 3)
        int_ext = state.intensity[:, off:]       # (B, L, 1)
        ph_ext = state.phase_coherence_vs_self()[:, off:]  # (B, L, 1)
        vm_ext = state.valid_mask[:, off:]       # (B, L)
        vm_f = vm_ext.unsqueeze(-1).float()      # (B, L, 1)
        L = h_ext.size(1)

        if L < 2:
            return (
                torch.zeros((B, self.d_h), device=device, dtype=dtype),
                torch.zeros((B, N_tot, 1), device=device, dtype=dtype),
            )

        # 1) #132 팩토리오 상대 간격(1차 차분) & 악보 긴장/해소 변곡점
        pair_v = (vm_ext[:, 1:] & vm_ext[:, :-1]).unsqueeze(-1).float()  # (B, L-1, 1)
        pair_cnt = pair_v.sum(dim=1).clamp(min=1.0)                      # (B, 1)
        dh = (h_ext[:, 1:] - h_ext[:, :-1]) * pair_v                     # (B, L-1, d_h)
        dh_norm = torch.sqrt((dh ** 2).sum(dim=-1, keepdim=True) + 1e-6) / math.sqrt(self.d_h)
        dpos = torch.sqrt(((pos_ext[:, 1:] - pos_ext[:, :-1]) ** 2).sum(dim=-1, keepdim=True) + 1e-6) / state.bounds
        dph = (ph_ext[:, 1:] - ph_ext[:, :-1]) * pair_v
        dint = (int_ext[:, 1:] - int_ext[:, :-1]) * pair_v

        # 긴장(최대 변화) vs 해소(끝부분 안정)
        tension_mean = (dh_norm * pair_v).sum(dim=1) / pair_cnt
        tension_peak = (dh_norm * pair_v).amax(dim=1)
        pos_gap_mean = (dpos * pair_v).sum(dim=1) / pair_cnt
        phase_flip_cnt = ((dph.abs() > 0.4).float() * pair_v).sum(dim=1) / pair_cnt
        int_rise = (F.relu(dint) * pair_v).sum(dim=1) / pair_cnt
        int_fall = (F.relu(-dint) * pair_v).sum(dim=1) / pair_cnt

        # 가중 변화 벡터 요약
        delta_w = (dh_norm * pair_v) / (dh_norm * pair_v).sum(dim=1, keepdim=True).clamp(min=1e-4)
        delta_vec = self.delta_proj((delta_w * dh).sum(dim=1))  # (B, d_h//2)

        # 2) 주가 차트 다중 타임프레임 (단기 k=2 vs 장기 k=5 이동평균 괴리 & 임계 돌파)
        h_t = (h_ext * vm_f).transpose(1, 2)  # (B, d_h, L)
        short_ma = F.avg_pool1d(F.pad(h_t, (1, 0), mode="replicate"), kernel_size=2, stride=1).transpose(1, 2)
        long_k = min(5, L)
        long_ma = F.avg_pool1d(F.pad(h_t, (long_k - 1, 0), mode="replicate"), kernel_size=long_k, stride=1).transpose(1, 2)
        macd = (short_ma - long_ma) * vm_f
        macd_norm = torch.sqrt((macd ** 2).sum(dim=-1, keepdim=True) + 1e-6) / math.sqrt(self.d_h)
        cnt_f = vm_f.sum(dim=1).clamp(min=1.0)
        breakout_mean = (macd_norm * vm_f).sum(dim=1) / cnt_f
        breakout_peak = (macd_norm * vm_f).amax(dim=1)

        # 질문 위치의 추세/돌파 벡터
        qm_ext = state.query_mask[:, off:].unsqueeze(-1)
        q_sum = qm_ext.sum(dim=1).clamp(min=1e-4)
        trend_q = self.trend_proj((qm_ext * macd).sum(dim=1) / q_sum)  # (B, d_h//2)

        # 3) Y32 rFFT 주파수 스펙트럼 (저/중/고주파 3대역 파워: 발화 세기 & 위상 2채널 -> 6D)
        sig_int = (int_ext.squeeze(-1) * vm_ext.float()).float()  # (B, L)
        sig_ph = (ph_ext.squeeze(-1) * vm_ext.float()).float()
        spec_int = torch.fft.rfft(sig_int, dim=-1).abs() / float(max(1, L))
        spec_ph = torch.fft.rfft(sig_ph, dim=-1).abs() / float(max(1, L))
        F_bins = spec_int.size(-1)
        b1 = max(1, F_bins // 3)
        b2 = max(b1 + 1, (2 * F_bins) // 3) if F_bins >= 3 else F_bins

        def _band3(spec: torch.Tensor) -> torch.Tensor:
            low = spec[:, :b1].mean(dim=-1, keepdim=True)
            mid = spec[:, b1:b2].mean(dim=-1, keepdim=True) if b2 > b1 else low
            high = spec[:, b2:].mean(dim=-1, keepdim=True) if F_bins > b2 else mid
            return torch.cat([low, mid, high], dim=-1)

        fft_6 = torch.cat([_band3(spec_int), _band3(spec_ph)], dim=-1).to(dtype)  # (B, 6)

        # 4) #85 7-Bag/PRD 반복 밀도 & 불응기(Refractory) 계측
        h_n = F.normalize(h_ext, dim=-1, eps=1e-5) * vm_f
        sim_mat = torch.bmm(h_n, h_n.transpose(1, 2))  # (B, L, L)
        # 직전 과거(j < i, 거리 1~4 이내)와 자기 유사도가 지나치게 높은 반복 과밀 탐지
        idx = torch.arange(L, device=device)
        dist_ij = idx.unsqueeze(1) - idx.unsqueeze(0)  # i - j
        recent_mask = ((dist_ij >= 1) & (dist_ij <= 4)).unsqueeze(0).float()
        recent_sim = F.relu(sim_mat - 0.65) * recent_mask * vm_ext.unsqueeze(1).float() * vm_ext.unsqueeze(2).float()
        rep_score_ext = recent_sim.sum(dim=-1, keepdim=True) / 3.0  # (B, L, 1)
        rep_mean = (rep_score_ext * vm_f).sum(dim=1) / cnt_f
        rep_peak = (rep_score_ext * vm_f).amax(dim=1)

        # 불응기 페널티 텐서 (Zero-Init gain -> 반복이 해로울 때만 자동 억제)
        ref_gain = 0.25 * F.relu(torch.tanh(self.refractory_gain))
        ref_ext = ref_gain * rep_score_ext.clamp(0.0, 1.5)
        refractory_penalty = torch.cat(
            [torch.zeros((B, off, 1), device=device, dtype=dtype), ref_ext],
            dim=1,
        )

        # 전반부 vs 후반부 에너지·위상 변화 (악보 기승전결 6D)
        half = max(1, L // 2)
        first_int = (int_ext[:, :half] * vm_f[:, :half]).sum(dim=1) / vm_f[:, :half].sum(dim=1).clamp(min=1.0)
        second_int = (int_ext[:, half:] * vm_f[:, half:]).sum(dim=1) / vm_f[:, half:].sum(dim=1).clamp(min=1.0)
        first_ph = (ph_ext[:, :half] * vm_f[:, :half]).sum(dim=1) / vm_f[:, :half].sum(dim=1).clamp(min=1.0)
        second_ph = (ph_ext[:, half:] * vm_f[:, half:]).sum(dim=1) / vm_f[:, half:].sum(dim=1).clamp(min=1.0)
        # 시작-끝 위상 드리프트 & 에너지 기울기
        arc_feats = torch.cat(
            [
                first_int,
                second_int,
                second_int - first_int,
                first_ph,
                second_ph,
                second_ph - first_ph,
            ],
            dim=-1,
        )  # (B, 6)

        scalar_22 = torch.cat(
            [
                tension_mean,
                tension_peak,
                pos_gap_mean,
                phase_flip_cnt,
                int_rise,
                int_fall,
                breakout_mean,
                breakout_peak,
                arc_feats,
                fft_6,
                rep_mean,
                rep_peak,
            ],
            dim=-1,
        )  # (B, 22)

        z_seq = self.seq_fuse(torch.cat([delta_vec, trend_q, scalar_22], dim=-1))
        return z_seq, refractory_penalty
