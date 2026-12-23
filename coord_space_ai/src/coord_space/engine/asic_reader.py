"""Helix v3.0 4요소(점·배치·배열·경로) 임시 ASIC 지문 판독기 및 호이겐스 0-초기화 전역 작업공간.

1) ASICPatternReader (기판 1: 4D 시공간 입자물리 전용 4요소 지문 판독·연상 기억):
   - ① 점 (Point)     : Self/Query 상태 + 동/역위상 스핀 분리 + 25단계 발화 히스토그램 + 4대 물리 규칙별 분리 패턴(64D)
   - ② 배치 (Placement): Self([10,10,10]) 기준 8-팔분면 3D 배열 지문(32D) + 불변 기하 통계(14D)
   - ③ 배열 (Arrangement): 인과 시간축(t) 전/후 분포 + 입자 방향성(orient) 정렬 + 3축 공간 분산(12D)
   - ④ 경로 (Path Topo): 결합 행렬 B에서 단일(B)·분기/교차 허브(B^2)·삼각 고리(diag(B^3)) 위상 지문(12D) + 1/2-hop 전파
   - 현대 홉필드(Modern Hopfield) 패턴 기억 은행(32 슬롯)과 공명 매칭.

2) GlobalWorkspace (호이겐스 진자 동기화 D174 + Zero-Init 잔차 게이트):
   - v2.2.1 CPU 분석에서 발견한 초기 잡음 덮어쓰기 문제를 근본 해결:
     * 1차 확신도(conf_p1, conf_e1)를 detach해 기울기 단축로 차단
     * sync_gate_phys / sync_gate_emb를 0.0으로 초기화 -> 유익한 공명이 형성될 때만 스스로 열림!
     * 호이겐스 공명 일치도(agree)와 상대 기판 점화 게이트(ign)의 곱으로 안전하게 방송
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .state import ParticleState


class ASICPatternReader(nn.Module):
    """4D 시공간 임시 ASIC의 4요소(점·배치·배열·경로) + 규칙별 분리 패턴을 지문처럼 판독한다."""

    def __init__(
        self,
        d_h: int = 64,
        level_dim: int = 16,
        law_view_dim: int = 64,
        n_prototypes: int = 32,
    ) -> None:
        super().__init__()
        self.d_h = d_h
        self.law_view_dim = law_view_dim
        self.n_prototypes = n_prototypes

        # 입력 특징:
        # [① 점: self_h(d_h), reg_h(d_h), query_h(d_h), pos_spin_h(d_h), neg_spin_h(d_h), level_hist(16), law_views_q(64)
        #  ② 배치: geom_stats(7), phys_fp_q(7), octant_3d_shape(32), q_fourier_3d(12)
        #  ③ 배열: arrangement_desc(12)
        #  ④ 경로: hop1_q(d_h), hop2_q(d_h), path_topo(12)]
        in_dim = d_h * 7 + level_dim + law_view_dim + 7 + 7 + 32 + 12 + 12 + 12
        hidden = max(80, d_h + 16)
        self.asic_proj = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
            nn.Linear(hidden, d_h),
        )

        # 현대 홉필드 패턴 기억 은행 (32개 4요소 ASIC 원형 프로토타입)
        self.proto_keys = nn.Parameter(torch.randn(n_prototypes, d_h) * (1.0 / math.sqrt(d_h)))
        self.proto_vals = nn.Parameter(torch.randn(n_prototypes, d_h) * (1.0 / math.sqrt(d_h)))
        self.hopfield_beta = nn.Parameter(torch.tensor(2.0))
        self.proto_gate = nn.Parameter(torch.tensor(0.35))
        self.out_norm = nn.LayerNorm(d_h)

    def _octant_constellation_3d(self, state: ParticleState, p_vs_self: torch.Tensor) -> torch.Tensor:
        """② 배치: 고정 Self([10,10,10]) 기준 8개 3D 공간 팔분면의 입체 배치 지문 (B, 32)."""
        ext_f = state.external_mask().unsqueeze(-1).float()
        ext_cnt = ext_f.sum(dim=1, keepdim=True).clamp(min=1.0)

        center = state.bounds * 0.5
        d_xyz = (state.pos - center) / (state.bounds * 0.125)
        px = torch.sigmoid(d_xyz[..., 0:1])
        nx = 1.0 - px
        py = torch.sigmoid(d_xyz[..., 1:2])
        ny = 1.0 - py
        pz = torch.sigmoid(d_xyz[..., 2:3])
        nz = 1.0 - pz

        oct_w = torch.cat(
            [
                px * py * pz,
                px * py * nz,
                px * ny * pz,
                px * ny * nz,
                nx * py * pz,
                nx * py * nz,
                nx * ny * pz,
                nx * ny * nz,
            ],
            dim=-1,
        ) * ext_f

        obs4 = torch.cat(
            [state.intensity, state.charge, p_vs_self, state.time_t / state.bounds],
            dim=-1,
        ) * ext_f

        oct_desc = torch.bmm(oct_w.transpose(1, 2), obs4) / ext_cnt
        return oct_desc.reshape(state.h.size(0), 32)

    def _arrangement_descriptor(
        self,
        state: ParticleState,
        qm: torch.Tensor,
        q_sum: torch.Tensor,
        p_vs_self: torch.Tensor,
    ) -> torch.Tensor:
        """③ 배열(순서·방향·공간 분포): 시간축 전/후 배열 + 입자 방향 정렬 + 3축 공간 분산 (B, 12)."""
        ext_f = state.external_mask().unsqueeze(-1).float()
        ext_cnt = ext_f.sum(dim=1).clamp(min=1.0)

        query_t = (qm * state.time_t).sum(dim=1, keepdim=True) / q_sum.unsqueeze(1)  # (B, 1, 1)
        query_ori = F.normalize((qm * state.orient).sum(dim=1, keepdim=True) / q_sum.unsqueeze(1), dim=-1, eps=1e-5)

        dt = (state.time_t - query_t) / (state.bounds * 0.15)
        w_before = torch.sigmoid(-dt) * ext_f
        w_after = torch.sigmoid(dt) * ext_f
        wb_sum = w_before.sum(dim=1).clamp(min=1e-4)
        wa_sum = w_after.sum(dim=1).clamp(min=1e-4)

        bef_int = (w_before * state.intensity).sum(dim=1) / wb_sum
        aft_int = (w_after * state.intensity).sum(dim=1) / wa_sum
        bef_ph = (w_before * p_vs_self).sum(dim=1) / wb_sum
        aft_ph = (w_after * p_vs_self).sum(dim=1) / wa_sum
        bef_chg = (w_before * state.charge).sum(dim=1) / wb_sum
        aft_chg = (w_after * state.charge).sum(dim=1) / wa_sum

        ori_vs_q = (state.orient * query_ori).sum(dim=-1, keepdim=True)
        ori_align_q = (ext_f * ori_vs_q).sum(dim=1) / ext_cnt
        ori_align_self = (ext_f * state.orient[..., 0:1]).sum(dim=1) / ext_cnt

        mean_pos = (ext_f * state.pos).sum(dim=1, keepdim=True) / ext_cnt.unsqueeze(1)
        var_xyz = (ext_f * ((state.pos - mean_pos) ** 2)).sum(dim=1) / ext_cnt
        spread_xyz = torch.sqrt(var_xyz + 1e-4) / state.bounds  # (B, 3)
        q_t_norm = query_t.squeeze(1) / state.bounds  # (B, 1)

        return torch.cat(
            [
                bef_int,
                aft_int,
                bef_ph,
                aft_ph,
                bef_chg,
                aft_chg,
                ori_align_q,
                ori_align_self,
                spread_xyz,
                q_t_norm,
            ],
            dim=-1,
        )  # (B, 12)

    def _path_topology_fingerprint(
        self,
        state: ParticleState,
        qm: torch.Tensor,
        q_sum: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """④ 경로(단일·분기·교차 허브·다중 경로·삼각 고리) 위상 지문 (B, 12) + 1/2-hop 전파."""
        B_mat = state.bonds  # (B, N, N), 대칭 희소 결합 행렬
        B_sz, N, _ = B_mat.shape
        device = B_mat.device
        ext_f = state.external_mask().float()  # (B, N)
        ext_cnt = ext_f.sum(dim=1, keepdim=True).clamp(min=1.0)  # (B, 1)
        q_vec = qm.squeeze(-1)  # (B, N)

        # 1) 1-hop & 2-hop 분자 회로 전파
        deg = B_mat.sum(dim=-1)  # (B, N)
        b_row = B_mat / (deg.unsqueeze(-1) + 1e-4)
        h_hop1 = torch.bmm(b_row, state.h)
        h_hop2 = torch.bmm(b_row, h_hop1)
        hop1_q = (qm * h_hop1).sum(dim=1) / q_sum
        hop2_q = (qm * h_hop2).sum(dim=1) / q_sum

        # 2) 단일 경로(B) 통계
        single_q = (q_vec * deg).sum(dim=1, keepdim=True) / q_sum
        single_mean = (ext_f * deg).sum(dim=1, keepdim=True) / ext_cnt

        # 3) 분기(Fork) & 교차 허브(Hub) 통계
        fork_soft = torch.sigmoid(6.0 * (deg - 0.45)) * ext_f
        fork_rate = fork_soft.sum(dim=1, keepdim=True) / ext_cnt

        # 질문 노드의 분기 엔트로피 (단일 경로 0 vs 다중 분기 > 0)
        b_ent = -(b_row * torch.log(b_row.clamp(min=1e-6))).sum(dim=-1) / math.log(max(2, N))
        fork_ent_q = (q_vec * b_ent).sum(dim=1, keepdim=True) / q_sum

        hub_deg, hub_idx = (deg * ext_f).max(dim=1, keepdim=True)  # (B, 1)
        hub_mask = F.one_hot(hub_idx.squeeze(-1), num_classes=N).float()  # (B, N)
        q_to_hub = (torch.bmm(q_vec.unsqueeze(1), B_mat).squeeze(1) * hub_mask).sum(dim=1, keepdim=True) / q_sum

        # 4) 다중 경로(B^2 비대각) & 삼각 고리(diag(B^3) = sum_k B2_ik * B_ki, O(N^2)!)
        B2 = torch.bmm(B_mat, B_mat)
        eye = torch.eye(N, device=device, dtype=B_mat.dtype).unsqueeze(0)
        B2_off = B2 * (1.0 - eye)
        multi_node = B2_off.sum(dim=-1)
        multi_q = (q_vec * multi_node).sum(dim=1, keepdim=True) / q_sum
        multi_global = (ext_f * multi_node).sum(dim=1, keepdim=True) / ext_cnt

        tri_diag = (B2 * B_mat).sum(dim=-1)  # diag(B^3): 닫힌 3-노드 삼각 고리 세기!
        loop_q = (q_vec * tri_diag).sum(dim=1, keepdim=True) / q_sum
        loop_global = (ext_f * tri_diag).sum(dim=1, keepdim=True) / ext_cnt

        # 5) Self(0번) 관측자와의 1-hop 직접 경로 / 2-hop 우회 다리
        self_reach_1 = (q_vec * B_mat[:, 0, :]).sum(dim=1, keepdim=True) / q_sum
        self_reach_2 = (q_vec * B2[:, 0, :]).sum(dim=1, keepdim=True) / q_sum

        path_topo = torch.cat(
            [
                single_q,
                single_mean,
                fork_rate,
                fork_ent_q,
                hub_deg,
                q_to_hub,
                multi_q,
                multi_global,
                loop_q,
                loop_global,
                self_reach_1,
                self_reach_2,
            ],
            dim=-1,
        )  # (B, 12)
        return hop1_q, hop2_q, path_topo

    def forward(
        self,
        state: ParticleState,
        phys_fp: torch.Tensor,
        disc_norm_ext: torch.Tensor,
        law_views: Optional[torch.Tensor] = None,
        disable_path_topo: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        ext_f = state.external_mask().unsqueeze(-1).float()
        ext_cnt = ext_f.sum(dim=1).clamp(min=1.0)
        w_global = state.intensity * ext_f
        w_global_sum = w_global.sum(dim=1).clamp(min=1e-4)

        self_h = state.h[:, 0]
        self_pos = state.pos[:, 0]

        # 중성 작업대 레지스터 입자(ViT Registers 번역) 요약 읽기
        reg_m = state.register_mask().unsqueeze(-1).float()  # (B, N, 1)
        reg_cnt = reg_m.sum(dim=1)
        reg_h = torch.where(
            reg_cnt > 0.5,
            (reg_m * state.h).sum(dim=1) / reg_cnt.clamp(min=1.0),
            torch.zeros_like(self_h),
        )

        qm = state.query_mask.unsqueeze(-1)
        q_sum = qm.sum(dim=1).clamp(min=1e-4)
        query_h = (qm * state.h).sum(dim=1) / q_sum
        query_pos = (qm * state.pos).sum(dim=1) / q_sum

        # ④ 경로 위상 지문 + 1/2-hop 전파 (NH 166 부품 제거 탐침 시 0으로 차단 가능)
        hop1_q, hop2_q, path_topo = self._path_topology_fingerprint(state, qm, q_sum)
        if disable_path_topo:
            hop1_q = torch.zeros_like(hop1_q)
            hop2_q = torch.zeros_like(hop2_q)
            path_topo = torch.zeros_like(path_topo)

        # ① 점: 스핀 분리 + 25단계 발화 + 4대 물리 규칙별 분리 패턴
        p_vs_self = state.phase_coherence_vs_self()
        w_pos = F.relu(p_vs_self) * state.intensity * ext_f
        w_neg = F.relu(-p_vs_self) * state.intensity * ext_f
        pos_spin_h = (w_pos * state.h).sum(dim=1) / w_pos.sum(dim=1).clamp(min=1e-4)
        neg_spin_h = (w_neg * state.h).sum(dim=1) / w_neg.sum(dim=1).clamp(min=1e-4)
        level_hist = (ext_f * state.level_emb).sum(dim=1) / ext_cnt

        if law_views is not None:
            law_views_q = (qm * law_views).sum(dim=1) / q_sum
        else:
            law_views_q = state.h.new_zeros((state.h.size(0), self.law_view_dim))

        # ② 배치: 불변 기하 + 과정 지문 + 8-팔분면 3D 배치 지문
        rel = state.pos - query_pos.unsqueeze(1)
        q_dist = torch.sqrt((rel ** 2).sum(dim=-1, keepdim=True) + 1e-4)
        mean_dist = ((q_dist * ext_f).sum(dim=1) / ext_cnt) / state.bounds
        mean_bond = state.bonds.sum(dim=(1, 2), keepdim=False).unsqueeze(-1) / (ext_cnt ** 2)
        fire_rate = (state.active_mask_f() * ext_f).sum(dim=1) / ext_cnt
        com = (w_global * state.pos).sum(dim=1) / w_global_sum
        com_dist = torch.sqrt(((com - query_pos) ** 2).sum(dim=-1, keepdim=True) + 1e-4) / state.bounds
        self_q_dist = torch.sqrt(((query_pos - self_pos) ** 2).sum(dim=-1, keepdim=True) + 1e-4) / state.bounds
        query_phase_align = (qm * p_vs_self).sum(dim=1) / q_sum
        mean_phase_align = (ext_f * p_vs_self).sum(dim=1) / ext_cnt

        geom_stats = torch.cat(
            [mean_dist, mean_bond, fire_rate, com_dist, self_q_dist, query_phase_align, mean_phase_align],
            dim=-1,
        )
        phys_fp_q = (qm * phys_fp).sum(dim=1) / q_sum
        fp_phys = torch.cat([geom_stats, phys_fp_q], dim=-1)  # (B, 14)

        octant_shape = self._octant_constellation_3d(state, p_vs_self)  # (B, 32)

        # 고주파 3D 좌표 푸리에 고조파 (Spectral Bias 극복: 2개 주파수 대역 x 3축 x sin/cos = 12D)
        q_rel_norm = ((query_pos - self_pos) / (state.bounds * 0.5)).clamp(-1.0, 1.0)  # (B, 3) in [-1, 1]
        q_fourier = torch.cat(
            [
                torch.sin(math.pi * q_rel_norm),
                torch.cos(math.pi * q_rel_norm),
                torch.sin(2.0 * math.pi * q_rel_norm),
                torch.cos(2.0 * math.pi * q_rel_norm),
            ],
            dim=-1,
        )  # (B, 12)

        # ③ 배열: 시간축 전/후 배열 + 방향성 정렬 + 공간 분산
        arrangement_desc = self._arrangement_descriptor(state, qm, q_sum, p_vs_self)  # (B, 12)

        raw_asic = torch.cat(
            [
                self_h,
                reg_h,
                query_h,
                hop1_q,
                hop2_q,
                pos_spin_h,
                neg_spin_h,
                level_hist,
                law_views_q,
                fp_phys,
                octant_shape,
                q_fourier,
                arrangement_desc,
                path_topo,
            ],
            dim=-1,
        )
        q_asic = self.asic_proj(raw_asic)

        # 현대 홉필드 패턴 기억 공명
        q_norm = F.normalize(q_asic, dim=-1, eps=1e-5)
        k_norm = F.normalize(self.proto_keys, dim=-1, eps=1e-5)
        beta = F.softplus(self.hopfield_beta).clamp(1.0, 12.0)
        res_w = torch.softmax(beta * torch.matmul(q_norm, k_norm.t()), dim=-1)
        recalled = torch.matmul(res_w, self.proto_vals)
        res_peak = res_w.max(dim=-1, keepdim=True).values

        z_phys = self.out_norm(q_asic + torch.tanh(self.proto_gate) * recalled)

        # 외부 입력 토큰 영역(Self + Registers 이후)의 관측 잔차 평균
        ext_in_f = ext_f[:, state.ext_offset :]
        ext_in_cnt = ext_in_f.sum(dim=1).clamp(min=1.0)
        mean_disc = (ext_in_f * disc_norm_ext).sum(dim=1) / ext_in_cnt
        consistency = 1.0 / (1.0 + mean_disc)
        v_phys = torch.cat([fire_rate, res_peak, mean_phase_align.abs(), consistency], dim=-1)
        return z_phys, fp_phys, v_phys, query_pos


class GlobalWorkspace(nn.Module):
    """호이겐스 진자 동기화(D174) + Zero-Init 잔차 게이트 기반 전역 작업공간 공용 게시판.

    - 초기 sync_gate_phys / sync_gate_emb = 0.0 -> 학습 초반 미숙한 방송이 상대 기판을 절대 오염시키지 않음!
    - 1차 확신도(cp, ce)는 .detach()로 순수 계측값만 사용해 기울기 단축로(Shortcut) 차단.
    """

    def __init__(self, d_h: int = 64) -> None:
        super().__init__()
        self.ignition_tau = nn.Parameter(torch.tensor(0.35))
        self.ignition_sharpness = nn.Parameter(torch.tensor(6.0))
        # Zero-Init 잔차 게이트 (초기 0.0 -> 유익할 때만 서서히 개방!)
        self.sync_gate_phys = nn.Parameter(torch.zeros(1))
        self.sync_gate_emb = nn.Parameter(torch.zeros(1))

        mid = max(24, d_h // 2)
        self.ws_write = nn.Sequential(
            nn.Linear(d_h * 3 + 2, mid),
            nn.GELU(),
            nn.LayerNorm(mid),
            nn.Linear(mid, d_h),
        )
        self.bc_phys = nn.Linear(d_h, d_h)
        self.bc_emb = nn.Linear(d_h, d_h)

    def forward(
        self,
        z_phys_1: Optional[torch.Tensor],
        z_emb_1: Optional[torch.Tensor],
        conf_phys_1: Optional[torch.Tensor] = None,
        conf_emb_1: Optional[torch.Tensor] = None,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], torch.Tensor]:
        sharp = self.ignition_sharpness.clamp(2.0, 12.0)
        tau = self.ignition_tau.clamp(0.1, 0.85)
        g_phys = 0.5 * torch.tanh(self.sync_gate_phys)
        g_emb = 0.5 * torch.tanh(self.sync_gate_emb)

        if z_phys_1 is not None and z_emb_1 is None:
            cp = (
                conf_phys_1.detach()
                if conf_phys_1 is not None
                else z_phys_1.new_full((z_phys_1.size(0), 1), 0.5)
            )
            ign_p = torch.sigmoid(sharp * (cp - tau))
            ws = self.ws_write(torch.cat([z_phys_1, z_phys_1, torch.zeros_like(z_phys_1), cp, cp], dim=-1))
            return g_phys * ign_p * self.bc_phys(ws), None, z_phys_1.new_zeros(z_phys_1.size(0), 1)

        if z_emb_1 is not None and z_phys_1 is None:
            ce = (
                conf_emb_1.detach()
                if conf_emb_1 is not None
                else z_emb_1.new_full((z_emb_1.size(0), 1), 0.5)
            )
            ign_e = torch.sigmoid(sharp * (ce - tau))
            ws = self.ws_write(torch.cat([z_emb_1, z_emb_1, torch.zeros_like(z_emb_1), ce, ce], dim=-1))
            return None, g_emb * ign_e * self.bc_emb(ws), z_emb_1.new_zeros(z_emb_1.size(0), 1)

        assert z_phys_1 is not None and z_emb_1 is not None
        cp = conf_phys_1.detach() if conf_phys_1 is not None else z_phys_1.new_full((z_phys_1.size(0), 1), 0.5)
        ce = conf_emb_1.detach() if conf_emb_1 is not None else z_emb_1.new_full((z_emb_1.size(0), 1), 0.5)

        ign_p = torch.sigmoid(sharp * (cp - tau))
        ign_e = torch.sigmoid(sharp * (ce - tau))

        gp = ign_p * z_phys_1
        ge = ign_e * z_emb_1
        diff = (gp - ge).abs()
        ws = self.ws_write(torch.cat([gp, ge, diff, cp, ce], dim=-1))

        # 호이겐스 진자 약한 결합 공명 (D174): 두 기판 위상 일치도 + Zero-Init 게이트
        agree = F.cosine_similarity(z_phys_1, z_emb_1, dim=-1).unsqueeze(-1)
        huygens = 0.5 + 0.5 * agree.detach().clamp(-1.0, 1.0)

        bc_for_phys = g_phys * ign_e * huygens * self.bc_phys(ws)
        bc_for_emb = g_emb * ign_p * huygens * self.bc_emb(ws)
        return bc_for_phys, bc_for_emb, agree
