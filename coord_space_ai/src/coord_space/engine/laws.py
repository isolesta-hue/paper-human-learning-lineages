"""v2.1 순수 4D 시공간 입자물리 규칙 엔진 (기판 1: PhysicsSubstrate 전용).

핵심 구조:
  - 차분 어텐션(기판 2)과 완전히 분리되어 오직 4차원 시공간 (x, y, z, t) 입자물리 법칙만 수행한다.
  - 4대 물리 규칙을 별개 병렬 실행 -> 입자별 AssociationGate로 충돌 없이 통합 + 과정 지문(7D) 산출.
  - 4번째 인과 시간축 rel_t = t_j - t_i 를 반영해 과거->현재 흐름과 후속 부정/수정 신호를 구분한다.
  - ActiveDirectedSignalLaw가 방향성 물리 추진력(force_pos)을 산출하므로,
    텍스트의 동작/수량 증감('+1 앞으로 / -1 뒤로')이 3D 공간 좌표 이동으로 직접 체화된다!
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .activation import MultiLevelFiring, compute_homeostasis_loss
from .cognitive_geometry import RaftQuorumLawConsensus
from .state import ParticleState
from .wave_field import CompressedGaugeWaveField


@dataclass
class LawDelta:
    """단일 물리 규칙 모듈이 독립적으로 산출하는 변화량 묶음."""

    force_pos: Optional[torch.Tensor] = None       # (B, N, 3) 3D 공간 힘
    torque_orient: Optional[torch.Tensor] = None   # (B, N, 3) 단위 구면 접선 토크
    delta_h: Optional[torch.Tensor] = None         # (B, N, d_h)
    delta_angle: Optional[torch.Tensor] = None     # (B, N, d_c) 복소 위상 SO(2) 회전각
    delta_intensity: Optional[torch.Tensor] = None # (B, N, 1)
    delta_bond: Optional[torch.Tensor] = None      # (B, N, N)


class InteractionLaw(nn.Module):
    """교체·조합 가능한 4D 시공간 입자물리 상호작용 규칙 기본 클래스."""

    name: str = "base"
    direction: str = "symmetric"
    mode: str = "passive"
    semantics: str = "information"
    spatial_range: str = "local"

    def forward(
        self,
        state: ParticleState,
        rel_vec: torch.Tensor,
        dist: torch.Tensor,
        rel_t: torch.Tensor,
        pair_mask: torch.Tensor,
        unit_vec: Optional[torch.Tensor] = None,
        phase_coh: Optional[torch.Tensor] = None,
    ) -> LawDelta:
        raise NotImplementedError


class LocalEMBondLaw(InteractionLaw):
    """국지 · 결합 · 수동: 등방성 s-오비탈(전하) + 이방성 p-오비탈(퍼즐 소켓) + 회전 토크 + 시간 근접성."""

    name = "em"
    direction = "symmetric+directional"
    mode = "passive"
    semantics = "binding"
    spatial_range = "local"

    def __init__(self, d_h: int, d_port: int = 16) -> None:
        super().__init__()
        self.log_sigma_att = nn.Parameter(torch.tensor(math.log(4.5)))
        self.log_sigma_rep = nn.Parameter(torch.tensor(math.log(1.3)))
        self.log_sigma_time = nn.Parameter(torch.tensor(math.log(6.0)))
        self.em_strength = nn.Parameter(torch.tensor(1.1))
        self.p_orbital_strength = nn.Parameter(torch.tensor(0.9))
        self.rep_strength = nn.Parameter(torch.tensor(1.5))
        self.torque_strength = nn.Parameter(torch.tensor(0.6))
        self.bond_scale = nn.Parameter(torch.tensor(1.2))

        self.front_port = nn.Linear(d_h, d_port)
        self.back_port = nn.Linear(d_h, d_port)
        self.bond_msg = nn.Linear(d_h, d_h)
        # Helix v5.0.1: 단방향 축삭-시냅스(i->j vs j->i) + 흥분(+)/억제(-) 극성 + 2-hop ASIC 회로 전파
        self.bond_rev_msg = nn.Linear(d_h, d_h)
        self.synapse_sign = nn.Linear(d_h, d_h)
        self.bond_phase_msg = nn.Linear(d_h, d_h)
        self.bond_2hop_proj = nn.Linear(d_h, d_h)

    def forward(
        self,
        state: ParticleState,
        rel_vec: torch.Tensor,
        dist: torch.Tensor,
        rel_t: torch.Tensor,
        pair_mask: torch.Tensor,
        unit_vec: Optional[torch.Tensor] = None,
        phase_coh: Optional[torch.Tensor] = None,
        disable_circuit_prop: bool = False,
    ) -> LawDelta:
        sigma_att = torch.exp(self.log_sigma_att).clamp(1.5, 12.0)
        sigma_rep = torch.exp(self.log_sigma_rep).clamp(0.4, 3.0)
        sigma_rep = torch.minimum(sigma_rep, sigma_att * 0.6)
        sigma_t = torch.exp(self.log_sigma_time).clamp(2.0, 20.0)

        k_att = torch.exp(-0.5 * (dist / sigma_att) ** 2)
        k_rep = torch.exp(-0.5 * (dist / sigma_rep) ** 2)
        k_time = 0.5 + 0.5 * torch.exp(-0.5 * (rel_t / sigma_t) ** 2)

        if unit_vec is None:
            unit_vec = rel_vec / (dist + 1e-4)
        pm = pair_mask.unsqueeze(-1).float()
        act_pair = torch.sqrt(
            (state.intensity.unsqueeze(2) * state.intensity.unsqueeze(1)).clamp(min=0.0) + 1e-4
        )

        q_prod = state.charge.unsqueeze(2) * state.charge.unsqueeze(1)
        iso_term = -q_prod

        cos_i = (unit_vec * state.orient.unsqueeze(2)).sum(dim=-1, keepdim=True)
        cos_j = (-unit_vec * state.orient.unsqueeze(1)).sum(dim=-1, keepdim=True)
        front_i = F.relu(cos_i)
        back_i = F.relu(-cos_i)
        front_j = F.relu(cos_j)
        back_j = F.relu(-cos_j)

        plug = F.normalize(self.front_port(state.h), dim=-1, eps=1e-5)
        socket = F.normalize(self.back_port(state.h), dim=-1, eps=1e-5)
        match_ij = torch.bmm(plug, socket.transpose(1, 2)).unsqueeze(-1)
        match_ji = torch.bmm(socket, plug.transpose(1, 2)).unsqueeze(-1)
        dir_compat = front_i * back_j * match_ij + back_i * front_j * match_ji

        att_total = self.em_strength * iso_term + self.p_orbital_strength * dir_compat
        force_mag = (att_total * k_att * k_time - self.rep_strength * k_rep) * act_pair * pm
        force_pos = (force_mag * unit_vec).sum(dim=2).clamp(-6.0, 6.0)

        desired_dir = (match_ij - match_ji) * unit_vec
        t_raw = (k_att * k_time * act_pair * pm * desired_dir).sum(dim=2)
        proj = (t_raw * state.orient).sum(dim=-1, keepdim=True) * state.orient
        torque_orient = (self.torque_strength * (t_raw - proj)).clamp(-2.5, 2.5)

        bond_compat = 0.6 * iso_term + 0.8 * dir_compat
        bond_drive = self.bond_scale * (k_att * k_time - 0.6 * k_rep) * bond_compat * act_pair
        delta_bond = bond_drive.squeeze(-1) * pair_mask.float()

        if disable_circuit_prop:
            delta_h = torch.zeros_like(state.h)
        else:
            bonded_w = state.bonds * pair_mask.float()
            denom = bonded_w.sum(dim=-1, keepdim=True) + 1.0
            w_wire = bonded_w / denom
            # 단방향(주어->목적어) 방향성 전도도(plug->socket 비대칭) + 흥분(+)/억제(-) 시냅스 극성!
            dir_asym = torch.tanh(2.0 * (match_ij - match_ji).squeeze(-1))  # (B, N, N) in (-1, 1)
            w_fwd = w_wire * (0.35 + F.relu(dir_asym))
            w_rev = w_wire * F.relu(-dir_asym)
            syn_pol = torch.tanh(self.synapse_sign(state.h))  # (B, N, d_h) 흥분(+)/억제(-)
            hop1 = torch.bmm(w_fwd, self.bond_msg(state.h) * syn_pol) + torch.bmm(
                w_rev, self.bond_rev_msg(state.h) * syn_pol
            )
            hop2 = torch.bmm(w_wire, hop1)
            if phase_coh is not None:
                signed_w = w_wire * torch.tanh(phase_coh)
                phase_curr = torch.bmm(signed_w, self.bond_phase_msg(state.h))
            else:
                phase_curr = torch.zeros_like(hop1)
            delta_h = hop1 + 0.45 * self.bond_2hop_proj(hop2) + 0.45 * phase_curr

        return LawDelta(
            force_pos=force_pos,
            torque_orient=torque_orient,
            delta_h=delta_h,
            delta_bond=delta_bond,
        )


class GlobalGravityFieldLaw(InteractionLaw):
    """전체 · 수동: 질량 기반 장거리 중력 + 4차원 시공간(3D 위치 + 시간 t) 전역 문맥장."""

    name = "gravity"
    direction = "symmetric"
    mode = "passive"
    semantics = "binding+info"
    spatial_range = "global"

    def __init__(self, d_h: int) -> None:
        super().__init__()
        self.g_const = nn.Parameter(torch.tensor(0.35))
        self.field_proj = nn.Sequential(
            nn.Linear(d_h * 2 + 4, d_h),  # +4 = [rel_com(3), rel_time_com(1)]
            nn.GELU(),
            nn.Linear(d_h, d_h),
        )
        # #134 거시 윈드 존(Wind Zone): 전역 문맥이 공간 전체에 부는 부드러운 배경 방향장 (Zero-Init)
        self.wind_proj = nn.Linear(d_h, 3)
        self.wind_gate = nn.Parameter(torch.zeros(1))

    def forward(
        self,
        state: ParticleState,
        rel_vec: torch.Tensor,
        dist: torch.Tensor,
        rel_t: torch.Tensor,
        pair_mask: torch.Tensor,
        unit_vec: Optional[torch.Tensor] = None,
        phase_coh: Optional[torch.Tensor] = None,
    ) -> LawDelta:
        pm = pair_mask.unsqueeze(-1).float()
        m_prod = state.mass.unsqueeze(2) * state.mass.unsqueeze(1)
        act_pair = state.active_gate.unsqueeze(2) * state.active_gate.unsqueeze(1)

        inv_r2 = 1.0 / (dist.pow(2) + 4.0)
        force_mag = self.g_const.clamp(-1.0, 2.0) * m_prod * inv_r2 * act_pair * pm
        if unit_vec is None:
            unit_vec = rel_vec / (dist + 1e-4)
        force_pos = (force_mag * unit_vec).sum(dim=2).clamp(-3.0, 3.0)

        w = state.mass * state.intensity * state.valid_mask.unsqueeze(-1).float()
        w_sum = w.sum(dim=1, keepdim=True) + 1e-4
        global_h = (w * state.h).sum(dim=1, keepdim=True) / w_sum
        com = (w * state.pos).sum(dim=1, keepdim=True) / w_sum
        t_com = (w * state.time_t).sum(dim=1, keepdim=True) / w_sum

        # #134 거시 윈드 존 배경 방향장 (Zero-Init -> 유익할 때만 활성화)
        wind_vec = 0.5 * torch.tanh(self.wind_gate) * torch.tanh(self.wind_proj(global_h))
        force_pos = (force_pos + wind_vec * state.active_mask_f()).clamp(-3.5, 3.5)

        rel_com = (com - state.pos) / state.bounds
        rel_t_com = (t_com - state.time_t) / state.bounds
        g_expand = global_h.expand_as(state.h)
        delta_h = self.field_proj(torch.cat([state.h, g_expand, rel_com, rel_t_com], dim=-1))
        return LawDelta(force_pos=force_pos, delta_h=delta_h)


class ActiveDirectedSignalLaw(InteractionLaw):
    """방향성 송수신 · 인과 시간축(dt) · 능동 임계치 · 180도 스핀 반전 + 방향성 물리 추진력(force_pos).

    핵심 확장 (v2.1):
      - rel_t = t_j - t_i (과거->현재 vs 후속 수정->과거) 인과 바이어스로 시점 순서를 인식한다.
      - force_proj를 통해 송신 입자(예: '+1 더 얻었다', '-1 잃었다', '밀었다')가 수신 입자에
        실제 3D 공간 추진력(force_pos)을 가해 수량/상태 변화를 공간 이동으로 체화한다!
    """

    name = "signal"
    direction = "directed"
    mode = "active"
    semantics = "information+force"
    spatial_range = "local+global"

    def __init__(
        self,
        d_h: int,
        d_sig: int,
        d_c: int,
        level_dim: int,
        use_context_shield: bool = True,
    ) -> None:
        super().__init__()
        self.d_sig = d_sig
        self.d_c = d_c
        self.use_context_shield = use_context_shield
        self.threshold = nn.Parameter(torch.tensor(0.12))
        self.gate_sharpness = nn.Parameter(torch.tensor(8.0))
        self.dist_decay = nn.Parameter(torch.tensor(0.08))
        self.bond_boost = nn.Parameter(torch.tensor(1.5))
        # 인과 시간 방향 가중치: [과거 j->현재 i, 후속 수정 j->과거 i]
        self.causal_past_w = nn.Parameter(torch.tensor(0.25))
        self.causal_future_w = nn.Parameter(torch.tensor(0.10))
        self.force_scale = nn.Parameter(torch.tensor(1.2))

        self.val_proj = nn.Linear(d_h + level_dim, d_h)
        self.force_proj = nn.Linear(d_h + level_dim, 3)
        self.phase_rot = nn.Linear(d_h, d_c)
        self.flip_sender = nn.Linear(d_h, 1)
        self.flip_proj = nn.Linear(d_h, 1)
        self.intensity_drive = nn.Linear(d_h, 1)

        # #121/#134 문맥 차폐(Occlusion): 부정어·구두점 등 장벽 입자가 사이 신호를 O(N) 누적 감쇠 (Zero-Init)
        if use_context_shield:
            self.shield_head: Optional[nn.Linear] = nn.Linear(d_h, 1)
            self.shield_strength: Optional[nn.Parameter] = nn.Parameter(torch.zeros(1))
        else:
            self.shield_head = None
            self.shield_strength = None

    def forward(
        self,
        state: ParticleState,
        rel_vec: torch.Tensor,
        dist: torch.Tensor,
        rel_t: torch.Tensor,
        pair_mask: torch.Tensor,
        unit_vec: Optional[torch.Tensor] = None,
        phase_coh: Optional[torch.Tensor] = None,
    ) -> LawDelta:
        act_send = torch.sigmoid(
            self.gate_sharpness.clamp(1.0, 20.0) * (state.intensity - self.threshold.clamp(0.0, 0.8))
        ) * state.active_mask_f()

        dir_score = torch.bmm(state.receptor, state.emitter.transpose(1, 2)) / math.sqrt(self.d_sig)

        if phase_coh is None:
            re = state.phase[..., 0]
            im = state.phase[..., 1]
            phase_coh = (
                torch.bmm(re, re.transpose(1, 2)) + torch.bmm(im, im.transpose(1, 2))
            ) / math.sqrt(self.d_c)

        # 인과 시간축 바이어스: rel_t = t_j - t_i (음수 = 과거 j가 현재 i에 영향, 양수 = 후속 j가 과거 i를 수정)
        dt_norm = rel_t.squeeze(-1) / state.bounds
        causal_bias = self.causal_past_w * F.relu(-dt_norm) + self.causal_future_w * F.relu(dt_norm)

        spatial_mod = torch.exp(-F.softplus(self.dist_decay) * dist.squeeze(-1)) + (
            self.bond_boost * state.bonds
        )

        # #121 사운드 차폐 + #134 바람 그림자: 외부 입력 토큰 간 경로 위의 중간 장벽 누적 차폐 (O(N), Zero-Init)
        if self.use_context_shield and self.shield_head is not None and self.shield_strength is not None:
            B_sz, N_tot, _ = state.h.shape
            off = state.ext_offset
            if N_tot > off + 1:
                ext_in = state.valid_mask.clone()
                ext_in[:, :off] = False
                shield = torch.sigmoid(self.shield_head(state.h).squeeze(-1)) * ext_in.float()  # (B, N)
                pref = torch.cumsum(shield, dim=1)  # (B, N)
                between = F.relu(
                    (pref.unsqueeze(2) - pref.unsqueeze(1)).abs()
                    - 0.5 * (shield.unsqueeze(2) + shield.unsqueeze(1))
                )
                ext_pair = (ext_in.unsqueeze(2) & ext_in.unsqueeze(1)).float()
                alpha = 1.5 * F.relu(torch.tanh(self.shield_strength))
                occl = torch.exp(-alpha * between * ext_pair)
                spatial_mod = spatial_mod * occl

        raw_w = torch.tanh(dir_score + 0.5 * phase_coh + causal_bias) * spatial_mod
        raw_w = raw_w * act_send.squeeze(-1).unsqueeze(1) * pair_mask.float()
        norm = torch.sqrt(pair_mask.float().sum(dim=-1, keepdim=True).clamp(min=1.0))
        attn = raw_w / norm  # (B, N, N)

        feat_in = torch.cat([state.h, state.level_emb], dim=-1)
        payload = self.val_proj(feat_in)
        delta_h = torch.bmm(attn, payload)

        # 방향성 물리 추진력: 텍스트 동작·수량 증감이 대상 입자를 3D 좌표계에서 앞/뒤로 이동!
        push_vec = torch.tanh(self.force_proj(feat_in))  # (B, N, 3)
        force_pos = (self.force_scale * torch.bmm(attn, push_vec)).clamp(-4.0, 4.0)

        # 영점 평형 180도 스핀 반전
        flip_emit = F.relu(torch.tanh(self.flip_sender(state.h)))
        flip_drive = torch.bmm(attn.abs(), flip_emit)
        flip_gate = torch.sigmoid(self.flip_proj(delta_h) + 3.0 * flip_drive - 3.6)

        delta_angle = 0.20 * torch.tanh(self.phase_rot(delta_h)) + math.pi * flip_gate
        delta_intensity = 0.30 * torch.tanh(self.intensity_drive(delta_h))
        return LawDelta(
            force_pos=force_pos,
            delta_h=delta_h,
            delta_angle=delta_angle,
            delta_intensity=delta_intensity,
        )


class SelectiveChannelLaw(InteractionLaw):
    """중성미자형 선택적 채널 + 양자 파동 보강/상쇄 간섭(입자물리 고유 차분 어텐션).

    Helix v3.0 핵심:
      - 채널별로 동위상(0도, 보강 간섭 W_+)과 역위상(180도, 상쇄 간섭 W_-) 쌍을 형성하고,
        학습 가능한 간섭 상쇄 계수 lambda_c로 배경 잡음을 파동 상쇄한다:
            W_wave = (W_+ - lambda_c * W_-) * act_j
      - 임베딩 기판을 쓰지 않고도 물리 기판 내부에서 차분 어텐션의 잡음 상쇄 원리를 물리적으로 구현!
    """

    name = "channel"
    direction = "selective"
    mode = "passive+active"
    semantics = "information+binding"
    spatial_range = "channel"

    def __init__(self, d_h: int, d_ch: int, n_channels: int = 4) -> None:
        super().__init__()
        self.d_ch = d_ch
        self.n_channels = n_channels
        self.d_head = d_h // n_channels
        if self.d_head * n_channels != d_h:
            raise ValueError(f"d_h({d_h})는 n_channels({n_channels})의 배수여야 합니다.")

        # 보강(in-phase) 및 상쇄(anti-phase) 호환 텐서 (4 * 16 * 16 = 1,024 params 각)
        self.compat = nn.Parameter(torch.randn(n_channels, d_ch, d_ch) * (1.0 / math.sqrt(d_ch)))
        self.compat_anti = nn.Parameter(torch.randn(n_channels, d_ch, d_ch) * (1.0 / math.sqrt(d_ch)))
        self.wave_lambda_logit = nn.Parameter(torch.full((n_channels,), -0.6))  # 초기 lambda ~ 0.35
        self.phase_couple = nn.Parameter(torch.full((n_channels,), 0.45))

        self.ch_val = nn.Linear(d_h, d_h)
        self.out_proj = nn.Linear(d_h, d_h)
        self.bond_weights = nn.Parameter(torch.zeros(n_channels))

    def forward(
        self,
        state: ParticleState,
        rel_vec: torch.Tensor,
        dist: torch.Tensor,
        rel_t: torch.Tensor,
        pair_mask: torch.Tensor,
        unit_vec: Optional[torch.Tensor] = None,
        phase_coh: Optional[torch.Tensor] = None,
    ) -> LawDelta:
        B, N, _ = state.h.shape
        C = self.n_channels
        pm = pair_mask.float()
        act_j = state.active_mask_f().squeeze(-1).unsqueeze(1)  # (B, 1, N)

        if phase_coh is None:
            re = state.phase[..., 0]
            im = state.phase[..., 1]
            phase_coh = (
                torch.bmm(re, re.transpose(1, 2)) + torch.bmm(im, im.transpose(1, 2))
            ) / math.sqrt(max(1, state.phase.size(2)))

        # 보강 파동(0도 동위상) vs 상쇄 파동(180도 역위상) 점수
        proj_pos = torch.einsum("bnd,cde->bcne", state.channel, self.compat)
        proj_neg = torch.einsum("bnd,cde->bcne", state.channel, self.compat_anti)
        ch_t = state.channel.unsqueeze(1).transpose(-1, -2)  # (B, 1, d_ch, N)
        pc_w = self.phase_couple.view(1, C, 1, 1)

        s_pos = torch.matmul(proj_pos, ch_t) + pc_w * phase_coh.unsqueeze(1)
        s_neg = torch.matmul(proj_neg, ch_t) - pc_w * phase_coh.unsqueeze(1)

        valid_pair = pair_mask.unsqueeze(1) & (act_j.unsqueeze(1) > 0.0)
        any_valid = valid_pair.any(dim=-1, keepdim=True)  # (B, C, N, 1)
        s_pos_m = s_pos.masked_fill(~valid_pair, -1e4)
        s_neg_m = s_neg.masked_fill(~valid_pair, -1e4)

        w_pos = torch.softmax(s_pos_m, dim=-1) * valid_pair.float() * any_valid.float()
        w_neg = torch.softmax(s_neg_m, dim=-1) * valid_pair.float() * any_valid.float()

        lam = (0.08 + 0.72 * torch.sigmoid(self.wave_lambda_logit)).view(1, C, 1, 1)
        w_wave = w_pos - lam * w_neg  # 양자 파동 보강 - 상쇄 간섭!

        v = self.ch_val(state.h).view(B, N, C, self.d_head).permute(0, 2, 1, 3)
        out_c = torch.matmul(w_wave, v)
        out_cat = out_c.permute(0, 2, 1, 3).reshape(B, N, C * self.d_head)
        delta_h = self.out_proj(out_cat)

        # 순 보강 간섭 에너지만 결합 강화에 기여
        m_net = F.relu(w_pos - 0.5 * lam * w_neg)
        sym_m = 0.5 * (m_net + m_net.transpose(-1, -2))
        bond_acc = torch.einsum("c,bcij->bij", self.bond_weights, sym_m)
        delta_bond = 0.35 * torch.tanh(bond_acc) * pm
        return LawDelta(delta_h=delta_h, delta_bond=delta_bond)


class MolecularPhaseLaw(InteractionLaw):
    """Helix v6.0 (Phase 5): 응집물질·분자 상전이 규칙 (어텐션 0%!).

    사용자 핵심 통찰을 초경량 물리 상태변수 4개로 통합:
      1) 유효 온도 T & 유체/고체 상분율:
         - 결합이 약한 영역 = 유체(Fluid): SPH 근접 압력 반발 + 이웃 점성 정렬 + 학습 시 약한 브라운 요동
         - 결합이 강한 영역 = 고체(Solid): 결합 경도 K_ij 에 비례하는 탄성 복원력
      2) 경도(Hardness/Stiffness) K_ij ∈ (0, 1):
         - 결합 변화 저항율(확고한 구조/핵심 사실 = 높은 경도, 유동적 가설 = 낮은 경도)
      3) 결정 vs 비정질 국지 질서도 Q_i ∈ [0, 1] (파라미터 0):
         - 이웃 방향·위상 정렬이 높으면 결정(Crystal -> 집단 포논 공명 전파),
           불규칙하게 뭉치면 비정질(Amorphous -> 고유 개별 패턴 보존)!
      4) 혼합물(Mixture) vs 화합물(Compound) 창발 게이트:
         - 결합 강도와 경도가 높을 때 성질 유지(혼합) vs 비선형 새 성질 창발(화합물)로 분기!
    """

    name = "molecular_phase"
    direction = "local+emergent"
    mode = "condensed_matter"
    semantics = "phase+compound+hardness"
    spatial_range = "local"

    def __init__(self, d_h: int = 64) -> None:
        super().__init__()
        self.d_h = d_h
        self.raw_temp = nn.Parameter(torch.tensor(-0.6))      # 기본 유효 온도 T0 ≈ 0.35
        self.log_fluid_r = nn.Parameter(torch.tensor(math.log(2.5)))
        self.fluid_pressure = nn.Parameter(torch.tensor(0.45))
        self.fluid_viscosity = nn.Parameter(torch.tensor(0.25))
        self.solid_stiffness = nn.Parameter(torch.tensor(0.55))
        self.rest_bond_dist = nn.Parameter(torch.tensor(2.6))

        # 경도(Hardness) 계측기 & 혼합물/화합물 창발 게이트
        self.hardness_head = nn.Linear(d_h, 1)
        self.compound_gate = nn.Linear(d_h * 2 + 2, 1)
        nn.init.constant_(self.compound_gate.bias, -0.4)
        self.compound_emergent = nn.Sequential(
            nn.LayerNorm(d_h * 3),
            nn.Linear(d_h * 3, d_h),
            nn.GELU(),
            nn.Linear(d_h, d_h),
        )
        # 결정(포논) vs 비정질(개별 보존) 분리 투영 + 국지 응집 상전이 지문 (초경량 저랭크!)
        self.crystal_phonon = nn.Linear(d_h, d_h)
        self.amorphous_preserve = nn.Linear(d_h, d_h)
        self.phase_state_proj = nn.Linear(4, d_h)
        self.out_scale = nn.Parameter(torch.tensor(0.55))

        # 실시간 진단 텔레메트리 (추론 누수 0%)
        self.last_crystal_order: float = 0.0
        self.last_fluid_ratio: float = 0.0
        self.last_hardness_mean: float = 0.0
        self.last_compound_ratio: float = 0.0

    def forward(
        self,
        state: ParticleState,
        rel_vec: torch.Tensor,
        dist: torch.Tensor,
        rel_t: torch.Tensor,
        pair_mask: torch.Tensor,
        unit_vec: Optional[torch.Tensor] = None,
        phase_coh: Optional[torch.Tensor] = None,
    ) -> LawDelta:
        B, N, D = state.h.shape
        pm = pair_mask.unsqueeze(-1).float()
        ext_f = state.external_mask().unsqueeze(-1).float()
        if unit_vec is None:
            unit_vec = rel_vec / (dist + 1e-4)

        # 1) 국지 공간 배위 밀도 + 결합 밀도 -> 고체(solid_frac) vs 유체(fluid_frac) 상전이 + 유효 온도 T
        #    Step 0에서도 인접한 다입자 획 덩어리(K=16)는 즉시 고체/결정 상을 형성, 고립 잡음은 유체 상으로 분리!
        temp = torch.sigmoid(self.raw_temp).clamp(0.05, 0.95)
        r_fl = torch.exp(self.log_fluid_r).clamp(0.8, 6.0)
        k_fl = torch.exp(-0.5 * (dist / r_fl) ** 2) * pm              # (B, N, N, 1)
        k_fl_2d = k_fl.squeeze(-1)                                   # (B, N, N)
        bond_m = state.bonds * pair_mask.float()                     # (B, N, N)
        eff_conn = bond_m + 0.45 * k_fl_2d                           # 공간 근접 배위 + 화학 결합 통합!
        conn_sum = eff_conn.sum(dim=-1, keepdim=True)                # (B, N, 1)
        solid_frac = torch.sigmoid(3.2 * (conn_sum - 0.55 * (0.6 + temp)))
        fluid_frac = 1.0 - solid_frac

        # 2) 입자별·결합별 경도(Hardness) K ∈ (0, 1)
        hardness = torch.sigmoid(self.hardness_head(state.h)) * ext_f  # (B, N, 1)
        k_pair = (0.5 * (hardness.unsqueeze(2) + hardness.unsqueeze(1))) * eff_conn.unsqueeze(-1)

        # 3) 물리 힘: [고체 탄성 복원력(경도 비례)] + [유체 압력 반발 + 점성 흐름 + 학습 시 약한 브라운 요동]
        # 고체 탄성: rest_len 주변으로 단단히 고정
        rest_len = self.rest_bond_dist.clamp(1.2, 6.0)
        f_solid = (self.solid_stiffness.clamp(0.0, 2.0) * k_pair * (dist - rest_len) * unit_vec).sum(dim=2)
        # 유체 압력(근거리 뭉개짐 방지) + 점성(이웃 속도 정렬)
        f_press = -(self.fluid_pressure.clamp(0.0, 2.0) * k_fl * unit_vec).sum(dim=2)
        rel_vel = state.vel.unsqueeze(1) - state.vel.unsqueeze(2)   # v_j - v_i
        f_visc = (self.fluid_viscosity.clamp(0.0, 1.5) * k_fl * rel_vel).sum(dim=2)
        f_fluid = fluid_frac * (f_press + f_visc)
        if self.training:
            # 브라운 열운동(유체 영역·온도 T에 비례, 추론 시 0으로 결정론 보장!)
            brownian = torch.randn_like(state.pos) * (0.06 * temp) * fluid_frac
        else:
            brownian = torch.zeros_like(state.pos)
        force_pos = ((solid_frac * f_solid + f_fluid + brownian) * ext_f).clamp(-3.5, 3.5)

        # 4) 결정 vs 비정질 국지 질서도 Q_i ∈ [0, 1] (파라미터 0: 이웃 획 방향·위상 정렬도!)
        ori_dot = F.relu((state.orient.unsqueeze(2) * state.orient.unsqueeze(1)).sum(dim=-1))  # (B, N, N)
        ph_align = torch.sigmoid(phase_coh) if phase_coh is not None else torch.full_like(ori_dot, 0.5)
        align_pair = ori_dot * ph_align * eff_conn
        q_order = (align_pair.sum(dim=-1, keepdim=True) / (conn_sum + 1e-4)).clamp(0.0, 1.0)
        crystal_w = solid_frac * q_order
        amorphous_w = solid_frac * (1.0 - q_order)

        # 5) 혼합물(Mixture) vs 화합물(Compound) 창발 상태 전이 (Softmax 0%!)
        w_nb = eff_conn / (conn_sum + 0.5)  # (B, N, N)
        h_nb = torch.bmm(w_nb, state.h)     # (B, N, d_h)
        h_prod = state.h * h_nb             # 비선형 쌍 상호작용 (화합물 창발 원료!)
        g_comp = torch.sigmoid(self.compound_gate(torch.cat([state.h, h_nb, hardness, q_order], dim=-1))) * solid_frac
        h_comp = self.compound_emergent(torch.cat([state.h, h_nb, h_prod], dim=-1))

        # 결정 포논 공명(규칙 방송) + 비정질 고유 보존 + 화합물 새 성질 창발 + 상전이 상태변수 주입
        h_cryst = crystal_w * self.crystal_phonon(h_nb)
        h_amorph = amorphous_w * self.amorphous_preserve(state.h)
        phase_sig = self.phase_state_proj(torch.cat([solid_frac, fluid_frac, q_order, g_comp], dim=-1))
        scale = 0.85 * torch.tanh(self.out_scale)
        delta_h = scale * (g_comp * h_comp + 0.60 * h_cryst + 0.40 * h_amorph + 0.30 * phase_sig) * ext_f

        # 경도가 높고 결정 질서도가 높은 결합은 살짝 더 굳어짐(경화 효과)
        delta_bond = (0.16 * k_pair.squeeze(-1) * (ori_dot - 0.30)) * pair_mask.float()

        with torch.no_grad():
            denom = ext_f.sum().clamp(min=1.0)
            self.last_crystal_order = float((crystal_w * ext_f).sum().item() / denom.item())
            self.last_fluid_ratio = float((fluid_frac * ext_f).sum().item() / denom.item())
            self.last_hardness_mean = float((hardness * ext_f).sum().item() / denom.item())
            self.last_compound_ratio = float((g_comp * ext_f).sum().item() / denom.item())

        return LawDelta(
            force_pos=force_pos,
            delta_h=delta_h,
            delta_bond=delta_bond,
        )


class WaveFieldLaw(InteractionLaw):
    """Helix v5.0-WaveField: 어텐션 0% 소수 공명 모드 복소 파동장 + 파고 문턱 진공 양자화 (O(N·K))."""

    name = "wave_field"
    direction = "field"
    mode = "wave+quantum"
    semantics = "interference+binding+force"
    spatial_range = "field"

    def __init__(self, d_h: int = 64, d_c: int = 16, n_modes: int = 16, d_mode: int = 8) -> None:
        super().__init__()
        self.field = CompressedGaugeWaveField(d_h=d_h, d_c=d_c, n_modes=n_modes, d_mode=d_mode)
        self.last_vacuum_ratio: float = 0.0
        self.last_mean_peak: float = 0.0

    def forward(
        self,
        state: ParticleState,
        rel_vec: torch.Tensor,
        dist: torch.Tensor,
        rel_t: torch.Tensor,
        pair_mask: torch.Tensor,
        unit_vec: Optional[torch.Tensor] = None,
        phase_coh: Optional[torch.Tensor] = None,
        disable_wave_interference: bool = False,
        disable_vacuum_threshold: bool = False,
    ) -> LawDelta:
        wf = self.field(
            state=state,
            pair_mask=pair_mask,
            disable_wave_interference=disable_wave_interference,
            disable_vacuum_threshold=disable_vacuum_threshold,
        )
        self.last_vacuum_ratio = float(wf.vacuum_ratio.item())
        self.last_mean_peak = float(wf.mean_peak.item())
        return LawDelta(
            force_pos=wf.force_pos,
            delta_h=wf.delta_h,
            delta_angle=wf.delta_angle,
            delta_intensity=wf.delta_intensity,
            delta_bond=wf.delta_bond,
        )


class RuleEngine(nn.Module):
    """기판 1(4D 시공간 파동장·입자물리): 별개 규칙 병렬 실행 -> 연합 게이트 통합 + SwiGLU 내부 여기 + 과정 지문(7D)."""

    def __init__(
        self,
        d_h: int = 64,
        d_sig: int = 32,
        d_c: int = 16,
        d_ch: int = 16,
        level_dim: int = 16,
        firing_mode: str = "multilevel_25",
        enabled_laws: Sequence[str] = ("em", "gravity", "signal", "wave_field"),
        steps: int = 6,
        dt: float = 0.25,
        damping: float = 0.75,
        bounds: float = 20.0,
        valence_k: int = 3,
        use_sinkhorn_slots: bool = True,
        use_context_shield: bool = True,
        use_raft_quorum: bool = False,
    ) -> None:
        super().__init__()
        self.d_h = d_h
        self.steps = steps
        self.dt = dt
        self.damping = damping
        self.bounds = bounds
        self.valence_k = valence_k
        self.use_sinkhorn_slots = use_sinkhorn_slots
        self.use_context_shield = use_context_shield
        self.use_raft_quorum = use_raft_quorum
        self.feedback_mode: str = "full_bptt"  # full_bptt | eq_1step | local_pc | eqprop_0bp | hybrid_123
        self.use_1step_deq: bool = False
        self.enabled_law_names = tuple(enabled_laws)
        self.n_laws = len(self.enabled_law_names)
        self.last_wave_vacuum_ratio: float = 0.0
        self.last_wave_mean_peak: float = 0.0
        self.last_raft_stats: Dict[str, float] = {
            "raft_quorum_mean": 1.0,
            "raft_reject_rate": 0.0,
        }
        self.last_mol_stats: Dict[str, float] = {
            "mol_crystal_order": 0.0,
            "mol_fluid_ratio": 0.0,
            "mol_hardness_mean": 0.0,
            "mol_compound_ratio": 0.0,
        }

        self.firing = MultiLevelFiring(mode=firing_mode, num_levels=25, level_dim=level_dim)

        registry: Dict[str, InteractionLaw] = {
            "em": LocalEMBondLaw(d_h=d_h, d_port=16),
            "gravity": GlobalGravityFieldLaw(d_h=d_h),
            "signal": ActiveDirectedSignalLaw(
                d_h=d_h,
                d_sig=d_sig,
                d_c=d_c,
                level_dim=level_dim,
                use_context_shield=use_context_shield,
            ),
            "channel": SelectiveChannelLaw(d_h=d_h, d_ch=d_ch, n_channels=4),
            "wave_field": WaveFieldLaw(d_h=d_h, d_c=d_c, n_modes=16, d_mode=8),
            "molecular_phase": MolecularPhaseLaw(d_h=d_h),
        }
        self.laws = nn.ModuleList([registry[name] for name in enabled_laws])
        self.law_weights = nn.Parameter(torch.ones(self.n_laws))

        self.assoc_gate = nn.Linear(d_h + level_dim + self.n_laws, self.n_laws)
        self.raft_quorum: Optional[RaftQuorumLawConsensus] = (
            RaftQuorumLawConsensus(n_laws=self.n_laws) if use_raft_quorum else None
        )
        self.null_bond_logit = nn.Parameter(torch.tensor(0.5))

        # 4대 물리 규칙별 분리 패턴 투영 (4번째 슬롯은 wave_field 우선, 레거시 시 channel)
        self.law_view_dim = 16
        self._fourth_slot_name = "wave_field" if "wave_field" in self.enabled_law_names else "channel"
        self.law_view_projs = nn.ModuleDict(
            {cname: nn.Linear(d_h, self.law_view_dim) for cname in ("em", "gravity", "signal", self._fourth_slot_name)}
        )

        # Helix v5.0: Pre-Norm + 게이트 물리 내부 여기(SwiGLU 에너지 준위 전이) -> 어텐션 없이 깊은 추론 전파!
        self.h_norm = nn.LayerNorm(d_h)
        self.h_ffn_in = nn.Linear(d_h + level_dim, d_h * 4)  # chunk(2) -> gate(2*d_h), up(2*d_h)
        self.h_ffn_out = nn.Linear(d_h * 2, d_h)
        self.h_out_norm = nn.LayerNorm(d_h)
        self.update_emitter = nn.Linear(d_h, d_sig)
        self.update_receptor = nn.Linear(d_h, d_sig)
        self.update_charge = nn.Linear(d_h, 1)
        self.drive_head = nn.Linear(d_h, 1)
        nn.init.constant_(self.drive_head.bias, 0.35)

    def _apply_valence_cap_bonds(
        self,
        prev_bonds: torch.Tensor,
        sym_bond: torch.Tensor,
        pair_mask: torch.Tensor,
    ) -> torch.Tensor:
        B, N, _ = prev_bonds.shape
        cand_score = 0.5 * prev_bonds + sym_bond
        masked_score = cand_score.masked_fill(~pair_mask, -1e4)

        k = min(self.valence_k, max(1, N - 1))
        topk_vals, topk_idx = torch.topk(masked_score, k=k, dim=-1)
        null_col = self.null_bond_logit.view(1, 1, 1).expand(B, N, 1)
        probs = torch.softmax(torch.cat([topk_vals, null_col], dim=-1), dim=-1)
        bond_probs = probs[..., :-1]

        sparse = torch.zeros_like(prev_bonds).scatter(-1, topk_idx, bond_probs)
        sparse = sparse * pair_mask.float()
        sym = 0.5 * (sparse + sparse.transpose(1, 2))
        if self.use_sinkhorn_slots:
            # #122/#127 스마트 원자가 슬롯: 인기 입자 1곳에 과밀 쏠림 방지 (행/열 합 <= 1.0 이중 정규화 2회)
            for _ in range(2):
                row_s = sym.sum(dim=-1, keepdim=True).clamp(min=1.0)
                sym = sym / row_s
                col_s = sym.sum(dim=-2, keepdim=True).clamp(min=1.0)
                sym = sym / col_s
            sym = 0.5 * (sym + sym.transpose(1, 2))
        return sym.clamp(0.0, 1.0)

    def step(
        self,
        state: ParticleState,
        noise_std: float = 0.0,
        time_advance: float = 0.0,
        external_force: Optional[torch.Tensor] = None,
        refractory_penalty: Optional[torch.Tensor] = None,
        ablate: Optional[str] = None,
        fault_law: Optional[str] = None,
        fault_scale: float = 4.5,
    ) -> Tuple[ParticleState, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, N, _ = state.pos.shape
        device = state.pos.device
        dtype = state.h.dtype

        rel_vec = state.pos.unsqueeze(1) - state.pos.unsqueeze(2)
        dist = torch.sqrt((rel_vec ** 2).sum(dim=-1, keepdim=True) + 1e-4)
        unit_vec = rel_vec / (dist + 1e-4)
        # 인과 상대 시간차: rel_t[b, i, j, 0] = time_t[b, j] - time_t[b, i]
        rel_t = state.time_t.unsqueeze(1) - state.time_t.unsqueeze(2)
        # 복소 위상 공명 행렬 1회 사전 계산 (signal + em ASIC 회로 양자 간섭 공유 -> CPU/GPU 가속)
        re = state.phase[..., 0]
        im = state.phase[..., 1]
        phase_coh = (
            torch.bmm(re, re.transpose(1, 2)) + torch.bmm(im, im.transpose(1, 2))
        ) / math.sqrt(max(1, state.phase.size(2)))

        eye = torch.eye(N, dtype=torch.bool, device=device).unsqueeze(0)
        pair_mask = (state.valid_mask.unsqueeze(2) & state.valid_mask.unsqueeze(1)) & (~eye)

        deltas: List[LawDelta] = []
        rule_h_list: List[torch.Tensor] = []
        rule_energies: List[torch.Tensor] = []

        acc_force = torch.zeros_like(state.pos)
        acc_torque = torch.zeros_like(state.orient)
        acc_angle = torch.zeros((B, N, state.phase.size(2)), device=device, dtype=state.phase.dtype)
        acc_int = torch.zeros_like(state.intensity)
        acc_bond = torch.zeros_like(state.bonds)

        inv_sqrt_dh = 1.0 / math.sqrt(self.d_h)
        for law_idx, law in enumerate(self.laws):
            lname = getattr(law, "name", "")
            reg_name = self.enabled_law_names[law_idx]
            if ablate in (f"no_{lname}", f"no_{reg_name}"):
                delta = LawDelta()
            elif isinstance(law, WaveFieldLaw):
                delta = law(
                    state,
                    rel_vec,
                    dist,
                    rel_t,
                    pair_mask,
                    unit_vec=unit_vec,
                    phase_coh=phase_coh,
                    disable_wave_interference=(ablate == "no_wave_interference"),
                    disable_vacuum_threshold=(ablate == "no_vacuum_threshold"),
                )
                self.last_wave_vacuum_ratio = law.last_vacuum_ratio
                self.last_wave_mean_peak = law.last_mean_peak
            elif isinstance(law, LocalEMBondLaw):
                delta = law(
                    state,
                    rel_vec,
                    dist,
                    rel_t,
                    pair_mask,
                    unit_vec=unit_vec,
                    phase_coh=phase_coh,
                    disable_circuit_prop=(ablate == "no_circuit_prop"),
                )
            elif isinstance(law, MolecularPhaseLaw):
                delta = law(state, rel_vec, dist, rel_t, pair_mask, unit_vec=unit_vec, phase_coh=phase_coh)
                self.last_mol_stats = {
                    "mol_crystal_order": round(law.last_crystal_order, 4),
                    "mol_fluid_ratio": round(law.last_fluid_ratio, 4),
                    "mol_hardness_mean": round(law.last_hardness_mean, 4),
                    "mol_compound_ratio": round(law.last_compound_ratio, 4),
                }
            else:
                delta = law(state, rel_vec, dist, rel_t, pair_mask, unit_vec=unit_vec, phase_coh=phase_coh)
            deltas.append(delta)
            dh = delta.delta_h if delta.delta_h is not None else torch.zeros_like(state.h)
            # Test C3 비잔틴 고장 주입 감사(평가 전용): 지정된 1개 법칙에 반대 방향 + 폭주 노이즈 주입!
            if fault_law is not None and fault_law in (lname, reg_name):
                dh = -dh + torch.randn_like(dh) * float(fault_scale)
            rule_h_list.append(dh)
            rule_energies.append(torch.sqrt((dh ** 2).sum(dim=-1, keepdim=True) + 1e-6) * inv_sqrt_dh)

        energies_cat = torch.cat(rule_energies, dim=-1)
        gate_in = torch.cat([state.h, state.level_emb, energies_cat], dim=-1)
        gates = torch.softmax(self.assoc_gate(gate_in), dim=-1)

        # Gem 3a: 다중 물리 법칙 Raft 정족수 합의 (비잔틴/모순 법칙 자동 격리, Softmax 0%!)
        raft_trust: Optional[torch.Tensor] = None
        if self.raft_quorum is not None:
            raft_trust, raft_st = self.raft_quorum(
                rule_h_list=rule_h_list,
                valid_mask=state.valid_mask,
                disable=(ablate == "no_raft_quorum"),
            )
            self.last_raft_stats = raft_st
            eff_gates = gates * raft_trust
            gates = eff_gates / eff_gates.sum(dim=-1, keepdim=True).clamp(min=1e-4)

        acc_h = torch.zeros_like(state.h)
        for idx, delta in enumerate(deltas):
            w = self.law_weights[idx]
            g_i = gates[..., idx : idx + 1]
            r_i = raft_trust[..., idx : idx + 1] if raft_trust is not None else 1.0
            acc_h = acc_h + w * g_i * rule_h_list[idx]
            if delta.force_pos is not None:
                acc_force = acc_force + w * r_i * delta.force_pos
            if delta.torque_orient is not None:
                acc_torque = acc_torque + w * r_i * delta.torque_orient
            if delta.delta_angle is not None:
                acc_angle = acc_angle + w * g_i * delta.delta_angle
            if delta.delta_intensity is not None:
                acc_int = acc_int + w * g_i * delta.delta_intensity
            if delta.delta_bond is not None:
                b_scale = r_i.squeeze(-1).unsqueeze(-1) if isinstance(r_i, torch.Tensor) else 1.0
                acc_bond = acc_bond + w * b_scale * delta.delta_bond

        vm_f = state.valid_mask.unsqueeze(-1).float()
        self_m = state.self_mask.unsqueeze(-1)
        ext_m = state.external_mask().unsqueeze(-1).float()
        act_f = state.active_mask_f()

        # 3D 위치·속도 적분 (Self [10,10,10], vel=0 영구 고정; #140 CT 플로우 역투영 힘 합산 지원)
        if external_force is not None:
            acc_force = acc_force + external_force
        accel = (acc_force / state.mass.clamp(min=0.2)) * act_f * ext_m
        new_vel = (state.vel + accel * self.dt) * self.damping * ext_m
        moved_pos = (state.pos + new_vel * self.dt).clamp(0.0, self.bounds)
        hit_wall = (moved_pos <= 0.0) | (moved_pos >= self.bounds)
        new_vel = torch.where(hit_wall, -0.3 * new_vel, new_vel) * ext_m
        new_pos = torch.where(self_m, state.pos, moved_pos * ext_m)

        # 4번째 시간축 갱신 (물리 시뮬레이션 시 전진, 텍스트는 발화 시점 유지; Self는 항상 t=bounds 고정)
        if time_advance != 0.0:
            moved_t = (state.time_t + time_advance).clamp(0.0, self.bounds) * ext_m
            new_time_t = torch.where(self_m, state.time_t, moved_t)
        else:
            new_time_t = state.time_t

        rot_ori = F.normalize(state.orient + self.dt * acc_torque * act_f * ext_m, dim=-1, eps=1e-5)
        new_orient = torch.where(self_m, state.orient, rot_ori * ext_m)

        # Pre-Norm 잔차 + SwiGLU 물리 내부 여기 (어텐션 없이도 깊은 비선형 상태 전이 유지!)
        h_mid = state.h + 0.70 * acc_h * vm_f
        h_n = self.h_norm(h_mid)
        gate_val, up_val = self.h_ffn_in(torch.cat([h_n, state.level_emb], dim=-1)).chunk(2, dim=-1)
        exc = self.h_ffn_out(F.silu(gate_val) * up_val)
        new_h = self.h_out_norm(h_mid + 0.50 * exc * vm_f) * vm_f

        eff_angle = acc_angle * (act_f * ext_m)
        cos_t = torch.cos(eff_angle)
        sin_t = torch.sin(eff_angle)
        re = state.phase[..., 0]
        im = state.phase[..., 1]
        rot_re = re * cos_t - im * sin_t
        rot_im = re * sin_t + im * cos_t
        unit_phase = torch.stack([rot_re, rot_im], dim=-1) * ext_m.unsqueeze(-1)
        new_phase = torch.where(self_m.unsqueeze(-1), state.phase, unit_phase)

        sym_bond = 0.5 * (acc_bond + acc_bond.transpose(1, 2))
        new_bonds = self._apply_valence_cap_bonds(state.bonds, sym_bond, pair_mask)

        raw_drive = self.drive_head(new_h) + acc_int
        if refractory_penalty is not None:
            raw_drive = raw_drive - refractory_penalty
        ext_int, ext_gate, _ = self.firing(raw_drive, state.valid_mask, noise_std=noise_std)
        ones = torch.ones_like(ext_int)
        new_int = torch.where(self_m, ones, ext_int)
        new_gate = torch.where(self_m, ones, ext_gate)
        new_lvl = self.firing.level_embedding(new_int, new_gate)
        homeo_loss = compute_homeostasis_loss(new_int, state.valid_mask, state.self_mask)

        new_emitter = (0.7 * state.emitter + 0.3 * self.update_emitter(new_h)) * vm_f
        new_receptor = (0.7 * state.receptor + 0.3 * self.update_receptor(new_h)) * vm_f
        cand_charge = 0.8 * state.charge + 0.2 * torch.tanh(self.update_charge(new_h))
        new_charge = torch.where(self_m, torch.zeros_like(cand_charge), cand_charge * ext_m)

        next_state = ParticleState(
            pos=new_pos,
            vel=new_vel,
            time_t=new_time_t,
            orient=new_orient,
            intensity=new_int,
            active_gate=new_gate,
            level_emb=new_lvl,
            phase=new_phase,
            charge=new_charge,
            mass=state.mass,
            channel=state.channel,
            emitter=new_emitter,
            receptor=new_receptor,
            h=new_h * vm_f,
            bonds=new_bonds,
            valid_mask=state.valid_mask,
            query_mask=state.query_mask,
            self_mask=state.self_mask,
            faction=state.faction,
            bounds=self.bounds,
            n_registers=state.n_registers,
        )

        name_to_idx = {name: idx for idx, name in enumerate(self.enabled_law_names)}
        zero_col = torch.zeros((B, N), device=device, dtype=dtype)
        zero_view = torch.zeros((B, N, self.law_view_dim), device=device, dtype=dtype)
        slot_names = ("em", "gravity", "signal", self._fourth_slot_name)
        law_slots = torch.stack(
            [
                gates[..., name_to_idx[cname]] if cname in name_to_idx else zero_col
                for cname in slot_names
            ],
            dim=-1,
        )
        # 4대 물리 규칙별 분리 패턴 벡터 (B, N, 64)
        step_law_views = torch.cat(
            [
                self.law_view_projs[cname](rule_h_list[name_to_idx[cname]])
                if cname in name_to_idx
                else zero_view
                for cname in slot_names
            ],
            dim=-1,
        ) * vm_f

        bond_load = new_bonds.sum(dim=-1, keepdim=True)
        force_mag = torch.sqrt((acc_force ** 2).sum(dim=-1, keepdim=True) + 1e-6) / 6.0
        phase_align = next_state.phase_coherence_vs_self()
        step_fp = torch.cat([law_slots, bond_load, force_mag, phase_align], dim=-1) * vm_f

        return next_state, homeo_loss, step_fp, step_law_views

    def forward(
        self,
        state: ParticleState,
        noise_std: float = 0.0,
        steps: Optional[int] = None,
        time_advance: float = 0.0,
        record_trajectory: bool = False,
        external_force: Optional[torch.Tensor] = None,
        refractory_penalty: Optional[torch.Tensor] = None,
        ablate: Optional[str] = None,
        fault_law: Optional[str] = None,
        fault_scale: float = 4.5,
    ) -> Tuple[ParticleState, List[Dict[str, object]], torch.Tensor, torch.Tensor, torch.Tensor]:
        n_steps = self.steps if steps is None else steps
        traj: List[Dict[str, object]] = []
        if record_trajectory:
            traj.append(state.detach_summary(0))

        cur = state
        homeo_acc = state.intensity.sum() * 0.0
        fp_acc = torch.zeros(
            (state.h.size(0), state.h.size(1), 7),
            device=state.h.device,
            dtype=state.h.dtype,
        )
        views_acc = torch.zeros(
            (state.h.size(0), state.h.size(1), self.law_view_dim * 4),
            device=state.h.device,
            dtype=state.h.dtype,
        )
        vac_acc = 0.0
        pk_acc = 0.0
        use_1step_eq = (
            self.training
            and (self.use_1step_deq or self.feedback_mode in ("eq_1step", "hybrid_123"))
            and n_steps > 1
        )
        # DEQ 1-스텝 평형 역전파용 입력 주입 기준 상태 (최종 평형 스텝에서 x_obs 기울기 연결 유지!)
        h_init_anchor = state.h if use_1step_eq else None

        for s_idx in range(n_steps):
            # 외부 CT 역투영 플로우 힘과 불응기는 첫 스텝에 강하게, 이후 부드럽게 감쇠 적용
            decay = 1.0 / float(s_idx + 1)
            ef = (external_force * decay) if external_force is not None else None
            rp = (refractory_penalty * decay) if refractory_penalty is not None else None

            if use_1step_eq and s_idx < n_steps - 1:
                # 1단계 DEQ/Truncated BPTT: 1..(K-1) 스텝은 역전파 그래프 저장 없이 순수 물리 평형 수렴!
                with torch.no_grad():
                    cur, step_homeo, step_fp, step_views = self.step(
                        cur,
                        noise_std=noise_std,
                        time_advance=time_advance,
                        external_force=ef,
                        refractory_penalty=rp,
                        ablate=ablate,
                        fault_law=fault_law,
                        fault_scale=fault_scale,
                    )
            else:
                if use_1step_eq and h_init_anchor is not None:
                    # 최종 평형 스텝 직전: 이전 물리 수렴 상태는 detach하되 초기 관측 입력(h_init_anchor)은
                    # 직통 잔차(DEQ 고정점 x-주입)로 유지해 어댑터 기울기 단절 방지!
                    vm_f = cur.valid_mask.unsqueeze(-1).float()
                    h_eq_in = (cur.h.detach() + 0.15 * (h_init_anchor - h_init_anchor.detach())) * vm_f
                    cur = ParticleState(
                        pos=cur.pos.detach(),
                        vel=cur.vel.detach(),
                        time_t=cur.time_t.detach(),
                        orient=cur.orient.detach(),
                        intensity=cur.intensity.detach(),
                        active_gate=cur.active_gate.detach(),
                        level_emb=cur.level_emb.detach(),
                        phase=cur.phase.detach(),
                        charge=cur.charge.detach(),
                        mass=cur.mass.detach(),
                        channel=cur.channel.detach(),
                        emitter=cur.emitter.detach(),
                        receptor=cur.receptor.detach(),
                        h=h_eq_in,
                        bonds=cur.bonds.detach(),
                        valid_mask=cur.valid_mask,
                        query_mask=cur.query_mask,
                        self_mask=cur.self_mask,
                        faction=cur.faction,
                        bounds=cur.bounds,
                        n_registers=cur.n_registers,
                    )
                cur, step_homeo, step_fp, step_views = self.step(
                    cur,
                    noise_std=noise_std,
                    time_advance=time_advance,
                    external_force=ef,
                    refractory_penalty=rp,
                    ablate=ablate,
                    fault_law=fault_law,
                    fault_scale=fault_scale,
                )
            homeo_acc = homeo_acc + step_homeo
            fp_acc = fp_acc + step_fp
            views_acc = views_acc + step_views
            vac_acc += self.last_wave_vacuum_ratio
            pk_acc += self.last_wave_mean_peak
            if record_trajectory:
                traj.append(cur.detach_summary(0))

        denom = max(1, n_steps)
        self.last_wave_vacuum_ratio = vac_acc / denom
        self.last_wave_mean_peak = pk_acc / denom
        return cur, traj, homeo_acc / denom, fp_acc / denom, views_acc / denom
