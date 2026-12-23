"""Helix v3.1 하향 분해 -> 기억(D166/D27/D169) -> 블로그 #146 대형 대장 결합 + 예외 이탈 피드백.

보편 학습 원리 (언어 & 3D 물리 공통 적용):
  1. 기존 기억 투영 & 예측 못한 잔차(D110 / 아라 L84):
     - 입력 관측(x_obs)을 활성 기억(핵심 기억 + 래칫 승격된 곁가지 원자)에 먼저 투영해
       이미 설명되는 부분과 설명되지 않은 '놀람 잔차(surprise_res)'를 분리한다.
  2. 하향 분해 (Top-Down Decomposition, D159 소인수분해 + D154 이음 모양):
     - 압축 병목(64D -> 16D 원소 + 8D 이음쇠)으로 분해하고, 인접 결합 친화도(chunk_aff)와
       3D 결합 행렬(B)로 중간 덩어리(Meso-Chunk)를 포착한다.
  3. 역순 상향 재조립 (Bottom-Up Re-Assembly, 0% 라벨 자기지도 손실):
     - 압축 원소 + 덩어리 + 결합 이웃 이음쇠 + 시간축만으로 원본(x_obs.detach())을 복원한다.
  4. 블로그 #146 '가상 대형 대장 + 예외(놀람) 시 개별 이탈' 물리 직결 (D122):
     - v3.0에서 feedback_gate=0에 갇혀 따로 놀던 병목 ③을 근본 해결!
     - 평소(재조립 오차 낮음): 덩어리 입자들은 가상 대형 대장(leader_h, leader_pos)과
       승격된 래칫 덩어리 기억을 따라 한 부대처럼 결속·이동한다(formation_force + leader_pull).
     - 예외·부정·새 개념(재조립 오차 급등): 이탈 게이트(g_solo)가 열려 그 입자만
       대형에서 빠져나와 독립적으로 물리 힘·스핀 반전을 수행한다!
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class DecompReassemblyOutput:
    """하향 분해 -> 대형 대장 결합 + 예외 이탈 + 역순 재조립 산출물 묶음."""

    feedback_delta: torch.Tensor       # (B, N, d_h) 대형 대장 정렬 + 예외 입자 이탈 상태 보정
    formation_force: torch.Tensor      # (B, N, 3) 3D 좌표계에서 덩어리 입자를 대장 자리로 당기는 힘
    reassembly_err_norm: torch.Tensor  # (B, N, 1) 토큰/물체별 재조립 오차 크기
    surprise_norm: torch.Tensor        # (B, N, 1) 기존 기억 대비 예측 못한 놀람 잔차 크기(D110)
    solo_escape_rate: torch.Tensor     # 스칼라: 대형에서 이탈해 독립 행동한 예외 입자 비율
    chunk_aff: torch.Tensor            # (B, max(1, N-1)) 인접 덩어리 결합 친화도
    reassembly_loss: torch.Tensor      # 스칼라: 정답 라벨 0% 자기지도 재조립 손실
    x_reassembled: torch.Tensor        # (B, N, d_h) 역순 재조립된 관측 복원본


class TopDownDecompReassembly(nn.Module):
    """언어 & 3D 물리 공용 하향 분해 <-> 대형 대장 결합(#146) <-> 역순 재조립 엔진."""

    def __init__(
        self,
        d_h: int = 64,
        d_bot: int = 16,
        d_sock: int = 8,
        n_core_atoms: int = 24,
        n_side_slots: int = 12,
    ) -> None:
        super().__init__()
        self.d_h = d_h
        self.d_bot = d_bot
        self.d_sock = d_sock
        self.n_core_atoms = n_core_atoms
        self.n_side_slots = n_side_slots

        # 1) 핵심 원소/규칙 기억 (Core Memory) + 곁가지 후보 버퍼 (D166)
        self.core_keys = nn.Parameter(torch.randn(n_core_atoms, d_h) * (1.0 / math.sqrt(d_h)))
        self.core_vals = nn.Parameter(torch.randn(n_core_atoms, d_h) * (1.0 / math.sqrt(d_h)))
        self.mem_temp = nn.Parameter(torch.tensor(4.0))

        self.register_buffer("side_keys", torch.zeros(n_side_slots, d_h))
        self.register_buffer("side_vals", torch.zeros(n_side_slots, d_h))
        self.register_buffer("side_occupied", torch.zeros(n_side_slots))
        self.register_buffer("side_promoted", torch.zeros(n_side_slots))

        # 2) 하향 분해기: [x_obs(d_h), macro_ctx(d_h)] -> [micro_code(16), socket_code(8)]
        self.decomp_net = nn.Linear(d_h * 2, d_bot + d_sock)
        self.chunk_scorer = nn.Linear(d_sock * 2 + 1, 1)

        # 3) 역순 상향 재조립기: [micro(16), meso(16), socket(8), nbr_socket(8), time_t(1)] -> x_obs(64)
        self.reassemble_net = nn.Sequential(
            nn.Linear(d_bot * 2 + d_sock * 2 + 1, d_h),
            nn.GELU(),
            nn.LayerNorm(d_h),
            nn.Linear(d_h, d_h),
        )

        # 4) 블로그 #146 대형 대장 결합 + 예외(놀람) 이탈 직결 파라미터 (비영 초기값 -> Epoch 1부터 직결!)
        self.solo_proj = nn.Linear(d_h + d_bot, d_h)
        self.formation_alpha = nn.Parameter(torch.tensor(0.35))  # 대형 결속 강도 (0에 갇히지 않음!)
        self.escape_tau = nn.Parameter(torch.tensor(0.55))       # 예외 이탈 놀람 임계치

    def num_promoted_atoms(self) -> int:
        return int((self.side_promoted > 0.5).sum().item())

    def forward(
        self,
        x_obs: torch.Tensor,
        valid_mask: torch.Tensor,
        time_t: torch.Tensor,
        bounds: float = 20.0,
        bonds_ext: Optional[torch.Tensor] = None,
        h_r1: Optional[torch.Tensor] = None,
        pos_ext: Optional[torch.Tensor] = None,
        disable_decomp: bool = False,
    ) -> DecompReassemblyOutput:
        B, N, D = x_obs.shape
        device = x_obs.device
        vm_f = valid_mask.unsqueeze(-1).float()
        valid_cnt = vm_f.sum(dim=1, keepdim=True).clamp(min=1.0)
        inv_sqrt_d = 1.0 / math.sqrt(D)

        if disable_decomp:
            zero_dh = torch.zeros_like(x_obs)
            zero_pos = x_obs.new_zeros((B, N, 3))
            zero_1 = x_obs.new_zeros((B, N, 1))
            zero_aff = x_obs.new_zeros((B, max(1, N - 1)))
            return DecompReassemblyOutput(
                feedback_delta=zero_dh,
                formation_force=zero_pos,
                reassembly_err_norm=zero_1,
                surprise_norm=zero_1,
                solo_escape_rate=x_obs.new_zeros(()),
                chunk_aff=zero_aff,
                reassembly_loss=x_obs.sum() * 0.0,
                x_reassembled=x_obs,
            )

        # === Step 1: 기존 기억(Core + 래칫 승격 Side) 투영 -> 놀람 잔차(D110) ===
        x_norm = F.normalize(x_obs, dim=-1, eps=1e-5)
        temp = self.mem_temp.clamp(1.0, 12.0)

        ck_norm = F.normalize(self.core_keys, dim=-1, eps=1e-5)
        sim_core = torch.matmul(x_norm, ck_norm.t()) * temp

        has_promoted = bool((self.side_promoted > 0.5).any().item())
        if has_promoted:
            sk_norm = F.normalize(self.side_keys, dim=-1, eps=1e-5)
            sim_side = torch.matmul(x_norm, sk_norm.t()) * temp
            prom_m = (self.side_promoted > 0.5).view(1, 1, -1)
            sim_side = sim_side.masked_fill(~prom_m, -1e4)
            all_sim = torch.cat([sim_core, sim_side], dim=-1)
            all_vals = torch.cat([self.core_vals, self.side_vals], dim=0)
            mem_w = torch.softmax(all_sim, dim=-1)
            mem_proj = torch.matmul(mem_w, all_vals) * vm_f
        else:
            mem_w = torch.softmax(sim_core, dim=-1)
            mem_proj = torch.matmul(mem_w, self.core_vals) * vm_f

        surprise_res = (x_obs - mem_proj) * vm_f
        surprise_norm = torch.sqrt((surprise_res ** 2).sum(dim=-1, keepdim=True) + 1e-6) * inv_sqrt_d

        # === Step 2: 하향 분해 (Macro -> Meso 덩어리 -> Micro 원소 + D154 이음쇠) ===
        macro_ctx = (x_obs * vm_f).sum(dim=1, keepdim=True) / valid_cnt
        decomp_raw = self.decomp_net(torch.cat([x_obs, macro_ctx.expand_as(x_obs)], dim=-1)) * vm_f
        micro_code = torch.tanh(decomp_raw[..., : self.d_bot]) * vm_f
        socket_code = torch.tanh(decomp_raw[..., self.d_bot :]) * vm_f

        if N >= 2:
            s_left = socket_code[:, :-1, :]
            s_right = socket_code[:, 1:, :]
            pair_v = (valid_mask[:, :-1] & valid_mask[:, 1:]).float()
            if bonds_ext is not None:
                idx = torch.arange(N - 1, device=device)
                b_adj = bonds_ext[:, idx, idx + 1].unsqueeze(-1)
            else:
                b_adj = x_obs.new_zeros((B, N - 1, 1))
            chunk_aff = torch.sigmoid(
                self.chunk_scorer(torch.cat([s_left, s_right, b_adj], dim=-1)).squeeze(-1)
            ) * pair_v

            w_l = F.pad(chunk_aff, (1, 0), value=0.0).unsqueeze(-1)
            w_r = F.pad(chunk_aff, (0, 1), value=0.0).unsqueeze(-1)
            m_prev = F.pad(micro_code[:, :-1, :], (0, 0, 1, 0), value=0.0)
            m_next = F.pad(micro_code[:, 1:, :], (0, 0, 0, 1), value=0.0)
            meso_code = (micro_code + w_l * m_prev + w_r * m_next) / (1.0 + w_l + w_r)
            meso_code = meso_code * vm_f
        else:
            chunk_aff = x_obs.new_zeros((B, 1))
            w_l = x_obs.new_zeros((B, N, 1))
            w_r = x_obs.new_zeros((B, N, 1))
            meso_code = micro_code

        # === Step 3: 역순 상향 재조립 (0% 정답 라벨 자기지도 오차) ===
        if bonds_ext is not None:
            b_row = bonds_ext / (bonds_ext.sum(dim=-1, keepdim=True) + 1e-4)
            nbr_socket = torch.bmm(b_row, socket_code) * vm_f
        elif N >= 2:
            s_prev = F.pad(socket_code[:, :-1, :], (0, 0, 1, 0), value=0.0)
            s_next = F.pad(socket_code[:, 1:, :], (0, 0, 0, 1), value=0.0)
            nbr_socket = 0.5 * (s_prev + s_next) * vm_f
        else:
            nbr_socket = torch.zeros_like(socket_code)

        t_norm = (time_t / bounds) * vm_f
        reasm_in = torch.cat([micro_code, meso_code, socket_code, nbr_socket, t_norm], dim=-1)
        x_reassembled = self.reassemble_net(reasm_in) * vm_f

        x_target = x_obs.detach()
        reassembly_err = (x_target - x_reassembled) * vm_f
        err_norm = torch.sqrt((reassembly_err ** 2).sum(dim=-1, keepdim=True) + 1e-6) * inv_sqrt_d

        denom = (vm_f.sum() * float(D)).clamp(min=1.0)
        recon_mse = ((x_reassembled - x_target) ** 2 * vm_f).sum() / denom
        mem_mse = ((mem_proj - x_target) ** 2 * vm_f).sum() / denom
        reassembly_loss = recon_mse + 0.15 * mem_mse

        # === Step 4: 블로그 #146 가상 대형 대장 결합 + 예외(놀람) 시 개별 이탈! ===
        h_cur = h_r1 if h_r1 is not None else x_obs

        # (a) 가상 대형 대장(leader_h, leader_pos): 인접 chunk_aff 덩어리 중심 + 3D 결합 이웃 + 승격 기억
        if N >= 2:
            h_prev = F.pad(h_cur[:, :-1, :], (0, 0, 1, 0), value=0.0)
            h_next = F.pad(h_cur[:, 1:, :], (0, 0, 0, 1), value=0.0)
            chunk_leader_h = (h_cur + w_l * h_prev + w_r * h_next) / (1.0 + w_l + w_r)
        else:
            chunk_leader_h = h_cur
        # 승격된 래칫 덩어리 기억(mem_proj)을 대장 벡터에 30% 직접 투영!
        leader_h = (0.70 * chunk_leader_h + 0.30 * mem_proj) * vm_f

        # (b) 예외 이탈 게이트(g_solo): 재조립 오차가 임계치를 넘는 예외/부정/새 개념만 대형 이탈!
        tau = self.escape_tau.clamp(0.15, 1.2)
        g_solo = torch.sigmoid(4.0 * (err_norm - tau)) * vm_f
        g_follow = (1.0 - g_solo) * vm_f
        solo_escape_rate = g_solo.sum() / vm_f.sum().clamp(min=1.0)

        # (c) 대형 추종(leader_h - h_cur) vs 예외 독립 행동(solo_delta)을 비영 alpha로 본체에 직결
        alpha = (0.45 * torch.tanh(self.formation_alpha)).clamp(-0.45, 0.45)
        solo_delta = torch.tanh(
            self.solo_proj(torch.cat([0.5 * (reassembly_err + surprise_res), meso_code], dim=-1))
        )
        feedback_delta = alpha * (g_follow * (leader_h - h_cur) + g_solo * solo_delta) * vm_f

        # (d) 3D 물리 공간 대형 스프링 힘: 같은 덩어리 입자는 가상 대장 위치(leader_pos)로 정렬!
        if pos_ext is not None and N >= 2:
            p_prev = F.pad(pos_ext[:, :-1, :], (0, 0, 1, 0), value=0.0)
            p_next = F.pad(pos_ext[:, 1:, :], (0, 0, 0, 1), value=0.0)
            leader_pos = (pos_ext + w_l * p_prev + w_r * p_next) / (1.0 + w_l + w_r)
            if bonds_ext is not None:
                b_row = bonds_ext / (bonds_ext.sum(dim=-1, keepdim=True) + 1e-4)
                bond_pos = torch.bmm(b_row, pos_ext)
                leader_pos = 0.65 * leader_pos + 0.35 * bond_pos
            formation_force = (0.35 * alpha.abs() * g_follow * (leader_pos - pos_ext)).clamp(-2.5, 2.5) * vm_f
        else:
            formation_force = x_obs.new_zeros((B, N, 3))

        return DecompReassemblyOutput(
            feedback_delta=feedback_delta,
            formation_force=formation_force,
            reassembly_err_norm=err_norm,
            surprise_norm=surprise_norm,
            solo_escape_rate=solo_escape_rate,
            chunk_aff=chunk_aff,
            reassembly_loss=reassembly_loss,
            x_reassembled=x_reassembled,
        )

    @torch.no_grad()
    def stage_candidate_atom(self, proto_vec: torch.Tensor) -> int:
        """발견한 덩어리 후보를 곁가지 버퍼(D166)의 빈 슬롯에 임시 배치하고 슬롯 인덱스를 반환한다."""
        free = (self.side_promoted < 0.5).nonzero(as_tuple=False).view(-1)
        if free.numel() == 0:
            return -1
        vec = proto_vec.detach().to(self.side_keys.device, dtype=self.side_keys.dtype)
        v_norm = F.normalize(vec, dim=-1, eps=1e-5)
        prom_idx = (self.side_promoted > 0.5).nonzero(as_tuple=False).view(-1)
        if prom_idx.numel() > 0:
            sim = torch.matmul(self.side_keys[prom_idx], v_norm)
            if float(sim.max().item()) > 0.96:
                return -1
        slot = int(free[0].item())
        self.side_keys[slot].copy_(v_norm)
        self.side_vals[slot].copy_(vec)
        self.side_occupied[slot] = 1.0
        self.side_promoted[slot] = 1.0
        return slot

    @torch.no_grad()
    def rollback_candidate_atom(self, slot: int) -> None:
        """래칫 게이트(D169) 미통과 시 승격을 되돌리고 곁가지 보류 상태로 전환한다."""
        if 0 <= slot < self.n_side_slots:
            self.side_promoted[slot] = 0.0
