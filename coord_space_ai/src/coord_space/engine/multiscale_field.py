"""Helix v6.0 (Phase 5): 다중 스케일 유효장 응집 (Multi-Scale Effective Field Condensation · 어텐션 0%!).

사용자 핵심 통찰(유효장 이론 + 재규격화):
  "각 층위별로 유효장을 구현하고, 파동의 파고값이 DNA 비율 문턱 이상인 공명 봉우리만
   상위 층위의 입자로 응집(Condensation)해 사용하며, 문턱 이하 잔물결은 진공(0.0)으로 소거한다!"

2단계 구조 (N×N Softmax 0줄!):
  1. Layer-1 -> Layer-2 봉우리 응집기 (PeakCondenser):
     - 문장(한국어 자모 원자)이든 3면도 시각 장면(물체 입자)이든 동일한 3D ParticleState를 받아,
     - 각 입자의 파동-결합 에너지 A_i 가 적응형 진공 문턱 τ = σ(u)·Ā 를 넘긴 공명 봉우리만
       STE로 추출하여 상위 층위(층위 2) 거시 입자 1개 (macro_h, macro_pos, macro_phase, macro_energy)로 응집!
  2. Layer-2 거시 유효 파동장 (MacroEffectiveWaveField):
     - 여러 턴(시각 장면 턴 + 한국어 규칙/수정/취소/질문 턴)에서 응집된 M개의 거시 입자들이
       층위 2 복소 광학 파동장(O(log M) Hillis-Steele 스캔, 어텐션 0%) 위에서 직접 보강·상쇄 간섭!
     - 시각 장면과 언어 규칙이 시간축 t를 가로질러 물리적으로 결합·화합물 전이(Cross-Modal Fusion)를 일으킴!
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .state import ParticleState
from .wave_field import CompressedGaugeWaveField


@dataclass
class CondensedMacroParticle:
    """층위 1 유효장의 문턱 초과 봉우리가 응집해 출현한 층위 2 거시 입자 1개."""

    h: torch.Tensor              # (B, d_h) 응집 거시 의미/화합물 상태
    pos: torch.Tensor            # (B, 3) 응집 3D 무게중심 좌표
    phase: torch.Tensor          # (B, d_c, 2) 응집 복소 위상
    charge: torch.Tensor         # (B, 1) 응집 전하 (모달/극성 부호)
    energy: torch.Tensor         # (B, 1) 문턱 초과 총 공명 에너지
    vacuum_ratio: torch.Tensor   # 스칼라: 문턱 이하 진공 소거 비율


class PeakCondenser(nn.Module):
    """층위 1 입자장 -> DNA 비율 적응형 진공 문턱 초과 봉우리만 층위 2 거시 입자로 응집 (Softmax 0%!)."""

    def __init__(self, d_h: int = 64, d_c: int = 16) -> None:
        super().__init__()
        self.d_h = d_h
        self.d_c = d_c
        # DNA 비율 적응형 응집 문턱 계수: σ(u) ∈ (0.20, 0.80) * mean_amp (초기 ≈ 0.50)
        self.raw_cond_ratio = nn.Parameter(torch.tensor(0.0))
        self.peak_energy_head = nn.Sequential(
            nn.LayerNorm(d_h),
            nn.Linear(d_h, 16),
            nn.GELU(),
            nn.Linear(16, 1),
        )
        self.macro_proj = nn.Sequential(
            nn.LayerNorm(d_h * 2 + 2),
            nn.Linear(d_h * 2 + 2, d_h),
            nn.GELU(),
            nn.Linear(d_h, d_h),
        )
        self.macro_norm = nn.LayerNorm(d_h)
        self.charge_head = nn.Linear(d_h, 1)

    def forward(
        self,
        state: ParticleState,
        turn_valence: torch.Tensor,
        disable_condensation: bool = False,
    ) -> CondensedMacroParticle:
        """state: 층위 1 수렴 입자장 -> 층위 2 거시 입자 1개 (배치 B)."""
        B, N, D = state.h.shape
        device = state.h.device
        dtype = state.h.dtype

        ext_m = state.external_mask()  # (B, N) Self/Register 제외한 실제 관측 입자
        ext_f = ext_m.unsqueeze(-1).float()
        n_valid = ext_f.sum(dim=1, keepdim=True).clamp(min=1.0)  # (B, 1, 1)

        if disable_condensation:
            # Ablation 대조군: 문턱 응집 없이 turn_valence 그대로 통과
            pos_mean = (state.pos * ext_f).sum(dim=1) / n_valid.squeeze(-1)
            ph_mean = (state.phase * ext_f.unsqueeze(-1)).sum(dim=1) / n_valid.squeeze(-1).unsqueeze(-1)
            ph_n = torch.sqrt((ph_mean ** 2).sum(dim=-1, keepdim=True) + 1e-6)
            return CondensedMacroParticle(
                h=turn_valence,
                pos=pos_mean,
                phase=ph_mean / ph_n,
                charge=torch.zeros((B, 1), device=device, dtype=dtype),
                energy=torch.ones((B, 1), device=device, dtype=dtype),
                vacuum_ratio=turn_valence.new_tensor(0.0),
            )

        # 1) 입자별 파동·결합 공명 파고 A_i >= 0 계산 (Softmax 0%!)
        bond_load = state.bonds.sum(dim=-1, keepdim=True)  # (B, N, 1)
        h_mag = torch.sqrt((state.h ** 2).mean(dim=-1, keepdim=True) + 1e-5)
        learned_amp = F.softplus(self.peak_energy_head(state.h))
        amp = (learned_amp * (0.5 + 0.5 * state.intensity) * (1.0 + 0.35 * bond_load) * (0.5 + 0.5 * h_mag)) * ext_f

        # 2) 스케일 적응형 DNA 진공 응집 문턱 τ = ratio * mean(A_i)
        mean_amp = amp.sum(dim=1, keepdim=True) / n_valid  # (B, 1, 1)
        ratio = 0.25 + 0.50 * torch.sigmoid(self.raw_cond_ratio)  # [0.25, 0.75] 안전 유계!
        tau = ratio * mean_amp

        # STE 진공 불감대 컷: 순전파는 A_i <= τ 잔물결을 정확히 0.0으로 소거, 역전파는 부드럽게 통과!
        excess_hard = F.relu(amp - tau)
        excess_soft = F.softplus((amp - tau) * 3.0) / 3.0
        peak_e = (excess_hard + 0.15 * (excess_soft - excess_soft.detach())) * ext_f

        with torch.no_grad():
            is_vac = ((amp <= tau) & ext_m.unsqueeze(-1)).float()
            vac_ratio = is_vac.sum() / ext_f.sum().clamp(min=1.0)

        # 만약 모든 입자가 문턱 근처면 가장 큰 봉우리만 살려 0-나눗셈 방지 (순수 가중 정규화, Softmax 0%!)
        e_sum = peak_e.sum(dim=1, keepdim=True)  # (B, 1, 1)
        safe_e = torch.where(e_sum > 1e-4, peak_e, amp + 1e-4 * ext_f)
        w = safe_e / safe_e.sum(dim=1, keepdim=True).clamp(min=1e-5)  # (B, N, 1)

        cond_h_raw = (w * state.h).sum(dim=1)  # (B, d_h)
        cond_pos = (w * state.pos).sum(dim=1)  # (B, 3)
        cond_ph = (w.unsqueeze(-1) * state.phase).sum(dim=1)  # (B, d_c, 2)
        cond_ph = cond_ph / torch.sqrt((cond_ph ** 2).sum(dim=-1, keepdim=True) + 1e-6)
        cond_energy = torch.tanh(e_sum.squeeze(-1) / n_valid.squeeze(-1).clamp(min=1.0))  # (B, 1)
        peak_ratio = ((amp > tau) & ext_m.unsqueeze(-1)).float().sum(dim=1) / n_valid.squeeze(-1)  # (B, 1)

        # 층위 1 요약(turn_valence) + 문턱 응집 봉우리(cond_h_raw) 잔차 결합
        macro_delta = self.macro_proj(torch.cat([turn_valence, cond_h_raw, cond_energy, peak_ratio], dim=-1))
        macro_h = self.macro_norm(turn_valence + 0.65 * macro_delta)
        macro_charge = torch.tanh(self.charge_head(macro_h))

        return CondensedMacroParticle(
            h=macro_h,
            pos=cond_pos,
            phase=cond_ph,
            charge=macro_charge,
            energy=cond_energy,
            vacuum_ratio=vac_ratio,
        )


class MultiScaleFieldCondenser(nn.Module):
    """층위 1 -> 층위 2 다중 스케일 유효장 통합 엔진 (어텐션 0%, O(log M) 거시 광학 파동장!).

    여러 턴(시각 장면 + 언어 규칙/수정/취소 + 질문)에서 응집된 M개 거시 입자를
    층위 2 유효 파동장(CompressedGaugeWaveField) 위에 올려 시간축 t 간섭·교차 모달 결합을 수행한다!
    """

    def __init__(
        self,
        d_h: int = 64,
        d_c: int = 16,
        macro_modes: int = 12,
        macro_d_mode: int = 6,
        bounds: float = 20.0,
    ) -> None:
        super().__init__()
        self.d_h = d_h
        self.d_c = d_c
        self.bounds = bounds
        self.condenser = PeakCondenser(d_h=d_h, d_c=d_c)
        # 층위 2 거시 유효 파동장 (O(log M) Hillis-Steele 스캔, N×N Softmax 0줄!)
        self.macro_wave = CompressedGaugeWaveField(
            d_h=d_h,
            d_c=d_c,
            n_modes=macro_modes,
            d_mode=macro_d_mode,
        )
        # 모달리티(시각=0, 언어=1, 질문=2) 위상 구분 태그 (3x64 초경량!)
        self.modal_emb = nn.Embedding(3, d_h)
        nn.init.normal_(self.modal_emb.weight, mean=0.0, std=0.08)
        self.out_gate = nn.Parameter(torch.tensor(0.25))
        self.out_norm = nn.LayerNorm(d_h)
        self.last_condense_vacuum: float = 0.0
        self.last_macro_vacuum: float = 0.0

    def condense_single(
        self,
        state: ParticleState,
        turn_valence: torch.Tensor,
        disable_condensation: bool = False,
    ) -> CondensedMacroParticle:
        mp = self.condenser(state, turn_valence, disable_condensation=disable_condensation)
        self.last_condense_vacuum = float(mp.vacuum_ratio.detach().item())
        return mp

    def propagate_macro_sequence(
        self,
        macro_h: torch.Tensor,       # (B, M, d_h)
        macro_pos: torch.Tensor,     # (B, M, 3)
        macro_phase: torch.Tensor,   # (B, M, d_c, 2)
        macro_charge: torch.Tensor,  # (B, M, 1)
        macro_valid: torch.Tensor,   # (B, M) bool
        modal_ids: torch.Tensor,     # (B, M) long (0=vision, 1=text, 2=query)
        disable_macro_field: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """M개 턴의 응집 거시 입자들을 층위 2 유효 파동장 위에서 보강·상쇄 간섭시킨다."""
        if disable_macro_field:
            return macro_h, {"condense_vacuum": self.last_condense_vacuum, "macro_vacuum": 0.0}

        B, M, D = macro_h.shape
        device = macro_h.device
        dtype = macro_h.dtype
        vm_f = macro_valid.unsqueeze(-1).float()

        # Self 앵커 1개([10,10,10], t=bounds)를 앞에 붙여 층위 2 ParticleState 구성
        center = self.bounds * 0.5
        s_h = (macro_h * vm_f).sum(dim=1, keepdim=True) / vm_f.sum(dim=1, keepdim=True).clamp(min=1.0)
        h_in = (macro_h + self.modal_emb(modal_ids.clamp(0, 2))) * vm_f
        h_all = torch.cat([s_h, h_in], dim=1)  # (B, 1+M, D)

        s_pos = torch.full((B, 1, 3), center, device=device, dtype=dtype)
        pos_all = torch.cat([s_pos, macro_pos * vm_f], dim=1)
        vel_all = torch.zeros_like(pos_all)

        t_seq = torch.linspace(1.0, self.bounds - 1.0, M, device=device, dtype=dtype).view(1, M, 1).expand(B, M, 1)
        s_t = torch.full((B, 1, 1), self.bounds, device=device, dtype=dtype)
        time_all = torch.cat([s_t, t_seq * vm_f], dim=1)

        ori_all = torch.zeros_like(pos_all)
        ori_all[..., 0] = 1.0
        int_all = torch.ones((B, 1 + M, 1), device=device, dtype=dtype)
        gate_all = torch.ones_like(int_all)
        lvl_all = torch.zeros((B, 1 + M, 16), device=device, dtype=dtype)

        s_ph = torch.zeros((B, 1, self.d_c, 2), device=device, dtype=dtype)
        s_ph[..., 0] = 1.0
        ph_all = torch.cat([s_ph, macro_phase], dim=1)

        s_chg = torch.zeros((B, 1, 1), device=device, dtype=dtype)
        chg_all = torch.cat([s_chg, macro_charge * vm_f], dim=1)
        mass_all = torch.ones_like(int_all)
        ch_all = torch.zeros((B, 1 + M, 16), device=device, dtype=dtype)
        em_all = torch.zeros((B, 1 + M, 32), device=device, dtype=dtype)
        re_all = torch.zeros((B, 1 + M, 32), device=device, dtype=dtype)
        bonds_all = torch.zeros((B, 1 + M, 1 + M), device=device, dtype=dtype)

        valid_all = torch.cat([torch.ones((B, 1), device=device, dtype=torch.bool), macro_valid], dim=1)
        query_all = torch.zeros((B, 1 + M), device=device, dtype=dtype)
        query_all[:, -1] = 1.0
        self_mask = torch.zeros((B, 1 + M), device=device, dtype=torch.bool)
        self_mask[:, 0] = True
        faction = -valid_all.unsqueeze(-1).float()
        faction[:, 0:1, :] = 1.0

        macro_state = ParticleState(
            pos=pos_all,
            vel=vel_all,
            time_t=time_all,
            orient=ori_all,
            intensity=int_all,
            active_gate=gate_all,
            level_emb=lvl_all,
            phase=ph_all,
            charge=chg_all,
            mass=mass_all,
            channel=ch_all,
            emitter=em_all,
            receptor=re_all,
            h=h_all,
            bonds=bonds_all,
            valid_mask=valid_all,
            query_mask=query_all,
            self_mask=self_mask,
            faction=faction,
            bounds=self.bounds,
            n_registers=0,
        )

        eye = torch.eye(1 + M, dtype=torch.bool, device=device).unsqueeze(0)
        pair_mask = (valid_all.unsqueeze(2) & valid_all.unsqueeze(1)) & (~eye)
        wf_out = self.macro_wave(macro_state, pair_mask=pair_mask)
        self.last_macro_vacuum = float(wf_out.vacuum_ratio.detach().item())

        # 부드러운 잔차 통합 (gate 초기값 0.25 -> 안정적 기울기 개방!)
        g = 0.65 * torch.tanh(self.out_gate)
        delta_m = wf_out.delta_h[:, 1:, :] * vm_f
        fused_h = self.out_norm(macro_h + g * delta_m) * vm_f
        return fused_h, {
            "condense_vacuum": round(self.last_condense_vacuum, 4),
            "macro_vacuum": round(self.last_macro_vacuum, 4),
        }
