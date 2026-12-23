"""4차원 시공간 (x, y, z, t) + 3D 방향축(orient) + 고정 Self(나, t=20) 앵커 ParticleState와 공리 점검."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import torch


@dataclass
class ParticleState:
    """20x20x20x20 4차원 시공간 내부 물리 좌표계 안의 N개 점(0번 = 고정 Self 앵커) 상태.

    모든 텐서는 배치 차원 (B, N, ...)을 공유한다.
      - pos         : (B, N, 3)       가시 3D 공간 좌표 [0, bounds] (Self는 [10, 10, 10] 고정)
      - vel         : (B, N, 3)       3D 속도 벡터 (Self는 [0, 0, 0] 고정)
      - time_t      : (B, N, 1)       보이지 않는 4번째 인과 시간축 [0, bounds] (Self는 bounds=20.0 '현재' 고정)
      - orient      : (B, N, 3)       퍼즐/p-오비탈 3D 단위 방향축 (Self는 [1, 0, 0] 고정)
      - intensity   : (B, N, 1)       발화 세기 [0, 1] (0 = 침묵, 비영 = 25단계 다치 발화)
      - active_gate : (B, N, 1)       발화 여부 게이트 (0 또는 1, STE 미분 가능)
      - level_emb   : (B, N, d_lvl)   발화 세기 구간별 다중 의미 기저 표현
      - phase       : (B, N, d_c, 2)  복소 위상/스핀 상태 (Self는 0도=(1, 0) 고정)
      - charge      : (B, N, 1)       전자기 부호 전하 [-1, +1]
      - mass        : (B, N, 1)       중력 질량 (> 0)
      - channel     : (B, N, d_ch)    중성미자형 선택적 채널 벡터
      - emitter     : (B, N, d_sig)   송신(Out) 벡터
      - receptor    : (B, N, d_sig)   수신(In) 벡터
      - h           : (B, N, d_h)     내부 의미 상태 벡터 (Self는 관측자 통합 상태로 진화)
      - bonds       : (B, N, N)       원자가 포화 대칭 희소 결합 행렬 [0, 1]
      - valid_mask  : (B, N)          유효 입자 마스크 (패딩 = False)
      - query_mask  : (B, N)          질문 대상 강조 마스크
      - self_mask   : (B, N)          고정 Self(나) 앵커 마스크 (index 0 = True)
      - faction     : (B, N, 1)       진영 부호 (+1 = Self, -1 = 외부 입력, 0 = 패딩)
      - bounds      : float           좌표계 한 변 및 시간축 크기 (기본 20.0)
    """

    pos: torch.Tensor
    vel: torch.Tensor
    time_t: torch.Tensor
    orient: torch.Tensor
    intensity: torch.Tensor
    active_gate: torch.Tensor
    level_emb: torch.Tensor
    phase: torch.Tensor
    charge: torch.Tensor
    mass: torch.Tensor
    channel: torch.Tensor
    emitter: torch.Tensor
    receptor: torch.Tensor
    h: torch.Tensor
    bonds: torch.Tensor
    valid_mask: torch.Tensor
    query_mask: torch.Tensor
    self_mask: torch.Tensor
    faction: torch.Tensor
    bounds: float = 20.0
    n_registers: int = 0

    @property
    def ext_offset(self) -> int:
        """고정 Self(0번) + 중성 작업대 레지스터(1..n_registers) 다음의 외부 입력 시작 인덱스."""
        return 1 + self.n_registers

    def register_mask(self) -> torch.Tensor:
        """중성 작업대 레지스터 입자(ViT Registers 번역) 마스크 (B, N)."""
        m = torch.zeros_like(self.valid_mask)
        if self.n_registers > 0 and self.valid_mask.size(1) > 1:
            end = min(1 + self.n_registers, self.valid_mask.size(1))
            m[:, 1:end] = self.valid_mask[:, 1:end]
        return m

    def active_mask_f(self) -> torch.Tensor:
        """유효하면서 발화 중인 입자 마스크 (B, N, 1)."""
        return self.valid_mask.unsqueeze(-1).float() * self.active_gate

    def external_mask(self) -> torch.Tensor:
        """고정 Self 앵커를 제외한 유효 외부 입자 마스크 (B, N)."""
        return self.valid_mask & (~self.self_mask)

    def phase_coherence_vs_self(self) -> torch.Tensor:
        """각 입자의 위상이 고정 Self(0도=(1, 0))와 얼마나 정렬(+1)/반전(-1)되었는지 반환 (B, N, 1)."""
        self_phase = self.phase[:, 0:1]
        dot = (self.phase * self_phase).sum(dim=-1)
        return dot.mean(dim=-1, keepdim=True) * self.valid_mask.unsqueeze(-1).float()

    def detach_summary(self, batch_idx: int = 0) -> Dict[str, object]:
        """시각화 및 경량 결과 JSON 저장용 스냅샷 딕셔너리를 반환한다."""
        vm = self.valid_mask[batch_idx].detach().cpu()
        n_valid = int(vm.sum().item())
        bonds_sub = self.bonds[batch_idx][vm][:, vm].detach().cpu()
        self_sub = self.self_mask[batch_idx, vm].detach().cpu()
        int_sub = self.intensity[batch_idx, vm, 0].detach().cpu()
        ext_sub = ~self_sub

        mean_ext_int = float(int_sub[ext_sub].mean().item()) if bool(ext_sub.any()) else 0.0
        mean_bonds = float((bonds_sub > 0.15).float().sum(dim=-1).mean().item()) if n_valid > 0 else 0.0
        phase_vs_self = self.phase_coherence_vs_self()[batch_idx, vm, 0].detach().cpu().tolist()

        return {
            "bounds": self.bounds,
            "n_valid": n_valid,
            "pos": self.pos[batch_idx, vm].detach().cpu().tolist(),
            "time_t": self.time_t[batch_idx, vm, 0].detach().cpu().tolist(),
            "orient": self.orient[batch_idx, vm].detach().cpu().tolist(),
            "intensity": int_sub.tolist(),
            "charge": self.charge[batch_idx, vm, 0].detach().cpu().tolist(),
            "mass": self.mass[batch_idx, vm, 0].detach().cpu().tolist(),
            "bonds": bonds_sub.tolist(),
            "query_mask": self.query_mask[batch_idx, vm].detach().cpu().tolist(),
            "self_mask": self_sub.tolist(),
            "phase_vs_self": phase_vs_self,
            "mean_ext_intensity": round(mean_ext_int, 4),
            "mean_bonds_per_atom": round(mean_bonds, 4),
        }


def check_axioms(state: ParticleState) -> Dict[str, bool]:
    """4차원 시공간 핵심 공리 및 고정 Self(나: [10,10,10], t=20) 무결성을 기계적으로 점검한다."""
    with torch.no_grad():
        finite_ok = all(
            bool(torch.isfinite(t).all().item())
            for t in (
                state.pos,
                state.vel,
                state.time_t,
                state.orient,
                state.intensity,
                state.phase,
                state.charge,
                state.mass,
                state.h,
                state.bonds,
            )
        )
        bounds_ok = bool(
            (state.pos >= -1e-4).all().item()
            and (state.pos <= state.bounds + 1e-4).all().item()
            and (state.time_t >= -1e-4).all().item()
            and (state.time_t <= state.bounds + 1e-4).all().item()
        )
        intensity_ok = bool(
            (state.intensity >= -1e-4).all().item()
            and (state.intensity <= 1.0 + 1e-4).all().item()
        )
        bonds_ok = bool(
            (state.bonds >= -1e-4).all().item()
            and (state.bonds <= 1.0 + 1e-4).all().item()
        )

        pad_mask = ~state.valid_mask
        pad_zero_ok = True
        if bool(pad_mask.any().item()):
            pad_zero_ok = bool((state.intensity[pad_mask].abs() < 1e-5).all().item())

        orient_unit_ok = True
        if bool(state.valid_mask.any().item()):
            o_norms = state.orient[state.valid_mask].norm(dim=-1)
            orient_unit_ok = bool(((o_norms - 1.0).abs() < 1e-3).all().item())

        self_anchor_ok = True
        if bool(state.self_mask.any().item()):
            center = state.bounds * 0.5
            s_pos = state.pos[state.self_mask]
            s_vel = state.vel[state.self_mask]
            s_t = state.time_t[state.self_mask]
            s_ori = state.orient[state.self_mask]
            s_ph = state.phase[state.self_mask]
            s_int = state.intensity[state.self_mask]
            target_ori = torch.tensor([1.0, 0.0, 0.0], device=s_ori.device, dtype=s_ori.dtype)
            self_anchor_ok = bool(
                ((s_pos - center).abs() < 1e-4).all().item()
                and (s_vel.abs() < 1e-4).all().item()
                and ((s_t - state.bounds).abs() < 1e-4).all().item()
                and ((s_ori - target_ori).abs() < 1e-4).all().item()
                and ((s_ph[..., 0] - 1.0).abs() < 1e-4).all().item()
                and (s_ph[..., 1].abs() < 1e-4).all().item()
                and ((s_int - 1.0).abs() < 1e-4).all().item()
            )

        all_ok = (
            finite_ok
            and bounds_ok
            and intensity_ok
            and bonds_ok
            and pad_zero_ok
            and orient_unit_ok
            and self_anchor_ok
        )
        return {
            "finite": finite_ok,
            "in_bounds": bounds_ok,
            "intensity_range": intensity_ok,
            "bonds_range": bonds_ok,
            "pad_silent": pad_zero_ok,
            "orient_unit": orient_unit_ok,
            "self_anchor_fixed": self_anchor_ok,
            "all_ok": all_ok,
        }
