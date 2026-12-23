"""Helix v6.0.1: 기하학적 그로킹 진행도 계측기 (Geometric Grokking Progress Measures).

Neel Nanda et al. (ICLR 2023, 'Progress Measures for Grokking via Mechanistic Interpretability')와
Power et al. (OpenAI 2022) 및 Helix의 응집물질 결정 질서도(Q_i)를 통합한 초경량(추가 연산 ~10ms/ep)
자기-진단 센서:
  1. wave_spectral_conc     : 파동장 공명 모드(또는 일반 가중치 1D FFT) 푸리에 에너지 집중도 [0..1]
                              (암기=평탄 백색잡음 -> 이해=소수 주파수 모드 집중)
  2. weight_eff_rank_ratio  : 핵심 학습 가중치 행렬의 SVD 유효 차원 비율 exp(H(s²))/min(m,n) [0..1]
                              (Cleanup 정리 단계에서 암기 회로가 소거되며 저차원 기하 회로로 압축)
  3. atom_simplex_isotropy  : 출력 기억 원자(memory_atoms / head.weight)의 정다면체(ETF Simplex) 기하 대칭도 [0..1]
  4. weight_l2_norm         : 가중치 L2 노름 평균 (Cleanup 에너지 수축 추적)
  5. grokking_phase         : WARMUP -> MEMORIZING -> CIRCUIT_FORMING -> GROKKED 자동 단계 판별
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List

import torch
import torch.nn as nn

from ..engine.wave_field import CompressedGaugeWaveField


def _normalized_concentration(energies: torch.Tensor) -> float:
    """양수 에너지 벡터의 집중도 = 1 - H(p) / log(K) ∈ [0, 1]."""
    k = int(energies.numel())
    if k <= 1:
        return 0.0
    tot = float(energies.sum().item())
    if tot <= 1e-12:
        return 0.0
    p = (energies / tot).clamp(min=1e-12)
    ent = -float((p * torch.log(p)).sum().item())
    return float(max(0.0, min(1.0, 1.0 - ent / math.log(float(k)))))


@torch.no_grad()
def _measure_wave_spectral_concentration(model: nn.Module) -> float:
    """파동장 모드별(또는 일반 모델 선형층 1D FFT) 푸리에 스펙트럼 집중도를 측정한다."""
    concs: List[float] = []
    for mod in model.modules():
        if isinstance(mod, CompressedGaugeWaveField):
            K = mod.n_modes
            ew = mod.emit_proj.weight.detach().float().view(K, 2, -1)
            rw = mod.recv_proj.weight.detach().float().view(K, 2, -1)
            mode_e = (ew ** 2).sum(dim=(1, 2)) + (rw ** 2).sum(dim=(1, 2))
            concs.append(_normalized_concentration(mode_e))
    if concs:
        return sum(concs) / len(concs)

    # 일반 기준선(Multimodal-TF 등): 선형 가중치 행별 1D 실수 FFT 파워 스펙트럼 집중도
    for name, p in model.named_parameters():
        if (not p.requires_grad) or p.ndim != 2 or min(p.shape) < 8:
            continue
        if "emb" in name or "pos" in name:
            continue
        spec = torch.fft.rfft(p.detach().float(), dim=-1)
        power = (spec.real ** 2 + spec.imag ** 2).mean(dim=0)
        if power.numel() > 2:
            concs.append(_normalized_concentration(power[1:]))  # DC 성분 제외 주파수 집중도
        if len(concs) >= 8:
            break
    return (sum(concs) / len(concs)) if concs else 0.0


@torch.no_grad()
def _measure_effective_rank_and_norm(model: nn.Module) -> tuple[float, float]:
    """핵심 2D 학습 가중치 행렬의 평균 SVD 유효 차원 비율과 평균 L2 노름을 측정한다."""
    ratios: List[float] = []
    norms: List[float] = []
    for name, p in model.named_parameters():
        if (not p.requires_grad) or p.ndim != 2:
            continue
        m, n = int(p.shape[0]), int(p.shape[1])
        r_max = min(m, n)
        if r_max < 6 or max(m, n) > 512:
            continue
        w = p.detach().float()
        norms.append(float(torch.linalg.vector_norm(w).item()))
        try:
            sv = torch.linalg.svdvals(w)
            s2 = sv ** 2
            tot = float(s2.sum().item())
            if tot > 1e-12:
                prob = (s2 / tot).clamp(min=1e-12)
                ent = -float((prob * torch.log(prob)).sum().item())
                eff_rank = math.exp(ent)
                ratios.append(min(1.0, eff_rank / float(r_max)))
        except RuntimeError:
            continue
        if len(ratios) >= 24:
            break
    mean_ratio = (sum(ratios) / len(ratios)) if ratios else 0.0
    mean_norm = (sum(norms) / len(norms)) if norms else 0.0
    return mean_ratio, mean_norm


@torch.no_grad()
def _measure_atom_simplex_isotropy(model: nn.Module) -> float:
    """출력 기억 원자(memory_atoms / head.weight)가 좌표 공간에서 정다면체 대칭(ETF Simplex)으로 정렬된 정도."""
    mat = None
    if hasattr(model, "memory_atoms") and isinstance(getattr(model, "memory_atoms"), torch.Tensor):
        mat = getattr(model, "memory_atoms").detach().float()
    elif hasattr(model, "head") and isinstance(getattr(model, "head"), nn.Linear):
        mat = getattr(model, "head").weight.detach().float()
    if mat is None or mat.ndim != 2 or mat.size(0) < 3:
        return 0.0
    C = int(mat.size(0))
    unit = mat / torch.linalg.vector_norm(mat, dim=-1, keepdim=True).clamp(min=1e-6)
    gram = torch.matmul(unit, unit.t())
    eye = torch.eye(C, device=gram.device, dtype=torch.bool)
    off = gram[~eye]
    target_cos = -1.0 / float(C - 1)
    mean_err = float((off - target_cos).abs().mean().item())
    return float(max(0.0, min(1.0, 1.0 - mean_err)))


def classify_grokking_phase(
    train_acc: float,
    val_acc: float,
    crystal_order: float,
    spectral_conc: float,
    chance: float = 1.0 / 6.0,
) -> tuple[int, str]:
    """학습·검증 정확도와 내부 기하 질서도로 현재 인지 발달(그로킹) 단계를 판별한다.

    Returns:
        (phase_id, phase_name):
          0: WARMUP          (기초 감각 정렬 중)
          1: MEMORIZING      (학습 데이터만 외움, 미학습 검증 격차 큼)
          2: CIRCUIT_FORMING (기하 회로 형성 및 일반화 상승 중)
          3: GROKKED         (미학습 신조어 일반화 도약 + 기하 정렬 도달)
    """
    gap = train_acc - val_acc
    if train_acc < chance + 0.15 and val_acc < chance + 0.12:
        return 0, "WARMUP"
    if val_acc >= 0.65 and gap <= 0.18:
        return 3, "GROKKED"
    if gap >= 0.20 and val_acc < 0.50:
        return 1, "MEMORIZING"
    if val_acc >= chance + 0.18 or (crystal_order >= 0.18 and spectral_conc >= 0.04):
        return 2, "CIRCUIT_FORMING"
    return 1, "MEMORIZING"


@torch.no_grad()
def measure_geometric_grokking_state(
    model: nn.Module,
    train_acc: float,
    val_acc: float,
    crystal_order: float = 0.0,
    chance: float = 1.0 / 6.0,
) -> Dict[str, object]:
    """매 에폭 말 호출하는 초경량 기하학적 그로킹 진행도 종합 스냅샷."""
    spec_conc = _measure_wave_spectral_concentration(model)
    eff_rank_ratio, w_l2 = _measure_effective_rank_and_norm(model)
    atom_iso = _measure_atom_simplex_isotropy(model)
    phase_id, phase_name = classify_grokking_phase(
        train_acc=train_acc,
        val_acc=val_acc,
        crystal_order=crystal_order,
        spectral_conc=spec_conc,
        chance=chance,
    )
    return {
        "wave_spectral_conc": round(spec_conc, 4),
        "weight_eff_rank_ratio": round(eff_rank_ratio, 4),
        "weight_l2_norm": round(w_l2, 4),
        "atom_simplex_isotropy": round(atom_iso, 4),
        "mol_crystal_order": round(float(crystal_order), 4),
        "grokking_gap": round(float(train_acc - val_acc), 4),
        "grokking_phase_id": phase_id,
        "grokking_phase": phase_name,
    }


@dataclass
class GrokkingControlAction:
    """SelfAwareGrokkingController가 모델의 기하·일반화 상태를 스스로 감지해 출력하는 제어 행동."""

    mode: str                 # EXPLORE | CLEANUP | CONSOLIDATE | PROTECT
    lr_mult: float            # 기본 학습률 대비 배율
    weight_decay: float       # 암기 회로 정리(Cleanup) 압력
    train_noise_std: float    # 암기 파괴용 학습 입력 약한 잡음 주입 강도
    sparsity_mult: float      # 해마 p_write 희소성(잡담 억제) 배율
    protect_ratchet: bool     # D169 분리 검증 래칫 보호 활성화 여부

    def to_dict(self) -> Dict[str, object]:
        return {
            "mode": self.mode,
            "lr_mult": round(self.lr_mult, 3),
            "weight_decay": round(self.weight_decay, 5),
            "train_noise_std": round(self.train_noise_std, 3),
            "sparsity_mult": round(self.sparsity_mult, 3),
            "protect_ratchet": self.protect_ratchet,
        }


class SelfAwareGrokkingController:
    """Helix v6.0.2: D165 감정=모드 × 기하학적 그로킹 진행도 자기-인식 피드백 컨트롤러.

    모델 스스로 매 에폭 내부 기하 지표(grokking_gap, weight_eff_rank_ratio, mol_crystal_order,
    atom_simplex_isotropy)를 관측하여:
      - EXPLORE     : 초기 감각 정렬 (기본 lr, 기본 wd, 잡음 0)
      - CLEANUP     : 암기(MEMORIZING: train↑ & gap >= 0.14) 감지 -> Weight Decay 3배↑ + 약한 잡음 주입으로
                      암기 회로를 깎아내고 기하학적 계산 회로로의 그로킹 상전이 적극 유도!
      - CONSOLIDATE : 기하 회로 형성 중(CIRCUIT_FORMING) -> 중간 정리 압력 + 희소성 강화
      - PROTECT     : 그로킹 완료(GROKKED: val >= 0.72 & gap <= 0.14) -> 부드러운 미세조정 + D169 분리 검증 래칫 보호!
    """

    def __init__(
        self,
        base_wd: float = 5e-3,
        min_dwell: int = 2,
    ) -> None:
        self.base_wd = float(base_wd)
        self.min_dwell = max(1, int(min_dwell))
        self.mode: str = "EXPLORE"
        self.dwell: int = 0
        self.prev_eff_rank: float = 1.0
        self.mode_history: List[str] = []
        self.n_cleanup_epochs: int = 0
        self.n_protect_epochs: int = 0

    def _action_for(self, mode: str) -> GrokkingControlAction:
        if mode == "CLEANUP":
            return GrokkingControlAction(
                mode="CLEANUP",
                lr_mult=0.85,
                weight_decay=self.base_wd * 3.0,
                train_noise_std=0.12,
                sparsity_mult=1.35,
                protect_ratchet=False,
            )
        if mode == "CONSOLIDATE":
            return GrokkingControlAction(
                mode="CONSOLIDATE",
                lr_mult=0.92,
                weight_decay=self.base_wd * 1.5,
                train_noise_std=0.04,
                sparsity_mult=1.20,
                protect_ratchet=False,
            )
        if mode == "PROTECT":
            return GrokkingControlAction(
                mode="PROTECT",
                lr_mult=0.45,
                weight_decay=self.base_wd * 0.6,
                train_noise_std=0.0,
                sparsity_mult=1.10,
                protect_ratchet=True,
            )
        return GrokkingControlAction(
            mode="EXPLORE",
            lr_mult=1.0,
            weight_decay=self.base_wd,
            train_noise_std=0.0,
            sparsity_mult=1.0,
            protect_ratchet=False,
        )

    def current_action(self) -> GrokkingControlAction:
        return self._action_for(self.mode)

    def step(
        self,
        epoch: int,
        train_acc: float,
        val_acc: float,
        g_probe: Dict[str, object],
    ) -> GrokkingControlAction:
        """에폭 종료 시점의 기하 진행도 스냅샷을 받아 다음 에폭 제어 모드를 자율 결정한다."""
        gap = float(g_probe.get("grokking_gap", train_acc - val_acc))
        eff_rank = float(g_probe.get("weight_eff_rank_ratio", 0.75))
        cryst_q = float(g_probe.get("mol_crystal_order", 0.0))
        phase = str(g_probe.get("grokking_phase", "WARMUP"))

        if epoch <= 2 or phase == "WARMUP":
            target = "EXPLORE"
        elif val_acc >= 0.72 and gap <= 0.14:
            target = "PROTECT"
        elif (train_acc >= 0.62 and gap >= 0.14) or phase == "MEMORIZING":
            target = "CLEANUP"
        elif val_acc >= 0.45 or cryst_q >= 0.14 or eff_rank < self.prev_eff_rank - 0.005:
            target = "CONSOLIDATE"
        else:
            target = "EXPLORE"

        self.prev_eff_rank = eff_rank
        self.dwell += 1
        if target != self.mode and self.dwell >= self.min_dwell:
            self.mode = target
            self.dwell = 0

        self.mode_history.append(self.mode)
        if self.mode == "CLEANUP":
            self.n_cleanup_epochs += 1
        elif self.mode == "PROTECT":
            self.n_protect_epochs += 1
        return self._action_for(self.mode)

    def summary(self) -> Dict[str, object]:
        return {
            "final_mode": self.mode,
            "n_cleanup_epochs": self.n_cleanup_epochs,
            "n_protect_epochs": self.n_protect_epochs,
            "mode_history": list(self.mode_history),
        }
