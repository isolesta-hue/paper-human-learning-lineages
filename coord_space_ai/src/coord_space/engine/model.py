"""Helix v3.2 (Phase 3-B) 통합 CoordSpaceModel: 241k 정예 코어 + CT 3면도 + 시퀀스 규칙 + 이동·배치 패턴 통합기.

Helix v3.2 (Phase 3-B) 핵심 업그레이드 (v3.1 NH 166 가지치기 + 134개 지식 전수 분석 반영):
  1. 정직한 가지치기: 런타임 TopDownDecompReassembly 기본값 False -> 5대 기관 전원 시너지 241k 코어 동결!
  2. CT 3면도 정사영 플러그인 (TriPlaneCTPlugin): #112 정사영·픽셀 스냅 + Y08 KDE + Y06 div/curl + #101 2D 파동
     + #140 2D 플로우 필드 3D 역투영(Zero-Init 안전 게이트).
  3. 악보/주가 시퀀스 규칙 (SequenceRulePlugin): #132 상대 간격 + 다중 스케일 돌파 + Y32 rFFT + #85 반복 불응기.
  4. 스마트 원자가 슬롯 & 문맥 차폐 (laws.py): #122/#127 Sinkhorn 1:1 비충돌 결합 + #121/#134 O(N) 누적 차폐·윈드 존.
  5. 다층위 패턴 이동·배치 통합기 (PatternMovementIntegrator): [4D물리, CT-XY, CT-ZY, CT-XZ, 시퀀스] 5개 시점을
     #122 슬롯 매칭 / #140 플로우 필드 / #73+#133 발화 토큰·모션 매칭으로 통합·결합하며 공정 대조!
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..jamo import NUM_QUARKS
from .activation import MultiLevelFiring
from .ascii_adapter import AsciiStrokeAdapter, ParticleToAsciiDecoder
from .asic_reader import ASICPatternReader, GlobalWorkspace
from .cognitive_geometry import (
    CoveringFeasibilityGate,
    OrthogonalConceptProjector,
    TopologicalHomologySensor,
)
from .decomp_memory import TopDownDecompReassembly
from .fusion import MetaFusionRule, _logit_confidence_stats
from .hippocampus import HippocampalEpisodicMemory, HippocampalMemoryBank
from .laws import RuleEngine
from .multiscale_field import MultiScaleFieldCondenser
from .pattern_integrator import CelestialMacroLayer, PatternMovementIntegrator
from .quarks import JamoQuarkComposer, JamoQuarkMemory
from .reference import EmbeddingDiffSubstrate
from .resolution import (
    CosineEMACodebookQuantizer,
    DNAVisionPatchAdapter,
    ParticleCodebookQuantizer,
    ParticleToTriPlaneDecoder,
)
from .state import ParticleState
from .triplane import SequenceRulePlugin, TriPlaneCTPlugin


def _fourier_encode_3d(pos_xyz: torch.Tensor, bounds: float = 20.0, n_freqs: int = 3) -> torch.Tensor:
    """3D 좌표 pos_xyz: (B, N, 3)를 다중 주파수 푸리에 고조파 (B, N, 6*n_freqs)로 인코딩 (Spectral Bias 극복)."""
    u = ((pos_xyz / bounds) * 2.0 - 1.0).clamp(-1.0, 1.0)  # [-1, +1]
    feats = []
    for k in range(n_freqs):
        freq = (2.0 ** k) * math.pi
        feats.append(torch.sin(freq * u))
        feats.append(torch.cos(freq * u))
    return torch.cat(feats, dim=-1)


def _apply_rope_phase(base_phase: torch.Tensor, time_t: torch.Tensor, base: float = 100.0) -> torch.Tensor:
    """드브로이 물질파 RoPE 위상 회전: base_phase(B, N, d_c, 2)를 시간축 time_t(B, N, 1)로 복소 회전."""
    d_c = base_phase.size(2)
    device = base_phase.device
    dtype = base_phase.dtype
    idx = torch.arange(0, d_c, device=device, dtype=dtype)
    freqs = torch.exp(-math.log(base) * idx / float(max(1, d_c)))  # (d_c,)
    ang = time_t.to(dtype) * freqs.view(1, 1, d_c)  # (B, N, d_c)
    cos_a = torch.cos(ang)
    sin_a = torch.sin(ang)
    re = base_phase[..., 0]
    im = base_phase[..., 1]
    rot_re = re * cos_a - im * sin_a
    rot_im = re * sin_a + im * cos_a
    return torch.stack([rot_re, rot_im], dim=-1)


def _prepend_self_and_registers(
    pos_ext: torch.Tensor,
    vel_ext: torch.Tensor,
    time_t_ext: torch.Tensor,
    orient_ext: torch.Tensor,
    intensity_ext: torch.Tensor,
    active_gate_ext: torch.Tensor,
    phase_ext: torch.Tensor,
    charge_ext: torch.Tensor,
    mass_ext: torch.Tensor,
    channel_ext: torch.Tensor,
    emitter_ext: torch.Tensor,
    receptor_ext: torch.Tensor,
    h_ext: torch.Tensor,
    valid_ext: torch.Tensor,
    query_ext: torch.Tensor,
    self_h_init: torch.Tensor,
    self_channel_init: torch.Tensor,
    self_emitter_init: torch.Tensor,
    self_receptor_init: torch.Tensor,
    reg_h_init: Optional[torch.Tensor],
    reg_channel_init: Optional[torch.Tensor],
    reg_emitter_init: Optional[torch.Tensor],
    reg_receptor_init: Optional[torch.Tensor],
    firing: MultiLevelFiring,
    bounds: float,
    disable_registers: bool = False,
) -> ParticleState:
    """index 0에 고정 Self(나) 앵커, index 1..R에 이동 가능한 중성 작업대 레지스터 입자를 부착한다."""
    B, N_ext, d_c, _ = phase_ext.shape
    device = pos_ext.device
    dtype = pos_ext.dtype
    center = bounds * 0.5

    # 1) index 0: 고정 Self 앵커 ([10,10,10], t=20.0, phase=0도)
    s_pos = torch.full((B, 1, 3), center, device=device, dtype=dtype)
    s_vel = torch.zeros((B, 1, 3), device=device, dtype=dtype)
    s_time = torch.full((B, 1, 1), bounds, device=device, dtype=dtype)
    s_ori = torch.tensor([1.0, 0.0, 0.0], device=device, dtype=dtype).view(1, 1, 3).expand(B, 1, 3)
    s_int = torch.ones((B, 1, 1), device=device, dtype=dtype)
    s_gate = torch.ones((B, 1, 1), device=device, dtype=dtype)
    s_phase = torch.zeros((B, 1, d_c, 2), device=device, dtype=dtype)
    s_phase[..., 0] = 1.0
    s_charge = torch.zeros((B, 1, 1), device=device, dtype=dtype)
    s_mass = torch.ones((B, 1, 1), device=device, dtype=dtype)
    s_h = self_h_init.view(1, 1, -1).expand(B, 1, -1)
    s_ch = F.normalize(self_channel_init.view(1, 1, -1), dim=-1, eps=1e-5).expand(B, 1, -1)
    s_em = self_emitter_init.view(1, 1, -1).expand(B, 1, -1)
    s_re = self_receptor_init.view(1, 1, -1).expand(B, 1, -1)
    s_valid = torch.ones((B, 1), device=device, dtype=torch.bool)
    s_query = torch.zeros((B, 1), device=device, dtype=dtype)

    # 2) index 1..R: 중성 작업대 레지스터 입자 (ViT Registers 물리 번역: 자유 이동·결합 가능, 중성 전하)
    R = 0 if (disable_registers or reg_h_init is None) else int(reg_h_init.size(0))
    if R > 0:
        assert reg_channel_init is not None and reg_emitter_init is not None and reg_receptor_init is not None
        # Self([10,10,10]) 주변 대칭 배치
        ring_coords = []
        for r_i in range(R):
            ang = 2.0 * math.pi * r_i / float(R)
            ring_coords.append([center + 2.0 * math.cos(ang), center + 2.0 * math.sin(ang), center])
        r_pos = torch.tensor(ring_coords, device=device, dtype=dtype).unsqueeze(0).expand(B, R, 3)
        r_vel = torch.zeros((B, R, 3), device=device, dtype=dtype)
        r_time = torch.full((B, R, 1), bounds, device=device, dtype=dtype)
        r_ori = torch.tensor([1.0, 0.0, 0.0], device=device, dtype=dtype).view(1, 1, 3).expand(B, R, 3)
        r_int = torch.full((B, R, 1), 0.75, device=device, dtype=dtype)
        r_gate = torch.ones((B, R, 1), device=device, dtype=dtype)
        r_phase = torch.zeros((B, R, d_c, 2), device=device, dtype=dtype)
        r_phase[..., 0] = 1.0
        r_charge = torch.zeros((B, R, 1), device=device, dtype=dtype)
        r_mass = torch.ones((B, R, 1), device=device, dtype=dtype)
        r_h = reg_h_init.unsqueeze(0).expand(B, R, -1)
        r_ch = F.normalize(reg_channel_init, dim=-1, eps=1e-5).unsqueeze(0).expand(B, R, -1)
        r_em = reg_emitter_init.unsqueeze(0).expand(B, R, -1)
        r_re = reg_receptor_init.unsqueeze(0).expand(B, R, -1)
        r_valid = torch.ones((B, R), device=device, dtype=torch.bool)
        r_query = torch.zeros((B, R), device=device, dtype=dtype)

        pos = torch.cat([s_pos, r_pos, pos_ext], dim=1)
        vel = torch.cat([s_vel, r_vel, vel_ext], dim=1)
        time_t = torch.cat([s_time, r_time, time_t_ext], dim=1)
        orient = torch.cat([s_ori, r_ori, orient_ext], dim=1)
        intensity = torch.cat([s_int, r_int, intensity_ext], dim=1)
        active_gate = torch.cat([s_gate, r_gate, active_gate_ext], dim=1)
        phase = torch.cat([s_phase, r_phase, phase_ext], dim=1)
        charge = torch.cat([s_charge, r_charge, charge_ext], dim=1)
        mass = torch.cat([s_mass, r_mass, mass_ext], dim=1)
        channel = torch.cat([s_ch, r_ch, channel_ext], dim=1)
        emitter = torch.cat([s_em, r_em, emitter_ext], dim=1)
        receptor = torch.cat([s_re, r_re, receptor_ext], dim=1)
        h = torch.cat([s_h, r_h, h_ext], dim=1)
        valid_mask = torch.cat([s_valid, r_valid, valid_ext], dim=1)
        query_mask = torch.cat([s_query, r_query, query_ext], dim=1)
    else:
        pos = torch.cat([s_pos, pos_ext], dim=1)
        vel = torch.cat([s_vel, vel_ext], dim=1)
        time_t = torch.cat([s_time, time_t_ext], dim=1)
        orient = torch.cat([s_ori, orient_ext], dim=1)
        intensity = torch.cat([s_int, intensity_ext], dim=1)
        active_gate = torch.cat([s_gate, active_gate_ext], dim=1)
        phase = torch.cat([s_phase, phase_ext], dim=1)
        charge = torch.cat([s_charge, charge_ext], dim=1)
        mass = torch.cat([s_mass, mass_ext], dim=1)
        channel = torch.cat([s_ch, channel_ext], dim=1)
        emitter = torch.cat([s_em, emitter_ext], dim=1)
        receptor = torch.cat([s_re, receptor_ext], dim=1)
        h = torch.cat([s_h, h_ext], dim=1)
        valid_mask = torch.cat([s_valid, valid_ext], dim=1)
        query_mask = torch.cat([s_query, query_ext], dim=1)

    level_emb = firing.level_embedding(intensity, active_gate)

    N_tot = 1 + R + N_ext
    self_mask = torch.zeros((B, N_tot), device=device, dtype=torch.bool)
    self_mask[:, 0] = True

    faction = -valid_mask.unsqueeze(-1).float()
    faction[:, 0:1, :] = 1.0
    if R > 0:
        faction[:, 1 : 1 + R, :] = 0.0  # 레지스터는 중성(0) 작업대 진영!
    bonds = torch.zeros((B, N_tot, N_tot), device=device, dtype=dtype)

    return ParticleState(
        pos=pos,
        vel=vel,
        time_t=time_t,
        orient=orient,
        intensity=intensity,
        active_gate=active_gate,
        level_emb=level_emb,
        phase=phase,
        charge=charge,
        mass=mass,
        channel=channel,
        emitter=emitter,
        receptor=receptor,
        h=h,
        bonds=bonds,
        valid_mask=valid_mask,
        query_mask=query_mask,
        self_mask=self_mask,
        faction=faction,
        bounds=bounds,
        n_registers=R,
    )


class TextTokenAdapter(nn.Module):
    """RoPE 물질파 위상 기반 텍스트 외부 관측 인코더 (고정 pos_emb 삭제! -> 길이 외삽 + 위치 불변 덩어리 기억)."""

    def __init__(
        self,
        vocab_size: int,
        d_h: int = 64,
        d_sig: int = 32,
        d_c: int = 16,
        d_ch: int = 16,
        max_len: int = 64,
        bounds: float = 20.0,
        use_jamo_quarks: bool = True,
        max_syllables: int = 6,
        d_q: int = 24,
        d_micro: int = 32,
        freeze_anchor: bool = False,
        topographic_init: bool = True,
        n_registers: int = 3,
    ) -> None:
        super().__init__()
        self.d_h = d_h
        self.d_c = d_c
        self.bounds = bounds
        self.use_jamo_quarks = use_jamo_quarks
        self.n_registers = max(0, n_registers)

        if use_jamo_quarks:
            self.quark_memory = JamoQuarkMemory(
                num_quarks=NUM_QUARKS, d_q=d_q, topographic_init=topographic_init
            )
            self.quark_composer = JamoQuarkComposer(
                quark_memory=self.quark_memory,
                d_h=d_h,
                d_micro=d_micro,
                max_syllables=max_syllables,
                micro_steps=2,
            )
            self.tok_emb = None
        else:
            self.quark_memory = None
            self.quark_composer = None
            self.tok_emb = nn.Embedding(vocab_size, d_h, padding_idx=0)
            if freeze_anchor:
                self.tok_emb.weight.requires_grad_(False)

        # 고정 Self 앵커 초기 상태
        self.self_h_init = nn.Parameter(torch.randn(d_h) * (1.0 / math.sqrt(d_h)))
        self.self_channel_init = nn.Parameter(torch.randn(d_ch) * (1.0 / math.sqrt(d_ch)))
        self.self_emitter_init = nn.Parameter(torch.randn(d_sig) * (1.0 / math.sqrt(d_sig)))
        self.self_receptor_init = nn.Parameter(torch.randn(d_sig) * (1.0 / math.sqrt(d_sig)))

        # 중성 작업대 레지스터 입자(R개) 초기 상태 (ViT Registers 물리 번역)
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

        self.to_xyz = nn.Linear(d_h, 3)
        self.to_orient = nn.Linear(d_h, 3)
        self.to_phase = nn.Linear(d_h, d_c * 2)
        self.to_charge = nn.Linear(d_h, 1)
        self.to_mass = nn.Linear(d_h, 1)
        self.to_channel = nn.Linear(d_h, d_ch)
        self.to_emitter = nn.Linear(d_h, d_sig)
        self.to_receptor = nn.Linear(d_h, d_sig)
        self.to_drive = nn.Linear(d_h, 1)
        nn.init.constant_(self.to_drive.bias, 0.35)

    def encode_external(
        self,
        batch: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, None]:
        token_ids = batch["token_ids"]
        jamo_ids = batch.get("jamo_ids")
        query_mask = batch.get("query_mask")
        B, N = token_ids.shape
        device = token_ids.device

        if self.use_jamo_quarks:
            if jamo_ids is None:
                raise ValueError("use_jamo_quarks=True 모드에서는 batch['jamo_ids']가 필요합니다.")
            valid_ext = (jamo_ids != 0).any(dim=-1).any(dim=-1)
            atom_h = self.quark_composer(jamo_ids)
        else:
            valid_ext = token_ids != 0
            atom_h = self.tok_emb(token_ids)

        vm_f = valid_ext.unsqueeze(-1).float()
        # 고정 pos_emb 완전 삭제 -> 순수 위치 불변 의미 원자 x_obs! (순서는 time_t + RoPE 복소 회전이 담당)
        x_obs = atom_h * vm_f

        seq_t = torch.linspace(1.0, self.bounds - 1.0, N, device=device).view(1, N, 1).expand(B, N, 1)
        time_t_ext = seq_t * vm_f

        if query_mask is None:
            lengths = valid_ext.long().sum(dim=1).clamp(min=1) - 1
            query_ext = torch.zeros((B, N), device=device)
            query_ext[torch.arange(B, device=device), lengths] = 1.0
        else:
            query_ext = query_mask

        return x_obs, valid_ext, query_ext, time_t_ext, None

    def build_internal_state(
        self,
        h_ext: torch.Tensor,
        valid_ext: torch.Tensor,
        query_ext: torch.Tensor,
        time_t_ext: torch.Tensor,
        firing: MultiLevelFiring,
        phys_meta: None = None,
        noise_std: float = 0.0,
        disable_registers: bool = False,
    ) -> ParticleState:
        B, N, _ = h_ext.shape
        device = h_ext.device
        vm_f = valid_ext.unsqueeze(-1).float()

        pos_ext = (torch.sigmoid(self.to_xyz(h_ext)) * (self.bounds - 4.0) + 2.0) * vm_f
        vel_ext = torch.zeros_like(pos_ext)

        raw_ori = self.to_orient(h_ext) + torch.tensor([0.2, 0.0, 0.0], device=device)
        orient_ext = F.normalize(raw_ori, dim=-1, eps=1e-5) * vm_f

        # 드브로이 물질파 RoPE 위상 초기화: 기본 위상에 time_t 복소 회전 적용!
        raw_ph = self.to_phase(h_ext).view(B, N, self.d_c, 2)
        ph_re = 1.0 + 0.2 * torch.tanh(raw_ph[..., 0])
        ph_im = 0.2 * torch.tanh(raw_ph[..., 1])
        base_phase = torch.stack([ph_re, ph_im], dim=-1)
        p_norm = torch.sqrt((base_phase ** 2).sum(dim=-1, keepdim=True) + 1e-6)
        base_phase = base_phase / p_norm
        phase_ext = _apply_rope_phase(base_phase, time_t_ext) * vm_f.unsqueeze(-1)

        charge_ext = torch.tanh(self.to_charge(h_ext)) * vm_f
        mass_ext = (0.3 + 1.9 * torch.sigmoid(self.to_mass(h_ext))) * vm_f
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


class Physics3DAdapter(nn.Module):
    """푸리에 고조파(Spectral Bias 극복) + RoPE 위상 + 중성 레지스터 기반 3D 물리 어댑터."""

    def __init__(
        self,
        num_obj_types: int = 5,
        d_h: int = 64,
        d_sig: int = 32,
        d_c: int = 16,
        d_ch: int = 16,
        bounds: float = 20.0,
        n_registers: int = 3,
    ) -> None:
        super().__init__()
        self.d_c = d_c
        self.bounds = bounds
        self.n_registers = max(0, n_registers)
        self.type_emb = nn.Embedding(num_obj_types, d_h, padding_idx=0)
        # 기본 10D(pos3+vel3+props4) + 3D 좌표 3대역 푸리에 고조파(18D) = 28D!
        self.feat_proj = nn.Linear(28, d_h)
        self.fuse = nn.Sequential(nn.Linear(d_h * 2, d_h), nn.GELU(), nn.Linear(d_h, d_h))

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
        self.to_channel = nn.Linear(d_h, d_ch)
        self.to_emitter = nn.Linear(d_h, d_sig)
        self.to_receptor = nn.Linear(d_h, d_sig)
        self.to_drive = nn.Linear(d_h, 1)
        nn.init.constant_(self.to_drive.bias, 0.35)

    def encode_external(
        self,
        batch: Dict[str, torch.Tensor],
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    ]:
        type_ids = batch["type_ids"]
        pos_xyz = batch["pos_xyz"]
        vel_xyz = batch["vel_xyz"]
        props = batch["props"]

        valid_ext = type_ids != 0
        vm_f = valid_ext.unsqueeze(-1).float()
        fourier_pos = _fourier_encode_3d(pos_xyz, bounds=self.bounds, n_freqs=3)  # (B, N, 18)
        cont = torch.cat([pos_xyz / self.bounds, vel_xyz / 5.0, props, fourier_pos], dim=-1)  # (B, N, 28)
        x_obs = self.fuse(torch.cat([self.type_emb(type_ids), self.feat_proj(cont)], dim=-1)) * vm_f
        query_ext = props[..., 3] * valid_ext.float()
        time_t_ext = torch.zeros((type_ids.size(0), type_ids.size(1), 1), device=type_ids.device, dtype=pos_xyz.dtype)
        return x_obs, valid_ext, query_ext, time_t_ext, (pos_xyz, vel_xyz, props)

    def build_internal_state(
        self,
        h_ext: torch.Tensor,
        valid_ext: torch.Tensor,
        query_ext: torch.Tensor,
        time_t_ext: torch.Tensor,
        firing: MultiLevelFiring,
        phys_meta: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
        noise_std: float = 0.0,
        disable_registers: bool = False,
    ) -> ParticleState:
        assert phys_meta is not None
        pos_xyz, vel_xyz, props = phys_meta
        B, N, _ = h_ext.shape
        device = h_ext.device
        vm_f = valid_ext.unsqueeze(-1).float()

        pos_ext = pos_xyz.clamp(0.0, self.bounds) * vm_f
        vel_ext = vel_xyz * vm_f
        mass_ext = props[..., 0:1].clamp(min=0.2, max=3.0) * vm_f

        raw_ori = self.to_orient(h_ext) + 0.5 * vel_ext + torch.tensor([0.1, 0.0, 0.0], device=device)
        orient_ext = F.normalize(raw_ori, dim=-1, eps=1e-5) * vm_f

        raw_ph = self.to_phase(h_ext).view(B, N, self.d_c, 2)
        ph_re = 1.0 + 0.2 * torch.tanh(raw_ph[..., 0])
        ph_im = 0.2 * torch.tanh(raw_ph[..., 1])
        phase_ext = torch.stack([ph_re, ph_im], dim=-1)
        p_norm = torch.sqrt((phase_ext ** 2).sum(dim=-1, keepdim=True) + 1e-6)
        phase_ext = (phase_ext / p_norm) * vm_f.unsqueeze(-1)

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


class CoordSpaceModel(nn.Module):
    """Helix v4.5 (Phase 4.5-A): 253k 정예 코어 + 양방향 3면도 변환 + 바이오넷 1/96 DG 해마 원샷 기억 엔진."""

    def __init__(
        self,
        modality: str,
        num_classes: int,
        vocab_size: int = 128,
        num_obj_types: int = 5,
        max_len: int = 64,
        d_h: int = 64,
        d_sig: int = 32,
        d_c: int = 16,
        d_ch: int = 16,
        level_dim: int = 16,
        firing_mode: str = "multilevel_25",
        enabled_laws: Sequence[str] = ("em", "gravity", "signal", "wave_field"),
        steps: int = 6,
        feedback_rounds: int = 2,
        use_physics_space: bool = True,
        use_embedding_space: bool = False,
        use_workspace_broadcast: bool = True,
        use_decomp_reassembly: bool = False,
        use_triplane: bool = True,
        use_seq_rule: bool = True,
        integrator_mode: str = "slot_matching",
        use_sinkhorn_slots: bool = True,
        use_context_shield: bool = True,
        use_codebook: bool = True,
        use_hippocampus: Optional[bool] = None,
        use_codec_ca1: bool = False,
        use_multiscale_field: Optional[bool] = None,
        use_cognitive_geometry: Optional[bool] = None,
        use_raft_quorum: Optional[bool] = None,
        view_dropout: float = 0.20,
        topographic_init: bool = True,
        n_registers: int = 3,
        fusion_mode: str = "utility_poe",
        bounds: float = 20.0,
        valence_k: int = 3,
        use_jamo_quarks: bool = True,
        max_syllables: int = 6,
        freeze_anchor: bool = False,
    ) -> None:
        super().__init__()
        if not use_physics_space and not use_embedding_space:
            raise ValueError("use_physics_space와 use_embedding_space 중 최소 하나는 True여야 합니다.")

        self.modality = modality
        self.d_h = d_h
        self.bounds = bounds
        self.total_steps = max(1, steps)
        self.feedback_rounds = max(1, feedback_rounds)
        self.use_physics_space = use_physics_space
        self.use_embedding_space = use_embedding_space
        self.use_workspace_broadcast = (
            use_workspace_broadcast and (self.feedback_rounds > 1) and use_physics_space and use_embedding_space
        )
        self.use_decomp_reassembly = use_decomp_reassembly
        self.use_triplane = use_triplane and use_physics_space
        self.use_seq_rule = use_seq_rule and use_physics_space
        self.integrator_mode = integrator_mode
        self.use_sinkhorn_slots = use_sinkhorn_slots
        self.use_context_shield = use_context_shield
        self.use_codebook = use_codebook
        self.use_hippocampus = (
            (modality in ("episodic", "multimodal")) if use_hippocampus is None else bool(use_hippocampus)
        )
        self.use_codec_ca1 = bool(use_codec_ca1)
        self.use_multiscale_field = (
            (modality in ("multimodal", "ascii_multimodal")) if use_multiscale_field is None else bool(use_multiscale_field)
        )
        self.use_cognitive_geometry = (
            (modality == "ascii_multimodal") if use_cognitive_geometry is None else bool(use_cognitive_geometry)
        )
        self.use_raft_quorum = (
            (modality == "ascii_multimodal") if use_raft_quorum is None else bool(use_raft_quorum)
        )
        self.topographic_init = topographic_init
        self.n_registers = max(0, n_registers)
        self.fusion_mode = fusion_mode
        self.use_jamo_quarks = use_jamo_quarks if modality in ("text", "episodic", "multimodal", "ascii_multimodal") else False

        # 1) 간결한 외부 관측 경계 어댑터 (텍스트/에피소드 / 3D 물리 / 시각 / Phase 5 통합 멀티모달 / Phase 5-B 아스키!)
        self.predict_views = False
        self.vision_adapter: Optional[DNAVisionPatchAdapter] = None
        self.ascii_adapter: Optional[AsciiStrokeAdapter] = None
        self.ascii_decoder: Optional[ParticleToAsciiDecoder] = None
        self.ascii_vq: Optional[CosineEMACodebookQuantizer] = None
        if modality in ("text", "episodic", "multimodal", "ascii_multimodal"):
            self.adapter = TextTokenAdapter(
                vocab_size=vocab_size,
                d_h=d_h,
                d_sig=d_sig,
                d_c=d_c,
                d_ch=d_ch,
                max_len=max_len,
                bounds=bounds,
                use_jamo_quarks=use_jamo_quarks,
                max_syllables=max_syllables,
                freeze_anchor=freeze_anchor,
                topographic_init=topographic_init,
                n_registers=self.n_registers,
            )
            self.predict_pos = False
            if modality == "multimodal":
                # Phase 5: 3면도 도트 시각 어댑터 + D17 시각 복원기 (동일 3D 파동장·분자 본체 공유!)
                self.vision_adapter = DNAVisionPatchAdapter(
                    in_channels=7,
                    n_objects=4,
                    grid_size=10,
                    d_h=d_h,
                    d_sig=d_sig,
                    d_c=d_c,
                    d_ch=d_ch,
                    bounds=bounds,
                    n_registers=self.n_registers,
                    view_dropout=view_dropout,
                )
                self.predict_views = True
            elif modality == "ascii_multimodal":
                # Phase 5-B: 공백 진공 절삭 24x24 아스키 어댑터 + 4D VQ 압축 점 -> 24x24 아스키 복원기!
                self.ascii_adapter = AsciiStrokeAdapter(
                    n_particles=16,
                    d_h=d_h,
                    d_sig=d_sig,
                    d_c=d_c,
                    d_ch=d_ch,
                    bounds=bounds,
                    n_registers=self.n_registers,
                )
                self.ascii_decoder = ParticleToAsciiDecoder(d_h=d_h, grid_size=24)
                self.ascii_vq = CosineEMACodebookQuantizer(d_h=d_h, n_codes=16, beta_commit=0.25)
        elif modality == "physics":
            self.adapter = Physics3DAdapter(
                num_obj_types=num_obj_types,
                d_h=d_h,
                d_sig=d_sig,
                d_c=d_c,
                d_ch=d_ch,
                bounds=bounds,
                n_registers=self.n_registers,
            )
            self.predict_pos = True
        elif modality == "vision":
            self.adapter = DNAVisionPatchAdapter(
                in_channels=7,
                n_objects=4,
                grid_size=10,
                d_h=d_h,
                d_sig=d_sig,
                d_c=d_c,
                d_ch=d_ch,
                bounds=bounds,
                n_registers=self.n_registers,
                view_dropout=view_dropout,
            )
            self.predict_pos = True
            self.predict_views = True
        else:
            raise ValueError(f"지원하지 않는 modality: {modality}")

        # 2) 기판 1: 4D 시공간 입자물리 작업좌표계 + 4요소 임시 ASIC 지문 판독·기억기
        steps_per_round = max(1, self.total_steps // self.feedback_rounds)
        if use_physics_space:
            self.engine: Optional[RuleEngine] = RuleEngine(
                d_h=d_h,
                d_sig=d_sig,
                d_c=d_c,
                d_ch=d_ch,
                level_dim=level_dim,
                firing_mode=firing_mode,
                enabled_laws=enabled_laws,
                steps=steps_per_round,
                bounds=bounds,
                valence_k=valence_k,
                use_sinkhorn_slots=use_sinkhorn_slots,
                use_context_shield=use_context_shield,
                use_raft_quorum=self.use_raft_quorum,
            )
            self.asic_reader: Optional[ASICPatternReader] = ASICPatternReader(
                d_h=d_h, level_dim=level_dim, law_view_dim=64, n_prototypes=32
            )
            # Phase 3-B v3.2.1 초경량 플러그인: CT 3면도(~3.8k) + 시퀀스(~5.1k) + 층위 2 천체 판단 좌표계(~1.4k)
            self.triplane: Optional[TriPlaneCTPlugin] = (
                TriPlaneCTPlugin(d_h=d_h, grid_size=8, hidden_ch=16) if self.use_triplane else None
            )
            self.seq_rule: Optional[SequenceRulePlugin] = (
                SequenceRulePlugin(d_h=d_h) if self.use_seq_rule else None
            )
            self.pattern_integrator: Optional[CelestialMacroLayer] = (
                CelestialMacroLayer(
                    d_h=d_h,
                    n_views=5,
                    n_slots=max(1, self.n_registers) if self.n_registers > 0 else 3,
                    top_k_tokens=3,
                    mode=integrator_mode,
                    gate_init=0.15,
                )
                if (self.use_triplane or self.use_seq_rule)
                else None
            )
            if self.feedback_rounds > 1:
                self.phys_to_obs_pred: Optional[nn.Linear] = nn.Linear(d_h, d_h)
                self.obs_err_inject: Optional[nn.Linear] = nn.Linear(d_h * 2, d_h)
                self.obs_err_norm: Optional[nn.LayerNorm] = nn.LayerNorm(d_h)
                self.self_bc_norm: Optional[nn.LayerNorm] = nn.LayerNorm(d_h)
            else:
                self.phys_to_obs_pred = None
                self.obs_err_inject = None
                self.obs_err_norm = None
                self.self_bc_norm = None
            self._standalone_firing: Optional[MultiLevelFiring] = None
        else:
            self.engine = None
            self.asic_reader = None
            self.triplane = None
            self.seq_rule = None
            self.pattern_integrator = None
            self.phys_to_obs_pred = None
            self.obs_err_inject = None
            self.obs_err_norm = None
            self.self_bc_norm = None
            self._standalone_firing = MultiLevelFiring(mode=firing_mode, num_levels=25, level_dim=level_dim)

        # 3) 기판 2: 독립 임베딩 공간 + RoPE 시간 인과 차분 어텐션 + 중성 레지스터
        if use_embedding_space:
            self.emb_substrate: Optional[EmbeddingDiffSubstrate] = EmbeddingDiffSubstrate(
                d_h=d_h, n_heads=4, n_steps=2, n_registers=self.n_registers
            )
        else:
            self.emb_substrate = None

        # 4) 전역 작업공간 공용 게시판 (호이겐스 진자 동기화 D174 + Zero-Init 게이트)
        self.workspace: Optional[GlobalWorkspace] = (
            GlobalWorkspace(d_h=d_h) if self.use_workspace_broadcast else None
        )

        # 4.5) 하향 분해 -> 기억(D166/D27/D169) -> 블로그 #146 대형 대장 결합 + 예외 이탈
        self.decomp_memory: Optional[TopDownDecompReassembly] = (
            TopDownDecompReassembly(d_h=d_h, d_bot=16, d_sock=8, n_core_atoms=24, n_side_slots=12)
            if self.use_decomp_reassembly
            else None
        )

        # 4.6) Helix v5.1.1 / v5.2 해마 원샷 에피소드 기억 (바이오넷 1/96 Top-1 DG + LSM + D188/D190/D22 + 선택적 CA1 코덱)
        self.hippocampus: Optional[HippocampalEpisodicMemory] = (
            HippocampalEpisodicMemory(
                d_h=d_h, n_scopes=3, n_codes=32, dg_blocks=16, dg_width=96, use_codec_ca1=self.use_codec_ca1
            )
            if self.use_hippocampus
            else None
        )

        # 4.7) Helix v6.0 (Phase 5): 다중 스케일 유효장 응집 (층위 1 봉우리 -> 층위 2 거시 파동장, 어텐션 0%!)
        self.multiscale_field: Optional[MultiScaleFieldCondenser] = (
            MultiScaleFieldCondenser(d_h=d_h, d_c=d_c, macro_modes=12, macro_d_mode=6, bounds=bounds)
            if self.use_multiscale_field
            else None
        )
        if modality == "multimodal":
            self.mm_turn_fuse: Optional[nn.Sequential] = nn.Sequential(
                nn.LayerNorm(d_h * 2),
                nn.Linear(d_h * 2, d_h),
                nn.GELU(),
                nn.Linear(d_h, d_h),
            )
            self.mm_turn_norm: Optional[nn.LayerNorm] = nn.LayerNorm(d_h)
            self.mm_vis_gate = nn.Parameter(torch.tensor(0.85))
        else:
            self.mm_turn_fuse = None
            self.mm_turn_norm = None
            self.mm_vis_gate = None

        # 4.8) Helix v6.1.1 (Phase 5-B): 3대 기하·위상·거시 커버링 메커니즘 + D22 그림판/글판 범위 라우터 (Softmax 0%!)
        if self.use_cognitive_geometry:
            self.covering_gate: Optional[CoveringFeasibilityGate] = CoveringFeasibilityGate(
                d_h=d_h, n_tiles=16, top_k=2
            )
            self.ortho_projector: Optional[OrthogonalConceptProjector] = OrthogonalConceptProjector(
                d_h=d_h, n_nuisance_dims=4
            )
            self.topo_sensor: Optional[TopologicalHomologySensor] = TopologicalHomologySensor(
                d_h=d_h, grid_size=24
            )
            self.ascii_scope_head: Optional[nn.Sequential] = nn.Sequential(
                nn.LayerNorm(d_h),
                nn.Linear(d_h, 24),
                nn.GELU(),
                nn.Linear(24, 2),
            )
            self.ascii_vis_norm: Optional[nn.LayerNorm] = nn.LayerNorm(d_h)
            self.ascii_txt_align: Optional[nn.Linear] = nn.Linear(d_h, d_h)
        else:
            self.covering_gate = None
            self.ortho_projector = None
            self.topo_sensor = None
            self.ascii_scope_head = None
            self.ascii_vis_norm = None
            self.ascii_txt_align = None

        # 5) 상위 통합 규칙 (기본: 블로그 #156 초경량 응답 곡선 Utility-PoE!) + 공용 기억 원자 공간
        self.meta_fusion = MetaFusionRule(
            d_h=d_h,
            fp_phys_dim=14,
            fp_emb_dim=4,
            ver_dim=4,
            mode=fusion_mode,
        )
        self.memory_atoms = nn.Parameter(torch.randn(num_classes, d_h) * (1.0 / math.sqrt(d_h)))
        self.bias_phys = nn.Parameter(torch.zeros(num_classes))
        self.bias_emb = nn.Parameter(torch.zeros(num_classes))
        self.memory_bias = nn.Parameter(torch.zeros(num_classes))
        self.num_classes = num_classes
        self.feedback_mode: str = "full_bptt"
        self.use_local_firewall: bool = False
        self.use_1step_deq: bool = False
        self.local_sensory_head: Optional[nn.Linear] = None
        self.local_phys_head: Optional[nn.Linear] = None
        self.local_phys_pos_head: Optional[nn.Linear] = None

        if self.predict_views:
            self.view_decoder: Optional[ParticleToTriPlaneDecoder] = ParticleToTriPlaneDecoder(
                d_h=d_h, n_objects=4, grid_size=10, bounds=bounds, n_codes=32
            )
            self.pos_delta_head = None
        elif self.predict_pos:
            self.view_decoder = None
            self.pos_delta_head = nn.Sequential(
                nn.Linear(d_h + 3, d_h),
                nn.GELU(),
                nn.Linear(d_h, 3),
            )
        else:
            self.view_decoder = None
            self.pos_delta_head = None

    def set_feedback_mode(self, mode: str) -> None:
        """피드백 학습 모드 전환: full_bptt | eq_1step | local_pc | eqprop_0bp | hybrid_123."""
        valid_modes = ("full_bptt", "eq_1step", "local_pc", "eqprop_0bp", "hybrid_123")
        if mode not in valid_modes:
            raise ValueError(f"지원하지 않는 feedback_mode: {mode}")
        self.feedback_mode = mode
        self.use_local_firewall = mode in ("local_pc", "eqprop_0bp", "hybrid_123")
        self.use_1step_deq = mode in ("eq_1step", "hybrid_123")
        if self.engine is not None:
            self.engine.feedback_mode = mode
            self.engine.use_1step_deq = self.use_1step_deq
            # 3단계(eqprop_0bp): 물리 엔진(RuleEngine) 전체의 역전파를 원천 차단 (requires_grad=False)!
            eng_grad = mode != "eqprop_0bp"
            for p in self.engine.parameters():
                p.requires_grad_(eng_grad)
        if self.use_local_firewall:
            dev = self.memory_atoms.device
            if self.local_sensory_head is None:
                self.local_sensory_head = nn.Linear(self.d_h, self.num_classes).to(dev)
            if self.local_phys_head is None:
                self.local_phys_head = nn.Linear(self.d_h, self.num_classes).to(dev)
            if self.predict_pos and self.local_phys_pos_head is None:
                self.local_phys_pos_head = nn.Linear(self.d_h + 3, 3).to(dev)

    def run_stage_m0(
        self,
        device: torch.device,
        unique_jamo_ids: Optional[torch.Tensor] = None,
        steps_a: int = 250,
        steps_b: int = 220,
        freeze_quarks: bool = True,
        freeze_composer: bool = False,
    ) -> Optional[Dict[str, float]]:
        """Stage M0a(지형 초기화 + 자모 100%) + Stage M0b(조합 단어 + 한글 옹알이 직교 기억 지도, 정답 라벨 0%)."""
        if self.modality in ("text", "episodic", "multimodal", "ascii_multimodal") and isinstance(self.adapter, TextTokenAdapter):
            if self.adapter.quark_memory is not None and self.adapter.quark_composer is not None:
                info = self.adapter.quark_memory.run_stage_m0(
                    device=device, steps=steps_a, freeze_after=freeze_quarks
                )
                if unique_jamo_ids is not None and unique_jamo_ids.numel() > 0:
                    m0b = self.adapter.quark_composer.run_stage_m0b_words(
                        unique_jamo_ids=unique_jamo_ids,
                        device=device,
                        steps=steps_b,
                        n_babble=64 if self.modality in ("episodic", "multimodal", "ascii_multimodal") else 0,
                        freeze_after=freeze_composer,
                    )
                    info.update(m0b)
                return info
        return None

    def _read_and_integrate_phys(
        self,
        state: ParticleState,
        phys_fp: torch.Tensor,
        disc_norm_ext: torch.Tensor,
        law_views: torch.Tensor,
        disable_path_topo: bool,
        disable_triplane: bool,
        disable_seq_rule: bool,
        disable_integrator: bool,
        prev_views: Optional[torch.Tensor],
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Dict[str, torch.Tensor],
    ]:
        """4D 물리 ASIC 판독 + CT 3면도 + 시퀀스 규칙 + 이동·배치 다층위 패턴 통합."""
        assert self.asic_reader is not None
        z_phys, fp_phys, v_phys, query_pos = self.asic_reader(
            state,
            phys_fp,
            disc_norm_ext,
            law_views=law_views,
            disable_path_topo=disable_path_topo,
        )
        B = z_phys.size(0)
        z_zero = torch.zeros_like(z_phys)
        flow_force: Optional[torch.Tensor] = None
        ref_penalty: Optional[torch.Tensor] = None
        div_curl_mean = z_phys.new_zeros((B, 1))

        if self.triplane is not None:
            tp_out = self.triplane(state, disable_triplane=disable_triplane)
            z_xy, z_zy, z_xz = tp_out.z_xy, tp_out.z_zy, tp_out.z_xz
            flow_force = tp_out.flow_force_3d
            div_curl_mean = tp_out.div_curl_stats.mean(dim=-1, keepdim=True)
        else:
            z_xy = z_zy = z_xz = z_zero

        if self.seq_rule is not None:
            z_seq, ref_penalty = self.seq_rule(state, disable_seq_rule=disable_seq_rule)
        else:
            z_seq = z_zero

        next_views = prev_views
        diag: Dict[str, torch.Tensor] = {
            "int_gate": z_phys.new_zeros((B, 1)),
            "int_metric": z_phys.new_zeros((B, 1)),
            "triplane_div_curl": div_curl_mean,
        }
        if self.pattern_integrator is not None:
            reg_slots = (
                state.h[:, 1 : 1 + state.n_registers]
                if (state.n_registers > 0 and state.h.size(1) >= 1 + state.n_registers)
                else None
            )
            z_phys, next_views, int_d = self.pattern_integrator(
                z_phys=z_phys,
                z_xy=z_xy,
                z_zy=z_zy,
                z_xz=z_xz,
                z_seq=z_seq,
                reg_slots=reg_slots,
                prev_views=prev_views,
                disable_integrator=disable_integrator,
            )
            diag["int_gate"] = int_d["int_gate"]
            diag["int_metric"] = int_d["int_metric"]

        return z_phys, fp_phys, v_phys, query_pos, flow_force, ref_penalty, next_views, diag

    def set_hippo_vq_active(self, active: bool) -> None:
        """Task E VQ Warmup 제어: 초반 연속 워밍업 후 코사인 EMA 5비트 VQ 코드북을 활성화한다."""
        if self.hippocampus is not None:
            self.hippocampus.vq_active = bool(active)

    def _forward_single_turn(
        self,
        batch: Dict[str, torch.Tensor],
        noise_std: float = 0.0,
        record_trajectory: bool = False,
        ablate: Optional[str] = None,
        return_turn_extras: bool = False,
        max_rounds: Optional[int] = None,
        fault_law: Optional[str] = None,
        fault_scale: float = 4.5,
    ) -> Dict[str, object]:
        # === Stage 0: 외부 관측 경계 (위치 불변 x_obs + 4번째 시간축 t) ===
        x_obs, valid_ext, query_ext, time_t_ext, phys_meta = self.adapter.encode_external(batch)
        valid_ext_f = valid_ext.unsqueeze(-1).float()
        x_for_emb = (x_obs + torch.randn_like(x_obs) * noise_std) if (noise_std > 0.0 and not self.use_physics_space) else x_obs

        # Phase 5-C / Step 2: Block 0(감각 어댑터) -> Block 1(물리 엔진) 전역 역전파 방화벽(.detach())!
        use_local_fw = self.training and self.use_local_firewall
        use_r1_nograd = self.training and self.use_1step_deq and (self.feedback_rounds > 1)
        local_sensory_logits: Optional[torch.Tensor] = None
        b0_pool: Optional[torch.Tensor] = None
        if use_local_fw:
            q_w = query_ext.unsqueeze(-1)
            q_sum = q_w.sum(dim=1, keepdim=True)
            b0_pool = torch.where(
                q_sum > 1e-4,
                (x_obs * q_w).sum(dim=1, keepdim=True) / q_sum.clamp(min=1e-4),
                (x_obs * valid_ext_f).sum(dim=1, keepdim=True) / valid_ext_f.sum(dim=1, keepdim=True).clamp(min=1.0),
            ).squeeze(1)
            if self.local_sensory_head is not None:
                local_sensory_logits = self.local_sensory_head(b0_pool)
        x_obs_b1 = x_obs.detach() if use_local_fw else x_obs

        steps_per_round = max(1, self.total_steps // self.feedback_rounds)
        t_adv = (self.bounds / float(self.total_steps)) if self.modality in ("physics", "vision") else 0.0
        disable_path_topo = ablate == "no_path_topo"
        disable_decomp = ablate == "no_decomp"
        disable_registers = ablate == "no_registers"
        disable_triplane = ablate == "no_triplane"
        disable_seq_rule = ablate == "no_seq_rule"
        disable_integrator = ablate == "no_integrator"
        disable_codebook = (ablate == "no_codebook") or (not self.use_codebook)
        ws_enabled = (self.workspace is not None) and (ablate != "no_workspace")

        traj_all = []
        aux_acc = x_obs.sum() * 0.0
        disc_norm_ext = x_obs.new_zeros((x_obs.size(0), x_obs.size(1), 1))
        ws_agree = x_obs.new_zeros((x_obs.size(0), 1))

        # === Stage 1: 1차 인식 (기판 1 & 기판 2 완전 분리 병렬 실행) ===
        state: Optional[ParticleState] = None
        phys_fp_acc: Optional[torch.Tensor] = None
        law_views_acc: Optional[torch.Tensor] = None
        z_phys_1: Optional[torch.Tensor] = None
        fp_phys: Optional[torch.Tensor] = None
        v_phys: Optional[torch.Tensor] = None
        query_pos: Optional[torch.Tensor] = None
        triplane_force: Optional[torch.Tensor] = None
        refractory_penalty: Optional[torch.Tensor] = None
        prev_pattern_views: Optional[torch.Tensor] = None
        int_diag: Dict[str, torch.Tensor] = {
            "int_gate": x_obs.new_zeros((x_obs.size(0), 1)),
            "int_metric": x_obs.new_zeros((x_obs.size(0), 1)),
            "triplane_div_curl": x_obs.new_zeros((x_obs.size(0), 1)),
        }

        if self.use_physics_space:
            assert self.engine is not None and self.asic_reader is not None
            if use_r1_nograd:
                # 1단계 DEQ/Truncated BPTT: Round 1 전체를 no_grad() 물리 수렴으로 실행!
                with torch.no_grad():
                    state = self.adapter.build_internal_state(
                        h_ext=x_obs_b1,
                        valid_ext=valid_ext,
                        query_ext=query_ext,
                        time_t_ext=time_t_ext,
                        firing=self.engine.firing,
                        phys_meta=phys_meta,
                        noise_std=noise_std,
                        disable_registers=disable_registers,
                    )
                    state, traj1, aux1, fp1, views1 = self.engine(
                        state,
                        noise_std=noise_std,
                        steps=steps_per_round,
                        time_advance=t_adv,
                        record_trajectory=record_trajectory,
                        ablate=ablate,
                        fault_law=fault_law,
                        fault_scale=fault_scale,
                    )
            else:
                state = self.adapter.build_internal_state(
                    h_ext=x_obs_b1,
                    valid_ext=valid_ext,
                    query_ext=query_ext,
                    time_t_ext=time_t_ext,
                    firing=self.engine.firing,
                    phys_meta=phys_meta,
                    noise_std=noise_std,
                    disable_registers=disable_registers,
                )
                state, traj1, aux1, fp1, views1 = self.engine(
                    state,
                    noise_std=noise_std,
                    steps=steps_per_round,
                    time_advance=t_adv,
                    record_trajectory=record_trajectory,
                    ablate=ablate,
                    fault_law=fault_law,
                    fault_scale=fault_scale,
                )
            traj_all.extend(traj1)
            aux_acc = aux_acc + aux1
            phys_fp_acc = fp1
            law_views_acc = views1
            (
                z_phys_1,
                fp_phys,
                v_phys,
                query_pos,
                triplane_force,
                refractory_penalty,
                prev_pattern_views,
                int_diag,
            ) = self._read_and_integrate_phys(
                state=state,
                phys_fp=fp1,
                disc_norm_ext=disc_norm_ext,
                law_views=views1,
                disable_path_topo=disable_path_topo,
                disable_triplane=disable_triplane,
                disable_seq_rule=disable_seq_rule,
                disable_integrator=disable_integrator,
                prev_views=None,
            )

        h_emb: Optional[torch.Tensor] = None
        prev_h_emb: Optional[torch.Tensor] = None
        valid_emb_full: Optional[torch.Tensor] = None
        query_emb_full: Optional[torch.Tensor] = None
        time_emb_full: Optional[torch.Tensor] = None
        n_reg_emb: int = 0
        fp_emb_acc: Optional[torch.Tensor] = None
        z_emb_1: Optional[torch.Tensor] = None
        fp_emb: Optional[torch.Tensor] = None
        v_emb: Optional[torch.Tensor] = None

        if self.use_embedding_space:
            assert self.emb_substrate is not None
            h_in_0, valid_emb_full, query_emb_full, time_emb_full, n_reg_emb = self.emb_substrate.prepend_registers(
                x_for_emb,
                valid_ext,
                query_ext,
                time_t_ext,
                bounds=self.bounds,
                disable_registers=disable_registers,
            )
            prev_h_emb = h_in_0
            h_emb, fp_e1 = self.emb_substrate.step_once(
                h_in_0, valid_emb_full, time_t=time_emb_full, bounds=self.bounds
            )
            fp_emb_acc = fp_e1
            emb_out_1 = self.emb_substrate.summarize(
                h_emb, prev_h_emb, fp_e1, valid_emb_full, query_emb_full, n_reg=n_reg_emb
            )
            z_emb_1 = emb_out_1.z_emb
            fp_emb = emb_out_1.fingerprint
            v_emb = emb_out_1.verifier_feat

        # === Stage 1.5: 하향 분해 -> 블로그 #146 대형 대장 결합 + 예외(놀람) 이탈 피드백 ===
        decomp_fb = torch.zeros_like(x_obs)
        formation_force = x_obs.new_zeros((x_obs.size(0), x_obs.size(1), 3))
        reassembly_loss = x_obs.sum() * 0.0
        reassembly_err_mean = x_obs.new_zeros(())
        surprise_mean = x_obs.new_zeros(())
        solo_escape_rate = x_obs.new_zeros(())
        chunk_aff_out: Optional[torch.Tensor] = None

        if self.decomp_memory is not None:
            if state is not None:
                off = state.ext_offset
                bonds_ext = state.bonds[:, off:, off:]
                h_r1_ext = state.h[:, off:]
                pos_r1_ext = state.pos[:, off:]
            else:
                bonds_ext = None
                h_r1_ext = h_emb[:, n_reg_emb:] if h_emb is not None else x_obs
                pos_r1_ext = None
            d_out = self.decomp_memory(
                x_obs=x_obs,
                valid_mask=valid_ext,
                time_t=time_t_ext,
                bounds=self.bounds,
                bonds_ext=bonds_ext,
                h_r1=h_r1_ext,
                pos_ext=pos_r1_ext,
                disable_decomp=disable_decomp,
            )
            decomp_fb = d_out.feedback_delta
            formation_force = d_out.formation_force
            reassembly_loss = d_out.reassembly_loss
            reassembly_err_mean = d_out.reassembly_err_norm.mean()
            surprise_mean = d_out.surprise_norm.mean()
            solo_escape_rate = d_out.solo_escape_rate
            chunk_aff_out = d_out.chunk_aff

        # === Stage 2: 호이겐스 0-초기화 작업공간(D174) 방송 -> 각 기판 독립 2차 사고 ===
        z_phys = z_phys_1
        z_emb = z_emb_1
        inv_sqrt_dh = 1.0 / math.sqrt(self.d_h)

        n_rounds = self.feedback_rounds if max_rounds is None else max(1, min(self.feedback_rounds, int(max_rounds)))
        for r_idx in range(1, n_rounds):
            bc_phys: Optional[torch.Tensor] = None
            bc_emb: Optional[torch.Tensor] = None
            if ws_enabled:
                assert self.workspace is not None
                with torch.no_grad():
                    conf_p1 = (
                        _logit_confidence_stats(torch.matmul(z_phys, self.memory_atoms.t()) + self.bias_phys)[1]
                        if z_phys is not None
                        else None
                    )
                    conf_e1 = (
                        _logit_confidence_stats(torch.matmul(z_emb, self.memory_atoms.t()) + self.bias_emb)[1]
                        if z_emb is not None
                        else None
                    )
                bc_phys, bc_emb, ws_agree = self.workspace(z_phys, z_emb, conf_p1, conf_e1)

            # 기판 1 (4D 물리) 독립 2차 사고: 관측 잔차 + #146 대형 대장 힘/상태 보정 + 호이겐스 방송
            if self.use_physics_space:
                assert state is not None and self.engine is not None and self.asic_reader is not None
                assert self.phys_to_obs_pred is not None and self.obs_err_inject is not None
                assert self.obs_err_norm is not None and self.self_bc_norm is not None
                assert phys_fp_acc is not None and law_views_acc is not None

                off = state.ext_offset
                h_int_ext = state.h[:, off:]
                x_pred = self.phys_to_obs_pred(h_int_ext) * valid_ext_f
                discrepancy = (x_obs_b1 - x_pred) * valid_ext_f
                disc_norm_ext = torch.sqrt((discrepancy ** 2).sum(dim=-1, keepdim=True) + 1e-6) * inv_sqrt_dh

                inj = self.obs_err_inject(torch.cat([h_int_ext, discrepancy], dim=-1))
                if bc_phys is not None:
                    new_prefix_h = self.self_bc_norm(state.h[:, :off] + bc_phys.unsqueeze(1))
                    new_h_ext = (
                        self.obs_err_norm(h_int_ext + 0.35 * inj + decomp_fb + 0.35 * bc_phys.unsqueeze(1))
                        * valid_ext_f
                    )
                else:
                    new_prefix_h = state.h[:, :off]
                    new_h_ext = self.obs_err_norm(h_int_ext + 0.40 * inj + decomp_fb) * valid_ext_f

                # 블로그 #146: 대형 대장 스프링 힘(formation_force)을 실제 3D 좌표에 반영 (Self/레지스터 유지)
                moved_ext_pos = (state.pos[:, off:] + formation_force).clamp(0.0, self.bounds) * valid_ext_f
                new_pos = torch.cat([state.pos[:, :off], moved_ext_pos], dim=1)

                state = ParticleState(
                    pos=new_pos,
                    vel=state.vel,
                    time_t=state.time_t,
                    orient=state.orient,
                    intensity=state.intensity,
                    active_gate=state.active_gate,
                    level_emb=state.level_emb,
                    phase=state.phase,
                    charge=state.charge,
                    mass=state.mass,
                    channel=state.channel,
                    emitter=state.emitter,
                    receptor=state.receptor,
                    h=torch.cat([new_prefix_h, new_h_ext], dim=1),
                    bonds=state.bonds,
                    valid_mask=state.valid_mask,
                    query_mask=state.query_mask,
                    self_mask=state.self_mask,
                    faction=state.faction,
                    bounds=state.bounds,
                    n_registers=state.n_registers,
                )
                state, traj_r, aux_r, fp_r, views_r = self.engine(
                    state,
                    noise_std=noise_std,
                    steps=steps_per_round,
                    time_advance=t_adv,
                    record_trajectory=record_trajectory,
                    external_force=triplane_force,
                    refractory_penalty=refractory_penalty,
                    ablate=ablate,
                    fault_law=fault_law,
                    fault_scale=fault_scale,
                )
                traj_all.extend(traj_r)
                aux_acc = aux_acc + aux_r
                phys_fp_acc = phys_fp_acc + fp_r
                law_views_acc = law_views_acc + views_r
                (
                    z_phys,
                    fp_phys,
                    v_phys,
                    query_pos,
                    triplane_force,
                    refractory_penalty,
                    prev_pattern_views,
                    int_diag,
                ) = self._read_and_integrate_phys(
                    state=state,
                    phys_fp=phys_fp_acc / float(r_idx + 1),
                    disc_norm_ext=disc_norm_ext,
                    law_views=law_views_acc / float(r_idx + 1),
                    disable_path_topo=disable_path_topo,
                    disable_triplane=disable_triplane,
                    disable_seq_rule=disable_seq_rule,
                    disable_integrator=disable_integrator,
                    prev_views=prev_pattern_views,
                )

            # 기판 2 (RoPE 임베딩 차분 + 레지스터) 독립 2차 사고
            if self.use_embedding_space:
                assert (
                    self.emb_substrate is not None
                    and h_emb is not None
                    and valid_emb_full is not None
                    and query_emb_full is not None
                    and time_emb_full is not None
                    and fp_emb_acc is not None
                )
                prev_h_emb = h_emb
                if n_reg_emb > 0:
                    fb_full = torch.cat(
                        [h_emb.new_zeros((h_emb.size(0), n_reg_emb, self.d_h)), 0.5 * decomp_fb],
                        dim=1,
                    )
                else:
                    fb_full = 0.5 * decomp_fb
                h_fb = (h_emb + fb_full) * valid_emb_full.unsqueeze(-1).float()
                h_in = (
                    self.emb_substrate.receive_broadcast(h_fb, bc_emb, valid_emb_full)
                    if bc_emb is not None
                    else h_fb
                )
                h_emb, fp_er = self.emb_substrate.step_once(
                    h_in, valid_emb_full, time_t=time_emb_full, bounds=self.bounds
                )
                fp_emb_acc = fp_emb_acc + fp_er
                emb_out_r = self.emb_substrate.summarize(
                    h_emb, prev_h_emb, fp_emb_acc / float(r_idx + 1), valid_emb_full, query_emb_full, n_reg=n_reg_emb
                )
                z_emb = emb_out_r.z_emb
                fp_emb = emb_out_r.fingerprint
                v_emb = emb_out_r.verifier_feat

        aux_loss = aux_acc / float(self.feedback_rounds) if self.use_physics_space else aux_acc

        # Phase 5-C Firewall 2: Block 1(물리 엔진) -> Block 2(출력 판독/통합기) 전역 역전파 단절!
        local_phys_logits: Optional[torch.Tensor] = None
        local_phys_pos: Optional[torch.Tensor] = None
        if use_local_fw and z_phys is not None:
            if self.local_phys_head is not None:
                local_phys_logits = self.local_phys_head(z_phys)
            if self.predict_pos and self.local_phys_pos_head is not None and query_pos is not None:
                local_phys_pos = (query_pos + self.local_phys_pos_head(torch.cat([z_phys, query_pos / self.bounds], dim=-1))).clamp(0.0, self.bounds)
            z_phys_b2 = z_phys.detach()
            fp_phys_b2 = fp_phys.detach() if fp_phys is not None else None
            v_phys_b2 = v_phys.detach() if v_phys is not None else None
        else:
            z_phys_b2 = z_phys
            fp_phys_b2 = fp_phys
            v_phys_b2 = v_phys

        # === Stage 3: 각 기판 독립 판단 로짓 + 블로그 #156 Utility-PoE 상위 통합 ===
        logits_phys = (
            torch.matmul(z_phys_b2, self.memory_atoms.t()) + self.bias_phys if z_phys_b2 is not None else None
        )
        logits_emb = (
            torch.matmul(z_emb, self.memory_atoms.t()) + self.bias_emb if z_emb is not None else None
        )

        valence, poe_logits, poe_weight, fusion_diag = self.meta_fusion(
            z_phys=z_phys_b2,
            fp_phys=fp_phys_b2,
            v_phys=v_phys_b2,
            logits_phys=logits_phys,
            z_emb=z_emb,
            fp_emb=fp_emb,
            v_emb=v_emb,
            logits_emb=logits_emb,
        )
        res_logits = torch.matmul(valence, self.memory_atoms.t()) + self.memory_bias
        if poe_logits is not None and poe_weight > 0.0:
            logits = (1.0 - poe_weight) * res_logits + poe_weight * poe_logits
        else:
            logits = res_logits

        # NH 166 부품 제거 탐침(추론 시 단일 기판 차단)
        if ablate == "no_phys" and logits_emb is not None:
            logits = logits_emb
        elif ablate == "no_emb" and logits_phys is not None:
            logits = logits_phys

        out: Dict[str, object] = {
            "logits": logits,
            "valence": valence,
            "aux_loss": aux_loss,
            "reassembly_loss": reassembly_loss,
            "reassembly_err": reassembly_err_mean,
            "surprise_mean": surprise_mean,
            "solo_escape_rate": solo_escape_rate,
            "feedback_discrepancy": disc_norm_ext.mean(),
            "ws_agree": ws_agree.mean(),
            "fusion_trust_phys": fusion_diag["trust_phys"].mean(),
            "fusion_trust_emb": fusion_diag["trust_emb"].mean(),
            "fusion_wave_agree": fusion_diag["wave_agree"].mean(),
            "integrator_gate": int_diag["int_gate"].mean(),
            "integrator_metric": int_diag["int_metric"].mean(),
            "triplane_div_curl": int_diag["triplane_div_curl"].mean(),
            "wave_vacuum_ratio": x_obs.new_tensor(
                self.engine.last_wave_vacuum_ratio if self.engine is not None else 0.0
            ),
            "wave_mean_peak": x_obs.new_tensor(
                self.engine.last_wave_mean_peak if self.engine is not None else 0.0
            ),
            "trajectory": traj_all,
        }
        if local_sensory_logits is not None:
            out["local_sensory_logits"] = local_sensory_logits
        if local_phys_logits is not None:
            out["local_phys_logits"] = local_phys_logits
        if local_phys_pos is not None:
            out["local_phys_pos"] = local_phys_pos
        if use_local_fw and b0_pool is not None:
            out["_b0_pool"] = b0_pool
        if use_local_fw and z_phys is not None:
            out["_b1_z_phys"] = z_phys
        if chunk_aff_out is not None:
            out["chunk_aff"] = chunk_aff_out
        if logits_phys is not None:
            out["logits_phys"] = logits_phys
        if logits_emb is not None:
            out["logits_emb"] = logits_emb
        if state is not None:
            out["state"] = state
        if query_pos is not None:
            out["query_pos"] = query_pos

        if self.modality == "vision" and self.predict_views and self.view_decoder is not None:
            assert phys_meta is not None
            init_pos = phys_meta[0]  # (B, 4, 3) 3면 교차 역투영으로 복원된 초기 3D 좌표
            if state is not None:
                v_out = self.view_decoder(
                    init_pos=init_pos,
                    final_state=state,
                    valence=valence,
                    disable_codebook=disable_codebook,
                )
            else:
                # 임베딩 단독 대조군용 fallback: h_emb 외부 토큰에서 직접 복원
                assert h_emb is not None
                fake_state = ParticleState(
                    pos=init_pos,
                    vel=torch.zeros_like(init_pos),
                    time_t=time_t_ext,
                    orient=torch.zeros_like(init_pos),
                    intensity=torch.ones((init_pos.size(0), init_pos.size(1), 1), device=init_pos.device),
                    active_gate=torch.ones((init_pos.size(0), init_pos.size(1), 1), device=init_pos.device),
                    level_emb=torch.zeros((init_pos.size(0), init_pos.size(1), 16), device=init_pos.device),
                    phase=torch.zeros((init_pos.size(0), init_pos.size(1), 16, 2), device=init_pos.device),
                    charge=torch.zeros((init_pos.size(0), init_pos.size(1), 1), device=init_pos.device),
                    mass=torch.ones((init_pos.size(0), init_pos.size(1), 1), device=init_pos.device),
                    channel=torch.zeros((init_pos.size(0), init_pos.size(1), 16), device=init_pos.device),
                    emitter=torch.zeros((init_pos.size(0), init_pos.size(1), 32), device=init_pos.device),
                    receptor=torch.zeros((init_pos.size(0), init_pos.size(1), 32), device=init_pos.device),
                    h=h_emb[:, n_reg_emb:],
                    bonds=torch.zeros((init_pos.size(0), init_pos.size(1), init_pos.size(1)), device=init_pos.device),
                    valid_mask=valid_ext,
                    query_mask=query_ext,
                    self_mask=torch.zeros_like(valid_ext),
                    faction=-valid_ext.unsqueeze(-1).float(),
                    bounds=self.bounds,
                    n_registers=-1,  # ext_offset = 0
                )
                v_out = self.view_decoder(
                    init_pos=init_pos,
                    final_state=fake_state,
                    valence=valence,
                    disable_codebook=disable_codebook,
                )
            out["recon_init_views"] = v_out["recon_init_views"]
            out["pred_future_views"] = v_out["pred_future_views"]
            out["pred_pos"] = v_out["pred_pos"]
            out["vq_loss"] = v_out["vq_loss"]
            out["codebook_perplexity"] = v_out["codebook_perplexity"]
            out["code_ids"] = v_out["code_ids"]
        elif self.predict_pos and self.pos_delta_head is not None:
            if query_pos is None:
                assert phys_meta is not None
                pos_xyz = phys_meta[0]
                qm_e = query_ext.unsqueeze(-1)
                query_pos = (qm_e * pos_xyz).sum(dim=1) / qm_e.sum(dim=1).clamp(min=1e-4)
            delta_xyz = self.pos_delta_head(torch.cat([valence, query_pos / self.bounds], dim=-1)) * self.bounds
            out["pred_pos"] = (query_pos + delta_xyz).clamp(0.0, self.bounds)

        if return_turn_extras:
            h_phys_ext = state.h[:, state.ext_offset :] if state is not None else None
            h_emb_ext = h_emb[:, n_reg_emb:] if h_emb is not None else None
            if ablate == "no_phys" and h_emb_ext is not None:
                h_ctx = h_emb_ext
                turn_val = z_emb if z_emb is not None else valence
            elif ablate == "no_emb" and h_phys_ext is not None:
                h_ctx = h_phys_ext
                turn_val = z_phys if z_phys is not None else valence
            elif h_phys_ext is not None and h_emb_ext is not None:
                h_ctx = 0.5 * (h_phys_ext + h_emb_ext)
                turn_val = valence
            else:
                h_ctx = h_phys_ext if h_phys_ext is not None else (h_emb_ext if h_emb_ext is not None else x_obs)
                turn_val = valence
            out["_x_obs"] = x_obs
            out["_valid_ext"] = valid_ext
            out["_h_ctx"] = h_ctx
            out["_turn_valence"] = turn_val
            out["_z_phys"] = z_phys
            out["_z_emb"] = z_emb
        return out

    def _forward_episodic_batch(
        self,
        batch: Dict[str, torch.Tensor],
        noise_std: float = 0.0,
        record_trajectory: bool = False,
        ablate: Optional[str] = None,
    ) -> Dict[str, object]:
        """Task E 종단간 에피소드 기억 순전파: 지원 턴(M개) -> 해마 1/96 DG + VQ + D22/D188/D190 -> 질문 회상."""
        assert self.hippocampus is not None
        sup_tok = batch["support_token_ids"]    # (B, M, L_s)
        sup_jamo = batch["support_jamo_ids"]    # (B, M, L_s, S, 3)
        sup_valid = batch["support_valid"]      # (B, M)
        qry_tok = batch["query_token_ids"]      # (B, L_q)
        qry_jamo = batch["query_jamo_ids"]      # (B, L_q, S, 3)
        B, M, L_s = sup_tok.shape

        sup_batch = {
            "token_ids": sup_tok.reshape(B * M, L_s),
            "jamo_ids": sup_jamo.reshape(B * M, L_s, sup_jamo.size(3), sup_jamo.size(4)),
        }
        qry_batch = {
            "token_ids": qry_tok,
            "jamo_ids": qry_jamo,
        }

        # v5.1.1/v5.2 대칭 정렬: 지원 턴(쓰기)과 질문 턴(읽기) 모두 동일한 feedback_rounds 파동장 공간에서 인코딩!
        sup_out = self._forward_single_turn(
            sup_batch,
            noise_std=noise_std,
            record_trajectory=False,
            ablate=ablate,
            return_turn_extras=True,
        )
        qry_out = self._forward_single_turn(
            qry_batch, noise_std=noise_std, record_trajectory=record_trajectory, ablate=ablate, return_turn_extras=True
        )

        disable_codebook = (ablate == "no_codebook") or (not self.use_codebook)
        sup_enc = self.hippocampus.encode_turn(
            x_obs=sup_out["_x_obs"],
            h_ctx=sup_out["_h_ctx"],
            valid_ext=sup_out["_valid_ext"],
            valence=sup_out["_turn_valence"],
            disable_codebook=disable_codebook,
        )
        qry_enc = self.hippocampus.encode_turn(
            x_obs=qry_out["_x_obs"],
            h_ctx=qry_out["_h_ctx"],
            valid_ext=qry_out["_valid_ext"],
            valence=qry_out["_turn_valence"],
            disable_codebook=disable_codebook,
        )

        hippo_out = self.hippocampus.forward_episode(
            sup_enc=sup_enc,
            qry_enc=qry_enc,
            support_valid=sup_valid,
            valence_q=qry_out["_turn_valence"],
            batch_size=B,
            n_support=M,
            disable_hippocampus=(ablate == "no_hippocampus"),
            disable_scope_tag=(ablate == "no_scope_tag"),
            disable_cancel_reconsol=(ablate == "no_cancel_reconsol"),
            dense_key_no_dg=(ablate == "dense_key_no_dg"),
        )

        z_out = hippo_out["z_out"]
        z_delta = z_out - qry_out["_turn_valence"]
        z_phys_q = qry_out.get("_z_phys")
        z_emb_q = qry_out.get("_z_emb")

        logits_phys = (
            torch.matmul(z_phys_q + z_delta, self.memory_atoms.t()) + self.bias_phys
            if z_phys_q is not None
            else None
        )
        logits_emb = (
            torch.matmul(z_emb_q + z_delta, self.memory_atoms.t()) + self.bias_emb
            if z_emb_q is not None
            else None
        )
        logits = torch.matmul(z_out, self.memory_atoms.t()) + self.memory_bias
        if ablate == "no_phys" and logits_emb is not None:
            logits = logits_emb
        elif ablate == "no_emb" and logits_phys is not None:
            logits = logits_phys

        out: Dict[str, object] = {
            "logits": logits,
            "valence": z_out,
            "aux_loss": 0.5 * (sup_out["aux_loss"] + qry_out["aux_loss"]),
            "reassembly_loss": qry_out["reassembly_loss"],
            "reassembly_err": qry_out["reassembly_err"],
            "surprise_mean": qry_out["surprise_mean"],
            "solo_escape_rate": qry_out["solo_escape_rate"],
            "feedback_discrepancy": qry_out["feedback_discrepancy"],
            "ws_agree": qry_out["ws_agree"],
            "fusion_trust_phys": qry_out["fusion_trust_phys"],
            "fusion_trust_emb": qry_out["fusion_trust_emb"],
            "fusion_wave_agree": qry_out["fusion_wave_agree"],
            "integrator_gate": qry_out["integrator_gate"],
            "integrator_metric": qry_out["integrator_metric"],
            "triplane_div_curl": qry_out["triplane_div_curl"],
            "wave_vacuum_ratio": 0.5 * (sup_out["wave_vacuum_ratio"] + qry_out["wave_vacuum_ratio"]),
            "wave_mean_peak": 0.5 * (sup_out["wave_mean_peak"] + qry_out["wave_mean_peak"]),
            "trajectory": qry_out["trajectory"],
            "vq_loss": hippo_out["vq_loss"],
            "mem_sparsity_loss": hippo_out["mem_sparsity_loss"],
            "codebook_perplexity": hippo_out["vq_perp"],
            "hippo_p_write": hippo_out["mean_p_write"],
            "hippo_p_suppress": hippo_out["mean_p_suppress"],
            "hippo_survival": hippo_out["mean_survival"],
            "hippo_ptr_max": hippo_out["ptr_max"],
        }
        if logits_phys is not None:
            out["logits_phys"] = logits_phys
        if logits_emb is not None:
            out["logits_emb"] = logits_emb
        if "state" in qry_out:
            out["state"] = qry_out["state"]
        if "query_pos" in qry_out:
            out["query_pos"] = qry_out["query_pos"]
        return out

    def _forward_vision_turn(
        self,
        views: torch.Tensor,
        noise_std: float = 0.0,
        ablate: Optional[str] = None,
        decode_views: bool = False,
    ) -> Dict[str, object]:
        """Phase 5: 3면도 도트 입력 (N_v, 3, 7, 10, 10)을 공용 파동장·분자 물리 엔진으로 추론한다."""
        assert self.vision_adapter is not None and self.engine is not None and self.asic_reader is not None
        x_obs, valid_ext, query_ext, time_t_ext, phys_meta = self.vision_adapter.encode_external({"init_views": views})
        state = self.vision_adapter.build_internal_state(
            h_ext=x_obs,
            valid_ext=valid_ext,
            query_ext=query_ext,
            time_t_ext=time_t_ext,
            firing=self.engine.firing,
            phys_meta=phys_meta,
            noise_std=noise_std,
            disable_registers=(ablate == "no_registers"),
        )
        init_state = state
        steps_per_round = max(1, self.total_steps // self.feedback_rounds)
        t_adv = self.bounds / float(max(1, self.total_steps))
        state, _, aux1, fp1, views1 = self.engine(
            state,
            noise_std=noise_std,
            steps=steps_per_round,
            time_advance=t_adv,
            record_trajectory=False,
            ablate=ablate,
        )
        disc0 = x_obs.new_zeros((x_obs.size(0), x_obs.size(1), 1))
        z_phys, _, _, _, _, _, _, _ = self._read_and_integrate_phys(
            state=state,
            phys_fp=fp1,
            disc_norm_ext=disc0,
            law_views=views1,
            disable_path_topo=(ablate == "no_path_topo"),
            disable_triplane=(ablate == "no_triplane"),
            disable_seq_rule=(ablate == "no_seq_rule"),
            disable_integrator=(ablate == "no_integrator"),
            prev_views=None,
        )
        out: Dict[str, object] = {
            "state": state,
            "valence": z_phys,
            "aux_loss": aux1,
            "wave_vacuum_ratio": float(self.engine.last_wave_vacuum_ratio),
            "mol_stats": dict(self.engine.last_mol_stats),
        }
        if decode_views and self.view_decoder is not None:
            assert phys_meta is not None
            init_pos = phys_meta[0]  # (B, 4, 3) 3면 교차 역투영 초기 3D 좌표
            v_dec = self.view_decoder(
                init_pos=init_pos,
                final_state=state,
                valence=z_phys,
                disable_codebook=(ablate == "no_codebook") or (not self.use_codebook),
            )
            out["recon_init_views"] = v_dec["recon_init_views"]
            out["pred_future_views"] = v_dec["pred_future_views"]
            out["vision_vq_loss"] = v_dec["vq_loss"]
        return out

    def forward_vision_reconstruction(
        self,
        init_views: torch.Tensor,
        ablate: Optional[str] = None,
    ) -> Dict[str, torch.Tensor]:
        """Phase 5 D17 가림면(상면 XZ 차단) 3면도 복원·미래 생성 전용 헬퍼."""
        vo = self._forward_vision_turn(init_views, noise_std=0.0, ablate=ablate, decode_views=True)
        return {
            "recon_init_views": vo["recon_init_views"],  # type: ignore[dict-item]
            "pred_future_views": vo["pred_future_views"],  # type: ignore[dict-item]
            "vision_vq_loss": vo.get("vision_vq_loss", init_views.sum() * 0.0),  # type: ignore[dict-item]
        }

    def _forward_multimodal_batch(
        self,
        batch: Dict[str, torch.Tensor],
        noise_std: float = 0.0,
        record_trajectory: bool = False,
        ablate: Optional[str] = None,
    ) -> Dict[str, object]:
        """Helix v6.0 (Phase 5) 통합 멀티모달 순전파:
        3면도 시각 + 한국어 자모 -> 공용 파동장·분자 상전이(층위 1) -> DNA 문턱 봉우리 응집 ->
        층위 2 거시 유효 파동장(O(log M), 어텐션 0%) -> 143b 해마 기억 인출 + D17 시각 복원!
        """
        assert self.hippocampus is not None and self.vision_adapter is not None
        assert self.mm_turn_fuse is not None and self.mm_turn_norm is not None and self.mm_vis_gate is not None
        sup_tok = batch["support_token_ids"]          # (B, M, L_s)
        sup_jamo = batch["support_jamo_ids"]          # (B, M, L_s, S, 3)
        sup_views = batch["support_views"]            # (B, M, 3, 7, 10, 10)
        sup_has_v = batch["support_has_vision"]       # (B, M) bool
        sup_modal = batch["support_modal_ids"]        # (B, M) long
        sup_valid = batch["support_valid"]            # (B, M) bool
        qry_tok = batch["query_token_ids"]            # (B, L_q)
        qry_jamo = batch["query_jamo_ids"]            # (B, L_q, S, 3)
        B, M, L_s = sup_tok.shape
        device = sup_tok.device

        if ablate == "no_vision_stream":
            sup_views = torch.zeros_like(sup_views)
            sup_has_v = torch.zeros_like(sup_has_v)
        if ablate == "no_text_stream":
            sup_tok = torch.zeros_like(sup_tok)
            sup_jamo = torch.zeros_like(sup_jamo)

        sup_txt_batch = {
            "token_ids": sup_tok.reshape(B * M, L_s),
            "jamo_ids": sup_jamo.reshape(B * M, L_s, sup_jamo.size(3), sup_jamo.size(4)),
        }
        qry_batch = {"token_ids": qry_tok, "jamo_ids": qry_jamo}

        # 1) 층위 1 언어 분기 (파동장 + 분자 상전이)
        sup_out = self._forward_single_turn(
            sup_txt_batch, noise_std=noise_std, record_trajectory=False, ablate=ablate, return_turn_extras=True
        )
        qry_out = self._forward_single_turn(
            qry_batch, noise_std=noise_std, record_trajectory=record_trajectory, ablate=ablate, return_turn_extras=True
        )
        mol_stats_txt = dict(self.engine.last_mol_stats) if self.engine is not None else {}

        disable_ms = ablate == "no_multiscale_condense"
        if self.multiscale_field is not None:
            sup_mp_txt = self.multiscale_field.condense_single(
                sup_out["state"], sup_out["_turn_valence"], disable_condensation=disable_ms  # type: ignore[arg-type]
            )
            qry_mp = self.multiscale_field.condense_single(
                qry_out["state"], qry_out["_turn_valence"], disable_condensation=disable_ms  # type: ignore[arg-type]
            )
            sup_h = sup_mp_txt.h
            sup_pos = sup_mp_txt.pos
            sup_ph = sup_mp_txt.phase
            sup_chg = sup_mp_txt.charge
            qry_h = qry_mp.h
            qry_pos = qry_mp.pos
            qry_ph = qry_mp.phase
            qry_chg = qry_mp.charge
        else:
            sup_h = sup_out["_turn_valence"]  # type: ignore[assignment]
            sup_pos = sup_h.new_full((B * M, 3), self.bounds * 0.5)
            sup_ph = sup_h.new_zeros((B * M, 16, 2))
            sup_ph[..., 0] = 1.0
            sup_chg = sup_h.new_zeros((B * M, 1))
            qry_h = qry_out["_turn_valence"]  # type: ignore[assignment]
            qry_pos = qry_h.new_full((B, 3), self.bounds * 0.5)
            qry_ph = qry_h.new_zeros((B, 16, 2))
            qry_ph[..., 0] = 1.0
            qry_chg = qry_h.new_zeros((B, 1))

        # 2) 층위 1 시각 분기: has_vision=True 인 턴만 선별해 공용 파동장·분자 본체로 처리 (연산량 2~3배 절감!)
        has_v_flat = sup_has_v.reshape(B * M)
        vis_aux = sup_h.sum() * 0.0
        mol_stats_vis: Dict[str, float] = {}
        support_vis_logits: Optional[torch.Tensor] = None
        if bool(has_v_flat.any().item()):
            vis_idx = has_v_flat.nonzero(as_tuple=False).squeeze(-1)
            vis_sub = sup_views.reshape(B * M, 3, 7, 10, 10)[vis_idx]
            vis_out = self._forward_vision_turn(vis_sub, noise_std=noise_std, ablate=ablate, decode_views=False)
            vis_aux = vis_out["aux_loss"]  # type: ignore[assignment]
            mol_stats_vis = dict(vis_out.get("mol_stats", {}))  # type: ignore[arg-type]
            if self.multiscale_field is not None:
                vis_mp = self.multiscale_field.condense_single(
                    vis_out["state"], vis_out["valence"], disable_condensation=disable_ms  # type: ignore[arg-type]
                )
                vis_h_sub = vis_mp.h
                vis_pos_sub = vis_mp.pos
            else:
                vis_h_sub = vis_out["valence"]  # type: ignore[assignment]
                vis_pos_sub = vis_h_sub.new_full((vis_h_sub.size(0), 3), self.bounds * 0.5)

            vis_h_full = torch.zeros_like(sup_h)
            vis_h_full[vis_idx] = vis_h_sub
            vis_pos_full = sup_pos.clone()
            vis_pos_full[vis_idx] = vis_pos_sub

            # v6.0.1 시각 각성: 공유 공명 기억 원자 공간(추가 파라미터 0!)에 시각 3면도 직접 정렬
            vis_logits_flat = torch.matmul(vis_h_full, self.memory_atoms.t()) + self.memory_bias
            support_vis_logits = vis_logits_flat.view(B, M, -1)

            # v6.0.1 시각-언어 직통 잔차 브릿지: 시각 신호가 5겹 병목에 소멸되지 않고 해마 VQ까지 선명히 전달!
            vg = torch.sigmoid(self.mm_vis_gate)
            fused_turn = self.mm_turn_norm(
                sup_h + 0.85 * vis_h_full + vg * self.mm_turn_fuse(torch.cat([sup_h, vis_h_full], dim=-1))
            )
            sup_h = torch.where(has_v_flat.unsqueeze(-1), fused_turn, sup_h)
            sup_pos = torch.where(has_v_flat.unsqueeze(-1), 0.5 * (sup_pos + vis_pos_full), sup_pos)

        # 3) 층위 2 거시 유효 파동장 (O(log M), 어텐션 0%): 시각 장면 턴 <-> 한국어 화합물/경도 규칙 턴 교차 간섭!
        ms_stats = {"condense_vacuum": 0.0, "macro_vacuum": 0.0}
        if self.multiscale_field is not None:
            all_h = torch.cat([sup_h.view(B, M, self.d_h), qry_h.unsqueeze(1)], dim=1)
            all_pos = torch.cat([sup_pos.view(B, M, 3), qry_pos.unsqueeze(1)], dim=1)
            all_ph = torch.cat([sup_ph.view(B, M, -1, 2), qry_ph.unsqueeze(1)], dim=1)
            all_chg = torch.cat([sup_chg.view(B, M, 1), qry_chg.unsqueeze(1)], dim=1)
            all_valid = torch.cat([sup_valid, torch.ones((B, 1), device=device, dtype=torch.bool)], dim=1)
            all_modal = torch.cat([sup_modal.clamp(0, 1), torch.full((B, 1), 2, device=device, dtype=torch.long)], dim=1)
            macro_out, ms_stats = self.multiscale_field.propagate_macro_sequence(
                macro_h=all_h,
                macro_pos=all_pos,
                macro_phase=all_ph,
                macro_charge=all_chg,
                macro_valid=all_valid,
                modal_ids=all_modal,
                disable_macro_field=disable_ms,
            )
            sup_val_for_hippo = macro_out[:, :M, :].reshape(B * M, self.d_h)
            qry_val_for_hippo = macro_out[:, -1, :]
        else:
            sup_val_for_hippo = sup_h
            qry_val_for_hippo = qry_h

        # 4) 143b 해마 에피소드 기억 (개체명 1/96 DG 키 + 층위 2 교차모달 값 VQ + D22/D188/D190!)
        disable_codebook = (ablate == "no_codebook") or (not self.use_codebook)
        sup_enc = self.hippocampus.encode_turn(
            x_obs=sup_out["_x_obs"],
            h_ctx=sup_out["_h_ctx"],
            valid_ext=sup_out["_valid_ext"],
            valence=sup_val_for_hippo,
            disable_codebook=disable_codebook,
        )
        qry_enc = self.hippocampus.encode_turn(
            x_obs=qry_out["_x_obs"],
            h_ctx=qry_out["_h_ctx"],
            valid_ext=qry_out["_valid_ext"],
            valence=qry_val_for_hippo,
            disable_codebook=disable_codebook,
        )
        hippo_out = self.hippocampus.forward_episode(
            sup_enc=sup_enc,
            qry_enc=qry_enc,
            support_valid=sup_valid,
            valence_q=qry_val_for_hippo,
            batch_size=B,
            n_support=M,
            disable_hippocampus=(ablate == "no_hippocampus"),
            disable_scope_tag=(ablate == "no_scope_tag"),
            disable_cancel_reconsol=(ablate == "no_cancel_reconsol"),
            dense_key_no_dg=(ablate == "dense_key_no_dg"),
        )
        z_out = hippo_out["z_out"]
        logits = torch.matmul(z_out, self.memory_atoms.t()) + self.memory_bias

        # 5) D17 시각 복원·미래 예측 분기 (init_views 제공 시 공용 시각 복원기 동시 학습/평가!)
        recon_init = None
        pred_fut = None
        vis_vq_loss = z_out.sum() * 0.0
        if "init_views" in batch and self.view_decoder is not None and ablate != "no_vision_stream":
            rec_d = self.forward_vision_reconstruction(batch["init_views"], ablate=ablate)
            recon_init = rec_d["recon_init_views"]
            pred_fut = rec_d["pred_future_views"]
            vis_vq_loss = rec_d["vision_vq_loss"]

        mol_merged = {
            k: round(0.5 * (mol_stats_txt.get(k, 0.0) + mol_stats_vis.get(k, mol_stats_txt.get(k, 0.0))), 4)
            for k in ("mol_crystal_order", "mol_fluid_ratio", "mol_hardness_mean", "mol_compound_ratio")
        }
        out: Dict[str, object] = {
            "logits": logits,
            "valence": z_out,
            "aux_loss": 0.4 * sup_out["aux_loss"] + 0.4 * qry_out["aux_loss"] + 0.2 * vis_aux,
            "vq_loss": hippo_out["vq_loss"] + 0.5 * vis_vq_loss,
            "mem_sparsity_loss": hippo_out["mem_sparsity_loss"],
            "codebook_perplexity": hippo_out["vq_perp"],
            "hippo_p_write": hippo_out["mean_p_write"],
            "hippo_p_suppress": hippo_out["mean_p_suppress"],
            "hippo_survival": hippo_out["mean_survival"],
            "hippo_ptr_max": hippo_out["ptr_max"],
            "wave_vacuum_ratio": 0.5 * (sup_out["wave_vacuum_ratio"] + qry_out["wave_vacuum_ratio"]),
            "wave_mean_peak": 0.5 * (sup_out["wave_mean_peak"] + qry_out["wave_mean_peak"]),
            "condense_vacuum": ms_stats["condense_vacuum"],
            "macro_vacuum": ms_stats["macro_vacuum"],
            **mol_merged,
        }
        if recon_init is not None and pred_fut is not None:
            out["recon_init_views"] = recon_init
            out["pred_future_views"] = pred_fut
        if support_vis_logits is not None:
            out["support_vis_logits"] = support_vis_logits
        return out

    def _forward_ascii_multimodal_batch(
        self,
        batch: Dict[str, torch.Tensor],
        noise_std: float = 0.0,
        record_trajectory: bool = False,
        ablate: Optional[str] = None,
        fault_law: Optional[str] = None,
        fault_scale: float = 4.5,
        early_exit_thresh: Optional[float] = None,
    ) -> Dict[str, object]:
        """Helix v6.1-AsciiLadder (Phase 5-B): 0% Attention / 0% Softmax 고해상도 아스키 발달 사다리 통합 순전파.

        흐름:
          1) 한국어 문장(자모 쿼크) -> 공용 3D 파동장·분자물리·Raft 엔진 -> D22 범위(그림판 vs 글판) 의도 해독
          2) 24×24 아스키 격자 -> 공백 진공 절삭(#94/#100/2-47) -> K=16 중심화·정규화 3D 획 입자
             -> [Gem 2] 자유도(n-k) 직교 사영 분해(미학습 기호/배경 스타일 제거)
             -> [Gem 1] Conway-Soifer 패턴 커버링 사전 판정 + ε-잔차 집중 에너지 가중
             -> 공용 3D 파동장·응집물질 분자 상전이·[Gem 3a] Raft 정족수 합의 엔진 (적응형 조기 종료 지원!)
             -> [Gem 3b] Y41 대수위상 불변량(β₀/β₁/χ) 통합
          3) 층위 2 거시 유효 파동장(MultiScaleFieldCondenser) 교차 간섭 + D22 그림판/글판 범위 라우팅
          4) 2계단 4D 압축 점(CosineEMA 5비트 VQ 코드북) -> 양방향 24×24 정준 아스키 복원·생성!
        """
        assert self.ascii_adapter is not None and self.ascii_decoder is not None and self.ascii_vq is not None
        assert self.engine is not None and self.asic_reader is not None

        tok_ids = batch["token_ids"]
        jamo_ids = batch["jamo_ids"]
        q_mask = batch.get("query_mask")
        asc_chars = batch["ascii_char_ids"]
        asc_ink = batch["ascii_ink_feats"]
        has_asc = batch["has_ascii"]
        B = tok_ids.size(0)
        device = tok_ids.device
        dtype = asc_ink.dtype

        if ablate == "no_text_stream":
            tok_ids = torch.zeros_like(tok_ids)
            jamo_ids = torch.zeros_like(jamo_ids)
        if ablate == "no_ascii_stream":
            asc_chars = torch.zeros_like(asc_chars)
            asc_ink = torch.zeros_like(asc_ink)
            has_asc = torch.zeros_like(has_asc)

        use_local_fw = self.training and self.use_local_firewall
        use_r1_nograd = self.training and self.use_1step_deq and (self.feedback_rounds > 1)

        def _detach_state(st: ParticleState) -> ParticleState:
            return ParticleState(
                pos=st.pos.detach(),
                vel=st.vel.detach(),
                time_t=st.time_t.detach(),
                orient=st.orient.detach(),
                intensity=st.intensity.detach(),
                active_gate=st.active_gate.detach(),
                level_emb=st.level_emb.detach(),
                phase=st.phase.detach(),
                charge=st.charge.detach(),
                mass=st.mass.detach(),
                channel=st.channel.detach(),
                emitter=st.emitter.detach(),
                receptor=st.receptor.detach(),
                h=st.h.detach(),
                bonds=st.bonds.detach(),
                valid_mask=st.valid_mask,
                query_mask=st.query_mask,
                self_mask=st.self_mask,
                faction=st.faction,
                bounds=st.bounds,
                n_registers=st.n_registers,
            )

        # 1) 층위 1 한국어 텍스트 분기 (공용 3D 파동장·분자·Raft 본체!)
        txt_batch: Dict[str, torch.Tensor] = {"token_ids": tok_ids, "jamo_ids": jamo_ids}
        if q_mask is not None:
            txt_batch["query_mask"] = q_mask
        txt_out = self._forward_single_turn(
            txt_batch,
            noise_std=noise_std,
            record_trajectory=False,
            ablate=ablate,
            return_turn_extras=True,
            fault_law=fault_law,
            fault_scale=fault_scale,
        )
        disable_ms = ablate == "no_multiscale_condense"
        txt_state_b2 = _detach_state(txt_out["state"]) if use_local_fw else txt_out["state"]  # type: ignore[arg-type]
        txt_val_b2 = txt_out["_turn_valence"].detach() if use_local_fw else txt_out["_turn_valence"]  # type: ignore[union-attr]
        if self.multiscale_field is not None:
            txt_mp = self.multiscale_field.condense_single(
                txt_state_b2, txt_val_b2, disable_condensation=disable_ms  # type: ignore[arg-type]
            )
            txt_h, txt_pos, txt_ph, txt_chg = txt_mp.h, txt_mp.pos, txt_mp.phase, txt_mp.charge
        else:
            txt_h = txt_val_b2  # type: ignore[assignment]
            txt_pos = txt_h.new_full((B, 3), self.bounds * 0.5)
            txt_ph = txt_h.new_zeros((B, 16, 2))
            txt_ph[..., 0] = 1.0
            txt_chg = txt_h.new_zeros((B, 1))
        if self.ascii_txt_align is not None:
            txt_h = txt_h + 0.35 * self.ascii_txt_align(txt_h)

        # D22 그림판(0) vs 글판(1) 범위 라우터 (오직 한국어 지시문만 보고 스코프 결정!)
        if self.ascii_scope_head is not None:
            scope_logits = self.ascii_scope_head(txt_h)  # (B, 2)
        else:
            scope_logits = txt_h.new_zeros((B, 2))
        p_scope_text = torch.sigmoid(scope_logits[:, 1:2] - scope_logits[:, 0:1])  # (B, 1)

        # 2) 층위 1 고해상도 24×24 아스키 시각 분기 (공백 진공 절삭 -> 3대 기하/위상/커버링 -> 공용 3D 물리 엔진!)
        x_asc, valid_asc, query_asc, time_asc, phys_meta_asc = self.ascii_adapter.encode_external(asc_chars, asc_ink)
        ws_pruned = float(self.ascii_adapter.last_pruned_ratio)

        # [Gem 2] 자유도(n-k) 직교 사영 분해: 미학습 아스키 문자셋 공통 스타일 및 k=4 교란 부분공간 제거!
        ortho_loss = x_asc.sum() * 0.0
        dof_ratio = x_asc.new_ones((B, 1))
        h_pure_summary = x_asc.mean(dim=1)
        h_nuis_summary = x_asc.new_zeros((B, self.d_h))
        if self.ortho_projector is not None:
            o_res = self.ortho_projector(x_asc, valid_asc, disable=(ablate == "no_ortho_decomp"))
            x_asc = o_res.h_out
            dof_ratio = o_res.dof_ratio
            ortho_loss = o_res.ortho_reg_loss
            v_cnt = valid_asc.unsqueeze(-1).float().sum(dim=1).clamp(min=1.0)
            h_pure_summary = o_res.h_pure.sum(dim=1) / v_cnt
            h_nuis_summary = o_res.h_nuis.sum(dim=1) / v_cnt
        # 교란 부분공간(h_nuis)이 클래스 정보를 절대 훔치지 못하도록 memory_atoms.detach() 투영 로짓 산출!
        nuis_class_logits = torch.matmul(h_nuis_summary, self.memory_atoms.detach().t())

        # [Gem 3b] Y41 대수위상 불변량 (β₀/β₁/χ + 위치·크기·기호 불변 기하 모멘트) 사전 추출!
        topo_stats = {"topo_b0_mean": 0.0, "topo_b1_mean": 0.0}
        if self.topo_sensor is not None:
            topo_h, topo_stats = self.topo_sensor(
                asc_ink[:, 0:1], disable=(ablate == "no_topo_homology")
            )
        else:
            topo_h = x_asc.new_zeros((B, self.d_h))

        # Phase 5-C / Step 2: Firewall 1 (아스키 감각 어댑터 Block 0 -> 물리 엔진 Block 1 역전파 방화벽) & 1-스텝 평형 Round 1 no_grad!
        local_asc_sensory_logits: Optional[torch.Tensor] = None
        b0_asc_pool: Optional[torch.Tensor] = None
        if use_local_fw:
            v_cnt_a = valid_asc.unsqueeze(-1).float().sum(dim=1).clamp(min=1.0)
            b0_asc_pool = (x_asc * valid_asc.unsqueeze(-1).float()).sum(dim=1) / v_cnt_a
            if self.local_sensory_head is not None:
                local_asc_sensory_logits = self.local_sensory_head(b0_asc_pool)
        x_asc_b1 = x_asc.detach() if use_local_fw else x_asc

        # 공용 20×20×20 3D 물리 엔진 Round 1 (WaveField + MolecularPhase + EM + Gravity + Signal + RaftQuorum!)
        steps_per_round = max(1, self.total_steps // self.feedback_rounds)
        if use_r1_nograd:
            with torch.no_grad():
                state_asc = self.ascii_adapter.build_internal_state(
                    h_ext=x_asc_b1,
                    valid_ext=valid_asc,
                    query_ext=query_asc,
                    time_t_ext=time_asc,
                    firing=self.engine.firing,
                    phys_meta=phys_meta_asc,
                    noise_std=noise_std,
                    disable_registers=(ablate == "no_registers"),
                )
                state_asc, _, aux_asc_1, fp_asc_1, views_asc_1 = self.engine(
                    state_asc,
                    noise_std=noise_std,
                    steps=steps_per_round,
                    time_advance=0.0,
                    record_trajectory=record_trajectory,
                    ablate=ablate,
                    fault_law=fault_law,
                    fault_scale=fault_scale,
                )
        else:
            state_asc = self.ascii_adapter.build_internal_state(
                h_ext=x_asc_b1,
                valid_ext=valid_asc,
                query_ext=query_asc,
                time_t_ext=time_asc,
                firing=self.engine.firing,
                phys_meta=phys_meta_asc,
                noise_std=noise_std,
                disable_registers=(ablate == "no_registers"),
            )
            state_asc, _, aux_asc_1, fp_asc_1, views_asc_1 = self.engine(
                state_asc,
                noise_std=noise_std,
                steps=steps_per_round,
                time_advance=0.0,
                record_trajectory=record_trajectory,
                ablate=ablate,
                fault_law=fault_law,
                fault_scale=fault_scale,
            )
        mol_stats_asc = dict(self.engine.last_mol_stats)
        raft_stats_asc = dict(self.engine.last_raft_stats)
        disc0 = x_asc.new_zeros((B, x_asc.size(1), 1))
        z_asc_1, _, _, _, tri_f1, ref_p1, prev_v1, _ = self._read_and_integrate_phys(
            state=state_asc,
            phys_fp=fp_asc_1,
            disc_norm_ext=disc0,
            law_views=views_asc_1,
            disable_path_topo=(ablate == "no_path_topo"),
            disable_triplane=(ablate == "no_triplane"),
            disable_seq_rule=(ablate == "no_seq_rule"),
            disable_integrator=(ablate == "no_integrator"),
            prev_views=None,
        )

        # [Gem 1 v6.1.1 거시 상향!] Round-1 수렴 전체 사물 표현(z_asc_1 + topo_h) 위에서 Conway-Soifer 구형 커버링 판정!
        # -> 국지 4x4 조각이 아닌 전체 사물 형상으로 정상/가림/미지 낙서를 칼같이 분리 + ε-잔차를 Round 2에 집중 방송!
        asc_r1_macro = self.ascii_vis_norm(z_asc_1 + topo_h) if self.ascii_vis_norm is not None else (z_asc_1 + topo_h)
        covering_loss = x_asc.sum() * 0.0
        cov_ratio = x_asc.new_ones((B, 1))
        asc_cov_focused = asc_r1_macro
        if self.covering_gate is not None:
            c_res = self.covering_gate(
                asc_r1_macro.unsqueeze(1),
                has_asc.unsqueeze(1),
                disable=(ablate == "no_covering_gate"),
            )
            asc_cov_focused = c_res.h_focused.squeeze(1)
            cov_ratio = c_res.coverage_ratio
            covering_loss = c_res.tile_commit_loss
        eps_macro_fb = (asc_cov_focused - asc_r1_macro) * has_asc.unsqueeze(-1).to(dtype)

        # Round 2 물리 정밀 보정 + Conway-Soifer 적응형 조기 종료 (높은 커버링 정상 패턴은 Round 1에서 무손실 완료!)
        early_exit_rate = 0.0
        aux_asc = aux_asc_1
        z_asc_phys = asc_cov_focused
        if self.feedback_rounds > 1:
            if (not self.training) and (early_exit_thresh is not None):
                easy_mask = (cov_ratio.squeeze(-1) >= float(early_exit_thresh)) & has_asc
                early_exit_rate = float(easy_mask.float().mean().item())
                need_r2 = ~easy_mask
            else:
                need_r2 = torch.ones(B, device=device, dtype=torch.bool)

            if bool(need_r2.any().item()):
                # 미덮임 ε-잔차 피드백을 Round 2 입자 상태에 방송해 가려진/낯선 부분에 물리 정밀도 집중!
                vm_full = state_asc.valid_mask.unsqueeze(-1).to(dtype)
                h_r2_in = (state_asc.h + 0.40 * eps_macro_fb.unsqueeze(1)) * vm_full
                if use_r1_nograd and (not use_local_fw):
                    # 1단계 DEQ 1-스텝 평형 역전파: Round 1은 no_grad, Round 2 입력에 0-섭동 x_asc 앵커 연결!
                    off_a = state_asc.ext_offset
                    h_r2_ext = h_r2_in[:, off_a:] + 0.15 * (x_asc_b1 - x_asc_b1.detach())
                    h_r2_in = torch.cat([h_r2_in[:, :off_a], h_r2_ext], dim=1) * vm_full
                state_r2_in = ParticleState(
                    pos=state_asc.pos,
                    vel=state_asc.vel,
                    time_t=state_asc.time_t,
                    orient=state_asc.orient,
                    intensity=state_asc.intensity,
                    active_gate=state_asc.active_gate,
                    level_emb=state_asc.level_emb,
                    phase=state_asc.phase,
                    charge=state_asc.charge,
                    mass=state_asc.mass,
                    channel=state_asc.channel,
                    emitter=state_asc.emitter,
                    receptor=state_asc.receptor,
                    h=h_r2_in,
                    bonds=state_asc.bonds,
                    valid_mask=state_asc.valid_mask,
                    query_mask=state_asc.query_mask,
                    self_mask=state_asc.self_mask,
                    faction=state_asc.faction,
                    bounds=state_asc.bounds,
                    n_registers=state_asc.n_registers,
                )
                state_asc_2, _, aux_asc_2, fp_asc_2, views_asc_2 = self.engine(
                    state_r2_in,
                    noise_std=noise_std,
                    steps=steps_per_round,
                    time_advance=0.0,
                    record_trajectory=False,
                    external_force=tri_f1,
                    refractory_penalty=ref_p1,
                    ablate=ablate,
                    fault_law=fault_law,
                    fault_scale=fault_scale,
                )
                mol_stats_asc = dict(self.engine.last_mol_stats)
                raft_stats_asc = dict(self.engine.last_raft_stats)
                z_asc_2, _, _, _, _, _, _, _ = self._read_and_integrate_phys(
                    state=state_asc_2,
                    phys_fp=0.5 * (fp_asc_1 + fp_asc_2),
                    disc_norm_ext=disc0,
                    law_views=0.5 * (views_asc_1 + views_asc_2),
                    disable_path_topo=(ablate == "no_path_topo"),
                    disable_triplane=(ablate == "no_triplane"),
                    disable_seq_rule=(ablate == "no_seq_rule"),
                    disable_integrator=(ablate == "no_integrator"),
                    prev_views=prev_v1,
                )
                z_asc_2_fused = (
                    self.ascii_vis_norm(z_asc_2 + topo_h + 0.35 * eps_macro_fb)
                    if self.ascii_vis_norm is not None
                    else (z_asc_2 + topo_h + 0.35 * eps_macro_fb)
                )
                n2_f = need_r2.unsqueeze(-1).to(dtype)
                z_asc_phys = torch.where(need_r2.unsqueeze(-1), z_asc_2_fused, asc_cov_focused)
                state_asc_use = state_asc_2 if bool(need_r2.all().item()) else state_asc
                aux_asc = 0.5 * (aux_asc_1 + aux_asc_2) * n2_f.mean() + aux_asc_1 * (1.0 - n2_f.mean())
            else:
                state_asc_use = state_asc
        else:
            state_asc_use = state_asc

        # Phase 5-C / Step 2 Firewall 2: Block 1(물리+위상) -> Block 2(층위2+VQ+디코더+분류기) 역전파 단절!
        local_asc_phys_logits: Optional[torch.Tensor] = None
        if use_local_fw:
            if self.local_phys_head is not None:
                local_asc_phys_logits = self.local_phys_head(z_asc_phys)
            z_asc_b2 = z_asc_phys.detach()
            state_b2 = _detach_state(state_asc_use)
        else:
            z_asc_b2 = z_asc_phys
            state_b2 = state_asc_use

        if self.multiscale_field is not None:
            asc_mp = self.multiscale_field.condense_single(
                state_b2, z_asc_b2, disable_condensation=disable_ms
            )
            asc_h, asc_pos, asc_ph, asc_chg = asc_mp.h, asc_mp.pos, asc_mp.phase, asc_mp.charge
        else:
            asc_h = z_asc_b2
            asc_pos = asc_h.new_full((B, 3), self.bounds * 0.5)
            asc_ph = asc_h.new_zeros((B, 16, 2))
            asc_ph[..., 0] = 1.0
            asc_chg = asc_h.new_zeros((B, 1))

        # has_ascii=False(단어 전용 2->3계단 샘플)는 시각 벡터 0으로 깔끔히 마스킹
        has_asc_f = has_asc.unsqueeze(-1).to(dtype)
        asc_h = asc_h * has_asc_f

        # D22 그림판 vs 글판 범위 격리 게이트를 층위 2 거시 파동장 진입 전에 먼저 적용!
        # (v6.1 X-Ray 교정: D22 충돌 오답 모달의 파동이 정답 모달로 누수되는 현상 원천 차단!)
        w_txt = torch.where(has_asc.unsqueeze(-1), p_scope_text, torch.ones_like(p_scope_text))
        w_asc = (1.0 - w_txt) * has_asc_f

        # 3) 층위 2 거시 유효 파동장(O(log M), 어텐션 0%): D22 범위 게이팅된 [그림판, 글판] 거시 입자 공명!
        ms_stats = {"condense_vacuum": 0.0, "macro_vacuum": 0.0}
        if self.multiscale_field is not None:
            asc_scoped = asc_h * (0.12 + 0.88 * w_asc)
            txt_scoped = txt_h * (0.12 + 0.88 * w_txt)
            pair_h = torch.stack([asc_scoped, txt_scoped], dim=1)       # (B, 2, d_h)
            pair_pos = torch.stack([asc_pos, txt_pos], dim=1)           # (B, 2, 3)
            pair_ph = torch.stack([asc_ph, txt_ph], dim=1)              # (B, 2, d_c, 2)
            # D22 범위 극성을 전하(+1=선택 범위, -1=비선택 범위)에 직접 인코딩!
            pair_chg = torch.stack([2.0 * w_asc - 1.0, 2.0 * w_txt - 1.0], dim=1)
            pair_valid = torch.stack([has_asc, torch.ones(B, device=device, dtype=torch.bool)], dim=1)
            pair_modal = torch.tensor([[0, 1]], device=device, dtype=torch.long).expand(B, 2)
            macro_pair, ms_stats = self.multiscale_field.propagate_macro_sequence(
                macro_h=pair_h,
                macro_pos=pair_pos,
                macro_phase=pair_ph,
                macro_charge=pair_chg,
                macro_valid=pair_valid,
                modal_ids=pair_modal,
                disable_macro_field=disable_ms,
            )
            asc_macro = (0.5 * asc_h + 0.5 * macro_pair[:, 0, :]) * has_asc_f
            txt_macro = 0.5 * txt_h + 0.5 * macro_pair[:, 1, :]
        else:
            asc_macro = asc_h
            txt_macro = txt_h

        z_target_raw = w_asc * asc_macro + w_txt * txt_macro
        pos_target = w_asc * asc_pos + w_txt * txt_pos

        # 4) 2->3계단 4D 압축 동일성: 단일 4D 점([3D 좌표 + 4비트 VQ 코드])으로 압축 -> 24×24 정준 아스키 복원·자유 그리기!
        disable_cb = (ablate == "no_codebook") or (not self.use_codebook)
        z_vq_seq, vq_loss, vq_perp, vq_code_ids = self.ascii_vq(
            z_target_raw.unsqueeze(1), disable_codebook=disable_cb
        )
        z_4d = z_vq_seq.squeeze(1)             # (B, d_h)
        vq_code = vq_code_ids.squeeze(1)       # (B,) 0..15 (4비트 초압축!)

        # 양방향 24×24 아스키 복원·자유 그리기: 그림 4D 점이든 한국어 단어 4D 점이든 동일 디코더 통과!
        recon_occ = self.ascii_decoder(z_4d, pos_target)  # (B, 24, 24)

        # 최종 공명 기억 원자 분류 (연속 + 4D VQ 압축 점 통합)
        z_final = 0.50 * z_target_raw + 0.50 * z_4d
        logits = torch.matmul(z_final, self.memory_atoms.t()) + self.memory_bias
        # 공정한 단일 모달 원형 정렬 보조 로짓 (SmallAsciiTransformer에도 100% 동일하게 부여!)
        asc_logits = torch.matmul(asc_macro, self.memory_atoms.t()) + self.memory_bias
        txt_logits = torch.matmul(txt_macro, self.memory_atoms.t()) + self.memory_bias

        out_dict: Dict[str, object] = {
            "logits": logits,
            "asc_logits": asc_logits,
            "txt_logits": txt_logits,
            "scope_logits": scope_logits,
            "nuis_class_logits": nuis_class_logits,
            "recon_occupancy": recon_occ,
            "valence": z_final,
            "latent_4d": z_4d,
            "latent_raw": z_target_raw,
            "asc_macro": asc_macro,
            "txt_macro": txt_macro,
            "vq_code_id": vq_code,
            "h_pure_summary": h_pure_summary,
            "h_nuis_summary": h_nuis_summary,
            "coverage_ratio_vec": cov_ratio.squeeze(-1),
            "aux_loss": 0.4 * txt_out["aux_loss"] + 0.6 * aux_asc,
            "vq_loss": vq_loss,
            "covering_loss": covering_loss,
            "ortho_loss": ortho_loss,
            "codebook_perplexity": vq_perp,
            "coverage_ratio": round(float(cov_ratio.mean().item()), 4),
            "early_exit_rate": round(early_exit_rate, 4),
            "dof_ratio": round(float(dof_ratio.mean().item()), 4),
            "whitespace_pruned_ratio": round(ws_pruned, 4),
            "condense_vacuum": ms_stats["condense_vacuum"],
            "macro_vacuum": ms_stats["macro_vacuum"],
            "wave_vacuum_ratio": round(float(self.engine.last_wave_vacuum_ratio), 4),
            **mol_stats_asc,
            **raft_stats_asc,
            **topo_stats,
        }
        if local_asc_sensory_logits is not None:
            out_dict["local_sensory_logits"] = local_asc_sensory_logits
        if local_asc_phys_logits is not None:
            out_dict["local_phys_logits"] = local_asc_phys_logits
        if "local_sensory_logits" in txt_out:
            out_dict["local_txt_sensory_logits"] = txt_out["local_sensory_logits"]
        if "local_phys_logits" in txt_out:
            out_dict["local_txt_phys_logits"] = txt_out["local_phys_logits"]
        if use_local_fw:
            if b0_asc_pool is not None:
                out_dict["_b0_asc_pool"] = b0_asc_pool
            out_dict["_b0_asc_particles"] = x_asc
            out_dict["_b0_asc_valid"] = valid_asc
            out_dict["_b0_asc_pos"] = phys_meta_asc[0]
            out_dict["_b0_asc_orient"] = phys_meta_asc[1]
            out_dict["_b1_asc_phys"] = z_asc_phys
            if "_b0_pool" in txt_out:
                out_dict["_b0_txt_pool"] = txt_out["_b0_pool"]
            if "_b1_z_phys" in txt_out:
                out_dict["_b1_txt_phys"] = txt_out["_b1_z_phys"]
        return out_dict

    def forward(
        self,
        batch: Dict[str, torch.Tensor],
        noise_std: float = 0.0,
        record_trajectory: bool = False,
        ablate: Optional[str] = None,
        fault_law: Optional[str] = None,
        fault_scale: float = 4.5,
        early_exit_thresh: Optional[float] = None,
    ) -> Dict[str, object]:
        if self.modality == "ascii_multimodal" and "ascii_char_ids" in batch and self.ascii_adapter is not None:
            return self._forward_ascii_multimodal_batch(
                batch=batch,
                noise_std=noise_std,
                record_trajectory=record_trajectory,
                ablate=ablate,
                fault_law=fault_law,
                fault_scale=fault_scale,
                early_exit_thresh=early_exit_thresh,
            )
        if self.modality == "multimodal" and "support_token_ids" in batch and self.hippocampus is not None:
            return self._forward_multimodal_batch(
                batch=batch, noise_std=noise_std, record_trajectory=record_trajectory, ablate=ablate
            )
        if self.modality == "episodic" and "support_token_ids" in batch and self.hippocampus is not None:
            return self._forward_episodic_batch(
                batch=batch, noise_std=noise_std, record_trajectory=record_trajectory, ablate=ablate
            )
        return self._forward_single_turn(
            batch=batch,
            noise_std=noise_std,
            record_trajectory=record_trajectory,
            ablate=ablate,
            fault_law=fault_law,
            fault_scale=fault_scale,
        )

    @torch.no_grad()
    def write_multimodal_turn(
        self,
        bank: HippocampalMemoryBank,
        turn_batch: Dict[str, torch.Tensor],
        views: Optional[torch.Tensor] = None,
        has_vision: bool = False,
        is_noise_gt: bool = False,
        entity_gt: str = "",
        role_gt: str = "",
        mode_entry_offset: float = 0.0,
    ) -> Dict[str, object]:
        """0-역전파 온라인 멀티모달 단건 경험(시각 3면도 + 한국어)을 143b 해마 기억고에 기록한다."""
        assert self.hippocampus is not None
        disable_codebook = not self.use_codebook
        t_out = self._forward_single_turn(turn_batch, noise_std=0.0, return_turn_extras=True)
        if self.multiscale_field is not None:
            t_mp = self.multiscale_field.condense_single(t_out["state"], t_out["_turn_valence"])  # type: ignore[arg-type]
            val_turn = t_mp.h
        else:
            val_turn = t_out["_turn_valence"]  # type: ignore[assignment]

        if has_vision and views is not None and self.vision_adapter is not None and self.mm_turn_fuse is not None and self.mm_turn_norm is not None and self.mm_vis_gate is not None:
            v_out = self._forward_vision_turn(views, noise_std=0.0, decode_views=False)
            if self.multiscale_field is not None:
                v_mp = self.multiscale_field.condense_single(v_out["state"], v_out["valence"])  # type: ignore[arg-type]
                v_h = v_mp.h
            else:
                v_h = v_out["valence"]  # type: ignore[assignment]
            vg = torch.sigmoid(self.mm_vis_gate)
            val_turn = self.mm_turn_norm(
                val_turn + 0.85 * v_h + vg * self.mm_turn_fuse(torch.cat([val_turn, v_h], dim=-1))
            )

        enc = self.hippocampus.encode_turn(
            x_obs=t_out["_x_obs"],
            h_ctx=t_out["_h_ctx"],
            valid_ext=t_out["_valid_ext"],
            valence=val_turn,
            disable_codebook=disable_codebook,
        )
        return self.hippocampus.write_turn_to_bank(
            bank=bank,
            enc=enc,
            disable_codebook=disable_codebook,
            is_noise_gt=is_noise_gt,
            entity_gt=entity_gt,
            role_gt=role_gt,
            mode_entry_offset=mode_entry_offset,
        )

    @torch.no_grad()
    def write_memory_turn(
        self,
        bank: HippocampalMemoryBank,
        turn_batch: Dict[str, torch.Tensor],
        use_promote_gate: bool = True,
        use_scope_tag: bool = True,
        use_cancel_reconsol: bool = True,
        use_dg_compression: bool = True,
        is_noise_gt: bool = False,
        entity_gt: str = "",
        role_gt: str = "",
        mode_entry_offset: float = 0.0,
        allow_unbounded_drift_control: bool = False,
        mean_cut_base: float = 0.78,
        max_cut_base: float = 0.58,
        cancel_drop_levels: int = 10,
        source_id: str = "default",
        source_trust_val: float = 1.0,
    ) -> Dict[str, object]:
        """0-역전파 테스트 타임 단건 경험을 해마 기억고(MemTable -> SSTable)에 기록한다."""
        assert self.hippocampus is not None
        disable_codebook = not self.use_codebook
        t_out = self._forward_single_turn(turn_batch, noise_std=0.0, return_turn_extras=True)
        enc = self.hippocampus.encode_turn(
            x_obs=t_out["_x_obs"],
            h_ctx=t_out["_h_ctx"],
            valid_ext=t_out["_valid_ext"],
            valence=t_out["_turn_valence"],
            disable_codebook=disable_codebook,
        )
        return self.hippocampus.write_turn_to_bank(
            bank=bank,
            enc=enc,
            use_promote_gate=use_promote_gate,
            use_scope_tag=use_scope_tag,
            use_cancel_reconsol=use_cancel_reconsol,
            use_dg_compression=use_dg_compression,
            disable_codebook=disable_codebook,
            is_noise_gt=is_noise_gt,
            entity_gt=entity_gt,
            role_gt=role_gt,
            mode_entry_offset=mode_entry_offset,
            allow_unbounded_drift_control=allow_unbounded_drift_control,
            mean_cut_base=mean_cut_base,
            max_cut_base=max_cut_base,
            cancel_drop_levels=cancel_drop_levels,
            source_id=source_id,
            source_trust_val=source_trust_val,
        )

    @torch.no_grad()
    def query_memory_turn(
        self,
        bank: HippocampalMemoryBank,
        query_batch: Dict[str, torch.Tensor],
        use_scope_tag: bool = True,
        use_cancel_reconsol: bool = True,
        use_dg_compression: bool = True,
        disable_hippocampus: bool = False,
        source_trust: Optional[Dict[str, float]] = None,
    ) -> Dict[str, object]:
        """0-역전파 테스트 타임 단독 질문으로 해마 기억고에서 회상해 정답 로짓·확신도를 출력한다."""
        assert self.hippocampus is not None
        disable_codebook = not self.use_codebook
        q_out = self._forward_single_turn(query_batch, noise_std=0.0, return_turn_extras=True)
        q_val = q_out["_turn_valence"]
        if self.modality == "multimodal" and self.multiscale_field is not None:
            q_val = self.multiscale_field.condense_single(q_out["state"], q_val).h  # type: ignore[arg-type]
        enc_q = self.hippocampus.encode_turn(
            x_obs=q_out["_x_obs"],
            h_ctx=q_out["_h_ctx"],
            valid_ext=q_out["_valid_ext"],
            valence=q_val,
            disable_codebook=disable_codebook,
        )
        z_out, r_diag = self.hippocampus.query_bank(
            bank=bank,
            enc_q=enc_q,
            valence_q=q_val,
            use_scope_tag=use_scope_tag,
            use_cancel_reconsol=use_cancel_reconsol,
            use_dg_compression=use_dg_compression,
            disable_codebook=disable_codebook,
            disable_hippocampus=disable_hippocampus,
            source_trust=source_trust,
        )
        logits = torch.matmul(z_out, self.memory_atoms.t()) + self.memory_bias
        probs = F.softmax(logits, dim=-1)[0]
        top_prob = float(probs.max().item())
        ent = -float((probs * torch.log(probs.clamp(min=1e-7))).sum().item())
        norm_ent = ent / max(1e-5, math.log(float(probs.numel())))
        return {
            "logits": logits,
            "pred": int(logits.argmax(dim=-1)[0].item()),
            "top_prob": top_prob,
            "norm_entropy": norm_ent,
            "n_candidates": r_diag["n_candidates"],
            "top_attn": r_diag["top_attn"],
            "top_sim": r_diag["top_sim"],
            "second_sim": r_diag["second_sim"],
            "sim_gap": r_diag["sim_gap"],
            "top_survival_ratio": r_diag["top_survival_ratio"],
            "top_source": r_diag["top_source"],
            "kalman_gain": r_diag["kalman_gain"],
            "null_prob": r_diag["null_prob"],
            "ptr_max": float(enc_q["ptr_max"][0].item()),
        }

    @torch.no_grad()
    def discover_and_ratchet_promote(
        self,
        train_data: Dict[str, torch.Tensor],
        val_data: Dict[str, torch.Tensor],
        id_to_token: Optional[Dict[int, str]] = None,
        max_candidates: int = 3,
        batch_size: int = 128,
    ) -> Dict[str, object]:
        """Phase 3-A 자기 발견 래칫 원자 승격 (D27 + D166 곁가지 + D169 분리 검증셋 래칫 게이트)."""
        if self.decomp_memory is None:
            return {"discovered": 0, "promoted": 0, "rejected": 0, "promoted_labels": []}

        was_training = self.training
        self.eval()

        def _eval_val_score() -> Tuple[float, float]:
            n_val = int(val_data["labels"].size(0))
            ce_sum = 0.0
            reasm_sum = 0.0
            correct = 0
            for st in range(0, n_val, batch_size):
                ed = min(n_val, st + batch_size)
                b = {k: v[st:ed] for k, v in val_data.items()}
                o = self.forward(b)
                bs = ed - st
                ce_sum += float(F.cross_entropy(o["logits"], b["labels"], reduction="sum").item())
                reasm_sum += float(o["reassembly_loss"].item()) * bs
                correct += int((o["logits"].argmax(dim=-1) == b["labels"]).sum().item())
            denom = max(1, n_val)
            return (ce_sum + 0.25 * reasm_sum) / denom, correct / denom

        n_scan = min(batch_size, 128, int(train_data["labels"].size(0)))
        scan_batch = {k: v[:n_scan] for k, v in train_data.items()}
        x_obs, valid_ext, query_ext, time_t_ext, phys_meta = self.adapter.encode_external(scan_batch)
        out = self.forward(scan_batch)

        chunk_aff = out.get("chunk_aff")
        st_obj = out.get("state")
        if chunk_aff is None or x_obs.size(1) < 2:
            if was_training:
                self.train()
            return {"discovered": 0, "promoted": 0, "rejected": 0, "promoted_labels": []}

        B_sz, N, _ = x_obs.shape
        device = x_obs.device
        pair_valid = valid_ext[:, :-1] & valid_ext[:, 1:]
        if st_obj is not None:
            off = st_obj.ext_offset
            idx = torch.arange(N - 1, device=device)
            b_adj = st_obj.bonds[:, off:, off:][:, idx, idx + 1]
        else:
            b_adj = torch.zeros_like(chunk_aff)

        pair_score = chunk_aff * (1.0 + 2.0 * b_adj) * pair_valid.float()

        pair_buckets: Dict[Tuple[int, int], List[Tuple[float, torch.Tensor]]] = {}
        ids_key = "token_ids" if self.modality == "text" else "type_ids"
        seq_ids = scan_batch[ids_key].detach().cpu()
        ps_cpu = pair_score.detach().cpu()

        k_top = min(3, N - 1)
        top_vals, top_pos = torch.topk(ps_cpu, k=k_top, dim=-1)
        for bi in range(B_sz):
            for ki in range(k_top):
                sc = float(top_vals[bi, ki].item())
                if sc <= 0.15:
                    continue
                pi = int(top_pos[bi, ki].item())
                id_a = int(seq_ids[bi, pi].item())
                id_b = int(seq_ids[bi, pi + 1].item())
                if id_a == 0 or id_b == 0:
                    continue
                proto = 0.5 * (x_obs[bi, pi] + x_obs[bi, pi + 1]).detach()
                pair_buckets.setdefault((id_a, id_b), []).append((sc, proto))

        ranked: List[Tuple[float, Tuple[int, int], torch.Tensor]] = []
        for pair_key, entries in pair_buckets.items():
            if len(entries) < 2:
                continue
            tot_sc = sum(s for s, _ in entries)
            avg_vec = torch.stack([v for _, v in entries], dim=0).mean(dim=0)
            ranked.append((tot_sc, pair_key, avg_vec))
        ranked.sort(key=lambda item: item[0], reverse=True)
        candidates = ranked[:max_candidates]

        base_loss, base_acc = _eval_val_score()
        promoted = 0
        rejected = 0
        promoted_labels: List[str] = []

        for _, (id_a, id_b), proto_vec in candidates:
            slot = self.decomp_memory.stage_candidate_atom(proto_vec)
            if slot < 0:
                break
            new_loss, new_acc = _eval_val_score()
            if (new_loss < base_loss - 1e-4) and (new_acc >= base_acc - 1e-6):
                base_loss, base_acc = new_loss, new_acc
                promoted += 1
                if self.modality == "text" and id_to_token is not None:
                    label = f"{id_to_token.get(id_a, str(id_a))}+{id_to_token.get(id_b, str(id_b))}"
                else:
                    label = f"obj{id_a}+obj{id_b}"
                promoted_labels.append(label)
            else:
                self.decomp_memory.rollback_candidate_atom(slot)
                rejected += 1

        if was_training:
            self.train()
        return {
            "discovered": len(candidates),
            "promoted": promoted,
            "rejected": rejected,
            "total_promoted_slots": self.decomp_memory.num_promoted_atoms(),
            "promoted_labels": promoted_labels,
        }

    def has_attention_substrate(self) -> bool:
        """어텐션 0% 감사: 임베딩 차분 어텐션 또는 레거시 N×N 소프트맥스 채널 포함 여부."""
        has_emb = self.emb_substrate is not None
        has_legacy_ch = self.engine is not None and ("channel" in self.engine.enabled_law_names)
        return bool(has_emb or has_legacy_ch)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# 공식 프로젝트 명칭 별칭: 헬릭스(Helix) 모델
HelixModel = CoordSpaceModel
