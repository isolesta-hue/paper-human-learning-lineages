r"""Step 5.8C: 체성감각 피질 S1 + 로보틱스 접촉/촉각 센서 파동 인코더 (`TactileWaveCortex`, `0% Attention · 0-BP`).

인간 손끝의 4대 기계·온도 수용기(Merkel 정적 압력 · Meissner 저주파 미끄럼 진동 · Pacinian 고주파 질감/충돌 진동 ·
온도 수용기)와 로보틱스 3축 힘/전단력 마찰원뿔(Coulomb Friction Cone) 물리 법칙을 다미의
`20×20×20` 좌표계 및 `D=256` 복소 파동 공간으로 통합한다.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass
class TactileReading:
    """로봇 촉각 패드 / 인간 손끝 4대 감각 수용기 입력 패킷."""

    pressure_grid: np.ndarray                            # (H, W) 정적 수직 압력 격자 (N/cm², >=0)
    force_xyz: Tuple[float, float, float] = (0.0, 0.0, 0.0)   # (Fx 전단, Fy 전단, Fz 수직압력) in N
    vibration_wave: Optional[np.ndarray] = None          # 고주파 미세 진동 파형 (예: 1 kHz 샘플링)
    vibration_sr: int = 1000
    temperature_c: float = 25.0                          # 접촉 온도 (°C)
    indentation_mm: float = 0.0                          # 눌림 깊이 (mm) -> 경도/탄성 추정용!
    friction_coeff: float = 0.45                         # 기준 정지마찰계수 μ (미끄럼 경보용)


@dataclass
class TactilePercept:
    """체성감각 피질 S1 인코딩 결과."""

    wave: np.ndarray                                     # complex64 (D,) 단위 노름 복소 파동
    particles_3d: List[Tuple[str, Tuple[float, float, float], float]]
    in_contact: bool
    hardness_ko: str                                     # 미접촉 | 단단함(강체) | 보통 | 부드러움(탄성)
    texture_ko: str                                      # 매끄러움 | 미세 질감 | 거칠음/진동
    thermal_ko: str                                      # 차가움 | 미지근함 | 따뜻함 | 뜨거움(위험!)
    contact_shape_ko: str                                # 미접촉 | 점 접촉 | 모서리/선 | 평면 접촉
    slip_detected: bool                                  # 쿨롱 마찰원뿔 기반 미끄러짐 경보!
    shear_ratio: float                                   # sqrt(Fx^2+Fy^2) / Fz
    normal_force_n: float
    stiffness_n_per_mm: float
    snr: float
    ascii_tactile_map: str
    summary_ko: str
    features: Dict[str, float] = field(default_factory=dict)


def _render_ascii_tactile(grid: np.ndarray, title: str = "S1 촉각 압력 지도") -> str:
    ramp = " .:-=+*#%@"
    g = np.asarray(grid, dtype=np.float32)
    mx = float(g.max())
    gn = g / mx if mx > 1e-6 else np.zeros_like(g)
    h, w = gn.shape
    lines = [f"┌─ {title} ({h}×{w})"]
    for r in range(h):
        row = "".join(ramp[min(len(ramp) - 1, int(gn[r, c] * len(ramp)))] * 2 for c in range(w))
        lines.append("│" + row + "│")
    lines.append("└" + "─" * (w * 2) + "┘")
    return "\n".join(lines)


class TactileWaveCortex:
    """0% Attention · 0-BP 로보틱스·생체 모방 체성감각 피질 S1 파동 인코더."""

    def __init__(self, wave_dim: int = 256, seed: int = 5803) -> None:
        self.wave_dim = int(wave_dim)
        self._feat_dim = 48
        rng = np.random.default_rng(seed)
        phases = rng.uniform(-math.pi, math.pi, size=(self.wave_dim, self._feat_dim)).astype(np.float32)
        self._proj_complex = (np.cos(phases) + 1j * np.sin(phases)).astype(np.complex64) / math.sqrt(self._feat_dim)

    def encode_touch(self, reading: TactileReading, label_hint: str = "") -> TactilePercept:
        grid = np.maximum(0.0, np.asarray(reading.pressure_grid, dtype=np.float32))
        if grid.ndim != 2:
            grid = grid.reshape(4, -1)
        h, w = grid.shape
        fx, fy, fz_in = reading.force_xyz
        grid_sum = float(grid.sum())
        fz = max(float(fz_in), grid_sum)
        shear = math.hypot(fx, fy)
        in_contact = bool(fz > 0.05 or float(grid.max()) > 0.05)

        # 1) 쿨롱 마찰원뿔 미끄럼 판별 (Robotics Slip Detection: |F_t| / F_n > μ)
        shear_ratio = (shear / max(1e-6, fz)) if in_contact else 0.0
        slip_by_cone = bool(in_contact and shear_ratio > reading.friction_coeff)

        # 2) Meissner(10~60Hz 미끄럼 떨림) & Pacinian(80~450Hz 질감·충격 진동) 스펙트럼 분해
        meissner_e = 0.0
        pacinian_e = 0.0
        vib_bins = np.zeros(8, dtype=np.float32)
        if reading.vibration_wave is not None and len(reading.vibration_wave) >= 16:
            vw = np.asarray(reading.vibration_wave, dtype=np.float32).ravel()
            vw = vw - vw.mean()
            mag = np.abs(np.fft.rfft(vw * np.hanning(len(vw))))
            freqs = np.fft.rfftfreq(len(vw), d=1.0 / max(100, reading.vibration_sr))
            m_meis = (freqs >= 10.0) & (freqs < 65.0)
            m_paci = (freqs >= 65.0) & (freqs <= 450.0)
            meissner_e = float(np.sqrt(np.mean(mag[m_meis] ** 2))) if np.any(m_meis) else 0.0
            pacinian_e = float(np.sqrt(np.mean(mag[m_paci] ** 2))) if np.any(m_paci) else 0.0
            edges = np.linspace(5.0, min(480.0, 0.48 * reading.vibration_sr), 9)
            for bi in range(8):
                mb = (freqs >= edges[bi]) & (freqs < edges[bi + 1])
                if np.any(mb):
                    vib_bins[bi] = float(np.log1p(mag[mb].mean()))
            vib_bins = vib_bins / max(1e-6, float(np.linalg.norm(vib_bins)))

        slip_detected = bool(slip_by_cone or (in_contact and meissner_e > 4.5 and shear_ratio > 0.25))

        # 3) 강성(Hardness: Fz / indentation_mm) & 질감(Texture) & 온도(Thermal) & 접촉 형상
        if not in_contact:
            stiffness = 0.0
            hardness_ko = "미접촉"
            contact_shape_ko = "미접촉"
            texture_ko = "없음"
            cx_n, cy_n = 0.5, 0.5
            active_area = 0.0
        else:
            indent = max(0.05, float(reading.indentation_mm)) if reading.indentation_mm > 0 else 0.5
            stiffness = fz / indent  # N/mm: 단단한 금속/돌 > 8.0, 부드러운 스펀지/공 < 2.0
            if stiffness >= 6.0:
                hardness_ko = "단단함(강체)"
            elif stiffness <= 2.2:
                hardness_ko = "부드러움(탄성)"
            else:
                hardness_ko = "보통 경도"

            active_mask = grid > max(0.05, 0.2 * float(grid.max()))
            active_area = float(active_mask.mean())
            ys, xs = np.nonzero(active_mask)
            if len(xs) > 0:
                cx_n = float(xs.mean()) / max(1.0, w - 1)
                cy_n = float(ys.mean()) / max(1.0, h - 1)
                bw = int(xs.max() - xs.min() + 1)
                bh = int(ys.max() - ys.min() + 1)
                asp = max(bw, bh) / max(1.0, min(bw, bh))
                if active_area < 0.16:
                    contact_shape_ko = "점 접촉"
                elif asp >= 2.2:
                    contact_shape_ko = "모서리/선"
                else:
                    contact_shape_ko = "평면 접촉"
            else:
                cx_n, cy_n = 0.5, 0.5
                contact_shape_ko = "점 접촉"

            if pacinian_e >= 4.0:
                texture_ko = "거칠음/강진동"
            elif pacinian_e >= 1.2:
                texture_ko = "미세 질감"
            else:
                texture_ko = "매끄러움"

        tc = float(reading.temperature_c)
        if tc < 15.0:
            thermal_ko = "차가움"
        elif tc < 32.0:
            thermal_ko = "미지근함"
        elif tc < 48.0:
            thermal_ko = "따뜻함"
        else:
            thermal_ko = "뜨거움(위험!)"

        # 4) 4×4 압력 풀링(16) + 진동 8밴드(8) + 물리 속성(24) = 48차원 -> D=256 복소 파동
        p4 = np.zeros(16, dtype=np.float32)
        for gy_i in range(4):
            for gx_i in range(4):
                r0, r1 = int(gy_i * h / 4), max(int((gy_i + 1) * h / 4), int(gy_i * h / 4) + 1)
                c0, c1 = int(gx_i * w / 4), max(int((gx_i + 1) * w / 4), int(gx_i * w / 4) + 1)
                p4[gy_i * 4 + gx_i] = float(grid[r0:r1, c0:c1].mean())
        p4_n = p4 / max(1e-6, float(np.linalg.norm(p4)))

        hard_oh = np.array(
            [
                1.0 if "단단" in hardness_ko else 0.0,
                1.0 if "부드" in hardness_ko else 0.0,
                1.0 if "보통" in hardness_ko else 0.0,
                1.0 if "거칠" in texture_ko else 0.0,
                1.0 if "매끄" in texture_ko else 0.0,
                1.0 if slip_detected else 0.0,
                1.0 if "차가" in thermal_ko else 0.0,
                1.0 if "뜨거" in thermal_ko else 0.0,
                1.0 if "점 접촉" in contact_shape_ko else 0.0,
                1.0 if "모서리" in contact_shape_ko else 0.0,
                1.0 if "평면" in contact_shape_ko else 0.0,
                1.0 if in_contact else 0.0,
            ],
            dtype=np.float32,
        )
        scalars_12 = np.array(
            [
                min(1.0, fz / 20.0),
                min(1.0, shear / 10.0),
                min(1.0, shear_ratio / 1.5),
                min(1.0, stiffness / 15.0),
                float(np.clip((tc - 0.0) / 80.0, 0.0, 1.0)),
                min(1.0, meissner_e / 10.0),
                min(1.0, pacinian_e / 10.0),
                active_area,
                cx_n,
                cy_n,
                float(np.clip(fx / 10.0, -1.0, 1.0)),
                float(np.clip(fy / 10.0, -1.0, 1.0)),
            ],
            dtype=np.float32,
        )
        feat48 = np.concatenate([p4_n * 1.4, vib_bins * 1.6, hard_oh * 2.2, scalars_12 * 1.3]).astype(np.float32)
        wave_vec = self._proj_complex @ feat48
        nrm = float(np.linalg.norm(wave_vec))
        if nrm > 1e-9:
            wave_vec = (wave_vec / nrm).astype(np.complex64)

        snr = float(np.clip(0.35 + 0.65 * min(1.0, fz / 4.0), 0.05, 1.0)) if in_contact else 0.02

        # 20×20×20 자기중심 좌표계: 촉각 접촉은 항상 나(Self=[10,10,10]) 바로 앞 z≈10.5에 위치!
        tx = float(np.clip(8.0 + 4.0 * cx_n, 6.0, 14.0))
        ty = float(np.clip(12.0 - 4.0 * cy_n, 6.0, 14.0))
        particles_3d = [(label_hint or f"touch_{hardness_ko}", (tx, ty, 10.5), min(1.0, fz / 10.0))]

        ascii_map = _render_ascii_tactile(
            grid,
            title=f"S1 촉각 지도: {hardness_ko}/{texture_ko}/{thermal_ko}{' [미끄럼!]' if slip_detected else ''}",
        )
        summary = (
            f"체성감각 S1 관측: {'접촉' if in_contact else '미접촉'} | 경도={hardness_ko}, 질감={texture_ko}, "
            f"온도={tc:.1f}°C({thermal_ko}), 형상={contact_shape_ko}, 수직힘={fz:.2f}N, 미끄럼={'경보!' if slip_detected else '안정'}"
        )
        return TactilePercept(
            wave=wave_vec,
            particles_3d=particles_3d,
            in_contact=in_contact,
            hardness_ko=hardness_ko,
            texture_ko=texture_ko,
            thermal_ko=thermal_ko,
            contact_shape_ko=contact_shape_ko,
            slip_detected=slip_detected,
            shear_ratio=shear_ratio,
            normal_force_n=fz,
            stiffness_n_per_mm=stiffness,
            snr=snr,
            ascii_tactile_map=ascii_map,
            summary_ko=summary,
            features={"meissner_e": meissner_e, "pacinian_e": pacinian_e, "temp_c": tc},
        )
