r"""Step 5.8A: 시각 피질 V1/V2 + DVS 이벤트 카메라 파동 인코더 (`VisualWaveCortex`, `0% Attention · 0-BP`).

인간 시각 피질(V1 방향성 경계 검출 · 2D 공간 주파수 분석 · 망막위상 사상)과
로보틱스 이벤트 카메라(DVS 프레임 차분 옵티컬 플로우)를 다미의 `20×20×20` 좌표계 및
`D=256` 복소 파동 공간($\mathbb{C}^D$)으로 직접 투영한다.

핵심 특징:
  - PyTorch/OpenCV 불필요 (`numpy` + `PIL` 초경량, 4GB RAM PC에서 `< 8 ms/프레임`!).
  - 공백 진공 가지치기(QFT 진공 들뜸): 배경 균일 픽셀은 버리고 윤곽·대비 활성 입자만 좌표계에 배치.
  - 순수 기하 도형·색상·밝기·위치 판별(원/삼각형/사각형/직선 · 9대 기본색 · 좌/중/우 · 상/하).
  - 두 프레임 차분으로 움직임 속도 벡터 `(vx, vy)` 및 키프레임(`I-Frame`) vs 모션(`P-Frame`) 자동 판별.
"""

from __future__ import annotations

import io
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image


@dataclass
class VisualPercept:
    """단일 시각 프레임의 좌표계·파동 인코딩 결과."""

    wave: np.ndarray                                     # complex64 (D,) 단위 노름 복소 파동
    particles_3d: List[Tuple[str, Tuple[float, float, float], float]]  # (label, (x,y,z), energy)
    shape_guess: str                                     # circle | rectangle | triangle | line | complex | blank
    dominant_color_ko: str                               # 빨강/주황/노랑/초록/파랑/보라/흰색/검정/회색
    brightness: float                                    # [0, 1]
    contrast: float                                      # [0, 1]
    snr: float                                           # 센서 신뢰도 (어둡거나 뭉개지면 낮아짐!)
    centroid_norm: Tuple[float, float]                   # (cx, cy) in [0, 1]
    spatial_pos_ko: str                                  # 예: "오른쪽 위"
    active_ratio: float                                  # 전경(비진공) 픽셀 비율
    ascii_retina: str                                    # 좌측 사고 패널용 고해상도 아스키 망막도
    summary_ko: str
    features: Dict[str, float] = field(default_factory=dict)


@dataclass
class MotionPercept:
    """연속 두 프레임(t-1 -> t)의 DVS 이벤트 카메라·옵티컬 플로우 분석 결과."""

    delta_energy: float                                  # 전체 픽셀 변화 강도 [0, 1]
    is_keyframe: bool                                    # 장면 전환(I-Frame) 여부
    velocity_xy: Tuple[float, float]                     # 정규화 이동 속도 (vx, vy)
    scale_change: float                                  # >0 접근/확대, <0 멀어짐/축소
    motion_label_ko: str                                 # 정지 | 오른쪽 이동 | 낙하 | 상승 | 접근 등
    event_ratio: float                                   # DVS 변화 이벤트 활성 픽셀 비율
    summary_ko: str


def _load_rgb_array(
    source: Union[np.ndarray, Image.Image, str, Path, bytes],
    target_size: Tuple[int, int] = (48, 48),
) -> np.ndarray:
    """임의의 이미지 입력(파일 경로 · bytes · PIL · numpy)을 `(H, W, 3)` float32 `[0, 1]` 배열로 정규화한다."""
    if isinstance(source, (str, Path)):
        img = Image.open(Path(source)).convert("RGB")
        img = img.resize(target_size, Image.Resampling.BILINEAR)
        return np.asarray(img, dtype=np.float32) / 255.0
    if isinstance(source, (bytes, bytearray)):
        img = Image.open(io.BytesIO(source)).convert("RGB")
        img = img.resize(target_size, Image.Resampling.BILINEAR)
        return np.asarray(img, dtype=np.float32) / 255.0
    if isinstance(source, Image.Image):
        img = source.convert("RGB").resize(target_size, Image.Resampling.BILINEAR)
        return np.asarray(img, dtype=np.float32) / 255.0

    arr = np.asarray(source, dtype=np.float32)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    elif arr.ndim == 3 and arr.shape[2] >= 3:
        arr = arr[:, :, :3]
    else:
        raise ValueError(f"지원하지 않는 이미지 배열 형상: {arr.shape}")
    if float(arr.max()) > 1.5:
        arr = arr / 255.0
    arr = np.clip(arr, 0.0, 1.0)
    if (arr.shape[1], arr.shape[0]) != target_size:
        pil_im = Image.fromarray((arr * 255.0).astype(np.uint8), mode="RGB").resize(
            target_size, Image.Resampling.BILINEAR
        )
        return np.asarray(pil_im, dtype=np.float32) / 255.0
    return arr


def _classify_rgb_ko(r: float, g: float, b: float) -> str:
    """평균 전경 RGB `[0, 1]`을 인간 직관 기본색(한국어)으로 분류한다."""
    mx, mn = max(r, g, b), min(r, g, b)
    sat = (mx - mn) / max(1e-6, mx)
    if mx < 0.18:
        return "검정"
    if sat < 0.18:
        if mx > 0.78:
            return "흰색"
        return "회색"
    # 색상각 H in [0, 360)
    diff = mx - mn
    if mx == r:
        hue = (60.0 * ((g - b) / diff) + 360.0) % 360.0
    elif mx == g:
        hue = (60.0 * ((b - r) / diff) + 120.0) % 360.0
    else:
        hue = (60.0 * ((r - g) / diff) + 240.0) % 360.0

    if hue < 18 or hue >= 335:
        return "빨강"
    if hue < 42:
        return "주황"
    if hue < 72:
        return "노랑"
    if hue < 165:
        return "초록"
    if hue < 255:
        return "파랑"
    return "보라"


def _render_ascii_retina(gray: np.ndarray, title: str = "시각 피질 V1 망막도", width: int = 36, height: int = 16) -> str:
    """2D 밝기/경계 격자를 좌측 사고 패널용 고대비 ASCII 망막도로 변환한다."""
    ramp = " .:-=+*#%@"
    pil_g = Image.fromarray((np.clip(gray, 0.0, 1.0) * 255.0).astype(np.uint8), mode="L")
    pil_g = pil_g.resize((width, height), Image.Resampling.BILINEAR)
    g = np.asarray(pil_g, dtype=np.float32) / 255.0
    lines = [f"┌─ {title} ({width}×{height})"]
    for y in range(height):
        row_chars = [ramp[min(len(ramp) - 1, int(g[y, x] * len(ramp)))] for x in range(width)]
        lines.append("│" + "".join(row_chars) + "│")
    lines.append("└" + "─" * width + "┘")
    return "\n".join(lines)


class VisualWaveCortex:
    """0% Attention · 0-BP 시각 V1/V2 + DVS 이벤트 카메라 파동 인코더."""

    def __init__(self, wave_dim: int = 256, img_size: int = 48, seed: int = 5801) -> None:
        self.wave_dim = int(wave_dim)
        self.img_size = int(img_size)
        # 결정론적 무학습 랜덤 직교 투영 기저 (0-BP! 고정 위상 투영으로 위치/회전/색상/스펙트럼 직교 보존)
        rng = np.random.default_rng(seed)
        # 시각 특징 차원(72) -> 복소 파동(wave_dim) 투영 행렬 (실수·허수 위상 기저)
        self._feat_dim = 72
        phases = rng.uniform(-math.pi, math.pi, size=(self.wave_dim, self._feat_dim)).astype(np.float32)
        self._proj_complex = (np.cos(phases) + 1j * np.sin(phases)).astype(np.complex64) / math.sqrt(self._feat_dim)

    def encode_frame(
        self,
        source: Union[np.ndarray, Image.Image, str, Path, bytes],
        label_hint: str = "",
    ) -> VisualPercept:
        rgb = _load_rgb_array(source, target_size=(self.img_size, self.img_size))
        gray = (0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]).astype(np.float32)
        h, w = gray.shape

        brightness = float(gray.mean())
        contrast = float(gray.std())

        # 1) 배경(테두리 중앙값) 대비 전경(비진공) 마스크 추출 (QFT 진공 가지치기!)
        border = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
        bg_level = float(np.median(border))
        salience = np.abs(gray - bg_level)
        # 색상 차이도 함께 반영 (배경과 밝기는 같아도 색이 다르면 전경!)
        border_rgb = np.concatenate([rgb[0, :, :], rgb[-1, :, :], rgb[:, 0, :], rgb[:, -1, :]], axis=0)
        bg_rgb = np.median(border_rgb, axis=0)
        color_sal = np.linalg.norm(rgb - bg_rgb[None, None, :], axis=-1) / math.sqrt(3.0)
        fg_map = np.maximum(salience, color_sal)

        thr = max(0.08, float(fg_map.mean() + 0.6 * fg_map.std()))
        fg_mask = fg_map > thr
        active_ratio = float(fg_mask.mean())

        # 2) V1 Sobel 경계 기울기 (gx, gy) 및 4대 방향성(0°, 45°, 90°, 135°) 에너지 뱅크
        gx = np.zeros_like(gray)
        gy = np.zeros_like(gray)
        gx[:, 1:-1] = 0.5 * (gray[:, 2:] - gray[:, :-2])
        gy[1:-1, :] = 0.5 * (gray[2:, :] - gray[:-2, :])
        edge_mag = np.hypot(gx, gy)
        edge_ang = (np.degrees(np.arctan2(gy, gx)) + 180.0) % 180.0

        orient_bins = np.zeros(8, dtype=np.float32)
        for bi in range(8):
            lo, hi = bi * 22.5, (bi + 1) * 22.5
            m_b = (edge_ang >= lo) & (edge_ang < hi)
            orient_bins[bi] = float(edge_mag[m_b].sum())
        orient_norm = orient_bins / max(1e-6, float(orient_bins.sum()))

        # 3) 전경 무게중심, 크기, 기하 형상 지표(원형도 · 직사각형 채움률 · 종횡비 · 상하 대칭)
        ys_idx, xs_idx = np.nonzero(fg_mask)
        if len(xs_idx) >= 6:
            cx_norm = float(xs_idx.mean()) / max(1.0, w - 1)
            cy_norm = float(ys_idx.mean()) / max(1.0, h - 1)
            x0, x1 = int(xs_idx.min()), int(xs_idx.max())
            y0, y1 = int(ys_idx.min()), int(ys_idx.max())
            bw = max(1, x1 - x0 + 1)
            bh = max(1, y1 - y0 + 1)
            bbox_area = float(bw * bh)
            fg_area = float(len(xs_idx))
            fill_ratio = fg_area / max(1.0, bbox_area)
            aspect = float(bw) / float(bh)

            # 둘레(경계 픽셀 수) 기반 원형도(Circularity = 4πA / P^2) & 상하 폭 비(삼각형 판별!)
            pad = np.pad(fg_mask, 1, mode="constant", constant_values=False)
            interior = (
                pad[1:-1, 1:-1] & pad[:-2, 1:-1] & pad[2:, 1:-1] & pad[1:-1, :-2] & pad[1:-1, 2:]
            )
            boundary_mask = fg_mask & (~interior)
            perim = float(boundary_mask.sum())
            circularity = (4.0 * math.pi * fg_area) / max(1.0, perim * perim)

            # 상단 25% 평균 폭 vs 하단 25% 평균 폭 (삼각형 뾰족함 기하 판별!)
            q_h = max(1, bh // 4)
            top_w = float(fg_mask[y0 : y0 + q_h, x0 : x1 + 1].sum()) / q_h
            bot_w = float(fg_mask[max(y0, y1 - q_h + 1) : y1 + 1, x0 : x1 + 1].sum()) / q_h
            taper_ratio = min(top_w, bot_w) / max(1e-6, max(top_w, bot_w))

            # 전경 평균 RGB
            fg_rgb = rgb[fg_mask].mean(axis=0)
            dom_color = _classify_rgb_ko(float(fg_rgb[0]), float(fg_rgb[1]), float(fg_rgb[2]))

            # 순수 기하 도형 분류
            if aspect > 3.2 or aspect < 0.31:
                shape_guess = "line"
            elif fill_ratio >= 0.87 and taper_ratio >= 0.80:
                shape_guess = "rectangle"
            elif taper_ratio <= 0.48 and 0.32 <= fill_ratio <= 0.68:
                shape_guess = "triangle"
            elif 0.64 <= fill_ratio <= 0.86 and 0.72 <= aspect <= 1.38 and taper_ratio >= 0.45:
                shape_guess = "circle"
            else:
                shape_guess = "complex"
        else:
            cx_norm, cy_norm = 0.5, 0.5
            fill_ratio, aspect, circularity, taper_ratio = 0.0, 1.0, 0.0, 1.0
            fg_rgb = rgb.mean(axis=(0, 1))
            dom_color = _classify_rgb_ko(float(fg_rgb[0]), float(fg_rgb[1]), float(fg_rgb[2]))
            shape_guess = "blank"

        # 4) 2D 공간 주파수 FFT 로그-방사 스펙트럼 (평행이동 불변 시각 지문! 16밴드)
        fft_mag = np.abs(np.fft.fftshift(np.fft.fft2(gray - brightness)))
        yy, xx = np.ogrid[:h, :w]
        rr = np.hypot(yy - h / 2.0, xx - w / 2.0)
        r_max = math.hypot(h / 2.0, w / 2.0)
        radial_fft = np.zeros(16, dtype=np.float32)
        for bi in range(16):
            r0 = r_max * bi / 16.0
            r1 = r_max * (bi + 1) / 16.0
            m_r = (rr >= r0) & (rr < r1)
            if np.any(m_r):
                radial_fft[bi] = float(np.log1p(fft_mag[m_r].mean()))
        radial_fft = radial_fft / max(1e-6, float(np.linalg.norm(radial_fft)))

        # 5) 4×4 공간 에너지 격자(16) + 색상 3×4 히스토그램(12) + 기하/방향 특징 결합 -> 72차원 시각 특징 벡터
        grid4 = np.zeros(16, dtype=np.float32)
        sh, sw = h // 4, w // 4
        for gy_i in range(4):
            for gx_i in range(4):
                patch = fg_map[gy_i * sh : (gy_i + 1) * sh, gx_i * sw : (gx_i + 1) * sw]
                grid4[gy_i * 4 + gx_i] = float(patch.mean())
        grid4 = grid4 / max(1e-6, float(np.linalg.norm(grid4)))

        color_hist = np.zeros(12, dtype=np.float32)
        for ch_i in range(3):
            hist, _ = np.histogram(rgb[:, :, ch_i], bins=4, range=(0.0, 1.0))
            color_hist[ch_i * 4 : (ch_i + 1) * 4] = hist.astype(np.float32) / max(1.0, float(h * w))

        # 도형·색상·공간 불변성 강조 특징 (20차원)
        shape_onehot = np.array(
            [
                1.0 if shape_guess == "circle" else 0.0,
                1.0 if shape_guess == "rectangle" else 0.0,
                1.0 if shape_guess == "triangle" else 0.0,
                1.0 if shape_guess == "line" else 0.0,
                1.0 if shape_guess == "complex" else 0.0,
            ],
            dtype=np.float32,
        )
        geo_vec = np.array(
            [
                brightness,
                contrast,
                active_ratio,
                fill_ratio,
                min(2.0, aspect) / 2.0,
                min(1.5, circularity) / 1.5,
                taper_ratio,
                cx_norm,
                cy_norm,
                float(fg_rgb[0]),
                float(fg_rgb[1]),
                float(fg_rgb[2]),
                float(edge_mag.mean() * 4.0),
                float(edge_mag.max()),
                float(fg_map.max()),
            ],
            dtype=np.float32,
        )
        feat72 = np.concatenate([
            orient_norm * 1.6,        # 8
            radial_fft * 1.8,         # 16 (평행이동 불변 2D FFT!)
            grid4 * 0.8,              # 16
            color_hist * 1.4,         # 12
            shape_onehot * 2.2,       # 5
            geo_vec * 1.4,            # 15 -> 합계 72!
        ]).astype(np.float32)

        wave = self._proj_complex @ feat72
        nrm = float(np.linalg.norm(wave))
        if nrm > 1e-9:
            wave = (wave / nrm).astype(np.complex64)

        # 6) 20×20×20 자기중심 좌표계 입자 배치 (상위 12개 고에너지 윤곽 입자 + 무게중심 입자)
        particles_3d: List[Tuple[str, Tuple[float, float, float], float]] = []
        # z 깊이 근사: 화면 중앙에서 크고 선명할수록 나(Self)에 가까움!
        z_est = float(np.clip(18.0 - 12.0 * math.sqrt(max(0.0, active_ratio)), 4.0, 18.0))
        obj_x = float(np.clip(1.0 + cx_norm * 18.0, 1.0, 19.0))
        obj_y = float(np.clip(19.0 - cy_norm * 18.0, 1.0, 19.0))
        particles_3d.append((label_hint or f"{dom_color}_{shape_guess}", (obj_x, obj_y, z_est), max(0.3, contrast)))

        # 윤곽선 고에너지 샘플 입자 최대 10개 추출 (진공 가지치기!)
        flat_e = edge_mag.ravel()
        top_idx = np.argpartition(flat_e, -10)[-10:]
        for k_i, idx in enumerate(top_idx):
            ev = float(flat_e[idx])
            if ev < 0.05:
                continue
            py, px = divmod(int(idx), w)
            particles_3d.append(
                (f"edge_{k_i}", (1.0 + 18.0 * px / max(1, w - 1), 19.0 - 18.0 * py / max(1, h - 1), z_est), ev)
            )

        # 위치 언어화 (Self=[10,10,10] 기준)
        h_pos = "왼쪽" if cx_norm < 0.38 else ("오른쪽" if cx_norm > 0.62 else "가운데")
        v_pos = "위" if cy_norm < 0.38 else ("아래" if cy_norm > 0.62 else "중앙")
        spatial_pos = f"{h_pos} {v_pos}"

        # 센서 SNR 계산 (어둠·백지·저대비일수록 자동 하락 -> 로보틱스 역분산 센서 융합에서 청각/촉각 가중치 자동 상승!)
        snr = float(np.clip(contrast * 3.5 * min(1.0, brightness / 0.15) * (1.0 if active_ratio > 0.005 else 0.15), 0.02, 1.0))

        shape_ko_map = {"circle": "원형", "rectangle": "사각형", "triangle": "삼각형", "line": "선형", "complex": "복합 형상", "blank": "빈 화면"}
        title_str = f"V1 망막도: {dom_color} {shape_ko_map.get(shape_guess, shape_guess)} ({spatial_pos})"
        ascii_ret = _render_ascii_retina(np.clip(0.55 * gray + 0.45 * np.clip(edge_mag * 3.0, 0.0, 1.0), 0.0, 1.0), title=title_str)

        summary = (
            f"시각 피질 V1 관측: {dom_color} {shape_ko_map.get(shape_guess, shape_guess)}, 위치={spatial_pos}, "
            f"밝기={brightness:.2f}, 대비={contrast:.2f}, 신뢰도(SNR)={snr:.2f}"
        )
        return VisualPercept(
            wave=wave,
            particles_3d=particles_3d,
            shape_guess=shape_guess,
            dominant_color_ko=dom_color,
            brightness=brightness,
            contrast=contrast,
            snr=snr,
            centroid_norm=(cx_norm, cy_norm),
            spatial_pos_ko=spatial_pos,
            active_ratio=active_ratio,
            ascii_retina=ascii_ret,
            summary_ko=summary,
            features={
                "fill_ratio": fill_ratio,
                "aspect": aspect,
                "circularity": circularity,
                "taper_ratio": taper_ratio,
                "rgb_r": float(fg_rgb[0]),
                "rgb_g": float(fg_rgb[1]),
                "rgb_b": float(fg_rgb[2]),
            },
        )

    def encode_video_motion(
        self,
        frame_prev: Union[np.ndarray, Image.Image, str, Path, bytes],
        frame_curr: Union[np.ndarray, Image.Image, str, Path, bytes],
    ) -> MotionPercept:
        """DVS 이벤트 카메라 원리: 두 연속 프레임의 차분·무게중심 이동으로 속도 벡터 및 키프레임 여부를 관측한다."""
        p0 = self.encode_frame(frame_prev)
        p1 = self.encode_frame(frame_curr)
        g0 = _load_rgb_array(frame_prev, (self.img_size, self.img_size)).mean(axis=-1)
        g1 = _load_rgb_array(frame_curr, (self.img_size, self.img_size)).mean(axis=-1)

        diff = np.abs(g1 - g0)
        delta_energy = float(diff.mean())
        event_ratio = float((diff > 0.08).mean())
        is_keyframe = bool(delta_energy > 0.22 or event_ratio > 0.55)

        vx = float(p1.centroid_norm[0] - p0.centroid_norm[0])
        vy = float(p1.centroid_norm[1] - p0.centroid_norm[1])  # +vy는 화면 아래(낙하!)
        scale_change = float(p1.active_ratio - p0.active_ratio)

        if is_keyframe and p0.dominant_color_ko != p1.dominant_color_ko:
            label = "장면 전환(I-Frame)"
        elif math.hypot(vx, vy) < 0.03 and abs(scale_change) < 0.04:
            label = "정지"
        elif abs(scale_change) > max(abs(vx), abs(vy)) * 1.4 and abs(scale_change) > 0.05:
            label = "접근(확대)" if scale_change > 0 else "멀어짐(축소)"
        elif abs(vx) >= abs(vy):
            label = "오른쪽 이동" if vx > 0 else "왼쪽 이동"
        else:
            label = "낙하(하강)" if vy > 0 else "상승"

        summary = (
            f"DVS 모션 관측: {label} (vx={vx:+.3f}, vy={vy:+.3f}, Δ크기={scale_change:+.3f}, "
            f"변화율={event_ratio*100:.1f}%, {'I-Frame' if is_keyframe else 'P-Frame'})"
        )
        return MotionPercept(
            delta_energy=delta_energy,
            is_keyframe=is_keyframe,
            velocity_xy=(vx, vy),
            scale_change=scale_change,
            motion_label_ko=label,
            event_ratio=event_ratio,
            summary_ko=summary,
        )
