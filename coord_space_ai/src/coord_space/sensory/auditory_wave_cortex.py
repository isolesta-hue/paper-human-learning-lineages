r"""Step 5.8B: 청각 피질 A1 달팽이관 로그-옥타브 파동 인코더 + 양이 음원 위치 (`AuditoryWaveCortex`, `0% Attention · 0-BP`).

인간 달팽이관의 음정 지도(Tonotopic Log-Octave Filterbank) — Step 5.7의 `InfiniteStaffParticle`(무한 오선지)와
수학적으로 동일한 로그-주파수 좌표계 — 와 로보틱스 양이 음원 위치 추정(ITD/ILD)을 구현한다.

핵심 특징:
  - 표준 `wave` + `numpy.fft.rfft`만으로 동작 (외부 오디오 라이브러리 0개!).
  - 32개 로그-옥타브 대역(60 Hz ~ 7,500 Hz) STFT 스펙트로그램 + 기본 주파수(`f0`) + 배음성 + 리듬/임펄스 판별.
  - 스테레오(2채널) 입력 시 좌·우 귀 시간차(ITD)와 강도차(ILD)로 음원의 3D 방위각 `θ ∈ [-90°, +90°]`을 추정해
    `Self=[10,10,10]` 기준 3D 좌표계에 소리 입자를 정확히 배치!
  - 좌측 사고 패널용 ASCII 로그-옥타브 악보 스펙트로그램 실시간 출력.
"""

from __future__ import annotations

import math
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np


@dataclass
class AuditoryPercept:
    """오디오 파형/WAV의 청각 피질 A1 인코딩 결과."""

    wave: np.ndarray                                     # complex64 (D,) 단위 노름 복소 파동
    particles_3d: List[Tuple[str, Tuple[float, float, float], float]]
    sound_class_ko: str                                  # 침묵 | 저음 순음/화음 | 중음 화음 | 고음 화음 | 충격/타격음 | 잡음/마찰음 | 음성/리듬 신호
    pitch_hz: float                                      # 추정 기본 주파수 f0 (Hz, 0이면 비주기)
    octave_staff: float                                  # 무한 오선지 옥타브 위치 log2(f0 / 440)
    spectral_centroid_hz: float                          # 음색 밝기 중심 주파수
    loudness_rms: float                                  # [0, 1]
    harmonicity: float                                   # [0, 1] 1에 가까울수록 맑은 음정/화음
    impulsiveness: float                                 # 피크/RMS 비 (충격음/박수/충돌 감지!)
    azimuth_deg: float                                   # 스테레오 음원 방위각 (-90° 왼쪽 ~ +90° 오른쪽)
    direction_ko: str                                    # 왼쪽 | 정면 | 오른쪽
    snr: float                                           # 청각 신호 신뢰도
    ascii_spectrogram: str                               # 좌측 사고 패널용 무한 오선지 ASCII 스펙트로그램
    summary_ko: str
    features: Dict[str, float] = field(default_factory=dict)


def load_wav_pcm(path: Union[str, Path]) -> Tuple[np.ndarray, int]:
    """표준 Python `wave` 모듈로 8/16/32-bit 모노·스테레오 WAV를 `float32 [-1, 1]` 배열로 읽는다."""
    with wave.open(str(path), "rb") as wf:
        n_ch = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sr = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if sampwidth == 1:
        arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sampwidth == 2:
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 4:
        arr = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"지원하지 않는 WAV 비트 깊이: {sampwidth * 8}-bit")

    if n_ch >= 2:
        arr = arr.reshape(-1, n_ch)[:, :2]
    return arr, int(sr)


def save_wav_pcm(path: Union[str, Path], pcm: np.ndarray, sample_rate: int = 16000) -> Path:
    """테스트·녹음용 float32 `[-1, 1]` 모노/스테레오 PCM 배열을 표준 16-bit WAV로 저장한다."""
    arr = np.asarray(pcm, dtype=np.float32)
    n_ch = 1 if arr.ndim == 1 else int(arr.shape[1])
    clipped = np.clip(arr, -1.0, 1.0)
    int16 = (clipped * 32767.0).astype(np.int16)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(p), "wb") as wf:
        wf.setnchannels(n_ch)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(int16.tobytes())
    return p


def _render_ascii_spectrogram(log_spec: np.ndarray, title: str = "A1 로그-옥타브 오선지 스펙트로그램") -> str:
    """`(n_bands, n_frames)` 로그-옥타브 스펙트로그램을 고음(위)~저음(아래) ASCII 악보로 그린다."""
    ramp = " .:-=+*#%@"
    nb, nt = log_spec.shape
    # 높이 12줄(고음->저음), 폭 32칸으로 리샘플
    h_out, w_out = 12, 32
    y_idx = np.linspace(nb - 1, 0, h_out).astype(int)
    x_idx = np.linspace(0, max(0, nt - 1), w_out).astype(int)
    sub = log_spec[np.ix_(y_idx, x_idx)]
    mx = float(sub.max())
    if mx > 1e-9:
        sub = sub / mx
    lines = [f"┌─ {title} (고음↑ / 저음↓)"]
    for r in range(h_out):
        tag = "Hi" if r == 0 else ("Md" if r == h_out // 2 else ("Lo" if r == h_out - 1 else "  "))
        row = "".join(ramp[min(len(ramp) - 1, int(sub[r, c] * len(ramp)))] for c in range(w_out))
        lines.append(f"│{tag}│{row}│")
    lines.append("└──┴" + "─" * w_out + "┘")
    return "\n".join(lines)


class AuditoryWaveCortex:
    """0% Attention · 0-BP 달팽이관 로그-옥타브 청각 피질 + 양이 방위각 추정기."""

    def __init__(self, wave_dim: int = 256, n_bands: int = 32, seed: int = 5802) -> None:
        self.wave_dim = int(wave_dim)
        self.n_bands = int(n_bands)
        self._feat_dim = n_bands * 2 + 16  # 평균 스펙트럼(32) + 시간 변화량(32) + 음향 물리 특징(16) = 80
        rng = np.random.default_rng(seed)
        phases = rng.uniform(-math.pi, math.pi, size=(self.wave_dim, self._feat_dim)).astype(np.float32)
        self._proj_complex = (np.cos(phases) + 1j * np.sin(phases)).astype(np.complex64) / math.sqrt(self._feat_dim)

    def encode_audio(
        self,
        source: Union[np.ndarray, str, Path],
        sample_rate: int = 16000,
        label_hint: str = "",
    ) -> AuditoryPercept:
        if isinstance(source, (str, Path)):
            pcm, sample_rate = load_wav_pcm(source)
        else:
            pcm = np.asarray(source, dtype=np.float32)

        # 1) 스테레오 양이 음원 위치 추정 (ITD 시간차 + ILD 강도차!)
        azimuth_deg = 0.0
        if pcm.ndim == 2 and pcm.shape[1] >= 2:
            left = pcm[:, 0].astype(np.float32)
            right = pcm[:, 1].astype(np.float32)
            mono = 0.5 * (left + right)
            l_rms = float(np.sqrt(np.mean(left * left) + 1e-12))
            r_rms = float(np.sqrt(np.mean(right * right) + 1e-12))
            # ILD (-1 왼쪽 ~ +1 오른쪽)
            ild = (r_rms - l_rms) / max(1e-6, r_rms + l_rms)
            # ITD 교차상관 (인간 양귀 최대 지연 ~0.7ms -> ±12샘플 @ 16kHz)
            max_lag = max(2, int(round(0.00075 * sample_rate)))
            seg_len = min(len(left), 4096)
            l_seg = left[:seg_len] - left[:seg_len].mean()
            r_seg = right[:seg_len] - right[:seg_len].mean()
            best_lag = 0
            best_cc = -1e18
            for lag in range(-max_lag, max_lag + 1):
                if lag >= 0:
                    cc = float(np.dot(l_seg[lag:], r_seg[: seg_len - lag]))
                else:
                    cc = float(np.dot(l_seg[: seg_len + lag], r_seg[-lag:]))
                if cc > best_cc:
                    best_cc = cc
                    best_lag = lag
            # lag > 0 이면 right가 먼저 도달 -> 음원이 오른쪽(+)!
            itd_norm = float(best_lag) / float(max_lag)
            azimuth_deg = float(np.clip((0.55 * ild + 0.45 * itd_norm) * 90.0, -90.0, 90.0))
        else:
            mono = pcm.reshape(-1).astype(np.float32)

        if len(mono) < 64:
            mono = np.pad(mono, (0, 64 - len(mono)))

        # 2) 시간 영역 물리량 (RMS 크기, 충격도/피크비, 영교차율 ZCR)
        rms = float(np.sqrt(np.mean(mono * mono)))
        peak = float(np.max(np.abs(mono)))
        impulsiveness = float(peak / max(1e-6, rms))  # 순음 ~1.41, 충격음 > 4.0!
        zcr = float(np.mean(mono[:-1] * mono[1:] < 0.0))

        # 3) 달팽이관 로그-옥타브 STFT 스펙트로그램 (60 Hz ~ min(7500, sr/2))
        win_len = min(512, max(64, 1 << int(math.floor(math.log2(len(mono))))))
        hop = max(32, win_len // 2)
        window = np.hanning(win_len).astype(np.float32)
        n_frames = max(1, 1 + (len(mono) - win_len) // hop)
        freqs = np.fft.rfftfreq(win_len, d=1.0 / max(1000, sample_rate))

        f_lo = 60.0
        f_hi = min(7500.0, 0.48 * sample_rate)
        band_edges = np.geomspace(f_lo, max(f_lo * 2.0, f_hi), self.n_bands + 1)

        spec_mat = np.zeros((self.n_bands, n_frames), dtype=np.float32)
        full_mag_acc = np.zeros(len(freqs), dtype=np.float32)
        frame_energies = np.zeros(n_frames, dtype=np.float32)

        for fi in range(n_frames):
            st = fi * hop
            seg = mono[st : st + win_len]
            if len(seg) < win_len:
                seg = np.pad(seg, (0, win_len - len(seg)))
            mag = np.abs(np.fft.rfft(seg * window)).astype(np.float32)
            full_mag_acc += mag
            frame_energies[fi] = float(np.sqrt(np.mean(seg * seg)))
            for bi in range(self.n_bands):
                m_f = (freqs >= band_edges[bi]) & (freqs < band_edges[bi + 1])
                if np.any(m_f):
                    spec_mat[bi, fi] = float(np.log1p(mag[m_f].mean() * 10.0))

        mean_spec = spec_mat.mean(axis=1)
        std_spec = spec_mat.std(axis=1)
        mean_spec_n = mean_spec / max(1e-6, float(np.linalg.norm(mean_spec)))
        std_spec_n = std_spec / max(1e-6, float(np.linalg.norm(std_spec)))

        # 4) 기본 주파수(f0), 스펙트럼 중심(음색 밝기), 배음성(Harmonicity = 스펙트럼 뾰족함)
        avg_mag = full_mag_acc / max(1, n_frames)
        mag_sum = float(avg_mag.sum())
        centroid_hz = float(np.dot(freqs, avg_mag) / max(1e-6, mag_sum)) if mag_sum > 1e-6 else 0.0

        # 지배 주파수 피크 및 배음성(평탄도 역수: 순음/화음 -> ~1, 백색소음 -> ~0)
        valid_f = freqs >= 55.0
        if np.any(valid_f) and mag_sum > 1e-6:
            v_mag = avg_mag[valid_f]
            v_freqs = freqs[valid_f]
            peak_i = int(np.argmax(v_mag))
            pitch_hz = float(v_freqs[peak_i])
            geo_mean = float(np.exp(np.mean(np.log(v_mag + 1e-9))))
            arith_mean = float(np.mean(v_mag) + 1e-9)
            spectral_flatness = geo_mean / arith_mean  # 0=순음, 1=백색잡음
            harmonicity = float(np.clip(1.0 - spectral_flatness * 1.4, 0.0, 1.0))
        else:
            pitch_hz = 0.0
            harmonicity = 0.0

        octave_staff = math.log2(max(20.0, pitch_hz) / 440.0) if pitch_hz > 20.0 else 0.0

        # 리듬/변조도 (프레임 에너지 변동 계수)
        env_mod = float(frame_energies.std() / max(1e-6, frame_energies.mean())) if n_frames >= 3 else 0.0

        # 5) 물리 음향 분류 (순수 스펙트럼·시간 기하 판별!)
        if rms < 0.015:
            sound_class = "침묵"
        elif impulsiveness >= 3.8 and env_mod >= 0.45:
            sound_class = "충격/타격음"
        elif harmonicity < 0.35 and zcr > 0.22:
            sound_class = "잡음/마찰음"
        elif harmonicity >= 0.55 and env_mod < 0.45:
            if pitch_hz < 280.0:
                sound_class = "저음 순음/화음"
            elif pitch_hz < 750.0:
                sound_class = "중음 화음"
            else:
                sound_class = "고음 화음"
        elif env_mod >= 0.35:
            sound_class = "리듬/음성 변조"
        else:
            sound_class = "복합 음향"

        # 6) 청각 신뢰도(SNR): 침묵이거나 순수 백색잡음이면 낮아짐!
        if rms < 0.015:
            snr = 0.03
        else:
            snr = float(np.clip(min(1.0, rms * 4.0) * (0.25 + 0.75 * max(harmonicity, min(1.0, impulsiveness / 6.0))), 0.05, 1.0))

        # 7) 80차원 청각 특징 -> D=256 복소 파동 투영
        cls_oh = np.array(
            [
                1.0 if "저음" in sound_class else 0.0,
                1.0 if "중음" in sound_class else 0.0,
                1.0 if "고음" in sound_class else 0.0,
                1.0 if "충격" in sound_class else 0.0,
                1.0 if "잡음" in sound_class else 0.0,
                1.0 if "리듬" in sound_class else 0.0,
            ],
            dtype=np.float32,
        )
        phys_10 = np.array(
            [
                min(1.0, rms * 3.0),
                min(1.0, impulsiveness / 8.0),
                min(1.0, zcr * 2.0),
                harmonicity,
                float(np.clip((octave_staff + 3.0) / 6.0, 0.0, 1.0)),
                min(1.0, centroid_hz / 4000.0),
                min(1.0, env_mod),
                (azimuth_deg + 90.0) / 180.0,
                1.0 if rms >= 0.015 else 0.0,
                snr,
            ],
            dtype=np.float32,
        )
        feat80 = np.concatenate([mean_spec_n * 2.0, std_spec_n * 1.1, cls_oh * 2.0, phys_10 * 1.3]).astype(np.float32)
        wave_vec = self._proj_complex @ feat80
        nrm = float(np.linalg.norm(wave_vec))
        if nrm > 1e-9:
            wave_vec = (wave_vec / nrm).astype(np.complex64)

        # 8) 20×20×20 자기중심 3D 좌표계 배치: x=양이 방위각, y=무한 오선지 음높이, z=음량 거리!
        az_rad = math.radians(azimuth_deg)
        sx = float(np.clip(10.0 + 8.0 * math.sin(az_rad), 1.0, 19.0))
        sy = float(np.clip(10.0 + 2.5 * octave_staff, 1.0, 19.0))
        sz = float(np.clip(18.0 - 12.0 * min(1.0, rms * 2.5), 3.0, 18.0))
        particles_3d = [(label_hint or f"sound_{sound_class}", (sx, sy, sz), max(0.1, rms))]

        dir_ko = "왼쪽" if azimuth_deg < -15.0 else ("오른쪽" if azimuth_deg > 15.0 else "정면")
        ascii_spec = _render_ascii_spectrogram(
            spec_mat,
            title=f"A1 오선지 스펙트로그램: {sound_class} ({pitch_hz:.0f}Hz, {dir_ko} {azimuth_deg:+.0f}°)",
        )
        summary = (
            f"청각 피질 A1 관측: {sound_class}, f0={pitch_hz:.1f}Hz(옥타브 {octave_staff:+.2f}), "
            f"배음성={harmonicity:.2f}, 충격도={impulsiveness:.2f}, 방향={dir_ko}({azimuth_deg:+.1f}°), SNR={snr:.2f}"
        )
        return AuditoryPercept(
            wave=wave_vec,
            particles_3d=particles_3d,
            sound_class_ko=sound_class,
            pitch_hz=pitch_hz,
            octave_staff=octave_staff,
            spectral_centroid_hz=centroid_hz,
            loudness_rms=rms,
            harmonicity=harmonicity,
            impulsiveness=impulsiveness,
            azimuth_deg=azimuth_deg,
            direction_ko=dir_ko,
            snr=snr,
            ascii_spectrogram=ascii_spec,
            summary_ko=summary,
            features={"zcr": zcr, "env_mod": env_mod, "peak": peak},
        )
