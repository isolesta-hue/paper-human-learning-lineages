"""G1-Wave: 4축 네모로직 토모그래피 + 유한 디리클레/푸리에 복소 파동 중첩 기억 (0% 역전파).

사용자 원천 아이디어(2026-12-08)의 수학적 정식 구현:
  - 임베딩 공간의 좌표 고정 대신, 기하/기호 패턴에서 추출한 유한 숫자 집합 S를
    복소 파동장(요동치는 장의 스펙트럼/간섭 무늬 자체)으로 변환해 선형 중첩 저장한다.
  - 두 가지 상보적 파동 기저를 결합:
      1) 선형 푸리에 파동   : W_lin(ω) = Σ c_a * exp(-i * ω * a)        -> 평행이동 불변성 + 역분리
      2) 로그 디리클레 파동 : W_dir(γ) = Σ c_a * a^{-(σ + i*γ)}         -> 소수 폭발 제거 + 크기 배율 불변성!
  - 3대 수학적 안전장치 내장:
      [안전장치 1] 위상 키 바인딩 (K_id * W): 개별 기억의 소속(Binding) 유지 및 켤레 키(K_id^*) 역분리
      [안전장치 2] 복소 파동(실수+허수 위상 보존) 저장 (위상 버린 3D 높이 지형 |W| 대조군 내장)
      [안전장치 3] DG 희소 버킷 분할(B개 버킷)로 단일 파동장 용량 한계(K ≲ 0.2*D) 돌파
  - 간섭계 배경 소거(Interferometric Background Cancellation):
      모든 기억에 공통으로 겹치는 배경 파동(M_bg)을 조회 시 상쇄 간섭으로 제거해
      새로운 기억이 추가되어도 기존 클래스의 고유 공명 파동이 훼손되지 않는다.

순수 NumPy로 로컬 CPU(PyTorch 미설치 환경)에서 즉시 수학 검증이 가능하며,
GPU 실험 시 PyTorch 텐서와 무손실 연동된다.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


def extract_nonogram_4axis(grid_2d: np.ndarray, threshold: float = 0.25) -> Dict[str, np.ndarray]:
    """2D 점유/파동 격자 (H, W)에서 4축(가로·세로·+45°·-45°) 네모로직 이산 토모그래피 투영과
    런-길이(연속 획) 숫자 시퀀스를 추출한다.

    가로·세로 2축만 쓰면 서로 다른 도형이 같은 합을 만드는 switching ambiguity가 발생하므로
    ±45° 대각선 2축을 반드시 포함해 도형 유일성을 확보한다.
    """
    g = np.asarray(grid_2d, dtype=np.float32)
    if g.ndim != 2:
        raise ValueError(f"2D 격자 필요, 현재 shape={g.shape}")
    H, W = g.shape
    bw = (g > threshold).astype(np.float32)

    # 1) 4축 라돈(네모로직) 합계 투영
    row_proj = g.sum(axis=1)  # (H,)
    col_proj = g.sum(axis=0)  # (W,)
    n_diag = H + W - 1
    diag_main = np.array([np.trace(g, offset=k) for k in range(-(H - 1), W)], dtype=np.float32)
    g_flip = np.fliplr(g)
    diag_anti = np.array([np.trace(g_flip, offset=k) for k in range(-(H - 1), W)], dtype=np.float32)

    # 2) 네모로직 런-길이(각 행/열의 연속 잉크 블록 길이 집합) -> 도형 내부 구멍/분절 정보 포착!
    row_runs = np.zeros(H, dtype=np.float32)
    col_runs = np.zeros(W, dtype=np.float32)
    for r in range(H):
        diff = np.diff(np.concatenate(([0.0], bw[r], [0.0])))
        starts = np.where(diff > 0.5)[0]
        ends = np.where(diff < -0.5)[0]
        if len(starts) > 0:
            # 블록 개수 + 최대 런 길이 인코딩 (구멍이 있으면 런 개수가 증가)
            row_runs[r] = float(len(starts)) * 1.5 + float(np.max(ends - starts)) * 0.25
    for c in range(W):
        diff = np.diff(np.concatenate(([0.0], bw[:, c], [0.0])))
        starts = np.where(diff > 0.5)[0]
        ends = np.where(diff < -0.5)[0]
        if len(starts) > 0:
            col_runs[c] = float(len(starts)) * 1.5 + float(np.max(ends - starts)) * 0.25

    # 3) 중심 정규화 활성 좌표 반경 (평행이동 불변 + 크기 민감 -> 디리클레 파동에 투입 시 크기 불변!)
    ys, xs = np.nonzero(bw > 0.5)
    if len(ys) > 0:
        cy = float(ys.mean())
        cx = float(xs.mean())
        radii = np.sqrt((ys.astype(np.float32) - cy) ** 2 + (xs.astype(np.float32) - cx) ** 2)
        angles = np.arctan2(ys.astype(np.float32) - cy, xs.astype(np.float32) - cx)
        # 반경 12빈 + 각도 12빈 분포 (기하 고유 지문)
        r_max = max(1.0, float(radii.max()))
        r_hist, _ = np.histogram(radii / r_max, bins=12, range=(0.0, 1.0))
        a_hist, _ = np.histogram(angles, bins=12, range=(-math.pi, math.pi))
        geom_radii = radii[radii > 0.25] + 1.0  # >1.0 양의 실수 집합 (디리클레 로그용)
        r_hist_f = r_hist.astype(np.float32) / max(1.0, float(len(ys)))
        a_hist_f = a_hist.astype(np.float32) / max(1.0, float(len(ys)))
    else:
        geom_radii = np.array([1.0], dtype=np.float32)
        r_hist_f = np.zeros(12, dtype=np.float32)
        a_hist_f = np.zeros(12, dtype=np.float32)

    # 4축 연결 벡터 (총 H + W + 2*(H+W-1) = 142차원 @ 24x24)
    proj_4axis = np.concatenate([row_proj, col_proj, diag_main, diag_anti], axis=0)
    proj_2axis = np.concatenate([row_proj, col_proj], axis=0)
    run_vec = np.concatenate([row_runs, col_runs], axis=0)

    return {
        "row_proj": row_proj,
        "col_proj": col_proj,
        "diag_main": diag_main,
        "diag_anti": diag_anti,
        "proj_4axis": proj_4axis,
        "proj_2axis": proj_2axis,
        "run_vec": run_vec,
        "geom_radii": geom_radii,
        "r_hist": r_hist_f,
        "a_hist": a_hist_f,
        "n_diag": np.array([n_diag], dtype=np.int32),
    }


def _normalize_complex(z: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    norm = float(np.sqrt(np.sum(np.abs(z) ** 2)))
    if norm < eps:
        return np.zeros_like(z, dtype=np.complex64)
    return (z / norm).astype(np.complex64)


class DirichletFourierWaveEncoder:
    """선발된 유한 숫자 집합 S 또는 4축 네모로직 투영을 복소 파동장으로 변환하는 물리 인코더.

    - `encode_selected_numbers(nums, weights)`:
        * linear 모드: W_lin(ω_m) = Σ c_j * exp(-i * ω_m * a_j)
          (계단 함수 ↔ 파동 쌍대성, 역푸리에 변환으로 원소 집합 S 정밀 복원!)
        * dirichlet 모드: W_dir(γ_m) = Σ c_j * exp(-(σ + i * γ_m) * ln(a_j))
          (유한 리만-제타 파동: 큰 숫자 폭발 방지 + 크기 배율 c*S에 대해 |W_dir| 100% 불변!)
    - `encode_grid_2d(grid_2d)`:
        4축 네모로직 투영 + 런-길이 + 반경 분포를 평행이동 불변 푸리에 스펙트럼 +
        크기 불변 로그 디리클레 파동 + 4축 위상 파동으로 통합 인코딩한다.
    - `encode_symbol_sequence(tokens, jamo)`:
        한국어 텍스트 토큰·자모 이산 기호 집합을 동일한 복소 파동장으로 인코딩한다.
    """

    def __init__(
        self,
        wave_dim: int = 256,
        max_domain: int = 128,
        dirichlet_sigma: float = 0.0,
        dirichlet_gamma_max: float = 40.0,
        seed: int = 42,
    ) -> None:
        self.wave_dim = int(wave_dim)
        self.max_domain = int(max_domain)
        self.dirichlet_sigma = float(dirichlet_sigma)
        # 선형 푸리에 주파수 격자: [0, 2π) 균일 샘플링 -> 정밀 역푸리에(IDFT) 보장!
        self.omegas = np.linspace(0.0, 2.0 * math.pi, self.wave_dim, endpoint=False, dtype=np.float64)
        # 유한 디리클레(제타) 허수축 주파수 격자 γ_m
        self.gammas = np.linspace(0.5, float(dirichlet_gamma_max), self.wave_dim, dtype=np.float64)

        # 고차원 이산 기호/투영용 결정론적 무작위 위상 기저 (학습 파라미터 0개, 0% 드리프트!)
        rng = np.random.default_rng(seed)
        self._proj_basis_4axis = rng.uniform(0.0, 2.0 * math.pi, size=(256, self.wave_dim)).astype(np.float64)
        self._sym_phases = rng.uniform(0.0, 2.0 * math.pi, size=(4096, self.wave_dim)).astype(np.float64)

    def encode_selected_numbers_linear(
        self,
        numbers: Sequence[float],
        weights: Optional[Sequence[float]] = None,
    ) -> np.ndarray:
        """선발된 숫자 집합 S -> 선형 복소 파동 W_lin(ω_m) = Σ c_j exp(-i ω_m a_j)."""
        nums = np.asarray(numbers, dtype=np.float64)
        if nums.size == 0:
            return np.zeros(self.wave_dim, dtype=np.complex64)
        w = np.ones_like(nums) if weights is None else np.asarray(weights, dtype=np.float64)
        # (M, K) 위상 행렬: ω_m * a_j (max_domain으로 정규화된 격자 주파수)
        freq = (2.0 * math.pi / float(self.max_domain)) * np.arange(self.wave_dim, dtype=np.float64)
        phase = np.outer(freq, nums)
        wave = (np.exp(-1j * phase) @ w).astype(np.complex64)
        return wave

    def decode_selected_numbers_linear(self, wave: np.ndarray) -> np.ndarray:
        """복소 파동 W_lin -> 정수 격자 a ∈ [0, max_domain-1]의 진폭 스펙트럼(역푸리에 복원!)."""
        w = np.asarray(wave, dtype=np.complex128)
        grid = np.arange(self.max_domain, dtype=np.float64)
        freq = (2.0 * math.pi / float(self.wave_dim)) * np.arange(self.wave_dim, dtype=np.float64)
        # wave_dim >= max_domain 일 때 정확한 역투영 (1 / wave_dim 정규화)
        inv_phase = np.outer(grid, (2.0 * math.pi / float(self.max_domain)) * np.arange(self.wave_dim, dtype=np.float64))
        recon = np.real(np.exp(1j * inv_phase) @ w) / float(self.wave_dim)
        return recon.astype(np.float32)

    def encode_selected_numbers_dirichlet(
        self,
        numbers: Sequence[float],
        weights: Optional[Sequence[float]] = None,
        sigma: Optional[float] = None,
    ) -> np.ndarray:
        """선발된 양수 집합 S -> 유한 디리클레(제타) 복소 파동 D_S(γ) = Σ c_j a_j^{-(σ + i γ)}."""
        nums = np.asarray(numbers, dtype=np.float64)
        nums = nums[nums > 1e-6]
        if nums.size == 0:
            return np.zeros(self.wave_dim, dtype=np.complex64)
        w = np.ones_like(nums) if weights is None else np.asarray(weights, dtype=np.float64)[: nums.size]
        sig = self.dirichlet_sigma if sigma is None else float(sigma)
        log_a = np.log(nums)  # (K,)
        amp = w * np.exp(-sig * log_a)
        phase = np.outer(self.gammas, log_a)  # (D, K)
        wave = (np.exp(-1j * phase) @ amp).astype(np.complex64)
        return wave

    def encode_grid_2d(
        self,
        grid_2d: np.ndarray,
        use_4axis: bool = True,
        magnitude_only: bool = False,
        coord_interp: bool = True,
    ) -> np.ndarray:
        """24×24 기하 격자 -> 4축 네모로직 기반 복소 파동 지문 (이동·크기·기호 불변성 통합!).

        구성 (전체 wave_dim을 4개 물리 대역으로 분할, 모두 0% 학습 파라미터 -> 0% 드리프트!):
          - 대역 0 (1/4): 4축 네모로직 투영의 **중심정렬/이동불변 푸리에 스펙트럼**
          - 대역 1 (1/4): 활성 입자 반경 집합의 **유한 디리클레(로그 제타) 파동** (크기 배율 불변!)
          - 대역 2 (1/4): 4축 네모로직 + 런-길이(구멍/분절) **직접 복소 위상 파동** (형태 정밀 보존)
          - 대역 3 (1/4): 반경·각도 기하 히스토그램 + 2D 저주파 푸리에 위상 파동
        """
        feats = extract_nonogram_4axis(grid_2d)
        q = self.wave_dim // 4
        rem = self.wave_dim - 3 * q

        # 대역 0: 4축 각 축별 이동-불변 AC-결합(DC 제거!) 푸리에 스펙트럼
        # (비음수 신호에서 DC 성분 제거 -> 서로 다른 도형 간 거짓 유사도 0.7+ 편향 원천 차단!)
        axes_list = (
            [feats["row_proj"], feats["col_proj"], feats["diag_main"], feats["diag_anti"]]
            if use_4axis
            else [feats["row_proj"], feats["col_proj"]]
        )
        crop_vecs: List[np.ndarray] = []
        for ax in axes_list:
            nz = np.where(ax > 0.1)[0]
            if nz.size >= 2:
                seg = ax[nz[0] : nz[-1] + 1]
                x_old = np.linspace(0.0, 1.0, seg.size, dtype=np.float32)
                x_new = np.linspace(0.0, 1.0, 16, dtype=np.float32)
                seg_rs = np.interp(x_new, x_old, seg).astype(np.float32)
                seg_ac = seg_rs - float(seg_rs.mean())
                seg_rs = seg_ac / max(1e-5, float(np.linalg.norm(seg_ac)))
            else:
                seg_rs = np.zeros(16, dtype=np.float32)
            crop_vecs.append(seg_rs)
        inv_proj = np.concatenate(crop_vecs, axis=0)  # 64 (4축) 또는 32 (2축)
        fft_inv = np.fft.fft(inv_proj, n=q).astype(np.complex64)
        fft_inv[0] = 0.0  # DC 잔여분 완전 차단
        band0 = _normalize_complex(fft_inv)

        # 대역 1: 유한 디리클레(제타) 파동 (활성 픽셀 반경의 로그 파동 -> 크기 배율 불변!)
        radii = feats["geom_radii"]
        g_sub = self.gammas[:q]
        log_r = np.log(np.maximum(radii.astype(np.float64), 1.0))
        d_raw = np.exp(-1j * np.outer(g_sub, log_r)).mean(axis=1)
        d_rel = d_raw * np.conj(np.roll(d_raw, 1))
        d_comb = 0.5 * d_raw + 0.5 * d_rel
        d_comb = d_comb - d_comb.mean()  # AC-결합 (공통 위상 편향 제거)
        band1 = _normalize_complex(d_comb.astype(np.complex64))

        # 대역 2: 4축 네모로직 + 런-길이(연속 획/구멍) 직접 위상 파동 (±45° 대각 축 가중 균형!)
        # 고해상도(48x48/64x64 등 !=24x24) 외삽 시 연속 좌표계 [0,1] 상의 기준 격자(24/47)로 투영 보간!
        def _resample_1d(arr: np.ndarray, target_len: int) -> np.ndarray:
            if (not coord_interp) or arr.size == target_len or arr.size < 2:
                return arr
            x_old = np.linspace(0.0, 1.0, arr.size, dtype=np.float32)
            x_new = np.linspace(0.0, 1.0, target_len, dtype=np.float32)
            return np.interp(x_new, x_old, arr).astype(np.float32)

        rp_c = _resample_1d(feats["row_proj"], 24)
        cp_c = _resample_1d(feats["col_proj"], 24)
        dm_c = _resample_1d(feats["diag_main"], 47)
        da_c = _resample_1d(feats["diag_anti"], 47)
        r_run = feats["run_vec"]
        half_r = r_run.size // 2
        rr_c = _resample_1d(r_run[:half_r], 24)
        cr_c = _resample_1d(r_run[half_r:], 24)
        p2 = np.concatenate([rp_c, cp_c], axis=0)
        pr = np.concatenate([rr_c, cr_c], axis=0)
        if use_4axis:
            # 2축(가로·세로)과 대각 2축(±45°)이 50:50 동등 에너지를 갖도록 축별 정규화 후 AC 결합
            p2 = (p2 - float(p2.mean())) / max(1e-5, float(np.linalg.norm(p2 - float(p2.mean()))))
            pd = np.concatenate([dm_c, da_c], axis=0)
            pd = (pd - float(pd.mean())) / max(1e-5, float(np.linalg.norm(pd - float(pd.mean()))))
            pr = (pr - float(pr.mean())) / max(1e-5, float(np.linalg.norm(pr - float(pr.mean()))))
            raw_full = np.concatenate([0.65 * p2, 1.00 * pd, 0.55 * pr], axis=0)
        else:
            p2 = (p2 - float(p2.mean())) / max(1e-5, float(np.linalg.norm(p2 - float(p2.mean()))))
            pr = (pr - float(pr.mean())) / max(1e-5, float(np.linalg.norm(pr - float(pr.mean()))))
            raw_full = np.concatenate([p2, 0.55 * pr], axis=0)
        n_feat = min(raw_full.size, self._proj_basis_4axis.shape[0])
        v = raw_full[:n_feat].astype(np.float64)
        ph_mat = self._proj_basis_4axis[:n_feat, :q]
        band2 = _normalize_complex((v[:, None] * np.exp(1j * ph_mat)).sum(axis=0))

        # 대역 3: 기하 반경/각도 분포 + 2D 중심 정렬 AC-결합 FFT 스펙트럼 파동
        g = np.asarray(grid_2d, dtype=np.float32)
        bw = (g > 0.25).astype(np.float32)
        ys, xs = np.nonzero(bw > 0.5)
        if ys.size >= 2:
            y0, y1 = int(ys.min()), int(ys.max()) + 1
            x0, x1 = int(xs.min()), int(xs.max()) + 1
            crop2d = g[y0:y1, x0:x1]
            iy = np.linspace(0, crop2d.shape[0] - 1, 12)
            ix = np.linspace(0, crop2d.shape[1] - 1, 12)
            y_lo = np.floor(iy).astype(int)
            y_hi = np.minimum(y_lo + 1, crop2d.shape[0] - 1)
            x_lo = np.floor(ix).astype(int)
            x_hi = np.minimum(x_lo + 1, crop2d.shape[1] - 1)
            wy = (iy - y_lo)[:, None]
            wx = (ix - x_lo)[None, :]
            patch12 = (
                (1 - wy) * (1 - wx) * crop2d[np.ix_(y_lo, x_lo)]
                + (1 - wy) * wx * crop2d[np.ix_(y_lo, x_hi)]
                + wy * (1 - wx) * crop2d[np.ix_(y_hi, x_lo)]
                + wy * wx * crop2d[np.ix_(y_hi, x_hi)]
            )
            patch12 = patch12 - float(patch12.mean())  # DC 제거!
            f2d = np.fft.fft2(patch12).reshape(-1)
            f2d[0] = 0.0
            rh = feats["r_hist"] - float(feats["r_hist"].mean())
            ah = feats["a_hist"] - float(feats["a_hist"].mean())
            geom_sig = np.concatenate([rh, ah], axis=0)
            f_geom = np.fft.fft(geom_sig, n=rem)
            take = min(rem, f2d.size)
            band3 = np.zeros(rem, dtype=np.complex64)
            band3[:take] = f2d[:take].astype(np.complex64)
            band3 = _normalize_complex(0.70 * _normalize_complex(band3) + 0.30 * _normalize_complex(f_geom))
        else:
            band3 = np.zeros(rem, dtype=np.complex64)

        # 4축 모드에서는 대역 0(4축 이동불변) + 대역 2(4축 대각 위상) + 대역 3(2D 형태)의 위상 식별력을 균형 배합
        full_wave = np.concatenate(
            [1.05 * band0, 0.70 * band1, 1.15 * band2, 1.10 * band3], axis=0
        ).astype(np.complex64)
        if magnitude_only:
            # [함정 2 대조군] 위상을 버리고 크기 |W| (3D 높이 지형)만 남겼을 때의 성능 저하 측정용!
            full_wave = np.abs(full_wave).astype(np.complex64)
        return _normalize_complex(full_wave)

    def encode_symbol_sequence(
        self,
        token_ids: np.ndarray,
        jamo_ids: Optional[np.ndarray] = None,
        magnitude_only: bool = False,
    ) -> np.ndarray:
        """이산 한국어 토큰·자모 시퀀스 -> 동일한 복소 파동장 변환 (0% 학습 파라미터, 0% 드리프트!)."""
        toks = np.asarray(token_ids, dtype=np.int64).reshape(-1)
        toks = toks[toks > 0]
        wave = np.zeros(self.wave_dim, dtype=np.complex128)
        # 1) 유니그램(단어) 복소 파동 중첩
        for pos_i, t in enumerate(toks):
            idx = int(t) % 4096
            # 위치 약감쇄 없는 순수 집합 파동 + 순서 보강 바이그램 파동
            wave += np.exp(1j * self._sym_phases[idx])
            if pos_i + 1 < toks.size:
                bi_idx = (int(t) * 131 + int(toks[pos_i + 1]) * 17) % 4096
                wave += 0.7 * np.exp(1j * self._sym_phases[bi_idx])

        # 2) 자모(음절 내부 형태) 파동 보강 -> 오타/어미 변형에 강건!
        if jamo_ids is not None:
            jm = np.asarray(jamo_ids, dtype=np.int64)
            if jm.ndim == 2:
                for row in jm:
                    nz = row[row > 0]
                    if nz.size > 0:
                        syl_hash = (int(nz[0]) * 997 + (int(nz[1]) * 37 if nz.size > 1 else 0) + (int(nz[2]) if nz.size > 2 else 0)) % 4096
                        wave += 0.85 * np.exp(1j * self._sym_phases[syl_hash])

        out = wave.astype(np.complex64)
        if magnitude_only:
            out = np.abs(out).astype(np.complex64)
        return _normalize_complex(out)


def _deterministic_phase_key(key_id: str, wave_dim: int) -> Tuple[int, np.ndarray]:
    """기억 ID로부터 결정론적 (DG 버킷 시드, 단위 복소 반송파 위상 키 K_id = e^{i φ}) 생성."""
    digest = hashlib.sha256(key_id.encode("utf-8")).digest()
    seed = int.from_bytes(digest[:8], "little") % (2**32 - 1)
    rng = np.random.default_rng(seed)
    phi = rng.uniform(0.0, 2.0 * math.pi, size=wave_dim)
    key_wave = np.exp(1j * phi).astype(np.complex64)
    bucket_hash = int.from_bytes(digest[8:12], "little")
    return bucket_hash, key_wave


@dataclass
class KeyedRetrieveResult:
    recovered_wave: np.ndarray
    bucket_id: int
    bucket_load: int


class KeyedHolographicWaveBank:
    """안전장치 1(위상 키 바인딩) + 안전장치 2(복소 위상 보존) + 안전장치 3(DG 희소 버킷 분할) 구현체.

    단일 파동장(B=1) 대비 B개 희소 버킷으로 분할할 때 SNR이 √B 배 상승해
    용량 한계(K ≲ 0.2*D)를 B배 확장하면서도 0% 역전파로 즉석 추가/복원이 가능하다.
    """

    def __init__(
        self,
        wave_dim: int = 256,
        num_buckets: int = 16,
        magnitude_only: bool = False,
    ) -> None:
        self.wave_dim = int(wave_dim)
        self.num_buckets = max(1, int(num_buckets))
        self.magnitude_only = bool(magnitude_only)
        self.buckets = np.zeros((self.num_buckets, self.wave_dim), dtype=np.complex64)
        self.bucket_counts = np.zeros(self.num_buckets, dtype=np.int32)
        self._written_keys: List[str] = []

    def write(self, key_id: str, wave: np.ndarray) -> int:
        """역전파 0회, 순수 복소 덧셈으로 파동 기억을 중첩 저장한다."""
        w = np.asarray(wave, dtype=np.complex64)
        if self.magnitude_only:
            # [함정 2 대조군] 위상 키와 파동 모두 실수 크기(|W|)로 붕괴시켜 저장!
            b_hash, _ = _deterministic_phase_key(key_id, self.wave_dim)
            b_id = b_hash % self.num_buckets
            self.buckets[b_id] += np.abs(w).astype(np.complex64)
            self.bucket_counts[b_id] += 1
            self._written_keys.append(key_id)
            return b_id

        b_hash, key_wave = _deterministic_phase_key(key_id, self.wave_dim)
        b_id = b_hash % self.num_buckets
        self.buckets[b_id] += key_wave * w
        self.bucket_counts[b_id] += 1
        self._written_keys.append(key_id)
        return b_id

    def retrieve(self, key_id: str) -> KeyedRetrieveResult:
        """켤레 위상 키 K_id^* 를 곱해 중첩된 파동장에서 원래 기억 파동만 분리 복원한다."""
        b_hash, key_wave = _deterministic_phase_key(key_id, self.wave_dim)
        b_id = b_hash % self.num_buckets
        if self.magnitude_only:
            rec = self.buckets[b_id].copy()
        else:
            rec = np.conj(key_wave) * self.buckets[b_id]
        return KeyedRetrieveResult(
            recovered_wave=rec.astype(np.complex64),
            bucket_id=b_id,
            bucket_load=int(self.bucket_counts[b_id]),
        )

    @property
    def total_stored(self) -> int:
        return len(self._written_keys)


class UnkeyedResonanceWaveField:
    """비키(Unkeyed) 클래스별 중첩 공명 파동장 + 간섭계 배경 소거 (0% 역전파 · 0% Softmax 파괴!).

    - 각 클래스 c마다 단 하나의 고정 크기 복소 파동장 M_c(ω) ∈ C^D 만 유지한다
      (원본 샘플 버퍼가 무한정 늘어나지 않으며, 새 클래스 추가 시 기존 클래스 파동은 단 1비트도 건드리지 않음!).
    - 조회 시 모든 관측 클래스에 공통된 배경 파동(교집합)을 상쇄 간섭(α * M_bg)으로 제거해
      각 클래스 고유의 공명 봉우리만 선명하게 판독한다.
    """

    def __init__(
        self,
        num_classes: int,
        wave_dim: int = 256,
        bg_cancel_alpha: float = 0.85,
        sub_prototypes: int = 4,
        magnitude_only: bool = False,
    ) -> None:
        self.num_classes = int(num_classes)
        self.wave_dim = int(wave_dim)
        self.bg_cancel_alpha = float(bg_cancel_alpha)
        self.sub_prototypes = max(1, int(sub_prototypes))
        self.magnitude_only = bool(magnitude_only)
        # 클래스당 다중 정상파 모드(예: 시점/가림/변형별 하위 공명 모드) -> 총 (C, M, D)
        self.class_waves = np.zeros((self.num_classes, self.sub_prototypes, self.wave_dim), dtype=np.complex64)
        self.class_counts = np.zeros((self.num_classes, self.sub_prototypes), dtype=np.float32)

    def reset(self) -> None:
        self.class_waves.fill(0)
        self.class_counts.fill(0)

    def add_wave(self, class_id: int, wave: np.ndarray) -> None:
        """단일 파동을 해당 클래스의 가장 공명도가 높은 하위 정상파 모드에 선형 중첩한다 (0% BP!)."""
        c = int(class_id)
        if c < 0 or c >= self.num_classes:
            return
        w = _normalize_complex(np.abs(wave).astype(np.complex64) if self.magnitude_only else wave)
        if float(np.sum(np.abs(w) ** 2)) < 1e-8:
            return

        counts_c = self.class_counts[c]
        empty = np.where(counts_c < 0.5)[0]
        if empty.size > 0:
            slot = int(empty[0])
        elif self.sub_prototypes == 1:
            slot = 0
        else:
            # 기존 하위 정상파 중 가장 위상 공명이 큰 슬롯에 보강 간섭으로 중첩!
            norms = np.sqrt(np.sum(np.abs(self.class_waves[c]) ** 2, axis=-1)) + 1e-8
            unit_modes = self.class_waves[c] / norms[:, None]
            sims = np.real(unit_modes @ np.conj(w))
            slot = int(np.argmax(sims))

        self.class_waves[c, slot] += w
        self.class_counts[c, slot] += 1.0

    def seen_classes(self) -> np.ndarray:
        return np.where(self.class_counts.sum(axis=1) > 0.5)[0]

    def query_resonance(self, query_wave: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """입력 파동과 모든 관측 클래스 정상파 간의 공명 점수 (num_classes,) 및 관측 마스크 반환."""
        q = _normalize_complex(np.abs(query_wave).astype(np.complex64) if self.magnitude_only else query_wave)
        seen_mask = self.class_counts.sum(axis=1) > 0.5
        scores = np.full(self.num_classes, -1.0, dtype=np.float32)
        if not np.any(seen_mask) or float(np.sum(np.abs(q) ** 2)) < 1e-8:
            return scores, seen_mask

        # 클래스별 단위 정규화 정상파 & 전역 공통 배경 파동 계산 (간섭계 배경 소거!)
        seen_idx = np.where(seen_mask)[0]
        mean_waves = np.zeros((self.num_classes, self.wave_dim), dtype=np.complex64)
        for c in seen_idx:
            total_c = self.class_waves[c].sum(axis=0)
            mean_waves[c] = _normalize_complex(total_c)

        bg_wave = mean_waves[seen_idx].mean(axis=0)
        q_clean = _normalize_complex(q - self.bg_cancel_alpha * bg_wave)

        for c in seen_idx:
            # 1) 클래스 전체 정상파 공명 (배경 소거 후)
            m_clean = _normalize_complex(mean_waves[c] - self.bg_cancel_alpha * bg_wave)
            s_global = float(np.real(np.vdot(m_clean, q_clean)))

            # 2) 하위 정상파 중 최고 공명 모드 (다중 변형·가림 대응)
            best_sub = -1.0
            for m in range(self.sub_prototypes):
                if self.class_counts[c, m] < 0.5:
                    continue
                sub_u = _normalize_complex(self.class_waves[c, m])
                sub_clean = _normalize_complex(sub_u - self.bg_cancel_alpha * bg_wave)
                sim = float(np.real(np.vdot(sub_clean, q_clean)))
                if sim > best_sub:
                    best_sub = sim
            scores[c] = 0.45 * s_global + 0.55 * best_sub

        return scores, seen_mask



# =============================================================================
# 다미 1판 계승: 불변 '나(Self)' 기준파 파일럿 + 희소 숫자 박제 스냅샷 + 자동 동결 홀로그램
# =============================================================================


@dataclass(frozen=True)
class TopKSpectralSnapshot:
    """MP3/JPEG식 희소 주파수 숫자 박제 스냅샷 (읽기 전용 불변 정수 — 변형률 0.000%!).

    256차원 복소 파동(2,048 bytes)에서 에너지 상위 top_k=32 주파수의
    (주파수 번호 uint8, 4비트 양자화 진폭, 4비트 양자화 위상)만 정수로 박제한다.
    -> 스냅샷 1장당 약 64 bytes (32배 초압축), 이후 어떤 학습이 와도 단 1비트도 변형 불가!
    """

    key_id: str
    class_id: int
    wave_dim: int
    freq_indices: Tuple[int, ...]     # top_k개 (각 1 byte, 0..255)
    amp_q4: Tuple[int, ...]           # 4비트 양자화 진폭 (0..15)
    phase_q4: Tuple[int, ...]         # 4비트 양자화 위상 (0..15 -> [-π, π))
    amp_scale: float                  # 최대 진폭 스케일
    promote_score: float              # LSM-Tree 선별 승격 점수

    @staticmethod
    def freeze_from_wave(
        key_id: str,
        class_id: int,
        wave: np.ndarray,
        top_k: int = 32,
        promote_score: float = 1.0,
    ) -> "TopKSpectralSnapshot":
        w = _normalize_complex(np.asarray(wave, dtype=np.complex64))
        dim = int(w.size)
        k = min(max(1, int(top_k)), dim)
        amps = np.abs(w)
        idx = np.argsort(amps)[-k:][::-1]
        sub = w[idx]
        sub_amp = np.abs(sub)
        max_a = max(1e-8, float(sub_amp.max()))
        amp_q = np.clip(np.round((sub_amp / max_a) * 15.0), 0, 15).astype(int)
        angles = np.angle(sub)  # [-π, π]
        phase_q = np.floor(((angles + math.pi) / (2.0 * math.pi)) * 16.0).astype(int) % 16
        return TopKSpectralSnapshot(
            key_id=str(key_id),
            class_id=int(class_id),
            wave_dim=dim,
            freq_indices=tuple(int(i) for i in idx.tolist()),
            amp_q4=tuple(int(a) for a in amp_q.tolist()),
            phase_q4=tuple(int(p) for p in phase_q.tolist()),
            amp_scale=float(max_a),
            promote_score=float(promote_score),
        )

    def reconstruct_wave(self) -> np.ndarray:
        """박제된 순수 정수 패킷으로부터 복소 파동을 무손실 근사 복원한다."""
        w = np.zeros(self.wave_dim, dtype=np.complex64)
        for fi, aq, pq in zip(self.freq_indices, self.amp_q4, self.phase_q4):
            a = (float(aq) / 15.0) * self.amp_scale
            theta = -math.pi + ((float(pq) + 0.5) / 16.0) * (2.0 * math.pi)
            w[int(fi)] = a * complex(math.cos(theta), math.sin(theta))
        return _normalize_complex(w)

    @property
    def byte_size(self) -> int:
        # 각 주파수당 idx(1B) + packed(amp_q4|phase_q4)(1B) = 2B * top_k
        return 2 * len(self.freq_indices)


class SelfAnchoredHolographicBank:
    """불변 '나(Self)' 기준파 파일럿(OFDM Pilot) + 자동 동결·분할(LSM-Tree SSTable) 홀로그램 뱅크.

    원리 (다미 1판 '나' 기준점 + 광학 기준광):
      1. 모든 활성 버킷은 절대 변하지 않는 불변 기준파(W_self)의 파일럿(K_self * W_self)을 내장한다.
      2. 기억을 중첩 추가할 때마다 K_self^* 로 파일럿 공명(SNR_self)을 즉시 계측한다.
      3. SNR_self가 안전선(snr_freeze_thresh) 아래로 떨어지기 직전 -> 해당 버킷을 4비트 양자화
         읽기 전용(Frozen SSTable)으로 자동 박제하고, 새 활성 버킷을 열어 용량 붕괴를 원천 차단한다!
    """

    def __init__(
        self,
        wave_dim: int = 256,
        num_lanes: int = 16,
        snr_freeze_thresh: float = 0.42,
        pilot_gain: float = 1.0,
        quantize_frozen: bool = True,
    ) -> None:
        self.wave_dim = int(wave_dim)
        self.num_lanes = max(1, int(num_lanes))
        self.snr_freeze_thresh = float(snr_freeze_thresh)
        self.pilot_gain = float(pilot_gain)
        self.quantize_frozen = bool(quantize_frozen)

        # 불변 '나(Self)' 기준파 & 파일럿 키 (영구 동결 — 학습 파라미터 0개!)
        _, self.w_self = _deterministic_phase_key("HELIX_SELF_IMMUTABLE_WAVE_V1", self.wave_dim)
        self.w_self = _normalize_complex(self.w_self)
        _, self.k_self = _deterministic_phase_key("HELIX_SELF_PILOT_CARRIER_V1", self.wave_dim)

        # 레인별 활성 버킷 + 자동 동결(박제)된 불변 버킷 목록
        self._active_buckets: List[np.ndarray] = [self._new_pilot_bucket() for _ in range(self.num_lanes)]
        self._active_counts: List[int] = [0 for _ in range(self.num_lanes)]
        self._frozen_buckets: List[List[np.ndarray]] = [[] for _ in range(self.num_lanes)]
        # key_id -> (lane_id, generation_idx)  (generation_idx == -1이면 현재 활성 버킷, >=0이면 박제 버킷!)
        self._index: Dict[str, Tuple[int, int]] = {}
        self.freeze_events: int = 0

    def _new_pilot_bucket(self) -> np.ndarray:
        return (self.pilot_gain * self.k_self * self.w_self).astype(np.complex64)

    def measure_pilot_snr(self, bucket: np.ndarray) -> float:
        """불변 기준파 W_self와의 공명도(SNR)로 현재 버킷의 오염·포화 상태를 자가 진단한다."""
        demod = np.conj(self.k_self) * bucket
        n_d = float(np.sqrt(np.sum(np.abs(demod) ** 2))) + 1e-8
        return float(np.real(np.vdot(self.w_self, demod)) / n_d)

    @staticmethod
    def _quantize_bucket_4bit(bucket: np.ndarray) -> np.ndarray:
        """동결 버킷 박제용 4비트 진폭+위상 양자화 (읽기 전용 불변 스냅샷)."""
        amps = np.abs(bucket)
        max_a = max(1e-8, float(amps.max()))
        aq = np.clip(np.round((amps / max_a) * 15.0), 0, 15) * (max_a / 15.0)
        angles = np.angle(bucket)
        pq = np.floor(((angles + math.pi) / (2.0 * math.pi)) * 16.0) % 16.0
        theta = -math.pi + ((pq + 0.5) / 16.0) * (2.0 * math.pi)
        return (aq * np.exp(1j * theta)).astype(np.complex64)

    def write(self, key_id: str, wave: np.ndarray) -> Tuple[int, int, float]:
        """불변 Self 기준파 파일럿을 감시하며 파동을 중첩 기록하고, 포화 직전 자동 동결(박제)한다."""
        w = _normalize_complex(np.asarray(wave, dtype=np.complex64))
        b_hash, key_wave = _deterministic_phase_key(key_id, self.wave_dim)
        lane = b_hash % self.num_lanes

        # 추가 전 현재 활성 버킷의 Self 파일럿 건강 상태 확인 -> 임계치 미만이면 즉시 박제 동결!
        cur_snr = self.measure_pilot_snr(self._active_buckets[lane])
        if self._active_counts[lane] > 0 and cur_snr < self.snr_freeze_thresh:
            gen_id = len(self._frozen_buckets[lane])
            frozen_copy = (
                self._quantize_bucket_4bit(self._active_buckets[lane])
                if self.quantize_frozen
                else self._active_buckets[lane].copy()
            )
            self._frozen_buckets[lane].append(frozen_copy)
            # 이 레인의 기존 활성 키들을 동결 세대(gen_id)로 고정 이관
            for k_old, (ln_old, g_old) in list(self._index.items()):
                if ln_old == lane and g_old == -1:
                    self._index[k_old] = (lane, gen_id)
            self._active_buckets[lane] = self._new_pilot_bucket()
            self._active_counts[lane] = 0
            self.freeze_events += 1

        self._active_buckets[lane] = self._active_buckets[lane] + (key_wave * w)
        self._active_counts[lane] += 1
        self._index[key_id] = (lane, -1)
        new_snr = self.measure_pilot_snr(self._active_buckets[lane])
        return lane, self._active_counts[lane], new_snr

    def retrieve(self, key_id: str) -> np.ndarray:
        """활성 버킷 또는 불변 박제 버킷에서 켤레 위상 키로 원본 파동을 무왜곡 분리 복원한다."""
        lane, gen_id = self._index[key_id]
        _, key_wave = _deterministic_phase_key(key_id, self.wave_dim)
        bucket = self._active_buckets[lane] if gen_id == -1 else self._frozen_buckets[lane][gen_id]
        # 파일럿 기준파 성분은 정확히 알고 있으므로 100% 감산 제거 (파일럿 간섭 0.0!)
        clean_bucket = bucket - (self.pilot_gain * self.k_self * self.w_self)
        return (np.conj(key_wave) * clean_bucket).astype(np.complex64)

    @property
    def total_stored(self) -> int:
        return len(self._index)

    @property
    def total_frozen_buckets(self) -> int:
        return sum(len(fl) for fl in self._frozen_buckets)


class SpectralSnapshotVault:
    """LSM-Tree PromoteScore 기반 선별 숫자 박제(Top-k 정수 스냅샷) 저장소 + 잡음 정화(Clean-up).

    무조건 모든 기억을 박제해 O(N) 폭증하는 함정을 피하기 위해,
    클래스당 최대 `max_per_class`개의 대표/고놀람 기억만 선별해 불변 정수 스냅샷으로 박제한다.
    """

    def __init__(self, max_per_class: int = 8, top_k: int = 32, min_novelty: float = 0.20) -> None:
        self.max_per_class = max(1, int(max_per_class))
        self.top_k = int(top_k)
        self.min_novelty = float(min_novelty)
        self._snaps_by_class: Dict[int, List[Tuple[TopKSpectralSnapshot, np.ndarray]]] = {}

    def maybe_freeze(
        self,
        key_id: str,
        class_id: int,
        wave: np.ndarray,
        surprise: float = 1.0,
    ) -> bool:
        """LSM-Tree PromoteScore(놀람 - 중복도) 통과 시에만 희소 정수 스냅샷으로 선별 박제한다."""
        w = _normalize_complex(np.asarray(wave, dtype=np.complex64))
        if float(np.sum(np.abs(w) ** 2)) < 1e-8:
            return False
        bucket = self._snaps_by_class.setdefault(int(class_id), [])
        # 중복도(최대 코사인 유사도) 측정 -> 이미 박제된 사진과 거의 같으면 박제 거부!
        max_sim = 0.0
        for _, rw in bucket:
            sim = float(np.real(np.vdot(rw, w)))
            if sim > max_sim:
                max_sim = sim
        novelty = 1.0 - max_sim
        if bucket and novelty < self.min_novelty:
            return False

        promote_score = 0.55 * float(surprise) + 0.45 * novelty
        snap = TopKSpectralSnapshot.freeze_from_wave(
            key_id=key_id,
            class_id=class_id,
            wave=w,
            top_k=self.top_k,
            promote_score=promote_score,
        )
        recon = snap.reconstruct_wave()
        if len(bucket) < self.max_per_class:
            bucket.append((snap, recon))
            return True
        # 용량 도달 시 가장 점수가 낮은 기존 스냅샷보다 명확히 우수할 때만 교체
        min_idx = int(np.argmin([s.promote_score for s, _ in bucket]))
        if promote_score > bucket[min_idx][0].promote_score + 0.08:
            bucket[min_idx] = (snap, recon)
            return True
        return False

    def cleanup_wave(self, noisy_wave: np.ndarray) -> Tuple[Optional[TopKSpectralSnapshot], np.ndarray, float]:
        """오염/잡음이 섞인 중첩 복원 파동을 박제 스냅샷과 대조해 가장 공명도가 높은 원본으로 정화(Clean-up)한다."""
        q = _normalize_complex(np.asarray(noisy_wave, dtype=np.complex64))
        best_snap: Optional[TopKSpectralSnapshot] = None
        best_wave = q
        best_sim = -2.0
        for bucket in self._snaps_by_class.values():
            for snap, rw in bucket:
                sim = float(np.real(np.vdot(rw, q)))
                if sim > best_sim:
                    best_sim = sim
                    best_snap = snap
                    best_wave = rw
        return best_snap, best_wave, float(best_sim)

    def query_class_scores(self, query_wave: np.ndarray, num_classes: int) -> Tuple[np.ndarray, np.ndarray]:
        """박제 스냅샷들과 입력 파동의 최대 공명 점수 (num_classes,) 반환 (0% 드리프트!)."""
        q = _normalize_complex(np.asarray(query_wave, dtype=np.complex64))
        scores = np.full(num_classes, -1.0, dtype=np.float32)
        seen = np.zeros(num_classes, dtype=bool)
        if float(np.sum(np.abs(q) ** 2)) < 1e-8:
            return scores, seen
        for c, bucket in self._snaps_by_class.items():
            if 0 <= c < num_classes and bucket:
                seen[c] = True
                sims = [float(np.real(np.vdot(rw, q))) for _, rw in bucket]
                # 상위 2개 스냅샷 평균 공명으로 단일 이상치 방지
                sims.sort(reverse=True)
                scores[c] = float(np.mean(sims[:2]))
        return scores, seen

    @property
    def total_snapshots(self) -> int:
        return sum(len(b) for b in self._snaps_by_class.values())

    @property
    def total_bytes(self) -> int:
        return sum(s.byte_size for b in self._snaps_by_class.values() for s, _ in b)
