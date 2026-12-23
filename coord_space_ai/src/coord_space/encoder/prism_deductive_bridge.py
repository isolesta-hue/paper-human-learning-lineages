r"""Step 21-B (`Prism-Field v14.2-DeductiveBridge`): 비대칭 중매항 소거 연역 · `Prim-CFAR` 다중홉 라우터 · `SkinningUV` 뼈대-어휘 분리 · `HelixHoleDecomposer` 절 분해기.

`0% Attention · 0% Softmax · 0-BP 런타임 · 0% eval()/sympy · PyTorch ↔ NumPy/Rust < 1e-5`!

`Step 20/21-A` 코드 X-Ray에서 규명된 연역 정체(`ded 27.8%`)의 3대 직접 원인을 순수 복소 파동 물리학으로 해결한다:
  1. **`AsymmetricDeductiveBridge` (`D_shader_skinning_uv` 뼈대-UV 분리 · 중매항 물리 소거)**:
     - 기존 `deduce_wave`의 가환곱 `a * b` (`a*b == b*a`)는 전제 순서(`A→B, B→C` vs `B→C, A→B`)를 구별하지 못하고,
       공유 중매항 `B`의 위상을 소거하지 않고 `e^{i2φ_B}`로 증폭시켰다.
     - 본 모듈은 (a) 학습 가능 방향성 직교 위상 회전자 $R_\omega = e^{i\theta}$ 기반 **비가환 켤레 결합**
       $\text{asym\_bind}(a, b) = a \odot \overline{(R_\omega \odot b)} \cdot \sqrt{d}$ 과
       (b) 어휘 이름에 무관하게 두 전제가 공유하는 중매항 `B` 차원만 물리적으로 도려내는 **Skinning-UV 중매항 절제 마스크**
       $c_{\text{mid}} = \sigma(\kappa \cdot d|\text{Re}(a \odot \bar{b})| - b_{\text{mid}})$ +
       후건부정(`¬B → ¬A`) 극성 반전 회전자 $\text{pol} = \tanh(g \cdot (\text{Re}\langle a, b\rangle + 0.18))$ 를 결합한다.
     - 저랭크 복소 뼈대 투영(`rank=16`, 총 `~66K` 실수 파라미터 = `63.46M`의 `+0.10%`)으로 마트료시카 `Std d=384 / Max d=1024` 양 모드 공용!
  2. **`PrimCFARMultiHopRouter` (`dna_vault/M2_prim_island_cfar_multihop` 현역 이식)**:
     - 기존 1-스텝 그리디 `route_premise_pair`를 **쌍안정 CFAR 스퀠치 단조 확장 섬**
       (`island_new = 1 - (1 - island) * (1 - prop)`)으로 확장해 사이클 발산 `0%`로 `2~4`홉 연역 체인을 자동 추적한다.
  3. **`peel_logical_clauses` (`HelixHoleDecomposer` 자연어 절 구멍-상자 분해기)**:
     - 45자 이상의 장문 조건·예외 복문(`단,`, `다만,`, `그러나`, `~인 경우,`, `unless`, `however`, `provided that`)에서
       원문과 함께 핵심 원자 조건/예외 절을 비파괴적으로 벗겨내어 다중홉 전제 연결 해상도를 높인다.
"""

from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


def _c_norm_np(v: np.ndarray, axis: int = -1, eps: float = 1e-8) -> np.ndarray:
    nrm = np.sqrt(np.sum(np.abs(v) ** 2, axis=axis, keepdims=True) + np.float32(eps))
    return (v / nrm).astype(np.complex64)


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    xc = np.clip(x, -20.0, 20.0).astype(np.float32)
    return (np.float32(1.0) / (np.float32(1.0) + np.exp(-xc))).astype(np.float32)


def _phase_gate_res_norm_np(base: np.ndarray, delta: np.ndarray, alpha: float) -> np.ndarray:
    a = np.float32(alpha)
    mag = np.abs(delta).astype(np.float32)
    gated = (delta * (mag / (mag + np.float32(0.5)))).astype(np.complex64)
    return _c_norm_np((base + a * gated).astype(np.complex64), axis=-1)


class AsymmetricDeductiveBridge:
    """`Step 21-B` 비가환 중매항 소거 연역 브리지 (`NumPy` 추론/직렬화 본체, `0% Attention · 0% Softmax`).

    마트료시카 슬라이스(`d_act <= dim`, 예: `Std 384 / Max 1024`)를 100% 지원하며
    PyTorch 학습 모듈(`TorchAsymmetricDeductiveBridge`)과 `< 1e-5` 비트 정합을 유지한다.
    """

    def __init__(
        self,
        dim: int = 1024,
        rank: int = 16,
        *,
        seed: int = 202621,
        alpha: float = 0.28,
    ) -> None:
        self.dim = int(dim)
        self.rank = int(max(4, rank))
        rng = np.random.default_rng(int(seed) + 4219)

        # 학습 가능 방향성 직교 위상 회전자 R_ω = exp(i * rot_theta) (초기값 π/2 = 90° 직교 위상!)
        self.rot_theta = (
            np.full((self.dim,), math.pi * 0.5, dtype=np.float32)
            + rng.normal(0.0, 0.05, size=(self.dim,)).astype(np.float32)
        ).astype(np.float32)

        # 중매항 절제 & 후건부정 극성 스칼라 물리 제어기 (5개 실수 파라미터)
        self.mid_kappa = float(1.80)
        self.mid_bias = float(0.25)
        self.cancel_gamma = float(0.75)
        self.asym_gamma = float(0.35)
        self.pol_gain = float(2.50)
        self.alpha = float(alpha)

        # Skinning-UV 저랭크 복소 논리 뼈대 투영기 (D x R x D, rank=16 -> 65.5K 실수 = +0.10%)
        scale_u = float(1.0 / math.sqrt(float(self.dim) * 2.0))
        scale_v = float(1.0 / math.sqrt(float(self.rank) * 2.0))
        self.skel_U = (
            rng.normal(0.0, scale_u, size=(self.dim, self.rank)).astype(np.float32)
            + 1j * rng.normal(0.0, scale_u, size=(self.dim, self.rank)).astype(np.float32)
        ).astype(np.complex64)
        self.skel_V = (
            rng.normal(0.0, scale_v, size=(self.rank, self.dim)).astype(np.float32)
            + 1j * rng.normal(0.0, scale_v, size=(self.rank, self.dim)).astype(np.float32)
        ).astype(np.complex64)
        self.skel_bias = np.zeros((self.dim,), dtype=np.complex64)

    def count_real_params(self) -> int:
        return int(self.rot_theta.size + 6 + 2 * (self.skel_U.size + self.skel_V.size + self.skel_bias.size))

    def compute_features(
        self,
        a: np.ndarray,
        b: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """`(a, b) ∈ ℂ^{N×d}`에서 `(asym_bind, outer_keep, c_mid)`을 계산한다.

        - `asym_bind = a ⊙ conj(R_ω ⊙ b) * √d` (엄격 비가환 · 공유 위상 소거)
        - `c_mid = σ(κ · d|Re(a ⊙ b*)| - bias)` (어휘 불변 중매항 마스크)
        - `outer_keep`: 중매항 절제 + 극성 반전(`¬B → ¬A`) + 방향성 비대칭 외항 보존 파동
        """
        a_c = np.asarray(a, dtype=np.complex64)
        b_c = np.asarray(b, dtype=np.complex64)
        d_act = int(a_c.shape[-1])
        theta = self.rot_theta[:d_act]
        rot = (np.cos(theta) + 1j * np.sin(theta)).astype(np.complex64)[None, :]
        rot_b = (rot * b_c).astype(np.complex64)

        sqrt_d = np.float32(math.sqrt(float(d_act)))
        asym_bind = (a_c * np.conj(rot_b) * sqrt_d).astype(np.complex64)

        # 원소별 공유 중매항 에너지 |Re(a * conj(b))| * d (긍정 삼단논법 & 부정 후건부정 모두 탐지!)
        pair_re = np.real(a_c * np.conj(b_c)).astype(np.float32)
        e_mid_abs = (np.abs(pair_re) * np.float32(float(d_act))).astype(np.float32)
        kappa = np.float32(max(0.25, min(6.0, float(self.mid_kappa))))
        c_mid = _sigmoid_np(kappa * e_mid_abs - np.float32(self.mid_bias))
        c_gamma = np.float32(max(0.0, min(1.0, float(self.cancel_gamma))))
        keep_mask = (np.float32(1.0) - c_gamma * c_mid).astype(np.float32)

        # 전역 극성 정렬: 긍정 연쇄(Re<a,b> >= 0) -> +1, 부정 후건부정(Re<a,b> < -0.18) -> 음수 반전!
        g_align = np.sum(pair_re, axis=-1, keepdims=True).astype(np.float32)
        p_gain = np.float32(max(0.5, min(6.0, float(self.pol_gain))))
        pol = np.tanh(p_gain * (g_align + np.float32(0.18))).astype(np.float32)

        a_gamma = np.float32(max(0.0, min(1.0, float(self.asym_gamma))))
        outer_raw = (
            keep_mask
            * pol
            * (
                np.float32(0.70710677) * (a_c + b_c)
                + a_gamma * (a_c - rot_b)
            )
        ).astype(np.complex64)
        outer_keep = _c_norm_np(outer_raw, axis=-1)
        return asym_bind, outer_keep, c_mid

    def forward_batch(
        self,
        a: np.ndarray,
        b: np.ndarray,
        base_deduced: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """배치 `(N, d)` 비대칭 중매항 소거 연역 출력과 `(asym_bind, outer_keep)` 반환."""
        a_c = np.asarray(a, dtype=np.complex64)
        b_c = np.asarray(b, dtype=np.complex64)
        d_act = int(a_c.shape[-1])
        asym_bind, outer_keep, _ = self.compute_features(a_c, b_c)

        feat = _c_norm_np((np.float32(0.55) * asym_bind + np.float32(0.45) * outer_keep).astype(np.complex64), axis=-1)
        U = self.skel_U[:d_act, :]
        V = self.skel_V[:, :d_act]
        # 저랭크 복소 논리 뼈대 투영 (O(N * d * R))
        hid = (feat @ U).astype(np.complex64)
        mag_h = np.abs(hid).astype(np.float32)
        hid = (hid * (mag_h / (mag_h + np.float32(0.5)))).astype(np.complex64)
        z_skel = (hid @ V + self.skel_bias[:d_act][None, :]).astype(np.complex64)

        anchor = outer_keep if base_deduced is None else _c_norm_np(
            (np.float32(0.55) * np.asarray(base_deduced, dtype=np.complex64) + np.float32(0.45) * outer_keep).astype(np.complex64),
            axis=-1,
        )
        eff_alpha = float(max(-0.90, min(0.90, self.alpha)))
        out = _phase_gate_res_norm_np(anchor, z_skel, eff_alpha)
        return out, asym_bind, outer_keep

    def to_npz_dict(self, prefix: str = "ded_bridge_") -> Dict[str, np.ndarray]:
        return {
            f"{prefix}rot_theta": self.rot_theta.astype(np.float32),
            f"{prefix}scalars": np.array(
                [self.mid_kappa, self.mid_bias, self.cancel_gamma, self.asym_gamma, self.pol_gain, self.alpha],
                dtype=np.float32,
            ),
            f"{prefix}skel_U_re": self.skel_U.real.astype(np.float32),
            f"{prefix}skel_U_im": self.skel_U.imag.astype(np.float32),
            f"{prefix}skel_V_re": self.skel_V.real.astype(np.float32),
            f"{prefix}skel_V_im": self.skel_V.imag.astype(np.float32),
            f"{prefix}skel_b_re": self.skel_bias.real.astype(np.float32),
            f"{prefix}skel_b_im": self.skel_bias.imag.astype(np.float32),
        }

    def load_npz_dict(self, data: Any, prefix: str = "ded_bridge_") -> bool:
        if f"{prefix}rot_theta" not in data:
            return False
        self.rot_theta = np.asarray(data[f"{prefix}rot_theta"], dtype=np.float32).copy()
        sc = np.asarray(data[f"{prefix}scalars"], dtype=np.float32).ravel()
        if sc.size >= 6:
            self.mid_kappa = float(sc[0])
            self.mid_bias = float(sc[1])
            self.cancel_gamma = float(sc[2])
            self.asym_gamma = float(sc[3])
            self.pol_gain = float(sc[4])
            self.alpha = float(sc[5])
        self.skel_U = (
            np.asarray(data[f"{prefix}skel_U_re"], dtype=np.float32)
            + 1j * np.asarray(data[f"{prefix}skel_U_im"], dtype=np.float32)
        ).astype(np.complex64)
        self.skel_V = (
            np.asarray(data[f"{prefix}skel_V_re"], dtype=np.float32)
            + 1j * np.asarray(data[f"{prefix}skel_V_im"], dtype=np.float32)
        ).astype(np.complex64)
        self.skel_bias = (
            np.asarray(data[f"{prefix}skel_b_re"], dtype=np.float32)
            + 1j * np.asarray(data[f"{prefix}skel_b_im"], dtype=np.float32)
        ).astype(np.complex64)
        self.dim = int(self.rot_theta.shape[0])
        self.rank = int(self.skel_U.shape[1])
        return True


# ----------------------------------------------------------------------
# 2. `M2_prim_island_cfar_multihop` 현역 이식: 쌍안정 CFAR 단조 확장 섬 다중홉 라우터
# ----------------------------------------------------------------------


class PrimCFARMultiHopRouter:
    """`0% Attention · 0% Softmax · O(M²·H)` 쌍안정 CFAR 단조 확장 섬 다중홉 전제 라우터.

    - `dna_vault/prim_constellation_prop.py`의 핵심 물리 법칙(`island_new = 1 - (1-island)*(1-prop)`)과
      척도 불변 CFAR 잡음 바닥(`mu + k*sigma`)을 장문 지문(`M ≤ 64`) 복소 파동장 위에 직결한다.
    - 순환 자기복제(`G > 0.90`)를 억제하고, `off_diag`가 낮은 고정밀 공간에서도 자동으로 문턱을 맞춘다.
    """

    @staticmethod
    def route_multihop_chain(
        sent_ctx: np.ndarray,
        s_stem: np.ndarray,
        *,
        max_hops: Optional[int] = None,
        exc_indices: Optional[Sequence[int]] = None,
        s_aux: Optional[np.ndarray] = None,
        cfar_k: float = 0.85,
        dup_ceil: float = 0.90,
    ) -> Dict[str, Any]:
        S = np.asarray(sent_ctx, dtype=np.complex64)
        q = np.asarray(s_stem, dtype=np.complex64).ravel()
        m_cnt = int(S.shape[0])
        if m_cnt <= 1:
            return {
                "chain": [0] if m_cnt == 1 else [],
                "island": np.ones((m_cnt,), dtype=np.float32),
                "hop_coherences": [],
                "circular_warn": False,
                "cfar_thresh": 0.0,
            }

        # 1회 BLAS3 실수 투영으로 발문 공명 r_stem(M,) & 문장-문장 공명 행렬 G(M, M) 동시 계산!
        r_stem = np.real(S @ np.conj(q)).astype(np.float32)
        G = np.real(S @ np.conj(S.T)).astype(np.float32)

        # 비대각 원소 기반 척도 불변 CFAR 잡음 바닥 추정 (off_diag 변화에 100% 불변!)
        off_mask = ~np.eye(m_cnt, dtype=bool)
        off_vals = G[off_mask]
        mu_g = float(np.mean(off_vals)) if off_vals.size > 0 else 0.0
        sd_g = float(np.std(off_vals)) if off_vals.size > 0 else 0.1
        cfar_thresh = float(max(0.08, mu_g + float(cfar_k) * max(sd_g, 0.03)))

        aux_exc = np.zeros((m_cnt,), dtype=np.float32)
        if exc_indices:
            for ei in exc_indices:
                if 0 <= int(ei) < m_cnt:
                    aux_exc[int(ei)] = 1.0
        if s_aux is not None:
            r_aux = np.real(S @ np.conj(np.asarray(s_aux, dtype=np.complex64).ravel())).astype(np.float32)
            aux_exc = np.maximum(aux_exc, np.clip(r_aux, 0.0, 1.0))

        # 출발 섬 점화 (hop 0): 발문과 가장 밀접한 앵커 전제 P1 단 1개만 1.0!
        p1 = int(np.argmax(r_stem))
        island = np.zeros((m_cnt,), dtype=np.float32)
        island[p1] = 1.0
        visited = np.zeros((m_cnt,), dtype=bool)
        visited[p1] = True
        chain: List[int] = [p1]
        hop_cohs: List[float] = []
        circular_warn = False

        n_steps = m_cnt if (max_hops is None or int(max_hops) <= 0) else max(2, min(int(max_hops), m_cnt))
        for hop in range(1, n_steps):
            # 직전 확장 끝점(frontier) + 섬 전체 전도도를 결합해 체인 방향성 보존!
            frontier = chain[-1]
            g_front = G[frontier]  # (M,)
            w_isl = island / (np.float32(float(np.sum(island))) + np.float32(1e-8))
            g_isl = (G @ w_isl).astype(np.float32)
            raw_cond = (np.float32(0.70) * np.maximum(0.0, g_front) + np.float32(0.30) * np.maximum(0.0, g_isl)).astype(np.float32)

            # 쌍안정(Bistable) CFAR 스퀠치: 잡음 바닥 이하는 차단, 진짜 중매항 간선만 점등!
            squelch_raw = _sigmoid_np(np.float32(8.0) * (raw_cond - np.float32(cfar_thresh)))
            squelch_floor = float(_sigmoid_np(np.array([-8.0 * cfar_thresh], dtype=np.float32))[0])
            prop = np.clip((squelch_raw - np.float32(squelch_floor)) / np.float32(max(1e-5, 1.0 - squelch_floor)), 0.0, 1.0)

            # 이미 방문한 섬의 어느 노드와도 순환 복제(> dup_ceil)인 별은 영구 억제 + 발문 가중은 홉이 깊어질수록 감쇠!
            max_vis_sim = np.max(G[visited], axis=0).astype(np.float32)
            dup_pen = (max_vis_sim > np.float32(dup_ceil)).astype(np.float32) * np.float32(0.85)
            stem_w = np.float32(0.25 / float(hop))
            # 이미 방문한 별은 단조 차단 (사이클 발산 0%!)
            cand_score = (
                np.float32(0.60) * raw_cond
                + stem_w * np.maximum(0.0, r_stem)
                + np.float32(0.15) * aux_exc
                + np.float32(0.05) * prop
                - dup_pen
            ).astype(np.float32)
            cand_score[visited] = np.float32(-9.0)

            nxt = int(np.argmax(cand_score))
            if visited[nxt]:
                break
            coh_val = float(g_front[nxt])
            # 2홉까지는 항상 확보하되, 3~4홉은 CFAR 문턱을 넘는 진짜 다중홉 가교일 때만 확장!
            if hop >= 2 and float(raw_cond[nxt]) < cfar_thresh:
                break

            if coh_val > 0.92:
                circular_warn = True
            chain.append(nxt)
            hop_cohs.append(round(coh_val, 4))
            visited[nxt] = True
            # Prim 확률적 OR 단조 편입: island_new = 1 - (1 - island) * (1 - proposal)
            step_prop = np.zeros((m_cnt,), dtype=np.float32)
            step_prop[nxt] = max(0.50, float(prop[nxt]))
            island = (np.float32(1.0) - (np.float32(1.0) - island) * (np.float32(1.0) - step_prop)).astype(np.float32)

        return {
            "chain": chain,
            "island": island,
            "hop_coherences": hop_cohs,
            "circular_warn": circular_warn,
            "cfar_thresh": round(cfar_thresh, 4),
        }


# ----------------------------------------------------------------------
# 3. `HelixHoleDecomposer` 자연어 절 구멍-상자 분해기 (`0` 파라미터 · 비파괴적)
# ----------------------------------------------------------------------

_CLAUSE_SPLIT_RE = re.compile(
    r"(?=(?:단,|다만,|그러나|하지만|반면(?:에)?|예외적으로|unless\b|however,|provided that\b|except when\b))",
    flags=re.IGNORECASE,
)
_PAREN_HOLE_RE = re.compile(r"\(([^()]{10,120})\)")


def peel_logical_clauses(
    sentences: Sequence[str],
    *,
    max_total: int = 56,
    min_long_chars: int = 48,
) -> List[str]:
    """장문 조건·예외·괄호 복문을 원문 보존 + 핵심 원자 절(`Peel-and-Bind`)로 비파괴 분해한다.

    - 짧은 단문은 100% 그대로 보존한다.
    - 48자 이상의 복문에 예외/전환 표지(`단,`, `다만,`, `그러나`, `unless`, `however`)나
      조건 괄호(`(...)`)가 있을 때만 내부 핵심 절을 추가 추출해 다중홉 라우터가
      `주절(A→B)`과 `예외절(¬C)`을 독립 별(Star)로 조준할 수 있게 한다.
    """
    out: List[str] = []
    seen = set()

    def _add(s: str) -> None:
        clean = str(s or "").strip()
        if len(clean) >= 8 and clean not in seen and len(out) < max_total:
            seen.add(clean)
            out.append(clean)

    for raw in sentences:
        s = str(raw or "").strip()
        if not s:
            continue
        _add(s)
        if len(s) < min_long_chars or len(out) >= max_total:
            continue
        # 1) 괄호 내부의 단서/예외 절 벗겨내기 (구멍-상자 치환 뼈대 + 내부 알맹이)
        m_par = _PAREN_HOLE_RE.search(s)
        if m_par:
            inner = m_par.group(1).strip()
            outer = (s[: m_par.start()] + " " + s[m_par.end() :]).strip()
            outer = re.sub(r"\s{2,}", " ", outer)
            if len(outer) >= 14:
                _add(outer)
            if len(inner) >= 12:
                _add(inner)
        # 2) 예외·역접 경계 분해
        parts = [p.strip(" ,;") for p in _CLAUSE_SPLIT_RE.split(s) if p and len(p.strip(" ,;")) >= 12]
        if len(parts) >= 2:
            for p in parts:
                _add(p)
    return out


# ----------------------------------------------------------------------
# 4. PyTorch 미분 가능 등가 모듈 (`< 1e-5` 비트 정합 · 마트료시카 지원)
# ----------------------------------------------------------------------


def build_torch_asymmetric_deductive_bridge(bridge_np: AsymmetricDeductiveBridge) -> Any:
    """`AsymmetricDeductiveBridge`와 100% 수식 동등한 PyTorch 모듈을 생성한다."""
    import torch
    import torch.nn as nn

    class TorchAsymmetricDeductiveBridge(nn.Module):
        def __init__(self, src: AsymmetricDeductiveBridge) -> None:
            super().__init__()
            self.dim = int(src.dim)
            self.rank = int(src.rank)
            self.rot_theta = nn.Parameter(torch.from_numpy(src.rot_theta.astype(np.float32).copy()))
            self.mid_kappa = nn.Parameter(torch.tensor(float(src.mid_kappa), dtype=torch.float32))
            self.mid_bias = nn.Parameter(torch.tensor(float(src.mid_bias), dtype=torch.float32))
            self.cancel_gamma = nn.Parameter(torch.tensor(float(src.cancel_gamma), dtype=torch.float32))
            self.asym_gamma = nn.Parameter(torch.tensor(float(src.asym_gamma), dtype=torch.float32))
            self.pol_gain = nn.Parameter(torch.tensor(float(src.pol_gain), dtype=torch.float32))
            self.alpha = nn.Parameter(torch.tensor(float(src.alpha), dtype=torch.float32))

            self.skel_U_re = nn.Parameter(torch.from_numpy(src.skel_U.real.astype(np.float32).copy()))
            self.skel_U_im = nn.Parameter(torch.from_numpy(src.skel_U.imag.astype(np.float32).copy()))
            self.skel_V_re = nn.Parameter(torch.from_numpy(src.skel_V.real.astype(np.float32).copy()))
            self.skel_V_im = nn.Parameter(torch.from_numpy(src.skel_V.imag.astype(np.float32).copy()))
            self.skel_b_re = nn.Parameter(torch.from_numpy(src.skel_bias.real.astype(np.float32).copy()))
            self.skel_b_im = nn.Parameter(torch.from_numpy(src.skel_bias.imag.astype(np.float32).copy()))

        @staticmethod
        def _c_norm(v: torch.Tensor) -> torch.Tensor:
            nrm = torch.sqrt(torch.sum(v.real * v.real + v.imag * v.imag, dim=-1, keepdim=True) + 1e-8)
            return v / nrm

        def compute_features(self, a: torch.Tensor, b: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            d_act = int(a.shape[-1])
            theta = self.rot_theta[:d_act]
            rot = torch.complex(torch.cos(theta), torch.sin(theta)).unsqueeze(0)
            rot_b = rot * b
            sqrt_d = math.sqrt(float(d_act))
            asym_bind = a * torch.conj(rot_b) * sqrt_d

            pair_re = a.real * b.real + a.imag * b.imag
            e_mid_abs = torch.abs(pair_re) * float(d_act)
            kappa = torch.clamp(self.mid_kappa, 0.25, 6.0)
            c_mid = torch.sigmoid(torch.clamp(kappa * e_mid_abs - self.mid_bias, -20.0, 20.0))
            c_gamma = torch.clamp(self.cancel_gamma, 0.0, 1.0)
            keep_mask = 1.0 - c_gamma * c_mid

            g_align = torch.sum(pair_re, dim=-1, keepdim=True)
            p_gain = torch.clamp(self.pol_gain, 0.5, 6.0)
            pol = torch.tanh(p_gain * (g_align + 0.18))

            a_gamma = torch.clamp(self.asym_gamma, 0.0, 1.0)
            outer_raw = keep_mask * pol * (0.70710677 * (a + b) + a_gamma * (a - rot_b))
            outer_keep = self._c_norm(outer_raw)
            return asym_bind, outer_keep, c_mid

        def forward(
            self,
            a: torch.Tensor,
            b: torch.Tensor,
            base_deduced: Optional[torch.Tensor] = None,
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            d_act = int(a.shape[-1])
            asym_bind, outer_keep, _ = self.compute_features(a, b)
            feat = self._c_norm(0.55 * asym_bind + 0.45 * outer_keep)

            U = torch.complex(self.skel_U_re[:d_act, :], self.skel_U_im[:d_act, :])
            V = torch.complex(self.skel_V_re[:, :d_act], self.skel_V_im[:, :d_act])
            bias = torch.complex(self.skel_b_re[:d_act], self.skel_b_im[:d_act])

            hid = torch.matmul(feat, U)
            mag_h = torch.abs(hid)
            hid = hid * (mag_h / (mag_h + 0.5))
            z_skel = torch.matmul(hid, V) + bias.unsqueeze(0)

            anchor = outer_keep if base_deduced is None else self._c_norm(0.55 * base_deduced + 0.45 * outer_keep)
            eff_alpha = torch.clamp(self.alpha, -0.90, 0.90)
            mag_z = torch.abs(z_skel)
            gated = z_skel * (mag_z / (mag_z + 0.5))
            out = self._c_norm(anchor + eff_alpha * gated)
            return out, asym_bind, outer_keep

        def export_to_numpy(self, dst: AsymmetricDeductiveBridge) -> None:
            with torch.no_grad():
                dst.rot_theta = self.rot_theta.detach().cpu().numpy().astype(np.float32)
                dst.mid_kappa = float(torch.clamp(self.mid_kappa, 0.25, 6.0).item())
                dst.mid_bias = float(self.mid_bias.item())
                dst.cancel_gamma = float(torch.clamp(self.cancel_gamma, 0.0, 1.0).item())
                dst.asym_gamma = float(torch.clamp(self.asym_gamma, 0.0, 1.0).item())
                dst.pol_gain = float(torch.clamp(self.pol_gain, 0.5, 6.0).item())
                dst.alpha = float(torch.clamp(self.alpha, -0.90, 0.90).item())
                dst.skel_U = (
                    self.skel_U_re.detach().cpu().numpy().astype(np.float32)
                    + 1j * self.skel_U_im.detach().cpu().numpy().astype(np.float32)
                ).astype(np.complex64)
                dst.skel_V = (
                    self.skel_V_re.detach().cpu().numpy().astype(np.float32)
                    + 1j * self.skel_V_im.detach().cpu().numpy().astype(np.float32)
                ).astype(np.complex64)
                dst.skel_bias = (
                    self.skel_b_re.detach().cpu().numpy().astype(np.float32)
                    + 1j * self.skel_b_im.detach().cpu().numpy().astype(np.float32)
                ).astype(np.complex64)

    return TorchAsymmetricDeductiveBridge(bridge_np)


__all__ = [
    "AsymmetricDeductiveBridge",
    "PrimCFARMultiHopRouter",
    "build_torch_asymmetric_deductive_bridge",
    "peel_logical_clauses",
]
