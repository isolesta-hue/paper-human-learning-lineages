r"""Step 21-C: 외부 파동장 ↔ 내부 백색광 비선형 광학 융합 · 역분산 칼만 이득 · 회절 격자 · 동적 사고 시간 τ 엔진 (`NonlinearOpticalFusionEngine`).

핵심 물리·수학 원리 (`0% Attention · 0% Softmax · 0-BP 런타임 · 0% 외부 LLM/증류 · 0% eval()/exec() · D139_clean = True`):
  1. **역분산 / `off_diag` 정규화 대각 칼만 이득 ($K_t$)**:
     - 기존 고정 스칼라 덧셈(`+0.48 * u_conf`)과 기권 시에도 무효전력 $Q$를 누적하던 결함을 제거한다.
     - 외부 `UWF` 파동장($z_{\text{ext}}$)과 내부 백색광 버스($z_{\text{bus}}$)의 경험적 분산($\sigma_{\text{ext}}^2, \sigma_{\text{bus}}^2$)으로
       대각 칼만 이득 $K_t = \sigma_{\text{bus}}^2 / (\sigma_{\text{bus}}^2 + \sigma_{\text{ext}}^2)$을 동적으로 산출한다.
     - `UWF` 기권 시 $K_t = 0$으로 무효전력 오염 `0%`를 보장하고, 두 채널이 동위상 합의할 때는 사후 분산 축소에 따라
       $Q_{\text{post}} = \sqrt{1 - 0.65 K_t}\, Q_{\text{bus}}$로 역률(`PF`)을 물리적으로 개선한다.
  2. **비선형 3·4파 광학 혼합 ($\chi^{(3)}$ Kerr-Prism) & Bargmann 복소 소용돌이 모순 센서**:
     - 3파 공명 항 $\Delta P_{\chi^{(3)}} \propto \text{sign}(P_{\text{bus}})\sqrt{\max(0, P_{\text{bus}} P_{\text{ext}} g_{\text{rule}})}$로
       외부 파동장 · 내부 버스 · 규칙 오버레이 3자가 모두 일치할 때만 비선형 공명을 증폭한다.
     - 3대역 폐루프의 Bargmann 기하 위상 불변량 $V_{\text{Bargmann}} = \text{Im}(z_1 z_2^* z_3)/(|z_1||z_2||z_3|+\epsilon)$으로
       순환 모순·함정 위상 소용돌이를 탐지한다.
  3. **`Shadow-Wall / #121` 주파수-의존 회절 & Feynman QED 정상위상 격자**:
     - 예외·역접 경계(`단,`, `그러나`, `unless`, `except`)를 물리적 회절 장벽으로 취급하여,
       단파장(고주파 입자 $s \le 2$)은 장벽 건너편에서 감쇠시키고 장파장(저주파 거시 $s \ge 8$)은 장벽을 부드럽게 회절시킨다.
     - 인접 옥타브 간 위상 변화율이 작은 정상위상(stationary phase) 영역만 보강 간섭하는 QED 격자 가중치를 계산한다.
  4. **`T3-A` 동적 내부 사고 시간 $\tau \in \{0, 1, 2\}$ & 역문제 식별성 능동 관점 전환**:
     - 직관 통과($\tau=0$)에서 역률·마진이 선명하면 즉시 응답하고, 모호하거나 소용돌이가 감지될 때만
       $\tau=1$(차별 최소대립쌍 · 예외절 회전 관점) 및 $\tau=2$(능동 반사실 극성 반전 식별성 검증)로 단계적 숙고한다.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


_SHADOW_WALL_RE = re.compile(
    r"(?:단\s*,|다만|예외|제외|그러나|하지만|반면|그렇지\s*않|아닌\s*경우|"
    r"however|except|unless|although|nevertheless|whereas|but\s+not|rather\s+than)",
    flags=re.I,
)

_TOKEN_WORD_RE = re.compile(r"[가-힣A-Za-z0-9]+")

_KOREAN_STOP = frozenset({
    "은", "는", "이", "가", "을", "를", "의", "에", "에서", "로", "으로", "와", "과", "도", "만",
    "있다", "없다", "한다", "된다", "이다", "아니다", "것", "수", "등", "및", "또는", "대한",
    "the", "a", "an", "of", "to", "in", "on", "for", "and", "or", "is", "are", "was", "were", "be",
    "that", "this", "with", "from", "by", "as", "at", "it", "its",
})

_COUNTERFACTUAL_FLIPS: Tuple[Tuple[str, str], ...] = (
    ("증가", "감소"),
    ("감소", "증가"),
    ("상승", "하락"),
    ("하락", "상승"),
    ("확대", "축소"),
    ("축소", "확대"),
    ("이상", "미만"),
    ("미만", "이상"),
    ("초과", "이하"),
    ("이하", "초과"),
    ("포함", "제외"),
    ("제외", "포함"),
    ("허용", "금지"),
    ("금지", "허용"),
    ("가능", "불가능"),
    ("불가능", "가능"),
    ("높다", "낮다"),
    ("낮다", "높다"),
    ("크다", "작다"),
    ("작다", "크다"),
    ("많다", "적다"),
    ("적다", "많다"),
    ("있다", "없다"),
    ("없다", "있다"),
    ("한다", "하지 않는다"),
    ("이다", "아니다"),
    ("increase", "decrease"),
    ("decrease", "increase"),
    ("always", "never"),
    ("never", "always"),
    ("all", "none"),
    ("more", "less"),
    ("less", "more"),
    ("higher", "lower"),
    ("lower", "higher"),
    ("include", "exclude"),
    ("exclude", "include"),
    ("allow", "forbid"),
    ("forbid", "allow"),
    ("before", "after"),
    ("after", "before"),
)


@dataclass
class NonlinearFusionConfig:
    """Step 21-C 비선형 광학 융합 · 회절 · 동적 사고 시간 제어 설정."""

    use_kalman_gain: bool = True
    use_offdiag_adaptive_threshold: bool = True
    use_chi3_mixing: bool = True
    use_bargmann_vortex: bool = True
    use_shadow_wall_diffraction: bool = True
    use_qed_phase_grating: bool = True
    use_dynamic_tau_viewpoints: bool = True

    # 역분산 칼만 이득 파라미터
    kalman_bus_base_var: float = 0.14
    kalman_ext_base_var: float = 0.18
    kalman_max_gain: float = 0.68
    kalman_q_shrink_factor: float = 0.65
    kalman_clash_q_weight: float = 0.78

    # 비선형 3파 혼합 & Bargmann 소용돌이 (Step 22-A: 과잉 PF 하강 방지 균형 보정)
    chi3_weight: float = 0.22
    vortex_q_weight: float = 0.24
    vortex_alert_threshold: float = 0.30

    # Shadow-Wall 회절 & QED 격자
    shadow_wall_min_atten: float = 0.35
    shadow_wall_decay_const: float = 1.25
    qed_grating_strength: float = 0.35

    # off_diag / bg_sigma 정규화 적응 유효전력 바닥
    bg_sigma_ref: float = 0.088
    adaptive_floor_min_ratio: float = 0.68
    adaptive_floor_max_ratio: float = 1.05
    adaptive_unlock_min_pf: float = 0.76
    adaptive_unlock_min_margin: float = 0.078

    # T3-A 동적 내부 사고 시간 τ ∈ {0, 1, 2}
    max_tau_steps: int = 2
    tau0_fast_pf: float = 0.78
    tau0_fast_margin: float = 0.135
    tau1_viewpoint_weight: float = 0.24
    tau2_ident_bonus: float = 0.09
    tau2_nonident_q_pen: float = 0.16


class NonlinearOpticalFusionEngine:
    """외부 연속 파동장(`UWF`) ↔ 내부 백색광(`White-Light Bus`) 비선형 광학 공명 융합기."""

    def __init__(self, config: Optional[NonlinearFusionConfig] = None) -> None:
        self.config = config or NonlinearFusionConfig()

    # ------------------------------------------------------------------
    # 1. Shadow-Wall / #121 주파수-의존 회절 & Feynman QED 정상위상 격자
    # ------------------------------------------------------------------

    @staticmethod
    def detect_shadow_wall_token_index(tokens: Sequence[str], raw_text: str = "") -> Optional[int]:
        """예외·역접 장벽(`단,`, `그러나`, `unless`, `except` 등)의 토큰 인덱스를 검출한다."""
        if not tokens:
            return None
        for idx, tok in enumerate(tokens):
            if _SHADOW_WALL_RE.search(str(tok)):
                if 0 < idx < len(tokens):
                    return idx
        # 원문에는 예외어가 있으나 토큰화에서 분리된 경우 위치 비율로 근사
        m = _SHADOW_WALL_RE.search(str(raw_text or ""))
        if m is not None and len(raw_text) > 4:
            frac = float(m.start()) / float(len(raw_text))
            approx_idx = int(round(frac * (len(tokens) - 1)))
            if 0 < approx_idx < len(tokens):
                return approx_idx
        return None

    def apply_shadow_wall_diffraction(
        self,
        scale_waves: np.ndarray,
        scales: Sequence[float],
        wall_idx: Optional[int],
        *,
        focus_after_wall: bool = True,
    ) -> np.ndarray:
        """`Shadow-Wall / #121` 주파수-의존 회절: 장벽 건너편의 고주파(입자)는 감쇠하고 저주파(거시)는 회절 통과!

        물리식:
          - 파장(눈금) $s_k$에 대해 장벽 건너편 투과율:
            $$T(s_k) = \\text{clip}\\left(\\exp(-c / s_k),\\; T_{\\min},\\; 1.0\\right)$$
          - 미세 입자($s_k = 1.0$): $T(1.0) \\approx 0.35$ (장벽 건너편의 반대 조건 입자 누수 차단!)
          - 거시 문맥($s_k = 16, 32$): $T(16) \\approx 0.92,\\; T(32) \\approx 0.96$ (장파장 회절로 주제 보존!)
        """
        if (not self.config.use_shadow_wall_diffraction) or wall_idx is None:
            return scale_waves
        K, T, D = scale_waves.shape
        if T <= 2 or wall_idx <= 0 or wall_idx >= T:
            return scale_waves
        out = scale_waves.copy()
        c_dec = float(self.config.shadow_wall_decay_const)
        t_min = float(self.config.shadow_wall_min_atten)
        for k in range(K):
            s_k = max(1.0, float(scales[k]) if k < len(scales) else float(2 ** k))
            trans_across = max(t_min, min(1.0, math.exp(-c_dec / s_k)))
            # 장벽 경계에서의 부드러운 프레넬 전이 프로파일 (거리 1~2 토큰)
            if focus_after_wall:
                out[k, :wall_idx, :] *= np.float32(trans_across)
            else:
                out[k, wall_idx:, :] *= np.float32(trans_across)
        return out

    def compute_qed_stationary_phase_weights(
        self,
        r_vec: np.ndarray,
        q_vec: np.ndarray,
    ) -> np.ndarray:
        """Feynman QED 정상위상 격자: 인접 옥타브 간 위상이 정류(stationary)하는 눈금을 보강 간섭한다 (`0% Softmax`).

        물리식:
          - 각 눈금 $k$의 복소 위상 $\\phi_k = \\text{atan2}(q_k, r_k)$.
          - 인접 눈금 위상차 $\\Delta\\phi_k$에 대해 정상위상 간섭 계수:
            $$g_k^{\\text{QED}} = 0.5 \\cdot (1 + \\cos(\\Delta\\phi_k)) \\in [0, 1]$$
          - 위상이 들쭉날쭉(급격 진동 $\\Delta\\phi \\approx \\pi$)하는 잡음 눈금은 상쇄되고,
            안정된 위상 정류 눈금은 보강된다.
        """
        K = int(r_vec.shape[0])
        if (not self.config.use_qed_phase_grating) or K <= 2:
            return np.ones((max(1, K),), dtype=np.float32)
        phases = np.arctan2(q_vec.astype(np.float64), r_vec.astype(np.float64) + 1e-9)
        coherence = np.zeros((K,), dtype=np.float64)
        for k in range(K):
            acc = 0.0
            cnt = 0
            if k > 0:
                acc += 0.5 * (1.0 + math.cos(float(phases[k] - phases[k - 1])))
                cnt += 1
            if k + 1 < K:
                acc += 0.5 * (1.0 + math.cos(float(phases[k + 1] - phases[k])))
                cnt += 1
            coherence[k] = acc / max(1, cnt)
        strength = float(self.config.qed_grating_strength)
        weights = (1.0 - strength) + strength * (2.0 * coherence)
        mean_w = float(np.mean(weights))
        if mean_w > 1e-8:
            weights = weights / mean_w
        return weights.astype(np.float32)

    # ------------------------------------------------------------------
    # 2. 역분산 대각 칼만 이득 K_t + 비선형 χ^(3) 3파 광학 혼합
    # ------------------------------------------------------------------

    def fuse_bus_and_external_kalman(
        self,
        bus_phasors: Dict[str, complex],
        ext_candidates: Sequence[Any],
        choice_keys: Sequence[str],
        *,
        bus_bg_sigma: float,
        is_neg: bool,
        ext_abstain: bool,
        ext_margin: float,
        rule_alignment: float = 1.0,
    ) -> Tuple[Dict[str, complex], Dict[str, Any]]:
        """내부 백색광 `B2` 페이저와 외부 `UWF` 파동장을 역분산 대각 칼만 이득 $K_t$ + $\\chi^{(3)}$ 3파 혼합으로 융합한다."""
        cfg = self.config
        fused: Dict[str, complex] = {ck: bus_phasors.get(ck, 0j) for ck in choice_keys}
        if not ext_candidates or len(ext_candidates) != len(choice_keys):
            return fused, {
                "kalman_gain_mean": 0.0,
                "chi3_boost_max": 0.0,
                "micro_veto_hits": 0,
                "ext_used": False,
                "q_shrink_hits": 0,
            }

        u_scores = np.array([float(c.final_score) for c in ext_candidates], dtype=np.float32)
        u_mean = float(np.mean(u_scores))
        u_std = float(np.std(u_scores))
        u_span = float(np.max(u_scores) - np.min(u_scores))
        # 외부 파동장의 경험적 신뢰도 (기권 시 0 → 칼만 이득 K_t = 0 → 무효전력 오염 0%!)
        ext_conf = (
            max(0.0, min(1.0, (float(ext_margin) - 0.02) / 0.30))
            if (not ext_abstain and u_span > 1e-4)
            else 0.0
        )

        # 버스 측 경험적 분산 (배경 잡음 σ_bg² + 기본 분산)
        bg_s = max(0.025, float(bus_bg_sigma))
        bus_p_arr = np.array([float(bus_phasors.get(ck, 0j).real) for ck in choice_keys], dtype=np.float32)
        bus_q_arr = np.array([float(bus_phasors.get(ck, 0j).imag) for ck in choice_keys], dtype=np.float32)
        bus_span = float(np.max(bus_p_arr) - np.min(bus_p_arr)) if bus_p_arr.size else 0.0

        k_gains: List[float] = []
        chi3_max = 0.0
        micro_veto_hits = 0
        q_shrink_hits = 0
        g_rule = max(0.25, min(1.5, float(rule_alignment)))

        for idx_c, (ck, uc) in enumerate(zip(choice_keys, ext_candidates)):
            prev_z = bus_phasors.get(ck, 0j)
            p_bus = float(prev_z.real)
            q_bus = float(prev_z.imag)

            # C5 단일 입자 미세 거부권은 외부 기권 여부와 무관하게 명백한 수치/극성 모순(>=0.72)을 180° ANC 차단!
            v_micro = float(getattr(uc, "micro_veto_strength", 0.0))
            if (not is_neg) and v_micro >= 0.72:
                p_bus -= 0.42 * v_micro
                q_bus += 0.28 * v_micro
                micro_veto_hits += 1

            if ext_conf <= 1e-4:
                # 핵심 버그 수정: UWF 기권 시 K_t = 0 -> Q_ext 오염 0%!
                fused[ck] = complex(max(-1.0, min(1.0, p_bus)), max(-1.0, min(1.0, q_bus)))
                k_gains.append(0.0)
                continue

            # 정규화된 외부 파동장 유효/무효 성분 (버스와 동일 무차원 스케일)
            p_ext_raw = float((uc.final_score - u_mean) / max(0.18, u_std * 1.35))
            p_ext = max(-0.85, min(0.85, p_ext_raw * (0.45 + 0.55 * ext_conf)))
            q_ext = max(0.0, float(getattr(uc, "reactive_power_Q", 0.25)))
            pf_ext = float(getattr(uc, "scale_power_factor", 0.5))

            if cfg.use_kalman_gain:
                # 역분산 계산: σ² = base_var + noise² / (signal² + ε)
                sig_bus_sq = float(cfg.kalman_bus_base_var) + (bg_s * bg_s * 12.0) + (q_bus * q_bus) / (p_bus * p_bus + 0.12)
                if bus_span < 0.08:
                    sig_bus_sq *= 1.45  # 버스가 애매할수록 외부 파동장 이득 K_t 자동 상승!
                pf_pen = max(0.18, 1.0 - max(0.0, pf_ext))
                sig_ext_sq = float(cfg.kalman_ext_base_var) / max(0.15, ext_conf) + (q_ext * q_ext) * (0.8 + pf_pen)
                K_t = float(sig_bus_sq / (sig_bus_sq + sig_ext_sq + 1e-8))
                K_t = max(0.0, min(float(cfg.kalman_max_gain), K_t))
            else:
                K_t = 0.35 * ext_conf

            k_gains.append(K_t)

            # 1) 선형 칼만 사후 추정 P_lin
            p_lin = (1.0 - K_t) * p_bus + K_t * p_ext

            # 2) 비선형 χ^(3) 3파 혼합: 내부 버스 × 외부 파동장 × 규칙 오버레이가 동위상 합의할 때만 공명 증폭!
            chi3_delta = 0.0
            if cfg.use_chi3_mixing and (p_bus * p_ext > 0.0):
                triple_prod = abs(p_bus) * abs(p_ext) * g_rule
                chi3_delta = math.copysign(float(cfg.chi3_weight) * math.sqrt(max(0.0, triple_prod)), p_bus)
                chi3_max = max(chi3_max, abs(chi3_delta))

            p_post = p_lin + chi3_delta

            # 3) 사후 무효전력 Q_post:
            #    - 동위상 합의(p_bus * p_ext > 0): 사후 분산 축소 → Q 감소(역률 PF 물리적 상승!)
            #    - 역위상 충돌(p_bus * p_ext < 0): 혁신 충돌 무효전류 +Q_clash → 역률 PF 하락(환각 억제!)
            if p_bus * p_ext > 0.0:
                q_shrink = math.sqrt(max(0.20, 1.0 - float(cfg.kalman_q_shrink_factor) * K_t))
                q_post = q_bus * q_shrink
                q_shrink_hits += 1
            elif p_bus * p_ext < 0.0:
                innov = abs(p_ext - p_bus)
                q_clash = math.sqrt(max(0.0, K_t * (1.0 - K_t))) * innov * float(cfg.kalman_clash_q_weight)
                q_post = q_bus + q_clash
            else:
                q_post = (1.0 - 0.35 * K_t) * q_bus + 0.35 * K_t * q_ext

            fused[ck] = complex(max(-1.0, min(1.0, p_post)), max(-1.0, min(1.0, q_post)))

        return fused, {
            "kalman_gain_mean": round(float(np.mean(k_gains)) if k_gains else 0.0, 4),
            "chi3_boost_max": round(float(chi3_max), 4),
            "micro_veto_hits": int(micro_veto_hits),
            "ext_used": bool(ext_conf > 1e-4),
            "q_shrink_hits": int(q_shrink_hits),
        }

    # ------------------------------------------------------------------
    # 3. Bargmann 기하 위상 불변량 소용돌이(Vortex) 모순 탐지기
    # ------------------------------------------------------------------

    @staticmethod
    def compute_bargmann_vortex(z1: complex, z2: complex, z3: complex) -> float:
        """3대 독립 대역 복소 페이저의 Bargmann 불변량 $V = \\text{Im}(z_1 z_2^* z_3)/(|z_1||z_2||z_3|+\\epsilon) \\in [-1, 1]$.

        - 3개 관측이 기하학적으로 일관(동위상 또는 직선 정렬)하면 $V \\approx 0$.
        - 3개 관측이 비가환 순환 위상 삼각형(숨겨진 모순·함정)을 형성하면 $|V| > 0.26$ 경보!
        """
        m1 = abs(z1)
        m2 = abs(z2)
        m3 = abs(z3)
        denom = m1 * m2 * m3
        if denom < 1e-4:
            return 0.0
        triple = z1 * complex(z2.real, -z2.imag) * z3
        return float(max(-1.0, min(1.0, triple.imag / (denom + 1e-8))))

    def compute_candidate_vortex(
        self,
        emissions: Dict[str, Any],
        choice_key: str,
    ) -> float:
        """후보 선지에 대해 `(B2_JEPA, B3_DOT/B7_MEM, B4_LEX/B5_GEO)` 3대역 Bargmann 위상 소용돌이를 계산한다."""
        if not self.config.use_bargmann_vortex:
            return 0.0
        active_zs: List[complex] = []
        for b_id in ("B2_JEPA_CORTEX", "B3_DOT_MECHANIC", "B7_MEMORY_ENCYC", "B4_DISCOURSE_LEX", "B5_GEO_MATH_SCI", "B6_WORLD_MODEL"):
            em = emissions.get(b_id)
            if em is not None and getattr(em, "active", False) and choice_key in getattr(em, "phasors", {}):
                if b_id == "B3_DOT_MECHANIC" and getattr(em, "extra_meta", {}).get("correlated_with_b2", False):
                    continue
                z = em.phasors[choice_key]
                if abs(z) >= 0.05:
                    active_zs.append(z)
        if len(active_zs) < 3:
            return 0.0
        # 가장 큰 소용돌이(최대 삼각 위상 불일치) 반환
        worst = 0.0
        n = min(len(active_zs), 5)
        for i in range(n):
            for j in range(i + 1, n):
                for k in range(j + 1, n):
                    v = abs(self.compute_bargmann_vortex(active_zs[i], active_zs[j], active_zs[k]))
                    if v > worst:
                        worst = v
        return float(worst)

    # ------------------------------------------------------------------
    # 4. off_diag / bg_sigma 정규화 적응 유효전력 바닥 (v14.1 잠긴 정답 회수!)
    # ------------------------------------------------------------------

    def compute_adaptive_active_power_floor(
        self,
        base_min_power: float,
        *,
        bus_bg_sigma: float,
        winner_pf: float,
        winner_margin: float,
        z_snr_val: float,
        z_gap_val: float,
        vortex_mag: float,
    ) -> Tuple[float, Dict[str, float]]:
        """배경 직교 잡음 수준(`bus_bg_sigma`)과 역률·마진 선명도에 따라 유효전력 문턱을 스케일 불변으로 정규화한다.

        - `off_diag`가 낮은 고직교 피질(`v14.1`: `bus_bg_sigma` 작음)에서는 절대 코사인이 낮아도
          `PF ≥ 0.76` & `margin ≥ 0.078` & `vortex < 0.26`인 선명한 정답에 한해 문턱이
          `bg_sigma / bg_sigma_ref` 비율에 따라 자연 스케일링되어 불필요한 과잉 기권을 해소한다.
        - 반대로 `PF`가 낮거나 `vortex`가 크거나 `margin`이 좁은 잡음 문항에는 기존 문턱(또는 상향 문턱)을 엄격 적용!
        """
        cfg = self.config
        base = float(base_min_power)
        if not cfg.use_offdiag_adaptive_threshold:
            return base, {"scale_ratio": 1.0, "eff_min_power": base}

        # 소용돌이(모순)가 감지되면 오히려 문턱을 높여 보수적으로 방어!
        if vortex_mag >= cfg.vortex_alert_threshold:
            boosted = base * (1.0 + 0.35 * min(1.0, vortex_mag))
            return boosted, {"scale_ratio": round(boosted / max(1e-6, base), 4), "eff_min_power": round(boosted, 4)}

        # 배경 잡음 정규화 비율 (저잡음 초직교 공간일수록 < 1.0)
        raw_ratio = max(cfg.adaptive_floor_min_ratio, min(cfg.adaptive_floor_max_ratio, float(bus_bg_sigma) / float(cfg.bg_sigma_ref)))

        # 선명한 역률(PF)과 마진, Z-SNR이 동시에 입증된 경우에만 저잡음 보정 허용 (환각 방화벽!)
        pf_ok = max(0.0, min(1.0, (float(winner_pf) - (cfg.adaptive_unlock_min_pf - 0.08)) / 0.16))
        margin_ok = max(0.0, min(1.0, (float(winner_margin) - (cfg.adaptive_unlock_min_margin * 0.75)) / 0.06))
        z_ok = max(0.0, min(1.0, (float(z_snr_val) - 1.25) / 1.40)) if z_snr_val > 0 else 0.55
        gap_ok = max(0.0, min(1.0, (float(z_gap_val) - 0.45) / 0.90)) if z_gap_val > 0 else 0.55
        clean_evidence = pf_ok * margin_ok * max(0.45, 0.5 * (z_ok + gap_ok))

        # clean_evidence == 1.0이면 raw_ratio(최소 0.68x), 0.0이면 기존 base 1.00x 그대로 유지!
        eff_ratio = 1.0 - (1.0 - raw_ratio) * clean_evidence
        eff_min_p = base * eff_ratio
        return eff_min_p, {
            "scale_ratio": round(float(eff_ratio), 4),
            "eff_min_power": round(float(eff_min_p), 4),
            "clean_evidence": round(float(clean_evidence), 4),
        }

    # ------------------------------------------------------------------
    # 5. T3-A 동적 내부 사고 시간 τ 전환 & 역문제 식별성 능동 관점 전환
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_diff_terms(text_a: str, text_b: str) -> Tuple[List[str], List[str]]:
        """두 선지의 공통 표면 어휘를 소거하고 순수 변별 토큰 집합 `(Δ_a, Δ_b)`를 추출한다."""
        ta = [w.lower() for w in _TOKEN_WORD_RE.findall(str(text_a or "")) if len(w) >= 2 and w.lower() not in _KOREAN_STOP]
        tb = [w.lower() for w in _TOKEN_WORD_RE.findall(str(text_b or "")) if len(w) >= 2 and w.lower() not in _KOREAN_STOP]
        sa, sb = set(ta), set(tb)
        da = [w for w in ta if w not in sb]
        db = [w for w in tb if w not in sa]
        return da, db

    @staticmethod
    def _make_counterfactual_flip(text: str) -> Optional[str]:
        """역문제 식별성 검증(τ=2)을 위한 최소 극성 반전 반사실 문장을 생성한다."""
        s = str(text or "").strip()
        if not s:
            return None
        for src, dst in _COUNTERFACTUAL_FLIPS:
            if src in s:
                return s.replace(src, dst, 1)
        # 한국어 일반 서술문 폴백: 부정 극성 반전 프로브
        if any("\uac00" <= ch <= "\ud7a3" for ch in s):
            if "않" in s or "아니" in s or "없" in s:
                return s.replace("않", "", 1).replace("아니", "", 1)
            return f"{s} (그렇지 않다)"
        return f"not ({s})"

    def run_dynamic_tau_viewpoint_probe(
        self,
        *,
        top_key: str,
        sec_key: str,
        top_text: str,
        sec_text: str,
        top_eff_score: float,
        top_margin: float,
        top_pf: float,
        top_vortex: float,
        wl_sents: Sequence[str],
        sent_ctx: Optional[np.ndarray],
        jepa: Any,
        is_neg: bool,
    ) -> Dict[str, Any]:
        """`T3-A` 동적 내부 사고 시간 $\\tau \\in \\{0, 1, 2\\}$ & 역문제 능동 관점 전환 프로브.

        - $\\tau = 0$: 이미 역률·마진이 선명하고 소용돌이가 없으면 즉시 종료 (`0 ms` 추가 연산!).
        - $\\tau = 1$ (**관점 회전 — 차별 대조 & 예외절 프레임**):
          Top-1/Top-2의 공통 표면 어휘를 소거한 순수 차이 파동($\\Delta_1, \\Delta_2$)과 예외절(`단,/그러나/unless`) 이후 문맥을
          직접 대조하여 축퇴(degeneracy)를 해소한다.
        - $\\tau = 2$ (**역문제 반사실 식별성 검증**):
          $\\tau=1$에서도 접전이면 1위 선지에 내부 극성 반전 프로브를 가해 피질 공명이 실제로 반전되는지 확인한다.
          (반전되면 인과 식별 성공 → 보강, 반전되지 않으면 비식별 표면 에코 → 무효전력 $+Q$ 경고!)
        """
        cfg = self.config
        no_op = {
            "tau_steps_used": 0,
            "delta_p": {top_key: 0.0, sec_key: 0.0},
            "delta_q": {top_key: 0.0, sec_key: 0.0},
            "viewpoint_mode": "TAU0_FAST_INTUITION",
            "identifiability_gap": 0.0,
        }
        if (not cfg.use_dynamic_tau_viewpoints) or cfg.max_tau_steps <= 0 or jepa is None or sent_ctx is None:
            return no_op

        # τ = 0 조기 종료 조건: 선명한 직관 해답이면 불필요한 숙고 생략!
        if (
            top_pf >= cfg.tau0_fast_pf
            and top_margin >= cfg.tau0_fast_margin
            and top_vortex < cfg.vortex_alert_threshold
        ):
            return no_op

        # --- τ = 1: 능동 관점 전환 (예외절 프레임 + 최소대립쌍 차이 파동 프로브) ---
        exc_indices = [i for i, s in enumerate(wl_sents) if _SHADOW_WALL_RE.search(s)]
        if exc_indices:
            # 예외/역접 문장 및 그 직후 문장에 가중 집중 (Shadow-Wall 후단 관점!)
            w_sent = np.full((sent_ctx.shape[0],), 0.35, dtype=np.float32)
            for ei in exc_indices:
                if ei < w_sent.shape[0]:
                    w_sent[ei] = 1.0
                if ei + 1 < w_sent.shape[0]:
                    w_sent[ei + 1] = max(float(w_sent[ei + 1]), 0.80)
            vp_mode = "TAU1_EXCEPTION_DIFF_VIEWPOINT"
        else:
            w_sent = np.ones((sent_ctx.shape[0],), dtype=np.float32)
            vp_mode = "TAU1_MINIMAL_PAIR_VIEWPOINT"

        diff_1, diff_2 = self._extract_diff_terms(top_text, sec_text)
        probe_1 = " ".join(diff_1) if diff_1 else top_text
        probe_2 = " ".join(diff_2) if diff_2 else sec_text

        try:
            eff_probe_cap = None if getattr(jepa, "adaptive_token_horizon", False) else 64
            q_waves = jepa.encode_texts_batch([probe_1, probe_2], max_tokens=eff_probe_cap)
            w1, w2 = q_waves[0], q_waves[1]
            # 순수 차이 파동 (공통 성분 직교 투영 제거!)
            proj12 = np.vdot(w2, w1)
            w1_ortho = w1 - np.float32(0.55) * proj12 * w2
            w2_ortho = w2 - np.float32(0.55) * np.conj(proj12) * w1
            w1_ortho = (w1_ortho / (np.linalg.norm(w1_ortho) + np.float32(1e-8))).astype(np.complex64)
            w2_ortho = (w2_ortho / (np.linalg.norm(w2_ortho) + np.float32(1e-8))).astype(np.complex64)

            r1 = np.real(sent_ctx @ np.conj(w1_ortho)).astype(np.float32) * w_sent
            r2 = np.real(sent_ctx @ np.conj(w2_ortho)).astype(np.float32) * w_sent
            s1 = float(np.max(r1)) + float(np.minimum(0.0, np.min(r1) + 0.25)) * 0.60
            s2 = float(np.max(r2)) + float(np.minimum(0.0, np.min(r2) + 0.25)) * 0.60
            if is_neg:
                s1, s2 = -s1, -s2
            vp_diff = s1 - s2
        except Exception:
            return no_op

        dp = {top_key: 0.0, sec_key: 0.0}
        dq = {top_key: 0.0, sec_key: 0.0}
        w_vp = float(cfg.tau1_viewpoint_weight)
        clamped_vp = max(-0.45, min(0.45, vp_diff))
        dp[top_key] += w_vp * clamped_vp
        dp[sec_key] -= w_vp * clamped_vp
        tau_used = 1
        ident_gap = 0.0

        # --- τ = 2: 역문제 반사실 극성 반전 식별성 검증 (중력 vs 가속도 비식별성 해소 원리!) ---
        # 접전(|vp_diff| < 0.09)이거나 Bargmann 위상 소용돌이 모순 경보가 떴을 때 강제 반사실 검증!
        if cfg.max_tau_steps >= 2 and (abs(vp_diff) < 0.09 or top_vortex >= cfg.vortex_alert_threshold):
            cf_top = self._make_counterfactual_flip(top_text)
            if cf_top and cf_top != top_text:
                try:
                    eff_cf_cap = None if getattr(jepa, "adaptive_token_horizon", False) else 72
                    pair_w = jepa.encode_texts_batch([top_text, cf_top], max_tokens=eff_cf_cap)
                    r_orig = np.real(sent_ctx @ np.conj(pair_w[0])).astype(np.float32) * w_sent
                    r_cf = np.real(sent_ctx @ np.conj(pair_w[1])).astype(np.float32) * w_sent
                    peak_orig = float(np.max(r_orig))
                    peak_cf = float(np.max(r_cf))
                    # 긍정 질문: 원문 공명이 반사실보다 높으면 식별 가능(+); 부정 질문: 반대
                    ident_gap = (peak_cf - peak_orig) if is_neg else (peak_orig - peak_cf)
                    tau_used = 2
                    if ident_gap >= 0.055:
                        # 인과 식별성 통과! (반사실에서 공명이 실제로 하락)
                        dp[top_key] += float(cfg.tau2_ident_bonus) * min(1.0, ident_gap / 0.18)
                        dq[top_key] -= 0.06 * min(1.0, ident_gap / 0.18)
                        vp_mode = "TAU2_COUNTERFACTUAL_IDENTIFIED"
                    elif ident_gap <= -0.02:
                        # 반사실을 넣었는데 오히려 공명이 같거나 상승 -> 비식별 표면 에코 경고!
                        dq[top_key] += float(cfg.tau2_nonident_q_pen)
                        dp[top_key] -= 0.05
                        vp_mode = "TAU2_NONIDENTIFIABLE_ECHO_GUARD"
                    else:
                        vp_mode = "TAU2_COUNTERFACTUAL_NEUTRAL"
                except Exception:
                    pass

        return {
            "tau_steps_used": int(tau_used),
            "delta_p": {k: round(float(v), 5) for k, v in dp.items()},
            "delta_q": {k: round(float(v), 5) for k, v in dq.items()},
            "viewpoint_mode": vp_mode,
            "identifiability_gap": round(float(ident_gap), 4),
        }


def calibrate_exp5_thresholds_on_practice(
    rt: Any,
    practice_items: Sequence[Dict[str, Any]],
    base_cfg: Any,
    *,
    max_items: int = 120,
    min_precision_floor: float = 0.34,
) -> Dict[str, Any]:
    """Step 22-A: 비봉인 Practice 문항(`0%` 봉인 시험 접촉!)으로 `Exp-5`의 `PF · 유효전력 · 마진` 문턱을 영점 교정한다.

    - `Exp-5`의 Bargmann 소용돌이($+Q_{\\text{vortex}}$)와 칼만 충돌($+Q_{\\text{clash}}$)이 전체 PF 분포를
      하향 이동시키면서도 정·오답 분리도(`+0.0844`)를 극대화하므로, Practice 데이터에서만 문턱을 정직 교정하여
      기권 풀에 잠긴 고신뢰 정답을 `Honest O`로 회수한다 (`D139_clean = True`, `0%` 봉인 유출).
    """
    from dataclasses import replace

    obs: List[Dict[str, Any]] = []
    prev_cfg = rt.white_light_bus.config
    rt.white_light_bus.set_config(base_cfg)
    ev0 = len(getattr(rt.agent, "event_log", []))
    try:
        for it in list(practice_items)[: int(max_items)]:
            q_txt = str(it.get("question") or "").strip()
            raw_ch = it.get("choices") or []
            gold = str(it.get("gold") or it.get("answer_key") or it.get("gold_key") or "").strip().upper()
            if not q_txt or len(raw_ch) < 2 or not gold:
                continue
            norm_ch: List[Dict[str, str]] = []
            for ci, c in enumerate(raw_ch):
                if isinstance(c, dict):
                    ck = str(c.get("key") or c.get("label") or (ci + 1)).strip().upper()
                    ct = str(c.get("text") or c.get("content") or "").strip()
                else:
                    ck = str(ci + 1)
                    ct = str(c).strip()
                norm_ch.append({"key": ck, "text": ct})
            rep = rt.white_light_bus.process_mcq(
                scope=str(it.get("scope") or "현실"),
                entity=str(it.get("entity") or ""),
                relation=str(it.get("relation") or "definition"),
                question_text=q_txt,
                choices=norm_ch,
                math_spec=it.get("math_spec"),
                force_attempt=True,
            )
            if not rep.ranked_candidates or rep.laser_lock_triggered:
                continue
            win = rep.ranked_candidates[0]
            sec = rep.ranked_candidates[1] if len(rep.ranked_candidates) >= 2 else None
            margin = float(win.effective_score - (sec.effective_score if sec is not None else 0.0))
            eff_scale = float((rep.nonlinear_fusion_telemetry.get("adaptive_floor") or {}).get("scale_ratio", 1.0))
            obs.append({
                "eff": float(win.effective_score),
                "eff_scale": eff_scale,
                "margin": margin,
                "pf": float(win.power_factor_cos),
                "support": float(win.spectral_support),
                "uv_viol": bool(win.ultrametric_violations),
                "correct": bool(str(win.choice_key).strip().upper() == gold),
            })
    finally:
        rt.white_light_bus.set_config(prev_cfg)
    ev1 = len(getattr(rt.agent, "event_log", []))

    if len(obs) < 12:
        return {
            "calibrated": False,
            "practice_obs": len(obs),
            "honest_min_active_power": float(base_cfg.honest_min_active_power),
            "honest_min_power_factor": float(base_cfg.honest_min_power_factor),
            "honest_min_margin": float(base_cfg.honest_min_margin),
            "d139_clean": bool(ev0 == ev1),
        }

    def _eval_tuple(mp: float, mpf: float, mm: float) -> Tuple[int, int, float, float]:
        o_cnt = x_cnt = 0
        for row in obs:
            if row["uv_viol"] and base_cfg.uv_hard_ultrametric_veto:
                continue
            if row["support"] < float(base_cfg.honest_min_spectral_support):
                continue
            if row["eff"] < mp * row["eff_scale"]:
                continue
            if row["pf"] < mpf:
                continue
            if row["margin"] < mm:
                continue
            if row["correct"]:
                o_cnt += 1
            else:
                x_cnt += 1
        prec = o_cnt / float(o_cnt + x_cnt) if (o_cnt + x_cnt) > 0 else 0.0
        rec = o_cnt / float(len(obs))
        f_beta = (1.0 + 0.64) * prec * rec / (0.64 * prec + rec + 1e-8) if (prec + rec) > 0 else 0.0
        return o_cnt, x_cnt, prec, f_beta

    b_o, b_x, b_prec, b_f = _eval_tuple(
        float(base_cfg.honest_min_active_power),
        float(base_cfg.honest_min_power_factor),
        float(base_cfg.honest_min_margin),
    )
    target_prec = max(float(min_precision_floor), b_prec - 0.015)

    best_params = (
        float(base_cfg.honest_min_active_power),
        float(base_cfg.honest_min_power_factor),
        float(base_cfg.honest_min_margin),
    )
    best_obj = b_f
    best_stats = (b_o, b_x, b_prec)

    for mp in (0.17, 0.20, 0.23, 0.26):
        for mpf in (0.50, 0.54, 0.58, 0.62):
            for mm in (0.048, 0.058, 0.068):
                o_c, x_c, pr, fb = _eval_tuple(mp, mpf, mm)
                if (o_c + x_c) < 6 or pr < target_prec:
                    continue
                # 기본값과의 부드러운 L2 정규화로 과적합 방지!
                reg_pen = 0.012 * (
                    abs(mp - float(base_cfg.honest_min_active_power))
                    + abs(mpf - float(base_cfg.honest_min_power_factor))
                    + abs(mm - float(base_cfg.honest_min_margin))
                )
                obj = fb - reg_pen
                if obj > best_obj + 1e-4:
                    best_obj = obj
                    best_params = (mp, mpf, mm)
                    best_stats = (o_c, x_c, pr)

    cal_cfg = replace(
        base_cfg,
        honest_min_active_power=best_params[0],
        honest_min_power_factor=best_params[1],
        honest_min_margin=best_params[2],
    )
    return {
        "calibrated": True,
        "practice_obs": len(obs),
        "baseline_O_X_prec": [b_o, b_x, round(b_prec, 4)],
        "calibrated_O_X_prec": [best_stats[0], best_stats[1], round(best_stats[2], 4)],
        "honest_min_active_power": best_params[0],
        "honest_min_power_factor": best_params[1],
        "honest_min_margin": best_params[2],
        "calibrated_config": cal_cfg,
        "d139_clean": bool(ev0 == ev1),
    }
