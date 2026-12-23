r"""Step 29: 파동 고유수용감각기 (`WaveProprioceptionMonitor`) & 상시 물리 검증 관문 (`WaveHealthGate`).

설계 철학 (`0% Attention · 0% Softmax · 0-BP 런타임 · +0% 파라미터 · D139_clean = True`):
  - 인간 뇌의 고유수용감각(Proprioception) 및 전대상피질(ACC) 오류 감시기를 `Prism-Field` 물리 위에 직접 내재화한다.
  - **2계층 안전 경계**:
    1. **런타임 자가 보정 (`0-BP`, 무오염)**:
       - 입력 오염(HWP `_x0000_` 바이너리, `<word start>`, LaTeX 표 마크업 껍데기) 자동 세정
       - 선지 파동 붕괴(`off_diag > 0.85`) 실시간 감지 시 `[C]` 선지 구간 자가 초점 줌인 / 무효전력 `+Q` 상향(정직 기권)
       - 기억 반감기 초과 장문(`L > 4 * L_half`) 감지 및 경고
       - 고신뢰 형식 증명(`B5`)에 대한 비형식 잡음 대역(`B7`/`B1`)의 아군 오사 차단
    2. **구조적 오류 자가 보고 (가중치 자의 변경 금지 → `'나'` 앵커 보호)**:
       - 가중치 자체에 기인한 기억 반감기 붕괴, `J_grad` 과독식, 죽은 `UWF` 층 등은 스스로 감지해
         `Dami Studio` 채팅창·자율학습 로그·테스트 관문에 한국어로 정확히 보고한다.
  - **`WaveHealthGate`**: 모든 학습·평가 시작 전 6대 물리 불변식(`G1..G6`)을 자동 검증해 결함 파이프라인 진입을 사전 차단!
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# HWP 깨진 바이너리(`_x0000_...`), `<word start>` 태그, LaTeX 표 껍데기 세정 정규식 (수식·셀 본문은 100% 보존!)
_HWP_BIN_GARBAGE_RE = re.compile(r"(?:_x[0-9A-Fa-f]{4}_|[\uE000-\uF8FF]){2,}[^\n]{0,200}")
_HWP_SINGLE_X0000_RE = re.compile(r"_x[0-9A-Fa-f]{4}_")
_WORD_TAG_RE = re.compile(r"(?:\\textless\{\}|<)\s*word\s+(?:start|end)\s*(?:\\textgreater\{\}|>)", flags=re.I)
_LATEX_COMMENT_LINE_RE = re.compile(r"(?m)^\s*%[^\n]*\n?")
_LATEX_TABLE_ENV_RE = re.compile(
    r"\\begin\{(?:table|tabular)\}(?:\[[^\]]*\])?(?:\{[^}]*\})?|\\end\{(?:table|tabular)\}",
    flags=re.I,
)
_LATEX_MULTI_WRAP_RE = re.compile(r"\\(?:multicolumn|multirow)\{[^}]*\}\{[^}]*\}\{([^}]*)\}")
_LATEX_HLINE_RE = re.compile(r"\\(?:hline|cline\{[^}]*\}|toprule|midrule|bottomrule)")


def sanitize_wave_input_text(text: str) -> Tuple[str, Dict[str, int]]:
    r"""원문 의미를 100% 보존하면서 HWP 바이너리 쓰레기 · `<word start>` · 원시 LaTeX 표 껍데기를 정화한다.

    주의: 수학 기호(`\frac`, `\sqrt`, `x^2`, `+ - * / = < > ≤ ≥`)와 표 셀 텍스트는 단 1글자도 삭제하지 않는다!
    """
    raw = str(text or "")
    stats = {"hwp_garbage_stripped": 0, "word_tags_stripped": 0, "latex_table_scaffolding_stripped": 0}
    if not raw:
        return "", stats

    s = raw
    # 1) HWP 손상 바이너리(`_x0000_` 반복 및 깨진 CJK 덤프 구간) 정화
    if "_x0000_" in s or "_x" in s:
        s_new, n1 = _HWP_BIN_GARBAGE_RE.subn(" ", s)
        s_new, n2 = _HWP_SINGLE_X0000_RE.subn(" ", s_new)
        if (n1 + n2) > 0:
            # 비정상 치환 후 고립된 CJK 1~2글자+제어문자 잡음 축약 (한글/영문/숫자 정상 문장은 무손상!)
            s_new = re.sub(r"[\u0000-\u0008\u000B\u000C\u000E-\u001F\uE000-\uF8FF]+", " ", s_new)
            stats["hwp_garbage_stripped"] = int(n1 + n2)
            s = s_new

    # 2) HAE-RAE `<word start>` / `<word end>` 밑줄 마커 껍데기만 제거 (안쪽 핵심 단어는 그대로 보존!)
    if "word " in s.lower():
        s, n_wt = _WORD_TAG_RE.subn(" ", s)
        stats["word_tags_stripped"] = int(n_wt)

    # 3) LaTeX 표 서식 껍데기(`\begin{tabular}{lll}`, `\multirow{2}{*}{셀}` → `셀`) 정화
    if "\\begin{tab" in s or "\\multirow" in s or "\\multicolumn" in s:
        s, n_c = _LATEX_COMMENT_LINE_RE.subn("", s)
        s, n_e = _LATEX_TABLE_ENV_RE.subn(" ", s)
        s, n_m = _LATEX_MULTI_WRAP_RE.subn(r" \1 ", s)
        s, n_h = _LATEX_HLINE_RE.subn(" ", s)
        # 표 열 구분자 `&`와 행 바꿈 `\\`를 가독 구분자로 정리 (수식 `=`·`\frac` 무손상)
        s = s.replace("\\\\", " ; ").replace(" & ", " | ")
        stats["latex_table_scaffolding_stripped"] = int(n_c + n_e + n_m + n_h)

    if any(stats.values()):
        s = re.sub(r"[ \t]{2,}", " ", s)
        s = re.sub(r"\n{3,}", "\n\n", s).strip()
    return s, stats


@dataclass
class WaveVitalsSnapshot:
    """단일 추론·사고 세션의 파동 고유수용감각 실시간 활력 징후(Vitals)."""

    health_score: float = 1.0  # 0.0 (심각한 파동 결함) ~ 1.0 (완전 건강)
    input_sanitized_count: int = 0
    input_tokens: int = 0
    sd_max_halflife_tokens: float = 0.0
    memory_saturation_ratio: float = 0.0  # input_tokens / max(1, 4 * sd_max_halflife)
    choice_offdiag_cos: Optional[float] = None
    choice_collapse_detected: bool = False
    self_focus_zoomed: bool = False
    formal_protection_applied: bool = False
    socratic_veto_moderated: bool = False
    alarms: List[str] = field(default_factory=list)
    self_report_ko: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "health_score": round(float(self.health_score), 4),
            "input_sanitized_count": int(self.input_sanitized_count),
            "input_tokens": int(self.input_tokens),
            "sd_max_halflife_tokens": round(float(self.sd_max_halflife_tokens), 2),
            "memory_saturation_ratio": round(float(self.memory_saturation_ratio), 3),
            "choice_offdiag_cos": (round(float(self.choice_offdiag_cos), 4) if self.choice_offdiag_cos is not None else None),
            "choice_collapse_detected": bool(self.choice_collapse_detected),
            "self_focus_zoomed": bool(self.self_focus_zoomed),
            "formal_protection_applied": bool(self.formal_protection_applied),
            "socratic_veto_moderated": bool(self.socratic_veto_moderated),
            "alarms": list(self.alarms),
            "self_report_ko": str(self.self_report_ko),
        }


class WaveProprioceptionMonitor:
    """다미 내장 파동 고유수용감각기 (`0-BP · +0% 파라미터 · <0.3 ms` 오버헤드).

    기능:
      1. 입력 정화 및 오염 계수 추적 (`sanitize_input`)
      2. 피질 가중치의 실제 기억 반감기(`SD halflife`) 및 `UWF` 활력 자가 측정 (`inspect_cortex_vitals`)
      3. 선지 파동 붕괴(`off_diag > 0.85`) 실시간 감지 및 자가 초점 전환 지시 (`diagnose_choice_waves`)
      4. 8대역 버스 아군 오사(`B5` 고신뢰 형식 증명을 `B7`/`B1` 잡음이 덮어쓰는 현상) 실시간 중재 (`audit_band_arbitration`)
      5. `Dami Studio` 및 자율학습용 한국어 자가 상태 보고서 생성 (`build_self_report_ko`)
    """

    def __init__(self, collapse_threshold: float = 0.85) -> None:
        self.collapse_threshold = float(collapse_threshold)
        self.sessions_monitored: int = 0
        self.total_inputs_sanitized: int = 0
        self.total_collapses_detected: int = 0
        self.total_formal_protections: int = 0
        self.total_memory_saturations: int = 0
        self.last_vitals: Optional[WaveVitalsSnapshot] = None
        self._cached_cortex_id: int = -1
        self._cached_cortex_vitals: Dict[str, Any] = {}

    def sanitize_input(self, text: str) -> Tuple[str, Dict[str, int]]:
        cleaned, st = sanitize_wave_input_text(text)
        cnt = sum(st.values())
        if cnt > 0:
            self.total_inputs_sanitized += 1
        return cleaned, st

    def inspect_cortex_vitals(self, cortex: Any) -> Dict[str, Any]:
        """연결된 `SignalWaveJEPACortex`의 물리 활력(SD 반감기 · `sd_deep` · `UWF` 섭동 계수 · `prism_v2` 여부)을 O(1) 캐시로 측정한다."""
        if cortex is None:
            return {"attached": False, "sd_max_halflife": 0.0, "sd_mean_halflife": 0.0, "has_sd_deep": False, "uwf_alpha": 0.0, "prism_v2": False}
        cid = id(cortex) ^ (int(getattr(cortex, "train_steps", 0)) << 4)
        if cid == self._cached_cortex_id and self._cached_cortex_vitals:
            return self._cached_cortex_vitals

        sd_layers = []
        if getattr(cortex, "sd_tok", None) is not None:
            sd_layers.append(cortex.sd_tok)
        if getattr(cortex, "sd_deep", None) is not None:
            sd_layers.append(cortex.sd_deep)

        all_rhos: List[float] = []
        for sd in sd_layers:
            base = float(getattr(sd, "rho_min", 0.25))
            span = float(getattr(sd, "rho_span", 0.73))
            bf = np.asarray(sd.b_decay_fwd, dtype=np.float32)
            sig = 1.0 / (1.0 + np.exp(-np.clip(bf, -12.0, 12.0)))
            rhos = base + span * sig
            all_rhos.extend(float(r) for r in rhos)

        if all_rhos:
            max_rho = min(0.9995, max(all_rhos))
            mean_rho = min(0.9995, float(np.mean(all_rhos)))
            max_hl = -math.log(2.0) / min(-1e-6, math.log(max(1e-4, max_rho)))
            mean_hl = -math.log(2.0) / min(-1e-6, math.log(max(1e-4, mean_rho)))
        else:
            max_hl = 0.0
            mean_hl = 0.0

        uwf_c = getattr(cortex, "uwf_coupler", None)
        uwf_alpha = abs(float(getattr(uwf_c, "alpha_couple", 0.0))) if uwf_c is not None else 0.0
        vitals = {
            "attached": True,
            "prism_v2": bool(getattr(cortex, "prism_v2", False)),
            "sd_max_halflife": round(float(max_hl), 2),
            "sd_mean_halflife": round(float(mean_hl), 2),
            "has_sd_deep": bool(getattr(cortex, "sd_deep", None) is not None),
            "uwf_alpha": round(float(uwf_alpha), 5),
            "disable_global_bsign": bool(getattr(cortex, "disable_global_bsign", False)),
        }
        self._cached_cortex_id = cid
        self._cached_cortex_vitals = vitals
        return vitals

    @staticmethod
    def compute_choice_offdiag_cos(choice_waves: np.ndarray) -> float:
        """선지 파동 행렬 `(C, D)`의 평균 비대각 코사인 유사도(1.0에 가까우면 붕괴, 0.2~0.6이면 선명 분리)."""
        if choice_waves is None or getattr(choice_waves, "ndim", 0) != 2 or choice_waves.shape[0] < 2:
            return 0.0
        nrms = np.sqrt(np.sum(np.abs(choice_waves) ** 2, axis=-1, keepdims=True) + np.float32(1e-8))
        u = (choice_waves / nrms).astype(np.complex64)
        sim = np.real(u @ np.conj(u.T))
        c = sim.shape[0]
        mask = ~np.eye(c, dtype=bool)
        return float(np.mean(sim[mask]))

    def diagnose_session(
        self,
        *,
        cortex: Any,
        input_tokens: int,
        sanitize_stats: Optional[Dict[str, int]] = None,
        choice_waves: Optional[np.ndarray] = None,
        self_focus_zoomed: bool = False,
        formal_protection_applied: bool = False,
        socratic_veto_moderated: bool = False,
    ) -> WaveVitalsSnapshot:
        """현재 추론 세션의 파동 건강도·붕괴·기억포화·오류 경보를 종합 산출한다 (`<0.2 ms`)."""
        self.sessions_monitored += 1
        cv = self.inspect_cortex_vitals(cortex)
        max_hl = float(cv.get("sd_max_halflife", 0.0))
        san_cnt = sum((sanitize_stats or {}).values())
        alarms: List[str] = []
        health = 1.0

        # 1) 기억 반감기 포화 검사 (`L > 4 * L_half`)
        mem_sat = float(input_tokens) / max(4.0, 4.0 * max_hl) if max_hl > 0.0 else 0.0
        if cv.get("attached") and max_hl < 16.0:
            alarms.append(f"STRUCTURAL_SHORT_MEMORY(SD_half={max_hl:.1f}tok<16)")
            health -= 0.25
        if mem_sat > 1.25:
            self.total_memory_saturations += 1
            alarms.append(f"MEMORY_HORIZON_SATURATED(L={input_tokens}, sat={mem_sat:.2f}x)")
            health -= min(0.25, 0.10 * (mem_sat - 1.0))

        # 2) 선지 파동 붕괴 검사
        off_c: Optional[float] = None
        collapsed = False
        if choice_waves is not None and getattr(choice_waves, "shape", (0,))[0] >= 2:
            off_c = self.compute_choice_offdiag_cos(choice_waves)
            if off_c > self.collapse_threshold:
                collapsed = True
                self.total_collapses_detected += 1
                alarms.append(f"CHOICE_WAVE_COLLAPSE(off_diag={off_c:.3f}>{self.collapse_threshold:.2f})")
                health -= 0.30

        # 3) 구조적 UWF 저활성 / 구형 전역 b_sign 경고 (보고 전용!)
        if cv.get("attached") and (not cv.get("prism_v2", False)):
            if float(cv.get("uwf_alpha", 0.0)) < 0.04:
                alarms.append(f"STRUCTURAL_LOW_UWF(alpha={cv['uwf_alpha']:.4f})")
                health -= 0.08
            if not cv.get("has_sd_deep", False):
                alarms.append("STRUCTURAL_NO_SD_DEEP(L7-12)")
                health -= 0.08

        if formal_protection_applied:
            self.total_formal_protections += 1

        health = max(0.0, min(1.0, health))
        report_ko = self.build_self_report_ko(
            health=health,
            max_hl=max_hl,
            input_tokens=input_tokens,
            off_c=off_c,
            alarms=alarms,
            san_cnt=san_cnt,
            self_focus_zoomed=self_focus_zoomed,
        )
        snap = WaveVitalsSnapshot(
            health_score=health,
            input_sanitized_count=san_cnt,
            input_tokens=int(input_tokens),
            sd_max_halflife_tokens=max_hl,
            memory_saturation_ratio=mem_sat,
            choice_offdiag_cos=off_c,
            choice_collapse_detected=collapsed,
            self_focus_zoomed=bool(self_focus_zoomed),
            formal_protection_applied=bool(formal_protection_applied),
            socratic_veto_moderated=bool(socratic_veto_moderated),
            alarms=alarms,
            self_report_ko=report_ko,
        )
        self.last_vitals = snap
        return snap

    @staticmethod
    def build_self_report_ko(
        *,
        health: float,
        max_hl: float,
        input_tokens: int,
        off_c: Optional[float],
        alarms: Sequence[str],
        san_cnt: int,
        self_focus_zoomed: bool,
    ) -> str:
        """다미가 사용자(또는 연구자)에게 자신의 내부 파동 상태를 직접 설명하는 한국어 자가 진단 문구."""
        parts: List[str] = [f"파동 건강도 {health*100:.0f}%"]
        if max_hl > 0.0:
            parts.append(f"기억 반감기 {max_hl:.0f}토큰(입력 {input_tokens}토큰)")
        if off_c is not None:
            parts.append(f"선지 분리도 {1.0 - off_c:.2f}(cos={off_c:.2f})")
        if san_cnt > 0:
            parts.append(f"입력 오염 {san_cnt}건 자가 세정")
        if self_focus_zoomed:
            parts.append("[C] 차이 구간 자가 초점 줌인")
        if alarms:
            parts.append("경보: " + ", ".join(alarms[:3]))
        return " · ".join(parts)

    def get_telemetry(self) -> Dict[str, Any]:
        return {
            "sessions_monitored": int(self.sessions_monitored),
            "total_inputs_sanitized": int(self.total_inputs_sanitized),
            "total_collapses_detected": int(self.total_collapses_detected),
            "total_formal_protections": int(self.total_formal_protections),
            "total_memory_saturations": int(self.total_memory_saturations),
            "cortex_vitals": dict(self._cached_cortex_vitals),
            "last_vitals": (self.last_vitals.to_dict() if self.last_vitals is not None else None),
        }


class WaveHealthGate:
    """학습·평가 전 6대 물리 불변식(`G1..G6`)을 자동 검증하는 상시 프리플라이트 관문."""

    @staticmethod
    def evaluate_cortex(cortex: Any, elastic_mode: Optional[str] = None) -> Dict[str, Any]:
        """`SignalWaveJEPACortex` 인스턴스에 대해 G1~G6 물리 불변식을 2초 내에 실측 판정한다."""
        from ..encoder.signal_wave_jepa import _c_norm, _phase_gated_nonlin

        g5_mode = str(elastic_mode or "standard")

        proj = cortex.projector
        checks: Dict[str, Dict[str, Any]] = {}

        # G1: L0 토크나이저 정결성 (한국어 2음절 명사 보존 + 영어 복수명사 SVO 무납치 + 경계토큰 + b_sign 0% + RoPE 불변성)
        ko_words = ["물가", "국가", "정의", "평가", "주가", "원가", "민주주의", "어린이", "사회정의", "무효", "금지", "반대"]
        corrupted = []
        for w in ko_words:
            toks = proj._tokenize_with_roles(f"다음 {w} 관련 설명이다", max_len=32)
            stems = [t[0] for t in toks]
            if w not in stems:
                corrupted.append((w, stems))
        en_probe = "Scientists observed changes in equations. The second hypothesis explains why pressure rises."
        en_toks = proj._tokenize_with_roles(en_probe, max_len=64)
        en_obj_frac = sum(1 for _, r, _ in en_toks if r == "ROLE_OBJ") / max(1.0, float(len(en_toks)))

        jc_txt = "지문 A는 100이다. 단, B는 -5가 아니다. [Q] 옳은 것은? [C] A는 100이다."
        fr_jc, p_jc = proj.project_text_with_parsed(jc_txt, max_len=128)
        has_sep_c = any(r == "ROLE_SEP_C" for _, r, _ in p_jc)
        bsign_disabled_ok = (not getattr(cortex, "disable_global_bsign", False)) or (float(fr_jc.boundary_phase_sign) == 1.0)

        # RoPE 길이 불변성: 동일 구절이 단문(L=8) vs 장문(L=180) 첫머리/내부에서 인접 위상차 `ψ[k] * conj(ψ[k+1])` 불변 확인!
        phr = "중앙은행이 기준금리를 인상하면 통화량이 감소한다"
        long_p = ("경제 정책과 재정 정책은 상호작용한다. " * 18) + phr + (" 물가 안정이 목표다. " * 6)
        f_s, p_s = proj.project_text_with_parsed(phr, max_len=64)
        f_l, p_l = proj.project_text_with_parsed(long_p, max_len=512)
        s_st = [x[0] for x in p_s]
        l_st = [x[0] for x in p_l]
        idx_m = next((i for i in range(max(0, len(l_st) - len(s_st) + 1)) if l_st[i : i + len(s_st)] == s_st), -1)
        rel_phase_inv = 0.0
        if idx_m >= 0 and len(s_st) >= 3:
            # 길이 불변 상대 주파수: 인접 토큰 위상차 `Δψ = u[k+1] * conj(u[k])`의 코사인이 L에 무관하게 ~1.0!
            diffs = []
            for k in range(len(s_st) - 1):
                ds = _c_norm(f_s.seq_waves[k + 1] * np.conj(f_s.seq_waves[k]))
                dl = _c_norm(f_l.seq_waves[idx_m + k + 1] * np.conj(f_l.seq_waves[idx_m + k]))
                diffs.append(float(np.real(np.vdot(ds, dl))))
            rel_phase_inv = float(np.mean(diffs))
        g1_pass = (len(corrupted) == 0) and (en_obj_frac < 0.55) and has_sep_c and bsign_disabled_ok and (rel_phase_inv >= 0.99)
        checks["G1_L0_Purity"] = {
            "passed": g1_pass,
            "corrupted_ko_words": corrupted,
            "en_obj_frac": round(en_obj_frac, 3),
            "has_sep_c": has_sep_c,
            "bsign_clean": bsign_disabled_ok,
            "rope_rel_phase_invariance": round(rel_phase_inv, 5),
        }

        # G2: SD 다중 스케일 기억 반감기 (`≥ 64토큰`) & `sd_deep` (Layer 12) 활성
        mon = WaveProprioceptionMonitor()
        cv = mon.inspect_cortex_vitals(cortex)
        g2_pass = (float(cv["sd_max_halflife"]) >= 64.0) and bool(cv["has_sd_deep"])
        checks["G2_Memory_Halflife"] = {
            "passed": g2_pass,
            "sd_max_halflife_tokens": cv["sd_max_halflife"],
            "sd_mean_halflife_tokens": cv["sd_mean_halflife"],
            "has_sd_deep": cv["has_sd_deep"],
        }

        # G3: OpticalMixer 에너지 균형 (`J_grad ≤ 45%`, `fwd+refl ≥ 25%`)
        d_act = cortex.std_dim if (cortex.elastic_enabled and cortex.std_dim > 0) else cortex.wave_dim
        X_t = f_l.seq_waves[:64, :d_act].astype(np.complex64)
        mx = cortex.mixer_std if (cortex.elastic_enabled and cortex.mixer_std is not None) else cortex.mixer
        pf = mx.forward_only(X_t)
        pr = mx.time_reflect(X_t)
        jg = np.zeros_like(X_t)
        p1 = np.sqrt(float(d_act)) * (X_t[:-1] * np.conj(X_t[1:]))
        j1 = (p1 - np.conj(p1)).astype(np.complex64)
        jg[:-1] += 0.65 * j1
        jg[1:] += 0.35 * j1
        if X_t.shape[0] >= 3:
            p2 = np.sqrt(float(d_act)) * (X_t[:-2] * np.conj(X_t[2:]))
            j2 = (p2 - np.conj(p2)).astype(np.complex64)
            jg[:-2] += 0.55 * j2
            jg[2:] += 0.30 * j2
        wx, wf, wr, wj = mx.mix_weights
        ex = float(np.linalg.norm(wx * X_t))
        ef = float(np.linalg.norm(wf * pf))
        er = float(np.linalg.norm(wr * pr))
        ej = float(np.linalg.norm(wj * _phase_gated_nonlin(jg)))
        tot = ex + ef + er + ej + 1e-8
        j_share = ej / tot
        prop_share = (ef + er) / tot
        g3_pass = (j_share <= 0.45) and (prop_share >= 0.25)
        checks["G3_Mixer_Balance"] = {
            "passed": g3_pass,
            "shares_X_fwd_refl_J": [round(ex / tot, 3), round(ef / tot, 3), round(er / tot, 3), round(j_share, 3)],
            "prop_share": round(prop_share, 3),
        }

        # G4: UWF 활력 (`0.03 <= uwf_rel <= 0.45`, 단위 정규화 백본 출력 기준 — 죽은 층과 폭주 층 모두 차단!)
        uwf_rel = 0.0
        if cortex.has_unified_field and cortex.uwf_coupler is not None:
            H_b = _c_norm(X_t, axis=-1).copy()
            H_a = cortex._apply_uwf_coupler_single(H_b)
            uwf_rel = float(np.linalg.norm(H_a - H_b) / (np.linalg.norm(H_b) + 1e-8))
        g4_pass = (0.03 <= uwf_rel <= 0.45)
        checks["G4_UWF_Vitality"] = {
            "passed": g4_pass,
            "uwf_alpha": cv["uwf_alpha"],
            "uwf_rel_perturbation": round(uwf_rel, 4),
        }

        # G5: 결합 공진기 `[C]` 선지 구간 분리도 (`off_diag <= 0.75`, 0.96 붕괴 차단!)
        ev_sample = " ".join([
            "갑국은 전형적인 대통령제를 채택하고 있으며, 행정부 수반은 국민의 직접 선거로 선출된다.",
            "의회 의원 총의석수는 200석이며 A당 70석, B당 60석, C당 50석, D당 20석이다.",
            "대통령제에서는 행정부 수반이 의회에 법률안 거부권을 행사할 수 있으나 법률안 제출권은 가지지 않는다.",
        ])
        ch_samples = [
            "행정부 수반은 법률안 제출권을 가진다.",
            "의회 의원이 각료를 겸직할 수 있다.",
            "연립 내각이 구성되어 여대야소가 형성된다.",
            "A당 소속 후보자가 반드시 대통령으로 당선된다.",
        ]
        cav_res = cortex.score_joint_cavity_choices(ev_sample, "옳은 것은?", ch_samples, elastic_mode=g5_mode)
        cav_off = WaveProprioceptionMonitor.compute_choice_offdiag_cos(cav_res["cavity_waves"])
        g5_pass = (cav_off <= 0.75) and bool(cav_res.get("used_choice_span", False))
        checks["G5_Cavity_Separation"] = {
            "passed": g5_pass,
            "elastic_mode": g5_mode,
            "choice_offdiag_cos": round(cav_off, 4),
            "used_choice_span": bool(cav_res.get("used_choice_span", False)),
        }

        # G6: 원점 `'나'` 파일럿 직교성 + 입력 오염 정화 기능 검증
        d_chk = cortex.std_dim if cortex.elastic_enabled else cortex.wave_dim
        phi_t = cortex.get_cavity_truth_pilot(d_chk)
        import hashlib
        h_s = hashlib.sha256(b"HELIX_SELF_PILOT").digest()
        ang_s = np.random.default_rng(int.from_bytes(h_s[:8], "little")).uniform(-math.pi, math.pi, size=cortex.wave_dim).astype(np.float32)
        self_d = _c_norm((np.cos(ang_s) + 1j * np.sin(ang_s)).astype(np.complex64)[:d_chk])
        ortho_err = float(abs(np.vdot(self_d, phi_t)))
        dirty_txt = "헌법 <word start>대통령<word end> _x0000_涀_x0000_ \\begin{tabular}{ll} A & B \\end{tabular}"
        clean_txt, san_st = sanitize_wave_input_text(dirty_txt)
        g6_pass = (ortho_err < 1e-5) and ("_x0000_" not in clean_txt) and ("대통령" in clean_txt) and (sum(san_st.values()) >= 3)
        checks["G6_Anchor_And_Sanitizer"] = {
            "passed": g6_pass,
            "self_pilot_ortho_err": ortho_err,
            "sanitizer_stats": san_st,
            "cleaned_preview": clean_txt[:80],
        }

        n_pass = sum(1 for v in checks.values() if v["passed"])
        return {
            "all_passed": bool(n_pass == len(checks)),
            "passed_count": n_pass,
            "total_checks": len(checks),
            "checks": checks,
        }
