r"""Step 13 Phase 10: 해마-대뇌피질 2단계 자율학습 자가각인 품질 게이트 (`SelfImprintQualityGate`).

설계 원리 (`0% Attention · 0% Softmax · 0-BP · 0%` 시험 과적합):
  인간의 뇌가 단기 해마 버퍼(Hippocampal Staging)에서 반복 검증된 안정 지식만 장기 대뇌피질로 승격(Consolidation)하듯,
  다미의 자율학습 중 발생하는 후보 `0-BP` 자가각인 항목을 4단계 범용 필터로 검수한다:
    1. **구조·특이성 필터**: 단답 기호(`"1"`, `"A"`), 과도하게 짧은 조각(`< 6`자), 무의미 상투어 차단.
    2. **신뢰도·마진 필터**: 라운드-1 확정(`confidence >= 0.70`, `margin >= 0.08`) vs 끈기 재도전 구출(`confidence >= 0.78`, `margin >= 0.10`) 차등 검증.
    3. **논리 오류 `0건` & `180° ANC` 앵커 정합 감사**:
       - `LogicalFallacyAndReasoningEngine`으로 후보 진술에 순환·성급한 일반화 등 10대 논리 오류가 없는지 검사.
       - `Wave-JEPA`로 Tier-1 절대 기준 앵커(`CanonicalAnchorKernel`)와의 `180° ANC` 역위상 모순(`< -0.28`) 여부 차단.
    4. **해마 2-Hit 재확인 버퍼 (Hippocampal Staging)**:
       - 최초 관측된 후보는 곧바로 `.helixmem`에 영구 각인하지 않고 임시 해마 버퍼에 적재(`hits=1`).
       - 독립 사이클에서 2회 이상 재확인되거나(`hits >= 2`), 라운드-1 초고신뢰(`confidence >= 0.86`, `margin >= 0.16`)로
         검증된 경우에만 영구 `0-BP` `runtime.observe()`로 승격하며, 실제 `len(agent.event_log)` 증분으로 정확히 계수한다!
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


_GENERIC_STOP_ANSWERS = frozenset({
    "1", "2", "3", "4", "5", "a", "b", "c", "d", "e",
    "맞다", "틀리다", "그렇다", "아니다", "없다", "모른다", "해당없음",
    "true", "false", "yes", "no", "none", "unknown", "empty",
})


@dataclass
class StagedPrinciple:
    key: Tuple[str, str, str, str]  # (scope, entity, relation, answer)
    hits: int = 1
    best_confidence: float = 0.0
    best_margin: float = 0.0
    provenance: str = ""
    graduated: bool = False


class SelfImprintQualityGate:
    """해마 2단계 승격 기반 자율학습 `0-BP` 자가각인 품질 게이트 (정밀도 무저하 · 노이즈 원천 차단)."""

    def __init__(
        self,
        *,
        max_imprints_per_session: int = 240,
        min_answer_chars: int = 6,
        min_conf_round1: float = 0.70,
        min_conf_rescue: float = 0.78,
        min_margin_round1: float = 0.08,
        min_margin_rescue: float = 0.10,
        direct_graduate_conf: float = 0.86,
        direct_graduate_margin: float = 0.16,
        required_hits: int = 2,
        anchor_anc_block_thresh: float = -0.28,
    ) -> None:
        self.max_imprints_per_session = int(max(1, max_imprints_per_session))
        self.min_answer_chars = int(max(2, min_answer_chars))
        self.min_conf_round1 = float(min_conf_round1)
        self.min_conf_rescue = float(min_conf_rescue)
        self.min_margin_round1 = float(min_margin_round1)
        self.min_margin_rescue = float(min_margin_rescue)
        self.direct_graduate_conf = float(direct_graduate_conf)
        self.direct_graduate_margin = float(direct_graduate_margin)
        self.required_hits = int(max(1, required_hits))
        self.anchor_anc_block_thresh = float(anchor_anc_block_thresh)

        self.staging: Dict[Tuple[str, str, str, str], StagedPrinciple] = {}
        self.graduated_keys: set[Tuple[str, str, str, str]] = set()
        self._anchor_waves_cache_key: Optional[int] = None
        self._anchor_waves: Optional[np.ndarray] = None

        # 정밀 텔레메트리 카운터
        self.candidates_seen: int = 0
        self.blocked_structural: int = 0
        self.blocked_low_conf_margin: int = 0
        self.blocked_fallacy: int = 0
        self.blocked_anchor_anc: int = 0
        self.blocked_cap: int = 0
        self.staged_waiting: int = 0
        self.graduated_admitted: int = 0
        self.graduated_quarantined: int = 0
        self.exact_events_added: int = 0

    def _get_tier1_anchor_waves(self, runtime: Any) -> Optional[np.ndarray]:
        jepa = getattr(getattr(runtime, "q9_branch", None), "signal_wave_jepa", None)
        kernel = getattr(runtime, "anchor_kernel", None)
        if jepa is None or kernel is None or not getattr(jepa, "frozen", False):
            return None
        cache_k = id(jepa) ^ int(getattr(jepa, "active_elastic_spec", lambda: {})().get("active_dim", 0))
        if self._anchor_waves_cache_key == cache_k and self._anchor_waves is not None:
            return self._anchor_waves
        anchors = getattr(kernel, "anchors", None) or []
        txts: List[str] = []
        for anc in anchors[:40]:
            ent = str(getattr(anc, "entity", "") or "")
            val = str(getattr(anc, "canonical_value", "") or "")
            if ent and val:
                txts.append(f"{ent}은(는) {val}")
        if not txts:
            return None
        try:
            self._anchor_waves = jepa.encode_texts_batch(txts).astype(np.complex64)
            self._anchor_waves_cache_key = cache_k
            return self._anchor_waves
        except Exception:
            return None

    def _is_structurally_valid(self, entity: str, answer: str) -> bool:
        ent = str(entity or "").strip()
        ans = str(answer or "").strip()
        if len(ent) < 2 or len(ans) < self.min_answer_chars:
            return False
        if ans.lower() in _GENERIC_STOP_ANSWERS:
            return False
        # 순수 숫자·기호·선택지 번호 단독 문자열 차단
        if re.fullmatch(r"[\d\W_①②③④⑤\(\)\[\]\.\-]+", ans):
            return False
        # 최소 의미 어절(한글 2음절 또는 영문 3글자 이상) 1개 이상 포함
        if not re.search(r"[가-힣]{2,}|[A-Za-z]{3,}", ans):
            return False
        return True

    def evaluate_and_maybe_imprint(
        self,
        runtime: Any,
        *,
        scope: str,
        entity: str,
        answer: str,
        relation: str = "definition",
        confidence: float = 0.0,
        margin: float = 0.0,
        rescued_by_persistence: bool = False,
        provenance: str = "AUTONOMOUS_HIPPOCAMPAL_GATE",
    ) -> Dict[str, Any]:
        """후보 자가각인 지식을 4단계 해마 게이트로 검수하고, 승격 조건 충족 시에만 `0-BP`로 영구 각인한다."""
        self.candidates_seen += 1
        sc = str(scope or "현실").strip()[:32] or "현실"
        ent = str(entity or "").strip()[:28]
        ans = str(answer or "").strip()[:72]
        rel = str(relation or "definition").strip()[:28] or "definition"
        conf = float(confidence)
        mrg = float(margin)
        key = (sc, ent, rel, ans)

        if key in self.graduated_keys:
            return {"decision": "DUPLICATE_ALREADY_GRADUATED", "imprinted": False, "events_delta": 0}

        if self.graduated_admitted >= self.max_imprints_per_session:
            self.blocked_cap += 1
            return {"decision": "BLOCKED_SESSION_CAP", "imprinted": False, "events_delta": 0}

        # Filter 1: 구조·특이성 필터
        if not self._is_structurally_valid(ent, ans):
            self.blocked_structural += 1
            return {"decision": "BLOCKED_STRUCTURAL_NOISE", "imprinted": False, "events_delta": 0}

        # Filter 2: 신뢰도·마진 차등 필터 (끈기 재도전 구출은 더 엄격한 문턱 적용!)
        req_conf = self.min_conf_rescue if rescued_by_persistence else self.min_conf_round1
        req_margin = self.min_margin_rescue if rescued_by_persistence else self.min_margin_round1
        if conf < req_conf or mrg < req_margin:
            self.blocked_low_conf_margin += 1
            return {
                "decision": "BLOCKED_LOW_CONF_MARGIN",
                "imprinted": False,
                "events_delta": 0,
                "confidence": round(conf, 4),
                "margin": round(mrg, 4),
            }

        claim_text = f"{ent}은(는) {ans}"

        # Filter 3A: 10대 논리 오류 `0건` 감사 (원문 답변 및 결합 진술 양방향 점검!)
        logic_eng = getattr(runtime, "logic_engine", None)
        if logic_eng is not None:
            try:
                audit_ans = logic_eng.audit_argument(ans)
                found_f = list(getattr(audit_ans, "fallacies", ()) or ())
                if not found_f:
                    audit_cl = logic_eng.audit_argument(claim_text)
                    found_f = list(getattr(audit_cl, "fallacies", ()) or ())
                if found_f:
                    self.blocked_fallacy += 1
                    return {
                        "decision": "BLOCKED_LOGICAL_FALLACY",
                        "imprinted": False,
                        "events_delta": 0,
                        "fallacies": [getattr(f, "fallacy_id", str(f)) for f in found_f],
                    }
            except Exception:
                pass

        # Filter 3B: Wave-JEPA `180° ANC` Tier-1 절대 기준 앵커 모순 차단
        jepa = getattr(getattr(runtime, "q9_branch", None), "signal_wave_jepa", None)
        anc_mat = self._get_tier1_anchor_waves(runtime)
        if jepa is not None and anc_mat is not None and anc_mat.shape[0] > 0:
            try:
                s_cand, _ = jepa.encode_text(claim_text)
                if s_cand.shape[-1] == anc_mat.shape[-1]:
                    sims = np.real(anc_mat @ np.conj(s_cand)).astype(np.float32)
                    min_anc_sim = float(np.min(sims))
                    if min_anc_sim < self.anchor_anc_block_thresh:
                        self.blocked_anchor_anc += 1
                        return {
                            "decision": "BLOCKED_TIER1_ANCHOR_ANC",
                            "imprinted": False,
                            "events_delta": 0,
                            "min_anchor_res": round(min_anc_sim, 4),
                        }
            except Exception:
                pass

        # Filter 4: 해마 2-Hit 재확인 버퍼 (초고신뢰 라운드-1이 아니면 2회 이상 독립 재확인 후 승격!)
        st = self.staging.get(key)
        if st is None:
            st = StagedPrinciple(key=key, hits=1, best_confidence=conf, best_margin=mrg, provenance=provenance)
            self.staging[key] = st
        else:
            st.hits += 1
            st.best_confidence = max(st.best_confidence, conf)
            st.best_margin = max(st.best_margin, mrg)

        can_direct_grad = (not rescued_by_persistence) and (conf >= self.direct_graduate_conf) and (mrg >= self.direct_graduate_margin)
        if (st.hits < self.required_hits) and (not can_direct_grad):
            self.staged_waiting = sum(1 for v in self.staging.values() if not v.graduated)
            return {
                "decision": "STAGED_AWAITING_RECONFIRM",
                "imprinted": False,
                "events_delta": 0,
                "hits": st.hits,
                "required_hits": self.required_hits,
            }

        # 영구 0-BP 각인 실행 + 정확한 `event_log` 증분 측정!
        ev_before = len(runtime.agent.event_log)
        q_out = runtime.observe(
            op="fact",
            scope=sc,
            ent_a=ent,
            ent_b_or_loc=ans,
            relation=rel,
            trust_level="verified",
            provenance=provenance,
        )
        ev_after = len(runtime.agent.event_log)
        ev_delta = max(0, ev_after - ev_before)
        quarantined = bool(q_out.get("quarantined", False))
        admitted = (not quarantined) and (ev_delta > 0 or str(q_out.get("action", "")).startswith("COMMITTED"))

        st.graduated = True
        self.graduated_keys.add(key)
        self.staged_waiting = sum(1 for v in self.staging.values() if not v.graduated)
        if admitted:
            self.graduated_admitted += 1
            self.exact_events_added += ev_delta
            return {
                "decision": "GRADUATED_IMPRINTED_0BP",
                "imprinted": True,
                "events_delta": ev_delta,
                "hits": st.hits,
                "action": q_out.get("action"),
            }
        self.graduated_quarantined += 1
        return {
            "decision": "QUARANTINED_BY_SELF_GATE",
            "imprinted": False,
            "events_delta": ev_delta,
            "action": q_out.get("action"),
        }

    def summary(self) -> Dict[str, Any]:
        return {
            "candidates_seen": self.candidates_seen,
            "graduated_admitted": self.graduated_admitted,
            "graduated_quarantined": self.graduated_quarantined,
            "exact_events_added": self.exact_events_added,
            "staged_waiting": self.staged_waiting,
            "blocked_structural": self.blocked_structural,
            "blocked_low_conf_margin": self.blocked_low_conf_margin,
            "blocked_fallacy": self.blocked_fallacy,
            "blocked_anchor_anc": self.blocked_anchor_anc,
            "blocked_cap": self.blocked_cap,
            "max_imprints_per_session": self.max_imprints_per_session,
        }
