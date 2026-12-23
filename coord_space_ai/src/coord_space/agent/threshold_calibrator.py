r"""Step 8.5 / Step 9: 정밀도-재현율 자동 영점 보정기 (`ThresholdAutoCalibrator`, `0% Attention · 0-BP · D139`).

Step 8 실험 B에서 정직하게 드러난 교훈(사람이 감으로 Pass-2 마진을 `0.055 → 0.105`로 과도하게 조이면
오답 `-29`건과 함께 정답 `-17`건도 함께 절삭됨)을 해결하기 위해:
  1. **균형 영점 기본값 (`DecisionThresholds`)**:
     - `pass2_min_margin = 0.068` (`0.055`과 `0.105`의 균형점: 저신뢰 환각만 절제하고 진성 구제 보존!)
     - `elim_neg_min_margin = 0.145` (`0.12`와 `0.19`의 균형점)
     - `bogi_min_margin = 0.42` (`0.36`과 `0.48`의 균형점)
  2. **게임·연습 O/X 기반 자동 영점 보정 (`calibrate_from_history`)**:
     - `Mario11CurriculumArena`의 `1지선다 → 2지선다 → 5지선다` 단계 해금 게임이나 연습 O/X 기록에서
       각 전략의 `(margin, is_correct)` 분포를 수집해 **F-beta(`β=0.85`, 정밀도 약간 우대) 최대화 문턱**을
       완전 결정론적(역전파 0%)으로 산출·갱신한다! (미공개 봉인 시험은 절대 캘리브레이션에 사용하지 않음!)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Tuple


@dataclass
class DecisionThresholds:
    """Q9-Branch 및 Q9-Reflect-2x의 균형 정밀도-재현율 결정 문턱 집합."""

    pass2_min_score: float = 0.102
    pass2_min_margin: float = 0.060
    pass2_strict_hits_below_margin: float = 0.078
    elim_neg_min_max_sup: float = 0.26
    elim_neg_min_margin: float = 0.125
    bogi_min_top: float = 0.56
    bogi_min_margin: float = 0.38
    block_tier1_civic_on_mcq: bool = True
    tier1_civic_mcq_min_distinct_hits: int = 3

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class CalibrationObservation:
    """연습/게임 O/X 단계에서 관찰된 단일 판정 기록 (봉인 시험 기록 금지!)."""

    strategy: str
    score: float
    margin: float
    is_correct: bool
    n_choices: int = 5


class ThresholdAutoCalibrator:
    """연습·게임 `1→2→5` 선택지 해금 결과만으로 결정 문턱을 자동 영점 보정한다 (`0-BP`)."""

    # 과적합·극단치 방지를 위한 안전한 물리적 경계 범위
    _BOUNDS: Dict[str, Tuple[float, float]] = {
        "pass2_min_margin": (0.048, 0.092),
        "elim_neg_min_margin": (0.105, 0.175),
        "bogi_min_margin": (0.340, 0.460),
    }

    def __init__(self, thresholds: DecisionThresholds | None = None) -> None:
        self.thresholds: DecisionThresholds = thresholds or DecisionThresholds()
        self.observations: List[CalibrationObservation] = []
        self.calibration_runs: int = 0

    def record(
        self,
        *,
        strategy: str,
        score: float,
        margin: float,
        is_correct: bool,
        n_choices: int = 5,
    ) -> None:
        self.observations.append(
            CalibrationObservation(
                strategy=str(strategy),
                score=float(score),
                margin=float(margin),
                is_correct=bool(is_correct),
                n_choices=int(n_choices),
            )
        )

    def calibrate_from_history(self, beta: float = 1.10, min_samples: int = 6) -> Dict[str, Any]:
        """축적된 연습/게임 O/X 관찰에서 각 전략의 최적 마진 문턱을 F_beta 최대화로 자동 영점 조절한다."""
        updates: Dict[str, Dict[str, float]] = {}
        mapping = (
            ("Q9_REFLECT_PASS2_ANALOGICAL", "pass2_min_margin"),
            ("ELIMINATION_NEG", "elim_neg_min_margin"),
            ("BOGI_STATEMENT_VERIFIER", "bogi_min_margin"),
        )
        beta2 = float(beta) * float(beta)

        for strat_key, attr_name in mapping:
            rows = [o for o in self.observations if o.strategy == strat_key]
            if len(rows) < min_samples:
                continue
            lo, hi = self._BOUNDS[attr_name]
            old_val = float(getattr(self.thresholds, attr_name))
            total_pos = sum(1 for r in rows if r.is_correct)
            if total_pos == 0:
                # 모두 오답이면 경계 상한 쪽으로 보수적 이동
                new_val = round(min(hi, old_val + 0.012), 4)
                setattr(self.thresholds, attr_name, new_val)
                updates[attr_name] = {"old": old_val, "new": new_val, "samples": len(rows)}
                continue

            # 17단계 그리드 스윕으로 F_beta 극대화 마진 탐색
            best_t = old_val
            best_f = -1.0
            for step in range(17):
                cand_t = lo + (hi - lo) * (step / 16.0)
                tp = sum(1 for r in rows if r.margin >= cand_t and r.is_correct)
                fp = sum(1 for r in rows if r.margin >= cand_t and not r.is_correct)
                if tp == 0:
                    continue
                prec = tp / max(1, tp + fp)
                rec = tp / max(1, total_pos)
                f_b = (1.0 + beta2) * prec * rec / max(1e-9, beta2 * prec + rec)
                if f_b > best_f + 1e-6:
                    best_f = f_b
                    best_t = cand_t

            # 급격한 진동을 막기 위해 기존 영점과 50:50 EMA 블렌딩
            blended = round(max(lo, min(hi, 0.5 * old_val + 0.5 * best_t)), 4)
            setattr(self.thresholds, attr_name, blended)
            updates[attr_name] = {
                "old": old_val,
                "new": blended,
                "best_grid": round(best_t, 4),
                "f_beta": round(max(0.0, best_f), 4),
                "samples": len(rows),
            }

        self.calibration_runs += 1
        return {
            "calibration_run": self.calibration_runs,
            "total_observations": len(self.observations),
            "updates": updates,
            "thresholds": self.thresholds.to_dict(),
        }

    def summary(self) -> Dict[str, Any]:
        return {
            "calibration_runs": self.calibration_runs,
            "total_observations": len(self.observations),
            "thresholds": self.thresholds.to_dict(),
        }
