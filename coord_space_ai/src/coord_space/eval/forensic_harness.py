"""다미 4판(헬릭스) 공통 포렌식 검증 하네스 (`forensic_harness.py`).

바이오넷 1~15청크와 Phase 5-C에서 적발된 5대 반복 함정을 영구 봉인하고,
모든 DNA 배치 대결(Step 2~4)이 동일한 과학적 잣대로 채점되도록 강제한다:
  1. `verify_structural_firewall`: 어텐션 0% + 방화벽 기울기 0.0 + 0-BP 규율 수학적 증명
  2. `snapshot_params` & `verify_parameter_movement`: 미호출/죽은 학습 코드(v5.3/v9.0/vNext) 적발
  3. `check_activity_and_weight_health`: NaN/폭주(10^264) · 99.8% 클립 레일 포화 · 침묵 클래스 붕괴 적발
  4. `run_permutation_null_control`: `shuffle(y)` 순열 음성 대조군(데이터 누수 · 침묵 편향 · 노이즈 착시 적발)
  5. `D169OccamRatchet`: 엄격(strict) vs 관대(lenient) 간결성 세금 비교 및 1단계 인간 승인 제안서 생성
  6. `measure_continual_forgetting`: Task A -> Task B 연속 학습 망각률(T2-D / T3-A 전용) 계측
"""

from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    HAS_TORCH = True
except ImportError:  # pragma: no cover - 로컬 경량 환경(PyTorch 미설치) 지원
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    HAS_TORCH = False

from ..dna_vault.schema import EvidenceRecord


def _require_torch(fn_name: str) -> None:
    if not HAS_TORCH:
        raise RuntimeError(f"'{fn_name}'은 PyTorch 환경(Colab/GPU 등)에서만 실행할 수 있습니다.")


@dataclass
class ForensicReport:
    """단일 모델/후보에 대한 포렌식 건강 진단 결과."""

    passed: bool
    checks: Dict[str, Any] = field(default_factory=dict)
    failures: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def verify_structural_firewall(
    model: Any,
    sample_batch: Dict[str, Any],
    expect_zero_attention: bool = True,
    expect_firewall: bool = False,
    expect_engine_zero_bp: bool = False,
    grad_tol: float = 1e-8,
) -> ForensicReport:
    """어텐션 0% · 모듈 간 방화벽 기울기 0.0 · RuleEngine 0-BP 규율을 런타임 역전파 1회로 증명."""
    _require_torch("verify_structural_firewall")
    checks: Dict[str, Any] = {}
    failures: List[str] = []

    if expect_zero_attention and hasattr(model, "has_attention_substrate"):
        has_attn = bool(model.has_attention_substrate())
        checks["zero_attention"] = not has_attn
        if has_attn:
            failures.append("어텐션 0% 원칙 위반: has_attention_substrate() == True")

    engine = getattr(model, "engine", None)
    if expect_engine_zero_bp:
        if engine is None:
            failures.append("expect_engine_zero_bp=True이나 model.engine이 None입니다.")
        else:
            eng_req = any(p.requires_grad for p in engine.parameters())
            checks["engine_zero_bp"] = not eng_req
            if eng_req:
                failures.append("0-BP 규율 위반: model.engine에 requires_grad=True 파라미터 존재")

    if expect_firewall:
        was_train = model.training
        model.train()
        model.zero_grad(set_to_none=True)
        out = model(sample_batch)
        logits = out["logits"]
        loss_final_only = F.cross_entropy(logits, sample_batch["labels"])
        if loss_final_only.requires_grad:
            loss_final_only.backward()

        eng_grad_norm = 0.0
        if engine is not None:
            for p in engine.parameters():
                if p.grad is not None:
                    eng_grad_norm += float(p.grad.abs().sum().item())

        adap_grad_norm = 0.0
        for attr in ("adapter", "ascii_adapter"):
            mod = getattr(model, attr, None)
            if mod is not None:
                for p in mod.parameters():
                    if p.grad is not None:
                        adap_grad_norm += float(p.grad.abs().sum().item())

        model.zero_grad(set_to_none=True)
        if not was_train:
            model.eval()

        checks["global_bp_to_engine_norm"] = eng_grad_norm
        checks["global_bp_to_adapter_norm"] = adap_grad_norm
        fw_ok = (eng_grad_norm < grad_tol) and (adap_grad_norm < grad_tol)
        checks["firewall_verified"] = fw_ok
        if not fw_ok:
            failures.append(
                f"방화벽 누수 적발: eng_grad={eng_grad_norm:.3e}, adap_grad={adap_grad_norm:.3e}"
            )

    return ForensicReport(passed=(len(failures) == 0), checks=checks, failures=failures)


def snapshot_params(params: Sequence[Any]) -> List[Any]:
    """학습 전 파라미터 스냅샷(CPU 경량 복사)을 생성한다."""
    _require_torch("snapshot_params")
    with torch.no_grad():
        return [p.detach().cpu().clone() for p in params]


def verify_parameter_movement(
    before_snapshot: Sequence[Any],
    params: Sequence[Any],
    min_l1_delta: float = 1e-7,
    group_name: str = "target_params",
) -> ForensicReport:
    """실제로 의도한 파라미터 그룹이 학습 중 0이 아닌 업데이트를 받았는지 증명 (죽은 학습 코드 적발)."""
    _require_torch("verify_parameter_movement")
    if len(before_snapshot) != len(params):
        return ForensicReport(
            passed=False,
            checks={"group": group_name},
            failures=["스냅샷과 현재 파라미터 개수가 불일치합니다."],
        )
    total_l1 = 0.0
    max_abs = 0.0
    moved_tensors = 0
    with torch.no_grad():
        for prev, cur in zip(before_snapshot, params):
            diff = (cur.detach().cpu() - prev).abs()
            d_sum = float(diff.sum().item())
            d_max = float(diff.max().item()) if diff.numel() > 0 else 0.0
            total_l1 += d_sum
            max_abs = max(max_abs, d_max)
            if d_sum > 0.0:
                moved_tensors += 1

    ok = total_l1 >= min_l1_delta
    failures = [] if ok else [
        f"죽은 학습 적발({group_name}): 업데이트 총변화량 L1={total_l1:.3e} < {min_l1_delta:.3e}"
    ]
    return ForensicReport(
        passed=ok,
        checks={
            "group": group_name,
            "total_l1_delta": round(total_l1, 8),
            "max_abs_delta": round(max_abs, 8),
            "moved_tensors": moved_tensors,
            "total_tensors": len(params),
        },
        failures=failures,
    )


def check_activity_and_weight_health(
    model: Any,
    logits: Any,
    num_classes: int,
    max_weight_abs: float = 1e4,
    clip_rail_bound: Optional[float] = None,
    max_rail_saturation_ratio: float = 0.90,
    max_single_class_ratio: float = 0.95,
    min_pred_entropy_ratio: float = 0.10,
) -> ForensicReport:
    """NaN/폭주 · 클립 레일 99.8% 포화 · 침묵 기본값 클래스 붕괴를 동시 검사한다."""
    _require_torch("check_activity_and_weight_health")
    checks: Dict[str, Any] = {}
    failures: List[str] = []

    with torch.no_grad():
        max_abs = 0.0
        has_non_finite = False
        total_elems = 0
        rail_pinned = 0
        for p in model.parameters():
            t = p.detach()
            if t.numel() == 0:
                continue
            if not bool(torch.isfinite(t).all().item()):
                has_non_finite = True
                continue
            a = t.abs()
            max_abs = max(max_abs, float(a.max().item()))
            total_elems += int(t.numel())
            if clip_rail_bound is not None and clip_rail_bound > 0.0:
                rail_pinned += int((a >= (0.98 * clip_rail_bound)).sum().item())

        checks["weights_finite"] = not has_non_finite
        checks["max_weight_abs"] = round(max_abs, 6)
        if has_non_finite:
            failures.append("가중치 NaN/Inf 수치 발산 적발")
        if max_abs > max_weight_abs:
            failures.append(f"가중치 폭주 적발: max(|W|)={max_abs:.2e} > {max_weight_abs:.2e}")

        if clip_rail_bound is not None and total_elems > 0:
            rail_ratio = rail_pinned / float(total_elems)
            checks["clip_rail_saturation_ratio"] = round(rail_ratio, 4)
            if rail_ratio > max_rail_saturation_ratio:
                failures.append(
                    f"클립 레일 포화 적발: {rail_ratio*100:.1f}% > {max_rail_saturation_ratio*100:.1f}%"
                )

        logits_finite = bool(torch.isfinite(logits).all().item())
        checks["logits_finite"] = logits_finite
        if not logits_finite:
            failures.append("출력 로짓에 NaN/Inf가 포함되어 있습니다.")
        elif logits.size(0) >= max(4, num_classes):
            preds = logits.argmax(dim=-1)
            counts = torch.bincount(preds, minlength=num_classes).float()
            probs = counts / counts.sum().clamp(min=1.0)
            top_class_ratio = float(probs.max().item())
            nz = probs[probs > 0]
            ent = -float((nz * torch.log(nz)).sum().item())
            max_ent = math.log(float(max(2, num_classes)))
            ent_ratio = ent / max(1e-6, max_ent)
            checks["top_pred_class_ratio"] = round(top_class_ratio, 4)
            checks["pred_entropy_ratio"] = round(ent_ratio, 4)

            if top_class_ratio > max_single_class_ratio:
                failures.append(
                    f"단일 클래스 붕괴/침묵 편향 의심: 최다 예측 비율 {top_class_ratio*100:.1f}% > {max_single_class_ratio*100:.1f}%"
                )
            if ent_ratio < min_pred_entropy_ratio:
                failures.append(
                    f"예측 다양성(엔트로피) 붕괴: {ent_ratio:.3f} < {min_pred_entropy_ratio:.3f}"
                )

    return ForensicReport(passed=(len(failures) == 0), checks=checks, failures=failures)


def run_permutation_null_control(
    train_and_eval_fn: Callable[[Dict[str, Any], Dict[str, Any]], float],
    train_data: Dict[str, Any],
    test_data: Dict[str, Any],
    num_classes: int,
    seed: int = 1337,
    chance_margin: float = 0.12,
    label_key: str = "labels",
) -> ForensicReport:
    """바이오넷 청크 11 킬러 테스트: `shuffle(y)` 순열 음성 대조군 (PyTorch & 순수 Python 공용).

    훈련 라벨을 무작위로 뒤섞어 동일 학습·평가 파이프라인을 돌렸을 때,
    테스트 정확도가 반드시 찬스 레벨(1 / num_classes + margin) 이하로 내려와야 통과!
    데이터 누수·하드코딩 치트·심각한 클래스 불균형 편향을 즉시 적발한다.
    """
    labels = train_data[label_key]
    shuffled_train = dict(train_data)
    if HAS_TORCH and isinstance(labels, torch.Tensor):
        gen = torch.Generator().manual_seed(seed)
        n_train = int(labels.size(0))
        perm = torch.randperm(n_train, generator=gen).to(labels.device)
        shuffled_train[label_key] = labels[perm].clone()
    else:
        rng = random.Random(seed)
        lbl_list = list(labels)
        rng.shuffle(lbl_list)
        shuffled_train[label_key] = lbl_list

    null_test_acc = float(train_and_eval_fn(shuffled_train, test_data))
    chance_level = 1.0 / float(max(2, num_classes))
    max_allowed = min(0.95, chance_level + chance_margin)
    passed = null_test_acc <= max_allowed

    failures = [] if passed else [
        f"shuffle(y) 음성 대조군 실패! 무작위 라벨 정확도={null_test_acc:.4f} > 허용 상한 {max_allowed:.4f} "
        f"(기대 찬스={chance_level:.4f} + 마진={chance_margin:.2f}) — 데이터 누수 또는 치트 편향 의심!"
    ]
    return ForensicReport(
        passed=passed,
        checks={
            "null_test_acc": round(null_test_acc, 4),
            "chance_level": round(chance_level, 4),
            "max_allowed": round(max_allowed, 4),
            "seed": seed,
        },
        failures=failures,
    )


@dataclass
class RatchetDecision:
    """D169 다목적 간결성 라쳇 판정서 (1단계 권한 사다리: 자동 채점 + 인간 최종 승인 제안)."""

    policy: str
    recommendation: str  # PROMOTE_PROPOSAL | ARCHIVE_DORMANT | REJECT_QUARANTINE
    requires_human_approval: bool
    net_utility_delta: float
    ood_acc_delta: float
    complexity_tax: float
    hard_gates_passed: bool
    reasons: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class D169OccamRatchet:
    """주제 4 비교 대상: 엄격(strict) vs 관대(lenient) 간결성 세금 라쳇 정책.

    권한 단계(Autonomy Ladder):
      - `autonomy_stage=1` (기본 권장): 자동 샌드박스 채점 후 승격 제안서만 출력,
        실제 코어 교체는 반드시 인간 승인을 요구한다.
      - `autonomy_stage=2`: 허용된 안전한 슬롯 내 자동 승격 제안(단, 테스트 모드에서만 비교).
    """

    def __init__(
        self,
        policy: str = "strict",
        autonomy_stage: int = 1,
        min_swap_retention: float = 0.90,
        lambda_param: float = 0.05,
        lambda_vram: float = 0.04,
        lambda_time: float = 0.03,
        strict_margin: float = 0.015,
    ) -> None:
        if policy not in ("strict", "lenient"):
            raise ValueError(f"지원하지 않는 라쳇 정책: {policy}")
        self.policy = policy
        self.autonomy_stage = autonomy_stage
        self.min_swap_retention = min_swap_retention
        self.lambda_param = lambda_param
        self.lambda_vram = lambda_vram
        self.lambda_time = lambda_time
        self.strict_margin = strict_margin

    def evaluate(
        self,
        champion: EvidenceRecord,
        challenger: EvidenceRecord,
        base_param_count: int = 250000,
    ) -> RatchetDecision:
        reasons: List[str] = []

        # 1) 절대 불변 하드 게이트 (엄격/관대 공통 필수)
        hard_ok = True
        if not challenger.forensic_passed:
            hard_ok = False
            reasons.append("하드 게이트 탈락: 포렌식 구조/건강 증명 미통과")
        if not challenger.shuffle_control_passed:
            hard_ok = False
            reasons.append("하드 게이트 탈락: shuffle(y) 순열 음성 대조군 미통과")
        if challenger.swap_retention > 0.0 and challenger.swap_retention < self.min_swap_retention:
            hard_ok = False
            reasons.append(
                f"하드 게이트 탈락: Swap 유지율 {challenger.swap_retention:.3f} < {self.min_swap_retention:.3f}"
            )

        ood_delta = challenger.ood_accuracy - champion.ood_accuracy
        param_ratio = max(0.0, float(challenger.extra_params) / float(max(1, base_param_count)))
        vram_ratio = (
            max(0.0, (challenger.peak_vram_mb - champion.peak_vram_mb) / max(1.0, champion.peak_vram_mb))
            if champion.peak_vram_mb > 0.0 and challenger.peak_vram_mb > 0.0
            else 0.0
        )
        time_ratio = (
            max(0.0, (challenger.sec_per_epoch - champion.sec_per_epoch) / max(1e-3, champion.sec_per_epoch))
            if champion.sec_per_epoch > 0.0 and challenger.sec_per_epoch > 0.0
            else 0.0
        )
        tax = (
            self.lambda_param * param_ratio
            + self.lambda_vram * vram_ratio
            + self.lambda_time * time_ratio
        )
        net_delta = ood_delta - tax

        if not hard_ok:
            return RatchetDecision(
                policy=self.policy,
                recommendation="REJECT_QUARANTINE",
                requires_human_approval=True,
                net_utility_delta=round(net_delta, 5),
                ood_acc_delta=round(ood_delta, 5),
                complexity_tax=round(tax, 5),
                hard_gates_passed=False,
                reasons=reasons,
            )

        threshold = self.strict_margin if self.policy == "strict" else 1e-4
        if net_delta >= threshold:
            reasons.append(
                f"순효용 통과({self.policy}): dU={net_delta:+.4f} >= {threshold:.4f} "
                f"(dOOD={ood_delta:+.4f}, OccamTax={tax:.4f})"
            )
            return RatchetDecision(
                policy=self.policy,
                recommendation="PROMOTE_PROPOSAL",
                requires_human_approval=(self.autonomy_stage == 1),
                net_utility_delta=round(net_delta, 5),
                ood_acc_delta=round(ood_delta, 5),
                complexity_tax=round(tax, 5),
                hard_gates_passed=True,
                reasons=reasons,
            )

        reasons.append(
            f"승격 기준 미달 -> 잠든 DNA 냉동 보관 권장({self.policy}): "
            f"dU={net_delta:+.4f} < {threshold:.4f} (dOOD={ood_delta:+.4f}, OccamTax={tax:.4f})"
        )
        return RatchetDecision(
            policy=self.policy,
            recommendation="ARCHIVE_DORMANT",
            requires_human_approval=True,
            net_utility_delta=round(net_delta, 5),
            ood_acc_delta=round(ood_delta, 5),
            complexity_tax=round(tax, 5),
            hard_gates_passed=True,
            reasons=reasons,
        )


def measure_continual_forgetting(
    acc_task_a_before: float,
    acc_task_a_after: float,
    acc_task_b_after: float,
) -> Dict[str, float]:
    """연속 학습(Task A -> Task B) 파국적 망각률 및 안정성-가소성 균형 지표 계산."""
    forgetting_drop = max(0.0, acc_task_a_before - acc_task_a_after)
    retention_ratio = acc_task_a_after / max(1e-6, acc_task_a_before)
    harmonic_balance = (
        2.0 * acc_task_a_after * acc_task_b_after / max(1e-6, acc_task_a_after + acc_task_b_after)
    )
    return {
        "task_a_before": round(float(acc_task_a_before), 4),
        "task_a_after": round(float(acc_task_a_after), 4),
        "task_b_after": round(float(acc_task_b_after), 4),
        "forgetting_drop": round(float(forgetting_drop), 4),
        "retention_ratio": round(float(retention_ratio), 4),
        "stability_plasticity_hmean": round(float(harmonic_balance), 4),
    }
