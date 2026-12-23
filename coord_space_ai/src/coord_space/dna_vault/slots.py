"""코어 무오염 슬롯 플러그인 인터페이스 및 그림자 샌드박스(Shadow Sandbox) 컨텍스트.

원칙:
  1. 챔피언 모델 본체(`CoordSpaceModel`)에는 실험용 if/elif 분기를 넣지 않는다.
  2. 모든 후보 DNA는 `DNAPlugin` 인터페이스를 구현하고, `ShadowSlotContext` 안에서
     챔피언의 깊은 복사본(shadow copy)의 단일 슬롯에만 장착되어 독립 검증된다.
  3. 컨텍스트 종료 시 그림자 복사본은 즉시 폐기되어 본체 오염 확률은 수학적으로 0%다.
"""

from __future__ import annotations

import copy
from abc import ABC
from typing import TYPE_CHECKING, Any, Dict, Optional

from .schema import DNASlot

if TYPE_CHECKING:
    import torch.nn as nn


def _count_model_params(model: Any) -> int:
    params_fn = getattr(model, "parameters", None)
    if callable(params_fn):
        total = 0
        for p in params_fn():
            numel_fn = getattr(p, "numel", None)
            total += int(numel_fn()) if callable(numel_fn) else 1
        return total
    return 0


class DNAPlugin(ABC):
    """잠든 DNA 보관소의 모든 플러그인이 따르는 최소 표준 인터페이스."""

    dna_id: str = "base_noop"
    slot: DNASlot = DNASlot.FEEDBACK_RULE
    code_complexity_lines: int = 0

    def complexity_cost(self, model: Optional[Any] = None) -> Dict[str, float]:
        """간결성 세금(Occam Tax) 계산용 객관적 복잡도 비용 반환."""
        extra_params = 0
        if model is not None:
            extra_params = int(getattr(self, "_attached_extra_params", 0))
        return {
            "extra_params": float(extra_params),
            "code_complexity_lines": float(self.code_complexity_lines),
        }

    def attach(self, shadow_model: Any) -> None:
        """그림자 모델의 단일 슬롯에 플러그인을 가역적으로 장착한다."""
        self._attached_extra_params = 0

    def detach(self, shadow_model: Any) -> None:
        """장착 시 부착한 임시 상태를 깨끗이 해제한다."""

    def before_step(self, ctx: Dict[str, Any]) -> None:
        """배치 학습 스텝 직전 훅 (기본 no-op)."""

    def compute_local_signal(self, ctx: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """국소 피드백/경계 게이트 신호 산출 훅 (기본 no-op)."""
        return None

    def after_step(self, ctx: Dict[str, Any]) -> None:
        """배치 학습 스텝 직후 훅 (기본 no-op)."""

    def slow_consolidate(self, ctx: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """초저속(수면기/에피소드 끝) 구조 응고화·보존 훅 (기본 no-op)."""
        return None


class NoOpPlugin(DNAPlugin):
    """코어 기본 동작 그대로를 재현하는 기준선(Baseline) 무간섭 플러그인."""

    def __init__(self, dna_id: str = "noop_baseline", slot: DNASlot = DNASlot.FEEDBACK_RULE) -> None:
        self.dna_id = dna_id
        self.slot = slot
        self.code_complexity_lines = 0


class ShadowSlotContext:
    """챔피언 본체를 100% 보호하면서 단일 슬롯에 후보 DNA 1개만 장착하는 그림자 샌드박스.

    사용 예:
        with ShadowSlotContext(champion_model, plugin) as (shadow_model, active_plugin):
            ...  # shadow_model만 학습/검증; champion_model 가중치는 단 1비트도 변하지 않음!
    """

    def __init__(self, champion_model: Any, plugin: Optional[DNAPlugin] = None) -> None:
        self._champion = champion_model
        self._plugin = plugin if plugin is not None else NoOpPlugin()
        self._shadow: Optional[Any] = None

    def __enter__(self) -> tuple[Any, DNAPlugin]:
        base_param_count = _count_model_params(self._champion)
        self._shadow = copy.deepcopy(self._champion)
        self._plugin.attach(self._shadow)
        after_param_count = _count_model_params(self._shadow)
        self._plugin._attached_extra_params = max(0, after_param_count - base_param_count)
        return self._shadow, self._plugin

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if self._shadow is not None:
            try:
                self._plugin.detach(self._shadow)
            finally:
                self._shadow = None
