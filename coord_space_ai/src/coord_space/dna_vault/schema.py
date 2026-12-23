"""잠든 DNA 보관소(Dormant DNA Vault) 스키마 및 생명주기 정의.

다미 4판(헬릭스) 코어에 조건문을 덕지덕지 붙이지 않고, 모든 실험 후보·채택 원리·
냉동 보관 아이디어·실패 백신을 표준 카드(DNACard)와 4단계 생명주기로 관리한다.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional


class DNASlot(str, Enum):
    """코어를 오염시키지 않는 5대 표준 플러그인/검증 슬롯."""

    FEEDBACK_RULE = "feedback_rule"
    BOUNDARY_GATE = "boundary_gate"
    SLOW_PLASTICITY = "slow_plasticity"
    MEMORY_GEOMETRY = "memory_geometry"
    EVAL_HARNESS = "eval_harness"


class DNAStatus(str, Enum):
    """DNA 항목의 4단계 생명주기 상태."""

    INCUBATING = "INCUBATING"      # 실험실 배치 테스트 대기/진행 중
    ACTIVE_CORE = "ACTIVE_CORE"    # 포렌식·라쳇·인간 승인 통과 후 코어 채택
    DORMANT = "DORMANT"            # 잠든 DNA 냉동 보관 (규모/조건 충족 시 재소환)
    RETIRED = "RETIRED"            # 결함/반증 완료 — 동일 실수 재발 방지용 실패 백신


@dataclass
class ScaleTrigger:
    """잠든 DNA가 샌드박스로 자동 재소환되는 '기능-규모 상관도(Scale x Rule)' 조건."""

    min_grid_size: Optional[int] = None
    min_num_episodes: Optional[int] = None
    min_continual_tasks: Optional[int] = None
    min_param_count: Optional[int] = None
    required_tags: List[str] = field(default_factory=list)
    description: str = ""

    def is_satisfied(self, context: Dict[str, Any]) -> bool:
        """현재 실험/모델 규모 컨텍스트가 재소환 조건을 충족하는지 판정한다."""
        has_any_cond = any(
            v is not None
            for v in (
                self.min_grid_size,
                self.min_num_episodes,
                self.min_continual_tasks,
                self.min_param_count,
            )
        ) or bool(self.required_tags)
        if not has_any_cond:
            return False

        if self.min_grid_size is not None:
            if int(context.get("grid_size", 0)) < self.min_grid_size:
                return False
        if self.min_num_episodes is not None:
            if int(context.get("num_episodes", 0)) < self.min_num_episodes:
                return False
        if self.min_continual_tasks is not None:
            if int(context.get("continual_tasks", 0)) < self.min_continual_tasks:
                return False
        if self.min_param_count is not None:
            if int(context.get("param_count", 0)) < self.min_param_count:
                return False
        if self.required_tags:
            ctx_tags = set(context.get("tags", []))
            if not set(self.required_tags).issubset(ctx_tags):
                return False
        return True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "ScaleTrigger":
        if not data:
            return cls()
        return cls(
            min_grid_size=data.get("min_grid_size"),
            min_num_episodes=data.get("min_num_episodes"),
            min_continual_tasks=data.get("min_continual_tasks"),
            min_param_count=data.get("min_param_count"),
            required_tags=list(data.get("required_tags", [])),
            description=str(data.get("description", "")),
        )


@dataclass
class EvidenceRecord:
    """단일 샌드박스/배치 실험의 객관적 실측 성적표."""

    run_id: str
    task: str
    accuracy: float
    ood_accuracy: float
    swap_0ep_acc: float = 0.0
    swap_recovered_acc: float = 0.0
    swap_retention: float = 0.0
    peak_vram_mb: float = 0.0
    sec_per_epoch: float = 0.0
    extra_params: int = 0
    code_complexity_lines: int = 0
    forensic_passed: bool = False
    shuffle_control_passed: bool = False
    shuffle_control_acc: Optional[float] = None
    forgetting_drop: Optional[float] = None
    timestamp_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    )
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EvidenceRecord":
        return cls(
            run_id=str(data["run_id"]),
            task=str(data["task"]),
            accuracy=float(data["accuracy"]),
            ood_accuracy=float(data["ood_accuracy"]),
            swap_0ep_acc=float(data.get("swap_0ep_acc", 0.0)),
            swap_recovered_acc=float(data.get("swap_recovered_acc", 0.0)),
            swap_retention=float(data.get("swap_retention", 0.0)),
            peak_vram_mb=float(data.get("peak_vram_mb", 0.0)),
            sec_per_epoch=float(data.get("sec_per_epoch", 0.0)),
            extra_params=int(data.get("extra_params", 0)),
            code_complexity_lines=int(data.get("code_complexity_lines", 0)),
            forensic_passed=bool(data.get("forensic_passed", False)),
            shuffle_control_passed=bool(data.get("shuffle_control_passed", False)),
            shuffle_control_acc=(
                None if data.get("shuffle_control_acc") is None else float(data["shuffle_control_acc"])
            ),
            forgetting_drop=(
                None if data.get("forgetting_drop") is None else float(data["forgetting_drop"])
            ),
            timestamp_utc=str(
                data.get(
                    "timestamp_utc",
                    datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                )
            ),
            notes=str(data.get("notes", "")),
        )


@dataclass
class TransitionLog:
    """상태 전이(승격/냉동/폐기) 감사 로그 — 1단계 인간 승인 이력 보존."""

    from_status: str
    to_status: str
    reason: str
    approver: str
    timestamp_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TransitionLog":
        return cls(
            from_status=str(data["from_status"]),
            to_status=str(data["to_status"]),
            reason=str(data["reason"]),
            approver=str(data["approver"]),
            timestamp_utc=str(
                data.get(
                    "timestamp_utc",
                    datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                )
            ),
        )


@dataclass
class DNACard:
    """잠든 DNA 보관소의 단일 메커니즘 메타데이터 카드."""

    dna_id: str
    name: str
    origin: str
    slot: DNASlot
    physics_law: str
    status: DNAStatus = DNAStatus.INCUBATING
    scale_trigger: ScaleTrigger = field(default_factory=ScaleTrigger)
    evidence_log: List[EvidenceRecord] = field(default_factory=list)
    absorption_notes: str = ""
    plugin_ref: str = ""
    version: str = "0.1.0"
    transitions: List[TransitionLog] = field(default_factory=list)

    def latest_evidence(self, task: Optional[str] = None) -> Optional[EvidenceRecord]:
        if task is None:
            return self.evidence_log[-1] if self.evidence_log else None
        for rec in reversed(self.evidence_log):
            if rec.task == task:
                return rec
        return None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "dna_id": self.dna_id,
            "name": self.name,
            "origin": self.origin,
            "slot": self.slot.value,
            "physics_law": self.physics_law,
            "status": self.status.value,
            "scale_trigger": self.scale_trigger.to_dict(),
            "evidence_log": [e.to_dict() for e in self.evidence_log],
            "absorption_notes": self.absorption_notes,
            "plugin_ref": self.plugin_ref,
            "version": self.version,
            "transitions": [t.to_dict() for t in self.transitions],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DNACard":
        return cls(
            dna_id=str(data["dna_id"]),
            name=str(data["name"]),
            origin=str(data["origin"]),
            slot=DNASlot(data["slot"]),
            physics_law=str(data["physics_law"]),
            status=DNAStatus(data.get("status", DNAStatus.INCUBATING.value)),
            scale_trigger=ScaleTrigger.from_dict(data.get("scale_trigger")),
            evidence_log=[EvidenceRecord.from_dict(e) for e in data.get("evidence_log", [])],
            absorption_notes=str(data.get("absorption_notes", "")),
            plugin_ref=str(data.get("plugin_ref", "")),
            version=str(data.get("version", "0.1.0")),
            transitions=[TransitionLog.from_dict(t) for t in data.get("transitions", [])],
        )
