"""잠든 DNA 보관소 레지스트리(`DNAVaultRegistry`) 구현.

JSON 기반 영속 카탈로그를 관리하며 다음 3가지 안전 규율을 강제한다:
  1. 1단계 권한 사다리(Autonomy Ladder): 포렌식 구조 증명과 `shuffle(y)` 순열 음성
     대조군을 통과한 실측 증거가 없는 DNA는 `ACTIVE_CORE` 승격이 원천 차단된다.
  2. 기능-규모 상관도 자동 재소환: 현재 규모 컨텍스트를 넣으면 `DORMANT` DNA 중
     조건이 충족된 항목을 자동으로 샌드박스 재심사 후보로 반환한다.
  3. 모든 상태 전이(승격/냉동/폐기)에 사유와 승인자를 영구 기록한다.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from .schema import DNACard, DNASlot, DNAStatus, EvidenceRecord, TransitionLog

DEFAULT_REGISTRY_PATH = Path(__file__).resolve().parent / "vault_registry.json"


class DNAVaultRegistry:
    """잠든 DNA 카드를 등록·조회·감사·재소환하는 중앙 레지스트리."""

    def __init__(self, path: Optional[Path] = None) -> None:
        self.path = Path(path) if path is not None else DEFAULT_REGISTRY_PATH
        self._cards: Dict[str, DNACard] = {}

    @property
    def cards(self) -> Dict[str, DNACard]:
        return self._cards

    def register(self, card: DNACard, overwrite: bool = False) -> None:
        if (card.dna_id in self._cards) and not overwrite:
            raise ValueError(f"이미 등록된 dna_id입니다: {card.dna_id}")
        self._cards[card.dna_id] = card

    def get(self, dna_id: str) -> DNACard:
        if dna_id not in self._cards:
            raise KeyError(f"존재하지 않는 dna_id입니다: {dna_id}")
        return self._cards[dna_id]

    def list_all(self) -> List[DNACard]:
        return list(self._cards.values())

    def list_by_slot(self, slot: DNASlot) -> List[DNACard]:
        return [c for c in self._cards.values() if c.slot == slot]

    def list_by_status(self, status: DNAStatus) -> List[DNACard]:
        return [c for c in self._cards.values() if c.status == status]

    def record_evidence(self, dna_id: str, record: EvidenceRecord) -> None:
        card = self.get(dna_id)
        card.evidence_log.append(record)

    def check_scale_recalls(self, context: Dict[str, Any]) -> List[DNACard]:
        """`DORMANT` 상태 DNA 중 현재 규모/과제 컨텍스트가 재소환 조건을 만족하는 목록 반환."""
        recalled: List[DNACard] = []
        for card in self._cards.values():
            if card.status == DNAStatus.DORMANT and card.scale_trigger.is_satisfied(context):
                recalled.append(card)
        return recalled

    def transition_status(
        self,
        dna_id: str,
        new_status: DNAStatus,
        reason: str,
        approver: str = "human_stage1",
        require_verified_for_active: bool = True,
    ) -> TransitionLog:
        """DNA 상태를 안전하게 전이한다.

        `ACTIVE_CORE` 승격 시에는 반드시 포렌식 증명과 `shuffle(y)` 음성 대조군을 모두
        통과한 실측 증거가 있어야 하며, 미검증 DNA의 조기 승격을 예외로 차단한다.
        """
        card = self.get(dna_id)
        if new_status == DNAStatus.ACTIVE_CORE and require_verified_for_active:
            verified_records = [
                rec
                for rec in card.evidence_log
                if rec.forensic_passed and rec.shuffle_control_passed
            ]
            if not verified_records:
                raise PermissionError(
                    f"[승격 차단] '{dna_id}'는 포렌식 구조 증명 및 shuffle(y) 음성 대조군을 "
                    "모두 통과한 실측 증거가 없어 ACTIVE_CORE로 승격할 수 없습니다."
                )

        log = TransitionLog(
            from_status=card.status.value,
            to_status=new_status.value,
            reason=reason,
            approver=approver,
        )
        card.status = new_status
        card.transitions.append(log)
        return log

    def summary_counts(self) -> Dict[str, Dict[str, int]]:
        by_status = {s.value: 0 for s in DNAStatus}
        by_slot = {s.value: 0 for s in DNASlot}
        for c in self._cards.values():
            by_status[c.status.value] += 1
            by_slot[c.slot.value] += 1
        return {"by_status": by_status, "by_slot": by_slot, "total": {"cards": len(self._cards)}}

    def save(self, path: Optional[Path] = None) -> Path:
        target = Path(path) if path is not None else self.path
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": "1.0.0",
            "project": "helix_dami_v4_coord_space_ai",
            "summary": self.summary_counts(),
            "cards": [c.to_dict() for c in self._cards.values()],
        }
        target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: Optional[Path] = None) -> "DNAVaultRegistry":
        target = Path(path) if path is not None else DEFAULT_REGISTRY_PATH
        reg = cls(path=target)
        data = json.loads(target.read_text(encoding="utf-8"))
        for raw_card in data.get("cards", []):
            reg.register(DNACard.from_dict(raw_card), overwrite=True)
        return reg
