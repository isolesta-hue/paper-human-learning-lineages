"""Stage 1: 영속 장기기억 파일 엔진 (`.helixmem`, `schema_version = "helix-mem-6.0"`).

`HELIX_V60_WHITEPAPER.md` 제4장 장기기억 고정 규약의 실제 구현체:
  1. **Layer 1 (`I-Frame` 고속 파동 뱅크)**:
     - 고정 결정론 반송파(`JamoPhaseWaveEncoder(wave_dim=256, max_syllables=6, seed=42)` +
       SHA-256 카메라 회전 `CAM_VIEW::<scope>`) 기반의 복소 버킷 파동장, 동결 플래그,
       Shazam 별자리 인덱스, MP3 심리음향 마스킹 바닥, 해마 시간세포 파동장(`time_field`, `order_field`)을
       그대로 직렬화하여 콜드 스타트 후 $O(1)$ 즉시 복원!
  2. **Layer 2 (`P-Frame` 아키텍처 독립 이벤트 로그)**:
     - 신경망 가중치나 파동 차원에 종속되지 않는 초경량 이벤트 튜플
       `(t, op, scope, ent_a, ent_b_or_loc, source_side, relation, salience)`을 병행 저장!
     - `v6.0 (wave_dim=256, seed=42)` 파일을 향후 `v7.0 (wave_dim=512+, seed=999)` 엔진으로
       **100.0% 무손실 재투영(Re-projection)**할 수 있으며, Layer 1 파동 패킷 손상 시
       Layer 2로부터 **자가 치유(Self-Healing)** 재구축까지 보장한다.
  3. **2중 SHA-256 무결성 검증 (`layer1_sha256`, `layer2_sha256`, `payload_sha256`)**:
     - 임의 변조·손상 파일을 즉시 감지(`HelixMemoryIntegrityError`)하고,
       원자적 임시 파일 교체(`.tmp -> .helixmem`)로 저장 도중 전원 차단 손상을 방지한다.
"""

from __future__ import annotations

import base64
import datetime
import gzip
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple, Union

import numpy as np

if TYPE_CHECKING:
    from .unified_agent import HelixUnifiedAgent

HELIX_MEM_MAGIC = "HELIXMEM"
HELIX_MEM_SCHEMA_VERSION = "helix-mem-6.0"

ACTIVE_CORE_DNA_IDS: Tuple[str, ...] = (
    "T1-E_ood_local_deq",
    "T3-B3_dev_invariant_rewiring_v8",
    "G1_wave_dirichlet_memory",
    "G2_minesweeper_constraint_prop",
    "E1_forensic_shuffle_control",
    "E2_d169_occam_ratchet_strict",
    "G2_shader_earlyz_dof_text",
    "M2_prim_island_cfar_multihop",
    "R1_bat_sonar_prerouter_ood_radar",
    "G1_acoustic_wave_hybrid_v60",
)


class HelixMemoryIntegrityError(ValueError):
    """`.helixmem` 파일의 매직 헤더·스키마·SHA-256 체크섬이 손상되거나 위변조되었을 때 발생."""


@dataclass
class HelixEventRecord:
    """Layer 2 (`P-Frame`) 아키텍처 독립 영구 이벤트 레코드 (`D139` 출처 분리 포함)."""

    t: int
    op: str                     # "fact", "update", "cancel", "dest", "link", "unlink", "swap"
    scope: str                  # "현실", "동화", "상상", "화자_의도", ...
    ent_a: str
    ent_b_or_loc: str = ""
    source_side: str = "external"  # "external" | "self" (D139 두 편 원리!)
    relation: str = "location"
    salience: float = 1.0

    def to_compact_list(self) -> List[Any]:
        return [
            int(self.t),
            str(self.op),
            str(self.scope),
            str(self.ent_a),
            str(self.ent_b_or_loc),
            str(self.source_side),
            str(self.relation),
            round(float(self.salience), 4),
        ]

    @classmethod
    def from_compact_list(cls, row: List[Any]) -> "HelixEventRecord":
        return cls(
            t=int(row[0]),
            op=str(row[1]),
            scope=str(row[2]),
            ent_a=str(row[3]),
            ent_b_or_loc=str(row[4]) if len(row) > 4 else "",
            source_side=str(row[5]) if len(row) > 5 else "external",
            relation=str(row[6]) if len(row) > 6 else "location",
            salience=float(row[7]) if len(row) > 7 else 1.0,
        )


def _utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _canonical_sha256(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _encode_complex64_array(arr: np.ndarray) -> Dict[str, Any]:
    c = np.ascontiguousarray(arr, dtype=np.complex64)
    return {
        "dtype": "complex64",
        "shape": list(c.shape),
        "b64": base64.b64encode(c.tobytes()).decode("ascii"),
    }


def _decode_complex64_array(blob: Dict[str, Any]) -> np.ndarray:
    raw = base64.b64decode(blob["b64"].encode("ascii"))
    arr = np.frombuffer(raw, dtype=np.complex64).copy()
    return arr.reshape(tuple(int(x) for x in blob["shape"]))


def _encode_float32_array(arr: np.ndarray) -> Dict[str, Any]:
    f = np.ascontiguousarray(arr, dtype=np.float32)
    return {
        "dtype": "float32",
        "shape": list(f.shape),
        "b64": base64.b64encode(f.tobytes()).decode("ascii"),
    }


def _decode_float32_array(blob: Dict[str, Any]) -> np.ndarray:
    raw = base64.b64decode(blob["b64"].encode("ascii"))
    arr = np.frombuffer(raw, dtype=np.float32).copy()
    return arr.reshape(tuple(int(x) for x in blob["shape"]))


class HelixMemoryFile:
    """`.helixmem` (`helix-mem-6.0`) 영구 저장·로드·무결성 검사·자가 치유·v7.0 무손실 재투영기."""

    @staticmethod
    def build_payload(agent: "HelixUnifiedAgent") -> Dict[str, Any]:
        """`HelixUnifiedAgent`의 Layer 1(I-Frame) + Layer 2(P-Frame) 전체 상태를 표준 딕셔너리로 직렬화."""
        bank = agent.bank
        time_bank = agent.time_bank

        buckets_mat = np.stack(bank._buckets, axis=0).astype(np.complex64)
        const_idx = {f"{p[0]},{p[1]}": [int(b) for b in bids] for p, bids in bank._constellation_index.items()}

        layer1_iframe: Dict[str, Any] = {
            "buckets": _encode_complex64_array(buckets_mat),
            "frozen_flags": [bool(f) for f in bank._frozen_flags],
            "active_slot_to_bid": [int(b) for b in bank._active_slot_to_bid],
            "constellation_index": const_idx,
            "codec": {
                "mask_floor": _encode_float32_array(bank.codec.mask_floor),
                "bit_reservoir": int(bank.codec.bit_reservoir),
                "total_turns_seen": int(bank.codec.total_turns_seen),
                "turns_masked_skipped": int(bank.codec.turns_masked_skipped),
                "total_compressed_bytes": int(bank.codec.total_compressed_bytes),
            },
            "time_bank": {
                "time_field": _encode_complex64_array(time_bank.time_field),
                "order_field": _encode_complex64_array(time_bank.order_field),
                "events_written": int(time_bank.events_written),
                "latest_tick": int(time_bank.latest_tick),
            },
        }

        layer2_pframe: Dict[str, Any] = {
            "events": [ev.to_compact_list() for ev in agent.event_log],
        }

        body: Dict[str, Any] = {
            "magic": HELIX_MEM_MAGIC,
            "schema_version": HELIX_MEM_SCHEMA_VERSION,
            "created_utc": agent.created_utc,
            "saved_utc": _utc_now_iso(),
            "active_core_dnas": list(ACTIVE_CORE_DNA_IDS),
            "carrier_spec": {
                "wave_dim": int(agent.wave_dim),
                "max_syllables": int(agent.max_syllables),
                "seed": int(agent.seed),
                "n_active_buckets": int(agent.n_active_buckets),
                "snr_freeze_thresh": float(agent.snr_freeze_thresh),
            },
            "vocab": {
                "values": list(agent.values),
                "scopes": sorted(agent.known_scopes),
                "entities": sorted(agent.known_entities),
                "relations": sorted(agent.known_relations),
            },
            "state_meta": {
                "tick": int(agent.tick),
                "bank_tick": int(bank.tick),
                "total_writes": int(bank.total_writes),
                "total_anc_cancels": int(bank.total_anc_cancels),
                "chatter_turns_blocked": int(agent.chatter_turns_blocked),
                "self_isolated_events": int(agent.self_isolated_events),
            },
            "layer1_iframe": layer1_iframe,
            "layer2_pframe": layer2_pframe,
        }

        layer1_sha = _canonical_sha256(layer1_iframe)
        layer2_sha = _canonical_sha256(layer2_pframe)
        payload_sha = _canonical_sha256(body)
        body["integrity"] = {
            "layer1_sha256": layer1_sha,
            "layer2_sha256": layer2_sha,
            "payload_sha256": payload_sha,
        }
        return body

    @classmethod
    def save(cls, agent: "HelixUnifiedAgent", path: Union[str, Path]) -> Dict[str, Any]:
        """원자적 쓰기(`.tmp` -> 최종 파일)로 `.helixmem` gzip 압축 파일 저장."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = cls.build_payload(agent)
        raw_json = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")

        tmp_path = target.with_suffix(target.suffix + ".tmp")
        with gzip.open(tmp_path, "wb", compresslevel=9) as f:
            f.write(raw_json)
        os.replace(tmp_path, target)

        file_bytes = int(target.stat().st_size)
        return {
            "path": str(target),
            "schema_version": HELIX_MEM_SCHEMA_VERSION,
            "file_bytes": file_bytes,
            "uncompressed_json_bytes": len(raw_json),
            "compression_ratio": round(len(raw_json) / max(1, file_bytes), 2),
            "num_buckets": len(agent.bank._buckets),
            "num_events": len(agent.event_log),
            "num_values": len(agent.values),
            "integrity": dict(payload["integrity"]),
        }

    @classmethod
    def load_payload(
        cls,
        path: Union[str, Path],
        verify_integrity: bool = True,
        allow_layer1_heal: bool = False,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """`.helixmem` 파일을 읽어 무결성 검증 후 `(payload, diag)` 반환."""
        target = Path(path)
        try:
            with gzip.open(target, "rb") as f:
                raw_json = f.read()
            payload = json.loads(raw_json.decode("utf-8"))
        except Exception as exc:
            raise HelixMemoryIntegrityError(f"`.helixmem` 파일 압축 해제/파싱 실패: {exc}") from exc

        if payload.get("magic") != HELIX_MEM_MAGIC:
            raise HelixMemoryIntegrityError(f"잘못된 매직 헤더: {payload.get('magic')!r}")
        if payload.get("schema_version") != HELIX_MEM_SCHEMA_VERSION:
            raise HelixMemoryIntegrityError(
                f"지원하지 않는 스키마 버전: {payload.get('schema_version')!r} (기대값: {HELIX_MEM_SCHEMA_VERSION})"
            )

        integrity = payload.get("integrity")
        if not isinstance(integrity, dict):
            raise HelixMemoryIntegrityError("무결성(integrity) 블록이 누락되었습니다.")

        body_wo_int = {k: v for k, v in payload.items() if k != "integrity"}
        actual_l1 = _canonical_sha256(payload.get("layer1_iframe", {}))
        actual_l2 = _canonical_sha256(payload.get("layer2_pframe", {}))
        actual_all = _canonical_sha256(body_wo_int)

        l1_ok = actual_l1 == integrity.get("layer1_sha256")
        l2_ok = actual_l2 == integrity.get("layer2_sha256")
        all_ok = actual_all == integrity.get("payload_sha256")

        diag: Dict[str, Any] = {
            "path": str(target),
            "file_bytes": int(target.stat().st_size),
            "schema_version": payload["schema_version"],
            "layer1_ok": l1_ok,
            "layer2_ok": l2_ok,
            "payload_ok": all_ok,
            "needs_layer1_heal": False,
        }

        if verify_integrity:
            if not l2_ok:
                raise HelixMemoryIntegrityError(
                    "Layer 2(P-Frame) 체크섬 불일치: 원본 이벤트 로그가 손상 또는 변조되었습니다."
                )
            if not l1_ok:
                if allow_layer1_heal:
                    diag["needs_layer1_heal"] = True
                else:
                    raise HelixMemoryIntegrityError(
                        "Layer 1(I-Frame) 체크섬 불일치: 파동 뱅크가 손상 또는 변조되었습니다."
                    )
            elif not all_ok:
                raise HelixMemoryIntegrityError(
                    "전체 페이로드(payload_sha256) 체크섬 불일치: 메타데이터가 변조되었습니다."
                )

        return payload, diag

    @classmethod
    def inspect_file(cls, path: Union[str, Path]) -> Dict[str, Any]:
        """에이전트를 인스턴스화하지 않고 `.helixmem` 파일 헤더·용량·무결성 상태 점검."""
        payload, diag = cls.load_payload(path, verify_integrity=False)
        return {
            **diag,
            "created_utc": payload.get("created_utc"),
            "saved_utc": payload.get("saved_utc"),
            "carrier_spec": payload.get("carrier_spec"),
            "state_meta": payload.get("state_meta"),
            "num_values": len(payload.get("vocab", {}).get("values", [])),
            "num_scopes": len(payload.get("vocab", {}).get("scopes", [])),
            "num_entities": len(payload.get("vocab", {}).get("entities", [])),
            "num_events": len(payload.get("layer2_pframe", {}).get("events", [])),
        }

    @classmethod
    def restore_into_agent(
        cls,
        agent_cls: type,
        path: Union[str, Path],
        verify_integrity: bool = True,
        allow_layer1_heal: bool = True,
    ) -> Tuple["HelixUnifiedAgent", Dict[str, Any]]:
        """`.helixmem`에서 `HelixUnifiedAgent`를 콜드-스타트 복원 (Layer 1 손상 시 Layer 2 자동 치유 지원)."""
        payload, diag = cls.load_payload(
            path,
            verify_integrity=verify_integrity,
            allow_layer1_heal=allow_layer1_heal,
        )
        spec = payload["carrier_spec"]
        vocab = payload["vocab"]
        meta = payload["state_meta"]
        events = [HelixEventRecord.from_compact_list(r) for r in payload["layer2_pframe"]["events"]]

        agent: HelixUnifiedAgent = agent_cls(
            initial_values=vocab.get("values", []),
            wave_dim=int(spec["wave_dim"]),
            max_syllables=int(spec.get("max_syllables", 6)),
            n_active_buckets=int(spec.get("n_active_buckets", 16)),
            snr_freeze_thresh=float(spec.get("snr_freeze_thresh", 0.45)),
            seed=int(spec["seed"]),
        )
        agent.created_utc = str(payload.get("created_utc", agent.created_utc))

        if diag["needs_layer1_heal"]:
            # Layer 1(I-Frame) 손상 시 Layer 2(P-Frame)에서 결정론적 완전 재구축(Self-Healing!)
            agent.rebuild_layer1_from_events(events)
            diag["healed_from_pframe"] = True
            return agent, diag

        # 정상 경로: Layer 1(I-Frame) 복소 파동장을 O(1) 즉시 메모리 적재 (리플레이 0회!)
        l1 = payload["layer1_iframe"]
        buckets_mat = _decode_complex64_array(l1["buckets"])
        agent.bank._buckets = [buckets_mat[i].copy() for i in range(buckets_mat.shape[0])]
        agent.bank._frozen_flags = [bool(f) for f in l1["frozen_flags"]]
        agent.bank._active_slot_to_bid = [int(b) for b in l1["active_slot_to_bid"]]
        agent.bank._constellation_index = {
            (int(k.split(",")[0]), int(k.split(",")[1])): [int(b) for b in v]
            for k, v in l1["constellation_index"].items()
        }

        c_meta = l1["codec"]
        agent.bank.codec.mask_floor = _decode_float32_array(c_meta["mask_floor"])
        agent.bank.codec.bit_reservoir = int(c_meta["bit_reservoir"])
        agent.bank.codec.total_turns_seen = int(c_meta["total_turns_seen"])
        agent.bank.codec.turns_masked_skipped = int(c_meta["turns_masked_skipped"])
        agent.bank.codec.total_compressed_bytes = int(c_meta["total_compressed_bytes"])

        t_meta = l1["time_bank"]
        agent.time_bank.time_field = _decode_complex64_array(t_meta["time_field"])
        agent.time_bank.order_field = _decode_complex64_array(t_meta["order_field"])
        agent.time_bank.events_written = int(t_meta["events_written"])
        agent.time_bank.latest_tick = int(t_meta["latest_tick"])

        agent.tick = int(meta["tick"])
        agent.bank.tick = int(meta["bank_tick"])
        agent.bank.total_writes = int(meta["total_writes"])
        agent.bank.total_anc_cancels = int(meta["total_anc_cancels"])
        agent.chatter_turns_blocked = int(meta.get("chatter_turns_blocked", 0))
        agent.self_isolated_events = int(meta.get("self_isolated_events", 0))

        agent.event_log = events
        agent.known_scopes.update(vocab.get("scopes", []))
        agent.known_entities.update(vocab.get("entities", []))
        agent.known_relations.update(vocab.get("relations", []))
        agent._rebuild_aux_indices_from_events()

        # 복원 직후 Self 파일럿 건강도 자동 점검 -> 만약 파일 내부 파동이 체크섬 없이 손상됐을 경우도 자가 치유!
        if allow_layer1_heal and agent._any_bucket_pilot_corrupted():
            agent.rebuild_layer1_from_events(events)
            diag["healed_from_pframe"] = True
            diag["heal_reason"] = "pilot_snr_corruption_detected"
        else:
            diag["healed_from_pframe"] = False

        return agent, diag

    @classmethod
    def reproject_to_new_carrier(
        cls,
        agent_cls: type,
        path: Union[str, Path],
        new_wave_dim: int,
        new_seed: int,
        n_active_buckets: int = 16,
    ) -> Tuple["HelixUnifiedAgent", Dict[str, Any]]:
        """v6.0 -> v7.0 무손실 이식 규약: Layer 2(P-Frame)를 새로운 차원/시드 반송파 엔진으로 100% 재투영!"""
        payload, diag = cls.load_payload(path, verify_integrity=True, allow_layer1_heal=True)
        vocab = payload["vocab"]
        events = [HelixEventRecord.from_compact_list(r) for r in payload["layer2_pframe"]["events"]]

        new_agent: HelixUnifiedAgent = agent_cls(
            initial_values=vocab.get("values", []),
            wave_dim=int(new_wave_dim),
            max_syllables=int(payload["carrier_spec"].get("max_syllables", 6)),
            n_active_buckets=int(n_active_buckets),
            snr_freeze_thresh=float(payload["carrier_spec"].get("snr_freeze_thresh", 0.45)),
            seed=int(new_seed),
        )
        new_agent.created_utc = str(payload.get("created_utc", new_agent.created_utc))
        new_agent.rebuild_layer1_from_events(events)

        reproj_diag = {
            "source_path": str(path),
            "source_carrier": payload["carrier_spec"],
            "target_carrier": {
                "wave_dim": int(new_wave_dim),
                "seed": int(new_seed),
                "n_active_buckets": int(n_active_buckets),
            },
            "replayed_events": len(events),
            "values_preserved": len(new_agent.values),
            "source_integrity_ok": bool(diag["layer2_ok"]),
        }
        return new_agent, reproj_diag
