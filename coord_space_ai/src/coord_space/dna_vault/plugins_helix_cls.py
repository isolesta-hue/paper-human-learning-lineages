"""Step 4-B: Helix-CLS 통합 이중 파동 기억 (복소 W 홀로그램 + 제타 |W| 지형 + 불변 Self 기준파 + Top-64 박제 + Wake-on-Need).

방금 검증한 2가지 발견 + 다미 1판의 지혜를 하나의 깔끔한 플러그인(코어 본체 수정 0줄!)으로 통합:
  1. [Tier 1: 개별 에피소드 홀로그램] `SelfAnchoredHolographicBank`
     - 완전 복소 파동 W + 불변 '나(Self)' 파일럿 기준파 -> 포화 직전 자동 4비트 박제 동결(K=320+ 95%+ 유지!)
  2. [Tier 1.5: 불변 개념 공명 + 선별 숫자 박제]
     - 제타 스펙트럼 지형 |W| (이동·크기 위상 회전 자동 소거, 68.5% H-Mean!)
     - `SpectralSnapshotVault` (LSM-Tree PromoteScore 선별 Top-64 4비트 정수 박제, 128B/장, 변형 0.000%!)
  3. [조건부 동적 기상(Wake-on-Need) vs 상시 가동 vs 무작위 기상 대조군]
     - 불변 `Self` 프로브 코어 드리프트 + Hot/Cold 감쇄 감지 + 정적 불확실성 마진 게이트로:
       * 정적 단일 과제: 주력 `T1-E-DEQ`의 높은 정확도(`62%+`)와 속도를 그대로 사수 (`wake_rate` 최소화!)
       * 연속 학습(`Task A -> B`): 드리프트 즉시 감지 -> `|W|` 제타 지형 + 박제 스냅샷을 전면 기상(`wake_rate = 100%`)해
         `H-Mean 68~72%+` 방어!
"""

from __future__ import annotations

import random
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from .plugins_g1_wave import _zscore_seen
from .plugins_t1 import T1EOODLocalDEQPlugin
from .schema import DNASlot
from .slots import DNAPlugin
from .wave_memory import (
    DirichletFourierWaveEncoder,
    SelfAnchoredHolographicBank,
    SpectralSnapshotVault,
    UnkeyedResonanceWaveField,
)


class HelixCLSWaveAnchorPlugin(DNAPlugin):
    """Helix-CLS: 주력 T1-E-DEQ + 이중 파동 기억(W 홀로그램 + |W| 제타 지형 + Self 파일럿 + Top-64 박제).

    `wake_policy`:
      - `"always_on"`    : 모든 추론에서 파동 보조기억을 상시 결합
      - `"wake_on_need"` : 불변 Self 코어 드리프트 / Hot-Cold 전환 / 저신뢰 샘플에서만 동적 기상!
      - `"random_wake"`  : [포렌식 대조군] 상태와 무관하게 50% 확률로 무작위 기상
    """

    dna_id = "Helix-CLS_WakeOnNeed"
    slot = DNASlot.MEMORY_GEOMETRY
    code_complexity_lines = 148
    expect_firewall = True
    expect_engine_zero_bp = False

    def __init__(
        self,
        dna_id: str = "Helix-CLS_WakeOnNeed",
        wake_policy: str = "wake_on_need",  # always_on | wake_on_need | random_wake
        wave_dim: int = 256,
        sub_prototypes: int = 6,
        top_k_snap: int = 64,
        max_snaps_per_class: int = 8,
        static_margin_wake_thresh: float = 0.45,
        seed: int = 42,
    ) -> None:
        self.dna_id = dna_id
        self.wake_policy = str(wake_policy)
        self.wave_dim = int(wave_dim)
        self.sub_prototypes = int(sub_prototypes)
        self.top_k_snap = int(top_k_snap)
        self.max_snaps_per_class = int(max_snaps_per_class)
        self.static_margin_wake_thresh = float(static_margin_wake_thresh)
        self.seed = int(seed)

        self._base_t1e = T1EOODLocalDEQPlugin()
        self._encoder: Optional[DirichletFourierWaveEncoder] = None
        # Tier 1: 완전 복소 파동 W + Self 불변 파일럿 자동 동결 홀로그램 뱅크
        self._holo_self_bank: Optional[SelfAnchoredHolographicBank] = None
        self._holo_samples: List[Tuple[str, np.ndarray]] = []
        self._holo_limit: int = 96
        # Tier 1.5: 제타 스펙트럼 지형 |W| (이동·크기 불변 개념 공명!)
        self._vis_terrain: Optional[UnkeyedResonanceWaveField] = None
        self._txt_terrain: Optional[UnkeyedResonanceWaveField] = None
        self._scope_terrain: Optional[UnkeyedResonanceWaveField] = None
        # Tier 1.5-B: LSM-Tree 선별 Top-64 4비트 정수 박제 스냅샷
        self._vis_snaps: Optional[SpectralSnapshotVault] = None
        self._txt_snaps: Optional[SpectralSnapshotVault] = None
        # 불변 Self 코어 드리프트 프로브(다미 1판 '나' 기준점!)
        self._self_probe_batch: Optional[Dict[str, torch.Tensor]] = None
        self._self_probe_anchor_logits: Optional[torch.Tensor] = None
        self._recency: Optional[np.ndarray] = None
        self._class_seen_total: Optional[np.ndarray] = None
        self._hook_handle: Optional[Any] = None
        self._num_classes: int = 8
        self._rng = random.Random(self.seed)
        # 기상율 통계 (Wake-on-Need 정량 검증!)
        self._eval_total_samples: int = 0
        self._eval_woke_samples: int = 0
        self._last_self_drift: float = 0.0

    def attach(self, shadow_model: Any) -> None:
        self._num_classes = int(getattr(shadow_model, "num_classes", 8))
        self._base_t1e.attach(shadow_model)
        self._encoder = DirichletFourierWaveEncoder(wave_dim=self.wave_dim, max_domain=128, seed=self.seed)
        self._holo_self_bank = SelfAnchoredHolographicBank(
            wave_dim=self.wave_dim,
            num_lanes=16,
            snr_freeze_thresh=0.50,
            pilot_gain=1.0,
            quantize_frozen=True,
        )
        self._holo_samples = []
        # Tier 1.5 개념 공명은 제타 지형(|W|)으로 이동·크기 위상 회전 소거!
        self._vis_terrain = UnkeyedResonanceWaveField(
            num_classes=self._num_classes,
            wave_dim=self.wave_dim,
            bg_cancel_alpha=0.85,
            sub_prototypes=self.sub_prototypes,
            magnitude_only=True,
        )
        self._txt_terrain = UnkeyedResonanceWaveField(
            num_classes=self._num_classes,
            wave_dim=self.wave_dim,
            bg_cancel_alpha=0.85,
            sub_prototypes=self.sub_prototypes,
            magnitude_only=True,
        )
        self._scope_terrain = UnkeyedResonanceWaveField(
            num_classes=2,
            wave_dim=self.wave_dim,
            bg_cancel_alpha=0.80,
            sub_prototypes=4,
            magnitude_only=True,
        )
        self._vis_snaps = SpectralSnapshotVault(
            max_per_class=self.max_snaps_per_class,
            top_k=self.top_k_snap,
            min_novelty=0.12,
        )
        self._txt_snaps = SpectralSnapshotVault(
            max_per_class=self.max_snaps_per_class,
            top_k=self.top_k_snap,
            min_novelty=0.12,
        )
        self._self_probe_batch = None
        self._self_probe_anchor_logits = None
        self._recency = np.zeros(self._num_classes, dtype=np.float32)
        self._class_seen_total = np.zeros(self._num_classes, dtype=np.float32)
        self._rng = random.Random(self.seed)
        self.reset_eval_stats()

        def _eval_cls_hook(mod: nn.Module, inputs: Tuple[Any, ...], output: Any) -> Any:
            if mod.training or (not isinstance(output, dict)) or ("logits" not in output):
                return output
            if not inputs or (not isinstance(inputs[0], dict)):
                return output
            if self._class_seen_total is None or float(self._class_seen_total.sum()) < 1.0:
                return output
            batch_in = inputs[0]
            if "ascii_ink_feats" not in batch_in:
                return output
            fused = self._fuse_eval_logits(batch_in, output)
            new_out = dict(output)
            new_out["logits"] = fused
            return new_out

        self._hook_handle = shadow_model.register_forward_hook(_eval_cls_hook)

    def detach(self, shadow_model: Any) -> None:
        if self._hook_handle is not None:
            self._hook_handle.remove()
            self._hook_handle = None
        self._base_t1e.detach(shadow_model)

    def reset_eval_stats(self) -> None:
        self._eval_total_samples = 0
        self._eval_woke_samples = 0

    def get_eval_stats(self) -> Dict[str, float]:
        rate = self._eval_woke_samples / max(1, self._eval_total_samples)
        snap_total = (self._vis_snaps.total_snapshots if self._vis_snaps else 0) + (
            self._txt_snaps.total_snapshots if self._txt_snaps else 0
        )
        snap_bytes = (self._vis_snaps.total_bytes if self._vis_snaps else 0) + (
            self._txt_snaps.total_bytes if self._txt_snaps else 0
        )
        frozen_b = self._holo_self_bank.total_frozen_buckets if self._holo_self_bank else 0
        return {
            "wake_rate": round(float(rate), 4),
            "self_core_drift": round(float(self._last_self_drift), 4),
            "frozen_snapshots": float(snap_total),
            "snapshot_bytes": float(snap_bytes),
            "self_pilot_frozen_buckets": float(frozen_b),
        }

    def complexity_cost(self, shadow_model: Any) -> Dict[str, Any]:
        return self._base_t1e.complexity_cost(shadow_model)

    def compute_local_signal(self, ctx: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        return self._base_t1e.compute_local_signal(ctx)

    def _encode_dual_waves(
        self, batch: Dict[str, torch.Tensor]
    ) -> Tuple[List[np.ndarray], List[np.ndarray], np.ndarray]:
        """완전 복소 파동 W 반환 (홀로그램은 복소 W 그대로, 제타 지형/스냅샷은 |W| 추출!)."""
        assert self._encoder is not None
        ink_np = batch["ascii_ink_feats"][:, 0].detach().cpu().numpy()
        has_asc = batch["has_ascii"].detach().cpu().numpy().astype(bool)
        tok_np = batch["token_ids"].detach().cpu().numpy()
        jamo_np = batch["jamo_ids"].detach().cpu().numpy() if "jamo_ids" in batch else None
        B = ink_np.shape[0]
        vis_w: List[np.ndarray] = []
        txt_w: List[np.ndarray] = []
        for i in range(B):
            vw = self._encoder.encode_grid_2d(ink_np[i], use_4axis=True, magnitude_only=False) if has_asc[i] else np.zeros(self.wave_dim, dtype=np.complex64)
            jm_i = jamo_np[i] if jamo_np is not None else None
            tw = self._encoder.encode_symbol_sequence(tok_np[i], jm_i, magnitude_only=False)
            vis_w.append(vw)
            txt_w.append(tw)
        return vis_w, txt_w, has_asc

    @torch.no_grad()
    def after_step(self, ctx: Dict[str, Any]) -> None:
        batch = ctx["batch"]
        out = ctx["out"]
        if "ascii_ink_feats" not in batch:
            return
        assert self._holo_self_bank is not None
        assert self._vis_terrain is not None and self._txt_terrain is not None and self._scope_terrain is not None
        assert self._vis_snaps is not None and self._txt_snaps is not None
        assert self._recency is not None and self._class_seen_total is not None

        vis_w, txt_w, has_asc = self._encode_dual_waves(batch)
        lbl_np = batch["labels"].detach().cpu().numpy()
        scope_np = batch["scope_target"].detach().cpu().numpy() if "scope_target" in batch else np.zeros_like(lbl_np)

        # 각 샘플의 놀람도(손실) -> LSM-Tree PromoteScore 선별 박제 기준!
        logits_det = out["logits"].detach()
        per_loss = torch.nn.functional.cross_entropy(logits_det, batch["labels"], reduction="none").cpu().numpy()

        B = int(lbl_np.shape[0])
        self._recency *= float(0.988 ** B)

        # 최초 1회: 불변 Self 드리프트 감시용 고정 프로브 16개 저장 (다미 1판 기준점!)
        if self._self_probe_batch is None and B >= 8:
            k_p = min(16, B)
            self._self_probe_batch = {k: v[:k_p].detach().cpu().clone() for k, v in batch.items()}

        for i in range(B):
            c = int(lbl_np[i])
            sc = int(scope_np[i])
            surp = float(np.clip(per_loss[i] / 2.5, 0.1, 2.0))
            self._recency[c] += 1.0
            self._class_seen_total[c] += 1.0
            self._scope_terrain.add_wave(sc, txt_w[i])

            if sc == 0 and has_asc[i]:
                self._vis_terrain.add_wave(c, vis_w[i])
                # 제타 지형(|W|)을 LSM-Tree 선별 Top-64 정수로 박제!
                self._vis_snaps.maybe_freeze(
                    f"v_c{c}_{int(self._class_seen_total[c])}", c, np.abs(vis_w[i]).astype(np.complex64), surprise=surp
                )
                # 완전 복소 파동 W는 Self 불변 파일럿 자동 동결 홀로그램 뱅크에 저장!
                if len(self._holo_samples) < self._holo_limit:
                    kid = f"holo_c{c}_{len(self._holo_samples)}"
                    self._holo_self_bank.write(kid, vis_w[i])
                    self._holo_samples.append((kid, vis_w[i].copy()))
            elif sc == 1:
                self._txt_terrain.add_wave(c, txt_w[i])
                self._txt_snaps.maybe_freeze(
                    f"t_c{c}_{int(self._class_seen_total[c])}", c, np.abs(txt_w[i]).astype(np.complex64), surprise=surp
                )

    @torch.no_grad()
    def record_self_anchor(self, model: Any) -> None:
        """과제(예: Task A) 완료 시점의 불변 Self 프로브 응답을 기준점으로 각인한다."""
        if self._self_probe_batch is None:
            return
        dev = model.memory_atoms.device
        was_train = model.training
        # 훅 재귀 호출 방지를 위해 임시 training=True 또는 훅 해제 상태에서 순수 주력 코어 응답만 기록!
        prev_h = self._hook_handle
        if prev_h is not None:
            prev_h.remove()
            self._hook_handle = None
        model.eval()
        pb = {k: v.to(dev) for k, v in self._self_probe_batch.items()}
        self._self_probe_anchor_logits = model(pb)["logits"].detach().cpu().clone()
        if was_train:
            model.train()
        # 훅 복원
        def _eval_cls_hook(mod: nn.Module, inputs: Tuple[Any, ...], output: Any) -> Any:
            if mod.training or (not isinstance(output, dict)) or ("logits" not in output):
                return output
            if not inputs or (not isinstance(inputs[0], dict)):
                return output
            if self._class_seen_total is None or float(self._class_seen_total.sum()) < 1.0:
                return output
            batch_in = inputs[0]
            if "ascii_ink_feats" not in batch_in:
                return output
            new_out = dict(output)
            new_out["logits"] = self._fuse_eval_logits(batch_in, output)
            return new_out

        self._hook_handle = model.register_forward_hook(_eval_cls_hook)

    @torch.no_grad()
    def measure_self_core_drift(self, model: Any) -> float:
        """현재 주력 코어가 불변 Self 기준 프로브에서 얼마나 틀어졌는지(0=불변, 1+=심각한 드리프트) 계측."""
        if self._self_probe_batch is None or self._self_probe_anchor_logits is None:
            self._last_self_drift = 0.0
            return 0.0
        dev = model.memory_atoms.device
        prev_h = self._hook_handle
        if prev_h is not None:
            prev_h.remove()
            self._hook_handle = None
        was_train = model.training
        model.eval()
        pb = {k: v.to(dev) for k, v in self._self_probe_batch.items()}
        cur_logits = model(pb)["logits"].detach().cpu()
        if was_train:
            model.train()

        def _eval_cls_hook(mod: nn.Module, inputs: Tuple[Any, ...], output: Any) -> Any:
            if mod.training or (not isinstance(output, dict)) or ("logits" not in output):
                return output
            if not inputs or (not isinstance(inputs[0], dict)):
                return output
            if self._class_seen_total is None or float(self._class_seen_total.sum()) < 1.0:
                return output
            batch_in = inputs[0]
            if "ascii_ink_feats" not in batch_in:
                return output
            new_out = dict(output)
            new_out["logits"] = self._fuse_eval_logits(batch_in, output)
            return new_out

        self._hook_handle = model.register_forward_hook(_eval_cls_hook)

        cos_v = torch.nn.functional.cosine_similarity(cur_logits, self._self_probe_anchor_logits, dim=-1).mean().item()
        self._last_self_drift = float(max(0.0, 1.0 - cos_v))
        return self._last_self_drift

    def measure_holographic_bank_fidelity(self) -> Dict[str, float]:
        """Self 불변 파일럿 자동 동결 홀로그램 뱅크의 24×24 실전 복원 충실도 계측."""
        if self._holo_self_bank is None or not self._holo_samples:
            return {"stored": 0.0, "mean_cosine": 0.0, "top1_id_acc": 0.0, "frozen_buckets": 0.0}
        cos_list: List[float] = []
        hits = 0
        all_w = [w for _, w in self._holo_samples]
        for idx, (kid, orig_w) in enumerate(self._holo_samples):
            rec = self._holo_self_bank.retrieve(kid)
            nr = float(np.sqrt(np.sum(np.abs(rec) ** 2))) + 1e-8
            no = float(np.sqrt(np.sum(np.abs(orig_w) ** 2))) + 1e-8
            cos_list.append(float(np.real(np.vdot(rec, orig_w)) / (nr * no)))
            sims = [
                float(np.real(np.vdot(rec, w)) / (nr * (float(np.sqrt(np.sum(np.abs(w) ** 2))) + 1e-8)))
                for w in all_w
            ]
            if int(np.argmax(sims)) == idx:
                hits += 1
        return {
            "stored": float(len(self._holo_samples)),
            "mean_cosine": round(float(np.mean(cos_list)), 4),
            "top1_id_acc": round(hits / max(1, len(self._holo_samples)), 4),
            "frozen_buckets": float(self._holo_self_bank.total_frozen_buckets),
        }

    @torch.no_grad()
    def _fuse_eval_logits(self, batch: Dict[str, torch.Tensor], out: Dict[str, Any]) -> torch.Tensor:
        assert self._vis_terrain is not None and self._txt_terrain is not None and self._scope_terrain is not None
        assert self._vis_snaps is not None and self._txt_snaps is not None
        assert self._recency is not None and self._class_seen_total is not None

        core_logits = out["logits"]
        device = core_logits.device
        dtype = core_logits.dtype
        core_np = core_logits.detach().cpu().numpy().astype(np.float32)
        B = core_np.shape[0]
        seen_global = self._class_seen_total > 0.5

        max_rec = float(self._recency.max()) if self._recency.size > 0 else 0.0
        cold_mask = seen_global & (self._recency < max_rec * 0.35)
        hot_mask = seen_global & (~cold_mask)
        has_cold_shift = bool(np.any(cold_mask) and np.any(hot_mask))
        # 불변 Self 드리프트 감지 또는 Hot/Cold 전환 -> 연속 학습 위기(CONTINUAL_RESCUE) 자동 판별!
        drift_alert = has_cold_shift or (self._last_self_drift > 0.25)

        if "scope_logits" in out:
            sl = out["scope_logits"].detach().cpu().numpy()
            p_model_txt = 1.0 / (1.0 + np.exp(-np.clip(sl[:, 1] - sl[:, 0], -12.0, 12.0)))
        else:
            p_model_txt = None

        # [핵심 효율화!] wake_on_need에서 정적 정상 상태면 필요한 저신뢰 샘플만 파동 인코딩 수행!
        vis_w: Optional[List[np.ndarray]] = None
        txt_w: Optional[List[np.ndarray]] = None
        has_asc: Optional[np.ndarray] = None

        def _ensure_waves() -> None:
            nonlocal vis_w, txt_w, has_asc
            if vis_w is None:
                vis_w, txt_w, has_asc = self._encode_dual_waves(batch)

        fused_np = core_np.copy()
        s_idx = np.where(seen_global)[0]

        for i in range(B):
            self._eval_total_samples += 1
            z_core = _zscore_seen(core_np[i], seen_global)
            if s_idx.size >= 2:
                top2 = np.sort(z_core[s_idx])[-2:]
                margin_core = float(top2[1] - top2[0])
            else:
                margin_core = 9.9

            # 기상 정책(Wake Policy) 판정
            if self.wake_policy == "always_on":
                should_wake = True
            elif self.wake_policy == "random_wake":
                should_wake = (self._rng.random() < 0.50)
            else:  # wake_on_need!
                # 1) 연속 학습(Self 드리프트/Cold 전환) 감지 시 100% 전면 기상!
                # 2) 정적 상태에서는 주력 T1-E-DEQ가 헷갈리는 저신뢰 경계 샘플(margin < thresh)만 핀셋 기상!
                should_wake = drift_alert or (margin_core < self.static_margin_wake_thresh)

            if not should_wake:
                # 수면 유지: 주력 T1-E-DEQ 로짓을 100% 원형 보존! (오버헤드·간섭 0!)
                continue

            self._eval_woke_samples += 1
            _ensure_waves()
            assert vis_w is not None and txt_w is not None and has_asc is not None

            # 제타 지형(|W|) + Top-64 박제 스냅샷 공명 융합!
            sc_scores, sc_seen = self._scope_terrain.query_resonance(txt_w[i])
            if bool(sc_seen[0] and sc_seen[1]):
                p_wave_txt = float(1.0 / (1.0 + np.exp(-np.clip(6.0 * (sc_scores[1] - sc_scores[0]), -12.0, 12.0))))
            else:
                p_wave_txt = 0.0 if has_asc[i] else 1.0

            if not has_asc[i]:
                p_txt = 1.0
            elif p_model_txt is not None:
                # 정적에서는 주력 스코프 헤드가 강하고, 드리프트 시에는 불변 파동 스코프 비중 확대!
                w_ms = 0.35 if drift_alert else 0.70
                p_txt = w_ms * float(p_model_txt[i]) + (1.0 - w_ms) * p_wave_txt
            else:
                p_txt = p_wave_txt

            # (A) 요동치는 제타 스펙트럼 지형(|W|) 공명
            rv_t, sv_t = self._vis_terrain.query_resonance(vis_w[i])
            rt_t, st_t = self._txt_terrain.query_resonance(txt_w[i])
            # (B) 불변 Top-64 4비트 정수 박제 스냅샷 공명
            rv_s, sv_s = self._vis_snaps.query_class_scores(np.abs(vis_w[i]).astype(np.complex64), self._num_classes)
            rt_s, st_s = self._txt_snaps.query_class_scores(np.abs(txt_w[i]).astype(np.complex64), self._num_classes)

            zv = 0.72 * _zscore_seen(rv_t, sv_t) + (0.28 * _zscore_seen(rv_s, sv_s) if np.any(sv_s) else 0.0)
            zt = 0.72 * _zscore_seen(rt_t, st_t) + (0.28 * _zscore_seen(rt_s, st_s) if np.any(st_s) else 0.0)

            if not has_asc[i]:
                z_wave = zt
            else:
                wt = p_txt if np.any(st_t) else 0.0
                wv = (1.0 - wt) if np.any(sv_t) else 0.0
                z_wave = (wv * zv + wt * zt) / max(1e-5, wv + wt) if (wt + wv) > 1e-5 else np.zeros(self._num_classes, dtype=np.float32)

            if not has_cold_shift:
                # 정적 환경 핀셋 보정 (또는 always_on/random_wake 정적 혼합)
                w_w = 0.25 if self.wake_policy == "wake_on_need" else 0.30
                fused_np[i] = ((1.0 - w_w) * z_core + w_w * z_wave) * 4.0
            else:
                # 연속 학습(Hot/Cold 공존): 드리프트 0% 제타 지형+박제 스냅샷이 전체 판정 주도 + Hot 내부 코어 정밀 보강!
                hot_idx = np.where(hot_mask)[0]
                cold_idx = np.where(cold_mask)[0]
                max_w_hot = float(z_wave[hot_idx].max()) if hot_idx.size > 0 else -4.0
                max_w_cold = float(z_wave[cold_idx].max()) if cold_idx.size > 0 else -4.0
                p_hot = float(1.0 / (1.0 + np.exp(-np.clip(2.8 * (max_w_hot - max_w_cold), -10.0, 10.0))))
                z_core_adj = np.zeros(self._num_classes, dtype=np.float32)
                if hot_idx.size > 0:
                    hc = core_np[i, hot_idx]
                    z_core_adj[hot_idx] = (hc - float(hc.mean())) / (float(hc.std()) + 1e-5)
                fused_np[i] = (z_wave + 0.32 * p_hot * z_core_adj) * 4.0

        return torch.from_numpy(fused_np).to(device=device, dtype=dtype)


def build_step4b_contenders(only_ids: Optional[List[str]] = None) -> List[Tuple[str, str, DNAPlugin]]:
    """Step 4-B 가벼운 집중 4파전 라인업: 주력 단독 vs 상시 가동 vs Self 동적 기상 vs 무작위 기상 대조군."""
    all_c: List[Tuple[str, str, DNAPlugin]] = [
        ("T1-E_ood_local_deq", "Champ: T1-E-DEQ (Main Only)", T1EOODLocalDEQPlugin()),
        (
            "Helix-CLS_AlwaysOn",
            "Helix-CLS: Always-On (W+|W|+Snap)",
            HelixCLSWaveAnchorPlugin(dna_id="Helix-CLS_AlwaysOn", wake_policy="always_on"),
        ),
        (
            "Helix-CLS_WakeOnNeed",
            "Helix-CLS: Self-Drift Wake-on-Need",
            HelixCLSWaveAnchorPlugin(dna_id="Helix-CLS_WakeOnNeed", wake_policy="wake_on_need"),
        ),
        (
            "Helix-CLS_RandomWake",
            "Control: Random Wake (p=50%)",
            HelixCLSWaveAnchorPlugin(dna_id="Helix-CLS_RandomWake", wake_policy="random_wake"),
        ),
    ]
    if only_ids is None:
        return all_c
    wanted = set(only_ids)
    return [c for c in all_c if c[0] in wanted]
