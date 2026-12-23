"""G1-Wave 복소 파동 기억 실전 DNA 플러그인 (주력 코어 + 파동 보조·보정 기억 + 수면 결합).

코어(`CoordSpaceModel`) 본체 수정 0줄 — `DNAPlugin` + 가역적 forward hook으로만 장착한다.

6파전 공정 비교 라인업:
  1. `T1-E_ood_local_deq`       : 현 챔피언 단독 (기준선)
  2. `T2-D_two_phase_sleep_marker`: Step 3 연속학습 우승자 (기준선)
  3. `G1-Wave_pure_0bp`         : 신경망 학습 0% — 순수 4축 네모로직 + 디리클레/푸리에 복소 파동 공명 단독
  4. `T1-E_plus_G1-Wave`        : 주력(`T1-E-DEQ`) + 보조·보정(`G1-Wave` 0-BP 복소 파동 기억, 수면 없음)
  5. `T1-E_plus_G1-Wave_Sleep`  : 3중 통합(`T1-E-DEQ` + `G1-Wave` 파동 기억 + `T2-D` 수면 응고화)
  6. `T1-E_plus_G1-Wave_NoPhase`: [함정 2 애블레이션] 위상을 버리고 3D 높이 지형(|W|)만 저장한 대조군

포렌식 정직성 규율:
  - 추론(eval) 시 테스트 배치의 `labels`나 `scope_target`을 절대 보지 않음 (0% 누수!).
  - `G1-Wave` 갱신은 전부 `@torch.no_grad()` (0% 역전파).
  - Task A / Task B 경계에 외부 Task ID를 주입하지 않음 — 각 클래스의 자연 감쇄 `recency`만으로
    Hot(최근 활성) vs Cold(장기 파동 보존)를 자동 판별.
"""

from __future__ import annotations

import copy
import random
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .plugins_t1 import T1EOODLocalDEQPlugin
from .plugins_t2 import T2DTwoPhaseSleepPlugin
from .schema import DNASlot
from .slots import DNAPlugin
from .wave_memory import (
    DirichletFourierWaveEncoder,
    KeyedHolographicWaveBank,
    UnkeyedResonanceWaveField,
)


def _zscore_seen(vals: np.ndarray, seen_mask: np.ndarray) -> np.ndarray:
    out = np.full_like(vals, -4.0, dtype=np.float32)
    idx = np.where(seen_mask)[0]
    if idx.size == 0:
        return out
    sub = vals[idx]
    mu = float(sub.mean())
    sd = float(sub.std())
    if sd < 1e-5:
        out[idx] = 0.0
    else:
        out[idx] = (sub - mu) / sd
    return out


class G1WaveMemoryPlugin(DNAPlugin):
    """4축 네모로직 + 유한 디리클레/푸리에 복소 파동 보조·보정 기억 플러그인.

    모드 옵션:
      - `pure_wave_only=True` : 신경망 가중치를 전혀 학습하지 않고(0% BP!) 순수 파동장만으로 분류.
      - `use_sleep=True`      : `T1-E-DEQ` 주력 코어 + `G1-Wave` 파동 기억 + `T2-D` 수면 응고화 결합.
      - `magnitude_only=True` : [함정 2 대조군] 복소 위상을 버리고 크기 지형(|W|)만 저장.
    """

    dna_id = "T1-E_plus_G1-Wave"
    slot = DNASlot.MEMORY_GEOMETRY
    code_complexity_lines = 130
    expect_firewall = True
    expect_engine_zero_bp = False

    def __init__(
        self,
        dna_id: str = "T1-E_plus_G1-Wave",
        wave_dim: int = 256,
        sub_prototypes: int = 6,
        bg_cancel_alpha: float = 0.85,
        pure_wave_only: bool = False,
        use_sleep: bool = False,
        magnitude_only: bool = False,
        static_wave_weight: float = 0.24,
        continual_wave_weight: float = 0.68,
        seed: int = 42,
    ) -> None:
        self.dna_id = dna_id
        self.wave_dim = int(wave_dim)
        self.sub_prototypes = int(sub_prototypes)
        self.bg_cancel_alpha = float(bg_cancel_alpha)
        self.pure_wave_only = bool(pure_wave_only)
        self.use_sleep = bool(use_sleep)
        self.magnitude_only = bool(magnitude_only)
        self.static_wave_weight = float(static_wave_weight)
        self.continual_wave_weight = float(continual_wave_weight)
        self.seed = int(seed)
        self.expect_engine_zero_bp = bool(pure_wave_only)

        self._base_t1e = T1EOODLocalDEQPlugin()
        self._sleep_helper: Optional[T2DTwoPhaseSleepPlugin] = None
        self._encoder: Optional[DirichletFourierWaveEncoder] = None
        self._vis_field: Optional[UnkeyedResonanceWaveField] = None
        self._txt_field: Optional[UnkeyedResonanceWaveField] = None
        self._scope_field: Optional[UnkeyedResonanceWaveField] = None
        self._holo_bank: Optional[KeyedHolographicWaveBank] = None
        self._holo_samples: List[Tuple[str, np.ndarray]] = []
        self._recency: Optional[np.ndarray] = None
        self._class_seen_total: Optional[np.ndarray] = None
        self._hook_handle: Optional[Any] = None
        self._num_classes: int = 8
        self._prev_req_grad: List[Tuple[nn.Parameter, bool]] = []
        self._holo_limit: int = 48

    def attach(self, shadow_model: Any) -> None:
        self._num_classes = int(getattr(shadow_model, "num_classes", 8))
        self._encoder = DirichletFourierWaveEncoder(wave_dim=self.wave_dim, max_domain=128, seed=self.seed)
        self._vis_field = UnkeyedResonanceWaveField(
            num_classes=self._num_classes,
            wave_dim=self.wave_dim,
            bg_cancel_alpha=self.bg_cancel_alpha,
            sub_prototypes=self.sub_prototypes,
            magnitude_only=self.magnitude_only,
        )
        self._txt_field = UnkeyedResonanceWaveField(
            num_classes=self._num_classes,
            wave_dim=self.wave_dim,
            bg_cancel_alpha=self.bg_cancel_alpha,
            sub_prototypes=self.sub_prototypes,
            magnitude_only=self.magnitude_only,
        )
        self._scope_field = UnkeyedResonanceWaveField(
            num_classes=2,
            wave_dim=self.wave_dim,
            bg_cancel_alpha=0.80,
            sub_prototypes=4,
            magnitude_only=self.magnitude_only,
        )
        self._holo_bank = KeyedHolographicWaveBank(
            wave_dim=self.wave_dim,
            num_buckets=16,
            magnitude_only=self.magnitude_only,
        )
        self._holo_samples = []
        self._recency = np.zeros(self._num_classes, dtype=np.float32)
        self._class_seen_total = np.zeros(self._num_classes, dtype=np.float32)
        self._prev_req_grad = []

        if self.pure_wave_only:
            # 신경망 본체 0% 역전파: eqprop_0bp 방화벽 + 전 파라미터 동결 (순수 파동장 실력 계측!)
            shadow_model.set_feedback_mode("eqprop_0bp")
            for p in shadow_model.parameters():
                self._prev_req_grad.append((p, bool(p.requires_grad)))
                p.requires_grad_(False)
        else:
            # 주력 코어: T1-E-DEQ 현 챔피언 그대로 장착!
            self._base_t1e.attach(shadow_model)
            if self.use_sleep:
                self._sleep_helper = T2DTwoPhaseSleepPlugin(
                    max_markers=192,
                    sleep_steps=8,
                    sleep_batch=32,
                    sleep_lr=1.8e-3,
                    elastic_anchor_w=2.5e-2,
                )
                # 주의: T1-E-DEQ는 각성기 온라인 학습을 유지하고, 수면 슬롯(이정표+탄성 앵커)만 대여!
                self._sleep_helper._markers_by_class.clear()
                self._sleep_helper._anchor_weights = None
                self._sleep_helper._sleep_opt = None
                self._sleep_helper._inner_t1e = self._base_t1e
                self._sleep_helper._rng = random.Random(self.seed)

        # 가역적 추론 훅: eval() 시에만 주력 코어 로짓에 0-BP 복소 파동 공명 보정 결합!
        def _eval_wave_hook(mod: nn.Module, inputs: Tuple[Any, ...], output: Any) -> Any:
            if mod.training or (not isinstance(output, dict)) or ("logits" not in output):
                return output
            if not inputs or (not isinstance(inputs[0], dict)):
                return output
            if self._class_seen_total is None or float(self._class_seen_total.sum()) < 1.0:
                return output
            batch_in = inputs[0]
            if "ascii_ink_feats" not in batch_in:
                return output
            fused_logits = self._fuse_eval_logits(batch_in, output)
            new_out = dict(output)
            new_out["logits"] = fused_logits
            return new_out

        self._hook_handle = shadow_model.register_forward_hook(_eval_wave_hook)

    def detach(self, shadow_model: Any) -> None:
        if self._hook_handle is not None:
            self._hook_handle.remove()
            self._hook_handle = None
        if self.pure_wave_only:
            for p, rq in self._prev_req_grad:
                p.requires_grad_(rq)
            self._prev_req_grad.clear()
        else:
            self._base_t1e.detach(shadow_model)
        self._sleep_helper = None

    def complexity_cost(self, shadow_model: Any) -> Dict[str, Any]:
        if self.pure_wave_only:
            return {"extra_params": 0, "code_complexity_lines": self.code_complexity_lines}
        return self._base_t1e.complexity_cost(shadow_model)

    def compute_local_signal(self, ctx: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if self.pure_wave_only:
            return None
        return self._base_t1e.compute_local_signal(ctx)

    def _encode_batch_waves(
        self, batch: Dict[str, torch.Tensor]
    ) -> Tuple[List[np.ndarray], List[np.ndarray], np.ndarray]:
        assert self._encoder is not None
        ink_np = batch["ascii_ink_feats"][:, 0].detach().cpu().numpy()  # (B, 24, 24) 순수 점유율(기호 불변!)
        has_asc = batch["has_ascii"].detach().cpu().numpy().astype(bool)
        tok_np = batch["token_ids"].detach().cpu().numpy()
        jamo_np = batch["jamo_ids"].detach().cpu().numpy() if "jamo_ids" in batch else None
        B = ink_np.shape[0]
        vis_waves: List[np.ndarray] = []
        txt_waves: List[np.ndarray] = []
        for i in range(B):
            if has_asc[i]:
                vw = self._encoder.encode_grid_2d(ink_np[i], use_4axis=True, magnitude_only=self.magnitude_only)
            else:
                vw = np.zeros(self.wave_dim, dtype=np.complex64)
            jm_i = jamo_np[i] if jamo_np is not None else None
            tw = self._encoder.encode_symbol_sequence(tok_np[i], jm_i, magnitude_only=self.magnitude_only)
            vis_waves.append(vw)
            txt_waves.append(tw)
        return vis_waves, txt_waves, has_asc

    @torch.no_grad()
    def after_step(self, ctx: Dict[str, Any]) -> None:
        """0% 역전파 복소 파동 중첩 기록 (+ 선택적 수면 이정표 태깅)."""
        batch = ctx["batch"]
        if "ascii_ink_feats" not in batch:
            return
        assert self._vis_field is not None and self._txt_field is not None
        assert self._scope_field is not None and self._holo_bank is not None
        assert self._recency is not None and self._class_seen_total is not None

        vis_waves, txt_waves, has_asc = self._encode_batch_waves(batch)
        lbl_np = batch["labels"].detach().cpu().numpy()
        scope_np = batch["scope_target"].detach().cpu().numpy() if "scope_target" in batch else np.zeros_like(lbl_np)

        # 자연 감쇄(샘플 수 비례)로 최근 활성(Hot) vs 과거 장기 보존(Cold) 구분 (외부 Task ID 0%!)
        B = int(lbl_np.shape[0])
        self._recency *= float(0.988 ** B)
        for i in range(B):
            c = int(lbl_np[i])
            sc = int(scope_np[i])
            self._recency[c] += 1.0
            self._class_seen_total[c] += 1.0
            self._scope_field.add_wave(sc, txt_waves[i])

            if sc == 0 and has_asc[i]:
                self._vis_field.add_wave(c, vis_waves[i])
                if len(self._holo_samples) < self._holo_limit:
                    kid = f"vis_c{c}_{len(self._holo_samples)}"
                    self._holo_bank.write(kid, vis_waves[i])
                    self._holo_samples.append((kid, vis_waves[i].copy()))
            elif sc == 1:
                self._txt_field.add_wave(c, txt_waves[i])
            else:
                if has_asc[i]:
                    self._vis_field.add_wave(c, vis_waves[i])
                self._txt_field.add_wave(c, txt_waves[i])

        if self.use_sleep and self._sleep_helper is not None:
            self._sleep_helper.after_step(ctx)

    def lock_task_anchor(self, model: Any) -> None:
        if self.use_sleep and self._sleep_helper is not None:
            self._sleep_helper.lock_task_anchor(model)

    def slow_consolidate(self, ctx: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if not (self.use_sleep and self._sleep_helper is not None):
            return None
        # T1-E-DEQ 주력 코어 + T2-D 수면 응고화 결합 (각성기 모드를 local_pc로 유지하면서 수면 재생!)
        return self._sleep_helper.slow_consolidate(ctx)

    def measure_holographic_bank_fidelity(self) -> Dict[str, float]:
        """실제 Task S 24×24 기하 파동이 DG 16버킷 위상키 홀로그램에서 얼마나 정확히 복원되는지 계측."""
        if self._holo_bank is None or not self._holo_samples:
            return {"stored": 0.0, "mean_cosine": 0.0, "top1_id_acc": 0.0}
        cos_list: List[float] = []
        hits = 0
        all_waves = [w for _, w in self._holo_samples]
        for idx, (kid, orig_w) in enumerate(self._holo_samples):
            rec = self._holo_bank.retrieve(kid).recovered_wave
            n_r = float(np.sqrt(np.sum(np.abs(rec) ** 2))) + 1e-8
            n_o = float(np.sqrt(np.sum(np.abs(orig_w) ** 2))) + 1e-8
            cos_v = float(np.real(np.vdot(rec, orig_w)) / (n_r * n_o))
            cos_list.append(cos_v)
            # 저장된 모든 파동 중 원본을 1등으로 정확히 지목하는지 검증
            sims = [float(np.real(np.vdot(rec, w)) / (n_r * (float(np.sqrt(np.sum(np.abs(w) ** 2))) + 1e-8))) for w in all_waves]
            if int(np.argmax(sims)) == idx:
                hits += 1
        return {
            "stored": float(len(self._holo_samples)),
            "mean_cosine": round(float(np.mean(cos_list)), 4),
            "top1_id_acc": round(hits / max(1, len(self._holo_samples)), 4),
        }

    @torch.no_grad()
    def _fuse_eval_logits(self, batch: Dict[str, torch.Tensor], out: Dict[str, Any]) -> torch.Tensor:
        """0% 라벨/스코프 누수: 오직 입력 파동 + 모델 자체 예측만으로 공명 로짓을 산출·결합한다."""
        assert self._vis_field is not None and self._txt_field is not None
        assert self._scope_field is not None and self._recency is not None and self._class_seen_total is not None

        core_logits = out["logits"]
        device = core_logits.device
        dtype = core_logits.dtype
        core_np = core_logits.detach().cpu().numpy().astype(np.float32)

        vis_waves, txt_waves, has_asc = self._encode_batch_waves(batch)
        B = core_np.shape[0]
        seen_global = self._class_seen_total > 0.5

        # Hot(최근 학습) vs Cold(오래전 파동 저장) 자동 감지 (외부 Task ID 0%!)
        max_rec = float(self._recency.max()) if self._recency.size > 0 else 0.0
        cold_mask = seen_global & (self._recency < max_rec * 0.35)
        hot_mask = seen_global & (~cold_mask)
        has_cold_shift = bool(np.any(cold_mask) and np.any(hot_mask))

        # 모델 자신의 scope_logits (추론 시 모델 예측만 사용, scope_target 절대 미참조!)
        if "scope_logits" in out and (not self.pure_wave_only):
            sl = out["scope_logits"].detach().cpu().numpy()
            p_model_txt = 1.0 / (1.0 + np.exp(-np.clip(sl[:, 1] - sl[:, 0], -12.0, 12.0)))
        else:
            p_model_txt = None

        fused_np = np.zeros_like(core_np)
        for i in range(B):
            sc_scores, sc_seen = self._scope_field.query_resonance(txt_waves[i])
            if bool(sc_seen[0] and sc_seen[1]):
                p_wave_txt = float(1.0 / (1.0 + np.exp(-np.clip(6.0 * (sc_scores[1] - sc_scores[0]), -12.0, 12.0))))
            else:
                p_wave_txt = 0.0 if has_asc[i] else 1.0

            if not has_asc[i]:
                p_txt = 1.0
            elif p_model_txt is not None:
                # 연속 학습으로 모델 스코프 헤드가 흔들릴 때도 파동 스코프 공명이 안정 보정!
                p_txt = 0.45 * float(p_model_txt[i]) + 0.55 * p_wave_txt
            else:
                p_txt = p_wave_txt

            r_vis, seen_v = self._vis_field.query_resonance(vis_waves[i])
            r_txt, seen_t = self._txt_field.query_resonance(txt_waves[i])
            z_v = _zscore_seen(r_vis, seen_v)
            z_t = _zscore_seen(r_txt, seen_t)

            if not has_asc[i]:
                z_wave = z_t
            else:
                # 관측 모달별 안전 혼합
                w_t = p_txt if np.any(seen_t) else 0.0
                w_v = (1.0 - w_t) if np.any(seen_v) else 0.0
                if w_t + w_v < 1e-5:
                    z_wave = np.zeros(self._num_classes, dtype=np.float32)
                else:
                    z_wave = (w_v * z_v + w_t * z_t) / (w_v + w_t)

            if self.pure_wave_only:
                fused_np[i] = z_wave * 4.0
                continue

            if not has_cold_shift:
                # 정적 과제 (모든 클래스가 Hot): 주력 코어 + 파동 보조 보정 (공명 마진 적응형 결합!)
                z_core = _zscore_seen(core_np[i], seen_global)
                # 각 스트림의 top1-top2 마진 비교: 주력 코어가 불확실할수록 파동 기억이 자연스럽게 보정 비중 확대
                s_idx = np.where(seen_global)[0]
                if s_idx.size >= 2:
                    c_top2 = np.sort(z_core[s_idx])[-2:]
                    w_top2 = np.sort(z_wave[s_idx])[-2:]
                    m_core = float(c_top2[1] - c_top2[0])
                    m_wave = float(w_top2[1] - w_top2[0])
                    w_dyn = self.static_wave_weight + 0.25 * (m_wave - m_core) / (m_wave + m_core + 1.0)
                    w_w = float(np.clip(w_dyn, 0.15, 0.65))
                else:
                    w_w = self.static_wave_weight
                fused_np[i] = ((1.0 - w_w) * z_core + w_w * z_wave) * 4.0
            else:
                # 연속 학습 (Hot vs Cold 공존 자동 감지!):
                hot_idx = np.where(hot_mask)[0]
                cold_idx = np.where(cold_mask)[0]
                if self.use_sleep:
                    # 수면 응고화가 주력 코어의 Cold 지식도 살려 놓았으므로 코어와 파동을 균형 결합!
                    z_core = _zscore_seen(core_np[i], seen_global)
                    fused_np[i] = (0.45 * z_core + 0.55 * z_wave) * 4.0
                else:
                    # 수면 없는 온라인 T1-E-DEQ는 Hot 내부 분별력은 강하지만 Cold 로짓이 파괴되어 있음.
                    # 드리프트 0%인 파동장(z_wave)의 Hot vs Cold 최대 공명 차이로 p_hot 게이트를 산출해
                    # Cold 샘플에 대한 Hot 편향 간섭을 차단하고, Hot 샘플에는 주력 코어 정밀도를 주입!
                    max_w_hot = float(z_wave[hot_idx].max()) if hot_idx.size > 0 else -4.0
                    max_w_cold = float(z_wave[cold_idx].max()) if cold_idx.size > 0 else -4.0
                    p_hot = float(1.0 / (1.0 + np.exp(-np.clip(2.8 * (max_w_hot - max_w_cold), -10.0, 10.0))))
                    z_core_adj = np.zeros(self._num_classes, dtype=np.float32)
                    if hot_idx.size > 0:
                        hc = core_np[i, hot_idx]
                        z_core_adj[hot_idx] = (hc - float(hc.mean())) / (float(hc.std()) + 1e-5)
                    # p_hot이 높을수록 Hot 내부 주력 코어 보정 반영, 낮을수록 순수 파동 공명으로 Cold 보호!
                    core_gain = (1.0 - self.continual_wave_weight) * p_hot
                    fused_np[i] = (z_wave + core_gain * z_core_adj) * 4.0

        return torch.from_numpy(fused_np).to(device=device, dtype=dtype)


def build_g1_wave_contenders(only_ids: Optional[List[str]] = None) -> List[Tuple[str, str, DNAPlugin]]:
    """안 1 (G1-Wave 복소 파동 기억 실전 검증) 6파전 공식 라인업."""
    all_c: List[Tuple[str, str, DNAPlugin]] = [
        ("T1-E_ood_local_deq", "Champ: T1-E-DEQ (Main Only)", T1EOODLocalDEQPlugin()),
        ("T2-D_two_phase_sleep_marker", "T2-D: Wake0BP+Sleep (Step3 Win)", T2DTwoPhaseSleepPlugin()),
        (
            "G1-Wave_pure_0bp",
            "G1-Wave: Pure Complex Wave (0% BP)",
            G1WaveMemoryPlugin(dna_id="G1-Wave_pure_0bp", pure_wave_only=True),
        ),
        (
            "T1-E_plus_G1-Wave",
            "Main(T1-E) + Aux(G1-Wave 0BP)",
            G1WaveMemoryPlugin(dna_id="T1-E_plus_G1-Wave", pure_wave_only=False, use_sleep=False),
        ),
        (
            "T1-E_plus_G1-Wave_Sleep",
            "Helix-CLS: T1-E + G1-Wave + Sleep",
            G1WaveMemoryPlugin(dna_id="T1-E_plus_G1-Wave_Sleep", pure_wave_only=False, use_sleep=True),
        ),
        (
            "T1-E_plus_G1-Wave_NoPhase",
            "Ablation: T1-E + |W| Terrain (No Phase)",
            G1WaveMemoryPlugin(
                dna_id="T1-E_plus_G1-Wave_NoPhase",
                pure_wave_only=False,
                use_sleep=False,
                magnitude_only=True,
            ),
        ),
    ]
    if only_ids is None:
        return all_c
    wanted = set(only_ids)
    return [c for c in all_c if c[0] in wanted]
