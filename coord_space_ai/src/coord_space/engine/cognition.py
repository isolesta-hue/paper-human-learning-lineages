"""Helix Phase 4.5-C (v5.3-Cognition): 다미 1판 "생각·기억 운용 & 지능 행위" 실행 제어 모듈.

다미 1판(recursive-improvement-experiment, DAMI_IDEAS.md)의 실증 지능 운용 원리를
어텐션 0% 순수 파동장 + 143b 해마 기억 코어 위에 얇고 투명하게 통합합니다:
  1. D165 감정 = 모드 동기 층 + D59 고요 모드 + #83 모드 히스테리시스:
     - 내부 계기판 3종 [놀람(Surprise), 학습 진전(Progress), 지루함(Boredom)]으로
       EXPLORE(탐색) / PROTECT(지키기, 발견 98·104) / REVIEW(복습·자가수정) / QUIET(D59 고요) 전환.
     - DNA 고정 문턱 기준선(0.78/0.58)을 표류시키지 않고 안전 유계(±0.10) 안에서만 조절!
  2. D60 출처 신뢰 로직 (SourceTrustLedger):
     - 외부 피드백으로만 출처별 신뢰도를 비대칭 갱신(상승은 느리게, 배신/오류 하락은 빠르게; 자기 검증 금지!).
  3. D193 겸손 출력 / 확신 말하기 (ConfidenceHedger):
     - 해마 NMDA 키 증거(top_sim vs b_key) × 칼만 인출 선명도 × 출력 확신도로
       알고 있는 사실은 단호히 답하고, 모르는/취소된 개체는 환각 대신 '모름(ABSTAIN)'을 선택!
  4. Module A / B / C 자가복습·피드백 수정 & D169 래칫 불변성 감사:
     - Module A(기초 자모 쿼크·조합기)를 바이트 단위로 완전 동결(max_diff == 0.0)하고,
       Module B(해마 조합·판독)만 수면 복습(CLS Replay) + Module C(D169 래칫 커밋/롤백)로 자가 수정!
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn


@dataclass
class EmotionModeState:
    """단일 시점의 D165 감정=모드 계기판 및 제어 손잡이 스냅샷."""

    step: int
    surprise: float
    progress: float
    boredom: float
    mode: str                 # "EXPLORE" | "PROTECT" | "REVIEW" | "QUIET"
    mode_entry_offset: float  # DNA 고정 문턱에 더하는 안전 유계 오프셋 [-0.10, +0.10]
    lr_mult: float            # Module B 자가복습 학습률 배율
    ratchet_strict: bool      # D169 래칫 엄격 보호 여부
    dwell_count: int          # 현재 모드 유지 회차 (히스테리시스 계수)

    def to_dict(self) -> Dict[str, object]:
        return {
            "step": self.step,
            "surprise": round(self.surprise, 4),
            "progress": round(self.progress, 4),
            "boredom": round(self.boredom, 4),
            "mode": self.mode,
            "mode_entry_offset": round(self.mode_entry_offset, 4),
            "lr_mult": round(self.lr_mult, 4),
            "ratchet_strict": self.ratchet_strict,
            "dwell_count": self.dwell_count,
        }


class EmotionModeController:
    """다미 1판 D165 감정=모드 동기 층 (놀람 · 학습 진전 · 지루함 -> 4모드 히스테리시스 제어).

    다미 1판 3대 실증 교훈 준수:
      1) 호기심/동기는 단순 '새로움(잡음)'이 아니라 '학습 진전(오차 감소 기울기)'으로 측정.
      2) 모드는 매 턴 흔들리지 않고 최소 min_dwell 회차 유지(#83 / 발견 104 히스테리시스!).
      3) DNA 기준 문턱은 절대 덮어쓰지 않고 ±0.08 범위 내의 안전한 모드 오프셋만 출력.
    """

    MODE_DIAL: Dict[str, Tuple[float, float, bool]] = {
        # mode: (mode_entry_offset, lr_mult, ratchet_strict)
        "EXPLORE": (-0.08, 1.00, False),  # 놀람+진전: 새 사실 개방적 수용 + 활발한 학습
        "REVIEW": (-0.04, 0.75, True),    # 높은 놀람+정체: 해마 오답 집중 복습 + 래칫 보호
        "PROTECT": (+0.08, 0.35, True),   # 숙달 안정(발견 98·104): 엄격 잡담 차단 + 기억 굳히기
        "QUIET": (+0.04, 0.00, True),     # D59 고요 모드: 지루함/과열 시 생각 사슬 끊고 Self 복귀
    }

    def __init__(self, min_dwell: int = 2, init_mode: str = "EXPLORE") -> None:
        self.min_dwell = max(1, int(min_dwell))
        self.mode: str = init_mode if init_mode in self.MODE_DIAL else "EXPLORE"
        self.dwell_count: int = 0
        self.step_idx: int = 0
        self.boredom: float = 0.0
        self._score_hist: List[float] = []
        self._history: List[EmotionModeState] = []

    def step(self, surprise: float, performance_score: float) -> EmotionModeState:
        """외부 정답 라벨이 아닌 내부 놀람/성과 지표로 감정 모드를 갱신한다."""
        self.step_idx += 1
        surp = max(0.0, min(1.0, float(surprise)))
        score = max(0.0, min(1.0, float(performance_score)))

        if not self._score_hist:
            progress = 0.05 if surp > 0.25 else 0.0
        else:
            prev_window = self._score_hist[-2:]
            prev_mean = sum(prev_window) / float(len(prev_window))
            progress = max(-1.0, min(1.0, score - prev_mean))
        self._score_hist.append(score)

        # 지루함(Boredom): 놀람도 적고 진전도 멈추면 안에서 스스로 누적 -> QUIET / 탐색 전환 방아쇠!
        if surp < 0.22 and abs(progress) < 0.025:
            self.boredom = min(1.0, self.boredom + 0.35)
        else:
            self.boredom = max(0.0, self.boredom * 0.55)

        # 목표 모드 판정
        if self.boredom >= 0.68:
            desired = "QUIET"
        elif surp >= 0.28 and progress <= 0.025:
            desired = "REVIEW"
        elif surp >= 0.24 and progress > 0.025:
            desired = "EXPLORE"
        else:
            desired = "PROTECT"

        # 발견 104 히스테리시스: 최소 체류 회차(min_dwell)를 채운 뒤에만 모드 전환!
        if desired != self.mode:
            if self.dwell_count >= self.min_dwell:
                self.mode = desired
                self.dwell_count = 1
            else:
                self.dwell_count += 1
        else:
            self.dwell_count += 1

        entry_off, lr_mult, r_strict = self.MODE_DIAL[self.mode]
        st = EmotionModeState(
            step=self.step_idx,
            surprise=surp,
            progress=progress,
            boredom=self.boredom,
            mode=self.mode,
            mode_entry_offset=entry_off,
            lr_mult=lr_mult,
            ratchet_strict=r_strict,
            dwell_count=self.dwell_count,
        )
        self._history.append(st)
        return st

    def history_dicts(self) -> List[Dict[str, object]]:
        return [s.to_dict() for s in self._history]


class SourceTrustLedger:
    """다미 1판 D60 출처 신뢰 로직 — 출처별 비대칭 갱신 · 자기 검증 엄격 금지!

    - 상승은 느리게(+0.08 * (1 - t)), 배신/오답 하락은 빠르게(t *= 0.62).
    - 반드시 외부 세계의 실제 검증 피드백으로만 갱신한다.
    """

    def __init__(self, init_trust: float = 0.80, min_trust: float = 0.05) -> None:
        self.init_trust = max(0.1, min(1.0, float(init_trust)))
        self.min_trust = max(0.01, min(0.5, float(min_trust)))
        self.trust: Dict[str, float] = {}
        self.counts: Dict[str, Dict[str, int]] = {}
        self.trace: List[Dict[str, object]] = []

    def get(self, source_id: str) -> float:
        if source_id not in self.trust:
            self.trust[source_id] = self.init_trust
            self.counts[source_id] = {"ok": 0, "fail": 0}
        return self.trust[source_id]

    def as_dict(self) -> Dict[str, float]:
        return {k: round(v, 4) for k, v in self.trust.items()}

    def update_from_external_feedback(self, source_id: str, was_correct: bool, step: int = 0) -> float:
        """외부 정오 피드백만으로 출처 신뢰도를 비대칭 갱신한다 (자기 검증 금지!)."""
        cur = self.get(source_id)
        if was_correct:
            nxt = min(1.0, cur + 0.08 * (1.0 - cur))
            self.counts[source_id]["ok"] += 1
        else:
            nxt = max(self.min_trust, cur * 0.62)
            self.counts[source_id]["fail"] += 1
        self.trust[source_id] = nxt
        self.trace.append(
            {
                "step": int(step),
                "source_id": source_id,
                "was_correct": bool(was_correct),
                "trust_after": round(nxt, 4),
                "snapshot": self.as_dict(),
            }
        )
        return nxt


@dataclass
class HedgeDecision:
    """다미 1판 D193 확신 말하기(겸손 출력) 판정 결과."""

    should_answer: bool
    confidence: float
    key_evidence: float
    gap_evidence: float
    survival_ratio: float
    top_sim: float
    sim_gap: float
    top_attn: float
    norm_entropy: float


class ConfidenceHedger:
    """다미 1판 D193 겸손 출력("모르면 모른다고 말하기") — 해마 3중 물리 증거 기반 (문자열/과제 해킹 0%).

    3중 물리 증거:
      1) NMDA 키 장벽 증거(key_ev): 1/96 DG 최고 유사도가 장벽(b_key + margin)을 뚜렷이 넘었는가?
      2) 측면 억제 WTA 격차(gap_ev): 1등 슬롯이 2등 비매칭 배경 슬롯들보다 확실히 튀어나오는가(sim_gap)?
      3) 시냅스 생존 잔존율(surv_ev): D188/D190 취소·억제로 훼손되지 않은 온전한 기억인가?
    """

    def __init__(
        self,
        b_key: float = 1.50,
        tau_hedge: float = 0.10,
        key_margin: float = 0.28,
        key_slope: float = 3.5,
        gap_mid: float = 0.45,
        gap_slope: float = 4.0,
    ) -> None:
        self.b_key = float(b_key)
        self.tau_hedge = float(tau_hedge)
        self.key_margin = float(key_margin)
        self.key_slope = float(key_slope)
        self.gap_mid = float(gap_mid)
        self.gap_slope = float(gap_slope)

    def evaluate(self, query_res: Dict[str, object]) -> HedgeDecision:
        top_sim = float(query_res.get("top_sim", -9.0))
        sim_gap = float(query_res.get("sim_gap", 0.0))
        surv_ratio = max(0.0, min(1.0, float(query_res.get("top_survival_ratio", 1.0))))
        top_attn = float(query_res.get("top_attn", 0.0))
        norm_ent = float(query_res.get("norm_entropy", 1.0))
        n_cand = float(query_res.get("n_candidates", 0.0))

        if n_cand <= 0.0 or top_sim < -5.0:
            return HedgeDecision(
                should_answer=False,
                confidence=0.0,
                key_evidence=0.0,
                gap_evidence=0.0,
                survival_ratio=0.0,
                top_sim=top_sim,
                sim_gap=sim_gap,
                top_attn=top_attn,
                norm_entropy=norm_ent,
            )

        # 1) NMDA 키 에너지 장벽 초과 증거
        z_k = max(-20.0, min(20.0, self.key_slope * (top_sim - (self.b_key + self.key_margin))))
        key_ev = 1.0 / (1.0 + math.exp(-z_k))
        # 2) 생물학적 측면 억제(WTA): 1등 슬롯과 2등 배경 슬롯 간 유사도 격차 증거
        z_g = max(-20.0, min(20.0, self.gap_slope * (sim_gap - self.gap_mid)))
        gap_ev = 1.0 / (1.0 + math.exp(-z_g))
        # 3) 시냅스 생존 잔존율 × 회상 집중도 × 출력 엔트로피 역수
        conf = (
            key_ev
            * gap_ev
            * surv_ratio
            * max(0.0, min(1.0, top_attn))
            * max(0.0, min(1.0, 1.0 - norm_ent))
        )
        return HedgeDecision(
            should_answer=(conf >= self.tau_hedge),
            confidence=round(conf, 4),
            key_evidence=round(key_ev, 4),
            gap_evidence=round(gap_ev, 4),
            survival_ratio=round(surv_ratio, 4),
            top_sim=round(top_sim, 4),
            sim_gap=round(sim_gap, 4),
            top_attn=round(top_attn, 4),
            norm_entropy=round(norm_ent, 4),
        )


def is_module_a_key(name: str) -> bool:
    """Module A(기초 자모 쿼크 · 음절 조합기) 파라미터/버퍼 판별."""
    return name.startswith("adapter.quark_memory.") or name.startswith("adapter.quark_composer.")


def snapshot_module_a(model: nn.Module) -> Dict[str, torch.Tensor]:
    """다미 1판 Module A(기초 자모 쿼크 · 단어 조합기) 파라미터의 불변 스냅샷을 떠 둔다."""
    snap: Dict[str, torch.Tensor] = {}
    for name, p in model.named_parameters():
        if is_module_a_key(name):
            snap[name] = p.detach().cpu().clone()
    return snap


def verify_module_a_integrity(model: nn.Module, snap: Dict[str, torch.Tensor]) -> Dict[str, object]:
    """자가복습·피드백 수정 이후 Module A가 단 1비트도 손상되지 않았는지 바이트 단위 감사한다."""
    max_diff = 0.0
    checked = 0
    for name, p in model.named_parameters():
        if name in snap:
            diff = float((p.detach().cpu() - snap[name]).abs().max().item())
            max_diff = max(max_diff, diff)
            checked += 1
    return {
        "module_a_tensors_checked": checked,
        "module_a_max_abs_diff": max_diff,
        "module_a_byte_identical": (checked > 0 and max_diff == 0.0),
    }


def select_module_b_parameters(model: nn.Module) -> List[nn.Parameter]:
    """다미 1판 Module B(파동장 사고·해마 기억·출력 조합 회로)만 열고 Module A(자모 원형)는 완전 동결!"""
    mod_b: List[nn.Parameter] = []
    for name, p in model.named_parameters():
        if is_module_a_key(name):
            p.requires_grad_(False)
        else:
            p.requires_grad_(True)
            mod_b.append(p)
    return mod_b


@dataclass
class RatchetStepResult:
    """Module C (D169 래칫 검증) 단일 복습 사이클 커밋/롤백 기록."""

    cycle: int
    mode: str
    committed: bool
    hard_acc_before: float
    hard_acc_after: float
    retain_acc_before: float
    retain_acc_after: float
    n_replay_episodes: int

    def to_dict(self) -> Dict[str, object]:
        return {
            "cycle": self.cycle,
            "mode": self.mode,
            "committed": self.committed,
            "hard_acc_before": round(self.hard_acc_before, 4),
            "hard_acc_after": round(self.hard_acc_after, 4),
            "retain_acc_before": round(self.retain_acc_before, 4),
            "retain_acc_after": round(self.retain_acc_after, 4),
            "n_replay_episodes": self.n_replay_episodes,
        }


def save_module_b_state(model: nn.Module) -> Dict[str, torch.Tensor]:
    """Module A를 제외한 모든 Module B 가중치·버퍼 스냅샷을 저장한다 (D169 래칫 롤백용)."""
    return {
        k: v.detach().cpu().clone()
        for k, v in model.state_dict().items()
        if not is_module_a_key(k)
    }


def restore_module_b_state(model: nn.Module, state: Dict[str, torch.Tensor]) -> None:
    cur = model.state_dict()
    for k, v in state.items():
        if k in cur:
            cur[k] = v.to(device=cur[k].device, dtype=cur[k].dtype)
    model.load_state_dict(cur, strict=False)
