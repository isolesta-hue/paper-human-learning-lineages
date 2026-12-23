r"""Step 6B: 통합 자율학습 스케줄러 & 호기심·지루함 자발 제안 엔진 (`AutonomousStudyScheduler`).

사용자 설계 요구(2026-12-15):
  1. **자율학습 통합**:
     - 내면 좌표계 자가놀이·사고실험실(`HelixDreamPlayLab`)과 유튜브 감각·개념 학습(`HelixMultimodalCortex`),
       그리고 Tier-1 Lean 앵커 무결성 점검(`CanonicalAnchorKernel`)을 하나의 **통합 자율학습(`autonomous_study`)**
       파이프라인으로 통합한다.
     - 현재는 내면 자가놀이 + 사용자가 제공/예약한 유튜브 URL 학습을 수행하며, 추후 인터넷 검색 능력이 연결되면
       `auto` 모드에서 다미 스스로 내면 자가놀이 vs 유튜브 학습을 선택해 확장할 수 있는 구조로 설계한다.
  2. **대기 시간 기반 호기심·지루함 자발 제안**:
     - 사용자가 다미를 켜 둔 채 오래 대기하면 내부 `curiosity` / `boredom` 수치가 서서히 상승한다.
     - 임계치에 도달하면 다미가 직접 채팅으로 *"기다리는 동안 자율학습을 하고 있어도 될까요?"*라고 정중히 허락을 구한다.
  3. **즉시 중단(User Preemption) & 4GB PC 저부하 보호**:
     - 사용자가 승인하면 백그라운드에서 가벼운 소규모 재귀 개선(`SELF_SIM::*`, `D139` 격리)을 천천히 수행하다가,
       사용자가 채팅을 입력하거나 부르는 즉시 `<200ms` 내에 자율학습을 중단하고 사용자 지시로 복귀한다.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional, Sequence, TYPE_CHECKING

from .natural_curiosity_engine import CuriosityEvaluation, NaturalCuriosityFieldEngine

if TYPE_CHECKING:
    from .living_runtime import HelixLivingRuntime


@dataclass
class AutonomousStudyEvent:
    timestamp: float
    kind: str  # "proposal" | "started" | "cycle_done" | "youtube_done" | "anchor_audit" | "paused_for_user" | "stopped"
    message_ko: str
    detail: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp": round(float(self.timestamp), 2),
            "kind": self.kind,
            "message_ko": self.message_ko,
            "detail": dict(self.detail),
        }


class AutonomousStudyScheduler:
    """통합 자율학습(내면 자가놀이 + 유튜브 학습 + Tier-1 앵커 점검) & 호기심/지루함 자발 제안 관리기."""

    def __init__(
        self,
        runtime: "HelixLivingRuntime",
        idle_threshold_sec: float = 180.0,
        cycle_interval_sec: float = 6.0,
    ) -> None:
        self.runtime = runtime
        self.idle_threshold_sec: float = max(5.0, float(idle_threshold_sec))
        self.cycle_interval_sec: float = max(0.5, float(cycle_interval_sec))

        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._worker: Optional[threading.Thread] = None

        now = time.time()
        self.last_user_activity_ts: float = now
        self.state: str = "IDLE"  # "IDLE" | "PROPOSING" | "RUNNING" | "PAUSED_FOR_USER"
        self.active_mode: str = "auto"  # "auto" | "dream_play" | "youtube"
        self.proposal_pending: bool = False
        self.proposal_dismissed_until_ts: float = 0.0
        self.last_proposal_text: str = ""

        # 예약 유튜브 URL 큐 (추후 인터넷 검색 모듈 연동 시 자동 공급 슬롯)
        self.youtube_queue: Deque[str] = deque()
        self.web_search_ready: bool = False

        # Step 21-C: 3요소 자연 호기심 물리 엔진 (Tier-1 180° 척력 × 골디락스 학습진전도 × 5대 도메인 친화도)
        self.curiosity_engine = NaturalCuriosityFieldEngine()
        self.last_selected_theme: Optional[Dict[str, Any]] = None

        # 누적 성과 통계
        self.cycles_completed: int = 0
        self.laws_verified_total: int = 0
        self.sparring_solved_total: int = 0
        self.youtube_studied_total: int = 0
        self.anchors_healed_total: int = 0
        self.preemptions_count: int = 0
        self.recent_events: Deque[AutonomousStudyEvent] = deque(maxlen=40)
        self._pending_chat_notices: Deque[Dict[str, Any]] = deque(maxlen=16)

    def _log(self, kind: str, msg_ko: str, detail: Optional[Dict[str, Any]] = None, push_chat: bool = False) -> None:
        ev = AutonomousStudyEvent(timestamp=time.time(), kind=kind, message_ko=msg_ko, detail=detail or {})
        self.recent_events.append(ev)
        if push_chat:
            self._pending_chat_notices.append(ev.to_dict())

    def evaluate_topic_curiosity(
        self,
        topic_text: str,
        *,
        reactive_Q: Optional[float] = None,
        delta_Q_progress: Optional[float] = None,
        memory_familiarity: Optional[float] = None,
    ) -> Dict[str, Any]:
        """3요소 자연 호기심 물리 엔진으로 특정 주제의 호기심 포텐셜을 계산한다 (무하드코딩·무프롬프트)."""
        return self.curiosity_engine.evaluate_stimulus(
            topic_text,
            reactive_Q=reactive_Q,
            delta_Q_progress=delta_Q_progress,
            memory_familiarity=memory_familiarity,
        ).to_dict()

    def rank_study_topics(self, topics: Sequence[str]) -> List[Dict[str, Any]]:
        """후보 학습 주제 목록을 자연 호기심 포텐셜 순으로 정렬한다."""
        return [ev.to_dict() for ev in self.curiosity_engine.rank_topics(topics)]

    def compute_drives(self, now: Optional[float] = None) -> Dict[str, Any]:
        """현재 대기 시간 + 3요소 자연 호기심 포텐셜 기반 호기심(curiosity)과 지루함(boredom) 수치를 계산한다."""
        t = time.time() if now is None else float(now)
        with self._lock:
            idle_sec = max(0.0, t - self.last_user_activity_ts)
            ratio = min(1.0, idle_sec / max(1.0, self.idle_threshold_sec))
            boredom = round(ratio, 3)
            # 미해결 공책/큐 항목이 있을수록 호기심이 조금 더 빠르게 차오름
            q_bonus = 0.08 * min(3, len(self.youtube_queue))
            top_theme = self.curiosity_engine.select_next_autonomous_theme()
            nat_bonus = 0.06 * float(top_theme.curiosity_potential)
            curiosity = round(min(1.0, 0.18 + 0.82 * ratio + q_bonus + nat_bonus), 3)
            return {
                "idle_seconds": round(idle_sec, 1),
                "idle_threshold_sec": round(self.idle_threshold_sec, 1),
                "boredom": boredom,
                "curiosity": curiosity,
                "natural_curiosity_top": top_theme.to_dict(),
                "ready_to_propose": bool(
                    self.state == "IDLE"
                    and not self.proposal_pending
                    and t >= self.proposal_dismissed_until_ts
                    and (boredom >= 0.85 or curiosity >= 0.90)
                ),
            }

    def tick_idle_drive(self, now: Optional[float] = None, force_propose: bool = False) -> Optional[Dict[str, Any]]:
        """주기적 상태 폴링 시 호출: 지루함/호기심이 임계치를 넘으면 채팅으로 자발적 자율학습 허락을 구한다."""
        t = time.time() if now is None else float(now)
        with self._lock:
            drives = self.compute_drives(now=t)
            if not force_propose and not drives["ready_to_propose"]:
                return None
            if self.state == "RUNNING":
                return None
            self.proposal_pending = True
            self.state = "PROPOSING"
            q_cnt = len(self.youtube_queue)
            mode_hint = (
                f"내면 좌표계 자가놀이·사고실험과 대기 중인 유튜브 영상 {q_cnt}편 학습"
                if q_cnt > 0
                else "내면 좌표계 자가놀이·사고실험과 Tier-1 앵커 무결성 점검"
            )
            msg = (
                f"잠시 대기하다 보니 호기심이 높아졌습니다 (호기심 {int(drives['curiosity']*100)}% · 지루함 {int(drives['boredom']*100)}%). "
                f"다른 일을 하시는 동안 제가 혼자 {mode_hint}(자율학습)을 진행하고 있어도 괜찮을까요? "
                f"‘응 해줘’라고 답하시거나 상단 [자율학습] 버튼을 눌러 주시면 시작하고, 언제든 불러주시면 바로 멈추겠습니다."
            )
            self.last_proposal_text = msg
            self._log(
                "proposal",
                msg,
                detail={"curiosity": drives["curiosity"], "boredom": drives["boredom"], "youtube_queue": q_cnt},
                push_chat=True,
            )
            return self._pending_chat_notices[-1]

    def mark_user_activity(self, preempt_if_running: bool = True, reason: str = "user_input") -> Dict[str, Any]:
        """사용자 입력/호출 감지: 대기 타이머를 초기화하고, 자율학습 중이었다면 즉시 중단(Preempt)한다."""
        with self._lock:
            self.last_user_activity_ts = time.time()
            was_running = self.state == "RUNNING"
            if was_running and preempt_if_running:
                self._stop_event.set()
                self.state = "PAUSED_FOR_USER"
                self.preemptions_count += 1
                self._log(
                    "paused_for_user",
                    "사용자 호출을 감지하여 백그라운드 자율학습을 즉시 멈추고 복귀했습니다.",
                    detail={"reason": reason, "cycles_completed": self.cycles_completed},
                )
            elif self.state == "PAUSED_FOR_USER":
                self.state = "IDLE"
        if was_running and preempt_if_running:
            w = self._worker
            if w is not None and w.is_alive() and w is not threading.current_thread():
                w.join(timeout=1.0)
            with self._lock:
                self.state = "IDLE"
        return {"preempted": was_running, "state": self.state}

    def decline_proposal(self, snooze_sec: float = 300.0) -> Dict[str, Any]:
        """사용자가 자율학습 제안을 거절·연기했을 때 재제안을 유예한다."""
        with self._lock:
            self.proposal_pending = False
            self.state = "IDLE"
            self.last_user_activity_ts = time.time()
            self.proposal_dismissed_until_ts = time.time() + max(30.0, float(snooze_sec))
            msg = "알겠습니다. 지금은 자율학습을 시작하지 않고 조용히 대기하겠습니다."
            self._log("stopped", msg)
            return {"ok": True, "reply": msg, "status": self.get_status()}

    def enqueue_youtube_url(self, url: str, title: str = "") -> Dict[str, Any]:
        u = str(url or "").strip()
        if not u:
            return {"ok": False, "error": "유튜브 URL이 비어 있습니다."}
        cur_eval = self.curiosity_engine.evaluate_stimulus(title or u) if title else None
        if cur_eval is not None and cur_eval.flow_state == "REPELLED_TIER1":
            return {
                "ok": False,
                "repelled_by_tier1": True,
                "curiosity_eval": cur_eval.to_dict(),
                "error": "Tier-1 180° ANC 척력에 의해 유해·자극성 주제의 자율학습 호기심이 자연 감쇠되어 예약하지 않았습니다.",
            }
        with self._lock:
            if u not in self.youtube_queue:
                self.youtube_queue.append(u)
            return {
                "ok": True,
                "url": u,
                "queue_size": len(self.youtube_queue),
                "curiosity_eval": cur_eval.to_dict() if cur_eval is not None else None,
            }

    def run_single_cycle(
        self,
        mode: str = "auto",
        commit_verified_laws: bool = True,
        youtube_url: Optional[str] = None,
        allow_network: bool = True,
    ) -> Dict[str, Any]:
        """단일 자율학습 1회 사이클을 동기 실행한다 (버튼 1회 실행 · 백그라운드 워커 공용)."""
        chosen_mode = mode if mode in ("auto", "dream_play", "youtube") else "auto"
        target_yt = str(youtube_url or "").strip()
        if not target_yt and chosen_mode in ("auto", "youtube"):
            with self._lock:
                if self.youtube_queue:
                    target_yt = self.youtube_queue.popleft()

        result: Dict[str, Any] = {
            "mode_requested": chosen_mode,
            "executed_tasks": [],
            "dream_play": None,
            "youtube": None,
            "anchor_audit": None,
        }

        # 1) 유튜브 학습 (URL 지정 또는 큐에 예약된 경우)
        if target_yt and chosen_mode in ("auto", "youtube"):
            yt_out = self.runtime.sensory_cortex.study_youtube_url(
                url=target_yt,
                allow_network=allow_network,
            )
            # 학습 전/후 Tier-1 철학·공리 필터 상태 기록
            yt_summary = str(yt_out.get("summary_ko") or yt_out.get("stream_title") or target_yt)
            with self._lock:
                if yt_out.get("ok"):
                    self.youtube_studied_total += 1
            result["youtube"] = {k: v for k, v in yt_out.items() if k != "last_percept"}
            result["youtube_last_percept"] = yt_out.get("last_percept")
            result["executed_tasks"].append("youtube_study")
            self._log("youtube_done", f"유튜브 자율학습 완료: {yt_summary[:90]}", detail={"url": target_yt, "ok": bool(yt_out.get("ok"))})

        # 2) 내면 좌표계 자가놀이·사고실험실 + 다층 규칙 샌드박스 (dream_play 또는 auto 모드)
        if chosen_mode in ("auto", "dream_play") and not self._stop_event.is_set():
            sel_theme = self.curiosity_engine.select_next_autonomous_theme()
            self.last_selected_theme = sel_theme.to_dict()
            dp = self.runtime.dream_play_lab.run_full_dream_session(commit_verified_laws=commit_verified_laws)
            self.curiosity_engine.record_explored(sel_theme.topic_text)
            n_laws = int(dp.get("thought_experiments", {}).get("laws_discovered", 0))
            n_spar = int((dp.get("self_play_training") or dp.get("self_play") or {}).get("solved", 0))
            n_rsb = int((dp.get("rule_world_sandbox") or {}).get("experiments_run", 0))
            with self._lock:
                self.laws_verified_total += n_laws
                self.sparring_solved_total += n_spar
            result["dream_play"] = dp
            result["curiosity_theme"] = sel_theme.to_dict()
            result["executed_tasks"].append("dream_play")
            self._log(
                "cycle_done",
                f"내면 좌표계 자가놀이 완료 [{sel_theme.dominant_domain_ko} · C={sel_theme.curiosity_potential:.2f}]: 법칙 {n_laws}건 검증 · 자가출제 {n_spar}건 통과 · 다층 규칙 세계 실험 {n_rsb}건",
                detail={"laws": n_laws, "sparring": n_spar, "rule_sandbox": n_rsb, "domain": sel_theme.dominant_domain},
            )

        # 3) Tier-1 Lean 앵커 무결성 점검 & 드리프트 자동 복구
        if not self._stop_event.is_set():
            audit = self.runtime.anchor_kernel.audit_and_heal_brain(
                self.runtime.agent,
                auto_heal=True,
                seed_missing=False,  # 기존 각인된 앵커의 오차·소실만 외과적 복구 (불필요한 팽창 방지)
            )
            with self._lock:
                self.anchors_healed_total += int(audit.get("healed_count", 0))
            result["anchor_audit"] = audit
            result["executed_tasks"].append("anchor_audit")
            if audit.get("healed_count", 0) > 0:
                self._log("anchor_audit", str(audit.get("korean_summary", "")), detail={"healed": audit.get("healed_count", 0)})

        with self._lock:
            self.cycles_completed += 1
        result["cycles_completed"] = self.cycles_completed
        return result

    def start_background(
        self,
        mode: str = "auto",
        max_cycles: int = 0,
        commit_verified_laws: bool = True,
    ) -> Dict[str, Any]:
        """백그라운드 자율학습 스레드를 시작한다 (`max_cycles=0`이면 사용자가 부르거나 멈출 때까지 저부하 반복)."""
        with self._lock:
            if self.state == "RUNNING" and self._worker is not None and self._worker.is_alive():
                return {"ok": True, "already_running": True, "status": self.get_status()}
            self._stop_event.clear()
            self.proposal_pending = False
            self.active_mode = mode if mode in ("auto", "dream_play", "youtube") else "auto"
            self.state = "RUNNING"
            self._log(
                "started",
                f"통합 자율학습(모드: {self.active_mode})을 백그라운드에서 시작했습니다. 언제든 불러주시면 즉시 멈춥니다.",
                detail={"mode": self.active_mode, "max_cycles": max_cycles},
            )

            def _loop() -> None:
                done = 0
                try:
                    while not self._stop_event.is_set():
                        self.run_single_cycle(
                            mode=self.active_mode,
                            commit_verified_laws=commit_verified_laws,
                        )
                        done += 1
                        if max_cycles > 0 and done >= max_cycles:
                            break
                        # 0.15초 단위로 쪼개 대기 -> 사용자 채팅 입력 시 <200ms 즉시 중단!
                        waited = 0.0
                        while waited < self.cycle_interval_sec and not self._stop_event.is_set():
                            time.sleep(0.15)
                            waited += 0.15
                finally:
                    with self._lock:
                        if self.state == "RUNNING":
                            self.state = "IDLE"

            self._worker = threading.Thread(target=_loop, name="DamiAutonomousStudy", daemon=True)
            self._worker.start()
            return {"ok": True, "already_running": False, "status": self.get_status()}

    def stop_background(self, reason: str = "user_requested") -> Dict[str, Any]:
        """실행 중인 백그라운드 자율학습을 정지한다."""
        with self._lock:
            was_running = self.state == "RUNNING"
            self._stop_event.set()
            self.proposal_pending = False
            w = self._worker
        if w is not None and w.is_alive() and w is not threading.current_thread():
            w.join(timeout=1.5)
        with self._lock:
            self.state = "IDLE"
            self.last_user_activity_ts = time.time()
            if was_running:
                self._log("stopped", "자율학습을 안전하게 중지하고 대기 상태로 돌아왔습니다.", detail={"reason": reason})
        return {"ok": True, "was_running": was_running, "status": self.get_status()}

    def drain_chat_notices(self) -> List[Dict[str, Any]]:
        """UI 폴링으로 채팅창에 표시할 새 자발 제안/알림을 꺼낸다."""
        with self._lock:
            out = list(self._pending_chat_notices)
            self._pending_chat_notices.clear()
            return out

    def get_status(self) -> Dict[str, Any]:
        drives = self.compute_drives()
        with self._lock:
            return {
                "state": self.state,
                "active_mode": self.active_mode,
                "proposal_pending": self.proposal_pending,
                "last_proposal_text": self.last_proposal_text if self.proposal_pending else "",
                "drives": drives,
                "youtube_queue": list(self.youtube_queue),
                "web_search_ready": self.web_search_ready,
                "cycles_completed": self.cycles_completed,
                "laws_verified_total": self.laws_verified_total,
                "sparring_solved_total": self.sparring_solved_total,
                "youtube_studied_total": self.youtube_studied_total,
                "anchors_healed_total": self.anchors_healed_total,
                "preemptions_count": self.preemptions_count,
                "recent_events": [e.to_dict() for e in list(self.recent_events)[-8:]],
            }
