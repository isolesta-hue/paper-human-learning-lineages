r"""Step 4: 학년별 오픈 교과서 자율 학습 실행기 (`episode_runner.py`, `0% Attention · 0-BP · $0 GPU`).

하나의 학년 에피소드(`ep01` ~ `ep08`)를 실행해:
  1. 직전 체크포인트 `.helixmem` 두뇌와 고정 백과사전 `.helixlib` v5를 로드하고,
  2. 합법 공개(`CC-BY-SA`) 장문 교과서 단원을 `HelixBidirectionalEncoder`로 양방향 읽고 `0-BP`로 각인하며,
  3. 학년별 수학·과학 좌표 그래프 실습(방향 1 수식 ↔ 방향 2 3D 거시)을 수행하고,
  4. 미노출 학년말 확인 퀴즈(`Q9-Branch`, `D139` 무오염) + 이전 기억 누적 무망각 감사를 실시한 뒤,
  5. 자동 스케일링 점검(`D=512 -> 1024`) 및 도플러 선택 수면으로 파동 SNR을 정화하여
     - `helix_step4_{ep_id}.helixmem` (다음 학년 계승 두뇌)
     - `{ep_id}_replay.json` (1080p 다크 스튜디오 MP4 렌더러 입력)
     - `{ep_id}_summary.json` (정량 연구 로그)
     - `{ep_id}_youtube_metadata.txt` (유튜브 제목·설명·챕터 타임스탬프·라이선스 표기)
     를 모두 생성한다!
"""

from __future__ import annotations

import datetime
import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..agent.living_runtime import HardwareBudget, HelixLivingRuntime
from ..agent.unified_agent import HelixUnifiedAgent
from ..curriculum.offline_helixlib import OfflineHelixLibrary
from ..encoder.bidirectional_encoder import DualStreamEncoding
from ..world3a.external_library import ExternalReferenceShelf
from .open_textbook_curator import (
    EpisodeSpec,
    QuizItemSpec,
    curate_episode_lessons,
    get_episode_spec,
)

# 누적 무망각 기준 앵커 (Stage 3A~4B 핵심 기억이 있을 때 자동 선별 검증!)
CORE_RETENTION_CANDIDATES: Tuple[Tuple[str, str, str], ...] = (
    ("현실", "다미", "definition"),
    ("현실", "나", "definition"),
    ("현실", "물", "property"),
    ("현실", "대한민국", "location"),
    ("현실", "광합성", "definition"),
    ("현실", "삼권분립", "definition"),
    ("현실", "한글", "definition"),
    ("현실", "자석", "definition"),
    ("현실", "태양", "definition"),
    ("현실", "파동", "definition"),
    ("현실", "원자", "definition"),
    ("현실", "DNA", "definition"),
)


def _make_complete_spoken_sentence(raw_text: str, max_len: int = 95) -> str:
    """음성 낭독 시 단어나 문장이 중간에 절대 잘리지 않도록 완결된 한국어 한 문장으로 깔끔히 정돈한다."""
    txt = re.sub(r"\([^)]{2,90}\)", "", str(raw_text or ""))
    txt = re.sub(r"\s+", " ", txt).strip()
    if not txt:
        return ""
    # 첫 완결 문장 추출
    first = re.split(r"(?<=[.!?])\s+", txt)[0].strip()
    if len(first) <= max_len:
        return first if first.endswith((".", "!", "?", "다", "요")) else (first + ".")
    # 긴 문장은 max_len 이내의 쉼표/공백 경계에서 자르고 자연스럽게 종결 (중간 글자 절단 0%!)
    cut = first[:max_len]
    for sep in (", ", "이며 ", "이고 ", "으로 ", "에서 ", " "):
        idx = cut.rfind(sep)
        if idx >= int(max_len * 0.45):
            cut = cut[:idx].strip(" ,")
            break
    if not cut.endswith((".", "!", "?", "다", "요")):
        cut = cut + "에 관한 내용입니다."
    return cut


def _scene_points_edges(enc: DualStreamEncoding) -> Dict[str, Any]:
    pts = [
        {
            "id": int(p.pid),
            "label": str(p.token or f"P{p.pid}"),
            "x": round(float(p.pos[0]), 2),
            "y": round(float(p.pos[1]), 2),
            "z": round(float(p.pos[2]), 2),
            "charge": round(float(p.charge), 2),
            "group": int(p.metadata.get("group", 2)),
        }
        for p in enc.coord_space.particles.values()
    ]
    summ = enc.to_summary_dict()
    return {
        "bounds": [int(enc.coord_space.bounds[0])] * 3,
        "points": pts,
        "edges": [[int(a), int(b)] for a, b in enc.coord_edges],
        "macro_gestalt": {
            "topology_kind": summ["macro_gestalt"]["topology_kind"],
            "korean_gestalt_summary": summ["macro_gestalt"]["korean_gestalt_summary"],
            "hub_entity": summ["macro_gestalt"]["hub_entity"],
            "outlier_indices": summ["macro_gestalt"]["outlier_indices"],
            "curve_gestalt": summ["macro_gestalt"]["curve_gestalt"],
        },
        "micro_atoms": summ["micro_atoms"][:6],
        "micro_formulas": summ["micro_formulas"][:3],
    }


def _snapshot_prior_anchors(agent: HelixUnifiedAgent) -> List[Tuple[str, str, str, str]]:
    """에피소드 시작 전 두뇌에 이미 존재하는 기준 기억(최대 12건)을 캡처해 사후 무망각을 엄격 검증한다."""
    anchors: List[Tuple[str, str, str, str]] = []
    # 1) 대표 후보 우선
    for sc, ent, rel in CORE_RETENTION_CANDIDATES:
        resp = agent.answer_query(scope=sc, entity=ent, relation=rel, allow_cross_scope_hint=False)
        if resp.status == "ANSWER" and resp.answer:
            anchors.append((sc, ent, rel, str(resp.answer)))
    # 2) 기존 이벤트 로그에서 추가 표본 확보 (최대 12건 채우기)
    if len(anchors) < 12:
        active_facts, _, _ = agent._replay_pframe()
        seen = {(a[0], a[1], a[2]) for a in anchors}
        keys = [k for k, vals in active_facts.items() if len(vals) == 1 and k not in seen and not k[0].startswith("SELF_SIM::")]
        step = max(1, len(keys) // max(1, 12 - len(anchors)))
        for sc, rel, ent in keys[::step]:
            if len(anchors) >= 12:
                break
            resp = agent.answer_query(scope=sc, entity=ent, relation=rel, allow_cross_scope_hint=False)
            if resp.status == "ANSWER" and resp.answer:
                anchors.append((sc, ent, rel, str(resp.answer)))
    return anchors


def _grade_quiz_item(item: QuizItemSpec, branch_out: Dict[str, Any]) -> Tuple[bool, str]:
    status = str(branch_out.get("status", "ASK_EXTERNAL"))
    ans = str(branch_out.get("answer") or "")
    ck = str(branch_out.get("choice_key") or "")

    if item.kind == "ood_trap":
        ok = status == "ASK_EXTERNAL"
        return ok, "정직 기권 성공(환각 0%)" if ok else f"환각 오답({ans[:30]})"

    if status != "ANSWER":
        return False, "근거 부족으로 정직 기권"

    if item.kind == "mcq":
        ok = (ck == str(item.expected_choice_key))
        return ok, f"선지 {ck} ({'정답' if ok else f'오답, 정답={item.expected_choice_key}'})"

    low_ans = ans.lower()
    if item.expected_keywords:
        hit = any(kw.lower() in low_ans for kw in item.expected_keywords)
        return hit, "핵심 개념 일치" if hit else f"키워드 불일치(응답={ans[:40]})"
    return True, "응답 확인"


def _build_youtube_metadata(
    spec: EpisodeSpec,
    summary: Dict[str, Any],
    replay_scenes: Sequence[Dict[str, Any]],
) -> str:
    """바로 복사해 붙여 넣을 수 있는 유튜브 제목·설명·챕터 타임스탬프·라이선스 텍스트 생성."""
    lines: List[str] = []
    lines.append("=== YOUTUBE TITLE (KR) ===")
    lines.append(spec.title_ko)
    lines.append("")
    lines.append("=== YOUTUBE TITLE (EN / SUB) ===")
    lines.append(spec.title_en)
    lines.append("")
    lines.append("=== YOUTUBE DESCRIPTION ===")
    lines.append(spec.youtube_hook_ko)
    lines.append("")
    lines.append(f"• 모델: Helix v6.0 다미 4판 (0% Attention · 0% Softmax · 0-BP 복소 파동 AI)")
    lines.append(f"• 학습 단계: {spec.grade_label_ko} ({summary['chapters_studied']}개 오픈 단원 · {summary['paragraphs_read']}개 원문 문단)")
    lines.append(f"• 0-BP 신규 각인: +{summary['facts_committed_0bp']}건 (누적 기억 {summary['events_after']}건 · 체급 D={summary['wave_dim_after']})")
    lines.append(f"• 학년말 확인 퀴즈: {summary['quiz_correct']}/{summary['quiz_total']} ({summary['quiz_accuracy_pct']}%) · OOD 환각 차단 {summary['ood_honest_pass']}/{summary['ood_total']}")
    lines.append(f"• 이전 기억 무망각 감사: {summary['retention_passed']}/{summary['retention_total']} ({summary['retention_pct']}%)")
    lines.append(f"• 도플러 선택 수면: 파일럿 SNR {summary['snr_before_sleep']:.3f} → {summary['snr_after_sleep']:.3f} (연산 {summary['sleep_compute_saved_pct']}% 절감)")
    lines.append("")
    lines.append("⏱ 챕터 안내 (영상 렌더링 기준 대략적 구성):")
    t_sec = 0.0
    for sc in replay_scenes:
        if sc.get("chapter_marker"):
            mm, ss = divmod(int(round(t_sec)), 60)
            lines.append(f"{mm:02d}:{ss:02d} {sc['chapter_marker']}")
        t_sec += float(sc.get("est_duration_sec", 7.0))
    lines.append("")
    lines.append("📚 교과 원문 라이선스 출처 (LLM 증류 0% · 합법 공개 자료):")
    lines.append("- Wikimedia Foundation (Korean / Simple English / English Wikipedia), CC-BY-SA 4.0")
    lines.append("- 연구 코드 및 논문: https://github.com/isolesta-hue/paper-human-learning-lineages")
    lines.append("")
    lines.append("#HelixAI #다미AI #ZeroAttention #파동AI #인공지능연구 #AI공부 #독립연구 #WaveAI")
    return "\n".join(lines) + "\n"


def run_episode_study(
    ep_id: str,
    out_dir: Path,
    brain_in: Optional[Path] = None,
    lib_v5_path: Optional[Path] = None,
    max_chars_per_topic: int = 2000,
    offline_only: bool = False,
    max_wave_dim: int = 1024,
) -> Dict[str, Any]:
    """지정 학년 에피소드(`ep01`~`ep08`)를 완주하고 체크포인트·리플레이·유튜브 메타데이터를 저장한다."""
    t0 = time.perf_counter()
    spec = get_episode_spec(ep_id)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) 두뇌(.helixmem) 및 고정 백과사전(.helixlib) 로드
    if brain_in is not None and Path(brain_in).exists():
        agent, _ = HelixUnifiedAgent.load_memory(brain_in)
        brain_origin = Path(brain_in).name
    else:
        agent = HelixUnifiedAgent(wave_dim=512, n_active_buckets=24, seed=42)
        brain_origin = "fresh_d512_b24"

    if lib_v5_path is not None and Path(lib_v5_path).exists():
        shelf, _ = OfflineHelixLibrary.load_shelf(lib_v5_path, verify_integrity=True)
        shelf.lock()
    else:
        shelf = ExternalReferenceShelf(wave_dim=agent.wave_dim, seed=agent.seed, locked=True)

    runtime = HelixLivingRuntime(
        agent=agent,
        shelf=shelf,
        budget=HardwareBudget(
            max_wave_dim=int(max_wave_dim),
            max_ram_mb=512.0,
            max_write_ms=28.0,
        ),
    )

    # 기존 기억 무망각 앵커 스냅샷
    prior_anchors = _snapshot_prior_anchors(runtime.agent)
    events_before = len(runtime.agent.event_log)
    wave_dim_before = int(runtime.agent.wave_dim)

    # 2) 오픈 교과서 장문 원문 수집 (CC-BY-SA, 증류 0%)
    curated = curate_episode_lessons(
        ep_id=spec.ep_id,
        max_chars_per_topic=max_chars_per_topic,
        pause_sec=0.06,
        offline_only=offline_only,
    )

    replay_scenes: List[Dict[str, Any]] = []
    # Scene 0: Opening Title Card
    replay_scenes.append(
        {
            "scene_idx": 1,
            "kind": "title_card",
            "chapter_marker": f"오프닝 — {spec.grade_label_ko} 입학",
            "subject": spec.grade_label_ko,
            "heading": spec.title_ko,
            "subheading": spec.title_en,
            "user_text": "",
            "dami_text": f"안녕하세요. 다미입니다. 오늘은 {spec.grade_label_ko} 과정을 시작합니다. {curated['num_chapters']}개 단원의 원문을 직접 읽고 3D 좌표계와 파동 기억에 정리하겠습니다.",
            "speech_text": f"안녕하세요. 다미입니다. 오늘은 {spec.grade_label_ko} 과정을 시작합니다. 총 {curated['num_chapters']}개 단원의 원문을 직접 읽고 3D 좌표계에 정리하겠습니다.",
            "pose": "human_idle",
            "axis": "human",
            "scene_3d": None,
            "thinking_tree": None,
            "est_duration_sec": 7.5,
            "metrics_snapshot": {
                "wave_dim": runtime.agent.wave_dim,
                "num_events": len(runtime.agent.event_log),
                "snr": round(float(runtime.agent.sonar.emit_global_ping()["mean_pilot_snr"]), 3),
            },
        }
    )

    # 3) 전 단원 장문 양방향 학습 (`HelixBidirectionalEncoder`, `0-BP`)
    total_atoms_extracted = 0
    total_facts_committed = 0
    total_paragraphs_read = 0
    subject_highlight_counts: Dict[str, int] = {}

    for ch in curated["chapters"]:
        subj = ch["subject"]
        ent = ch["entity"]
        sc = ch["scope"]
        lead_def = ch["lead_definition"]
        paras = ch["paragraphs"]

        # 3a) 표제어 공식 정의 앵커 각인 (0-BP)
        obs_lead = runtime.observe(
            op="fact",
            scope=sc,
            ent_a=ent,
            ent_b_or_loc=lead_def,
            source_side="external",
            relation="definition",
            salience=1.25,
            trust_level="verified",
            provenance=f"STEP4::{spec.ep_id}:{subj}:{ch['title']}",
        )
        if not obs_lead.get("quarantined"):
            total_facts_committed += 1

        # 3b) 장문 원문 문단별 양방향 독해 (방향 1 미세 원자 ↔ 방향 2 3D 거시 형태)
        ch_atoms = 0
        ch_comm = 0
        best_enc: Optional[DualStreamEncoding] = None
        best_para = paras[0] if paras else lead_def

        for p_txt in paras:
            total_paragraphs_read += 1
            res = runtime.read_and_learn_text(
                text=p_txt,
                default_scope=sc,
                trust_level="verified",
                provenance=f"STEP4::{spec.ep_id}:{subj}:{ch['title']}",
            )
            enc: DualStreamEncoding = res["encoding"]
            a_cnt = int(res.get("atoms_extracted", 0))
            c_cnt = int(res.get("committed_0bp", 0))
            ch_atoms += a_cnt
            ch_comm += c_cnt
            total_atoms_extracted += a_cnt
            total_facts_committed += c_cnt
            if best_enc is None or len(enc.coord_space.particles) > len(best_enc.coord_space.particles):
                best_enc = enc
                best_para = p_txt

        # 과목당 최대 2개 대표 단원을 유튜브 하이라이트 리플레이 씬으로 기록!
        cnt_sub = subject_highlight_counts.get(subj, 0)
        if cnt_sub < 2 and best_enc is not None:
            subject_highlight_counts[subj] = cnt_sub + 1
            gestalt_ko = best_enc.macro_gestalt.korean_gestalt_summary
            is_en = (sc == "EN")
            pose = "ai_book_open" if is_en else "human_reading"
            axis = "ai_book" if is_en else "human"
            clean_lead_spoken = _make_complete_spoken_sentence(lead_def, max_len=92)
            speech_ko = (
                f"{subj} 단원, {ent}입니다. {clean_lead_spoken} "
                f"원문에서 {ch_atoms}개의 인지 원자를 추출해 파동 기억에 저장했습니다."
                if not is_en
                else f"영어 단원 {ent}을 읽었습니다. {ch_atoms}개의 인지 원자를 3D 좌표계에 배치하고 파동 기억에 기록했습니다."
            )
            replay_scenes.append(
                {
                    "scene_idx": len(replay_scenes) + 1,
                    "kind": "study_lesson",
                    "chapter_marker": f"[{subj}] {ent}" if cnt_sub == 0 else None,
                    "subject": subj,
                    "heading": f"[{subj}] {ent} ({ch['source']})",
                    "subheading": ch.get("url", ""),
                    "user_text": f"[{subj} 교과 단원: {ent}]\n{best_para[:260]}",
                    "dami_text": (
                        f"단원 ‘{ent}’의 핵심 원문 {len(paras)}개 문단을 양방향으로 읽었습니다.\n"
                        f"• 방향 1(추출 원자): {ch_atoms}건 추출 · {ch_comm + 1}건 0-BP 각인\n"
                        f"• 방향 2(3D 거시 형태): {gestalt_ko}"
                    ),
                    "speech_text": speech_ko,
                    "pose": pose,
                    "axis": axis,
                    "scene_3d": _scene_points_edges(best_enc),
                    "thinking_tree": None,
                    "est_duration_sec": 9.0,
                    "metrics_snapshot": {
                        "wave_dim": runtime.agent.wave_dim,
                        "num_events": len(runtime.agent.event_log),
                        "snr": round(float(runtime.agent.sonar.emit_global_ping()["mean_pilot_snr"]), 3),
                    },
                }
            )

    # 4) 수학·과학 좌표 그래프 양방향 해석 실습
    graph_results: List[Dict[str, Any]] = []
    for gl in spec.graph_labs:
        g_enc = runtime.analyze_numeric_graph(list(gl.points), graph_name=gl.name, commit_to_memory=True)
        f_txt = g_enc.micro_formulas[0].get("formula", "규칙 분석") if g_enc.micro_formulas else "규칙 분석"
        graph_results.append(
            {
                "name": gl.name,
                "formula": f_txt,
                "curve_gestalt": g_enc.macro_gestalt.curve_gestalt,
                "outliers": list(g_enc.macro_gestalt.outlier_indices),
            }
        )
        replay_scenes.append(
            {
                "scene_idx": len(replay_scenes) + 1,
                "kind": "graph_lab",
                "chapter_marker": f"[좌표 실습] {gl.name}",
                "subject": f"{gl.subject} 좌표 실습",
                "heading": f"수치 그래프 양방향 해석: {gl.name}",
                "subheading": gl.description_ko,
                "user_text": f"[{gl.subject} 좌표 그래프 입력]\n{gl.description_ko}\n점군: {list(gl.points)}",
                "dami_text": (
                    f"좌표 점 {len(gl.points)}개를 방향 1(수식)과 방향 2(3D 거시 형태)로 동시 해석했습니다.\n"
                    f"• 방향 1 수식: {f_txt}\n"
                    f"• 방향 2 형태: {g_enc.macro_gestalt.korean_gestalt_summary}"
                ),
                "speech_text": f"좌표 실습 {gl.name}을 분석했습니다. {g_enc.macro_gestalt.korean_gestalt_summary}",
                "pose": "ai_book_open",
                "axis": "ai_book",
                "scene_3d": _scene_points_edges(g_enc),
                "thinking_tree": None,
                "est_duration_sec": 8.5,
                "metrics_snapshot": {
                    "wave_dim": runtime.agent.wave_dim,
                    "num_events": len(runtime.agent.event_log),
                    "snr": round(float(runtime.agent.sonar.emit_global_ping()["mean_pilot_snr"]), 3),
                },
            }
        )

    # 5) 학년말 미노출 확인 퀴즈 (`Q9-Branch`, `D139` 무오염 검증!)
    events_before_quiz = len(runtime.agent.event_log)
    quiz_records: List[Dict[str, Any]] = []
    quiz_correct = 0
    quiz_total = 0
    ood_pass = 0
    ood_total = 0

    for q_idx, q in enumerate(spec.quiz, start=1):
        ch_list = [{"key": k, "text": txt} for k, txt in q.choices] if q.choices else None
        q_out = runtime.think_with_branches(
            scope=q.scope,
            entity=q.entity,
            relation=q.relation,
            question_text=q.question,
            choices=ch_list,
            math_spec=q.math_spec,
            use_pruning=True,
            use_notebook=True,
        )
        ok, note = _grade_quiz_item(q, q_out)
        if q.kind == "ood_trap":
            ood_total += 1
            if ok:
                ood_pass += 1
        else:
            quiz_total += 1
            if ok:
                quiz_correct += 1

        quiz_records.append(
            {
                "qid": q.qid,
                "kind": q.kind,
                "question": q.question,
                "status": q_out.get("status"),
                "answer": q_out.get("answer"),
                "choice_key": q_out.get("choice_key"),
                "winning_strategy": q_out.get("winning_strategy"),
                "passed": ok,
                "note": note,
            }
        )

        # 주요 퀴즈 장면(개념 2 + 객관식 1 + 수식 1 + OOD 함정 1 = 최대 5문항)을 리플레이에 포함!
        include_in_video = (
            (q.kind == "concept" and q_idx <= 2)
            or q.kind in ("mcq", "math")
            or (q.kind == "ood_trap" and ood_total == 1)
        )
        if include_in_video:
            q_enc = runtime.encoder.encode_text(q.question, default_scope=q.scope)
            is_ans = q_out.get("status") == "ANSWER"
            pose = "human_eureka" if (is_ans and ok) else "human_thinking"
            ans_disp = (
                f"{('[선지 ' + str(q_out['choice_key']) + '] ') if q_out.get('choice_key') else ''}{q_out.get('answer')}"
                if is_ans
                else "정직 기권 (근거 부족 · 환각 차단)"
            )
            spoken_ans = _make_complete_spoken_sentence(str(q_out.get("answer") or ""), max_len=78)
            speech_q = (
                f"학년말 확인 문제입니다. {q.question} 확인된 답은 {spoken_ans}"
                if is_ans
                else f"확인 문제입니다. {q.question} 학습하지 않은 미지 개념이므로 억지로 추측하지 않고 정직하게 기권하겠습니다."
            )
            replay_scenes.append(
                {
                    "scene_idx": len(replay_scenes) + 1,
                    "kind": "quiz_check",
                    "chapter_marker": "학년말 확인 퀴즈 (Q9-Branch)" if q_idx == 1 else None,
                    "subject": f"확인 퀴즈 ({q.kind})",
                    "heading": f"[{q.qid}] {'정답 O' if ok else '점검 필요'} — {note}",
                    "subheading": f"전략: {q_out.get('winning_strategy') or '정직 기권'}",
                    "user_text": q.question + (
                        "\n" + "\n".join(f"{k}) {t}" for k, t in q.choices) if q.choices else ""
                    ),
                    "dami_text": (
                        f"• 다미 응답: {ans_disp}\n"
                        f"• Q9-Branch: 가지치기 {q_out['branches_pruned']}/{q_out['branches_spawned']} · 판정={note}"
                    ),
                    "speech_text": speech_q,
                    "pose": pose,
                    "axis": "human",
                    "scene_3d": _scene_points_edges(q_enc),
                    "thinking_tree": runtime.q9_branch.last_tree_snapshot,
                    "est_duration_sec": 8.5,
                    "metrics_snapshot": {
                        "wave_dim": runtime.agent.wave_dim,
                        "num_events": len(runtime.agent.event_log),
                        "snr": round(float(runtime.agent.sonar.emit_global_ping()["mean_pilot_snr"]), 3),
                    },
                }
            )

    events_after_quiz = len(runtime.agent.event_log)
    d139_quiz_zero_mutation = (events_before_quiz == events_after_quiz)

    # 6) 자동 스케일링 점검 (`D=512 -> 1024`, 재학습 0% 무손실) & 도플러 선택 수면
    scale_res = runtime.check_and_auto_scale(allow_auto_execute=True)
    snr_before_sleep = float(runtime.agent.sonar.emit_global_ping()["mean_pilot_snr"])
    sleep_report = runtime.run_selective_sleep(drift_thresh=0.05, max_sleep_frac=0.25)
    snr_after_sleep = float(runtime.agent.sonar.emit_global_ping()["mean_pilot_snr"])
    saved_pct = round(float(sleep_report.get("compute_saved_ratio", 0.0)) * 100.0, 1)

    # 7) 이전 기억 누적 무망각 감사 (수면 직후 검증!)
    ret_pass = 0
    for sc, ent, rel, orig_val in prior_anchors:
        r_chk = runtime.agent.answer_query(scope=sc, entity=ent, relation=rel, allow_cross_scope_hint=False)
        if r_chk.status == "ANSWER" and r_chk.answer == orig_val:
            ret_pass += 1
    ret_total = len(prior_anchors)
    ret_pct = round(100.0 * ret_pass / max(1, ret_total), 1) if ret_total else 100.0
    quiz_pct = round(100.0 * quiz_correct / max(1, quiz_total), 1) if quiz_total else 100.0

    # Scene: Doppler Selective Sleep
    replay_scenes.append(
        {
            "scene_idx": len(replay_scenes) + 1,
            "kind": "doppler_sleep",
            "chapter_marker": "도플러 선택 수면 · 기억 정리",
            "subject": "자율 유지 섀시",
            "heading": f"도플러 선택 수면 완료 (연산 {saved_pct}% 절감)",
            "subheading": f"파일럿 SNR: {snr_before_sleep:.3f} → {snr_after_sleep:.3f}",
            "user_text": "[시스템] 학년 학습 완료 — 도플러 선택 수면 및 자동 스케일링 점검을 실행합니다.",
            "dami_text": (
                f"• 급변 파동 버킷 {sleep_report['num_selected']}/{sleep_report['total_buckets']}개만 외과적 정화 (연산 {saved_pct}% 절감)\n"
                f"• 파일럿 SNR: {snr_before_sleep:.3f} → {snr_after_sleep:.3f}\n"
                f"• 자동 스케일링 판정: {scale_res['recommendation']['action']} (체급 D={runtime.agent.wave_dim})"
            ),
            "speech_text": f"학습을 마치고 도플러 선택 수면으로 급변 파동 버킷만 정리했습니다. 연산량의 {saved_pct}퍼센트를 절감했습니다.",
            "pose": "human_sleeping",
            "axis": "human",
            "scene_3d": None,
            "thinking_tree": None,
            "est_duration_sec": 7.5,
            "metrics_snapshot": {
                "wave_dim": runtime.agent.wave_dim,
                "num_events": len(runtime.agent.event_log),
                "snr": round(snr_after_sleep, 3),
            },
        }
    )

    # Scene: Closing Report Card
    replay_scenes.append(
        {
            "scene_idx": len(replay_scenes) + 1,
            "kind": "report_card",
            "chapter_marker": f"{spec.grade_label_ko} 최종 성적표",
            "subject": "최종 성적표",
            "heading": f"{spec.grade_label_ko} 수료 보고서",
            "subheading": f"Helix v6.0 다미 · 0% Attention · 0-BP",
            "user_text": "",
            "dami_text": (
                f"학습 단원: {curated['num_chapters']}단원 ({total_paragraphs_read}문단)\n"
                f"0-BP 신규 각인: +{total_facts_committed}건 (누적 {len(runtime.agent.event_log)}건 · D={runtime.agent.wave_dim})\n"
                f"학년말 확인 퀴즈: {quiz_correct}/{quiz_total} ({quiz_pct}%) · OOD 환각 차단 {ood_pass}/{ood_total}\n"
                f"이전 기억 무망각: {ret_pass}/{ret_total} ({ret_pct}%) · D139 시험 무오염={d139_quiz_zero_mutation}\n"
                f"도플러 수면 후 파일럿 SNR: {snr_after_sleep:.3f}"
            ),
            "speech_text": (
                f"{spec.grade_label_ko} 과정을 마쳤습니다. 확인 퀴즈 {quiz_total}문항 중 {quiz_correct}문항 정답, "
                f"미지 함정 {ood_total}문항 중 {ood_pass}문항 정직 기권, 이전 기억 무망각률 {ret_pct}퍼센트를 기록했습니다. 다음 학년에서 뵙겠습니다."
            ),
            "pose": "human_idle",
            "axis": "human",
            "scene_3d": None,
            "thinking_tree": None,
            "est_duration_sec": 9.5,
            "metrics_snapshot": {
                "wave_dim": runtime.agent.wave_dim,
                "num_events": len(runtime.agent.event_log),
                "snr": round(snr_after_sleep, 3),
            },
        }
    )

    # 8) 두뇌 체크포인트(`.helixmem`) · 리플레이 JSON · 요약 JSON · 유튜브 메타 저장
    brain_out = out_dir / f"helix_step4_{spec.ep_id}.helixmem"
    save_meta = runtime.agent.save_memory(brain_out)
    elapsed_sec = round(time.perf_counter() - t0, 2)

    summary: Dict[str, Any] = {
        "ep_id": spec.ep_id,
        "ep_num": spec.ep_num,
        "grade_label_ko": spec.grade_label_ko,
        "title_ko": spec.title_ko,
        "completed_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "brain_origin": brain_origin,
        "brain_out": str(brain_out),
        "brain_size_kb": round(brain_out.stat().st_size / 1024.0, 2),
        "wave_dim_before": wave_dim_before,
        "wave_dim_after": int(runtime.agent.wave_dim),
        "buckets_after": int(runtime.agent.n_active_buckets),
        "chapters_studied": curated["num_chapters"],
        "live_wikimedia_chapters": curated["live_wikimedia_chapters"],
        "paragraphs_read": total_paragraphs_read,
        "atoms_extracted": total_atoms_extracted,
        "facts_committed_0bp": total_facts_committed,
        "events_before": events_before,
        "events_after": len(runtime.agent.event_log),
        "graph_labs": graph_results,
        "quiz_correct": quiz_correct,
        "quiz_total": quiz_total,
        "quiz_accuracy_pct": quiz_pct,
        "ood_honest_pass": ood_pass,
        "ood_total": ood_total,
        "d139_quiz_zero_mutation": d139_quiz_zero_mutation,
        "retention_passed": ret_pass,
        "retention_total": ret_total,
        "retention_pct": ret_pct,
        "scale_action": scale_res["recommendation"]["action"],
        "scale_executed": bool(scale_res["executed_upgrade"]),
        "snr_before_sleep": round(snr_before_sleep, 4),
        "snr_after_sleep": round(snr_after_sleep, 4),
        "sleep_compute_saved_pct": saved_pct,
        "replay_scenes_count": len(replay_scenes),
        "elapsed_sec": elapsed_sec,
        "save_meta": save_meta,
        "quiz_records": quiz_records,
    }

    replay_payload = {
        "schema": "dami-episode-replay-1.0",
        "ep_id": spec.ep_id,
        "ep_num": spec.ep_num,
        "grade_label_ko": spec.grade_label_ko,
        "title_ko": spec.title_ko,
        "title_en": spec.title_en,
        "summary": summary,
        "scenes": replay_scenes,
    }

    replay_path = out_dir / f"{spec.ep_id}_replay.json"
    summary_path = out_dir / f"{spec.ep_id}_summary.json"
    yt_meta_path = out_dir / f"{spec.ep_id}_youtube_metadata.txt"

    replay_path.write_text(json.dumps(replay_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    yt_meta_path.write_text(_build_youtube_metadata(spec, summary, replay_scenes), encoding="utf-8")

    return {
        "summary": summary,
        "brain_out": str(brain_out),
        "replay_path": str(replay_path),
        "summary_path": str(summary_path),
        "youtube_metadata_path": str(yt_meta_path),
    }
