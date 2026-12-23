r"""Phase 0 검증 스위트: `Q9-Reflect-2x` 상시 2회 연속 자가분석·재탐색·미해결 공책 순환 & LaTeX/동음이의어 필터 (`6/6 PASS`)."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from coord_space.agent.exam_metacognition_engine import (
    _extract_salient_terms,
    _is_offdomain_homonym_page,
    strip_latex_layout_markup,
)
from coord_space.agent.living_runtime import HardwareBudget, HelixLivingRuntime
from coord_space.agent.unified_agent import HelixUnifiedAgent
from coord_space.world3a.external_library import ExternalReferenceBook, ExternalReferenceShelf, ReferencePage


def main() -> None:
    # Test 1: LaTeX 표 마크업 정제 + 동음이의어/일반어 노이즈 차단
    noisy_q = r"\usepackage{array}\begin{tabular}{|c|c|}\hline \multicolumn{2}{|c|}{국회 예산안 심의} \\ \hline 우리나라 법률안 제출권 \end{tabular}"
    cleaned = strip_latex_layout_markup(noisy_q)
    terms = _extract_salient_terms(noisy_q, limit=8)
    assert "multicolumn" not in [t.lower() for t in terms]
    assert "usepackage" not in [t.lower() for t in terms]
    assert "우리나라" not in terms
    assert any("예산안" in t or "법률안" in t or "국회" in t for t in terms), f"bad terms: {terms}"

    pg_pop = ReferencePage("v8", 1, "우리나라 (음악 그룹)", "현실", "우리나라", "definition", "1999년 음악 그룹", "노래 그룹")
    pg_metro = ReferencePage("v8", 2, "오슬로 메트로", "현실", "오슬로 메트로", "definition", "도시 철도", "도시 철도")
    pg_law = ReferencePage("v8", 3, "대선거구제", "현실", "대선거구제", "definition", "선거 제도", "선거구에서 다수 대표 선출")
    assert _is_offdomain_homonym_page(pg_pop, "국회 예산안 심의와 법률안 제출권") is True
    assert _is_offdomain_homonym_page(pg_metro, "미성년자의 계약 취소와 법정대리인") is True
    assert _is_offdomain_homonym_page(pg_pop, "우리나라 노래와 음악 그룹 역사") is False
    assert _is_offdomain_homonym_page(pg_law, "선거구 제도의 특징") is False
    print("[PASS 1/6] LaTeX 표 마크업 제거 + 동음이의어(음악그룹/메트로) 노이즈 필터")

    # 공용 런타임 구축
    agent = HelixUnifiedAgent(wave_dim=256, n_active_buckets=16, seed=42)
    agent.observe("fact", "현실", "통제의이분법", "통제 가능한 판단에 집중하고 외부는 수용하는 스토아 원칙", relation="definition")

    shelf = ExternalReferenceShelf(wave_dim=256, seed=42)
    book = ExternalReferenceBook("ref_ko", "테스트 백과", "general", wave_dim=256, seed=42)
    book.add_page("대동법", "대동법", "공납을 특산물 대신 토지 결수에 따라 쌀로 징수한 조선 후기 조세 개혁", "광해군 때 방납의 폐단을 시정하기 위해 토지 결수 기준으로 공납을 쌀로 통일해 징수한 제도이다.", scope="현실", keywords=["광해군", "방납", "공납", "토지"])
    book.add_page("균역법", "균역법", "영조 때 군포 부담을 1년 2필에서 1필로 줄인 제도", "영조가 군역 부담을 절반으로 줄이고 결작을 부과했다.", scope="현실", keywords=["영조", "군포"])
    book.add_page("우리나라 (음악 그룹)", "우리나라", "1999년 결성된 음악 그룹", "한국의 음악 그룹이다.", scope="현실", keywords=["음악"])
    book.add_page("삼권분립", "삼권분립", "국가 권력을 입법부·행정부·사법부로 나누어 상호 견제와 균형을 이루는 원리", "입법권·행정권·사법권을 분리해 권력 남용을 막는 헌법 원리다.", scope="현실", keywords=["입법부", "행정부", "사법부", "견제"])
    shelf.mount_book(book)
    shelf.lock()

    rt = HelixLivingRuntime(agent=agent, shelf=shelf, budget=HardwareBudget(max_wave_dim=256, max_ram_mb=128.0))
    n_ev0 = len(rt.agent.event_log)

    # Test 2: Pass 0 직답 (내부 기억 즉시 해결)
    r0 = rt.think_with_reflective_loop_2x(scope="현실", entity="통제의이분법", relation="definition", question_text="통제의이분법이 뭐야?")
    assert r0["status"] == "ANSWER" and r0["resolution_stage"] == "PASS_0_DIRECT", f"r0={r0}"
    print("[PASS 2/6] Pass 0 직답(내부 0-BP 기억 즉시 해결) + 0회 불필요 재탐색")

    # Test 3: Pass 1 오픈북 정확 역검색 자력 구제 (객관식)
    r1 = rt.think_with_reflective_loop_2x(
        scope="현실",
        entity="조선 조세",
        relation="definition",
        question_text="광해군 때 방납의 폐단을 막기 위해 공납을 토지 결수에 따라 쌀로 통일 징수한 제도는?",
        choices=[{"key": "1", "text": "균역법"}, {"key": "2", "text": "대동법"}, {"key": "3", "text": "호패법"}],
    )
    assert r1["status"] == "ANSWER" and r1.get("choice_key") == "2", f"r1={r1}"
    assert r1["resolution_stage"] in ("PASS_0_DIRECT", "PASS_1_OPENBOOK_EXACT"), f"stage={r1['resolution_stage']}"
    print(f"[PASS 3/6] Pass 1 오픈북 역검색 자력 구제 성공 (stage={r1['resolution_stage']}, chosen={r1.get('choice_key')})")

    # Test 4: 연속 2회 반복 후 진짜 해결 불가(TRUE_UNSOLVABLE_GAP) 판정 & 미해결 공책 자동 기록
    r_gap = rt.think_with_reflective_loop_2x(
        scope="현실",
        entity="크로노위상전환법칙",
        relation="definition",
        question_text="크로노위상전환법칙이 무엇인지 설명해줘.",
    )
    assert r_gap["status"] == "ASK_EXTERNAL" and r_gap["resolution_stage"] == "TRUE_UNSOLVABLE_GAP", f"r_gap={r_gap}"
    assert r_gap["unsolvable_gap_recorded"] is not None
    assert len(r_gap["reflective_passes"]) == 3  # Pass 0 + Pass 1 + Pass 2
    assert rt.get_live_status()["unresolved_gaps_open"] == 1
    assert len(rt.agent.event_log) == n_ev0  # D139 무오염!
    print("[PASS 4/6] 연속 2회 반복 후 TRUE_UNSOLVABLE_GAP 확정 · 미해결 노트 기록 · D139 0% 변이")

    # Test 5: 새로운 지식 학습 직후 미해결 노트 자동 재도전 -> 자력 해결!
    rt.observe(
        op="fact",
        scope="현실",
        ent_a="크로노위상전환법칙",
        ent_b_or_loc="복소 파동의 시간축 위상 각도를 회전시켜 과거와 현재 기억을 직교 분리하는 법칙",
        relation="definition",
        trust_level="verified",
        provenance="USER_TEACH",
    )
    revisit = rt.revisit_unresolved_gaps_after_learning()
    assert revisit["checked"] == 1 and revisit["newly_resolved"] == 1 and revisit["still_unsolved"] == 0, f"revisit={revisit}"
    assert rt.get_live_status()["unresolved_gaps_open"] == 0
    print(f"[PASS 5/6] 신규 지식 학습 후 미해결 노트 자동 재도전 -> 자력 해결 (via={revisit['resolved_items'][0]['resolved_via']})")

    # Test 6: 미해결 비유클리드 위상 수리 문항은 Pass 2에서도 억지 추측 금지 -> PURE_MATH_NEEDS_GEOMETRY로 정직 기록
    r_math = rt.think_with_reflective_loop_2x(
        scope="EN",
        entity="manifold",
        relation="equation_rule",
        question_text="In a non-Euclidean manifold of unspecified genus g, what is the exact integer Euler characteristic?",
        choices=[{"key": "A", "text": "2"}, {"key": "B", "text": "3"}, {"key": "C", "text": "4"}, {"key": "D", "text": "6"}],
    )
    assert r_math["status"] == "ASK_EXTERNAL" and r_math["unsolvable_gap_recorded"]["failure_type"] == "PURE_MATH_NEEDS_GEOMETRY"
    print("[PASS 6/6] 미해결 순수 수리 문항 억지 어휘추측 차단 -> PURE_MATH_NEEDS_GEOMETRY 정직 기록")
    print("\n=== ALL 6/6 PHASE 0 (Q9-REFLECT-2X) TESTS PASSED! ===")


if __name__ == "__main__":
    main()
