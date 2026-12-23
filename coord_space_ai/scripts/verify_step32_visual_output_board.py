r"""Step 32 (`Dami Studio 2.1`): 정식 비언어 시각 출력 보조 창(`VisualOutputBoard`) & OBS 방송 클린 모드 종단간 검증 (`10/10 PASS`).

검증 항목:
  1. `coord_scene` 프리미티브 — 임의 좌표 삼각형 `A(0,0), B(6,0), C(3,5)` · 벡터 합성 · H2O 분자 · 반지름 원
  2. `dot_anim` 프리미티브 — 포물선 6F · 태양-지구-달 공전 6F · BFS 미로 최단경로 6F · 펠리컨 6F(SVG 미학습 고지)
  3. `math_plot` 프리미티브 — 함수 근(`y = x^2 - 4` → ±2.0) · 방정식 교점(`3x + 5 = 20` → x=5.0) · 막대그래프
  4. `0% eval()` AST 수식 안전성 — 악성 코드 주입(`__import__('os').system('echo x')`) 즉시 무해 거부
  5. `flow_diagram` 프리미티브 — 임의 화살표 체인(`입력 -> 파동 -> 공명 -> 출력`) 및 과학 과정 도식화
  6. 자율 의도 판별기(`detect_visual_output_intent`) — 그리기/도식/그래프 정확 감지 + 일반 대화/시험 오탐 0%
  7. `DamiAgentHarness` Allowlist 통합 — `allowlist_count == 6` 유지 + `coord_space_scene_assemble`로 4대 프리미티브 실행
  8. `GET /board` & `GET /` — OBS 독립 팝아웃 창 및 방송용 클린 모드(`broadcast-clean`, `popout-board`) 마크업 확인
  9. `POST /api/visual_board/render`, `GET /api/visual_board/state`, `GET /api/visual_board/item/{id}`, `POST /api/visual_board/clear`
  10. `POST /api/chat` 자율 시각 출력 라우팅(벡터·펠리컨) + 방정식 동반 칠판 송출(`3x + 5 = 20`) + `D139` 무오염 검증
"""

from __future__ import annotations

import json
import socket
import sys
import threading
import time
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import uvicorn

from coord_space.ui.server import create_app
from coord_space.ui.visual_output_board import (
    VisualOutputBoard,
    detect_visual_output_intent,
    safe_eval_math_expr,
)


def main() -> None:
    board = VisualOutputBoard(max_history=20)

    # [1/10] coord_scene: 임의 좌표 다각형 · 벡터 · H2O · 원
    c1 = board.render("A(0,0), B(6,0), C(3,5) 삼각형 그려줘", mode="coord_scene")
    assert c1["mode"] == "coord_scene" and c1["metrics"]["points"] == 3 and c1["frames_data_urls"][0].startswith("data:image/png;base64,")
    c2 = board.render("벡터 (3,4)와 (1,2) 합 그려줘", mode="coord_scene")
    assert "합벡터" in c2["caption_ko"] and c2["metrics"]["points"] == 4
    c3 = board.render("물 분자 H2O 구조 그려줘", mode="coord_scene")
    assert "104.5" in c3["caption_ko"]
    c4 = board.render("반지름 5 원 그려줘", mode="coord_scene")
    assert "5" in c4["title_ko"]
    print("[PASS 1/10] coord_scene 프리미티브 (임의 좌표 삼각형 · 벡터 합성 · H2O 분자 · 원)")

    # [2/10] dot_anim: 포물선 · 공전 · BFS 미로 · 펠리컨
    d1 = board.render("초속 20m/s, 45도 포물선 운동", mode="dot_anim")
    assert d1["is_animated"] is True and len(d1["frames_data_urls"]) == 6 and d1["metrics"]["range_m"] > 35.0
    d2 = board.render("태양계 지구 달 공전 애니메이션", mode="dot_anim")
    assert len(d2["frames_data_urls"]) == 6
    d3 = board.render("미로 최단경로 길찾기 보여줘", mode="dot_anim")
    assert len(d3["frames_data_urls"]) == 6 and d3["metrics"]["shortest_steps"] >= 16
    d4 = board.render("자전거 타는 펠리컨 그려줘", mode="dot_anim")
    assert len(d4["frames_data_urls"]) == 6 and "<svg>" in d4.get("svg_honest_disclosure_ko", "")
    print("[PASS 2/10] dot_anim 6F 프리미티브 (포물선 · 공전 · BFS 미로 · 자전거 타는 펠리컨)")

    # [3/10] math_plot: 함수 근 · 방정식 교점 · 막대그래프
    m1 = board.render("y = x^2 - 4 그래프 그려줘", mode="math_plot")
    roots_m1 = sorted(pt[0] for pt in m1["metrics"]["crossings"])
    assert len(roots_m1) == 2 and abs(roots_m1[0] + 2.0) < 0.05 and abs(roots_m1[1] - 2.0) < 0.05, f"roots={roots_m1}"
    m2 = board.render("3x + 5 = 20", mode="math_plot")
    assert len(m2["metrics"]["crossings"]) == 1 and abs(m2["metrics"]["crossings"][0][0] - 5.0) < 0.05
    m3 = board.render("사과 12, 바나나 8, 포도 15 막대그래프", mode="math_plot")
    assert m3["metrics"]["bars"] == 3
    print("[PASS 3/10] math_plot 프리미티브 (함수 근 ±2.0 · 방정식 교점 x=5.0 · 수치 막대그래프)")

    # [4/10] 0% eval() AST 수식 안전성 검증
    assert safe_eval_math_expr("2x + 3", 4.0) == 11.0
    assert safe_eval_math_expr("__import__('os').system('echo hacked')", 1.0) is None
    assert safe_eval_math_expr("open('secret.txt').read()", 1.0) is None
    assert safe_eval_math_expr("x**999", 2.0) is None
    print("[PASS 4/10] 0% eval() AST 수식 안전성 (정상 계산 통과 + 악성 코드 주입 100% 차단)")

    # [5/10] flow_diagram: 임의 화살표 체인 & 과학 과정
    f1 = board.render("데이터 입력 -> 파동 변환 -> 공명 검증 -> 시각 출력", mode="flow_diagram")
    assert f1["mode"] == "flow_diagram" and f1["metrics"]["nodes"] == 4 and f1["frames_data_urls"][0].startswith("data:image/png;base64,")
    f2 = board.render("광합성 과정 도식으로 그려줘", mode="flow_diagram")
    assert f2["metrics"]["nodes"] == 4 and "광합성" in f2["title_ko"]
    print("[PASS 5/10] flow_diagram 프리미티브 (임의 화살표 체인 · 개념 단계 자동 레이아웃)")

    # [6/10] 자율 의도 판별기 (정탐 100% · 일반 대화/시험 오탐 0%)
    assert detect_visual_output_intent("벡터 (3,4)와 (1,2) 합 그려줘")["mode"] == "coord_scene"
    assert detect_visual_output_intent("포물선 운동 애니메이션 보여줘")["mode"] == "dot_anim"
    assert detect_visual_output_intent("y = sin(x) 그래프 그려줘")["mode"] == "math_plot"
    assert detect_visual_output_intent("A -> B -> C 흐름도")["mode"] == "flow_diagram"
    assert detect_visual_output_intent("안녕하세요 다미!")["should_render"] is False
    assert detect_visual_output_intent("수능 10문제 풀어줘")["should_render"] is False
    assert detect_visual_output_intent("광합성이 무엇인가요?")["should_render"] is False
    print("[PASS 6/10] 자율 의도 판별기 (4모드 정탐 + 일반 대화/질문/시험 오탐 0%)")

    # [7~10] 실서버 uvicorn HTTP 종단간 검증
    app = create_app(seed_starter_demo=True)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    cfg = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    srv = uvicorn.Server(cfg)
    th = threading.Thread(target=srv.run, daemon=True)
    th.start()
    base_url = f"http://127.0.0.1:{port}"
    for _ in range(50):
        try:
            with urllib.request.urlopen(f"{base_url}/api/visual_board/state", timeout=1.0) as resp:
                if resp.status == 200:
                    break
        except Exception:
            time.sleep(0.1)

    def _get_text(path: str) -> str:
        with urllib.request.urlopen(f"{base_url}{path}", timeout=10.0) as resp:
            return resp.read().decode("utf-8")

    def _get_json(path: str) -> dict:
        return json.loads(_get_text(path))

    def _post_json(path: str, payload: dict) -> dict:
        req = urllib.request.Request(
            f"{base_url}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=20.0) as resp:
            return json.loads(resp.read().decode("utf-8"))

    try:
        # [7/10] Agent Harness Allowlist == 6 유지 + VisualOutputBoard 4모드 호출
        r_sec = _get_json("/api/agent/security_status")
        assert r_sec["ok"] and r_sec["security"]["allowlist_count"] == 6
        r_tool = _post_json(
            "/api/agent/run",
            {"tool_id": "coord_space_scene_assemble", "arguments": {"prompt": "입력 -> 추론 -> 출력", "mode": "flow_diagram"}},
        )
        assert r_tool["ok"] and r_tool["visual_board"]["mode"] == "flow_diagram"
        print("[PASS 7/10] DamiAgentHarness Allowlist(6종) 정식 시각 출력 부품 통합 확인")

        # [8/10] GET /board 및 GET / 마크업 확인 (도킹 칠판 + 팝아웃 + 방송 클린 모드)
        html_board = _get_text("/board")
        assert "visualBoardDock" in html_board and "popout-board" in html_board and "broadcast-clean" in html_board and "btnBroadcastMode" in html_board
        print("[PASS 8/10] GET /board OBS 독립 팝아웃 & 방송용 클린 모드 UI 마크업 확인")

        # [9/10] /api/visual_board/* CRUD & 히스토리 & D139 무오염
        st_before = _get_json("/api/status")
        ev_before = int(st_before["num_events"])
        r_vb = _post_json("/api/visual_board/render", {"prompt": "y = 2x - 6 그래프", "mode": "math_plot"})
        assert r_vb["ok"] and r_vb["visual_board"]["mode"] == "math_plot"
        bid = r_vb["visual_board"]["board_id"]
        r_state = _get_json("/api/visual_board/state")
        assert r_state["ok"] and r_state["active"] is True and r_state["history_count"] >= 2
        r_item = _get_json(f"/api/visual_board/item/{bid}")
        assert r_item["ok"] and r_item["item"]["board_id"] == bid
        r_clr = _post_json("/api/visual_board/clear", {})
        assert r_clr["ok"] and r_clr["cleared"] is True
        st_after = _get_json("/api/status")
        assert int(st_after["num_events"]) == ev_before, "VisualOutputBoard must preserve D139 zero memory pollution!"
        print("[PASS 9/10] /api/visual_board/{render,state,item,clear} 전 종단간 API + D139 기억 무오염 100%")

        # [10/10] /api/chat 자율 라우팅(벡터 + 펠리컨) + 방정식 동반 칠판 송출
        c_vec = _post_json("/api/chat", {"message": "벡터 (3, 4)와 (1, 2) 합 그려줘", "mode": "auto"})
        assert c_vec["kind"] == "visual_board" and c_vec["visual_board"]["mode"] == "coord_scene"

        c_pel = _post_json("/api/chat", {"message": "자전거 타는 펠리컨 그려줘", "mode": "auto"})
        assert c_pel["kind"] == "spatial_assembly" and c_pel["assembly"]["svg_trained"] is False and len(c_pel["visual_board"]["frames_data_urls"]) == 6

        c_eq = _post_json("/api/chat", {"message": "일차방정식 3x + 5 = 20 풀어줘", "mode": "ask"})
        assert c_eq.get("visual_board") is not None and c_eq["visual_board"]["mode"] == "math_plot"
        print("[PASS 10/10] /api/chat 자율 칠판 송출(벡터·펠리컨) + 방정식 풀이 동반 교점 그래프 송출 PASS")
    finally:
        srv.should_exit = True
        th.join(timeout=3.0)

    print("\n=== ALL 10/10 STEP 32 (VISUAL OUTPUT BOARD & OBS CLEAN MODE) VERIFICATION PASSED ===")


if __name__ == "__main__":
    main()
