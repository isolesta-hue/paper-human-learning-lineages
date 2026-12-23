r"""Step 3: `Dami Studio` 원클릭 로컬 실행기 (`4GB RAM 저사양 PC 최적화`, `~70MB RAM`).

사용 예시:
  # 1) 기본 경량 데모 모드로 즉시 실행 (http://127.0.0.1:8765)
  python scripts/launch_dami_studio.py

  # 2) Google Drive에서 내려받은 최신 Stage 4B 두뇌(.helixmem) + 고정 백과사전 v5(.helixlib) 장착 실행
  python scripts/launch_dami_studio.py --brain path/to/helix_stage4b_living_d512.helixmem --lib-v5 path/to/helix_encyclopedia_complete_v5.helixlib --port 8765
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import uvicorn

from coord_space.ui.server import create_app


def main() -> None:
    ap = argparse.ArgumentParser(description="Launch Dami Studio 3-Pane Local Web Chatbot")
    ap.add_argument("--brain", type=Path, default=None, help="기존 .helixmem 두뇌 파일 경로(선택)")
    ap.add_argument("--lib-v5", type=Path, default=None, help="고정 오프라인 .helixlib 백과사전 파일 경로(선택)")
    ap.add_argument("--notebook", type=Path, default=None, help="메타인지 질문 공책 JSON 영구 저장 경로(선택)")
    ap.add_argument("--host", type=str, default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-demo-seed", action="store_true", help="신규 두뇌 생성 시 기본 시드 생략")
    args = ap.parse_args()

    app = create_app(
        brain_path=args.brain,
        lib_path=args.lib_v5,
        notebook_path=args.notebook,
        seed_starter_demo=not args.no_demo_seed,
    )
    print(f"[Dami Studio] Starting on http://{args.host}:{args.port} (0% Attention · Lightweight Local Mode)")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
