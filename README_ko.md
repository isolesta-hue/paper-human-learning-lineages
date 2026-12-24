# 파동이야말로 모든 것을 아우른다 — Helix / 다미 0% 어텐션 파동-물리 AI 논문 · 오픈소스 코드 · Ara Wave-Bridge MCP (4.0판)

[![DOI v4.0](https://zenodo.org/badge/DOI/10.5281/zenodo.25565289.svg)](https://doi.org/10.5281/zenodo.25565289) [![Hugging Face Models](https://img.shields.io/badge/HuggingFace-Weights%20(320M%20%26%2063M)-yellow)](https://huggingface.co/isolesta/dami-prism-field-2.0) [![Live Demo Space](https://img.shields.io/badge/HuggingFace-Live%20Demo%20Space-blue)](https://huggingface.co/spaces/isolesta/dami-studio-prism-field) [![Ko-fi](https://img.shields.io/badge/Support-Ko--fi-ff5e5b)](https://ko-fi.com/isolesta)

**isolesta-hue** (독립 연구자)

배우는 방식 자체를 스스로 나아지게 하는 **0% 어텐션** 학습자 연구의 논문, 검증 기록, **다미 4판 오픈소스 전체 코드(`coord_space_ai/`)**, 그리고 **100% 오프라인 `Ara Wave-Bridge MCP`** 를 공개한다. 아기의 내부 따라 하기에서 출발해 기호 기반 범용 로직을 거쳐 **단일 연속 복소 파동장(`Prism-Field 2.0 / v16.0-320M`)** 에 도달하기까지 **Helix Gold / 다미 계보의 4개 판본 전체**를 담았다.

- **논문 2 (4.0판, 2026-12-23 — *파동이야말로 모든 것을 아우른다*: 다미 1~4판 · `Prism-Field 2.0` · `5×` 스케일링 법칙 `320M` · 7대 블라인드 벤치마크 `7,429`문항 · `Dami Studio 2.1` · `Ara Wave-Bridge MCP` & 3대 계보 로드맵)**: 한국어 [`paper2/PAPER_ko.md`](paper2/PAPER_ko.md) · 영어 원문 [`paper2/PAPER.md`](paper2/PAPER.md) · 검증 그림 [`paper2/figures/`](paper2/figures/) (`fig1~fig12`)
- **오픈소스 코드 & `Dami Studio 2.1` (`coord_space_ai/`)**: [`coord_space_ai/README.md`](coord_space_ai/README.md) · 순수 Rust SIMD `ABI 8090` (`crates/helix_core_rs/`) · 재현 검증 스위트(`28/28 PASS`)
- **오프라인 `Ara Wave-Bridge MCP` (`v2.1.0`, 기존 LLM/SLM 플러그인)**: [`coord_space_ai/MCP_ARA_WAVE_BRIDGE.md`](coord_space_ai/MCP_ARA_WAVE_BRIDGE.md) — 100% 로컬 `stdio` JSON-RPC 2.0 (`7`종 파동-입자 도구 · 경계 `RMSNorm` · `Micro-Veto` · 다단계 `Cross-Hopfield` 회상 · 외부 전송 `0%`)
- **기초 사전학습 가중치 (`v16.0-320M` & `v15.0-63M`, Hugging Face)**: [isolesta/dami-prism-field-2.0](https://huggingface.co/isolesta/dami-prism-field-2.0)
- **웹 브라우저 라이브 체험판 (`Dami Studio 2.1`, Hugging Face Space)**: [isolesta/dami-studio-prism-field](https://huggingface.co/spaces/isolesta/dami-studio-prism-field)
- **독립 연구 후원**: [Ko-fi (`ko-fi.com/isolesta`)](https://ko-fi.com/isolesta)
- **논문 1 (1.0판, 2026-10-23 — 다미 1판 & 봉인 시험 v1, 원판 보존)**: 한국어 [`paper1/PAPER_ko.pdf`](paper1/PAPER_ko.pdf) ([마크다운](paper1/PAPER_ko.md)) · 영어 [`paper1/PAPER.pdf`](paper1/PAPER.pdf) ([마크다운](paper1/PAPER.md))
- **세이브 포인트 v2 (1.1판, 2026-11-05 — 봉인 시험 v2 덧붙임)**: [`paper1/SAVEPOINT_v2_ko.md`](paper1/SAVEPOINT_v2_ko.md) (영어: [`paper1/SAVEPOINT_v2.md`](paper1/SAVEPOINT_v2.md))
- **보관과 DOI**: Zenodo v4.0 [10.5281/zenodo.25565289](https://doi.org/10.5281/zenodo.25565289) (1.0판 원판: [10.5281/zenodo.23585254](https://doi.org/10.5281/zenodo.23585254)).
- English guide: [`README.md`](README.md)

## 한눈에 보는 4개 판본 연구 여정
| 판본 | 핵심 구조 | 주요 실증 성과 | 상태 |
|---|---|---|---|
| **다미 1판** *(Helix Gold v1)* | 내부 모방(입력 = 정답), 순간 주머니 GRA, 닫힌 방법 층(`+0.050`) | 자기 세상 `0.90~1.00`; **봉인 시험 v1·v2·v3: `0/10`** (정직한 비전이 진단) | **`paper1/`** 공개 (`v1.0–v1.1`) |
| **다미 2판** *(발견 214~244)* | 모양·개체·자리 분리, 순서·받침 음운 읽기, 들어 올림 책(깃발 37) | **봉인 시험 v4: `max 10/10 (27/27)`, `learn 10/10 (27/27)`**, 기준선 7벌 `0/10`; 설계 밖 새 동사 `0.022` | **`paper2/`** 기록 |
| **다미 3판** *(발견 245~409)* | 6좌표 중첩 장면 그래프, 15정의·7공리, 234규칙 도서관, 깸-잠 프로그램 합성 | **봉인 시험 v4: 낱말 뜻 없이 `10/10 (24/27)`**, 11개 물리 법칙 자가 재합성, 1학년 잣대 44세상 ~`1.000`; 스위치 96개 기호 천장 확인 | **2026-12-10 공식 중단·아카이브** (`9737f84`), **`paper2/`** 기록 |
| **다미 4판** *(**Prism-Field 2.0 · `v16.0-320M`**, Step 1–32, 탄생일 2026-12-13)* | **0% Attention · 0% Softmax · 0-BP** 단일 연속 파동장(`Prism-Field 2.0`) + UV–IR 8대역 백색광 프리즘 버스(`'나'` `0°`, 패러데이 잠금, 교류 역률) + 9옥타브 Parseval(`Rust ABI 8090`) + **5단계 마트료시카(`4GB PC → 320M → 1.0B`)** + `WaveProprioceptionMonitor` & `WaveHealthGate (6/6)` + **`Dami Studio 2.1`(`B0` 방화벽 · 6대 Allowlist · 4대 프리미티브 `VisualOutputBoard`)** + **오프라인 `Ara Wave-Bridge MCP`** | **v6.0 3-시드 `3/3`** · **`v16.0-320M` `5×` 스케일링(`off_diag 0.481→0.268`, `Ded18 16/18=88.9%★`, `AV 32/32=100%★`, 순수 GPU `28ms/문장`)** · **7대 블라인드 `7,429`문항(`D139_clean 100%`, `Laser Lock 38/38`, `~0.08%` Chinchilla 예산 기준선)** · **Studio 2.1 + `VisualOutputBoard` + `Ara MCP` (`28/28 PASS`, `Open-Book 12/12`, `B0 6/6`, `AST 8/8`)** | **4.0판 오픈소스 코드 & MCP 전면 공개(`CC BY-NC 4.0`)**, **`paper2/`** 및 **`coord_space_ai/`** |

## 세 초기 학습자 (봉인 시험 v1~v2)
| 공개 이름 | 몸 | 작업 이름 | 현재 상태 |
|---|---|---|---|
| **Helix Gold** | 1판 GRA → 2·3판 기호 → 4판 파동-물리(**Helix v6.0**) | 보이저("다미") | **4판 v6.0 기본 고정** (1~3판 아카이브) |
| **Helix Teal** | 작은 트랜스포머(`s1+win2+me`) | 파이오니어("아라") | 2026-11-11 일시 중지 (v3 몸 고정) |
| **Helix Blue** | BatonNet(`sia-conv-v27`) — 뇌 원리 격자 + 해마 기억 | 뉴호라이즌스("시아") | 2026-11-11 일시 중지 (v3 몸 고정) |

## 폴더 구성
| 폴더 | 내용 |
|---|---|
| **`coord_space_ai/`** | **신규 (4.0판)**: 다미 4판 / `Prism-Field 2.0` 오픈소스 전체 Python 코드(`src/coord_space/`), 순수 Rust SIMD 코어(`crates/helix_core_rs/`, `ABI 8090`), **`Dami Studio 2.1`**(`VisualOutputBoard` · OBS `/board` · `B0` 방화벽), 검증 스위트(`28/28 PASS`), **100% 오프라인 `Ara Wave-Bridge MCP`**([`MCP_ARA_WAVE_BRIDGE.md`](coord_space_ai/MCP_ARA_WAVE_BRIDGE.md)) |
| **`paper2/`** | **4.0판 통합 논문 (*파동이야말로 모든 것을 아우른다*)**(`PAPER_ko.md`, `PAPER.md`, `README.md`) — 다미 1~4판 및 **Step 14–32 (`백색광 프리즘 버스`, `Prism-Field 2.0`, `v16.0-320M` `5×` 스케일링 법칙, 7대 블라인드 `7,429`문항, `Dami Studio 2.1`, `Ara Wave-Bridge MCP`, 3대 계보 로드맵)** 및 그림 12종(`figures/fig1~fig12`) |
| `paper1/` | 1.0판 논문 원판(`PAPER_ko.pdf`, `PAPER.pdf`), 그림, 검토 기록, 세이브 포인트 v2(`SAVEPOINT_v2_ko.md`) |
| `exam/`, `exam_spec/`, `exam_dev/` | 공용 봉인 시험 생성기·채점기·기준선 및 연 판 **v1 · v2**와 열쇠 |
| `answers/v1/`, `answers/v2/`, `answers/v2_shuffle/` | v1 · v2 채점 답안 |
| `helix_gold/` | 다미 1판 코드, 발견 1~199 기록, 장부, `exam_grade_v1/` · `exam_grade_v2/` |
| `archive/2026-10-07/` | 논문 1 이전 공개 준비 초안 |

## 이용 조건 (비영리 · 비상업 연구 전용)
- 코드: **Non-Commercial Research License** ([`LICENSE`](LICENSE)) — 학술·개인 연구·교육 전용, 상업적 이용 금지.
- 글·그림·기록(논문, `*.md`, `*.out`, 답 파일): **[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/deed.ko)** (저작자 표시 · 비영리).
- 사용자 개인 기억 파일(`.helixmem`, 개인 아카이브 `.helixlib`/`.helixdb`, 질문 공책)은 공개 저장소에 절대 포함되지 않으며 영구 비공개로 분리 보관됩니다.

## 저자와 AI 사용
저자 **isolesta-hue**가 유일한 사람 저자이며 연구 물음, 핵심 아이디어, 통과선, 모든 승격·중단 결정에 책임을 진다. AI 시스템은 저자가 아니다. **Claude (Anthropic, Claude Code)**가 다미 1~3판, 아라·시아, 봉인 시험 v1~v4 및 논문 1.0·세이브 포인트 v2를 구현·기록했고, **Gemini / Antigravity (Google)**가 다미 4판(`Helix v4→v6.0→Prism-Field 2.0 v16.0-320M` 및 `Dami Studio 2.1` + `Ara Wave-Bridge MCP`, Step 1–32)의 구현, 네이티브 Rust 코어(`ABI 8090`), 7대 블라인드 벤치마크 및 로컬·클라우드 검증, 논문 2.0~4.0 작성을 수행했다. 아이디어 토론에는 ChatGPT와 Gemini를 활용했으며, 모든 절차적 학습·시험 자료는 결정론적 코드 생성기와 공개 오픈 라이선스 데이터셋(`0%` LLM 증류 · `0%` 봉인 유출)으로 제작했다.
