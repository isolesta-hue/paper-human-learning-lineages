# 파동이야말로 모든 것을 아우른다 — Helix / 다미 0% 어텐션 파동-물리 AI 논문 및 공개 파일 (2.2판)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23585254.svg)](https://doi.org/10.5281/zenodo.23585254)

**isolesta-hue** (독립 연구자)

배우는 방식 자체를 스스로 나아지게 하는 **0% 어텐션** 학습자 연구의 논문과 검증 기록을 공개한다. 아기의 내부 따라 하기에서 출발해 기호 기반 범용 로직을 거쳐 **파동-물리 기본 아키텍처(Helix v6.0)**를 고정하기까지 **Helix Gold / 다미 계보의 4개 판본 전체**를 담았다.

- **논문 2 (2.2판, 2026-12-15 — *파동이야말로 모든 것을 아우른다*: 다미 1~3판 + Helix v6.0 → Step 4)**: 한국어 [`paper2/PAPER_ko.md`](paper2/PAPER_ko.md) · 영어 원문 [`paper2/PAPER.md`](paper2/PAPER.md) · 검증 그림 [`paper2/figures/`](paper2/figures/) (`fig1~fig8`)
- **논문 1 (1.0판, 2026-10-23 — 다미 1판 & 봉인 시험 v1, 원판 보존)**: 한국어 [`paper1/PAPER_ko.pdf`](paper1/PAPER_ko.pdf) ([마크다운](paper1/PAPER_ko.md)) · 영어 [`paper1/PAPER.pdf`](paper1/PAPER.pdf) ([마크다운](paper1/PAPER.md))
- **세이브 포인트 v2 (1.1판, 2026-11-05 — 봉인 시험 v2 덧붙임)**: [`paper1/SAVEPOINT_v2_ko.md`](paper1/SAVEPOINT_v2_ko.md) (영어: [`paper1/SAVEPOINT_v2.md`](paper1/SAVEPOINT_v2.md))
- **보관과 DOI**: Zenodo, [10.5281/zenodo.23585254](https://doi.org/10.5281/zenodo.23585254) (1.0판; 이후 GitHub 릴리스마다 새 DOI 부여).
- English guide: [`README.md`](README.md)

## 한눈에 보는 4개 판본 연구 여정
| 판본 | 핵심 구조 | 주요 실증 성과 | 상태 |
|---|---|---|---|
| **다미 1판** *(Helix Gold v1)* | 내부 모방(입력 = 정답), 순간 주머니 GRA, 닫힌 방법 층(`+0.050`) | 자기 세상 `0.90~1.00`; **봉인 시험 v1·v2·v3: `0/10`** (정직한 비전이 진단) | **`paper1/`** 공개 (`v1.0–v1.1`) |
| **다미 2판** *(발견 214~244)* | 모양·개체·자리 분리, 순서·받침 음운 읽기, 들어 올림 책(깃발 37) | **봉인 시험 v4: `max 10/10 (27/27)`, `learn 10/10 (27/27)`**, 기준선 7벌 `0/10`; 설계 밖 새 동사 `0.022` | **`paper2/`** 기록 |
| **다미 3판** *(발견 245~409)* | 6좌표 중첩 장면 그래프, 15정의·7공리, 234규칙 도서관, 깸-잠 프로그램 합성 | **봉인 시험 v4: 낱말 뜻 없이 `10/10 (24/27)`**, 11개 물리 법칙 자가 재합성, 1학년 잣대 44세상 ~`1.000`; 스위치 96개 기호 천장 확인 | **2026-12-10 공식 중단·아카이브** (`9737f84`), **`paper2/`** 기록 |
| **다미 4판** *(**Helix v6.0 → Step 4**, 탄생일 2026-12-13)* | **0% Attention · 0% Softmax** 파동-물리(`10 ACTIVE_CORE`) + 자유 한·영 생성기(`665K`) + `Q9-Branch` & 양방향 인코더 + `Dami Studio` + `2,632p` 고정 백과사전 v5 | **v6.0 8대 기둥 3-시드 `3/3`** · **Stage 1~4B 전원 통과** · **Step 4 8학년(`4,231`건·`D=1024`) 수정 후 `92.6% (50/54)` · 로딩 `32.7×`** · **실전 674문항 수능 `24/674 (3.6%)`, 기권 `79.4%`** | **8학년 교과 수료 & 실전 674문항 정직 감사 완료** (`ff7d56d`), **`paper2/`** 기록 |

## 세 초기 학습자 (봉인 시험 v1~v2)
| 공개 이름 | 몸 | 작업 이름 | 현재 상태 |
|---|---|---|---|
| **Helix Gold** | 1판 GRA → 2·3판 기호 → 4판 파동-물리(**Helix v6.0**) | 보이저("다미") | **4판 v6.0 기본 고정** (1~3판 아카이브) |
| **Helix Teal** | 작은 트랜스포머(`s1+win2+me`) | 파이오니어("아라") | 2026-11-11 일시 중지 (v3 몸 고정) |
| **Helix Blue** | BatonNet(`sia-conv-v27`) — 뇌 원리 격자 + 해마 기억 | 뉴호라이즌스("시아") | 2026-11-11 일시 중지 (v3 몸 고정) |

## 폴더 구성
| 폴더 | 내용 |
|---|---|
| **`paper2/`** | **2.2판 통합 논문 (*파동이야말로 모든 것을 아우른다*)**(`PAPER_ko.md`, `PAPER.md`, `README.md`) — 다미 1~3판 아카이브, Helix v6.0 3-시드 고정, Stage 1~4B, Step 3 `Dami Studio`, Step 4 8학년 성장 및 실전 674문항 수능 진단·그림 8종(`figures/fig1~fig8`) |
| `paper1/` | 1.0판 논문 원판(`PAPER_ko.pdf`, `PAPER.pdf`), 그림, 검토 기록, 세이브 포인트 v2(`SAVEPOINT_v2_ko.md`) |
| `exam/`, `exam_spec/`, `exam_dev/` | 공용 봉인 시험 생성기·채점기·기준선 및 연 판 **v1 · v2**와 열쇠 |
| `answers/v1/`, `answers/v2/`, `answers/v2_shuffle/` | v1 · v2 채점 답안 |
| `helix_gold/` | 다미 1판 코드, 발견 1~199 기록, 장부, `exam_grade_v1/` · `exam_grade_v2/` |
| `archive/2026-10-07/` | 논문 1 이전 공개 준비 초안 |

## 이용 조건
- 코드: MIT([`LICENSE`](LICENSE)).
- 글·그림·기록(논문, `*.md`, `*.out`, 답 파일): [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/deed.ko).

## 저자와 AI 사용
저자 **isolesta-hue**가 유일한 사람 저자이며 연구 물음, 핵심 아이디어, 통과선, 모든 승격·중단 결정에 책임을 진다. AI 시스템은 저자가 아니다. **Claude (Anthropic, Claude Code)**가 다미 1~3판, 아라·시아, 봉인 시험 v1~v4 및 논문 1.0·세이브 포인트 v2를 구현·기록했고, **Gemini / Antigravity (Google)**가 다미 4판(`Helix v4→v5.5→v6.0`, `coord-space-ai`)의 구현, 3-시드 GPU 검증, DNA 보관소 고정 및 논문 2.0 작성을 수행했다. 아이디어 토론에는 ChatGPT와 Gemini를 활용했으며, 모든 학습·시험 자료는 결정론적 코드 생성기로 제작했다.
