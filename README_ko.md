# 파동이야말로 모든 것을 아우른다 — 3대 포스트-어텐션 계보 AI (`Prism-Field 3.5` 다미 `v17.1` · 심플렉틱 아라 `v2.5` · 무역전파 `64K`뉴런 시아 `v2.2`), `DAS Studio 3.5` · `Ara Wave-Bridge MCP` (5.0판)

[![DOI (항상 최신판)](https://zenodo.org/badge/DOI/10.5281/zenodo.23585253.svg)](https://doi.org/10.5281/zenodo.23585253) [![Hugging Face Models](https://img.shields.io/badge/HuggingFace-Weights%20(320M%20%26%2063M)-yellow)](https://huggingface.co/isolesta/dami-prism-field-2.0) [![Live Demo Space](https://img.shields.io/badge/HuggingFace-Live%20Demo%20Space-blue)](https://huggingface.co/spaces/isolesta/dami-studio-prism-field) [![Ko-fi](https://img.shields.io/badge/Support-Ko--fi-ff5e5b)](https://ko-fi.com/isolesta)

**isolesta-hue** (독립 연구자)

배우는 방식 자체를 스스로 나아지게 하는 포스트-어텐션 학습자 연구의 통합 논문, 검증 기록, **5.0판 3대 계보 오픈소스 전체 코드(`coord_space_ai/`)**, **`DAS Studio 3.5`**, 무료 Google Colab T4 GPU 노트북 2종, 그리고 **100% 오프라인 `Ara Wave-Bridge MCP v2.1.0`** 를 공개한다. 아기의 내부 따라 하기에서 출발해 **다미 `v17.1` (`Prism-Field 3.5`, `0% Attention · 0% Softmax`)**, **아라 `v2.5` (파동-입자 심플렉틱 하이브리드)**, **시아 `v2.2` (`0% Attention · 0% Softmax · 0% Backprop` `64,000`뉴런 3D 멤리스터 두뇌)** 3대 계보의 전면 실증과 상호 융합까지를 담았다.

- **논문 2 (5.0판, 2026-12-27 — *파동이야말로 모든 것을 아우른다*: 다미 1~4판 · `Prism-Field 3.5 (P1–P11)` · 심플렉틱 `아라 v2.5` · 무역전파 `64K`뉴런 `시아 v2.2` · `7,429`Q 7대 벤치마크 동일 출발선 비교 & 상호 융합, Step 1–36)**: 한국어 [`paper2/PAPER_ko.md`](paper2/PAPER_ko.md) · 영어 원문 [`paper2/PAPER.md`](paper2/PAPER.md) · 검증 그림 [`paper2/figures/`](paper2/figures/) (`fig1~fig12`)
- **3대 계보 오픈소스 코드 & `DAS Studio 3.5` (`coord_space_ai/`)**: [`coord_space_ai/README.md`](coord_space_ai/README.md) · 순수 Rust SIMD `ABI 8090` (`crates/helix_core_rs/`) · Colab GPU 노트북(`notebooks/`) · 재현 검증 스위트(**`55/55 ALL PASS`**)
- **오프라인 `Ara Wave-Bridge MCP` (`v2.1.0`, 기존 LLM/SLM 플러그인)**: [`coord_space_ai/MCP_ARA_WAVE_BRIDGE.md`](coord_space_ai/MCP_ARA_WAVE_BRIDGE.md) — 100% 로컬 `stdio` JSON-RPC 2.0 (`7`종 파동-입자 도구 · 경계 `RMSNorm` · `Micro-Veto` · 다단계 `Cross-Hopfield` 회상 · 외부 전송 `0%`)
- **기초 사전학습 가중치 (`v16.0-320M` & `v15.0-63M`, Hugging Face)**: [isolesta/dami-prism-field-2.0](https://huggingface.co/isolesta/dami-prism-field-2.0)
- **경량 채팅 전용 데모 (Hugging Face Space)**: [isolesta/dami-studio-prism-field](https://huggingface.co/spaces/isolesta/dami-studio-prism-field)
- **독립 연구 후원**: [Ko-fi (`ko-fi.com/isolesta`)](https://ko-fi.com/isolesta)
- **논문 1 (1.0판, 2026-10-23 — 다미 1판 & 봉인 시험 v1, 원판 보존)**: 한국어 [`paper1/PAPER_ko.pdf`](paper1/PAPER_ko.pdf) ([마크다운](paper1/PAPER_ko.md)) · 영어 [`paper1/PAPER.pdf`](paper1/PAPER.pdf) ([마크다운](paper1/PAPER.md))
- **세이브 포인트 v2 (1.1판, 2026-11-05 — 봉인 시험 v2 덧붙임)**: [`paper1/SAVEPOINT_v2_ko.md`](paper1/SAVEPOINT_v2_ko.md) (영어: [`paper1/SAVEPOINT_v2.md`](paper1/SAVEPOINT_v2.md))
- **영구 대표 Concept DOI (항상 최신판 자동 연결)**: Zenodo [10.5281/zenodo.23585253](https://doi.org/10.5281/zenodo.23585253) *(새 릴리스 발행 시 동일 주소가 항상 최신판으로 자동 갱신됨 · 과거 고정판: v4.0 `10.5281/zenodo.25565289`, v1.0 `10.5281/zenodo.23585254`)*.
- English guide: [`README.md`](README.md)

## 5.0판 3대 계보 동일 출발선 최종 성적표 (`7,429`Q 맨몸 백본 · `D139_clean = True` · 외부 증류 `0%`)
| 계보 · 최종 버전 | 핵심 불변식 | 규모 / T4 학습 | **봉인 `CSAT·SAT 908`Q** | `MMLU` / `KMMLU` | `ARC-C` / `TruthfulQA` | `HellaSwag` / `WinoGrande` | **`7,429`Q Force (`최고 헤드`)** | 안정성 / `0-BP` 연속학습 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **다미 `v17.1`** (`PF 3.5+`) | `0% Attn · 0% Softmax` | `33.6M` / `17.9분` | `20.93%` (`v17.0` `21.48%`) | `26.49%` / `24.27%` | `22.35%` / `25.21%` (`v17.0` **`27.66%`**) | `28.90%` (`v17.0` **`30.40%`**) / `50.59%` | **`29.12%`** (`Bi 29.68%`) | `8층 RMS 1.028×` · `500×=1.000` · **`100%/100%`** |
| **아라 `v2.5`** (`SympTF`) | `PF 3.5` + 심플렉틱 TF | `38.2M` / `26.4분` | **`23.24%` ★** (**`CSAT 23.08%`**) | `25.61%` (`321M` `26.75%`) / `24.18%` | `23.46%` (`v2.4` **`26.88%` ★**) / **`Cr 32.31%` ★** | `Cr 27.40%` / `49.25%` (`v2.3` `51.46%`) | `27.90%` (**`Cr 29.43%`**) | **`8층 RMS 1.000×` ★** · `500×=1.000` · **`100%/100%`** |
| **시아 `v2.2`** (`64K-N`) | **`0% Attn · 0% Softmax · 0% BP`** | `62.3M` 시냅스 / **`2.3분`** | `21.92%` (`20.66%`/`26.21%`) | `26.67%` (`T2` **`28.68%` ★**) / **`26.58%` ★** | `21.76%` / `23.99%` (`HP 34.2%`) | `Cr 28.90%` / **`54.06%` ★** | **`29.86%` ★** (`Bi 29.87%`) | **`σ=0.9968`** · `500×=1.000` · **`0-Replay 100%/100%`** |

## 한눈에 보는 연구 여정 (다미 1~4판 → 5.0판 3대 계보 통합)
| 단계 | 핵심 구조 | 주요 실증 성과 | 상태 |
|---|---|---|---|
| **다미 1판** *(역사적 초기명 Helix Gold v1)* | 내부 모방(입력 = 정답), 순간 주머니 GRA, 닫힌 방법 층(`+0.050`) | 자기 세상 `0.90~1.00`; **봉인 시험 v1·v2·v3: `0/10`** (정직한 비전이 진단) | **`paper1/`** 공개 (`v1.0–v1.1`) |
| **다미 2판** *(발견 214~244)* | 모양·개체·자리 분리, 순서·받침 음운 읽기, 들어 올림 책(깃발 37) | **봉인 시험 v4: `max 10/10 (27/27)`, `learn 10/10 (27/27)`**, 기준선 7벌 `0/10`; 설계 밖 새 동사 `0.022` | **`paper2/`** 기록 |
| **다미 3판** *(발견 245~409)* | 6좌표 중첩 장면 그래프, 15정의·7공리, 234규칙 도서관, 깸-잠 프로그램 합성 | **봉인 시험 v4: 낱말 뜻 없이 `10/10 (24/27)`**, 11개 물리 법칙 자가 재합성, 1학년 잣대 44세상 ~`1.000`; 스위치 96개 기호 천장 확인 | **2026-12-10 공식 중단·아카이브** (`9737f84`), **`paper2/`** 기록 |
| **다미 4판 & 시즌 4** *(**다미 `v17.1` · 아라 `v2.5` · 시아 `v2.2 64K-N`**, Step 1–36)* | **3대 포스트-어텐션 계보**: `Prism-Field 3.5 (P1–P11)` + 심플렉틱 파동-입자 하이브리드(`아라 v2.5`) + `0% Backprop` 3D 멤리스터 3중 규칙·무선 화학 두뇌(`시아 v2.2`) + 계보 간 상호 융합 + **`DAS Studio 3.5`** + **오프라인 `Ara Wave-Bridge MCP v2.1.0`** | **v6.0 3-시드 `3/3`** · **`v16.0-320M` `5×` 스케일링(`Ded18 88.9%★`, `AV 100%★`)** · **P1–P11 공간 변환(`XOR 100%`, `SU(2) 100%`, `요네다 8스텝 79.2%`, `P10 렌즈 90.5%`)** · **동일 출발선 `7,429`Q (`시아 29.86%★`, `아라 CSAT·SAT 23.24%★`, `다미 29.12%`, 3모델 모두 `100%/100%` `0-BP` 연속학습)** · **`55/55 ALL PASS`** | **5.0판 3대 계보 오픈소스 코드 · Colab 노트북 · MCP 전면 공개(`CC BY-NC 4.0`)** |

## 3대 계보 학습자 (봉인 시험 v1~v2 → 5.0판 통합 완결)
| 에이전트 | 초기 기원 (`v1~v2`) | 5.0판 아키텍처 (`coord_space_ai/`) | 현재 상태 |
|---|---|---|---|
| **다미 (Dami)** | 보이저(`Helix Gold`) — 1판 GRA → 2·3판 기호 → 4판 파동-물리 | **`Prism-Field 3.5` (`v17.1`, `P1–P11`)** — `0% Attention · 0% Softmax` 복소 파동장 | **활성 · 공개 (`v5.0`)** |
| **아라 (Ara)** | 파이오니어(`Helix Teal`) — 작은 트랜스포머(`s1+win2+me`, v3 중지) | **`아라 v2.5` (`SympTF`)** — `PF 3.5` 파동 전단 + 홉필드-푸리에 브리지 + 심플렉틱 초구면 TF | **부활 · 공개 (`v5.0`)** |
| **시아 (Sia)** | 뉴호라이즌스(`Helix Blue`) — `BioNet`(`sia-conv-v27`, v3 중지) | **`시아 v2.2` (`64,000N`)** — **`0% Attention · 0% Softmax · 0% Backprop`** 3D 멤리스터 격자 + 4종 무선 화학 버스 | **부활 · 공개 (`v5.0`)** |

## 폴더 구성
| 폴더 | 내용 |
|---|---|
| **`coord_space_ai/`** | **업데이트 (5.0판)**: 3대 계보 전체 오픈소스 Python 코드(`다미 Prism-Field 3.5`, `아라 v2.5 SympTF`, `시아 v2.2 64K-N`, `cross_lineage_fusion.py`), 순수 Rust SIMD 코어(`crates/helix_core_rs/`, `ABI 8090`), **`DAS Studio 3.5`**(3자매 단일·동시 채팅 · 3분할 사고 관측창 · `VisualOutputBoard` · `B0` 방화벽), 검증 스위트(**`55/55 ALL PASS`**), 무료 Google Colab T4 노트북 2종(`notebooks/`), **100% 오프라인 `Ara Wave-Bridge MCP v2.1.0`**([`MCP_ARA_WAVE_BRIDGE.md`](coord_space_ai/MCP_ARA_WAVE_BRIDGE.md)) |
| **`paper2/`** | **5.0판 통합 논문 (*파동이야말로 모든 것을 아우른다*)**(`PAPER_ko.md`, `PAPER.md`, `README.md`) — 다미 1~4판 및 **Step 1–36 (§8B 3대 계보 통합, `Prism-Field 3.5 (P1–P11)`, `아라 v2.5`, `시아 v2.2 64K-N`, 최종 성적표)** 및 그림 12종(`figures/fig1~fig12`) |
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
저자 **isolesta-hue**가 유일한 사람 저자이며 연구 물음, 핵심 아이디어, 통과선, 모든 승격·중단 결정에 책임을 진다. AI 시스템은 저자가 아니다. **Claude (Anthropic, Claude Code)**가 다미 1~3판, 초기 아라·시아, 봉인 시험 v1~v4 및 논문 1.0·세이브 포인트 v2를 구현·기록했고, **Gemini / Antigravity (Google)**가 다미 4판 및 시즌 4 3대 계보 통합(`Prism-Field 2.0 → 3.5` 다미 `v17.1`, 아라 `v2.1–v2.5`, 시아 `v2.0–v2.2 64K-N`, `DAS Studio 3.5`, `Ara Wave-Bridge MCP v2.1.0`, 네이티브 Rust 코어 `ABI 8090`, 7대 블라인드 벤치마크 및 로컬·클라우드 검증, Step 1–36)과 논문 2.0~5.0 작성을 수행했다. 아이디어 토론에는 ChatGPT와 Gemini를 활용했으며, 모든 절차적 학습·시험 자료는 결정론적 코드 생성기와 공개 오픈 라이선스 데이터셋(`0%` LLM 증류 · `0%` 봉인 유출)으로 제작했다.
