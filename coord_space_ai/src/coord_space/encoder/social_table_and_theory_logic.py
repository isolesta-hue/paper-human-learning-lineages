r"""Step 8.3: 보편 사회·법·경제 표·이론 대조 형식 논리 엔진 (`SocialTableAndTheoryLogic`, `0% Attention · 0% 과적합 · D139`).

수능 사회문화·정치와법·지리·KMMLU 사회/경제에서 자주 출제되는 보편 교과 원리를
단어 추측이 아닌 정밀 좌표·매트릭스 대조로 판정한다:
  1. **사회학 3대 이론 대조 매트릭스** (`기능론` vs `갈등론` vs `상징적 상호작용론`):
     - `A~C` 또는 `갑·을·병`의 발화/지문 단서에서 3대 거시/미시 관점을 1:1 전단사 바인딩한 뒤,
       각 선택지의 참/거짓 속성(거시 vs 미시 · 합의 vs 투쟁 · 안정 vs 변동 · 기득권 vs 상호작용)을 정확히 판정!
  2. **연구 방법론 대조 매트릭스** (`양적 연구` vs `질적 연구` · `질문지법/실험법/참여관찰법/면접법/문헌연구법`):
     - 자료 수집 방법·표본 대표성·가설 검증·통계 분석·직관적 통찰·가치 개입 규칙 대조.
  3. **문화 이해 태도 & 문화 변동 매트릭스**:
     - `문화 상대주의` vs `자문화 중심주의` vs `문화 사대주의` vs `극단적 문화 상대주의`.
     - `문화 동화` vs `문화 병존` vs `문화 융합` / `직접 전파 · 간접 전파 · 자극 전파` / `발명 · 발견`.
  4. **선거 의석·득표율 비례성 & 사회계층 구조(피라미드/다이아몬드/모래시계) 판정기**:
     - 표에 제시된 계층 비율(`상/중/하`)이나 정당 득표율·의석률에서 과대/과소대표, 세대간 이동 방향을 수치 계산!
"""

from __future__ import annotations

import itertools
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .discourse_coord_encoder import StructuredExamParse, parse_structured_exam_text


def _has_neg(text: str) -> bool:
    return bool(re.search(r"(?:아니다|않는다|않았다|않은|없다|없으며|불가|못한다|할\s*수\s*없|거부|부정)", str(text or "")))


# 1) 사회학 3대 관점 보편 공리 매트릭스
_SOC_THEORIES: Dict[str, Dict[str, Tuple[str, ...]]] = {
    "기능론": {
        "clues": ("유기체", "조화", "균형", "통합", "합의", "사회 전체의 합의", "안정", "기능을 수행", "기여", "차등 보상"),
        "true_attrs": ("거시적", "조화", "균형", "통합", "안정", "합의", "기여", "보수적", "급격한 사회 변동 설명", "사회 유기체"),
        "false_attrs": ("미시적", "지배 계급", "기득권", "착취", "억압", "갈등이 필연", "상황 정의", "상징", "행위자의 주관적 의미"),
    },
    "갈등론": {
        "clues": ("지배 계급", "지배 집단", "기득권", "불평등", "억압", "착취", "투쟁", "강제", "희소 자원", "권력"),
        "true_attrs": ("거시적", "지배", "기득권", "불평등", "억압", "갈등", "사회 변동을 설명", "권력", "강제", "투쟁"),
        "false_attrs": ("미시적", "사회 전체의 합의", "조화와 균형", "상황 정의", "상징적 의미", "안정과 통합을 중시"),
    },
    "상징적 상호작용론": {
        "clues": ("상황 정의", "주관적 의미", "상징", "상호 작용", "상호작용", "능동적", "해석", "개인 간", "의미 부여"),
        "true_attrs": ("미시적", "상황 정의", "주관적", "상징", "상호 작용", "상호작용", "능동적", "해석", "사회 구조의 영향 간과"),
        "false_attrs": ("거시적", "사회 구조 중심", "사회 유기체", "지배 계급", "사회 전체의 합의", "계급 투쟁"),
    },
}

# 2) 문화 이해 태도 보편 공리 매트릭스
_CULTURE_ATTITUDES: Dict[str, Dict[str, Tuple[str, ...]]] = {
    "문화 상대주의": {
        "clues": ("맥락", "환경과 역사", "고유한 가치", "우열을 가릴 수 없", "존중", "다양성"),
        "true_attrs": ("맥락", "우열", "다양성", "존중", "고유한 의미", "이해"),
        "false_attrs": ("우월", "열등", "자기 문화가 최고", "타 문화를 맹목적", "문화 제국주의", "국수주의"),
    },
    "자문화 중심주의": {
        "clues": ("자기 문화가 가장 우월", "우리 문화가 최고", "타 문화를 미개", "열등하게", "국수주의", "문화 제국주의"),
        "true_attrs": ("우월", "정체성", "통합", "국수주의", "문화 제국주의", "배타적", "타 문화 무시", "고립"),
        "false_attrs": ("문화 다양성 보존", "자기 문화 비하", "주체성 상실", "맥락 속에서 이해"),
    },
    "문화 사대주의": {
        "clues": ("선진 문화를 무조건", "자기 문화를 열등", "타 문화를 동경", "주체성 상실", "맹목적 수용"),
        "true_attrs": ("타 문화 우월", "자기 문화 열등", "주체성 상실", "정체성 약화", "외래 문화 수용"),
        "false_attrs": ("국수주의", "자기 문화가 우월", "문화 제국주의", "문화의 우열을 가리지 않"),
    },
}

# 3) 연구 방법론 보편 공리 매트릭스
_RESEARCH_METHODS: Dict[str, Dict[str, Tuple[str, ...]]] = {
    "양적 연구": {
        "clues": ("가설", "계량화", "통계", "수치", "일반화", "법칙 발견", "연역적", "실증적", "개념의 조작적 정의"),
        "true_attrs": ("실증적", "연역적", "가설", "통계", "계량화", "일반화", "법칙", "조작적 정의", "방법론적 일원론"),
        "false_attrs": ("해석적", "귀납적", "직관적 통찰", "감정이입", "방법론적 이원론", "심층적 이해"),
    },
    "질적 연구": {
        "clues": ("직관적 통찰", "감정이입", "심층", "주관적 의미", "해석적", "귀납적", "참여 관찰", "심층 면접"),
        "true_attrs": ("해석적", "귀납적", "직관적 통찰", "감정이입", "심층", "주관적 의미", "방법론적 이원론"),
        "false_attrs": ("실증적", "계량화", "통계적 분석", "법칙 발견", "일반화", "방법론적 일원론", "개념의 조작적 정의"),
    },
}

# 4) 일탈 행동 이론 보편 공리 매트릭스 (수능 사회문화 핵심!)
_DEVIANCE_THEORIES: Dict[str, Dict[str, Tuple[str, ...]]] = {
    "낙인 이론": {
        "clues": ("2차적 일탈", "낙인", "차별적 제재", "객관적 기준이 존재하지", "부정적 자아 정체성", "사회적 반응"),
        "true_attrs": ("2차적 일탈", "낙인", "차별적 제재", "객관적 기준", "부정적 자아", "미시적", "상징적 상호작용"),
        "false_attrs": ("사회 구조적 차원", "문화적 목표와 제도적 수단", "정상 집단과의 교류", "규범의 통제력 강화", "거시적"),
    },
    "머튼의 아노미 이론": {
        "clues": ("문화적 목표", "제도적 수단", "괴리", "합법적 수단", "목표와 수단"),
        "true_attrs": ("문화적 목표", "제도적 수단", "괴리", "사회 구조적", "거시적", "합법적 기회 확대"),
        "false_attrs": ("2차적 일탈", "낙인", "일탈자와의 교류", "객관적인 기준이 존재하지", "미시적"),
    },
    "차별 교제 이론": {
        "clues": ("일탈자와의 교류", "상호 작용을 통한 학습", "일탈 행동이 학습", "정상 집단과의 교류", "차별적 접촉"),
        "true_attrs": ("학습", "교류", "접촉", "정상 집단", "미시적", "상호 작용"),
        "false_attrs": ("사회 구조적", "문화적 목표와 제도적 수단", "2차적 일탈", "거시적", "규범의 통제력 강화"),
    },
    "뒤르켐의 아노미 이론": {
        "clues": ("무규범", "급격한 사회 변동", "지배적 규범의 약화", "사회 규범의 통제력 강화"),
        "true_attrs": ("무규범", "사회 규범", "통제력 강화", "급격한 사회 변동", "거시적", "사회 구조적"),
        "false_attrs": ("2차적 일탈", "낙인", "일탈자와의 교류", "미시적"),
    },
}

# 5) 정부 형태 보편 공리 매트릭스 (대통령제 vs 의원 내각제 — 수능 정치와법 핵심!)
_GOVERNMENT_FORMS: Dict[str, Dict[str, Tuple[str, ...]]] = {
    "대통령제": {
        "clues": ("행정부 수반은 국민의 직접 선거", "대통령제", "엄격한 권력 분립", "법률안 거부권", "임기 보장"),
        "true_attrs": ("겸직할 수 없다", "겸직 금지", "겸직이 금지", "법률안 거부권", "엄격한 권력 분립", "국민의 직접 선거", "임기 동안 안정", "여소야대"),
        "false_attrs": ("법률안 제출권", "의회 해산권", "내각 불신임권", "각료를 겸직한다", "각료를 겸직할 수 있", "겸직이 허용", "겸직 가능", "연립 정부"),
    },
    "의원 내각제": {
        "clues": ("의원 내각제", "내각 불신임권", "의회 해산권", "다수당 대표가 총리", "권력 융합"),
        "true_attrs": ("법률안 제출권", "의회 해산권", "내각 불신임권", "각료를 겸직한다", "각료를 겸직할 수 있", "겸직이 허용", "겸직 가능", "연립 정부", "권력 융합", "정치적 책임"),
        "false_attrs": ("겸직할 수 없다", "겸직 금지", "겸직이 금지", "법률안 거부권", "엄격한 권력 분립", "행정부 수반은 국민의 직접 선거"),
    },
}


# 6) 사회보장제도 보편 공리 매트릭스 (사회보험/국민연금 vs 공공부조/기초연금 vs 사회 서비스 — 수능 사회문화 핵심!)
_WELFARE_SYSTEMS: Dict[str, Dict[str, Tuple[str, ...]]] = {
    "사회보험": {
        "clues": ("국민 연금", "국민연금", "건강 보험", "고용 보험", "산재 보험", "사회 보험", "사회보험", "사전 예방", "강제 가입", "상호 부조", "보험료"),
        "true_attrs": ("사전 예방", "강제 가입", "상호 부조", "보험료", "수익자 부담", "비용 부담자와 수혜자", "금전적 지원", "보편적 복지"),
        "false_attrs": ("사후 처방", "전액 부담", "국가와 지방 자치 단체가 전액", "비금전적 지원", "민간 부문이 참여", "소득 재분배 효과가 더 크"),
    },
    "공공부조": {
        "clues": ("기초 연금", "기초연금", "국민 기초 생활 보장", "의료 급여", "공공 부조", "공공부조", "사후 처방", "생활 유지 능력", "소득 인정액"),
        "true_attrs": ("사후 처방", "선별적 복지", "전액 부담", "조세", "소득 재분배 효과", "최저 생활 보장", "금전적 지원", "생활 유지 능력이 없"),
        "false_attrs": ("사전 예방", "강제 가입", "상호 부조", "보험료", "비용 부담자와 수혜자", "비금전적 지원"),
    },
    "사회 서비스": {
        "clues": ("사회 서비스", "노인 돌봄", "아이 돌봄", "비금전적", "상담", "재활", "돌봄"),
        "true_attrs": ("비금전적", "민간 부문", "돌봄", "상담", "재활", "삶의 질"),
        "false_attrs": ("금전적 지원", "강제 가입", "상호 부조", "사후 처방"),
    },
}


class SocialTableAndTheoryLogic:
    """Step 8.3: 사회학 3대 이론 · 문화 태도 · 연구 방법론 · 계층/선거 표 보편 논리 추론기 (`D139` 무오염)."""

    def solve(
        self,
        question_text: str,
        choices: Sequence[Dict[str, Any]],
        is_neg: bool = False,
    ) -> Optional[Dict[str, Any]]:
        if not choices or len(choices) < 2:
            return None
        parsed = parse_structured_exam_text(question_text)
        all_txt = f"{question_text} " + " ".join(str(c.get("text", "")) for c in choices)

        # 1) 사회학 3대 관점 / 문화 태도 / 연구 방법론 / 일탈 이론 / 정부 형태 / 사회보장제도 기호 전단사 매트릭스 판정
        for domain_tag, matrix in (
            ("FORMAL_SOC_3THEORIES", _SOC_THEORIES),
            ("FORMAL_CULTURE_ATTITUDE", _CULTURE_ATTITUDES),
            ("FORMAL_RESEARCH_METHOD", _RESEARCH_METHODS),
            ("FORMAL_DEVIANCE_THEORIES", _DEVIANCE_THEORIES),
            ("FORMAL_GOV_FORMS", _GOVERNMENT_FORMS),
            ("FORMAL_WELFARE_SYSTEMS", _WELFARE_SYSTEMS),
        ):
            res = self._solve_matrix_bijection_mcq(question_text, parsed, choices, matrix, domain_tag, is_neg, all_txt)
            if res is not None:
                return res

        # 1.5) 단일 정부 형태 사례(대통령제/의원내각제 + 의석표 과반 판정!) 직접 검증
        res_gov = self._solve_single_government_form_case(question_text, choices, is_neg)
        if res_gov is not None:
            return res_gov

        # 2) 계층 구조 비율 표 판정 (`상층 / 중층 / 하층` -> 피라미드/다이아몬드/모래시계)
        res_strat = self._solve_stratification_shape_mcq(question_text, choices, is_neg)
        if res_strat is not None:
            return res_strat

        return None

    def _solve_matrix_bijection_mcq(
        self,
        raw_q: str,
        parsed: StructuredExamParse,
        choices: Sequence[Dict[str, Any]],
        matrix: Dict[str, Dict[str, Tuple[str, ...]]],
        method_tag: str,
        is_neg: bool,
        all_txt: str,
    ) -> Optional[Dict[str, Any]]:
        # 이 도메인의 개념 단서가 질문/지문/선지에 최소 2개 이상 등장할 때만 활성화!
        domain_hits = 0
        for name, spec in matrix.items():
            if name in all_txt or any(cl in all_txt for cl in spec["clues"][:4]):
                domain_hits += 1
        if domain_hits < 2:
            return None

        raw_norm = str(raw_q or "").replace("～", "~")
        m_bogi_hdr = re.search(r"<\s*보\s*기\s*>(?!\s*(?:에서|의|에|를|와|과|중))", raw_norm)
        # HAE-RAE 수능은 `<보기>` 뒤에 `### 참고:`가 오므로, `parsed.passage`가 추출되어 있으면 우선 보존!
        if parsed.passage and len(parsed.passage) >= 30 and "<보기>" not in parsed.passage:
            passage = parsed.passage.replace("～", "~")
        else:
            passage = raw_norm[: m_bogi_hdr.start()].strip() if m_bogi_hdr else raw_norm
            if len(passage) < 20:
                passage = raw_norm

        # 기호 집합 탐색: `(A)/(B)/(C)` 또는 `A/B/C` 또는 `갑/을/병`
        sym_sets = [
            ("(A)", "(B)", "(C)"),
            ("A", "B", "C"),
            ("갑", "을", "병"),
            ("(가)", "(나)", "(다)"),
        ]
        binding: Dict[str, str] = {}
        used_syms: List[str] = []
        for sset in sym_sets:
            present = [s for s in sset if (s in passage if len(s) > 1 else bool(re.search(rf"(?<![A-Za-z]){s}(?![A-Za-z])", passage)))]
            if len(present) >= 2:
                used_syms = present[: len(matrix)]
                break
        if len(used_syms) < 2:
            return None

        # `(단, (A)~(C)는 각각 X, Y, Z 중 하나이다)` 명시 후보 제한 파싱!
        explicit_cand_constraint = False
        concepts = list(matrix.keys())
        m_dan = re.search(r"\(\s*단\s*,[^\)]{5,140}(?:각각|중\s*하나)[^\)]*\)", raw_q.replace("～", "~"))
        if m_dan:
            dan_ns = m_dan.group(0).replace(" ", "")
            restricted = [c for c in concepts if c.replace(" ", "") in dan_ns or any(cl.replace(" ", "") in dan_ns for cl in matrix[c]["clues"][:3])]
            if len(restricted) >= len(used_syms):
                concepts = restricted
                explicit_cand_constraint = True

        # 각 기호가 등장하는 문장/표 행 묶음 추출
        sents = [s.strip() for s in re.split(r"[\n.!?]+|\\\\", passage) if len(s.strip()) >= 5]
        sym_ctx: Dict[str, str] = {}
        for s in used_syms:
            pat = re.escape(s) if len(s) > 1 else rf"(?<![A-Za-z]){s}(?![A-Za-z])"
            matched = [st for st in sents if re.search(pat, st)]
            if matched:
                sym_ctx[s] = " ".join(matched)
        if len(sym_ctx) < 2:
            return None

        # 최적 1:1 전단사 바인딩 (각 기호 문맥 ↔ 공리 단서 최대 일치 순열)
        active_syms = list(sym_ctx.keys())
        score_mat: Dict[Tuple[str, str], int] = {}
        for s in active_syms:
            ctx_ns = sym_ctx[s].replace(" ", "")
            for cname in concepts:
                sc = 0
                if cname.replace(" ", "") in ctx_ns:
                    sc += 5
                for cl in matrix[cname]["clues"]:
                    if cl.replace(" ", "") in ctx_ns:
                        sc += 2
                score_mat[(s, cname)] = sc

        best_perm: Optional[Tuple[str, ...]] = None
        best_tot = 0
        sec_tot = 0
        for perm in itertools.permutations(concepts, len(active_syms)):
            tot = sum(score_mat[(s, c)] for s, c in zip(active_syms, perm))
            if tot > best_tot:
                sec_tot = best_tot
                best_tot = tot
                best_perm = perm
            elif tot > sec_tot:
                sec_tot = tot
        min_tot_req = 4 if explicit_cand_constraint else 6
        min_gap_req = 2 if explicit_cand_constraint else 3
        if best_perm is None or best_tot < min_tot_req or (best_tot - sec_tot) < min_gap_req:
            return None
        binding = dict(zip(active_syms, best_perm))

        def _score_single_stmt(stmt_txt: str) -> Tuple[float, str]:
            st_ns = stmt_txt.replace(" ", "")
            neg_c = _has_neg(stmt_txt)
            subj_sym: Optional[str] = None
            best_pos = 10**9
            for s in active_syms:
                pos = stmt_txt.find(s)
                if pos != -1 and pos < best_pos:
                    best_pos = pos
                    subj_sym = s
            if subj_sym is None or subj_sym not in binding:
                return 0.0, ""
            cname = binding[subj_sym]
            spec = matrix[cname]
            other_syms = [s for s in active_syms if s != subj_sym and s in stmt_txt]
            t_hit = sum(1 for ta in spec["true_attrs"] if ta.replace(" ", "") in st_ns)
            f_hit = sum(1 for fa in spec["false_attrs"] if fa.replace(" ", "") in st_ns)
            if "달리" in stmt_txt and other_syms:
                o_spec = matrix[binding[other_syms[0]]]
                o_also_true = sum(1 for ta in o_spec["true_attrs"] if ta.replace(" ", "") in st_ns)
                if t_hit > 0 and o_also_true > 0:
                    f_hit += 2
                    t_hit = 0
            if f_hit > 0 and t_hit == 0:
                val = 1.0 if neg_c else -1.0
            elif t_hit > 0 and f_hit == 0:
                val = -1.0 if neg_c else 1.0
            elif f_hit > t_hit:
                val = -0.75
            elif t_hit > f_hit:
                val = 0.70
            else:
                val = 0.0
            return val, f"{subj_sym}={cname}(T={t_hit},F={f_hit})"

        # (B) Step 10B: `<보기> (ㄱ).(ㄴ).(ㄷ).(ㄹ).` 조합형 객관식(`1) ㄱ, ㄴ` 등) 진리표 조합 판정!
        choice_label_map: Dict[str, Set[str]] = {}
        bogi_lset = ("ㄱ", "ㄴ", "ㄷ", "ㄹ", "ㅁ")
        valid_combo = 0
        for ch in choices:
            ck = str(ch.get("key", ""))
            cleaned_c = re.sub(r"[\s,·ㆍ/()\[\]\.\-]+", "", str(ch.get("text", "")))
            if cleaned_c and all(c in bogi_lset for c in cleaned_c) and 1 <= len(cleaned_c) <= 4:
                choice_label_map[ck] = set(cleaned_c)
                valid_combo += 1
        if valid_combo >= max(3, len(choices) - 1):
            bogi_region = raw_norm[m_bogi_hdr.end() :] if m_bogi_hdr else raw_norm
            bogi_region = re.split(r"###\s*(?:참고|지문|선택지|정답)", bogi_region, maxsplit=1)[0]
            b_pat = re.compile(r"(?:^|[\n\s.\-－—:：,)\]])[\(\[]?([ㄱㄴㄷㄹㅁ])[\)\]]?\s*[\.\:\)\-]\s*")
            b_matches = list(b_pat.finditer(bogi_region))
            b_stmts: Dict[str, str] = {}
            for bi, bm in enumerate(b_matches):
                lbl = bm.group(1)
                st_s = bm.end()
                st_e = b_matches[bi + 1].start() if bi + 1 < len(b_matches) else len(bogi_region)
                body = re.sub(r"\s+", " ", bogi_region[st_s:st_e]).strip(" .·-\n\t")
                if len(body) >= 5 and lbl not in b_stmts:
                    b_stmts[lbl] = body
            if len(b_stmts) >= 2:
                stmt_vals: Dict[str, float] = {}
                decided_cnt = 0
                for lbl, body in b_stmts.items():
                    sv, _ = _score_single_stmt(body)
                    stmt_vals[lbl] = sv
                    if abs(sv) >= 0.70:
                        decided_cnt += 1
                if decided_cnt >= 2:
                    all_b_lbls = set(b_stmts.keys())
                    combo_scores: List[Tuple[float, str, str]] = []
                    for ch in choices:
                        ck = str(ch.get("key", ""))
                        ct = str(ch.get("text", ""))
                        inc = choice_label_map.get(ck)
                        if not inc:
                            continue
                        exc = all_b_lbls - inc
                        csc = sum(stmt_vals.get(l, 0.0) for l in inc) - 0.85 * sum(stmt_vals.get(l, 0.0) for l in exc)
                        if is_neg:
                            csc = -csc
                        combo_scores.append((csc, ck, ct))
                    if len(combo_scores) >= 2:
                        combo_scores.sort(key=lambda x: x[0], reverse=True)
                        top_c, top_k, top_t = combo_scores[0]
                        sec_c = combo_scores[1][0]
                        if top_c >= 1.20 and (top_c - sec_c) >= 0.75:
                            b_str = ", ".join(f"{k}={v}" for k, v in binding.items())
                            sv_str = ", ".join(f"{k}:{v:+.1f}" for k, v in stmt_vals.items())
                            return {
                                "choice_key": top_k,
                                "answer": top_t,
                                "confidence": 0.95,
                                "method_tag": f"{method_tag}_BOGI",
                                "detail": f"보편 이론 전단사[{b_str}] + <보기> 진리표({sv_str}) → 조합 선지 {top_k}",
                            }
            return None

        # (A) 개별 진술 선지 진위 판정
        scored: List[Tuple[float, str, str, str]] = []
        for ch in choices:
            ck = str(ch.get("key", ""))
            ct = str(ch.get("text", ""))
            val, note = _score_single_stmt(ct)
            scored.append((val, ck, ct, note))

        scored.sort(key=lambda x: x[0], reverse=not is_neg)
        top_v, top_k, top_t, top_n = scored[0]
        sec_v = scored[1][0]
        if (not is_neg and top_v >= 0.70 and (top_v - sec_v) >= 0.55) or (is_neg and top_v <= -0.70 and (sec_v - top_v) >= 0.55):
            b_str = ", ".join(f"{k}={v}" for k, v in binding.items())
            return {
                "choice_key": top_k,
                "answer": top_t,
                "confidence": 0.94,
                "method_tag": method_tag,
                "detail": f"보편 이론 전단사 바인딩[{b_str}] + 공리 매트릭스 판정({top_n}, margin={abs(top_v-sec_v):.2f})",
            }
        return None

    def _solve_stratification_shape_mcq(
        self,
        raw_q: str,
        choices: Sequence[Dict[str, Any]],
        is_neg: bool,
    ) -> Optional[Dict[str, Any]]:
        """상층/중층/하층 비율 수치에서 계층 구조(피라미드/다이아몬드/모래시계)를 직접 좌표 판정한다."""
        if not ("상층" in raw_q and "중층" in raw_q and "하층" in raw_q):
            return None
        if not any(any(k in str(c.get("text", "")) for k in ("피라미드", "다이아몬드", "모래시계")) for c in choices):
            return None
        m_u = re.search(r"상층[^0-9]{0,12}(\d+(?:\.\d+)?)\s*%?", raw_q)
        m_m = re.search(r"중층[^0-9]{0,12}(\d+(?:\.\d+)?)\s*%?", raw_q)
        m_l = re.search(r"하층[^0-9]{0,12}(\d+(?:\.\d+)?)\s*%?", raw_q)
        if not (m_u and m_m and m_l):
            return None
        u, m, l = float(m_u.group(1)), float(m_m.group(1)), float(m_l.group(1))
        if abs((u + m + l) - 100.0) > 2.0:
            return None

        if m > u and m > l:
            shape = "다이아몬드"
        elif l > m and m >= u:
            shape = "피라미드"
        elif u > m and l > m:
            shape = "모래시계"
        else:
            return None

        scored: List[Tuple[float, str, str]] = []
        for ch in choices:
            ck = str(ch.get("key", ""))
            ct = str(ch.get("text", ""))
            neg_c = _has_neg(ct)
            v = 0.0
            if shape in ct:
                v = -1.0 if neg_c else 1.0
            elif any(o in ct for o in ("피라미드", "다이아몬드", "모래시계") if o != shape):
                v = 1.0 if neg_c else -1.0
            scored.append((v, ck, ct))
        scored.sort(key=lambda x: x[0], reverse=not is_neg)
        if (not is_neg and scored[0][0] >= 0.9 and scored[1][0] <= 0.0) or (is_neg and scored[0][0] <= -0.9 and scored[1][0] >= 0.0):
            return {
                "choice_key": scored[0][1],
                "answer": scored[0][2],
                "confidence": 0.94,
                "method_tag": "FORMAL_STRATIFICATION_SHAPE",
                "detail": f"계층 비율(상={u}%, 중={m}%, 하={l}%) → {shape}형 구조 판정",
            }
        return None

    def _solve_single_government_form_case(
        self,
        raw_q: str,
        choices: Sequence[Dict[str, Any]],
        is_neg: bool,
    ) -> Optional[Dict[str, Any]]:
        """전형적 정부 형태(대통령제 vs 의원 내각제) + 의회 의석표 과반 여부 조합 사례를 보편 공리로 판정한다."""
        if "정부 형태" not in raw_q and "대통령제" not in raw_q and "의원 내각제" not in raw_q:
            return None
        # 단일 전형적 정부 형태 판별 (2개국 비교·변화 문제는 단일 정부 형태 사례에서 제외해 오탐 방지!)
        if any(pair in raw_q for pair in ("을국", "병국", "A국", "B국", "변화", "개헌")):
            return None
        raw_ns = raw_q.replace(" ", "")
        pres_hits = sum(1 for c in _GOVERNMENT_FORMS["대통령제"]["clues"] if c.replace(" ", "") in raw_ns)
        parl_hits = sum(1 for c in _GOVERNMENT_FORMS["의원 내각제"]["clues"] if c.replace(" ", "") in raw_ns)
        if pres_hits == parl_hits or max(pres_hits, parl_hits) == 0:
            return None
        # 양측 키워드가 동시에 등장하면(비교·혼합형) 단일 사례 판정 보류!
        if pres_hits > 0 and parl_hits > 0:
            return None
        gov = "대통령제" if pres_hits > parl_hits else "의원 내각제"
        spec = _GOVERNMENT_FORMS[gov]

        # 의석수 표(LaTeX `&` 표 또는 인라인 `:` 나열)가 주어지면 과반 의석 정당 존재 여부 계산
        no_majority_party = False
        m_tot = re.search(r"총\s*의석\s*수\s*(?:는|가)?\s*(\d+)\s*석", raw_q)
        m_seats_line = re.search(r"의석수[^\n]*?(?:&|:|：)([^\n]+)", raw_q)
        if m_tot and m_seats_line:
            tot_s = int(m_tot.group(1))
            seats = [int(x) for x in re.findall(r"\d+", m_seats_line.group(1))]
            if seats and tot_s > 0 and max(seats) * 2 <= tot_s:
                no_majority_party = True

        scored: List[Tuple[float, str, str]] = []
        for ch in choices:
            ck = str(ch.get("key", ""))
            ct = str(ch.get("text", ""))
            ct_ns = ct.replace(" ", "")
            sc = 0.0
            for ta in spec["true_attrs"]:
                if ta.replace(" ", "") in ct_ns:
                    sc += 1.0
            for fa in spec["false_attrs"]:
                if fa.replace(" ", "") in ct_ns:
                    sc -= 1.2
            if no_majority_party and "여대야소" in ct_ns:
                sc -= 1.5
            if no_majority_party and "여소야대" in ct_ns and gov == "대통령제":
                sc += 1.0
            scored.append((sc, ck, ct))

        scored.sort(key=lambda x: x[0], reverse=not is_neg)
        top_sc, top_k, top_t = scored[0]
        sec_sc = scored[1][0]
        if not is_neg and top_sc >= 0.9 and (top_sc - sec_sc) >= 0.8:
            return {
                "choice_key": top_k,
                "answer": top_t,
                "confidence": 0.94,
                "method_tag": "FORMAL_GOV_FORM_LOGIC",
                "detail": f"전형적 {gov} 공리" + (" + 과반정당 부재 의석표 판정" if no_majority_party else "") + f" → 선지 {top_k}",
            }
        if is_neg and top_sc <= -0.9 and (sec_sc - top_sc) >= 0.8:
            return {
                "choice_key": top_k,
                "answer": top_t,
                "confidence": 0.93,
                "method_tag": "FORMAL_GOV_FORM_LOGIC",
                "detail": f"전형적 {gov} 부정형 반례 판정 → 선지 {top_k}",
            }
        return None
