r"""Step 5.6: 유의어·환언(Paraphrase)·반의어 파동 사전 (`HelixSynonymWaveLexicon`, `0% Attention · O(1)`).

설계 원칙:
  - 수능·KMMLU·SAT 독해에서 지문과 선지가 "같은 뜻을 다른 단어(유의어/환언)"로 바꿔 표현할 때
    표면 어휘 불일치로 놓치는 병목을 `0% Attention` 결정론적 의미 클러스터 + 복소 위상 일치로 해소한다.
  - 2계층 초경량 구조 (4GB 저사양 PC에서 `< 0.3s` 로드, `O(1)` 해시 조회):
      1. **내장 핵심 학술·상식 유의어/반의어 코어 (한·영)**: 네트워크/외부 파일 없이도 즉시 작동.
      2. **외부 합법 오픈 확장 팩 (`helix_synonym_wave_v1.json.gz`, ~2MB)**:
         Princeton WordNet 3.1 (BSD) 영어 유의어·반의어·상위어 + 한국어 유의어·사자성어·속담 +
         ConceptNet/Wikimedia 오픈 인과 상식 연결망을 클라우드에서 정제해 오프라인 탑재.
"""

from __future__ import annotations

from functools import lru_cache
import gzip
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

_KO_SUFFIXES: Tuple[str, ...] = (
    "하였다", "되었다", "시킨다", "시키는", "시켰다", "한다는", "된다는",
    "한다", "하는", "했다", "되는", "된다", "됐다", "하다", "되다", "이다",
    "이고", "이며", "이나", "이라", "라는", "에서", "으로", "에게", "부터",
    "까지", "처럼", "보다", "적인", "하게", "하고", "하며", "하여", "해서",
    "은", "는", "이", "가", "을", "를", "의", "에", "도", "만", "과", "와", "로", "적",
)


@lru_cache(maxsize=16384)
def _ko_root_variants(tok: str) -> Tuple[str, ...]:
    """한국어 어절/용언에서 기본형 및 어근 후보를 O(1)로 추출한다."""
    s = str(tok or "").strip().lower()
    if not s or s.isascii():
        return (s,) if s else ()
    out = [s]
    if len(s) >= 3:
        for suf in _KO_SUFFIXES:
            if s.endswith(suf) and len(s) - len(suf) >= 2:
                stem = s[: -len(suf)]
                if stem not in out:
                    out.append(stem)
                if f"{stem}하다" not in out and len(stem) <= 4:
                    out.append(f"{stem}하다")
                break
    return tuple(out)

# ----------------------------------------------------------------------
# 1. 내장 한·영 학술/교과/일상 핵심 유의어 클러스터 (100% 범용 어휘 지식!)
# ----------------------------------------------------------------------

_BUILTIN_SYNONYM_CLUSTERS: Tuple[Tuple[str, ...], ...] = (
    # --- 변화 · 방향 · 규모 ---
    ("증가", "상승", "확대", "증대", "신장", "늘어", "커지", "높아", "팽창", "성장이", "확장"),
    ("감소", "하락", "축소", "저하", "줄어", "작아", "낮아", "위축", "감퇴", "둔화", "쇠퇴"),
    ("유지", "보존", "지속", "존속", "고수", "지키", "보전", "안정"),
    ("변화", "변동", "전환", "개혁", "혁신", "변혁", "바뀌", "달라지"),
    # --- 인과 · 논리 · 서술 ---
    ("원인", "이유", "요인", "계기", "배경", "근거", "발단", "기원", "유발"),
    ("결과", "귀결", "산출", "성과", "효과", "영향", "파급", "초래"),
    ("비판", "반박", "지적", "문제제기", "부정", "반대", "비난", "회의"),
    ("옹호", "지지", "찬성", "긍정", "동의", "수용", "인정", "찬동"),
    ("주장", "견해", "입장", "관점", "논지", "시각", "태도", "의견"),
    ("증명", "입증", "검증", "확인", "규명", "밝히", "실증"),
    ("가정", "전제", "가설", "추정", "예측", "추론"),
    ("비교", "대조", "차이", "대비", "상반", "구별", "구분"),
    ("유사", "비슷", "공통", "동일", "흡사", "상통", "일치"),
    ("예외", "제외", "특수", "벗어나", "해당하지"),
    # --- 법 · 정치 · 사회 · 윤리 ---
    ("권한", "권리", "권능", "자격", "기능", "역할"),
    ("의무", "책임", "책무", "필수", "강제", "부과"),
    ("금지", "제한", "차단", "불허", "배제", "억제", "방지", "막다", "막는"),
    ("허용", "허가", "승인", "인정", "보장", "부여"),
    ("갈등", "대립", "충돌", "마찰", "분쟁", "투쟁", "다툼"),
    ("조화", "균형", "협조", "협력", "통합", "화합", "합의", "견제"),
    ("보편", "일반", "공통", "전반", "전체", "객관"),
    ("특수", "개별", "고유", "독특", "국지", "특정"),
    ("전통", "관습", "인습", "관례", "유산", "고유", "기존"),
    ("민주", "국민주권", "대의", "참정", "선거", "투표", "선출"),
    ("독재", "전제", "권위주의", "압제", "전횡", "독점"),
    ("자유", "자율", "독립", "해방", "주체"),
    ("평등", "공정", "동등", "형평", "균등"),
    ("제정", "입법", "규정", "마련", "법률안"),
    ("집행", "시행", "실행", "행정", "운영"),
    ("판결", "재판", "선고", "심판", "사법", "판단"),
    ("처벌", "제재", "형벌", "응징", "징계", "규제"),
    ("구제", "보상", "배상", "회복", "보호", "지원"),
    ("계층", "신분", "계급", "지위", "서열"),
    ("이동", "이주", "이촌향도", "전입", "전출", "움직임"),
    # --- 경제 · 역사 · 지리 ---
    ("거래", "교환", "매매", "유통", "교역", "무역"),
    ("생산", "제조", "창출", "공급", "산출"),
    ("소비", "수요", "지출", "구매", "이용"),
    ("이익", "이윤", "수익", "편익", "효용", "혜택", "이득"),
    ("손실", "비용", "적자", "피해", "부담", "희생"),
    ("물가", "가격", "시세", "임금", "인플레이션"),
    ("침략", "침입", "공격", "정벌", "전쟁", "전투", "항쟁"),
    ("독립운동", "항일", "의병", "광복", "해방", "자주"),
    ("개혁", "변법", "쇄신", "정비", "개선", "유신"),
    ("기후", "날씨", "기온", "강수", "바람", "계절"),
    ("지형", "산지", "평야", "하천", "해안", "분지", "고원"),
    # --- 과학 · 수학 · 코딩/CS ---
    ("합성", "생성", "만들", "결합", "구성", "생산"),
    ("분해", "분리", "해체", "나누", "추출", "절단"),
    ("에너지", "동력", "열량", "전력", "빛에너지", "운동에너지"),
    ("전달", "전파", "이동", "전송", "운반", "흐름"),
    ("반응", "작용", "변환", "상호작용", "변성"),
    ("알고리즘", "절차", "연산법", "풀이과정", "계산절차"),
    ("자료구조", "데이터구조", "배열", "리스트", "트리", "해시"),
    ("메모리", "기억장치", "주기억장치", "캐시", "저장공간"),
    ("프로세스", "스레드", "작업", "실행단위", "태스크"),
    ("네트워크", "통신망", "프로토콜", "패킷", "연결망"),
    ("데이터베이스", "관계형", "질의", "트랜잭션", "스키마"),
    ("암호화", "보안", "인증", "해싱", "복호화"),
    ("컴파일", "번역", "해석", "인터프리터", "실행코드"),
    # --- 영어 학술·SAT 독해 핵심 유의어 코어 (WordNet 로드 전에도 동작!) ---
    ("respect", "esteem", "regard", "admiration", "reverence", "honor", "politeness"),
    ("deference", "submission", "obedience", "compliance", "yielding", "subservience"),
    ("refuse", "reject", "decline", "deny", "resist", "spurn", "dismiss", "withhold"),
    ("accept", "embrace", "adopt", "approve", "welcome", "endorse", "receive"),
    ("tradition", "custom", "convention", "heritage", "practice", "form", "ritual"),
    ("direct", "straightforward", "blunt", "frank", "explicit", "immediate", "candid"),
    ("subtle", "nuanced", "delicate", "understated", "implicit", "indirect"),
    ("increase", "rise", "grow", "expand", "escalate", "surge", "boost", "elevate", "augment"),
    ("decrease", "decline", "drop", "diminish", "reduce", "shrink", "fall", "curtail", "lessen"),
    ("cause", "trigger", "induce", "provoke", "generate", "produce", "lead", "stem", "originate"),
    ("effect", "impact", "consequence", "outcome", "result", "influence", "implication"),
    ("support", "corroborate", "validate", "confirm", "bolster", "reinforce", "substantiate", "uphold"),
    ("contradict", "refute", "undermine", "challenge", "dispute", "oppose", "negate", "weaken"),
    ("analyze", "examine", "investigate", "scrutinize", "explore", "evaluate", "assess", "study"),
    ("depict", "portray", "illustrate", "describe", "represent", "characterize", "recount", "convey"),
    ("meaningful", "significant", "pivotal", "important", "consequential", "profound", "notable"),
    ("amusing", "humorous", "funny", "comical", "entertaining", "lighthearted", "witty"),
    ("calm", "composed", "serene", "tranquil", "placid", "restrained", "measured"),
    ("anxious", "apprehensive", "uneasy", "nervous", "worried", "tense", "agitated"),
    ("abundant", "plentiful", "ample", "copious", "profuse", "numerous", "rich"),
    ("scarce", "rare", "sparse", "limited", "meager", "insufficient", "deficient"),
    ("temporary", "transient", "fleeting", "brief", "ephemeral", "short-lived", "provisional"),
    ("permanent", "enduring", "lasting", "perpetual", "persistent", "constant", "eternal"),
    ("objective", "impartial", "unbiased", "neutral", "detached", "dispassionate", "factual"),
    ("subjective", "biased", "partial", "personal", "prejudiced", "opinionated"),
    ("essential", "crucial", "vital", "fundamental", "indispensable", "necessary", "integral"),
    ("trivial", "minor", "negligible", "insignificant", "marginal", "petty", "superficial"),
    ("complex", "intricate", "complicated", "elaborate", "sophisticated", "multifaceted"),
    ("simple", "straightforward", "basic", "elementary", "uncomplicated", "plain"),
    ("innovative", "novel", "original", "pioneering", "groundbreaking", "inventive", "unprecedented"),
    ("conventional", "orthodox", "standard", "traditional", "established", "customary"),
    ("skeptical", "doubtful", "dubious", "cautious", "questioning", "cynical", "critical"),
    ("optimistic", "hopeful", "confident", "encouraging", "positive", "enthusiastic"),
    ("pessimistic", "bleak", "gloomy", "discouraging", "negative", "cynical"),
    ("hypothesis", "theory", "claim", "proposition", "assumption", "premise", "conjecture"),
    ("evidence", "data", "proof", "finding", "observation", "record", "documentation"),
    ("encounter", "meeting", "interaction", "confrontation", "exchange", "visit"),
    ("anecdote", "story", "tale", "episode", "account", "narrative", "incident"),
    ("definitive", "conclusive", "decisive", "final", "authoritative", "unambiguous"),
    ("ambiguous", "vague", "unclear", "uncertain", "equivocal", "indeterminate"),
    ("modify", "alter", "adjust", "revise", "adapt", "transform", "reshape"),
    ("preserve", "maintain", "conserve", "retain", "sustain", "protect", "safeguard"),
    ("eliminate", "remove", "eradicate", "abolish", "exclude", "discard", "omit"),
    ("algorithm", "procedure", "method", "computation", "routine", "step-by-step"),
    ("complexity", "efficiency", "runtime", "overhead", "asymptotic", "scaling"),
)

_BUILTIN_ANTONYM_PAIRS: Tuple[Tuple[str, str], ...] = (
    # 한국어 핵심 반의어
    ("증가", "감소"), ("상승", "하락"), ("확대", "축소"), ("강화", "약화"), ("비례", "반비례"),
    ("유리", "불리"), ("가능", "불가능"), ("허용", "금지"), ("찬성", "반대"), ("긍정", "부정"),
    ("직접", "간접"), ("보편", "특수"), ("객관", "주관"), ("능동", "수동"), ("자율", "타율"),
    ("민주", "독재"), ("자유", "억압"), ("평등", "차별"), ("합법", "불법"), ("유효", "무효"),
    ("이익", "손실"), ("공급", "수요"), ("수출", "수입"), ("흑자", "적자"), ("호황", "불황"),
    ("이전", "이후"), ("과거", "미래"), ("내부", "외부"), ("원인", "결과"), ("통합", "분리"),
    ("합성", "분해"), ("흡수", "방출"), ("산화", "환원"), ("가속", "감속"), ("안정", "불안정"),
    # 영어 핵심 반의어
    ("increase", "decrease"), ("rise", "fall"), ("grow", "shrink"), ("expand", "contract"),
    ("higher", "lower"), ("greater", "less"), ("more", "fewer"), ("stronger", "weaker"),
    ("support", "contradict"), ("confirm", "refute"), ("validate", "undermine"), ("accept", "reject"),
    ("agree", "disagree"), ("approve", "oppose"), ("allow", "prohibit"), ("include", "exclude"),
    ("true", "false"), ("valid", "invalid"), ("certain", "uncertain"), ("clear", "ambiguous"),
    ("objective", "subjective"), ("impartial", "biased"), ("temporary", "permanent"),
    ("abundant", "scarce"), ("essential", "trivial"), ("complex", "simple"),
    ("optimistic", "pessimistic"), ("innovative", "conventional"), ("direct", "indirect"),
    ("respect", "disrespect"), ("deference", "defiance"), ("calm", "anxious"),
    ("preserve", "eliminate"), ("create", "destroy"), ("public", "private"),
)


class HelixSynonymWaveLexicon:
    """`O(1)` 유의어·환언·반의어 파동 사전 (내장 코어 + 외부 WordNet/한국어/ConceptNet 팩 병합)."""

    def __init__(self, external_pack_path: Optional[Path] = None) -> None:
        self.synonyms: Dict[str, Set[str]] = {}
        self.antonyms: Dict[str, Set[str]] = {}
        self.external_loaded_path: Optional[str] = None
        self.external_stats: Dict[str, int] = {}

        # 1) 내장 핵심 클러스터 적재
        for cluster in _BUILTIN_SYNONYM_CLUSTERS:
            lows = [w.strip().lower() for w in cluster if w.strip()]
            for w in lows:
                bucket = self.synonyms.setdefault(w, set())
                for other in lows:
                    if other != w:
                        bucket.add(other)

        for a, b in _BUILTIN_ANTONYM_PAIRS:
            al, bl = a.strip().lower(), b.strip().lower()
            if al and bl and al != bl:
                self.antonyms.setdefault(al, set()).add(bl)
                self.antonyms.setdefault(bl, set()).add(al)

        # 2) 외부 오픈 확장 팩 자동 적재 (WordNet + 한국어 유의어 + ConceptNet)
        if external_pack_path is not None and Path(external_pack_path).exists():
            self.load_external_pack(Path(external_pack_path))

    def load_external_pack(self, pack_path: Path) -> Dict[str, int]:
        """`.json` 또는 `.json.gz` 확장 유의어/반의어/상식 팩을 고속 적재한다."""
        p = Path(pack_path)
        if not p.exists():
            return {"syn_keys": 0, "ant_keys": 0}
        if p.suffix == ".gz":
            with gzip.open(p, "rt", encoding="utf-8") as fh:
                data = json.load(fh)
        else:
            data = json.loads(p.read_text(encoding="utf-8"))

        added_syn = 0
        for w, syns in (data.get("synonyms") or {}).items():
            wl = str(w).strip().lower()
            if len(wl) < 2:
                continue
            b = self.synonyms.setdefault(wl, set())
            for s in syns:
                sl = str(s).strip().lower()
                if len(sl) >= 2 and sl != wl:
                    b.add(sl)
                    added_syn += 1

        added_ant = 0
        for w, ants in (data.get("antonyms") or {}).items():
            wl = str(w).strip().lower()
            if len(wl) < 2:
                continue
            b = self.antonyms.setdefault(wl, set())
            for a in ants:
                al = str(a).strip().lower()
                if len(al) >= 2 and al != wl:
                    b.add(al)
                    self.antonyms.setdefault(al, set()).add(wl)
                    added_ant += 1

        self.external_loaded_path = str(p)
        self.external_stats = {
            "total_syn_keys": len(self.synonyms),
            "total_ant_keys": len(self.antonyms),
            "added_syn_edges": added_syn,
            "added_ant_edges": added_ant,
        }
        return self.external_stats

    def get_synonyms(self, term: str) -> Set[str]:
        return self.synonyms.get(str(term or "").strip().lower(), set())

    def get_antonyms(self, term: str) -> Set[str]:
        return self.antonyms.get(str(term or "").strip().lower(), set())

    def matches_synonym_in_set(self, term: str, target_terms: Set[str], target_stems: Optional[Set[str]] = None) -> bool:
        """`term`의 유의어/환언이 `target_terms`(또는 어간/한국어 어근 집합)에 존재하는지 O(1)로 확인한다."""
        variants = _ko_root_variants(term)
        syns: Set[str] = set()
        for v in variants:
            s = self.synonyms.get(v)
            if s:
                syns.update(s)
        if not syns:
            return False
        if not syns.isdisjoint(target_terms):
            return True
        if target_stems:
            if not syns.isdisjoint(target_stems):
                return True
            for sy in syns:
                if sy.isascii() and sy.endswith("e") and len(sy) >= 5 and sy[:-1] in target_stems:
                    return True
        # 한국어 조사/어미가 붙은 target_terms 어근 대조 (문장당 5~20어절로 매우 경량)
        if not term.isascii():
            for tt in target_terms:
                if not tt.isascii() and len(tt) >= 3:
                    for tv in _ko_root_variants(tt):
                        if tv in syns:
                            return True
        return False

    def has_antonym_clash(self, p_terms: Iterable[str], s_terms: Set[str]) -> bool:
        """진술(`p_terms`)과 근거 문장(`s_terms`) 사이에 반의어 충돌이 존재하는지 확인한다."""
        s_expanded: Optional[Set[str]] = None
        for pt in p_terms:
            p_vars = _ko_root_variants(pt)
            ants: Set[str] = set()
            for pv in p_vars:
                a = self.antonyms.get(pv)
                if a:
                    ants.update(a)
            if not ants:
                continue
            # 진술의 단어(또는 어근)가 근거 문장에 없을 때, 그 반의어가 근거 문장에 존재하면 충돌!
            if not any(pv in s_terms for pv in p_vars):
                if not ants.isdisjoint(s_terms):
                    return True
                if not pt.isascii():
                    if s_expanded is None:
                        s_expanded = set(s_terms)
                        for st in s_terms:
                            if not st.isascii() and len(st) >= 3:
                                s_expanded.update(_ko_root_variants(st))
                    if not any(pv in s_expanded for pv in p_vars) and not ants.isdisjoint(s_expanded):
                        return True
        return False

    def summary(self) -> Dict[str, Any]:
        return {
            "synonym_keys": len(self.synonyms),
            "antonym_keys": len(self.antonyms),
            "external_loaded_path": self.external_loaded_path,
            "external_stats": dict(self.external_stats),
        }


# 프로세스 전역 공유 싱글턴 (4GB PC 메모리 절약 + 자동 탐지!)
_DEFAULT_LEXICON: Optional[HelixSynonymWaveLexicon] = None


def get_default_synonym_lexicon(custom_path: Optional[Path] = None) -> HelixSynonymWaveLexicon:
    """기본 유의어·환언 파동 사전을 반환한다 (로컬 `DamiStudioData/helix_synonym_wave_v1.json.gz` 자동 감지!)."""
    global _DEFAULT_LEXICON
    if custom_path is not None:
        lex = HelixSynonymWaveLexicon(external_pack_path=custom_path)
        _DEFAULT_LEXICON = lex
        return lex
    if _DEFAULT_LEXICON is None:
        auto_candidates = [
            Path.home() / "DamiStudioData" / "helix_synonym_wave_v2.json.gz",
            Path.home() / "DamiStudioData" / "helix_synonym_wave_v1.json.gz",
            Path(__file__).resolve().parents[3] / "data" / "helix_synonym_wave_v2.json.gz",
            Path(__file__).resolve().parents[3] / "data" / "helix_synonym_wave_v1.json.gz",
        ]
        found = next((p for p in auto_candidates if p.exists()), None)
        _DEFAULT_LEXICON = HelixSynonymWaveLexicon(external_pack_path=found)
    return _DEFAULT_LEXICON
