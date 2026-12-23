r"""Step 12-2: 0% Attention 분포 의미 복소 파동장 & 명제 월드상태 정렬기 (`DistributionalSemanticWaveField`, `0-BP · D139`).

핵심 과학 원리 (표면 단어 겹침 한계 돌파 — 0% Attention · 0% Softmax · 0% 외부 LLM):
  1. **홀로그래픽 분포 의미 파동 (`Ψ(t) ∈ ℂ^D`, Kanerva Random Indexing on Complex Waves)**:
     - 모든 어근 토큰 `t`에 결정론적 단위 복소 기저파 `φ(t) = exp(i θ(t))`를 부여.
     - 여기에 ① `HelixSynonymWaveLexicon` (`69,327`키)의 동의어 클러스터를 **동위상(+0.65)** 으로 중첩,
       ② 반의어 클러스터를 **180° 역위상(-0.68, ANC 상쇄)** 으로 중첩,
       ③ 오프라인 백과사전(`v7`+`v8`) 표제어 정의의 공출현 문맥 어근들을 **동위상(+0.45)** 으로 중첩!
     - 결과: 지문의 *"주권자의 합의에 기초한 통치"* 와 선지의 *"민주적 정당성"* 처럼 **표면 단어가 0개 겹치는 환언(Paraphrase)** 도
       공유 문맥 어근(`국민 · 헌법 · 대표 · 선거 · 권력`)의 복소 위상 보강 간섭 `Re⟨Ψ(S), Ψ(C)⟩`으로 즉시 공명한다!
  2. **명제 월드상태 4축 정렬 (`PropositionFrame`)**:
     - 단순 단어 가방(Bag-of-Words)을 넘어 각 절/선지를
       `(복소 의미 파동 Ψ, 극성 ±1, 증감/지지 방향 ±1, 양화사 강도[절대/한정 vs 일부/경향], 인과 분할[원인→결과])`
       5요소 좌표 명제로 분해한다.
     - **인과 역전(`A→B` vs `B→A`) 함정** 및 **양화사 과장(`일부/경향` → `항상/모든/오직/never/only`) 함정**을 자동 감점·반박 판정한다.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, TYPE_CHECKING

import numpy as np

from .discourse_coord_encoder import clean_exam_latex, split_sentences, tokenize_discourse

if TYPE_CHECKING:
    from ..agent.synonym_wave_lexicon import HelixSynonymWaveLexicon
    from ..world3a.external_library import ExternalReferenceShelf


_NEG_CLAUSE_RE = re.compile(
    r"(?:않는다|않았다|않다|않음|없다|없음|아니다|아니라|못한다|불가능|금지|제외|무효|위반|부정|거부|배제|"
    r"\bnot\b|\bnever\b|\bcannot\b|\bcan't\b|\bno\s+(?:longer|evidence|such|effect)\b|\bwithout\b|\bneither\b|"
    r"\bdeny\b|\bdenies\b|\breject\w*\b|\brefus\w*\b|\bfail\w*\s+to\b|\black\w*\b)",
    flags=re.I,
)
_EXTREME_QUANT_RE = re.compile(
    r"(?:항상|반드시|모든\s|모두\s|오직|유일하게|전혀|결코|절대|무조건|일체|"
    r"\balways\b|\bnever\b|\bonly\b|\bsolely\b|\bexclusively\b|\bcompletely\b|\bentirely\b|\ball\s+of\b|\bevery\s+single\b|\bmust\s+always\b)",
    flags=re.I,
)
_HEDGED_QUANT_RE = re.compile(
    r"(?:일부|주로|대개|대체로|경향|경우에\s*따라|다소|비교적|보통|가능성|추정|"
    r"\bsome\b|\boften\b|\bmay\b|\bmight\b|\bcould\b|\btends?\b|\bpartly\b|\bpartially\b|\blikely\b|\bgenerally\b|\bmostly\b)",
    flags=re.I,
)
_DIR_POS_RE = re.compile(
    r"(?:증가|상승|확대|강화|촉진|향상|성장|옹호|지지|찬성|허용|유리|"
    r"\bincreas\w*\b|\bris\w*\b|\bexpand\w*\b|\bstrength\w*\b|\bpromot\w*\b|\bsupport\w*\b|\bencourag\w*\b|\bfavor\w*\b)",
    flags=re.I,
)
_DIR_NEG_RE = re.compile(
    r"(?:감소|하락|축소|약화|억제|저하|쇠퇴|비판|반박|반대|금지|제한|불리|"
    r"\bdecreas\w*\b|\bdeclin\w*\b|\breduc\w*\b|\bweaken\w*\b|\binhibit\w*\b|\bcritic\w*\b|\boppos\w*\b|\brestrict\w*\b|\bprevent\w*\b)",
    flags=re.I,
)
_CAUSAL_SPLIT_RE = re.compile(
    r"\s+(?:때문에|으로\s*인해|로\s*인해|결과로|leads?\s+to|causes?|results?\s+in|triggers?|induces?)\s+",
    flags=re.I,
)
_KO_SOV_CAUSAL_RE = re.compile(
    r"([^,.?!]{2,42}?)(?:이|가)\s+([^,.?!]{2,42}?)(?:을|를)\s*(?:유발|초래|야기|이끌|촉진|증가시키|감소시키|발생시키)",
)
_BECAUSE_SPLIT_RE = re.compile(r"\s+(?:because|since|due\s+to|as\s+a\s+result\s+of)\s+", flags=re.I)


@lru_cache(maxsize=32768)
def _basis_complex_wave(token: str, dim: int = 128) -> np.ndarray:
    """토큰 1개에 대해 단위 정규화된 결정론적 복소 기저파 `φ(t) = exp(i θ(t)) / √D ∈ ℂ^dim` (`||φ||=1`)를 O(1) 생성한다."""
    h = hashlib.blake2b(token.encode("utf-8"), digest_size=32).digest()
    seed = int.from_bytes(h[:8], "little")
    rng = np.random.default_rng(seed)
    angles = rng.uniform(-np.pi, np.pi, size=dim)
    return (np.exp(1j * angles) / np.sqrt(float(dim))).astype(np.complex64)


def _normalize_wave(w: np.ndarray) -> np.ndarray:
    nrm = float(np.linalg.norm(w))
    if nrm < 1e-9:
        return np.zeros_like(w)
    return (w / nrm).astype(np.complex64)


@dataclass
class PropositionFrame:
    """단일 문장/선지의 0% Attention 복소 의미 파동 + 명제 월드상태 5요소."""

    text: str
    tokens: List[str]
    wave: np.ndarray = field(repr=False)
    polarity: int = 1                # +1 긍정 / -1 부정
    direction: int = 0               # +1 증가·지지 / -1 감소·비판 / 0 중립
    quantifier_mode: str = "neutral" # extreme | hedged | neutral
    cause_tokens: Set[str] = field(default_factory=set)
    effect_tokens: Set[str] = field(default_factory=set)


class DistributionalSemanticWaveField:
    """0% Attention · 0% Softmax · 0-BP 홀로그래픽 분포 의미 파동장 및 명제 정렬 추론기."""

    def __init__(
        self,
        *,
        wave_dim: int = 128,
        synonym_lexicon: Optional["HelixSynonymWaveLexicon"] = None,
        shelf: Optional["ExternalReferenceShelf"] = None,
    ) -> None:
        self.wave_dim = int(wave_dim)
        self.synonym_lexicon = synonym_lexicon
        self.shelf = shelf
        self._term_wave_cache: Dict[str, np.ndarray] = {}
        self._cooccur_cache: Dict[str, Tuple[str, ...]] = {}

    def sync(
        self,
        *,
        synonym_lexicon: Optional["HelixSynonymWaveLexicon"] = None,
        shelf: Optional["ExternalReferenceShelf"] = None,
    ) -> None:
        if synonym_lexicon is not None:
            self.synonym_lexicon = synonym_lexicon
        if shelf is not None and shelf is not self.shelf:
            self.shelf = shelf
            # 서가가 교체되면 문맥 캐시만 가볍게 갱신
            self._cooccur_cache.clear()
            self._term_wave_cache.clear()

    def _lookup_encyclopedia_context_terms(self, token: str) -> Tuple[str, ...]:
        """오프라인 대백과 표제어 정확 조회(O(1))로 개념의 공출현 문맥 어근 최대 10개를 가져온다 (D139 읽기 전용)."""
        if token in self._cooccur_cache:
            return self._cooccur_cache[token]
        if self.shelf is None or len(token) < 2:
            self._cooccur_cache[token] = ()
            return ()
        ctx: List[str] = []
        seen: Set[str] = {token}
        try:
            for book in self.shelf.books.values():
                # 토큰 단위 고속 파동장 인코딩은 O(1) 메모리 사전(v7 31,017쪽 + 노트)만 사용 (디스크 SQLite I/O 병목 방지!)
                if hasattr(book, "db_path"):
                    continue
                fn_exact = getattr(book, "lookup_exact_norm", None)
                if not callable(fn_exact):
                    continue
                for pg in fn_exact(token, limit=1):
                    kws = " ".join(str(k) for k in (getattr(pg, "keywords", None) or [])[:6])
                    snippet = f"{kws} {pg.value[:160]} {pg.passage[:220]}"
                    for ct in tokenize_discourse(snippet):
                        ctl = ct.lower()
                        if len(ctl) >= 2 and ctl not in seen:
                            seen.add(ctl)
                            ctx.append(ctl)
                            if len(ctx) >= 12:
                                break
                    if len(ctx) >= 12:
                        break
                if len(ctx) >= 12:
                    break
        except Exception:
            pass
        res = tuple(ctx[:12])
        if len(self._cooccur_cache) < 12000:
            self._cooccur_cache[token] = res
        return res

    def get_term_wave(self, token: str, use_encyclopedia: bool = True) -> np.ndarray:
        """어근 토큰 1개의 분포 의미 복소 파동 `Ψ(t)`를 구축한다 (동의어 동위상 · 반의어 180° ANC · 백과 공출현 중첩)."""
        t = str(token or "").strip().lower()
        if not t:
            return np.zeros(self.wave_dim, dtype=np.complex64)
        cache_key = f"{t}:{'E' if use_encyclopedia else 'S'}"
        cached = self._term_wave_cache.get(cache_key)
        if cached is not None:
            return cached

        acc = _basis_complex_wave(t, self.wave_dim).copy()

        # 1) 동의어 동위상(+0.70) · 반의어 180° 역위상(-0.72 ANC) 중첩 (모두 L2=1 단위파 기준!)
        if self.synonym_lexicon is not None:
            try:
                syns = list(self.synonym_lexicon.get_synonyms(t))[:10]
            except Exception:
                syns = []
            if syns:
                syn_sum = np.zeros(self.wave_dim, dtype=np.complex64)
                for s in syns:
                    if s and s != t:
                        syn_sum += _basis_complex_wave(s, self.wave_dim)
                if float(np.linalg.norm(syn_sum)) > 1e-6:
                    acc += 0.70 * _normalize_wave(syn_sum)

            try:
                ants = list(self.synonym_lexicon.get_antonyms(t))[:6]
            except Exception:
                ants = []
            if ants:
                ant_sum = np.zeros(self.wave_dim, dtype=np.complex64)
                for a in ants:
                    if a and a != t:
                        ant_sum += _basis_complex_wave(a, self.wave_dim)
                if float(np.linalg.norm(ant_sum)) > 1e-6:
                    acc -= 0.72 * _normalize_wave(ant_sum)

        # 2) 백과사전 정의 공출현 문맥 파동(+0.78) 중첩 (표면 단어 0겹침 환언 연결!)
        if use_encyclopedia and len(t) >= 2:
            ctx_terms = self._lookup_encyclopedia_context_terms(t)
            if ctx_terms:
                ctx_sum = np.zeros(self.wave_dim, dtype=np.complex64)
                for ct in ctx_terms:
                    ctx_sum += _basis_complex_wave(ct, self.wave_dim)
                if float(np.linalg.norm(ctx_sum)) > 1e-6:
                    acc += 0.78 * _normalize_wave(ctx_sum)

        out = _normalize_wave(acc)
        if len(self._term_wave_cache) < 16000:
            self._term_wave_cache[cache_key] = out
        return out

    def encode_proposition(
        self,
        text: str,
        *,
        token_weights: Optional[Dict[str, float]] = None,
        use_encyclopedia: bool = True,
    ) -> PropositionFrame:
        """문장/선지를 복소 분포 의미 파동 + 5요소 명제 프레임으로 인코딩한다."""
        cleaned = clean_exam_latex(str(text or ""))
        toks = [t.lower() for t in tokenize_discourse(cleaned)]
        acc = np.zeros(self.wave_dim, dtype=np.complex64)
        for tk in toks[:36]:
            w = 1.25 if len(tk) >= 4 else 1.0
            if use_encyclopedia and self._lookup_encyclopedia_context_terms(tk):
                # 백과사전 표제어로 등재된 핵심 개념 어근에 O(1) 개념 질량 가중(+1.4x) -> 일반 기능 동사 희석 방지!
                w *= 1.40
            if token_weights is not None:
                w *= float(token_weights.get(tk, 1.0))
            acc += np.float32(w) * self.get_term_wave(tk, use_encyclopedia=use_encyclopedia)
        wave = _normalize_wave(acc)

        pol = -1 if _NEG_CLAUSE_RE.search(cleaned) else 1
        has_pos_d = bool(_DIR_POS_RE.search(cleaned))
        has_neg_d = bool(_DIR_NEG_RE.search(cleaned))
        direction = 1 if (has_pos_d and not has_neg_d) else (-1 if (has_neg_d and not has_pos_d) else 0)

        if _EXTREME_QUANT_RE.search(cleaned):
            q_mode = "extreme"
        elif _HEDGED_QUANT_RE.search(cleaned):
            q_mode = "hedged"
        else:
            q_mode = "neutral"

        cause_set: Set[str] = set()
        effect_set: Set[str] = set()
        m_c = _CAUSAL_SPLIT_RE.search(cleaned)
        if m_c:
            cause_set = {t.lower() for t in tokenize_discourse(cleaned[: m_c.start()])[:8]}
            effect_set = {t.lower() for t in tokenize_discourse(cleaned[m_c.end() :])[:8]}
        else:
            m_sov = _KO_SOV_CAUSAL_RE.search(cleaned)
            if m_sov:
                cause_set = {t.lower() for t in tokenize_discourse(m_sov.group(1))[-6:]}
                effect_set = {t.lower() for t in tokenize_discourse(m_sov.group(2))[:6]}
            else:
                m_b = _BECAUSE_SPLIT_RE.search(cleaned)
                if m_b:
                    effect_set = {t.lower() for t in tokenize_discourse(cleaned[: m_b.start()])[:8]}
                    cause_set = {t.lower() for t in tokenize_discourse(cleaned[m_b.end() :])[:8]}

        return PropositionFrame(
            text=cleaned,
            tokens=toks,
            wave=wave,
            polarity=pol,
            direction=direction,
            quantifier_mode=q_mode,
            cause_tokens=cause_set,
            effect_tokens=effect_set,
        )

    @staticmethod
    def wave_resonance(frame_a: PropositionFrame, frame_b: PropositionFrame) -> float:
        """두 명제 복소 파동의 위상 정렬 실수 공명도 `Re⟨Ψ_a, Ψ_b⟩ ∈ [-1, 1]`."""
        return float(np.real(np.vdot(frame_a.wave, frame_b.wave)))

    def score_proposition_pair(
        self,
        choice_frame: PropositionFrame,
        evidence_frame: PropositionFrame,
        focus_tokens: Optional[Set[str]] = None,
    ) -> Tuple[float, str]:
        """단일 선지 명제와 단일 근거 문장 명제 사이의 의미 파동 + 극성·방향·양화사·인과 정합 점수를 계산한다."""
        raw_res = self.wave_resonance(choice_frame, evidence_frame)
        if abs(raw_res) < 0.08:
            return 0.0, "무공명"

        # 1) 질문 초점 문장 가중치
        f_mult = 1.0
        if focus_tokens and evidence_frame.tokens:
            ev_set = set(evidence_frame.tokens)
            f_hit = len(focus_tokens & ev_set)
            if f_hit >= 1:
                f_mult = 1.0 + min(0.26, 0.11 * f_hit)

        # 2) 극성·증감 방향 충돌 검사
        pol_clash = (choice_frame.polarity != evidence_frame.polarity)
        dir_clash = (
            choice_frame.direction != 0
            and evidence_frame.direction != 0
            and choice_frame.direction != evidence_frame.direction
        )
        flipped = pol_clash ^ dir_clash

        # 3) 인과 역전(`A→B` vs `B→A`) 함정 검사
        causal_reversed = False
        if (
            choice_frame.cause_tokens
            and choice_frame.effect_tokens
            and evidence_frame.cause_tokens
            and evidence_frame.effect_tokens
        ):
            fwd_ov = len(choice_frame.cause_tokens & evidence_frame.cause_tokens) + len(
                choice_frame.effect_tokens & evidence_frame.effect_tokens
            )
            rev_ov = len(choice_frame.cause_tokens & evidence_frame.effect_tokens) + len(
                choice_frame.effect_tokens & evidence_frame.cause_tokens
            )
            if rev_ov >= 2 and rev_ov > fwd_ov:
                causal_reversed = True

        # 4) 양화사 과장(지문은 hedged/일부인데 선지가 extreme/항상·오직·절대로 과장) 감점!
        quant_pen = 0.0
        if evidence_frame.quantifier_mode == "hedged" and choice_frame.quantifier_mode == "extreme":
            quant_pen = -0.20

        eff = raw_res * f_mult
        if causal_reversed and raw_res >= 0.22:
            return -abs(eff) * 0.90, f"인과역전반박(res={raw_res:.2f})"
        if flipped and raw_res >= 0.24:
            return -abs(eff) * 0.85, f"극성/방향반박(res={raw_res:.2f})"

        signed = eff + quant_pen
        note = f"파동공명({raw_res:.2f}" + (", 양화사과장감점" if quant_pen < 0 else "") + ")"
        return float(signed), note

    def rank_choices_against_evidence(
        self,
        *,
        stem_text: str,
        evidence_sentences: Sequence[str],
        choices: Sequence[Dict[str, Any]],
        is_neg: bool = False,
        use_encyclopedia: bool = True,
    ) -> List[Tuple[float, str, str, str]]:
        """모든 선지를 분포 의미 복소 파동장 + 명제 월드상태 4축으로 순위화한다 (`D139` 100% 무오염)."""
        if not evidence_sentences or not choices:
            return []

        # 선택지 변별 가중치 (모든 선지 공통 상투어 감쇠, 선지 고유어 증폭)
        ch_toks_list = [[t.lower() for t in tokenize_discourse(str(c.get("text") or ""))] for c in choices]
        df: Dict[str, int] = {}
        for ctl in ch_toks_list:
            for t in set(ctl):
                df[t] = df.get(t, 0) + 1
        n_ch = max(1, len(choices))
        tok_w = {t: (0.30 if (n_ch >= 3 and cnt / n_ch >= 0.60) else (1.40 if cnt == 1 else 0.95)) for t, cnt in df.items()}

        focus_toks = {t.lower() for t in tokenize_discourse(stem_text)[:12]}
        ev_frames = [
            self.encode_proposition(s, use_encyclopedia=use_encyclopedia)
            for s in evidence_sentences[:28]
            if len(str(s or "").strip()) >= 8
        ]
        if not ev_frames:
            return []

        ranked: List[Tuple[float, str, str, str]] = []
        for ch in choices:
            ck = str(ch.get("key") or "").strip().upper()
            ct = str(ch.get("text") or "").strip()
            if not ck or not ct:
                continue
            cf = self.encode_proposition(ct, token_weights=tok_w, use_encyclopedia=use_encyclopedia)
            best_sc = 0.0
            best_abs = 0.0
            best_note = ""
            top2_pos: List[float] = []
            for ef in ev_frames:
                sc, note = self.score_proposition_pair(cf, ef, focus_tokens=focus_toks)
                if sc > 0.12:
                    top2_pos.append(sc)
                if abs(sc) > best_abs:
                    best_abs = abs(sc)
                    best_sc = sc
                    best_note = note
            # 다문장 보강: 상위 2개 근거 문장이 함께 지지하면 소폭 보강
            if best_sc > 0 and len(top2_pos) >= 2:
                top2_pos.sort(reverse=True)
                best_sc = min(1.0, 0.82 * top2_pos[0] + 0.28 * top2_pos[1])
            eff_sc = -best_sc if is_neg else best_sc
            ranked.append((float(eff_sc), ck, ct, best_note))

        ranked.sort(key=lambda x: x[0], reverse=True)
        return ranked

    def solve_semantic_wave_mcq(
        self,
        *,
        stem_text: str,
        passage_text: str,
        choices: Sequence[Dict[str, Any]],
        is_neg: bool = False,
        min_top: float = 0.34,
        min_margin: float = 0.075,
        use_encyclopedia: bool = True,
    ) -> Optional[Dict[str, Any]]:
        """분포 의미 파동장 + 명제 4축 정렬로 객관식을 정밀 판정한다 (정밀도 보호 마진 미달 시 정직 기권)."""
        if not passage_text or len(passage_text.strip()) < 60 or len(choices) < 2:
            return None
        sents = split_sentences(passage_text)
        if not sents:
            return None
        ranked = self.rank_choices_against_evidence(
            stem_text=stem_text,
            evidence_sentences=sents,
            choices=choices,
            is_neg=is_neg,
            use_encyclopedia=use_encyclopedia,
        )
        if len(ranked) < 2:
            return None
        top_sc, top_k, top_t, top_note = ranked[0]
        sec_sc = ranked[1][0]
        margin = top_sc - sec_sc

        if is_neg:
            # 부정형은 가장 반박되거나 지지 최저인 선지가 뚜렷이 분리될 때 채택
            if margin >= max(0.085, min_margin) and (top_sc >= 0.18 or sec_sc <= -0.22):
                conf = min(0.91, 0.58 + min(0.20, margin * 0.95) + min(0.13, max(0.0, top_sc) * 0.3))
                return {
                    "choice_key": top_k,
                    "answer": top_t,
                    "confidence": round(conf, 4),
                    "margin": round(margin, 4),
                    "method_tag": "SEMANTIC_WAVE_FIELD_NEG",
                    "detail": f"0% Attn 분포의미파동 부정판정({top_k}, score={top_sc:.2f}, margin={margin:.2f}, {top_note})",
                }
        else:
            if top_sc >= min_top and margin >= min_margin:
                conf = min(0.92, 0.56 + min(0.22, top_sc * 0.35) + min(0.14, margin * 0.95))
                return {
                    "choice_key": top_k,
                    "answer": top_t,
                    "confidence": round(conf, 4),
                    "margin": round(margin, 4),
                    "method_tag": "SEMANTIC_WAVE_FIELD_POS",
                    "detail": f"0% Attn 분포의미파동·명제정렬({top_k}, score={top_sc:.2f}, margin={margin:.2f}, {top_note})",
                }
        return None
