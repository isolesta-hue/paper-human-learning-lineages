r"""Step 3: 공식 Wikipedia 공개 API(증류 0%) · 사람 참고용 Gemini 도우미 · 무료 한국어 TTS(`edge-tts`) 브리지.

과학적 순수성(아인슈타인 테스트 & 증류 0% 원칙):
  1. **공식 Wikipedia REST API (`CC-BY-SA`, 완전 합법 · LLM 증류 0%)**:
     - 고정 백과사전 v5(`2,632p`)에도 없는 항목을 다미가 스스로 물었을 때,
       한국어(`ko.wikipedia.org`) 및 영어(`en.wikipedia.org`) 공식 REST API로 요약 문단을 읽어
       양방향 인코더(`HelixBidirectionalEncoder`)를 통해 `0-BP` 학습할 수 있다.
  2. **사람 참고용 선택적 Gemini 도우미 (`ask_gemini_for_human_reference`)**:
     - 다미의 `.helixmem`에 자동 주입하지 않고, **사용자(사람)가 직접 읽고 이해한 뒤 자신의 말로 다미를 가르칠 수 있도록**
       참고 설명만 화면에 표시한다(자동 증류 원천 차단!).
  3. **단일 저음 여성 한국어 음성 (`edge-tts` + 브라우저 `Web Speech API` 오프라인 폴백)**:
     - 인간 축(학생 다미)과 AI 축(`Records of Humanity`)은 **동일한 단일 모델 '다미'의 기준점 전환**이므로
       목소리를 분리하지 않고, 높낮이 변화가 적고 차분한 저음 대역의 단일 여성 보이스
       (`ko-KR-SunHiNeural`, 기본 `pitch="-10Hz"`, `rate="-8%"`, `volume="-5%"`)로 통일한다.
"""

from __future__ import annotations

import asyncio
import base64
import json
import re
import urllib.parse
import urllib.request
from typing import Any, Dict, Optional

try:
    import edge_tts
    HAS_EDGE_TTS = True
except ImportError:
    HAS_EDGE_TTS = False


_USER_AGENT = "Helix-Dami-Studio/1.0 (https://github.com/isolesta-hue/paper-human-learning-lineages)"


def _http_get_json(url: str, timeout: int = 10) -> Optional[Dict[str, Any]]:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT, "Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None


def fetch_wikipedia_summary_live(query: str, lang: str = "ko") -> Optional[Dict[str, Any]]:
    """공식 Wikipedia REST API + OpenSearch로 공개 지식 요약을 조회한다 (CC-BY-SA, 증류 0%!)."""
    q = str(query or "").strip()
    if not q:
        return None
    wiki_lang = "en" if lang == "en" else "ko"
    host = f"https://{wiki_lang}.wikipedia.org"

    # 1차: 정확 제목 REST Summary 조회
    enc_q = urllib.parse.quote(q.replace(" ", "_"))
    data = _http_get_json(f"{host}/api/rest_v1/page/summary/{enc_q}")

    # 2차: 정확 제목 미일치 시 공식 OpenSearch로 최유사 표제어 1건 확인
    if not data or not data.get("extract") or data.get("type") == "disambiguation":
        os_url = (
            f"{host}/w/api.php?action=opensearch&search={urllib.parse.quote(q)}"
            f"&limit=3&namespace=0&format=json"
        )
        os_res = _http_get_json(os_url)
        if isinstance(os_res, list) and len(os_res) >= 2 and os_res[1]:
            cand_title = str(os_res[1][0]).strip()
            data = _http_get_json(f"{host}/api/rest_v1/page/summary/{urllib.parse.quote(cand_title.replace(' ', '_'))}")

    if not data or not data.get("extract"):
        return None

    title = str(data.get("title", q)).strip()
    extract = str(data.get("extract", "")).strip()
    page_url = str(data.get("content_urls", {}).get("desktop", {}).get("page", f"{host}/wiki/{enc_q}"))
    return {
        "title": title,
        "summary": extract[:600],
        "short_value": extract.split(".")[0].strip()[:180] if "." in extract else extract[:180],
        "lang": wiki_lang,
        "url": page_url,
        "license": "CC-BY-SA 4.0 (Wikimedia Wikipedia API)",
        "citation": f"WIKI_LIVE::{wiki_lang}:{title}",
    }


def ask_gemini_for_human_reference(question: str, api_key: str, model: str = "gemini-2.5-flash") -> Dict[str, Any]:
    """사용자(사람)가 직접 참고하기 위한 선택적 Gemini API 설명 요청 (다미 기억 자동 주입 0%!)."""
    key = str(api_key or "").strip()
    if not key:
        return {"ok": False, "error": "Gemini API 키가 입력되지 않았습니다."}
    prompt = (
        "당신은 AI를 직접 학습시키는 대신, 사람 연구자가 개념을 이해해 자기 말로 학생 AI에게 설명해 줄 수 있도록 "
        "핵심 원리를 정확하고 간결한 한국어 3~4문장으로 정리해 주는 참고 도우미입니다.\n\n"
        f"질문: {question}"
    )
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{urllib.parse.quote(model)}:generateContent?key={urllib.parse.quote(key)}"
    payload = json.dumps({"contents": [{"parts": [{"text": prompt}]}]}).encode("utf-8")
    try:
        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json", "User-Agent": _USER_AGENT},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        cands = body.get("candidates", [])
        text = ""
        if cands:
            parts = cands[0].get("content", {}).get("parts", [])
            text = "".join(str(p.get("text", "")) for p in parts).strip()
        if not text:
            return {"ok": False, "error": "Gemini 응답 본문이 비어 있습니다."}
        return {
            "ok": True,
            "human_reference_only": True,
            "text": text,
            "model": model,
            "note": "이 설명은 사용자 참고 전용이며 다미 기억(.helixmem)에 자동 저장되지 않았습니다. 직접 편집해 가르쳐 주세요.",
        }
    except Exception as exc:
        return {"ok": False, "error": f"Gemini API 호출 실패: {exc}"}


DEFAULT_DAMI_VOICE = "ko-KR-SunHiNeural"
DEFAULT_DAMI_PITCH = "-6Hz"
DEFAULT_DAMI_RATE = "-8%"
DEFAULT_DAMI_VOLUME = "-4%"

# 나가토 유키 · 프라나 · 이오나 3축 운율 설계서(`DAMI_VOICE_PROSODY_PROFILE.md`) 기반 포즈별 미세 변조 (톤 튐 없는 범위 내!)
POSE_PROSODY_MAP: Dict[str, Dict[str, str]] = {
    "human_idle": {"pitch": "-6Hz", "rate": "-8%", "volume": "-4%", "tone_ko": "나가토·프라나 기본 차분 톤"},
    "human_reading": {"pitch": "-6Hz", "rate": "-9%", "volume": "-4%", "tone_ko": "단정하고 또박또박한 독서 톤"},
    "human_thinking": {"pitch": "-7Hz", "rate": "-11%", "volume": "-5%", "tone_ko": "조용하고 여유로운 사색 호흡"},
    "human_eureka": {"pitch": "-4Hz", "rate": "-5%", "volume": "-2%", "tone_ko": "이오나 계열 맑고 잔잔한 호기심 톤"},
    "human_sleeping": {"pitch": "-8Hz", "rate": "-13%", "volume": "-8%", "tone_ko": "부드러운 저볼륨 수면 톤"},
    "ai_book_closed": {"pitch": "-5Hz", "rate": "-7%", "volume": "-4%", "tone_ko": "단정하고 맑은 분석가 톤"},
    "ai_book_open": {"pitch": "-5Hz", "rate": "-7%", "volume": "-3%", "tone_ko": "명료한 기록관 파동 공명 톤"},
}

# 3대 계보 (다미 · 아라 · 시아) 자매 음색 차별화 프로필 (다미 베이스 + G11 / 키타카미 추상 운율 첨가)
LINEAGE_VOICE_PROFILES: Dict[str, Dict[str, Any]] = {
    "dami": {
        "name_ko": "다미",
        "voice": "ko-KR-SunHiNeural",
        "pitch": "-6Hz",
        "rate": "-8%",
        "volume": "-4%",
        "web_pitch": 0.92,
        "web_rate": 0.92,
        "tone_ko": "다미 베이스 (나가토·프라나·이오나 차분 중저음)",
    },
    "ara": {
        "name_ko": "아라",
        "voice": "ko-KR-SunHiNeural",
        "pitch": "-9Hz",
        "rate": "-14%",
        "volume": "-5%",
        "web_pitch": 0.84,
        "web_rate": 0.84,
        "tone_ko": "아라 (다미 베이스 + G11 나른·느긋·시크한 저음 호흡)",
    },
    "sia": {
        "name_ko": "시아",
        "voice": "ko-KR-SunHiNeural",
        "pitch": "-1Hz",
        "rate": "-2%",
        "volume": "-3%",
        "web_pitch": 1.04,
        "web_rate": 1.02,
        "tone_ko": "시아 (다미 베이스 + 키타카미 담백·쿨·가볍게 살아나는 리듬)",
    },
}


def resolve_pose_prosody(
    pose: str = "",
    axis: str = "human",
    rate: str = "",
    pitch: str = "",
    volume: str = "",
    lineage: str = "dami",
) -> Dict[str, Any]:
    """포즈·축·계보(`dami|ara|sia`)에 맞는 오리지널 운율 프로필을 산출한다."""
    lin = str(lineage or "dami").strip().lower()
    if lin not in LINEAGE_VOICE_PROFILES:
        lin = "dami"
    lprof = LINEAGE_VOICE_PROFILES[lin]

    p_key = str(pose or "").strip().lower()
    if p_key not in POSE_PROSODY_MAP:
        p_key = "ai_book_open" if axis == "ai_book" else "human_idle"
    preset = POSE_PROSODY_MAP[p_key]

    if lin == "dami":
        base_pitch = preset["pitch"]
        base_rate = preset["rate"]
        base_vol = preset["volume"]
        tone_ko = preset["tone_ko"]
    else:
        # 아라·시아는 각 계보 고유 음색을 중심에 두고 포즈별 미세 변조만 적용
        p_hz = int(lprof["pitch"].replace("Hz", ""))
        r_pct = int(lprof["rate"].replace("%", ""))
        if "eureka" in p_key:
            p_hz += 1
            r_pct += 2
        elif "thinking" in p_key:
            p_hz -= 1
            r_pct -= 2
        base_pitch = f"{p_hz:+d}Hz"
        base_rate = f"{r_pct:+d}%"
        base_vol = lprof["volume"]
        tone_ko = lprof["tone_ko"]

    eff_pitch = base_pitch if (not pitch or pitch == DEFAULT_DAMI_PITCH) else pitch
    eff_rate = base_rate if (not rate or rate == DEFAULT_DAMI_RATE) else rate
    eff_vol = base_vol if (not volume or volume == DEFAULT_DAMI_VOLUME) else volume
    return {
        "lineage": lin,
        "voice": lprof["voice"],
        "pose_key": p_key,
        "pitch": _sanitize_prosody(eff_pitch, r"[+-]?\d{1,2}Hz", lprof["pitch"]),
        "rate": _sanitize_prosody(eff_rate, r"[+-]?\d{1,2}%", lprof["rate"]),
        "volume": _sanitize_prosody(eff_vol, r"[+-]?\d{1,2}%", lprof["volume"]),
        "web_pitch": lprof["web_pitch"],
        "web_rate": lprof["web_rate"],
        "tone_ko": tone_ko,
    }


def _sanitize_prosody(val: str, pattern: str, fallback: str) -> str:
    s = str(val or "").strip()
    return s if re.fullmatch(pattern, s) else fallback


def normalize_text_for_calm_dami_speech(text: str) -> str:
    """나가토·프라나·이오나 톤 프로필에 맞춘 차분·일관 발화 전용 전처리기.

    `edge-tts`가 `[태그]`, 불릿(`•`), 마크다운 기호, 연속 느낌표(`!!`), 화살표(`→`),
    URL 등을 만나 문장마다 억양이 갑자기 튀는 현상을 제거하고 자연스러운 짧은 휴지로 정제한다.
    """
    s = str(text or "").strip()
    if not s:
        return ""
    # URL·코드블록·마크다운 기호 정리
    s = re.sub(r"```[\s\S]*?```", " 코드 블록 생략. ", s)
    s = re.sub(r"https?://\S+", "", s)
    s = re.sub(r"`([^`]*)`", r"\1", s)
    s = re.sub(r"[*_~#]+", "", s)
    # 대괄호 상태 태그: `[자율학습 시작] 본문` -> `자율학습 시작. 본문`
    s = re.sub(r"\[([^\[\]]{1,40})\]\s*", r"\1. ", s)
    # 불릿·구분자·화살표를 차분한 쉼표/마침표 휴지로 치환
    s = re.sub(r"[\n\r]+\s*[•·\-]\s*", ". ", s)
    s = re.sub(r"[•·]+", ", ", s)
    s = re.sub(r"\s*[→⇒➔|｜]\s*", ", ", s)
    s = re.sub(r"[\n\r]+", ". ", s)
    # 과장된 감탄부호 톤 급등 방지 (`!!`, `!` -> 차분한 마침표 `.`)
    s = re.sub(r"!+", ".", s)
    s = re.sub(r"\?{2,}", "?", s)
    s = re.sub(r"\.{2,}", ".", s)
    # 중복 쉼표/마침표 및 공백 정리
    s = re.sub(r"([.,?])\s*[.,]+", r"\1 ", s)
    s = re.sub(r"\s+", " ", s).strip()
    if s and s[-1] not in ".?다요죠네":
        s += "."
    return s


async def synthesize_speech_mp3_b64(
    text: str,
    axis: str = "human",
    rate: str = DEFAULT_DAMI_RATE,
    pitch: str = DEFAULT_DAMI_PITCH,
    volume: str = DEFAULT_DAMI_VOLUME,
    pose: str = "",
    lineage: str = "dami",
) -> Dict[str, Any]:
    """`edge-tts` 계보별(다미 · 아라 · 시아) 차분 한국어 음성 합성 -> MP3 Base64 반환 (오프라인 시 브라우저 폴백)."""
    clean = normalize_text_for_calm_dami_speech(text)
    if not clean:
        return {"ok": False, "mode": "empty", "audio_b64": None}

    prof = resolve_pose_prosody(pose=pose, axis=axis, rate=rate, pitch=pitch, volume=volume, lineage=lineage)
    voice = prof["voice"]
    safe_rate = prof["rate"]
    safe_pitch = prof["pitch"]
    safe_vol = prof["volume"]

    if not HAS_EDGE_TTS:
        return {
            "ok": False,
            "mode": "browser_web_speech",
            "lineage": prof["lineage"],
            "voice": voice,
            "pitch": safe_pitch,
            "rate": safe_rate,
            "web_pitch": prof["web_pitch"],
            "web_rate": prof["web_rate"],
            "pose": prof["pose_key"],
            "tone_ko": prof["tone_ko"],
            "clean_text": clean[:360],
            "audio_b64": None,
            "reason": "edge-tts 미설치 -> 브라우저 Web Speech API 폴백",
        }
    try:
        comm = edge_tts.Communicate(
            clean[:360],
            voice=voice,
            rate=safe_rate,
            pitch=safe_pitch,
            volume=safe_vol,
        )
        chunks = bytearray()
        async for chunk in comm.stream():
            if chunk.get("type") == "audio" and chunk.get("data"):
                chunks.extend(chunk["data"])
        if not chunks:
            return {
                "ok": False,
                "mode": "browser_web_speech",
                "lineage": prof["lineage"],
                "voice": voice,
                "pitch": safe_pitch,
                "rate": safe_rate,
                "web_pitch": prof["web_pitch"],
                "web_rate": prof["web_rate"],
                "pose": prof["pose_key"],
                "tone_ko": prof["tone_ko"],
                "clean_text": clean[:360],
                "audio_b64": None,
            }
        return {
            "ok": True,
            "mode": "edge_tts_mp3",
            "lineage": prof["lineage"],
            "voice": voice,
            "pitch": safe_pitch,
            "rate": safe_rate,
            "web_pitch": prof["web_pitch"],
            "web_rate": prof["web_rate"],
            "pose": prof["pose_key"],
            "tone_ko": prof["tone_ko"],
            "axis": axis,
            "mime": "audio/mpeg",
            "audio_b64": base64.b64encode(bytes(chunks)).decode("ascii"),
        }
    except Exception as exc:
        return {
            "ok": False,
            "mode": "browser_web_speech",
            "lineage": prof["lineage"],
            "voice": voice,
            "pitch": safe_pitch,
            "rate": safe_rate,
            "web_pitch": prof["web_pitch"],
            "web_rate": prof["web_rate"],
            "pose": prof["pose_key"],
            "tone_ko": prof["tone_ko"],
            "clean_text": clean[:360],
            "audio_b64": None,
            "reason": f"오프라인/네트워크 폴백({type(exc).__name__})",
        }
