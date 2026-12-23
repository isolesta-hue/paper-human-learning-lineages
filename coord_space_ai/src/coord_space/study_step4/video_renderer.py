r"""Step 4: `Dami Studio` 다크 테마 1080p YouTube MP4 자동 영상 렌더러 (`video_renderer.py`).

실시간 화면 녹화(OBS) 없이도, `episode_runner.py`가 기록한 `{ep_id}_replay.json`을 입력받아:
  1. 각 장면의 대사를 다미의 **단일 저음 여성 보이스(`ko-KR-SunHiNeural`, `-10Hz / -8%`)**로 `edge-tts` MP3 합성하고,
  2. 정확한 음성 길이(초)에 맞추어 **`Dami Studio` 다크 테마 3-패널 1080p(`1920×1080`) 프레임**
     (좌측 회전하는 3D 아스키 좌표계 + 양방향 원자/Q9-Branch 트리 | 중앙 다크 학습 대화 로그 | 우측 옵시디언 윤곽선 아스키 다미 아바타)을
     Pillow로 렌더링한 뒤,
  3. `FFmpeg` (`yuv420p`, `H.264 + AAC`, `faststart`)로 유튜브 바로 업로드 가능한 1080p MP4 영상을 생성한다!

지원 환경:
  - Linux / GCP 클라우드 VM (`apt-get install -y ffmpeg` + 한글 폰트 `fonts-nanum` 자동 감지)
  - Windows 로컬 PC (시스템 `ffmpeg` 또는 `imageio-ffmpeg` 자동 감지 + `malgun.ttf`/`consola.ttf`)
"""

from __future__ import annotations

import asyncio
import json
import math
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from PIL import Image, ImageDraw, ImageFont

DEFAULT_DAMI_VOICE = "ko-KR-SunHiNeural"
DEFAULT_DAMI_PITCH = "-10Hz"
DEFAULT_DAMI_RATE = "-8%"
DEFAULT_DAMI_VOLUME = "-5%"

try:
    import edge_tts
    HAS_EDGE_TTS = True
except ImportError:
    HAS_EDGE_TTS = False

UI_AVATAR_PACK_PATH = Path(__file__).resolve().parents[1] / "ui" / "static" / "avatars" / "avatar_ascii_pack.json"


def resolve_ffmpeg_bin() -> Optional[str]:
    """시스템 `ffmpeg` 또는 `imageio-ffmpeg` 내장 바이너리 경로를 탐색한다."""
    sys_ff = shutil.which("ffmpeg")
    if sys_ff:
        return sys_ff
    try:
        import imageio_ffmpeg
        return str(imageio_ffmpeg.get_ffmpeg_exe())
    except Exception:
        return None


def _pick_font(candidates: Sequence[Tuple[str, int]], size: int) -> ImageFont.ImageFont:
    for p, idx in candidates:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size, index=idx)
            except Exception:
                continue
    return ImageFont.load_default()


def _load_fonts() -> Dict[str, ImageFont.ImageFont]:
    sans_reg = [
        (r"C:\Windows\Fonts\malgun.ttf", 0),
        ("/usr/share/fonts/truetype/nanum/NanumGothic.ttf", 0),
        ("/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc", 0),
        ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 0),
        ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 0),
    ]
    sans_bold = [
        (r"C:\Windows\Fonts\malgunbd.ttf", 0),
        ("/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf", 0),
        ("/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc", 0),
        ("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", 0),
        ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 0),
    ]
    # 순수 아스키 윤곽선 아바타용 고정폭 폰트 (정렬 최우선)
    mono_ascii = [
        (r"C:\Windows\Fonts\consola.ttf", 0),
        ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 0),
        ("/usr/share/fonts/truetype/nanum/NanumGothicCoding.ttf", 0),
    ]
    # 3D 사고 좌표계 아스키용 한글+아스키 겸용 고정폭 폰트 (한글 라벨 □□□ 깨짐 0%!)
    mono_ko = [
        ("/usr/share/fonts/truetype/nanum/NanumGothicCoding.ttf", 0),
        (r"C:\Windows\Fonts\gulim.ttc", 1),   # GulimChe (고정폭 한글+ASCII)
        (r"C:\Windows\Fonts\malgun.ttf", 0),
        ("/usr/share/fonts/truetype/nanum/NanumGothic.ttf", 0),
        ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 0),
    ]
    return {
        "title_xl": _pick_font(sans_bold, 42),
        "title_lg": _pick_font(sans_bold, 28),
        "bold": _pick_font(sans_bold, 19),
        "sans": _pick_font(sans_reg, 17),
        "sans_sm": _pick_font(sans_reg, 15),
        "mono_av": _pick_font(mono_ascii, 10),
        "mono_3d": _pick_font(mono_ko, 13),
    }


def _wrap_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont, max_width: int, max_lines: int = 12) -> List[str]:
    out: List[str] = []
    for raw_line in str(text or "").splitlines():
        if not raw_line.strip():
            out.append("")
            continue
        buf = ""
        for ch in raw_line:
            cand = buf + ch
            bbox = draw.textbbox((0, 0), cand, font=font)
            if (bbox[2] - bbox[0]) > max_width and buf:
                out.append(buf)
                buf = ch
                if len(out) >= max_lines:
                    return out[:max_lines]
            else:
                buf = cand
        if buf:
            out.append(buf)
        if len(out) >= max_lines:
            return out[:max_lines]
    return out[:max_lines]


def _project_scene_ascii_for_video(scene_3d: Dict[str, Any], yaw_deg: float, width: int = 58, height: int = 21) -> str:
    """`scene_3d` 점군/간선을 지정 yaw 각도의 3D 등각 아스키로 투영한다 (부드러운 3D 회전 애니메이션용)."""
    grid = [[" " for _ in range(width)] for _ in range(height)]
    bounds = float((scene_3d.get("bounds") or [20])[0])
    rad = math.radians(yaw_deg)
    ca, sa = math.cos(rad), math.sin(rad)

    def _proj(x: float, y: float, z: float) -> Tuple[int, int, float]:
        nx = x / bounds - 0.5
        ny = y / bounds - 0.5
        nz = z / bounds - 0.5
        rx = nx * ca - nz * sa
        rz = nx * sa + nz * ca
        sx = int(round(width * 0.5 + rx * width * 0.62))
        sy = int(round(height * 0.54 - ny * height * 0.62 + rz * height * 0.22))
        return sx, sy, rz

    verts = [
        (0, 0, 0), (bounds, 0, 0), (bounds, bounds, 0), (0, bounds, 0),
        (0, 0, bounds), (bounds, 0, bounds), (bounds, bounds, bounds), (0, bounds, bounds),
    ]
    pv = [_proj(*v) for v in verts]
    for a, b in [(0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),(0,4),(1,5),(2,6),(3,7)]:
        x0, y0, _ = pv[a]
        x1, y1, _ = pv[b]
        st = max(1, abs(x1 - x0), abs(y1 - y0))
        for i in range(0, st + 1, 2):
            xi = int(round(x0 + (x1 - x0) * i / st))
            yi = int(round(y0 + (y1 - y0) * i / st))
            if 0 <= yi < height and 0 <= xi < width and grid[yi][xi] == " ":
                grid[yi][xi] = "."

    p_map: Dict[int, Tuple[int, int, float]] = {}
    for p in scene_3d.get("points", []):
        p_map[int(p["id"])] = _proj(float(p["x"]), float(p["y"]), float(p["z"]))

    for a, b in scene_3d.get("edges", []):
        if a not in p_map or b not in p_map:
            continue
        x0, y0, _ = p_map[a]
        x1, y1, _ = p_map[b]
        st = max(1, abs(x1 - x0), abs(y1 - y0))
        ang = (math.degrees(math.atan2(y1 - y0, x1 - x0)) + 180.0) % 180.0
        ch = "-" if (ang < 22.5 or ang >= 157.5) else ("\\" if ang < 67.5 else ("|" if ang < 112.5 else "/"))
        for i in range(1, st):
            xi = int(round(x0 + (x1 - x0) * i / st))
            yi = int(round(y0 + (y1 - y0) * i / st))
            if 0 <= yi < height and 0 <= xi < width and grid[yi][xi] in (" ", "."):
                grid[yi][xi] = ch

    ordered = sorted(scene_3d.get("points", []), key=lambda p: p_map[int(p["id"])][2])
    for p in ordered:
        sx, sy, _ = p_map[int(p["id"])]
        if not (0 <= sy < height and 0 <= sx < width):
            continue
        ch = "!" if (float(p.get("charge", 0)) < 0 or int(p.get("group", 2)) == 5) else ("@" if int(p.get("group", 2)) in (0, 3) else "*")
        grid[sy][sx] = ch
        lbl = str(p.get("label", ""))[:6]
        for k, lc in enumerate(lbl):
            if sx + 2 + k < width and grid[sy][sx + 2 + k] in (" ", "."):
                grid[sy][sx + 2 + k] = lc
    return "\n".join("".join(r) for r in grid)


def render_studio_frame_1080p(
    scene: Dict[str, Any],
    replay_meta: Dict[str, Any],
    avatar_pack: Dict[str, Any],
    fonts: Dict[str, ImageFont.ImageFont],
    yaw_deg: float = 35.0,
    progress_frac: float = 0.0,
    history_tail: Sequence[Dict[str, str]] = (),
    avatar_frame_idx: int = 0,
) -> Image.Image:
    """`Dami Studio` 다크 테마 1920×1080 1프레임을 렌더링한다 (10-프레임 GIF 아바타 모션 지원)."""
    W, H = 1920, 1080
    im = Image.new("RGB", (W, H), (10, 14, 20))
    d = ImageDraw.Draw(im)

    kind = scene.get("kind", "study_lesson")
    pose_key = scene.get("pose", "human_idle")
    pose_entry = (avatar_pack.get("poses") or {}).get(pose_key) or next(iter((avatar_pack.get("poses") or {}).values()), {})
    frames_list = pose_entry.get("ascii_frames") or [pose_entry.get("ascii", "")]
    active_ascii = str(frames_list[int(avatar_frame_idx) % max(1, len(frames_list))])

    # 1) 오프닝 타이틀 카드 & 최종 성적표 전체 화면 연출
    if kind in ("title_card", "report_card"):
        d.rectangle([0, 0, W, 64], fill=(15, 21, 31))
        d.line([0, 64, W, 64], fill=(32, 44, 61), width=2)
        d.text((28, 20), f"★ DAMI STUDIO  |  {replay_meta.get('grade_label_ko', '')}  |  Helix v6.0 (0% Attention · 0-BP)", fill=(228, 235, 243), font=fonts["bold"])

        # 좌측 메인 카드
        d.rounded_rectangle([60, 120, 1200, 990], radius=16, fill=(17, 23, 34), outline=(44, 59, 82), width=2)
        badge_txt = "EPISODE OPENING" if kind == "title_card" else "GRADE REPORT CARD"
        d.rounded_rectangle([96, 158, 350, 198], radius=8, fill=(24, 56, 56), outline=(78, 197, 184))
        d.text((118, 167), badge_txt, fill=(122, 233, 216), font=fonts["bold"])

        title_lines = _wrap_text(d, scene.get("heading", ""), fonts["title_xl"], 1040, max_lines=3)
        ty = 232
        for tl in title_lines:
            d.text((96, ty), tl, fill=(240, 246, 252), font=fonts["title_xl"])
            ty += 56
        d.text((96, ty + 8), str(scene.get("subheading", "")), fill=(213, 170, 96), font=fonts["bold"])

        body_lines = _wrap_text(d, scene.get("dami_text", ""), fonts["title_lg"], 1040, max_lines=10)
        by = ty + 78
        for bl in body_lines:
            d.text((96, by), bl, fill=(210, 222, 235), font=fonts["title_lg"])
            by += 44

        # 우측 풀-하이트 윤곽선 아스키 아바타 (GIF 프레임 순환!)
        d.rounded_rectangle([1240, 120, 1860, 990], radius=16, fill=(12, 16, 24), outline=(44, 59, 82), width=2)
        ascii_lines = active_ascii.splitlines()[:62]
        for li, ln in enumerate(ascii_lines):
            d.text((1268, 150 + int(li * 13.0)), ln, fill=(215, 228, 240), font=fonts["mono_av"])
        return im

    # 2) 일반 3-패널 `Dami Studio` 다크 테마 화면
    ms = scene.get("metrics_snapshot") or {}
    d.rectangle([0, 0, W, 62], fill=(15, 21, 31))
    d.line([0, 62, W, 62], fill=(32, 44, 61), width=2)
    d.text((24, 18), "★ DAMI STUDIO", fill=(228, 235, 243), font=fonts["bold"])
    stat_str = f"{replay_meta.get('grade_label_ko', '')}  |  D={ms.get('wave_dim', 512)}  ·  SNR {ms.get('snr', 0.7):.3f}  ·  기억 {ms.get('num_events', 0)}건"
    d.rounded_rectangle([220, 12, 860, 50], radius=8, fill=(23, 32, 48), outline=(38, 52, 72))
    d.text((240, 20), stat_str, fill=(176, 194, 214), font=fonts["sans"])
    d.text((1460, 20), "0% Attention · 0-BP Wave AI (CC-BY-SA)", fill=(130, 147, 168), font=fonts["sans_sm"])

    # 진행률 바
    bar_w = int(W * max(0.0, min(1.0, progress_frac)))
    d.rectangle([0, 62, bar_w, 66], fill=(78, 197, 184))

    # 3 패널 프레임
    L = (18, 80, 540, 1062)
    C = (556, 80, 1304, 1062)
    R = (1320, 80, 1902, 1062)
    panel_meta = [
        (L, "3D 사고 좌표계 (20³)", f"3D 아스키 · yaw {int(yaw_deg)}°"),
        (C, f"다미 자율 학습실 — {scene.get('subject', '')}", f"Scene {scene.get('scene_idx', 1)}"),
        (R, pose_entry.get("label_ko", "학생 다미"), "AI 책 축 · 아스키" if scene.get("axis") == "ai_book" else "인간 축 · 아스키"),
    ]
    for (x0, y0, x1, y1), title, tag in panel_meta:
        d.rounded_rectangle([x0, y0, x1, y1], radius=12, fill=(17, 23, 34), outline=(32, 44, 61), width=2)
        d.rounded_rectangle([x0, y0, x1, y0 + 48], radius=12, fill=(20, 28, 41), outline=(32, 44, 61))
        d.text((x0 + 18, y0 + 13), title, fill=(228, 235, 243), font=fonts["bold"])
        tb = d.textbbox((0, 0), tag, font=fonts["sans_sm"])
        d.text((x1 - (tb[2] - tb[0]) - 18, y0 + 15), tag, fill=(130, 147, 168), font=fonts["sans_sm"])

    # ---- LEFT PANE: 회전 3D 아스키 + 양방향 인코더 / Q9-Branch ----
    d.rounded_rectangle([34, 144, 524, 520], radius=10, fill=(11, 16, 23), outline=(32, 44, 61))
    s3d = scene.get("scene_3d")
    if s3d and s3d.get("points"):
        art3d = _project_scene_ascii_for_video(s3d, yaw_deg=yaw_deg, width=54, height=20)
        for li, ln in enumerate(art3d.splitlines()):
            d.text((46, 162 + li * 17), ln, fill=(122, 233, 216), font=fonts["mono_3d"])
    else:
        d.text((130, 315), "[도플러 선택 수면 · 파동 정화 중]", fill=(122, 233, 216), font=fonts["sans"])

    # 양방향 인코더 카드
    d.rounded_rectangle([34, 538, 524, 780], radius=10, fill=(23, 32, 48), outline=(32, 44, 61))
    mg = (s3d or {}).get("macro_gestalt") or {}
    d.text((50, 552), f"양방향 인코더  |  {mg.get('topology_kind', 'HELIX_WAVE')}", fill=(78, 197, 184), font=fonts["bold"])
    g_lines = _wrap_text(d, mg.get("korean_gestalt_summary", "파동 뱅크 안정화 진행 중"), fonts["sans_sm"], 456, max_lines=4)
    for gi, gln in enumerate(g_lines):
        d.text((50, 588 + gi * 24), gln, fill=(220, 230, 242), font=fonts["sans_sm"])
    atoms = (s3d or {}).get("micro_atoms") or []
    if atoms:
        atom_txt = " · ".join(f"{a['subject']}({a['atom_type']})" for a in atoms[:4])
        for ai, aln in enumerate(_wrap_text(d, "원자: " + atom_txt, fonts["sans_sm"], 456, max_lines=2)):
            d.text((50, 704 + ai * 24), aln, fill=(213, 170, 96), font=fonts["sans_sm"])

    # Q9-Branch 카드
    d.rounded_rectangle([34, 796, 524, 1044], radius=10, fill=(23, 32, 48), outline=(32, 44, 61))
    d.text((50, 810), "Q9-Branch 병렬 가지 · 연속 반감 가지치기", fill=(213, 170, 96), font=fonts["bold"])
    tree = scene.get("thinking_tree")
    if tree and tree.get("rounds"):
        lr = tree["rounds"][-1]
        by = 846
        for b in (lr.get("branches") or [])[:4]:
            is_win = lr.get("winning_strategy") == b.get("strategy") and lr.get("status") == "ANSWER"
            col = (63, 185, 122) if is_win else ((78, 197, 184) if b.get("survived_rung1") else (120, 134, 152))
            tag_b = "[채택]" if is_win else ("[생존]" if b.get("survived_rung1") else "[가지치기]")
            d.text((50, by), f"{tag_b} {b.get('strategy', '')} (R1={float(b.get('rung1_score', 0)):.2f})", fill=col, font=fonts["sans_sm"])
            by += 44
    else:
        d.text((50, 855), "0-BP 직접 독해 모드 — 퀴즈 시 4가지 병렬 탐색 활성화", fill=(130, 147, 168), font=fonts["sans_sm"])

    # ---- CENTER PANE: 다크 대화·학습 로그 ----
    cy = 148
    # 직전 짧은 히스토리 1건 (흐리게)
    if history_tail:
        prev = history_tail[-1]
        d.rounded_rectangle([580, cy, 1280, cy + 102], radius=10, fill=(15, 22, 33), outline=(28, 39, 54))
        d.text((598, cy + 12), f"이전 완료: {prev.get('heading', '')[:50]}", fill=(115, 132, 154), font=fonts["sans_sm"])
        for pi, pln in enumerate(_wrap_text(d, prev.get("dami_text", ""), fonts["sans_sm"], 660, max_lines=2)):
            d.text((598, cy + 40 + pi * 24), pln, fill=(135, 150, 170), font=fonts["sans_sm"])
        cy += 120

    # 현재 단원/문제 버블 (우측 정렬 느낌)
    u_txt = scene.get("user_text", "")
    if u_txt:
        u_lines = _wrap_text(d, u_txt, fonts["sans"], 640, max_lines=9)
        uh = 38 + len(u_lines) * 28
        d.rounded_rectangle([610, cy, 1282, cy + uh], radius=12, fill=(29, 57, 72))
        for ui, uln in enumerate(u_lines):
            d.text((628, cy + 18 + ui * 28), uln, fill=(240, 246, 252), font=fonts["sans"])
        cy += uh + 20

    # 다미 응답 버블
    d_lines = _wrap_text(d, scene.get("dami_text", ""), fonts["sans"], 645, max_lines=12)
    dh = 64 + len(d_lines) * 29
    d.rounded_rectangle([580, cy, 1265, min(1038, cy + dh)], radius=12, fill=(22, 31, 46), outline=(52, 74, 98), width=2)
    d.text((598, cy + 14), f"다미  ·  {scene.get('heading', '')[:42]}", fill=(78, 197, 184), font=fonts["bold"])
    for di, dln in enumerate(d_lines):
        if cy + 48 + di * 29 > 1010:
            break
        d.text((598, cy + 48 + di * 29), dln, fill=(228, 235, 243), font=fonts["sans"])

    # ---- RIGHT PANE: 풀-하이트 옵시디언 윤곽선 아스키 다미 ----
    d.rounded_rectangle([1336, 144, 1886, 1044], radius=12, fill=(12, 16, 24), outline=(32, 44, 61))
    # 상단 반투명 말풍선
    d.rounded_rectangle([1352, 160, 1870, 264], radius=10, fill=(18, 25, 37), outline=(52, 74, 98))
    d.text((1368, 170), "다미 (단일 저음 여성 보이스 · -10Hz)", fill=(78, 197, 184), font=fonts["sans_sm"])
    sp_lines = _wrap_text(d, scene.get("speech_text", ""), fonts["sans_sm"], 486, max_lines=2)
    for si, sln in enumerate(sp_lines):
        d.text((1368, 198 + si * 25), sln, fill=(228, 235, 243), font=fonts["sans_sm"])

    # 고해상도 윤곽선 라인아트 아스키 (10-프레임 GIF 모션 + 좌우 대칭 여백!)
    ascii_lines = active_ascii.splitlines()[:58]
    for li, ln in enumerate(ascii_lines):
        d.text((1358, 282 + int(li * 12.8)), ln, fill=(215, 228, 240), font=fonts["mono_av"])

    return im


async def _synth_voice_mp3(text: str, out_mp3: Path) -> bool:
    if not HAS_EDGE_TTS or not text.strip():
        return False
    try:
        comm = edge_tts.Communicate(
            text.strip()[:420],
            voice=DEFAULT_DAMI_VOICE,
            rate=DEFAULT_DAMI_RATE,
            pitch=DEFAULT_DAMI_PITCH,
            volume=DEFAULT_DAMI_VOLUME,
        )
        await comm.save(str(out_mp3))
        return out_mp3.exists() and out_mp3.stat().st_size > 200
    except Exception:
        return False


def _probe_audio_duration(ffmpeg_bin: str, audio_path: Path, fallback_sec: float = 5.0) -> float:
    """오디오 파일(WAV/MP3)의 정확한 실제 길이(초)를 측정한다 (말 잘림 0% 보장!)."""
    if audio_path.suffix.lower() == ".wav":
        try:
            import wave
            with wave.open(str(audio_path), "rb") as wf:
                return max(1.5, wf.getnframes() / float(max(1, wf.getframerate())))
        except Exception:
            pass
    try:
        proc = subprocess.run(
            [ffmpeg_bin, "-i", str(audio_path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=15,
        )
        import re
        m = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", proc.stderr)
        if m:
            sec = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))
            return max(1.5, sec)
    except Exception:
        pass
    return fallback_sec


def render_episode_mp4(
    replay_json_path: Path,
    out_mp4_path: Path,
    frames_per_scene: int = 10,
    preview_png_path: Optional[Path] = None,
    voice_anchor_wav: Optional[Path] = None,
    voice_anchor_text: str = "",
    preloaded_qwen_model: Any = None,
    preloaded_qwen_prompt: Any = None,
    require_qwen_tts: bool = False,
) -> Dict[str, Any]:
    """`{ep_id}_replay.json`을 1080p 다크 스튜디오 YouTube MP4 영상으로 렌더링한다.

    - 말 잘림 0%: 정확한 오디오 길이 + `0.95s` 여운 패딩(`apad` + `tpad=stop_mode=clone`, `-shortest` 제거!).
    - GIF 아바타 모션: 매 장면이 아바타의 10-프레임 GIF 루프(책장 넘기기·눈 깜빡임·호흡·파동 반짝임)를 부드럽게 순환!
    - 선택적 `Qwen3-TTS` 보이스 클론: `voice_anchor_wav` 제공 시 Apache 2.0 `Qwen/Qwen3-TTS-12Hz-1.7B-Base`로 자연스러운 소녀 보이스 합성!
    """
    ffmpeg_bin = resolve_ffmpeg_bin()
    if not ffmpeg_bin:
        raise RuntimeError("FFmpeg를 찾을 수 없습니다 (`ffmpeg` 또는 `imageio-ffmpeg` 설치 필요).")

    # 선택적 Qwen3-TTS 제로샷 보이스 클론 모델 로드 (일괄 실행 시 preloaded 객체 재사용!)
    qwen_model = preloaded_qwen_model
    qwen_prompt = preloaded_qwen_prompt
    if qwen_model is None and voice_anchor_wav is not None and Path(voice_anchor_wav).exists():
        try:
            import torch
            from qwen_tts import Qwen3TTSModel
            load_kwargs: Dict[str, Any] = {
                "device_map": "cuda:0" if torch.cuda.is_available() else "cpu",
                "dtype": torch.float16 if torch.cuda.is_available() else torch.float32,
            }
            try:
                qwen_model = Qwen3TTSModel.from_pretrained(
                    "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
                    attn_implementation="sdpa",
                    **load_kwargs,
                )
            except Exception:
                qwen_model = Qwen3TTSModel.from_pretrained(
                    "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
                    **load_kwargs,
                )
            if hasattr(qwen_model, "create_voice_clone_prompt") and voice_anchor_text:
                qwen_prompt = qwen_model.create_voice_clone_prompt(
                    ref_audio=str(voice_anchor_wav),
                    ref_text=voice_anchor_text,
                )
        except Exception as exc:
            if require_qwen_tts:
                raise RuntimeError(f"Qwen3-TTS 필수 모드 로드 실패: {exc}") from exc
            print(f"[VIDEO][WARN] Qwen3-TTS load fallback to edge-tts: {exc}")
            qwen_model = None
    if require_qwen_tts and qwen_model is None:
        raise RuntimeError("Qwen3-TTS 필수 모드이나 모델이 로드되지 않았습니다.")

    replay = json.loads(Path(replay_json_path).read_text(encoding="utf-8"))
    avatar_pack = json.loads(UI_AVATAR_PACK_PATH.read_text(encoding="utf-8"))
    fonts = _load_fonts()
    scenes: List[Dict[str, Any]] = list(replay.get("scenes", []))
    out_mp4_path = Path(out_mp4_path)
    out_mp4_path.parent.mkdir(parents=True, exist_ok=True)

    total_sec = 0.0
    history_tail: List[Dict[str, str]] = []

    with tempfile.TemporaryDirectory(prefix="dami_vid_") as tmp_str:
        tmp_dir = Path(tmp_str)
        clip_paths: List[Path] = []

        for idx, sc in enumerate(scenes):
            sc_dir = tmp_dir / f"sc_{idx:03d}"
            sc_dir.mkdir(parents=True, exist_ok=True)

            # 1) 음성 합성 (Qwen3-TTS 우선 -> edge-tts 폴백) + 정확한 오디오 길이 계측 (말 잘림 0%!)
            speech_txt = str(sc.get("speech_text", "")).strip()
            audio_path: Optional[Path] = None
            if qwen_model is not None and speech_txt:
                try:
                    import soundfile as sf
                    import torch
                    wav_p = sc_dir / "voice.wav"
                    with torch.inference_mode():
                        if qwen_prompt is not None:
                            wavs, sr = qwen_model.generate_voice_clone(
                                text=speech_txt[:420],
                                language="Korean",
                                voice_clone_prompt=qwen_prompt,
                            )
                        else:
                            wavs, sr = qwen_model.generate_voice_clone(
                                text=speech_txt[:420],
                                language="Korean",
                                ref_audio=str(voice_anchor_wav),
                                ref_text=voice_anchor_text or "안녕하세요. 다미입니다.",
                            )
                    sf.write(str(wav_p), wavs[0], sr)
                    if wav_p.exists() and wav_p.stat().st_size > 1000:
                        audio_path = wav_p
                except Exception as exc:
                    print(f"[VIDEO][WARN] Qwen3-TTS scene {idx} fallback: {exc}")

            if audio_path is None:
                mp3_p = sc_dir / "voice.mp3"
                if asyncio.run(_synth_voice_mp3(speech_txt, mp3_p)):
                    audio_path = mp3_p

            if audio_path is not None:
                raw_audio_sec = _probe_audio_duration(ffmpeg_bin, audio_path, fallback_sec=float(sc.get("est_duration_sec", 6.5)))
                scene_dur = raw_audio_sec + 0.95  # 말이 끝난 뒤 0.95초 차분한 여운 보장 (절대 잘림 0%!)
            else:
                scene_dur = float(sc.get("est_duration_sec", 5.0))
            total_sec += scene_dur

            # 2) GIF 아바타 10-프레임 순환 + 3D 아스키 부드러운 회전 프레임 렌더링 (약 3.0~3.5 FPS 애니메이션!)
            n_frames = max(int(frames_per_scene), int(round(scene_dur * 3.0)))
            n_frames = min(45, max(10, n_frames))
            prog = idx / max(1, len(scenes) - 1)

            for fi in range(n_frames):
                yaw = 25.0 + (60.0 * fi / max(1, n_frames - 1))
                frame_img = render_studio_frame_1080p(
                    scene=sc,
                    replay_meta=replay,
                    avatar_pack=avatar_pack,
                    fonts=fonts,
                    yaw_deg=yaw,
                    progress_frac=prog,
                    history_tail=history_tail,
                    avatar_frame_idx=fi,
                )
                frame_img.save(sc_dir / f"f_{fi:03d}.png", format="PNG")
                if preview_png_path is not None and fi == 3 and idx == min(2, len(scenes) - 1):
                    Path(preview_png_path).parent.mkdir(parents=True, exist_ok=True)
                    frame_img.save(preview_png_path, format="PNG", optimize=True)

            # 3) 말 잘림 원천 차단 FFmpeg 인코딩 (`tpad` + `apad`, `-shortest` 미사용!)
            clip_mp4 = sc_dir / "clip.mp4"
            in_fps = n_frames / max(1.0, scene_dur)
            cmd = [ffmpeg_bin, "-y", "-framerate", f"{in_fps:.4f}", "-i", str(sc_dir / "f_%03d.png")]
            if audio_path is not None:
                cmd += ["-i", str(audio_path)]
            else:
                cmd += ["-f", "lavfi", "-i", "anullsrc=channel_layout=mono:sample_rate=24000"]
            cmd += [
                "-vf", "tpad=stop_mode=clone:stop_duration=2.0",
                "-af", f"apad=whole_dur={scene_dur:.3f}",
                "-t", f"{scene_dur:.3f}",
                "-r", "24",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "128k", "-ar", "24000", "-ac", "1",
                str(clip_mp4),
            ]
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            clip_paths.append(clip_mp4)

            if sc.get("kind") in ("study_lesson", "graph_lab", "quiz_check"):
                history_tail.append({"heading": sc.get("heading", ""), "dami_text": sc.get("dami_text", "")})

        # 4) 최종 1080p YouTube MP4 병합
        concat_txt = tmp_dir / "concat.txt"
        concat_txt.write_text(
            "\n".join(f"file '{str(cp).replace(chr(92), '/')}'" for cp in clip_paths),
            encoding="utf-8",
        )
        subprocess.run(
            [
                ffmpeg_bin, "-y",
                "-f", "concat", "-safe", "0", "-i", str(concat_txt),
                "-c", "copy", "-movflags", "+faststart",
                str(out_mp4_path),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    size_mb = round(out_mp4_path.stat().st_size / (1024.0 * 1024.0), 2)
    return {
        "ok": True,
        "mp4_path": str(out_mp4_path),
        "scenes_rendered": len(scenes),
        "duration_sec": round(total_sec, 1),
        "size_mb": size_mb,
        "voice_engine": "qwen3_tts_voice_clone" if qwen_model is not None else "edge_tts",
        "preview_png": str(preview_png_path) if preview_png_path else None,
    }
