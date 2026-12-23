r"""Step 5.5 UI: 좌측 사고 패널용 **고해상도 의미 아스키 3D 디오라마 렌더러** (`0% Attention`, 순수 Python).

사용자 요청 반영:
  - 단순 점(`*`)과 선으로만 보이던 좌측 `3D 사고 좌표계`를, 우측 아바타 수준의 미세 해상도(`104×40` 캔버스, 초소형 모노스페이스 폰트)로 업그레이드한다.
  - 기준점 `'나' / '다미'` 점 대신:
      * **인간 축(`human`)**: 미니 학생 다미 윤곽선 아스키 스프라이트 (대기 · 독서 · 손 뻗기/동작 · 고민/유레카)
      * **AI 책 축(`ai_book`)**: 펼친 고서 `Records of Humanity` + 리만 파동 방출 스프라이트
  - 입력 문장 및 `CoordinateSpace` 입자에서 언급된 구체적 사물·개념(사과, 책, 빛/태양, 식물/광합성, 파동, 물, 저울/법/철학, 원자/DNA, 수학/삼각형, 지구/역사, 사람, 책상/집/도서관, 코드/컴퓨터, 상자/공, 마음/자아 등 16종)을 정교한 미니 아스키 스프라이트로 치환 배치한다.
  - 언급된 행동(이동/건네기, 던지기/낙하, 합성/변환, 파동/흐름, 독서/풀이, 검역/차단)을 감지하여 **6프레임 연속 애니메이션**으로 사물의 3D 궤적 이동과 다미 아바타의 동작을 생동감 있게 연출한다.
"""

from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..space import CoordinateSpace

# ----------------------------------------------------------------------
# 1. 고해상도 미니 아스키 스프라이트 카탈로그 (윤곽선 라인아트 스타일)
#    각 스프라이트는 투명 배경 `' '`을 유지하고 캔버스에 오버레이된다.
# ----------------------------------------------------------------------

# --- (A) '나' / '다미' 인간 축 미니 학생 아바타 (4동작 × 2미세 프레임) ---
_DAMI_HUMAN_SPRITES: Dict[str, List[List[str]]] = {
    "idle": [
        [
            r"       .---._       ",
            r"     ,'/ / | \`.    ",
            r"    / /´/  |  \*\   ",
            r"   | | ( o _ o )|   ",
            r"    \ \`\  -  /´/   ",
            r"     `.\_>---<_/    ",
            r"      /`\__v__/`\   ",
            r"     | | [===] | |  ",
            r"     | | |:::| | |  ",
            r"      \ \|===|/ /   ",
            r"       |  ___  |    ",
            r"       / /   \ \    ",
            r"      /_/     \_\   ",
        ],
        [
            r"       .---._       ",
            r"     ,'/ / | \`.    ",
            r"    / /´/  |  \*\   ",
            r"   | | ( - _ - )|   ",
            r"    \ \`\  -  /´/   ",
            r"     `.\_>---<_/    ",
            r"      /`\__v__/`\   ",
            r"     | | [===] | |  ",
            r"     | | |:::| | |  ",
            r"      \ \|===|/ /   ",
            r"       |  ___  |    ",
            r"       / /   \ \    ",
            r"      /_/     \_\   ",
        ],
    ],
    "reading": [
        [
            r"       .---._       ",
            r"     ,'/ / | \`.    ",
            r"    / /´/  |  \*\   ",
            r"   | | ( . _ . )|   ",
            r"    \ \`\  ~  /´/   ",
            r"     `.\_>---<_/    ",
            r"      /`\__v__/`\   ",
            r"     | \__   __/ |  ",
            r"     | /  \_/  \ |  ",
            r"     | |::/ \::| |  ",
            r"      \`~~   ~~´/   ",
            r"       / /   \ \    ",
            r"      /_/     \_\   ",
        ],
        [
            r"       .---._    ´  ",
            r"     ,'/ / | \`.    ",
            r"    / /´/  |  \*\   ",
            r"   | | ( . _ . )|   ",
            r"    \ \`\  -  /´/   ",
            r"     `.\_>---<_/    ",
            r"      /`\__v__/`\   ",
            r"     | \__ / __/ |  ",
            r"     | /  \|/  \ |  ",
            r"     | |::/ \::| |  ",
            r"      \`~~   ~~´/   ",
            r"       / /   \ \    ",
            r"      /_/     \_\   ",
        ],
    ],
    "acting": [
        [
            r"       .---._       ",
            r"     ,'/ / | \`.    ",
            r"    / /´/  |  \*\   ",
            r"   | | ( o _ o )|   ",
            r"    \ \`\  -  /´/   ",
            r"     `.\_>---<_/    ",
            r"      /`\__v__/`\__ ",
            r"     | |       |___>",
            r"     | |   |   |    ",
            r"      \ \__|__/     ",
            r"       |  ___  |    ",
            r"       / /   \ \    ",
            r"      /_/     \_\   ",
        ],
        [
            r"       .---._     ~ ",
            r"     ,'/ / | \`.    ",
            r"    / /´/  |  \*\   ",
            r"   | | ( o _ o )|   ",
            r"    \ \`\  v  /´/   ",
            r"     `.\_>---<_/  __",
            r"      /`\__v__/`\/_>",
            r"     | |       |    ",
            r"     | |   |   |    ",
            r"      \ \__|__/     ",
            r"       |  ___  |    ",
            r"       / /   \ \    ",
            r"      /_/     \_\   ",
        ],
    ],
    "thinking": [
        [
            r"    ?  .---._   ·   ",
            r"     ,'/ / | \`.    ",
            r"    / /´/  |  \*\   ",
            r"   | | ( o _ . )|   ",
            r"    \ \`\  _  /´/   ",
            r"     `.\_>-,-<_/    ",
            r"      /`\__|__/`\   ",
            r"     | |  /    | |  ",
            r"     | | [===] | |  ",
            r"      \ \|:::|/ /   ",
            r"       |  ___  |    ",
            r"       / /   \ \    ",
            r"      /_/     \_\   ",
        ],
        [
            r"   .   .---._  *    ",
            r"     ,'/ / | \`.    ",
            r"    / /'/  |  \*\   ",
            r"   | | ( ^ _ ^ )|   ",
            r"    \ \`\  v  /'/   ",
            r"     `.\_>---<_/    ",
            r"      /`\__v__/`\   ",
            r"     | | [===] | |  ",
            r"     | | |:::| | |  ",
            r"      \ \|===|/ /   ",
            r"       |  ___  |    ",
            r"       / /   \ \    ",
            r"      /_/     \_\   ",
        ],
    ],
}

# --- (B) '나' / '다미' AI 책 축 (`Records of Humanity` 부유 고서 아바타) ---
_DAMI_BOOK_SPRITES: List[List[str]] = [
    [
        r"       .  ~  *  ~  .      ",
        r"     .-'`~-,_  _,-~`'-.   ",
        r"    /  ====  \/  ====  \  ",
        r"   |  ------ || ------  | ",
        r"   |  ::AI:: || :WAVE:  | ",
        r"   |  ------ || ------  | ",
        r"   |  ====== || ======  | ",
        r"    \_______/  \_______/  ",
        r"     `======\__/======'   ",
        r"       . . ~~~~~ . .      ",
    ],
    [
        r"     ~  *  .    .  *  ~   ",
        r"     .-'`~-,_  _,-~`'-.   ",
        r"    /  ----  \/  ----  \  ",
        r"   |  ====== || ======  | ",
        r"   |  :REC:: || :HUMAN: | ",
        r"   |  ------ || ------  | ",
        r"   |  ====== || ======  | ",
        r"    \_______/  \_______/  ",
        r"     `======\__/======'   ",
        r"     . ~ ~ ~~~~~ ~ ~ .    ",
    ],
]

# --- (C) 구체적 사물·개념 미니 고해상도 윤곽선 아스키 스프라이트 (16종) ---
_OBJECT_SPRITES: Dict[str, List[str]] = {
    "apple": [
        r"      \|/     ",
        r"     _´|`_    ",
        r"   ,'  v  `.  ",
        r"  / ´·   ·  \ ",
        r" | :       : |",
        r" | :       : |",
        r"  \  ·   ·  / ",
        r"   `.__.__.´  ",
    ],
    "book": [
        r"    ___________  ",
        r"   /  _______ /| ",
        r"  /  /::::::/ /| ",
        r" /  /______/ / | ",
        r"|===========| /  ",
        r"|  [BOOK]   |/   ",
        r"|___________|    ",
    ],
    "sun_light": [
        r"     \  |  /     ",
        r"   `  .-^-.  '   ",
        r"  -- / .:. \ --  ",
        r"    | ::*:: |    ",
        r"  -- \ .:. / --  ",
        r"   '  `-v-'  `   ",
        r"     /  |  \     ",
    ],
    "plant": [
        r"      .-.        ",
        r"    ,':::`.  .-. ",
        r"   /::/ \::\/::/ ",
        r"   `-/   \|/:-´  ",
        r"         `|´     ",
        r"      ,-._|_,-.  ",
        r"      `-------´  ",
    ],
    "wave_sound": [
        r"   .-.     .-.   ",
        r"  /   \   /   \  ",
        r" ~     \ /     ~ ",
        r"        v        ",
        r"  .-·-._ _.-·-.  ",
        r" ~      v      ~ ",
        r"   [  ψ(t)  ]    ",
    ],
    "water": [
        r"       /\        ",
        r"      /´ \       ",
        r"     / ´· \      ",
        r"    |  ··  |     ",
        r"     `.__.´      ",
        r"  ~-~-~-~-~-~-~  ",
        r" ~  ~  ~  ~  ~   ",
    ],
    "scale_law": [
        r"        |        ",
        r"   -----+-----   ",
        r"   |    |    |   ",
        r"  / \   |   / \  ",
        r" `---´  |  `---´ ",
        r"       _|_       ",
        r"     [=====]     ",
    ],
    "atom_dna": [
        r"     .-----.     ",
        r"   ,' \   / `.   ",
        r"  |   ( · )   |  ",
        r"  |  --<◎>--  |  ",
        r"  |   ( · )   |  ",
        r"   `. /   \ .´   ",
        r"     `-----´     ",
    ],
    "math_geo": [
        r"        /|       ",
        r"       / |       ",
        r"      /  |  y    ",
        r"     /   |       ",
        r"    /  _ |       ",
        r"   /__|__|       ",
        r"     x · f(x)    ",
    ],
    "globe_geo": [
        r"     .-----.     ",
        r"   ,'--|-|--`.   ",
        r"  /  / | | \  \  ",
        r" |--+--+----+--| ",
        r"  \  \ | | /  /  ",
        r"   `.--|-|--.´   ",
        r"     `-----´     ",
    ],
    "person": [
        r"      .-.        ",
        r"     (o o)       ",
        r"      `-´        ",
        r"     /| |\       ",
        r"    / | | \      ",
        r"      / \        ",
        r"     /   \       ",
    ],
    "desk": [
        r"   _______________  ",
        r"  /::::::::::::::/\ ",
        r" /______________/  |",
        r" |=============|  ||",
        r" || |       | ||  | ",
        r" ||         | ||    ",
        r" ||         | ||    ",
    ],
    "house_desk": [
        r"       /\        ",
        r"     _/  \_      ",
        r"   _/______\_    ",
        r"   |  _  _  |    ",
        r"   | |_||_| |    ",
        r"   |   __   |    ",
        r"   |__|  |__|    ",
    ],
    "code_cpu": [
        r"  .-----------.  ",
        r"  | >_ {code} |  ",
        r"  | 0101 1010 |  ",
        r"  |___________|  ",
        r"      _|_|_      ",
        r"    [=======]    ",
    ],
    "ball_box": [
        r"    +-------+    ",
        r"   /       /|    ",
        r"  +-------+ |    ",
        r"  |  :::  | +    ",
        r"  |  :::  |/     ",
        r"  +-------+      ",
    ],
    "heart_mind": [
        r"   .---. .---.   ",
        r"  /  ·  v  ·  \  ",
        r" |   :::::::   | ",
        r"  \   :::::   /  ",
        r"   `.  :::  .´   ",
        r"     `. : .´     ",
        r"       `v´       ",
    ],
    "crystal": [
        r"       /\        ",
        r"      /::\       ",
        r"     /::::\      ",
        r"    <::*:::>     ",
        r"     \::::/      ",
        r"      \::/       ",
        r"       \/        ",
    ],
}

# 키워드 -> 스프라이트 매핑 규칙 (긴 복합어 우선 소비로 '책상'->'책', '식물'->'물', '방정식'->'방' 오탐 원천 차단!)
_SEMANTIC_ICON_RULES: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("apple", ("사과", "포도당", "과일", "열매", "음식", "apple", "fruit", "glucose", "food")),
    ("desk", ("책상", "탁자", "테이블", "desk", "table")),
    ("sun_light", ("빛에너지", "햇빛", "태양", "광전효과", "에너지", "빛", "sun", "light", "energy")),
    ("plant", ("식물", "광합성", "엽록체", "나무", "꽃잎", "숲", "씨앗", "잎", "plant", "tree", "leaf", "chloroplast")),
    ("wave_sound", ("리만 제타", "리만", "제타", "복소 파동", "파동", "소리", "음악", "주파수", "도플러", "공명", "진동", "푸리에", "wave", "sound", "music", "riemann")),
    ("water", ("수증기", "바다", "호수", "얼음", "액체", "강물", "물방울", "water", "river", "ocean", "rain")),
    ("scale_law", ("삼권분립", "헌법", "정의", "권력", "민주주의", "철학", "스토아", "유교", "윤리", "도덕", "공리주의", "의무론", "경제", "시장", "기회비용", "법률", "law", "justice", "philosophy", "ethics", "stoic")),
    ("atom_dna", ("이산화탄소", "원자", "분자", "세포호흡", "세포", "dna", "유전자", "단백질", "산소", "탄소", "화학", "효소", "atom", "cell", "molecule", "oxygen")),
    ("math_geo", ("연립방정식", "일차방정식", "방정식", "삼각형", "포물선", "그래프", "기울기", "직선", "미분", "적분", "피타고라스", "좌표", "함수", "수학", "빗변", "math", "triangle", "equation", "function", "slope")),
    ("globe_geo", ("지구", "지리", "세계", "나라", "한국", "조선", "고려", "신라", "백제", "역사", "전쟁", "국제", "유엔", "earth", "world", "history", "korea")),
    ("house_desk", ("도서관", "학교", "교실", "건물", "도시", "집안", "house", "library", "school")),
    ("book", ("교과서", "백과사전", "사전", "논어", "명상록", "공책", "문서", "논문", "기록", "위키", "도서", "book", "wiki", "textbook", "notebook")),
    ("code_cpu", ("파이썬", "프로그램", "컴퓨터", "알고리즘", "소프트웨어", "코딩", "코드", "서버", "code", "python", "program", "algorithm")),
    ("person", ("사람", "인간", "친구", "선생님", "학생", "공자", "아우렐리우스", "아키라", "어머니", "person", "human", "student", "friend")),
    ("ball_box", ("상자", "바구니", "가방", "자동차", "기차", "수레", "물체", "도구", "ball", "box", "object", "car")),
    ("heart_mind", ("마음", "감정", "행복", "사랑", "평정", "자아", "미덕", "절제", "용기", "지혜", "heart", "mind", "virtue", "happy")),
)

# 행동 동사 -> 6프레임 모션 연출 매핑 (활용형 포함!)
_ACTION_RULES: Tuple[Tuple[str, str, Tuple[str, ...]], ...] = (
    ("transfer_move", "이동 · 전달", ("옮긴", "옮기", "옮겼", "옮겨", "이동", "건네", "건넸", "주다", "준다", "줬", "보내", "가져", "올려", "놓는", "놓았", "넣는", "넣었", "move", "give", "put", "place", "carry", "pass", "transfer")),
    ("throw_fall", "포물선 · 낙하", ("던진", "던지", "던졌", "던져", "떨어", "낙하", "자유낙하", "튀기", "반사", "굴러", "throw", "drop", "fall", "bounce", "launch")),
    ("transform_create", "합성 · 변환", ("만든다", "만들", "만들었", "합성", "변환", "변하", "생산", "생성", "바꾸", "유발", "원인", "make", "create", "convert", "synthesize", "produce")),
    ("shield_block", "검역 · 차단", ("차단", "격리", "방어", "거부", "금지", "위반", "오염", "거짓", "block", "quarantine", "reject", "forbid")),
    ("flow_wave", "파동 · 공명", ("흐르", "흐른", "전파", "진동", "파동", "퍼지", "공명", "울리", "회전", "표현", "flow", "ripple", "vibrate", "resonate", "spin")),
    ("study_read", "탐구 · 독서", ("읽", "공부", "학습", "배우", "찾아", "검색", "생각", "풀어", "계산", "증명", "비교", "read", "study", "learn", "think", "solve")),
)

_SELF_TOKENS = {"나", "다미", "dami", "me", "self", "인공지능", "ai"}


def _classify_icon(label: str) -> str:
    low = str(label or "").strip().lower()
    if not low:
        return "crystal"
    for icon_id, kws in _SEMANTIC_ICON_RULES:
        if any(kw in low for kw in kws):
            return icon_id
    return "crystal"


def _detect_action(text: str, pose: str = "") -> Tuple[str, str]:
    low = str(text or "").lower()
    for act_id, act_ko, kws in _ACTION_RULES:
        if any(kw in low for kw in kws):
            return act_id, act_ko
    if "reading" in pose:
        return "study_read", "독서 · 탐구"
    if "thinking" in pose:
        return "flow_wave", "파동 · 사고"
    return "flow_wave", "공명 · 탐색"


def _extract_scene_objects(
    space: CoordinateSpace,
    source_text: str = "",
    max_objects: int = 3,
) -> List[Dict[str, Any]]:
    """입력 텍스트와 `CoordinateSpace` 입자에서 화면에 그려질 핵심 사물/개념 최대 3개를 선별한다."""
    found: List[Dict[str, Any]] = []
    used_labels: set[str] = set()
    used_icons: set[str] = set()

    # 1) 원문 텍스트에서 구체적 사물 키워드를 긴 복합어 우선 + 스팬 소비 방식으로 탐지!
    #    ('책상'이 '책'으로, '식물'이 '물'로, '방정식'이 '방'으로 중복 매칭되는 현상 원천 차단!)
    txt = str(source_text or "")
    txt_low = txt.lower()
    flat_kws: List[Tuple[int, str, str]] = []
    for icon_id, kws in _SEMANTIC_ICON_RULES:
        for kw in kws:
            flat_kws.append((len(kw), kw, icon_id))
    flat_kws.sort(key=lambda x: x[0], reverse=True)

    claimed: List[Tuple[int, int]] = []
    mention_hits: List[Tuple[int, str, str]] = []
    for _, kw, icon_id in flat_kws:
        start = 0
        while True:
            pos = txt_low.find(kw, start)
            if pos < 0:
                break
            end = pos + len(kw)
            if not any(not (end <= cs or pos >= ce) for cs, ce in claimed):
                claimed.append((pos, end))
                mention_hits.append((pos, kw, icon_id))
                break
            start = pos + 1
    mention_hits.sort(key=lambda x: x[0])

    for _, kw, icon_id in mention_hits:
        if icon_id in used_icons:
            continue
        used_icons.add(icon_id)
        used_labels.add(kw)
        found.append({"label": kw[:8], "icon": icon_id, "negative": False})
        if len(found) >= max_objects:
            break

    # 2) 부족하면 CoordinateSpace 입자 토큰에서 보충 (`나`/`다미` 자기 앵커는 좌측 아바타가 담당하므로 중복 제외!)
    if len(found) < max_objects:
        for p in space.particles.values():
            tok = str(p.token or "").strip()
            if not tok or tok.lower() in _SELF_TOKENS or tok.lower() in used_labels:
                continue
            if re.fullmatch(r"P\d+", tok):
                continue
            icon_id = _classify_icon(tok)
            if icon_id != "crystal" and icon_id in used_icons and len(found) >= 1:
                continue
            used_labels.add(tok.lower())
            used_icons.add(icon_id)
            found.append(
                {
                    "label": tok[:8],
                    "icon": icon_id,
                    "negative": bool(p.charge < 0 or int(p.metadata.get("group", 2)) == 5),
                }
            )
            if len(found) >= max_objects:
                break

    # 3) 그래도 비어 있으면 파동 개념 기본 결정체 1개 배치
    if not found:
        found.append({"label": "파동개념", "icon": "wave_sound", "negative": False})
    return found


def _blit_sprite(
    canvas: List[List[str]],
    sprite: Sequence[str],
    top_x: int,
    top_y: int,
    opaque_bg: bool = False,
) -> None:
    """스프라이트 문자열 배열을 캔버스에 겹쳐 그린다 (`' '`는 기본 투명)."""
    h = len(canvas)
    w = len(canvas[0]) if h else 0
    for dy, row in enumerate(sprite):
        yy = top_y + dy
        if not (0 <= yy < h):
            continue
        for dx, ch in enumerate(row):
            xx = top_x + dx
            if 0 <= xx < w and (opaque_bg or ch != " "):
                canvas[yy][xx] = ch


def _char_visual_width(ch: str) -> int:
    """모노스페이스 폰트에서 한글·CJK 전각 문자는 2칸, 영문·기호는 1칸으로 계산한다."""
    if not ch:
        return 0
    code = ord(ch)
    if (
        0x1100 <= code <= 0x11FF
        or 0x3000 <= code <= 0x9FFF
        or 0xAC00 <= code <= 0xD7AF
        or 0xF900 <= code <= 0xFAFF
        or 0xFF00 <= code <= 0xFF60
    ):
        return 2
    return 1


def _text_visual_width(text: str) -> int:
    return sum(_char_visual_width(c) for c in text)


def _put_aligned_text(canvas: List[List[str]], x0: int, y: int, text: str) -> None:
    """전각 한글이 포함돼도 같은 행 우측 아스키 아트 열 정렬이 전혀 밀리지 않게 기록한다."""
    h = len(canvas)
    w = len(canvas[0]) if h else 0
    if not (0 <= y < h) or not text:
        return
    col = x0
    for ch in text:
        cw = _char_visual_width(ch)
        if col < 0 or col + cw > w:
            break
        canvas[y][col] = ch
        if cw == 2 and col + 1 < w:
            canvas[y][col + 1] = ""  # 전각 2칸 중 두 번째 셀 비움 -> 전체 시각 폭 완벽 보존!
        col += cw


def _draw_label_centered(canvas: List[List[str]], cx: int, y: int, text: str) -> None:
    """라벨을 지정 위치 중앙에 깔끔하게 표기한다 (한글 전각 폭 보정!)."""
    h = len(canvas)
    w = len(canvas[0]) if h else 0
    if not (0 <= y < h) or not text:
        return
    tag = f"[{text}]"
    vw = _text_visual_width(tag)
    x0 = max(1, min(w - vw - 1, cx - vw // 2))
    _put_aligned_text(canvas, x0, y, tag)


def _draw_iso_floor(canvas: List[List[str]]) -> None:
    """은은한 3D 등각 격자 바닥면과 X·Y·Z 기준 축을 그린다."""
    h = len(canvas)
    w = len(canvas[0]) if h else 0
    # 상단 미세 별빛/깊이 테두리
    for x in range(2, w - 2, 4):
        canvas[1][x] = "·"
    # 바닥 등각 평면 (하단 9행)
    floor_top = h - 10
    floor_bot = h - 3
    for row_idx, y in enumerate(range(floor_top, floor_bot + 1)):
        frac = row_idx / max(1, (floor_bot - floor_top))
        inset = int(round((1.0 - frac) * 14))
        x_l = max(2, inset)
        x_r = min(w - 3, w - 1 - inset)
        if row_idx in (0, floor_bot - floor_top):
            for x in range(x_l, x_r + 1, 2):
                canvas[y][x] = "-" if row_idx == floor_bot - floor_top else "."
        else:
            canvas[y][x_l] = "/"
            canvas[y][x_r] = "\\"
            if row_idx % 2 == 0:
                for x in range(x_l + 4, x_r - 2, 6):
                    canvas[y][x] = "·"

    # 좌측 Y축 / 하단 X축 / 깊이 Z축 표시
    for y in range(4, floor_top):
        if y % 2 == 0:
            canvas[y][3] = ":"
    if 3 < h:
        canvas[3][3] = "Y"
    if floor_bot < h and w > 6:
        canvas[floor_bot][w - 4] = "X"
    if floor_top < h:
        canvas[floor_top][16] = "Z"


def _draw_arc_trail(
    canvas: List[List[str]],
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    arc_h: float,
    progress: float,
    ch: str = "·",
) -> Tuple[int, int]:
    """포물선 궤적 점선을 그리고 현재 `progress(0..1)` 위치의 좌표를 반환한다."""
    h = len(canvas)
    w = len(canvas[0]) if h else 0
    steps = 18
    for i in range(1, steps):
        t = i / steps
        if t > progress + 0.05:
            break
        px = int(round(x0 + (x1 - x0) * t))
        py = int(round(y0 + (y1 - y0) * t - arc_h * 4.0 * t * (1.0 - t)))
        if 0 <= py < h and 0 <= px < w and canvas[py][px] in (" ", ".", "·"):
            canvas[py][px] = ch if i % 2 == 0 else "·"
    cur_x = int(round(x0 + (x1 - x0) * progress))
    cur_y = int(round(y0 + (y1 - y0) * progress - arc_h * 4.0 * progress * (1.0 - progress)))
    return cur_x, cur_y


def render_semantic_ascii_diorama(
    space: CoordinateSpace,
    source_text: str = "",
    axis: str = "human",
    pose: str = "human_idle",
    width: int = 100,
    height: int = 38,
    n_frames: int = 6,
) -> Dict[str, Any]:
    """입력 텍스트·`CoordinateSpace`·현재 기준점 축(`human`/`ai_book`)을 바탕으로
    **6프레임 고해상도 의미 아스키 3D 디오라마**를 생성한다.
    """
    objects = _extract_scene_objects(space, source_text=source_text, max_objects=3)
    action_id, action_ko = _detect_action(source_text, pose=pose)

    # 인간 축 다미 제스처 선택
    if action_id in ("transfer_move", "throw_fall", "transform_create"):
        dami_gesture = "acting"
    elif action_id == "study_read" or "reading" in pose:
        dami_gesture = "reading"
    elif "thinking" in pose or "eureka" in pose:
        dami_gesture = "thinking"
    else:
        dami_gesture = "idle"

    frames: List[str] = []
    axis_ko = "AI 책 축" if axis == "ai_book" else "인간 축"

    for f_idx in range(max(1, int(n_frames))):
        canvas = [[" " for _ in range(width)] for _ in range(height)]
        _draw_iso_floor(canvas)

        prog = f_idx / max(1, n_frames - 1)
        bob = 0 if (f_idx % 2 == 0) else -1

        # 1) 좌측 기준점 '나(다미)' 고해상도 스프라이트 배치!
        if axis == "ai_book":
            dami_spr = _DAMI_BOOK_SPRITES[f_idx % len(_DAMI_BOOK_SPRITES)]
            dami_x, dami_y = 6, 15 + bob
            dami_tag = "나 · 기록의 책"
        else:
            spr_pair = _DAMI_HUMAN_SPRITES.get(dami_gesture, _DAMI_HUMAN_SPRITES["idle"])
            dami_spr = spr_pair[f_idx % len(spr_pair)]
            dami_x, dami_y = 7, 13
            dami_tag = "나 · 다미"

        _blit_sprite(canvas, dami_spr, dami_x, dami_y)
        _draw_label_centered(canvas, dami_x + len(dami_spr[0]) // 2, dami_y + len(dami_spr) + 1, dami_tag)

        # 2) 언급된 사물/개념 스프라이트 + 행동별 3D 모션 연출!
        obj0 = objects[0]
        spr0 = _OBJECT_SPRITES.get(obj0["icon"], _OBJECT_SPRITES["crystal"])
        obj1 = objects[1] if len(objects) >= 2 else None
        spr1 = _OBJECT_SPRITES.get(obj1["icon"], _OBJECT_SPRITES["crystal"]) if obj1 else None
        obj2 = objects[2] if len(objects) >= 3 else None
        spr2 = _OBJECT_SPRITES.get(obj2["icon"], _OBJECT_SPRITES["crystal"]) if obj2 else None

        if action_id == "transfer_move":
            # 사물 1이 다미 손 앞(x=34)에서 목적지(사물 2 또는 우측 x=74)로 포물선 궤적을 그리며 실제 이동!
            start_x, start_y = 33, 18
            end_x, end_y = (73, 12) if obj1 else (70, 17)
            if obj1 and spr1 is not None:
                # 목적지 사물(예: 책상, 사람, 상자) 고정 배치
                _blit_sprite(canvas, spr1, 72, 18)
                _draw_label_centered(canvas, 72 + len(spr1[0]) // 2, 18 + len(spr1) + 1, obj1["label"])
            cx, cy = _draw_arc_trail(canvas, start_x + 6, start_y + 3, end_x + 6, end_y + 3, arc_h=7.5, progress=prog, ch=">")
            _blit_sprite(canvas, spr0, max(28, min(width - len(spr0[0]) - 2, cx - len(spr0[0]) // 2)), max(3, cy - len(spr0) // 2))
            _draw_label_centered(canvas, cx, max(2, cy - len(spr0) // 2 - 1), f"{obj0['label']} >")
            if obj2 and spr2 is not None:
                _blit_sprite(canvas, spr2, 52, 4 + bob)
                _draw_label_centered(canvas, 52 + len(spr2[0]) // 2, 4 + len(spr2) + 1, obj2["label"])

        elif action_id == "throw_fall":
            # 포물선 낙하/바운스 궤적
            start_x, start_y = 33, 10
            end_x, end_y = 75, 22
            cx, cy = _draw_arc_trail(canvas, start_x + 5, start_y + 3, end_x + 5, end_y + 3, arc_h=9.0, progress=prog, ch="o")
            _blit_sprite(canvas, spr0, max(28, min(width - len(spr0[0]) - 2, cx - len(spr0[0]) // 2)), max(2, cy - len(spr0) // 2))
            _draw_label_centered(canvas, cx, max(1, cy - len(spr0) // 2 - 1), obj0["label"])
            if obj1 and spr1 is not None:
                _blit_sprite(canvas, spr1, 74, 18)
                _draw_label_centered(canvas, 74 + len(spr1[0]) // 2, 18 + len(spr1) + 1, obj1["label"])

        elif action_id == "transform_create":
            # 입력 사물 1 -> 파동 변환 빔(~ * ~ >) -> 출력 사물(마지막 언급 사물) 생성!
            out_obj = obj2 if obj2 is not None else obj1
            out_spr = spr2 if spr2 is not None else spr1
            top_obj = obj1 if obj2 is not None else None
            top_spr = spr1 if obj2 is not None else None

            _blit_sprite(canvas, spr0, 35, 14 + bob)
            _draw_label_centered(canvas, 35 + len(spr0[0]) // 2, 14 + len(spr0) + 1, obj0["label"])
            beam_y = 18
            spark_x = 53 + int(round(prog * 14))
            for bx in range(52, 69):
                canvas[beam_y][bx] = "*" if abs(bx - spark_x) <= 1 else ("~" if (bx + f_idx) % 2 == 0 else "-")
            canvas[beam_y][69] = ">"
            if out_obj and out_spr is not None:
                _blit_sprite(canvas, out_spr, 73, 14 - bob)
                _draw_label_centered(canvas, 73 + len(out_spr[0]) // 2, 14 + len(out_spr) + 1, out_obj["label"])
            else:
                _blit_sprite(canvas, _OBJECT_SPRITES["crystal"], 74, 14 - bob)
                _draw_label_centered(canvas, 81, 22, "생성결과")
            if top_obj and top_spr is not None:
                _blit_sprite(canvas, top_spr, 54, 3 + bob)
                _draw_label_centered(canvas, 54 + len(top_spr[0]) // 2, 3 + len(top_spr) + 1, top_obj["label"])

        elif action_id == "shield_block":
            # 자아 검역소 육각 방어막 + 오염 대상 격리!
            shield_x = 48
            for sy in range(8, 28):
                ch = "#" if (sy + f_idx) % 2 == 0 else "|"
                canvas[sy][shield_x] = ch
                canvas[sy][shield_x + 2] = ch
            _draw_label_centered(canvas, shield_x + 1, 7, "자아 방어막")
            shake = 2 if (f_idx % 2 == 0) else 0
            _blit_sprite(canvas, spr0, 66 + shake, 14)
            _draw_label_centered(canvas, 66 + shake + len(spr0[0]) // 2, 14 + len(spr0) + 1, f"! {obj0['label']}")

        else:
            # 공명·독서·탐구: 다미에서 사물들로 흐르는 복소 파동 링 + 3D 입체 배치
            wave_y = 19
            for wx in range(30, 46):
                dy = int(round(math.sin((wx - 30) * 0.55 - f_idx * 1.1) * 1.4))
                wy = max(4, min(height - 5, wave_y + dy))
                canvas[wy][wx] = "~" if (wx + f_idx) % 3 != 0 else "·"
            _blit_sprite(canvas, spr0, 48, 13 + bob)
            _draw_label_centered(canvas, 48 + len(spr0[0]) // 2, 13 + len(spr0) + 1, obj0["label"])
            if obj1 and spr1 is not None:
                _blit_sprite(canvas, spr1, 74, 15 - bob)
                _draw_label_centered(canvas, 74 + len(spr1[0]) // 2, 15 + len(spr1) + 1, obj1["label"])
                for bx in range(65, 73):
                    canvas[18][bx] = "·" if (bx + f_idx) % 2 == 0 else "-"
            if obj2 and spr2 is not None:
                _blit_sprite(canvas, spr2, 62, 3 + bob)
                _draw_label_centered(canvas, 62 + len(spr2[0]) // 2, 3 + len(spr2) + 1, obj2["label"])

        # 3) 하단 장면 상태 캡션 바 (한글 전각 폭 정렬!)
        obj_chain = " · ".join(o["label"] for o in objects)
        footer = f"[{axis_ko} | 동작: {action_ko}] 나(다미) -> {obj_chain} (F{f_idx + 1}/{n_frames})"
        while _text_visual_width(footer) > width - 2 and len(footer) > 10:
            footer = footer[:-2] + "…"
        fvw = _text_visual_width(footer)
        fx0 = max(1, (width - fvw) // 2)
        _put_aligned_text(canvas, fx0, height - 1, footer)

        frames.append("\n".join("".join(r) for r in canvas))

    return {
        "frames": frames,
        "action_id": action_id,
        "action_ko": action_ko,
        "axis": axis,
        "dami_gesture": dami_gesture,
        "objects": objects,
        "width": width,
        "height": height,
    }
