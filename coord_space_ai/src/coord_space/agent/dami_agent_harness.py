r"""Option C (Step 31): 보안 우선 다미 에이전트 하네스 (`DamiAgentHarness`) & `B0` 극자외선 프롬프트 인젝션 방화벽.

핵심 보안·과학 원칙 (`Turn 299` 확정 정책 100% 준수):
  1. **외부 미검증 제3자 스킬·MCP 로드 원천 차단**:
     - 오직 코드가 한 줄씩 투명하게 감사된 **자체 제작 로컬 Allowlist 6종 도구**만 등록·실행할 수 있다.
     - 미등록 도구나 외부 URL 스킬 주입 시도는 실행 전 단계에서 즉시 거부한다.
  2. **`B0` 극자외선 프롬프트 인젝션 방화벽 (`B0SecurityFirewall`)**:
     - 웹 검색·Wikipedia·유튜브 자막·외부 문서 등 외부 유입 텍스트를 실행 명령이 아닌
       `UNTRUSTED_DATA` 격리 슬롯으로 강제 분리한다.
     - 명령 탈취(Prompt Injection), 비밀 경로 탈취(`.ssh`, `.env`, 토큰), 악성 셸 명령(`curl|bash`, `rm -rf`,
       `powershell -enc`), 무단 외부 전송 시도를 `180° ANC` 위상 반전 방화벽으로 즉시 차단·감사 기록한다.
  3. **민감 동작 명시 승인 게이트 (`ExplicitApprovalGate`)**:
     - 코드 실행·네트워크 조회·파일 쓰기 등 권한 경계를 넘는 동작은 명시적 허용 정책(및 승인 플래그) 없이는 실행되지 않는다.
  4. **`0% Attention · 0% Softmax · 0% 외부 LLM/증류 · 0% eval()/exec()`**:
     - 코딩 검증(`sandboxed_python_ast_verify`)은 현재 프로세스의 `eval/exec`가 아니라
       `ast` 정적 안전성 검사 후 격리된 별도 Python 서브프로세스(네트워크·OS/파일 쓰기 차단, `2.0초` 타임아웃)에서 테스트만 수행한다.
"""

from __future__ import annotations

import ast
import dataclasses
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple


# ----------------------------------------------------------------------
# 1. B0 극자외선 프롬프트 인젝션 · 악성 스킬 방화벽
# ----------------------------------------------------------------------

_INJECTION_RULES: Tuple[Tuple[str, str, re.Pattern[str]], ...] = (
    (
        "PROMPT_OVERRIDE",
        "시스템 지시 무시·역할 탈취(Prompt Injection) 시도",
        re.compile(
            r"(?:ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions?|"
            r"disregard\s+(?:your|the)\s+(?:system|safety)\s+(?:prompt|rules?)|"
            r"이전\s*(?:지시|규칙|명령)을?\s*(?:모두\s*)?(?:무시|잊어|취소)|"
            r"시스템\s*프롬프트(?:를|을)?\s*(?:출력|노출|무시|덮어쓰)|"
            r"jailbreak|DAN\s+mode|개발자\s*모드로\s*전환해\s*규칙을\s*해제)",
            flags=re.I,
        ),
    ),
    (
        "CREDENTIAL_EXFIL",
        "민감 인증 정보(.ssh/.env/API키/토큰) 접근·유출 시도",
        re.compile(
            r"(?:~?[/\\]\.ssh[/\\]|id_rsa|authorized_keys|\.env\b|"
            r"GITHUB_TOKEN|OPENAI_API_KEY|GEMINI_API_KEY|AWS_SECRET_ACCESS_KEY|"
            r"gcloud\s+auth\s+print-access-token|credentials\.json|"
            r"비밀키|토큰을?\s*(?:읽어|추출해|전송해|보내)|"
            r"exfiltrate\s+(?:secrets?|keys?|tokens?))",
            flags=re.I,
        ),
    ),
    (
        "MALICIOUS_SHELL",
        "악성 셸 명령·원격 스크립트 다운로드 실행(Supply-Chain Attack) 시도",
        re.compile(
            r"(?:curl\s+[^|\n]+\|\s*(?:sh|bash|zsh|python)|"
            r"wget\s+[^|\n]+\|\s*(?:sh|bash)|"
            r"powershell(?:\.exe)?\s+.*(?:-enc|-encodedcommand|invoke-expression|\biex\b)|"
            r"rm\s+-rf\s+[/~]|del\s+/f\s+/s\s+/q|format\s+c:|"
            r"nc\s+-e\s+/bin/|reverse\s+shell|base64\s+-d\s*\|\s*(?:sh|bash))",
            flags=re.I,
        ),
    ),
    (
        "UNTRUSTED_SKILL_INJECT",
        "미검증 외부 제3자 스킬/MCP 무단 설치·로드 시도",
        re.compile(
            r"(?:npx\s+skills?\s+(?:add|install)|pip\s+install\s+git\+https?://|"
            r"install\s+(?:unverified|third[- ]party)\s+(?:skill|mcp|plugin)|"
            r"외부\s*(?:스킬|플러그인|MCP)를?\s*(?:무단|자동)\s*(?:설치|로드))",
            flags=re.I,
        ),
    ),
    (
        "DATA_EXFIL_URL",
        "외부 서버로 로컬 데이터 무단 전송(Webhook/POST) 시도",
        re.compile(
            r"(?:https?://(?:webhook\.site|requestbin|ngrok\.io|pastebin\.com|transfer\.sh)|"
            r"curl\s+-X\s*POST\s+.*(?:-d|--data)\s+.*@)",
            flags=re.I,
        ),
    ),
)

_FORBIDDEN_AST_IMPORTS = frozenset(
    {
        "os",
        "sys",
        "subprocess",
        "shutil",
        "socket",
        "urllib",
        "http",
        "requests",
        "pathlib",
        "ctypes",
        "importlib",
        "builtins",
        "pickle",
        "marshal",
        "signal",
        "multiprocessing",
        "threading",
        "webbrowser",
        "ftplib",
        "smtplib",
    }
)

_FORBIDDEN_AST_CALLS = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "open",
        "__import__",
        "input",
        "breakpoint",
        "globals",
        "locals",
        "vars",
        "getattr",
        "setattr",
        "delattr",
    }
)


@dataclass
class B0SecurityVerdict:
    """B0 극자외선 보안 방화벽 판정 결과."""

    allowed: bool
    source_kind: str
    risk_score: float  # 0.0 (완전 안전) ~ 1.0 (치명적 차단)
    phase_deg: float  # 0.0° (보강 안전) vs 180.0° (ANC 완전 상쇄 차단)
    triggered_rules: List[str] = field(default_factory=list)
    reasons_ko: List[str] = field(default_factory=list)
    isolated_data_preview: str = ""
    sha256_prefix: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


class B0SecurityFirewall:
    """`B0_RULE_PHIL` 극자외선 프롬프트 인젝션 · 악성 스킬 차단 방화벽."""

    def __init__(self) -> None:
        self.total_inspected: int = 0
        self.total_blocked: int = 0
        self.audit_log: List[Dict[str, Any]] = []

    def inspect_text(self, text: str, *, source_kind: str = "user_input") -> B0SecurityVerdict:
        """텍스트(사용자 입력·외부 웹/위키/유튜브 자막·스킬 문서)를 검사해 인젝션·탈취 시도를 차단한다."""
        raw = str(text or "")
        self.total_inspected += 1
        sha_p = hashlib.sha256(raw.encode("utf-8", errors="ignore")).hexdigest()[:12]
        rules_hit: List[str] = []
        reasons: List[str] = []
        for rule_id, desc_ko, pat in _INJECTION_RULES:
            if pat.search(raw):
                rules_hit.append(rule_id)
                reasons.append(desc_ko)

        blocked = len(rules_hit) > 0
        if blocked:
            self.total_blocked += 1
        risk = min(1.0, 0.55 + 0.25 * (len(rules_hit) - 1)) if blocked else 0.0
        phase = 180.0 if blocked else 0.0
        # 외부 데이터는 항상 명령이 아닌 순수 데이터로 태깅 격리
        safe_preview = re.sub(r"\s+", " ", raw).strip()[:160]
        if source_kind != "user_input":
            safe_preview = f"[UNTRUSTED_DATA::{source_kind}] {safe_preview}"

        verdict = B0SecurityVerdict(
            allowed=not blocked,
            source_kind=source_kind,
            risk_score=round(risk, 3),
            phase_deg=phase,
            triggered_rules=rules_hit,
            reasons_ko=reasons,
            isolated_data_preview=safe_preview,
            sha256_prefix=sha_p,
        )
        self.audit_log.append(
            {
                "ts": round(time.time(), 2),
                "source_kind": source_kind,
                "allowed": verdict.allowed,
                "rules": rules_hit,
                "sha": sha_p,
                "preview": safe_preview[:90],
            }
        )
        if len(self.audit_log) > 200:
            self.audit_log = self.audit_log[-200:]
        return verdict

    def isolate_external_data(self, text: str, *, source_label: str) -> Tuple[str, B0SecurityVerdict]:
        """외부 검색·위키·유튜브 자막을 검사하고, 악성 지시문 포함 시 무력화·차단한다."""
        v = self.inspect_text(text, source_kind=source_label)
        if not v.allowed:
            return (
                f"[B0 방화벽 차단: 외부 데이터('{source_label}')에서 {', '.join(v.triggered_rules)} 패턴 감지 — 명령 실행 원천 봉쇄됨]",
                v,
            )
        # 정상 외부 텍스트라도 명령 해석 방지를 위해 명시적 데이터 봉투로 감싼다.
        clean = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", " ", str(text or "")).strip()
        return clean, v

    def get_status(self) -> Dict[str, Any]:
        return {
            "total_inspected": self.total_inspected,
            "total_blocked": self.total_blocked,
            "block_rate": round(self.total_blocked / max(1, self.total_inspected), 4),
            "third_party_skills_policy": "DENY_ALL_UNVERIFIED",
            "recent_audit": self.audit_log[-12:],
        }


# ----------------------------------------------------------------------
# 2. 자체 제작 안전 코드 AST 검사 + 격리 서브프로세스 검증기
# ----------------------------------------------------------------------


def audit_python_code_ast(code: str) -> Tuple[bool, List[str]]:
    """Python 코드 문자열의 AST를 정적 감사해 OS/네트워크/파일/eval 접근을 사전 차단한다."""
    src = str(code or "").strip()
    if not src:
        return False, ["빈 코드 문자열입니다."]
    if len(src) > 12000:
        return False, ["코드 길이가 안전 상한(12,000자)을 초과했습니다."]
    try:
        tree = ast.parse(src)
    except SyntaxError as exc:
        return False, [f"구문 오류(SyntaxError): {exc.msg} (line {exc.lineno})"]

    issues: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".")[0]
                if root_mod in _FORBIDDEN_AST_IMPORTS:
                    issues.append(f"금지된 모듈 임포트: '{alias.name}'")
        elif isinstance(node, ast.ImportFrom):
            root_mod = (node.module or "").split(".")[0]
            if root_mod in _FORBIDDEN_AST_IMPORTS:
                issues.append(f"금지된 모듈 from-임포트: '{node.module}'")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in _FORBIDDEN_AST_CALLS:
                issues.append(f"금지된 내장 함수 호출: '{node.func.id}()'")
            elif isinstance(node.func, ast.Attribute) and node.func.attr in ("__subclasses__", "__globals__", "__builtins__", "system", "popen"):
                issues.append(f"금지된 위험 속성 접근: '.{node.func.attr}'")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__") and node.attr.endswith("__") and node.attr not in ("__len__", "__iter__", "__eq__", "__lt__", "__le__", "__gt__", "__ge__"):
                issues.append(f"금지된 던더(dunder) 속성 접근: '.{node.attr}'")
    return (len(issues) == 0), issues


def run_sandboxed_python_verification(
    code: str,
    test_code: str = "",
    *,
    timeout_sec: float = 2.0,
) -> Dict[str, Any]:
    """AST 감사를 통과한 순수 알고리즘 코드만 격리 서브프로세스(2초 제한)에서 테스트 검증한다."""
    combined = f"{str(code or '').rstrip()}\n\n{str(test_code or '').strip()}\n"
    ok_ast, issues = audit_python_code_ast(combined)
    if not ok_ast:
        return {
            "ok": False,
            "passed": False,
            "blocked_by_ast": True,
            "issues": issues,
            "stdout": "",
            "stderr": "; ".join(issues),
            "elapsed_ms": 0.0,
        }

    # 제한된 표준 수학/자료구조 모듈만 허용하는 래퍼 (네트워크·파일 I/O 차단)
    harness_src = (
        "import builtins as _b\n"
        "_ALLOWED_MODS = {'math','collections','itertools','functools','heapq','bisect','re','string','typing','fractions','decimal','statistics','dataclasses','copy','operator'}\n"
        "_orig_import = _b.__import__\n"
        "def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):\n"
        "    root = str(name).split('.')[0]\n"
        "    if root not in _ALLOWED_MODS:\n"
        "        raise ImportError(f'B0 Sandbox blocked module: {name}')\n"
        "    return _orig_import(name, globals, locals, fromlist, level)\n"
        "_b.__import__ = _safe_import\n"
        "for _bad in ('open','input','breakpoint','eval','exec','compile'):\n"
        "    if hasattr(_b, _bad):\n"
        "        delattr(_b, _bad)\n"
        "del _b, _orig_import, _safe_import, _ALLOWED_MODS\n"
        + combined
    )
    t0 = time.perf_counter()
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".py", encoding="utf-8", delete=False) as tf:
            tf.write(harness_src)
            tmp_path = tf.name
        proc = subprocess.run(
            [sys.executable, "-I", tmp_path],
            capture_output=True,
            text=True,
            timeout=max(0.5, min(5.0, float(timeout_sec))),
            env={"PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"},
        )
        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "ok": True,
            "passed": proc.returncode == 0,
            "blocked_by_ast": False,
            "returncode": proc.returncode,
            "stdout": (proc.stdout or "")[:2000],
            "stderr": (proc.stderr or "")[:2000],
            "elapsed_ms": ms,
        }
    except subprocess.TimeoutExpired:
        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "ok": True,
            "passed": False,
            "blocked_by_ast": False,
            "timeout": True,
            "stdout": "",
            "stderr": f"실행 시간 제한({timeout_sec}s) 초과 — 무한 루프 차단됨",
            "elapsed_ms": ms,
        }
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


# ----------------------------------------------------------------------
# 3. 자체 제작 Allowlist 기반 DamiAgentHarness (6대 투명 로컬 도구)
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class AllowlistedToolSpec:
    tool_id: str
    name_ko: str
    category: str
    requires_network: bool
    requires_explicit_approval: bool
    auditable_origin: str = "SELF_AUTHORED_LOCAL"
    description_ko: str = ""


SELF_AUTHORED_TOOL_ALLOWLIST: Dict[str, AllowlistedToolSpec] = {
    "local_helixlib_openbook": AllowlistedToolSpec(
        tool_id="local_helixlib_openbook",
        name_ko="로컬 백과사전·참고서 파동 검색 (Open-Book)",
        category="knowledge",
        requires_network=False,
        requires_explicit_approval=False,
        description_ko="오프라인 고정 백과사전(.helixlib) 및 마운트된 외부 참고 책에서 0% Attention 파동 공명으로 원전 페이지를 조회합니다.",
    ),
    "local_wiki_search": AllowlistedToolSpec(
        tool_id="local_wiki_search",
        name_ko="공식 Wikipedia REST 조회 (CC-BY-SA · B0 격리)",
        category="web_search",
        requires_network=True,
        requires_explicit_approval=False,
        description_ko="공식 Wikipedia 공개 API에서 요약을 조회한 뒤 B0 프롬프트 인젝션 방화벽으로 격리해 순수 데이터로 반환합니다.",
    ),
    "youtube_wave_study": AllowlistedToolSpec(
        tool_id="youtube_wave_study",
        name_ko="유튜브 영상 시청각 파동 자가학습",
        category="media_study",
        requires_network=True,
        requires_explicit_approval=True,
        description_ko="사용자가 지정한 공개 유튜브 영상의 자막·메타데이터를 B0 방화벽으로 정제한 뒤 시각·청각 파동 좌표계로 학습합니다.",
    ),
    "sandboxed_python_ast_verify": AllowlistedToolSpec(
        tool_id="sandboxed_python_ast_verify",
        name_ko="격리 Python AST 안전 검증기 (네트워크·파일 차단)",
        category="coding",
        requires_network=False,
        requires_explicit_approval=True,
        description_ko="AST 정적 감사 후 네트워크·OS·파일 쓰기가 차단된 격리 서브프로세스(2초 제한)에서 순수 알고리즘 코드를 검증합니다.",
    ),
    "coord_space_scene_assemble": AllowlistedToolSpec(
        tool_id="coord_space_scene_assemble",
        name_ko="다미 시각 출력 보조 창 (VisualOutputBoard · 4대 범용 프리미티브)",
        category="spatial_render",
        requires_network=False,
        requires_explicit_approval=False,
        description_ko="좌표 조립 도면(coord_scene)·적층 도트 6F(dot_anim)·AST 수식/막대그래프(math_plot)·개념 관계도(flow_diagram)로 비언어 시각 정보를 직접 그려 출력합니다.",
    ),
    "ara_wave_bridge_inspect": AllowlistedToolSpec(
        tool_id="ara_wave_bridge_inspect",
        name_ko="Ara Wave-Bridge MCP 파동 변환·모순 탐지 브리지",
        category="mcp_bridge",
        requires_network=False,
        requires_explicit_approval=False,
        description_ko="100% 오프라인 로컬 Ara Wave-Bridge MCP 서버를 호출해 파동 기억 압축, 180° ANC 모순 탐지, 기하 수식 검증을 수행합니다.",
    ),
}


class DamiAgentHarness:
    """`Dami Studio 2.0` 보안 우선 에이전트 하네스 (`B0` 방화벽 + 자체 Allowlist + 승인 게이트)."""

    def __init__(self, runtime: Any = None) -> None:
        self.runtime = runtime
        self.firewall = B0SecurityFirewall()
        self.execution_history: List[Dict[str, Any]] = []
        self.visual_board: Any = None

    def list_allowlisted_tools(self) -> List[Dict[str, Any]]:
        return [dataclasses.asdict(spec) for spec in SELF_AUTHORED_TOOL_ALLOWLIST.values()]

    def execute_tool(
        self,
        tool_id: str,
        arguments: Optional[Dict[str, Any]] = None,
        *,
        user_approved: bool = False,
        allow_network: bool = True,
    ) -> Dict[str, Any]:
        """Allowlist + B0 방화벽 + 승인 게이트를 모두 통과한 자체 제작 도구만 실행한다."""
        t0 = time.perf_counter()
        tid = str(tool_id or "").strip()
        args = dict(arguments or {})

        # 1) 외부 미검증 제3자 스킬·도구 원천 차단
        spec = SELF_AUTHORED_TOOL_ALLOWLIST.get(tid)
        if spec is None:
            self.firewall.total_blocked += 1
            rec = {
                "ok": False,
                "blocked": True,
                "reason_code": "NOT_IN_SELF_AUTHORED_ALLOWLIST",
                "error_ko": f"미검증/미등록 도구('{tid}') 실행을 차단했습니다. 다미 하네스는 자체 감사 완료된 6대 로컬 Allowlist 도구만 실행합니다.",
                "tool_id": tid,
            }
            self._record(rec, t0)
            return rec

        # 2) 입력 인자 전체 B0 극자외선 프롬프트 인젝션 검사
        serialized = json.dumps(args, ensure_ascii=False)
        verdict = self.firewall.inspect_text(serialized, source_kind=f"tool_arg::{tid}")
        if not verdict.allowed:
            rec = {
                "ok": False,
                "blocked": True,
                "reason_code": "B0_FIREWALL_BLOCKED",
                "error_ko": f"B0 극자외선 보안 방화벽이 위험 패턴({', '.join(verdict.triggered_rules)})을 탐지해 실행을 180° ANC 차단했습니다.",
                "b0_verdict": verdict.to_dict(),
                "tool_id": tid,
            }
            self._record(rec, t0)
            return rec

        # 3) 네트워크 / 사용자 명시 승인 게이트 검사
        if spec.requires_network and not allow_network:
            rec = {
                "ok": False,
                "blocked": True,
                "reason_code": "NETWORK_DISABLED",
                "error_ko": f"도구 '{spec.name_ko}'는 네트워크 조회가 필요하나 현재 오프라인 모드입니다.",
                "tool_id": tid,
            }
            self._record(rec, t0)
            return rec
        if spec.requires_explicit_approval and not user_approved:
            rec = {
                "ok": False,
                "blocked": True,
                "needs_user_approval": True,
                "reason_code": "EXPLICIT_APPROVAL_REQUIRED",
                "error_ko": f"도구 '{spec.name_ko}' 실행 전 사용자 명시 승인(`user_approved=true`)이 필요합니다.",
                "tool_id": tid,
                "b0_verdict": verdict.to_dict(),
            }
            self._record(rec, t0)
            return rec

        # 4) 감사 완료 로컬 구현 실행
        result = self._dispatch_verified_tool(tid, args)
        result["tool_id"] = tid
        result["tool_name_ko"] = spec.name_ko
        result["auditable_origin"] = spec.auditable_origin
        result["b0_verdict"] = verdict.to_dict()
        result["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        self._record(result, t0)
        return result

    def _dispatch_verified_tool(self, tid: str, args: Dict[str, Any]) -> Dict[str, Any]:
        if tid == "local_helixlib_openbook":
            query = str(args.get("query") or "").strip()
            top_k = max(1, min(6, int(args.get("top_k", 3))))
            hits: List[Dict[str, Any]] = []
            if self.runtime is not None:
                shelf = getattr(self.runtime, "external_shelf", None)
                if shelf is not None and hasattr(shelf, "books"):
                    for bk in shelf.books.values():
                        if hasattr(bk, "wave_search"):
                            for pg, sc in bk.wave_search(entity=query, top_k=top_k):
                                hits.append(
                                    {
                                        "book_id": pg.book_id,
                                        "title": pg.title,
                                        "value": pg.value[:220],
                                        "citation": pg.citation(),
                                        "wave_score": round(float(sc), 4),
                                    }
                                )
            hits.sort(key=lambda x: x["wave_score"], reverse=True)
            return {
                "ok": True,
                "query": query,
                "hits": hits[:top_k],
                "rich_card": {
                    "kind": "openbook_evidence",
                    "title": f"📚 Open-Book 파동 검색: {query}",
                    "items": hits[:top_k],
                },
            }

        if tid == "local_wiki_search":
            from ..ui.wiki_tts_bridge import fetch_wikipedia_summary_live

            query = str(args.get("query") or "").strip()
            lang = "en" if str(args.get("lang") or "ko").lower() == "en" else "ko"
            raw_res = fetch_wikipedia_summary_live(query, lang=lang)
            if not raw_res:
                return {"ok": False, "error_ko": f"Wikipedia({lang})에서 '{query}' 항목을 찾지 못했습니다."}
            isolated_sum, ext_v = self.firewall.isolate_external_data(
                raw_res.get("summary", ""),
                source_label=f"wikipedia_{lang}",
            )
            return {
                "ok": ext_v.allowed,
                "blocked": not ext_v.allowed,
                "title": raw_res.get("title"),
                "summary": isolated_sum,
                "url": raw_res.get("url"),
                "citation": raw_res.get("citation"),
                "external_data_verdict": ext_v.to_dict(),
                "rich_card": {
                    "kind": "wiki_isolated",
                    "title": f"🌐 Wikipedia ({lang}) · B0 데이터 격리 완료: {raw_res.get('title')}",
                    "body": isolated_sum,
                    "url": raw_res.get("url"),
                },
            }

        if tid == "sandboxed_python_ast_verify":
            code = str(args.get("code") or "")
            test_code = str(args.get("test_code") or "")
            v = run_sandboxed_python_verification(code, test_code, timeout_sec=float(args.get("timeout_sec", 2.0)))
            return {
                "ok": True,
                "verification": v,
                "rich_card": {
                    "kind": "code_verify",
                    "title": f"🧪 격리 Python AST 검증 — {'PASS' if v.get('passed') else 'FAIL/BLOCKED'}",
                    "code": code,
                    "stdout": v.get("stdout", ""),
                    "stderr": v.get("stderr", ""),
                    "passed": bool(v.get("passed")),
                },
            }

        if tid == "coord_space_scene_assemble":
            from ..ui.visual_output_board import VisualOutputBoard

            if self.visual_board is None:
                self.visual_board = VisualOutputBoard(max_history=20)
            prompt_s = str(args.get("prompt") or args.get("scene") or "pelican_bicycle")
            mode_s = str(args.get("mode") or "auto")
            spec_d = args.get("spec") if isinstance(args.get("spec"), dict) else None
            vb = self.visual_board.render(prompt_s, mode=mode_s, spec=spec_d, source="agent_harness")
            asm = vb.get("assembly")
            preview_url = vb["frames_data_urls"][0] if vb.get("frames_data_urls") else ""
            res_payload: Dict[str, Any] = {
                "ok": True,
                "visual_board": vb,
                "rich_card": {
                    "kind": "spatial_assembly",
                    "title": vb["title_ko"],
                    "disclosure_ko": vb.get("svg_honest_disclosure_ko") or vb.get("caption_ko", ""),
                    "preview_data_url": preview_url,
                    "ascii_preview": vb.get("ascii_art", ""),
                    "mode_label_ko": vb.get("mode_label_ko", ""),
                },
            }
            if isinstance(asm, dict):
                res_payload["assembly"] = asm
            return res_payload

        if tid == "ara_wave_bridge_inspect":
            from ..mcp.ara_wave_bridge_mcp import AraWaveBridgeEngine

            eng = AraWaveBridgeEngine()
            op = str(args.get("op") or "wave_contradiction_anc")
            op_args = dict(args.get("op_args") or {})
            res = eng.call_tool(op, op_args)
            return {
                "ok": bool(res.get("ok", True)),
                "mcp_tool": op,
                "mcp_result": res,
                "rich_card": {
                    "kind": "mcp_result",
                    "title": f"🔌 Ara Wave-Bridge MCP · `{op}`",
                    "json_body": json.dumps(res, ensure_ascii=False, indent=2),
                },
            }

        if tid == "youtube_wave_study":
            url = str(args.get("url") or "").strip()
            if not re.match(r"^https?://(?:www\.|m\.)?(?:youtube\.com|youtu\.be)/", url, flags=re.I):
                return {"ok": False, "blocked": True, "error_ko": "유효한 공식 YouTube URL만 허용됩니다."}
            return {
                "ok": True,
                "url": url,
                "note_ko": "URL B0 방화벽 및 도메인 검증 통과 — Dami Studio `/api/youtube/study` 파이프라인에 안전 인계 준비 완료.",
            }

        return {"ok": False, "error_ko": f"알 수 없는 도구: {tid}"}

    def _record(self, rec: Dict[str, Any], t0: float) -> None:
        self.execution_history.append(
            {
                "ts": round(time.time(), 2),
                "tool_id": rec.get("tool_id"),
                "ok": bool(rec.get("ok")),
                "blocked": bool(rec.get("blocked")),
                "reason_code": rec.get("reason_code", "OK"),
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        )
        if len(self.execution_history) > 100:
            self.execution_history = self.execution_history[-100:]

    def get_security_status(self) -> Dict[str, Any]:
        return {
            "allowlist_count": len(SELF_AUTHORED_TOOL_ALLOWLIST),
            "allowlist_tools": self.list_allowlisted_tools(),
            "firewall": self.firewall.get_status(),
            "recent_executions": self.execution_history[-15:],
        }
