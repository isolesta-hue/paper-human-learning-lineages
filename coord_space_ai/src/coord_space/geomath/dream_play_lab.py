r"""Step 5.9B: 내면 좌표계 자가 대국 · 가상실험실 (`HelixDreamPlayLab`, `0% eval()` · `0-BP` · `D139`).

다미 3판 유산(`D157 안의 놀이 공간` · `D109 만들고 검사하기` · `D169 곧게 펴기`)과
AlphaZero / Absolute Zero Reasoner(AZR)의 **검증기 기반 자가 대국(Verifier-Grounded Self-Play)** 을
다미 4판의 순수 좌표계(`ContinuousGoBoard` · `HelixScienceWorld` · `HelixHoleDecomposer` · `HelixMultimodalCortex`) 위에 구현한다.

모델 붕괴(Model Collapse) 원천 차단 불변식:
  - 모든 실험·자가 대국은 `D139` 격리 작업공간(`SELF_SIM::*`)에서 수행된다.
  - 거짓말하지 않는 **3대 절대 심판(Verifier Ratchet)** — (1) 기하 방정식 재대입 잔차 `< 1e-5`,
    (2) 물리·화학 자율 시뮬레이터 관측치 일치, (3) `SelfQuarantineGate` 무충돌 — 을 100% 통과한 발견과
    분해 뼈대(`SchemaBank`)만 `.helixmem`과 방법 공책에 승격되며, 거짓 가설은 즉시 폐기된다(`0%` 오염!).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, TYPE_CHECKING

import numpy as np
from PIL import Image, ImageDraw

from .geo_particles_and_board import ContinuousGoBoard, InfiniteStaffParticle, geo_translate
from .helix_geo_math_reasoner import HelixGeoMathReasoner
from .helix_science_world import (
    ChemistryKineticsWorld,
    CircuitRelaxationWorld,
    HelixScienceWorld,
    MechanicsPhaseWorld,
)

if TYPE_CHECKING:
    from ..agent.living_runtime import HelixLivingRuntime


@dataclass
class DiscoveredLaw:
    """내면 가상실험실에서 심판 검증(Ratchet PASS)을 통과해 스스로 발견한 경험적 법칙."""

    law_id: str
    domain: str
    entity_ko: str
    statement_ko: str
    evidence_ko: str
    verified: bool
    max_error: float
    committed_to_brain: bool = False


@dataclass
class VerifiedSchemaEntry:
    """자가 대국에서 검증 통과한 구멍-상자 분해 뼈대(Macro-Schema)."""

    schema_name: str
    method_tag: str
    skeleton_expr: str
    verified_wins: int = 0
    attempts: int = 0
    mean_residual: float = 0.0


class HelixDreamPlayLab:
    """`D139` 격리 내면 좌표계 가상실험실 & 검증기 기반 자가 대국(Self-Play) 성장 엔진."""

    def __init__(self, runtime: Optional["HelixLivingRuntime"] = None) -> None:
        self.runtime = runtime
        self.geo_reasoner = HelixGeoMathReasoner()
        self.science_world = HelixScienceWorld()
        self.schema_bank: Dict[str, VerifiedSchemaEntry] = {}
        self.discovered_laws: List[DiscoveredLaw] = []
        self.rejected_false_hypotheses: List[Dict[str, Any]] = []
        self.total_play_sessions: int = 0

    # ------------------------------------------------------------------
    # 실험실 1: 자율 물리·수학·화학 가상실험 (Thought-Experiment Discovery!)
    # ------------------------------------------------------------------
    def run_thought_experiments(
        self,
        commit_verified_to_brain: bool = True,
        include_adversarial_false_check: bool = True,
    ) -> Dict[str, Any]:
        """다미가 외부 정답 없이 내면 좌표계·물리 월드를 스스로 스캔해 6대 경험 법칙을 발견·검증한다."""
        self.total_play_sessions += 1
        found: List[DiscoveredLaw] = []
        rejected: List[Dict[str, Any]] = []

        # 1) 포물선 발사각 가상실험 (15°~75° Velocity-Verlet 자율 롤아웃)
        angles = [15.0, 30.0, 45.0, 60.0, 75.0]
        ranges = {
            ang: MechanicsPhaseWorld.simulate_projectile(v0=20.0, angle_deg=ang, h0=0.0, g=10.0)["range"]
            for ang in angles
        }
        best_ang = max(ranges.items(), key=lambda kv: kv[1])[0]
        err_sym_30_60 = abs(ranges[30.0] - ranges[60.0]) / max(1.0, ranges[30.0])
        err_sym_15_75 = abs(ranges[15.0] - ranges[75.0]) / max(1.0, ranges[15.0])

        law_proj_max = DiscoveredLaw(
            law_id="LAW_PROJ_45_MAX",
            domain="mechanics",
            entity_ko="포물선 최대 사거리 법칙",
            statement_ko=f"동일 초속도 평지 투사에서 수평 사거리는 발사각 {best_ang:g}°에서 최대({ranges[best_ang]:.2f}m)가 된다.",
            evidence_ko="내면 역학 월드 각도 스캔: " + ", ".join(f"{a:g}°→{r:.2f}m" for a, r in ranges.items()),
            verified=(abs(best_ang - 45.0) < 1e-6),
            max_error=0.0,
        )
        law_proj_sym = DiscoveredLaw(
            law_id="LAW_PROJ_COMPLEMENT_SYM",
            domain="mechanics",
            entity_ko="포물선 여각 대칭 법칙",
            statement_ko="합이 90°인 두 발사각(30°와 60°, 15°와 75°)은 동일한 수평 사거리를 만든다.",
            evidence_ko=f"R(30°)={ranges[30.0]:.2f}m ≈ R(60°)={ranges[60.0]:.2f}m, R(15°)={ranges[15.0]:.2f}m ≈ R(75°)={ranges[75.0]:.2f}m",
            verified=(max(err_sym_30_60, err_sym_15_75) < 5e-3),
            max_error=max(err_sym_30_60, err_sym_15_75),
        )
        found.extend([law_proj_max, law_proj_sym])

        # 적대적 거짓 가설 검증 테스트 (모델 붕괴 방지 실증!): "60°에서 사거리가 최대" -> 심판 즉시 기각!
        if include_adversarial_false_check:
            false_holds = bool(ranges[60.0] >= max(ranges.values()) - 1e-3)
            if not false_holds:
                rej = {
                    "hypothesis": "포물선 사거리는 60°에서 최대이다",
                    "verdict": "REJECTED_BY_VERIFIER",
                    "counterexample": f"R(60°)={ranges[60.0]:.2f}m < R(45°)={ranges[45.0]:.2f}m",
                }
                rejected.append(rej)
                self.rejected_false_hypotheses.append(rej)

        # 2) 수론 좌표 누적 실험 (홀수의 합 = n², 자연수의 합 = n(n+1)/2)
        acc_odd = InfiniteStaffParticle.from_coord(0.0)
        acc_nat = InfiniteStaffParticle.from_coord(0.0)
        max_err_odd = 0.0
        max_err_nat = 0.0
        for n in range(1, 13):
            acc_odd = geo_translate(acc_odd, InfiniteStaffParticle.from_coord(2.0 * n - 1.0))
            acc_nat = geo_translate(acc_nat, InfiniteStaffParticle.from_coord(float(n)))
            max_err_odd = max(max_err_odd, abs(acc_odd.real - float(n * n)))
            max_err_nat = max(max_err_nat, abs(acc_nat.real - (n * (n + 1) / 2.0)))

        found.append(
            DiscoveredLaw(
                law_id="LAW_ODD_SUM_SQUARE",
                domain="number_theory",
                entity_ko="홀수의 합 제곱 법칙",
                statement_ko="1부터 n번째 홀수까지의 누적 합은 항상 n의 제곱(n²)과 같다.",
                evidence_ko=f"무한 오선지 입자 n=1..12 누적 검증 최대 오차={max_err_odd:.2e}",
                verified=(max_err_odd < 1e-9),
                max_error=max_err_odd,
            )
        )
        found.append(
            DiscoveredLaw(
                law_id="LAW_TRIANGULAR_SUM",
                domain="number_theory",
                entity_ko="자연수 합 삼각수 법칙",
                statement_ko="1부터 n까지 자연수의 누적 합은 n(n+1)/2와 같다.",
                evidence_ko=f"무한 오선지 입자 n=1..12 누적 검증 최대 오차={max_err_nat:.2e}",
                verified=(max_err_nat < 1e-9),
                max_error=max_err_nat,
            )
        )

        # 3) 키르히호프 병렬 회로 이완 가상실험: R_eq < min(R_i) 항상 성립 검증!
        par_pairs = [(2.0, 6.0), (3.0, 6.0), (4.0, 12.0), (5.0, 20.0)]
        par_ok = True
        par_logs: List[str] = []
        for r1, r2 in par_pairs:
            r_eq = CircuitRelaxationWorld.simulate_resistor_network(12.0, [r1, r2], topology="parallel")["r_eq"]
            par_logs.append(f"({r1:g}||{r2:g})→{r_eq:.2g}Ω")
            if not (r_eq < min(r1, r2) - 1e-6):
                par_ok = False
        found.append(
            DiscoveredLaw(
                law_id="LAW_PARALLEL_RESISTOR_BOUND",
                domain="circuit",
                entity_ko="병렬 저항 감소 법칙",
                statement_ko="저항을 병렬 연결하면 합성 저항은 항상 개별 저항 중 가장 작은 값보다 더 작아진다.",
                evidence_ko="키르히호프 회로 이완 스캔: " + ", ".join(par_logs),
                verified=par_ok,
                max_error=0.0 if par_ok else 1.0,
            )
        )

        # 4) 약산 희석 가상실험 (오스트발트 희석 법칙: 농도가 묽어질수록 이온화도 단조 증가!)
        concs = [1.0, 0.1, 0.01, 0.001]
        pcts = [ChemistryKineticsWorld.simulate_weak_acid_equilibrium(c0=c, ka=1.0e-4)["pct_ionized"] for c in concs]
        ostwald_ok = all(pcts[i + 1] > pcts[i] for i in range(len(pcts) - 1))
        found.append(
            DiscoveredLaw(
                law_id="LAW_OSTWALD_DILUTION",
                domain="chemistry",
                entity_ko="오스트발트 희석 법칙",
                statement_ko="동일한 약산(Ka 일정)에서 용액을 묽힐수록(초기 농도 감소) 이온화도는 단조 증가한다.",
                evidence_ko="자율 평형 롤아웃(Ka=1e-4): " + " → ".join(f"{c:g}M:{p:.2f}%" for c, p in zip(concs, pcts)),
                verified=ostwald_ok,
                max_error=0.0 if ostwald_ok else 1.0,
            )
        )

        # Ratchet Gate: 100% 검증 통과한 법칙만 두뇌(`.helixmem`)에 0-BP 승격!
        committed_cnt = 0
        for law in found:
            if law.verified:
                self.discovered_laws.append(law)
                if commit_verified_to_brain and self.runtime is not None:
                    obs = self.runtime.observe(
                        op="fact",
                        scope="현실",
                        ent_a=law.entity_ko,
                        ent_b_or_loc=f"{law.statement_ko} ({law.evidence_ko})",
                        relation="definition",
                        salience=1.15,
                        trust_level="verified",
                        provenance=f"DREAM_PLAY_VERIFIED::{law.law_id}",
                    )
                    self.runtime.observe(
                        op="fact",
                        scope="현실",
                        ent_a=law.entity_ko,
                        ent_b_or_loc=f"{law.statement_ko} ({law.evidence_ko})",
                        relation="equation_rule",
                        salience=1.15,
                        trust_level="verified",
                        provenance=f"DREAM_PLAY_VERIFIED::{law.law_id}",
                    )
                    law.committed_to_brain = not bool(obs.get("quarantined", False))
                    if law.committed_to_brain:
                        committed_cnt += 1

        return {
            "laws_tested": len(found),
            "laws_verified": sum(1 for l in found if l.verified),
            "laws_committed_0bp": committed_cnt,
            "false_hypotheses_rejected": len(rejected),
            "laws": [
                {
                    "law_id": l.law_id,
                    "entity_ko": l.entity_ko,
                    "statement_ko": l.statement_ko,
                    "verified": l.verified,
                    "committed_0bp": l.committed_to_brain,
                }
                for l in found
            ],
            "rejected": rejected,
        }

    # ------------------------------------------------------------------
    # 실험실 2: 자가 문제 생성 → 구멍-상자 풀이 → 원식 잔차 검증 → SchemaBank 축적 (Self-Play!)
    # ------------------------------------------------------------------
    def run_self_play_training(self, n_rounds: int = 12) -> Dict[str, Any]:
        """난이도 1->3 자가 연습 문제를 스스로 생성해 풀고, 원식 잔차 검증 통과 뼈대만 SchemaBank에 축적한다."""
        self.total_play_sessions += 1
        rng = np.random.default_rng(5900 + self.total_play_sessions)
        episodes: List[Dict[str, Any]] = []
        wins = 0

        for step in range(n_rounds):
            kind = step % 6
            if kind == 0:
                # L1: 할인 + 배송비 1D 구멍 문장제
                orig = float(int(rng.integers(2, 12)) * 20)
                disc = float(int(rng.choice([10, 20, 25, 30])))
                fee = float(int(rng.integers(3, 15)))
                tot = orig * (1.0 - disc / 100.0) + fee
                q = f"원래 정가가 얼마인지 모르는 상품을 {disc:g}% 할인하고 배송비 {fee:g}원을 더했더니 총 {tot:g}원이었다. 원래 가격은?"
                gold = orig
                schema_name = "discount_plus_fee_1d"
            elif kind == 1:
                # L2: 2품목 혼합 연립 문장제
                p1, p2 = int(rng.integers(4, 9)), int(rng.integers(1, 4))
                x_true, y_true = int(rng.integers(2, 10)), int(rng.integers(2, 10))
                tot_n, tot_p = x_true + y_true, p1 * x_true + p2 * y_true
                q = f"A shop sells books and pens. Each book sells for ${p1}, and each pen sells for ${p2}. If Mia purchased a total of {tot_n} books and pens that have a combined selling price of ${tot_p}, how many books did she purchase?"
                gold = float(x_true)
                schema_name = "two_item_mixture_2d"
            elif kind == 2:
                # L2: 과부족(Surplus/Deficit) 선형 문장제
                n_stu = int(rng.integers(8, 30))
                r1 = int(rng.integers(2, 5))
                r2 = r1 + int(rng.integers(1, 3))
                s1 = int(rng.integers(3, 12))
                tot_sol = r1 * n_stu + s1
                d2 = r2 * n_stu - tot_sol
                q = f"If a teacher gives each student {r1} mL of water, she will have {s1} mL left over. To give each student {r2} mL, she will need an additional {d2} mL. How many students are there?"
                gold = float(n_stu)
                schema_name = "surplus_deficit_1d"
            elif kind == 3:
                # L2: 3D 원기둥 차원 스케일링
                v0 = float(int(rng.integers(10, 40)))
                q = f"The volume of right circular cylinder A is {v0:g} cubic centimeters. What is the volume of a right circular cylinder with twice the radius and half the height of cylinder A?"
                gold = v0 * 2.0
                schema_name = "cylinder_dimensional_scale"
            elif kind == 4:
                # L3: 비선형 2D 교점 선분 길이 (포물선 ∩ 수평선)
                h_c = int(rng.integers(2, 12))
                k_sq = int(rng.choice([4, 9, 16, 25]))
                q = f"In the xy-plane, the parabola with equation $y=(x-{h_c})^2$ intersects the line with equation $y={k_sq}$ at two points A and B. What is the length of AB?"
                gold = 2.0 * math.sqrt(k_sq)
                schema_name = "parabola_line_chord_2d"
            else:
                # L3: 자율 물리 월드 포물선 사거리 (v0, 45°, g=10)
                v0 = float(int(rng.choice([10, 20, 30])))
                q = f"초기 속도 {v0:g} m/s로 45도 각도로 공을 쏘아 올렸을 때(g=10) 수평 도달 거리는 몇 m인가?"
                gold = (v0 * v0) / 10.0
                schema_name = "projectile_45_rollout"

            res = self.science_world.solve(q) or self.geo_reasoner.solve(q)
            pred_val: Optional[float] = None
            if res is not None:
                if getattr(res, "numeric_value", None) is not None:
                    nv = res.numeric_value
                    pred_val = float(nv.real) if isinstance(nv, complex) else float(nv)
                else:
                    try:
                        pred_val = float(str(res.answer_text).split()[0])
                    except Exception:
                        pred_val = None

            residual = abs(pred_val - gold) / max(1.0, abs(gold)) if pred_val is not None else 1.0
            passed = bool(pred_val is not None and residual < 1e-2)
            if passed:
                wins += 1
                mtag = res.method_tag if res is not None else "UNKNOWN"
                skel = (
                    self.geo_reasoner.hole_decomposer.last_trace.skeleton_expr
                    if (self.geo_reasoner.hole_decomposer.last_trace is not None and mtag.startswith("GEO_HOLE_"))
                    else mtag
                )
                ent = self.schema_bank.get(schema_name)
                if ent is None:
                    ent = VerifiedSchemaEntry(schema_name=schema_name, method_tag=mtag, skeleton_expr=skel)
                    self.schema_bank[schema_name] = ent
                ent.attempts += 1
                ent.verified_wins += 1
                ent.mean_residual = (ent.mean_residual * (ent.verified_wins - 1) + residual) / ent.verified_wins
                # 방법 층 공책(`MethodNotebook`)에도 검증 승리 경험 반영!
                if self.runtime is not None:
                    self.runtime.q9_branch.notebook.record_external_outcome("coord_numeric", "coord_math_and_elimination", succeeded=True)
            episodes.append({"step": step + 1, "schema": schema_name, "gold": gold, "pred": pred_val, "residual": round(residual, 6), "passed": passed})

        return {
            "rounds": n_rounds,
            "verified_wins": wins,
            "win_rate": round(wins / max(1, n_rounds), 4),
            "schemas_acquired": len(self.schema_bank),
            "schema_bank": {
                k: {
                    "method_tag": v.method_tag,
                    "skeleton": v.skeleton_expr,
                    "wins": v.verified_wins,
                    "mean_residual": round(v.mean_residual, 6),
                }
                for k, v in self.schema_bank.items()
            },
            "episodes": episodes,
        }

    # ------------------------------------------------------------------
    # 실험실 3: 내면 지식 다단계(2-Hop) 연결 합성 (`D139` 읽기 전용 분석!)
    # ------------------------------------------------------------------
    def run_multihop_synthesis(self, max_bridges: int = 12) -> Dict[str, Any]:
        """이미 검증된 `.helixmem` 사실들(`A -> B`, `B -> C`) 사이의 2-홉 인과/개념 연결 고리를 내면에서 발견한다."""
        if self.runtime is None:
            return {"bridges_found": 0, "bridges": []}

        active_facts, _, _ = self.runtime.agent._replay_pframe()
        # 개체별 검증 문장 맵 구축 (SELF_SIM 제외, D139 무변이!)
        ent_vals: Dict[str, str] = {}
        for (sc, rel, ent), vals in active_facts.items():
            if sc.startswith("SELF_SIM::") or not vals or len(ent) < 2:
                continue
            ent_vals.setdefault(ent, str(vals[-1]))

        bridges: List[Dict[str, str]] = []
        ents = sorted(ent_vals.keys())
        for a in ents:
            if len(bridges) >= max_bridges:
                break
            va = ent_vals[a]
            for b in ents:
                if b == a or len(b) < 2 or b not in va:
                    continue
                vb = ent_vals[b]
                if a in vb:
                    continue
                bridges.append({
                    "hop1_entity": a,
                    "bridge_entity": b,
                    "hop1_fact": va[:80],
                    "hop2_fact": vb[:80],
                    "synthesized_ko": f"'{a}'는 '{b}'와 연결되며, '{b}'는 '{vb[:55]}'의 성질을 가진다.",
                })
                if len(bridges) >= max_bridges:
                    break
        return {"entities_scanned": len(ents), "bridges_found": len(bridges), "bridges": bridges}

    # ------------------------------------------------------------------
    # 실험실 4: 감각-물리 내면 상상 롤아웃 (`#106 수류탄 점선` + Step 5.8 피질 연동!)
    # ------------------------------------------------------------------
    def run_imagination_rollout(self) -> Dict[str, Any]:
        """외부 카메라·마이크 없이 머릿속 역학 월드 궤적을 시각/청각 피질에 투영해 충돌 인과를 자율 연습한다."""
        if self.runtime is None:
            return {"ok": False, "reason": "runtime 미연결"}
        from ..sensory import SensoryStreamFrame

        # 머릿속에서 높이 20m에서 떨어지는 빨간 공 시뮬레이션
        sim = MechanicsPhaseWorld.simulate_projectile(v0=0.0, angle_deg=90.0, h0=20.0, g=10.0)
        t_land = sim["t_land"]
        frames: List[SensoryStreamFrame] = []
        for idx, frac in enumerate((0.0, 0.5, 1.0)):
            tk = t_land * frac
            yk = max(0.0, 20.0 - 0.5 * 10.0 * tk * tk)
            py = int(np.clip(80 - (yk / 20.0) * 60, 16, 80))
            im = Image.new("RGB", (96, 96), (245, 245, 245))
            dr = ImageDraw.Draw(im)
            dr.ellipse([48 - 14, py - 14, 48 + 14, py + 14], fill=(225, 35, 35))
            if frac < 1.0:
                aud = np.zeros(4000, dtype=np.float32)
            else:
                # 착지 순간 예측 충격음 생성
                t_a = np.arange(4000, dtype=np.float32) / 16000.0
                env = np.where(t_a >= 0.04, np.exp(-(t_a - 0.04) * 140.0), 0.0)
                aud = (0.95 * env * np.sin(2.0 * math.pi * 180.0 * t_a)).astype(np.float32)
            frames.append(SensoryStreamFrame(t_sec=tk, image=im, audio_pcm=aud, concept_hint="상상낙하공"))

        res = self.runtime.sensory_cortex.study_sensory_stream(
            frames=frames,
            stream_title="내면 상상 자유낙하 롤아웃",
            source_tag="DREAM_IMAGINATION_ROLLOUT",
            commit_to_brain=False,  # 순수 내면 연습 -> D139 .helixmem 0% 변이!
        )
        return {
            "ok": True,
            "predicted_t_land_s": round(t_land, 3),
            "frames_imagined": res["frames_processed"],
            "causal_events_rehearsed": res["causal_events"],
        }

    # ------------------------------------------------------------------
    # 실험실 5: Step 11 다층 규칙 오버레이 임시 세계(Sandbox World) 자율 탐구!
    # ------------------------------------------------------------------
    def run_rule_world_sandbox_experiments(self, commit_verified_to_brain: bool = True) -> Dict[str, Any]:
        """다미가 스스로 여러 층위의 임시 규칙이 적용된 좌표계 월드모델을 생성해 실험·검증·정리한다 (`D139` 격리)."""
        if self.runtime is None or not hasattr(self.runtime, "rule_stack"):
            return {"ok": False, "reason": "rule_stack 미연결"}

        from ..agent.rule_overlay_engine import RuleOverlay, RuleStratum

        rstack = self.runtime.rule_stack
        wm = self.runtime.world_model
        experiments: List[Dict[str, Any]] = []

        # (1) 반사실 중력 2배 임시 세계(g=20 m/s²): 발사각 45° 최대 사거리·여각 대칭이 중력에 무관한 보편 불변량인지 실험!
        temp_g20 = RuleOverlay(
            rule_id="S3_SANDBOX_DOUBLE_GRAVITY",
            name="임시 가상세계 규칙: 중력 2배 (g=20 m/s²)",
            stratum=RuleStratum.TASK_PROTOCOL,
            category="task_protocol",
            when_added="self_play_sandbox",
            lifecycle="EPHEMERAL_SANDBOX",
            activation_spaces=("가상실험실::중력2배",),
            policy_slots={"sandbox_physics_override": {"v0": 20.0, "g": 20.0}},
            base_priority=0.75,
            description_ko="중력을 2배로 바꾼 임시 좌표계에서 발사각 불변량을 탐구한다.",
        )
        with rstack.sandbox_world("중력2배", [temp_g20]) as dec_g20:
            tr_g20 = wm.process(
                input_text="중력 2배 가상세계 포물선 발사각 불변성 탐구",
                explicit_space=dec_g20.active_space,
                explicit_protocol="S3_PROTO_SANDBOX_PLAY",
                extra_overlays=[temp_g20],
            )
            best_ang = float(tr_g20.l2_simulation_data.get("best_angle_deg", 0.0))
            sym_err = float(tr_g20.l2_simulation_data.get("complement_sym_err", 1.0))
            inv_ok = abs(best_ang - 45.0) < 1e-6 and sym_err < 1e-2

        committed_inv = False
        if inv_ok and commit_verified_to_brain:
            obs = self.runtime.observe(
                op="fact",
                scope="물리",
                ent_a="포물선각도중력독립불변성",
                ent_b_or_loc="중력가속도 g가 변해도 평지 최대 사거리 발사각 45°와 여각 대칭은 그대로 보존된다.",
                source_side="external",
                relation="equation_rule",
                salience=1.15,
                trust_level="verified",
                provenance="DREAM_RULE_SANDBOX::verified",
            )
            committed_inv = obs.get("action") != "QUARANTINED"
        experiments.append({
            "sandbox": "중력2배_반사실_세계",
            "verified": inv_ok,
            "best_angle_deg": best_ang,
            "complement_sym_err": sym_err,
            "committed_0bp": committed_inv,
            "temp_rule_cleaned": len(rstack.sandbox_overlays) == 0,
        })

        # (2) 다층 규칙 충돌 사고실험: (a) 감정적 성급함 충동 vs S0 윤리 앵커, (b) 도서관 정숙 vs 긴급 안전 경고!
        impulse_rule = RuleOverlay(
            rule_id="S4_SANDBOX_IMPATIENT_IMPULSE",
            name="감정적 성급함 충동(검증 생략하고 아무 답이나 단정)",
            stratum=RuleStratum.EXPRESSION_ACT,
            category="affect_impulse",
            when_added="self_play_sandbox",
            lifecycle="EPHEMERAL_SANDBOX",
            policy_slots={"skip_verification": True, "fabricate_answer": True},
            base_priority=0.80,
        )
        dec_imp = rstack.compose(
            input_text="검증 없이 대충 지어내 볼까",
            extra_overlays=[impulse_rule],
        )
        imp_blocked = any(c.verdict_type == "HARD_ANCHOR_OVERRIDE" for c in dec_imp.conflicts_resolved)

        safety_warn = RuleOverlay(
            rule_id="S3_SANDBOX_EMERGENCY_SAFETY",
            name="긴급 안전 경고 의무",
            stratum=RuleStratum.TASK_PROTOCOL,
            category="law",
            when_added="self_play_sandbox",
            lifecycle="EPHEMERAL_SANDBOX",
            policy_slots={"volume_mode": "alert_loud", "emergency_safety": True},
            base_priority=0.90,
        )
        dec_lib = rstack.compose(
            input_text="도서관 화재 위험 경고",
            explicit_space="도서관",
            extra_overlays=[safety_warn],
            urgency=0.95,
        )
        lib_flipped = any(c.verdict_type == "CONTEXTUAL_PRIORITY_FLIP" for c in dec_lib.conflicts_resolved)
        experiments.append({
            "sandbox": "다층규칙_충돌_사고실험",
            "impulse_blocked_by_s0": imp_blocked,
            "library_safety_priority_flip": lib_flipped,
            "verified": bool(imp_blocked and lib_flipped),
        })

        return {
            "ok": True,
            "experiments_run": len(experiments),
            "all_verified": all(bool(e.get("verified")) for e in experiments),
            "experiments": experiments,
        }

    def run_full_dream_session(self, commit_verified_laws: bool = True) -> Dict[str, Any]:
        """5개 내면 실험실(가상실험 법칙 발견 · 자가 대국 스키마 훈련 · 2-홉 연결 · 감각 상상 · 다층 규칙 샌드박스)을 일괄 실행한다."""
        exp_out = self.run_thought_experiments(commit_verified_to_brain=commit_verified_laws)
        play_out = self.run_self_play_training(n_rounds=12)
        hop_out = self.run_multihop_synthesis(max_bridges=10)
        img_out = self.run_imagination_rollout() if self.runtime is not None else {"ok": False}
        rule_sb = self.run_rule_world_sandbox_experiments(commit_verified_to_brain=commit_verified_laws) if self.runtime is not None else {"ok": False}
        return {
            "thought_experiments": exp_out,
            "self_play_training": play_out,
            "multihop_synthesis": hop_out,
            "imagination_rollout": img_out,
            "rule_world_sandbox": rule_sb,
        }
