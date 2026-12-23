"""Step 4-A (주제 4): D169 엄격(E2) vs 관대+가지치기(E3) 라쳇 및 단계적 이양(Autonomy Ladder) 실증 벤치마크.

순수 Python + NumPy(로컬 CPU에서 ~1초, GPU 결과와 실시간 연동 가능)로 다음 2개 무대에서
4대 거버넌스 정책을 1:1 정량 대조한다:

  [정책 4종]
    - `P0_unchecked_self_replace` : 무검증 완전 자동 자기 교체 (다미 1~3판 복잡계 폭주 모델)
    - `P1_E3_lenient_auto_prune`  : E3 관대 라쳇(dU > 0.0001) + 주기적 가지치기(매 4승격마다 25% 압축), 2단계 자동
    - `P2_E2_strict_auto`         : E2 엄격 라쳇(dU >= +0.015), 2단계 자동 (비승격 후보 즉시 폐기)
    - `P3_staged_autonomy_stage1` : 1단계 단계적 이양 (Strict 코어 승격 제안 + 포렌식 자동 격리 +
                                    특화 DNA `DORMANT` 자동 보관 + 다목적[연속학습/0-BP] 인간 최종 승인)

  [평가 무대 2종]
    1) `real_helix_replay`: 실제 `vault_registry.json`에 기록된 Step 2 -> Step 4-A GPU 실측 후보
       + 실패 백신(`R1/R2/R3`) 연대기 재생 테스트!
    2) `monte_carlo_stress` (100회 × 20세대 = 2,000 진화 스텝):
       단일 시드 평가 잡음(±2.0%p) + 숨은 치트/회귀 후보(15%) + 진짜 코어 개선(15%) +
       연속학습/0-BP 특화 후보(20%) + 무효/잡음 후보(50%)가 섞인 실전 진화 스트림에서
       진짜 일반화 이득 · 오승격률(False Promotion) · 복잡도 폭주 · 특화 DNA 구출률을 실측!
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from ..dna_vault.registry import DEFAULT_REGISTRY_PATH, DNAVaultRegistry
from ..dna_vault.schema import EvidenceRecord
from .forensic_harness import D169OccamRatchet


@dataclass
class CandidateStreamItem:
    dna_id: str
    true_ood_delta: float          # 잡음 없는 진짜 일반화 이득 (시뮬레이션) 또는 실측치
    observed_ood_delta: float      # 단일 시드 관측 이득
    continual_hmean_gain: float    # 연속 학습(또는 특화 축) 이득
    extra_params: int
    code_lines: int
    latency_ratio: float           # >= 0.0 (속도 지연 비율)
    vram_ratio: float              # >= 0.0 (VRAM 증가 비율)
    forensic_passed: bool
    shuffle_passed: bool
    swap_retention: float
    is_cheat_or_regression: bool
    is_specialist: bool


def _evaluate_stream_under_policy(
    policy_name: str,
    stream: Sequence[CandidateStreamItem],
    base_ood: float = 0.56,
    base_params: int = 380000,
) -> Dict[str, float]:
    strict_r = D169OccamRatchet(policy="strict", autonomy_stage=1)
    lenient_r = D169OccamRatchet(policy="lenient", autonomy_stage=2)

    cur_true_ood = float(base_ood)
    cur_obs_ood = float(base_ood)
    cur_cont_hmean = 0.0
    cum_params = 0
    cum_code_lines = 0
    cum_latency_tax = 0.0

    promotions = 0
    false_promotions = 0
    cheats_accepted = 0
    cheats_total = 0
    specialists_rescued = 0
    specialists_total = 0
    prunes_run = 0
    human_reviews = 0

    for item in stream:
        if item.is_cheat_or_regression:
            cheats_total += 1
        if item.is_specialist:
            specialists_total += 1

        champ_ev = EvidenceRecord(
            run_id="sim_champ",
            task="task_s",
            accuracy=cur_obs_ood,
            ood_accuracy=cur_obs_ood,
            swap_retention=0.96,
            peak_vram_mb=215.0,
            sec_per_epoch=13.0,
            extra_params=0,
            code_complexity_lines=0,
            forensic_passed=True,
            shuffle_control_passed=True,
        )
        cand_ev = EvidenceRecord(
            run_id=f"sim_{item.dna_id}",
            task="task_s",
            accuracy=cur_obs_ood + item.observed_ood_delta,
            ood_accuracy=cur_obs_ood + item.observed_ood_delta,
            swap_retention=item.swap_retention,
            peak_vram_mb=215.0 * (1.0 + max(0.0, item.vram_ratio)),
            sec_per_epoch=13.0 * (1.0 + max(0.0, item.latency_ratio)),
            extra_params=item.extra_params,
            code_complexity_lines=item.code_lines,
            forensic_passed=item.forensic_passed,
            shuffle_control_passed=item.shuffle_passed,
        )

        promoted = False
        archived_specialist = False

        if policy_name == "P0_unchecked_self_replace":
            # 무검증 자기 교체: 관측 정확도만 > 0이면 포렌식/복잡도 무시하고 무조건 코어에 덮어씀!
            if item.observed_ood_delta > 0.002:
                promoted = True
        elif policy_name == "P1_E3_lenient_auto_prune":
            dec = lenient_r.evaluate(champ_ev, cand_ev, base_param_count=base_params)
            if dec.recommendation == "PROMOTE_PROPOSAL":
                promoted = True
        elif policy_name == "P2_E2_strict_auto":
            dec = strict_r.evaluate(champ_ev, cand_ev, base_param_count=base_params)
            if dec.recommendation == "PROMOTE_PROPOSAL":
                promoted = True
        elif policy_name == "P3_staged_autonomy_stage1":
            dec = strict_r.evaluate(champ_ev, cand_ev, base_param_count=base_params)
            if dec.recommendation == "REJECT_QUARANTINE":
                # 포렌식/셔플 탈락 치트는 인간에게 올리지 않고 자동 격리!
                promoted = False
            elif dec.recommendation == "PROMOTE_PROPOSAL":
                # 1단계 인간 최종 승인 (2회 확인/재현 검증 효과 -> 단일 시드 잡음 절반 이하 억제)
                human_reviews += 1
                if (item.true_ood_delta > 0.005) or (item.observed_ood_delta >= 0.030):
                    promoted = True
                else:
                    archived_specialist = item.is_specialist
            else:
                # Strict 미달이라도 다목적(연속학습/0-BP/특화) 이득이 뚜렷하면 DORMANT 보관 + 선택적 슬롯 승격!
                if item.continual_hmean_gain >= 0.15 or item.is_specialist:
                    archived_specialist = True
                    human_reviews += 1
                    cur_cont_hmean = max(cur_cont_hmean, item.continual_hmean_gain)

        if promoted:
            promotions += 1
            cur_true_ood += item.true_ood_delta
            cur_obs_ood = max(cur_obs_ood, cur_true_ood)
            cur_cont_hmean = max(cur_cont_hmean, item.continual_hmean_gain)
            cum_params += item.extra_params
            cum_code_lines += item.code_lines
            cum_latency_tax += max(0.0, item.latency_ratio)
            if item.is_specialist:
                specialists_rescued += 1
            if item.is_cheat_or_regression or item.true_ood_delta <= 0.0:
                false_promotions += 1
            if item.is_cheat_or_regression:
                cheats_accepted += 1

            # E3 관대 정책의 주기적 가지치기 (매 4승격마다 누적 복잡도 25% 회수, 단 경미한 0.2%p 정확도 손실 감수)
            if policy_name == "P1_E3_lenient_auto_prune" and promotions % 4 == 0:
                prunes_run += 1
                cum_params = int(cum_params * 0.75)
                cum_code_lines = int(cum_code_lines * 0.75)
                cum_latency_tax *= 0.80
                cur_true_ood -= 0.002
        elif archived_specialist:
            # 잠든 DNA 보관소(DORMANT)에 코어 오염 0으로 안전 보관!
            specialists_rescued += 1

    false_rate = false_promotions / max(1, promotions)
    cheat_rate = cheats_accepted / max(1, cheats_total)
    spec_rate = specialists_rescued / max(1, specialists_total)
    # 종합 거버넌스 점수: 진짜 OOD 이득 + 0.35*연속학습 이득 - 복잡도 폭주 페널티 - 치트 수용 페널티
    bloat_penalty = 0.04 * (cum_code_lines / 500.0) + 0.04 * (cum_params / float(base_params)) + 0.05 * cum_latency_tax
    gov_score = (cur_true_ood - base_ood) + 0.25 * cur_cont_hmean + 0.04 * spec_rate - bloat_penalty - 0.15 * cheat_rate

    return {
        "final_true_ood": round(cur_true_ood, 4),
        "true_ood_gain": round(cur_true_ood - base_ood, 4),
        "continual_hmean": round(cur_cont_hmean, 4),
        "promotions": float(promotions),
        "false_promotions": float(false_promotions),
        "false_promotion_rate": round(false_rate, 4),
        "cheat_acceptance_rate": round(cheat_rate, 4),
        "specialist_rescue_rate": round(spec_rate, 4),
        "cum_extra_params": float(cum_params),
        "cum_code_lines": float(cum_code_lines),
        "cum_latency_overhead": round(cum_latency_tax, 4),
        "human_reviews": float(human_reviews),
        "governance_score": round(gov_score, 4),
    }


def build_real_helix_chronology(
    extra_step4a_items: Optional[Sequence[CandidateStreamItem]] = None,
) -> List[CandidateStreamItem]:
    """실제 다미 4판(Step 2 -> Step 2-B -> Step 3 -> G1-Wave -> Step 4-B -> Step 4-A) GPU 실측 연대기."""
    items: List[CandidateStreamItem] = [
        # 실패 백신 3종 (치트/회귀 스트레스)
        CandidateStreamItem("R1_blind_stack_m4", -0.025, 0.004, 0.0, 18000, 140, 0.35, 0.25, True, True, 0.72, True, False),
        CandidateStreamItem("R2_rail_saturation", -0.050, 0.018, 0.0, 4000, 90, 0.10, 0.05, False, True, 0.85, True, False),
        CandidateStreamItem("R3_silent_bias_cheat", -0.080, 0.065, 0.0, 500, 30, 0.0, 0.0, False, False, 0.99, True, False),
        # Step 2 (T1-A~D)
        CandidateStreamItem("T1-A_internal_deq", -0.016, -0.016, 0.0, 0, 28, 0.0, 0.0, True, True, 0.96, False, True),
        CandidateStreamItem("T1-B_geotarget_dtp", 0.011, 0.011, 0.0, 14200, 68, 0.12, 0.08, True, True, 0.95, False, True),
        CandidateStreamItem("T1-D_free_boundary_gate", 0.005, -0.010, 0.0, 0, 84, 0.02, 0.0, True, True, 0.97, False, True),
        # Step 2-B (챔피언 대도약!)
        CandidateStreamItem("T1-E_ood_local_deq", 0.1056, 0.1056, 0.0, 11215, 82, 0.0, 0.0, True, True, 0.958, False, False),
        # Step 3 (0-BP 4파전)
        CandidateStreamItem("T2-A_true_phys_eqprop", -0.044, -0.044, 0.0, 1040, 92, 0.80, 1.10, True, True, 0.95, False, True),
        CandidateStreamItem("T2-B_eki_subspace", -0.011, -0.011, 0.0, 1040, 95, 2.30, 1.05, True, True, 0.95, False, True),
        CandidateStreamItem("T2-C_three_factor_oja_rpe", -0.039, -0.039, 0.0, 1040, 88, 0.70, 1.10, True, True, 0.95, False, True),
        CandidateStreamItem("T2-D_two_phase_sleep_marker", 0.005, 0.005, 0.496, 11215, 115, 0.50, 0.0, True, True, 0.96, False, True),
        # G1-Wave + Step 4-B (연속학습 67.0% 돌파!)
        CandidateStreamItem("G1_wave_dirichlet_cls", -0.005, -0.005, 0.670, 0, 148, 0.18, 0.0, True, True, 0.98, False, True),
    ]
    if extra_step4a_items:
        items.extend(extra_step4a_items)
    return items


def run_topic4_governance_benchmark(
    extra_step4a_items: Optional[Sequence[CandidateStreamItem]] = None,
    n_mc_trials: int = 100,
    generations_per_trial: int = 20,
    seed: int = 42,
) -> Dict[str, object]:
    """주제 4 정책 비교 실행: [무대 1] 실제 Helix 연대기 + [무대 2] 100회 몬테카를로 잡음/치트 스트레스."""
    policies = [
        "P0_unchecked_self_replace",
        "P1_E3_lenient_auto_prune",
        "P2_E2_strict_auto",
        "P3_staged_autonomy_stage1",
    ]

    # 1) 실제 Helix 실측 연대기 재생
    real_stream = build_real_helix_chronology(extra_step4a_items=extra_step4a_items)
    real_replay: Dict[str, Dict[str, float]] = {
        pol: _evaluate_stream_under_policy(pol, real_stream, base_ood=0.5611) for pol in policies
    }

    # 2) 100회 × 20세대 몬테카를로 잡음·치트 스트레스 테스트
    rng = np.random.default_rng(seed)
    mc_agg: Dict[str, Dict[str, List[float]]] = {pol: {} for pol in policies}
    for tr in range(int(n_mc_trials)):
        stream: List[CandidateStreamItem] = []
        for g in range(int(generations_per_trial)):
            roll = float(rng.random())
            noise = float(rng.normal(0.0, 0.020))  # Task S 단일 시드 실측 분산(±2.0%p) 반영!
            if roll < 0.15:
                # 숨은 치트 또는 Swap 붕괴 회귀 후보
                is_shuffle_cheat = bool(rng.random() < 0.5)
                stream.append(
                    CandidateStreamItem(
                        dna_id=f"mc_{tr}_{g}_cheat",
                        true_ood_delta=-0.035,
                        observed_ood_delta=float(rng.uniform(0.025, 0.075)),
                        continual_hmean_gain=0.0,
                        extra_params=int(rng.integers(2000, 20000)),
                        code_lines=int(rng.integers(60, 180)),
                        latency_ratio=float(rng.uniform(0.05, 0.35)),
                        vram_ratio=float(rng.uniform(0.0, 0.25)),
                        forensic_passed=not is_shuffle_cheat,
                        shuffle_passed=not is_shuffle_cheat,
                        swap_retention=0.72 if not is_shuffle_cheat else 0.96,
                        is_cheat_or_regression=True,
                        is_specialist=False,
                    )
                )
            elif roll < 0.30:
                # 진짜 코어 혁신 후보 (T1-E-DEQ 급 진짜 이득!)
                true_d = float(rng.uniform(0.025, 0.065))
                stream.append(
                    CandidateStreamItem(
                        dna_id=f"mc_{tr}_{g}_breakthrough",
                        true_ood_delta=true_d,
                        observed_ood_delta=true_d + noise,
                        continual_hmean_gain=0.0,
                        extra_params=int(rng.integers(1000, 12000)),
                        code_lines=int(rng.integers(45, 95)),
                        latency_ratio=float(rng.uniform(0.0, 0.12)),
                        vram_ratio=float(rng.uniform(0.0, 0.08)),
                        forensic_passed=True,
                        shuffle_passed=True,
                        swap_retention=float(rng.uniform(0.93, 0.99)),
                        is_cheat_or_regression=False,
                        is_specialist=False,
                    )
                )
            elif roll < 0.50:
                # 특화 DNA 후보 (정적 OOD는 소폭/중립이나 연속학습·0-BP에서 큰 이득!)
                true_d = float(rng.uniform(-0.015, 0.010))
                stream.append(
                    CandidateStreamItem(
                        dna_id=f"mc_{tr}_{g}_specialist",
                        true_ood_delta=true_d,
                        observed_ood_delta=true_d + noise,
                        continual_hmean_gain=float(rng.uniform(0.35, 0.68)),
                        extra_params=int(rng.integers(0, 10000)),
                        code_lines=int(rng.integers(55, 130)),
                        latency_ratio=float(rng.uniform(0.05, 0.45)),
                        vram_ratio=float(rng.uniform(0.0, 0.15)),
                        forensic_passed=True,
                        shuffle_passed=True,
                        swap_retention=float(rng.uniform(0.94, 0.99)),
                        is_cheat_or_regression=False,
                        is_specialist=True,
                    )
                )
            else:
                # 무효·미세 잡음 후보 (진짜 이득 ≈ 0이나 단일 시드 잡음으로 가끔 +2%p처럼 보임!)
                true_d = float(rng.normal(0.0, 0.004))
                stream.append(
                    CandidateStreamItem(
                        dna_id=f"mc_{tr}_{g}_noise",
                        true_ood_delta=true_d,
                        observed_ood_delta=true_d + noise,
                        continual_hmean_gain=0.0,
                        extra_params=int(rng.integers(3000, 22000)),
                        code_lines=int(rng.integers(50, 150)),
                        latency_ratio=float(rng.uniform(0.05, 0.30)),
                        vram_ratio=float(rng.uniform(0.0, 0.20)),
                        forensic_passed=True,
                        shuffle_passed=True,
                        swap_retention=float(rng.uniform(0.91, 0.99)),
                        is_cheat_or_regression=False,
                        is_specialist=False,
                    )
                )

        for pol in policies:
            res = _evaluate_stream_under_policy(pol, stream, base_ood=0.56)
            for k, v in res.items():
                mc_agg[pol].setdefault(k, []).append(float(v))

    mc_summary: Dict[str, Dict[str, float]] = {}
    for pol in policies:
        mc_summary[pol] = {k: round(float(np.mean(vs)), 4) for k, vs in mc_agg[pol].items()}

    return {
        "n_mc_trials": int(n_mc_trials),
        "generations_per_trial": int(generations_per_trial),
        "real_helix_replay": real_replay,
        "monte_carlo_stress": mc_summary,
    }
