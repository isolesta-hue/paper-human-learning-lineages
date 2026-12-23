"""다미 4판(헬릭스) 잠든 DNA 보관소 초기 시드(Seed) 카탈로그 빌더.

바이오넷 1~15청크, Phase 5-C 실측 결과, 피드백 학습 4대 주제, 유튜브 16개 연구 노트의
모든 핵심 자산을 5대 슬롯과 4단계 생명주기에 체계적으로 초기 등록한다.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from .registry import DEFAULT_REGISTRY_PATH, DNAVaultRegistry
from .schema import DNACard, DNASlot, DNAStatus, EvidenceRecord, ScaleTrigger


def build_initial_seed_registry(path: Optional[Path] = None) -> DNAVaultRegistry:
    """초기 시드 카드 전체를 담은 DNAVaultRegistry 인스턴스를 생성한다."""
    reg = DNAVaultRegistry(path=path or DEFAULT_REGISTRY_PATH)

    seed_cards = [
        # =====================================================================
        # [Slot 1] feedback_rule — 국소·평형·0-BP 피드백 학습 규칙
        # =====================================================================
        DNACard(
            dna_id="M0_full_bptt",
            name="M0 전체 시간축 역전파 (참조 상한선)",
            origin="phase5c_baseline",
            slot=DNASlot.FEEDBACK_RULE,
            physics_law="전역 연쇄법칙 dL/dtheta = sum_t (dL/ds_T)(ds_T/ds_t)(ds_t/dtheta)",
            status=DNAStatus.DORMANT,
            scale_trigger=ScaleTrigger(
                required_tags=["reference_ceiling"],
                description="신규 과제 벤치마크 상한선 계측 시에만 대조군으로 소환",
            ),
            evidence_log=[
                EvidenceRecord(
                    run_id="phase5c_20261207_t4",
                    task="task_c",
                    accuracy=0.8600,
                    ood_accuracy=0.8600,
                    swap_0ep_acc=0.8600,
                    swap_recovered_acc=0.8600,
                    swap_retention=1.0000,
                    peak_vram_mb=112.6,
                    sec_per_epoch=8.60,
                    forensic_passed=True,
                    shuffle_control_passed=False,
                    notes="Phase 5-C Task C 기준선 (20ep)",
                ),
                EvidenceRecord(
                    run_id="phase5c_20261207_t4",
                    task="task_s",
                    accuracy=0.7778,
                    ood_accuracy=0.7778,
                    swap_0ep_acc=0.4944,
                    swap_recovered_acc=0.4944,
                    swap_retention=0.6356,
                    peak_vram_mb=528.5,
                    sec_per_epoch=25.33,
                    forensic_passed=True,
                    shuffle_control_passed=False,
                    notes="고정확도이나 Mid-Model Swap -28.3%p 붕괴 (공적응 심각)",
                ),
            ],
            absorption_notes="고대역폭 방향 정보의 상한 기준선; Swap 붕괴로 코어 채택 불가",
        ),
        DNACard(
            dna_id="M2_local_pc",
            name="M2 층위별 국소 예측 부호화 방화벽 (현 국소 챔피언)",
            origin="phase5c_local_pc_firewall",
            slot=DNASlot.FEEDBACK_RULE,
            physics_law="블록 경계 stop_gradient(.detach()) + 블록별 국소 타깃 손실 최소화",
            status=DNAStatus.ACTIVE_CORE,
            evidence_log=[
                EvidenceRecord(
                    run_id="phase5c_20261207_t4",
                    task="task_c",
                    accuracy=0.9133,
                    ood_accuracy=0.9133,
                    swap_0ep_acc=0.8800,
                    swap_recovered_acc=0.8800,
                    swap_retention=0.9635,
                    peak_vram_mb=112.6,
                    sec_per_epoch=8.40,
                    forensic_passed=True,
                    shuffle_control_passed=False,
                    notes="Phase 5-C Task C 전체 1위 (+5.3%p vs M0), global_bp=0.0 증명",
                ),
                EvidenceRecord(
                    run_id="phase5c_20261207_t4",
                    task="task_s",
                    accuracy=0.6389,
                    ood_accuracy=0.6389,
                    swap_0ep_acc=0.6389,
                    swap_recovered_acc=0.6556,
                    swap_retention=1.0261,
                    peak_vram_mb=526.2,
                    sec_per_epoch=25.00,
                    forensic_passed=True,
                    shuffle_control_passed=False,
                    notes="w2aIoU 0.894(1위), Swap 0.0%p 완벽 무충격; 단 정확도 77.8% 대비 -13.9%p 대역폭 갭 존재",
                ),
            ],
            absorption_notes="현재 모듈 독립성 챔피언; Step 2에서 고대역폭 타깃과 1-Step DEQ 결합 예정",
        ),
        DNACard(
            dna_id="M1_eq_1step",
            name="M1 1-스텝 평형점 미분 (DEQ)",
            origin="phase5c_eq_1step",
            slot=DNASlot.FEEDBACK_RULE,
            physics_law="t=1..K-1 무미분 물리 평형 수렴 후 최종 1스텝 음함수 평형 미분",
            status=DNAStatus.DORMANT,
            scale_trigger=ScaleTrigger(
                min_grid_size=24,
                required_tags=["vram_constrained"],
                description="장기 반복 공명 또는 VRAM 절감(-67%)이 핵심일 때 소환",
            ),
            evidence_log=[
                EvidenceRecord(
                    run_id="phase5c_20261207_t4",
                    task="task_s",
                    accuracy=0.6278,
                    ood_accuracy=0.6278,
                    swap_0ep_acc=0.6222,
                    swap_recovered_acc=0.6833,
                    swap_retention=1.0884,
                    peak_vram_mb=174.4,
                    sec_per_epoch=13.49,
                    forensic_passed=True,
                    shuffle_control_passed=False,
                    notes="속도 1.88x, VRAM -67.0% 절감, Swap -0.6%p 강건성 입증",
                ),
            ],
            absorption_notes="T1-A/T1-C에서 모듈 내부 메모리·속도 엔진으로 흡수 테스트",
        ),
        DNACard(
            dna_id="M3_eqprop_0bp_perturb",
            name="M3 순전파 대칭 섭동 0-BP (MeZO/SPSA 근사)",
            origin="phase5c_eqprop_0bp",
            slot=DNASlot.FEEDBACK_RULE,
            physics_law="대칭 라데마허 섭동 g = (L(theta+eps*z) - L(theta-eps*z)) / (2*eps)",
            status=DNAStatus.DORMANT,
            scale_trigger=ScaleTrigger(
                required_tags=["low_dim_control", "non_differentiable_hw"],
                description="저차원 물리 제어(Task C) 또는 비미분 하드웨어 튜닝 시 소환",
            ),
            evidence_log=[
                EvidenceRecord(
                    run_id="phase5c_20261207_t4",
                    task="task_c",
                    accuracy=0.8933,
                    ood_accuracy=0.8933,
                    swap_retention=1.0520,
                    peak_vram_mb=112.6,
                    sec_per_epoch=13.40,
                    forensic_passed=True,
                    shuffle_control_passed=False,
                    notes="Task C 2위(+3.3%p vs M0); 고차원 Task S에서는 sqrt(P) 분산 장벽으로 57.2%",
                ),
            ],
            absorption_notes="고차원에서는 T2-A(진짜 물리 EqProp)와 T2-B(EKI)로 대체 검증",
        ),
        DNACard(
            dna_id="T1-A_local_deq",
            name="T1-A 경계 분리 하이브리드 (M2 방화벽 + 내부 1-Step DEQ)",
            origin="topic1_discussion_20261207",
            slot=DNASlot.FEEDBACK_RULE,
            physics_law="모듈 경계 .detach() 방화벽 + 모듈 내부 1-Step 평형 미분 (M3 섭동 노이즈 제거)",
            status=DNAStatus.INCUBATING,
            absorption_notes="M4 실패 원인이 M3 노이즈였음을 검증하고 Swap 0%p + VRAM -67% 동시 확보 목표",
        ),
        DNACard(
            dna_id="T1-B_geo_target",
            name="T1-B 순수 기하학적 국소 타깃 전파 (Geometric Target Prop)",
            origin="topic1_discussion_20261207",
            slot=DNASlot.FEEDBACK_RULE,
            physics_law="후단 모듈이 이상적 입력 파동장 텐서 s_hat을 역추정해 전단 모듈에 고대역폭 국소 타깃 제공",
            status=DNAStatus.INCUBATING,
            absorption_notes="Task S의 -13.9%p 정보 대역폭 병목 정면 돌파 후보",
        ),
        DNACard(
            dna_id="T1-C_geotarget_deq",
            name="T1-C 기하학적 국소 타깃 + 내부 1-Step DEQ 결합",
            origin="topic1_discussion_20261207",
            slot=DNASlot.FEEDBACK_RULE,
            physics_law="T1-B 고대역폭 기하 타깃 s_hat + T1-A 내부 1-Step 평형 수렴 미분",
            status=DNAStatus.INCUBATING,
            absorption_notes="T1-A(메모리·속도)와 T1-B(정확도)의 시너지 검증",
        ),
        DNACard(
            dna_id="T1-E_ood_local",
            name="T1-E 방향 B 장점 흡수형 (Block 0 기호·가림 불변 JEPA + Block 1 BCE-Dice/교차모달)",
            origin="step2_xray_direction_b_20261207",
            slot=DNASlot.FEEDBACK_RULE,
            physics_law="M2 선형헤드 유지 + Block 0 기호무시·가림 자기지도 일관성 및 입자 기하보존 + Block 1 BCE-Dice·교차모달·D22 범위 정렬",
            status=DNAStatus.INCUBATING,
            absorption_notes="Step 2 X-Ray로 적발된 Task S OOD -18%p 갭 정밀 타격 후보",
        ),
        DNACard(
            dna_id="T1-E_ood_local_deq",
            name="T1-E-DEQ 방향 B + 내부 1-Step DEQ 결합형",
            origin="step2_xray_direction_b_20261207",
            slot=DNASlot.FEEDBACK_RULE,
            physics_law="T1-E OOD 불변 국소 피드백 + T1-A 내부 1-Step DEQ (-67% VRAM, 1.85x 속도)",
            status=DNAStatus.INCUBATING,
            absorption_notes="OOD 정확도 돌파와 저메모리/고속화를 동시 달성하는지 1변수 애블레이션",
        ),
        DNACard(
            dna_id="T2-A_true_phys_eqprop",
            name="T2-A 진짜 물리적 대칭 평형 전파 (True Physical EqProp)",
            origin="topic2_scellier_bengio",
            slot=DNASlot.FEEDBACK_RULE,
            physics_law="에너지 함수 E(s,theta) 하에서 자유 평형 s^0과 약한 목표 넛지 평형 s^beta의 국소 상태차로 갱신",
            status=DNAStatus.INCUBATING,
            absorption_notes="0% 역전파로 Baur-Strassen sqrt(P) 분산 저주를 회피할 수 있는지 검증",
        ),
        DNACard(
            dna_id="T2-B_eki_subspace",
            name="T2-B 앙상블 칼만 역전파 (EKI 저차원 공분산 갱신)",
            origin="topic2_ensemble_kalman",
            slot=DNASlot.FEEDBACK_RULE,
            physics_law="소수 앙상블의 파라미터-출력 공분산 C_{theta,y}(C_{y,y}+R)^{-1}(y - y_hat)로 비미분 갱신",
            status=DNAStatus.INCUBATING,
            absorption_notes="이산 양자화(Adaptive Vacuum)와 비미분 물리 규칙에서도 작동하는 0-BP 후보",
        ),
        DNACard(
            dna_id="T2-C_three_factor_oja_rpe",
            name="T2-C 정규화 3-인자 국소 가소성 (True RPE + Oja 보존 + Eligibility)",
            origin="bionet_chunk8_15_fixed",
            slot=DNASlot.FEEDBACK_RULE,
            physics_law="dW = eta * RPE * e_trace - alpha * (y^2) * W (클립 레일 포화 원천 차단)",
            status=DNAStatus.INCUBATING,
            absorption_notes="바이오넷 99.8% 레일 포화를 Oja 에너지 보존으로 교정한 순수 3-인자 기준점",
        ),
        DNACard(
            dna_id="T2-D_two_phase_sleep_marker",
            name="T2-D 2-위상 각성 0-BP + 수면 지연·이정표 보정",
            origin="bionet_chunk12_15_d16",
            slot=DNASlot.FEEDBACK_RULE,
            physics_law="각성기 0-BP 자격 흔적·희소 이정표 축적 -> 수면기 오프라인 국소 정밀 응고화",
            status=DNAStatus.INCUBATING,
            scale_trigger=ScaleTrigger(
                min_continual_tasks=2,
                description="연속 학습(Task A -> Task B) 망각률 검증에서 진가 발휘",
            ),
            absorption_notes="온라인 안정성과 오프라인 정밀도의 시간축 분업 메타 전략",
        ),
        # =====================================================================
        # [Slot 2] boundary_gate — 진공 자유경계 · 인지 부조화 게이트
        # =====================================================================
        DNACard(
            dna_id="T1-D_free_boundary_gate",
            name="T1-D 자유경계 게이트 (d-13 수용/무시 차별 + d-6 라플라시안 공유)",
            origin="bionet_chunk15_d13_d6",
            slot=DNASlot.BOUNDARY_GATE,
            physics_law="진공 경계(|u|>theta) 안쪽은 상태 오차 dL/du, 바깥쪽은 경계 이동 dL/dtheta + 공간 확산 nabla^2(theta)",
            status=DNAStatus.INCUBATING,
            absorption_notes="최강 T1 베이스 위에 1변수 독립 ON/OFF 애블레이션으로 순효과 측정",
        ),
        DNACard(
            dna_id="T3-A_mpath_dissonance_gate",
            name="T3-A M-Path 고속 직관 + 인지 부조화 학습 게이트",
            origin="bionet_chunk15_sec4_mpath",
            slot=DNASlot.BOUNDARY_GATE,
            physics_law="가소성 트리거 = (pred_fast != pred_precise) OR (external_error > eps)",
            status=DNAStatus.INCUBATING,
            absorption_notes="익숙한 패턴의 중복 갱신을 막아 연산량과 파국적 망각을 동시 절감하는지 검증",
        ),
        DNACard(
            dna_id="D_salience_gain_d7_d8",
            name="국소·전역 Salience 민감도 변조 (GoL/항상성의 어텐션 대체)",
            origin="bionet_chunk15_d7_d8",
            slot=DNASlot.BOUNDARY_GATE,
            physics_law="이웃 활성 밀도 및 전역 중요도에 따른 순간 진공 문턱 gain(x) 변조",
            status=DNAStatus.DORMANT,
            scale_trigger=ScaleTrigger(
                min_grid_size=48,
                required_tags=["sparse_scene"],
                description="넓은 48x48+ 희소 장면에서 배경 억제·핵심 객체 집중이 필요할 때 소환",
            ),
        ),
        # =====================================================================
        # [Slot 3] slow_plasticity — 초저속 연결망 · 에너지 보존 · 재배선
        # =====================================================================
        DNACard(
            dna_id="T3-B1_mconn_energy_norm",
            name="T3-B1 간결 물리형 (M_conn 희소 마스크 + 에너지 보존 정규화)",
            origin="bionet_chunk11_bnate_v4_distilled",
            slot=DNASlot.SLOW_PLASTICITY,
            physics_law="연속 희소 연결 마스크 M_conn in [0,1] 감쇄·가지치기 + 전역 활성 에너지 보존 제약",
            status=DNAStatus.INCUBATING,
            absorption_notes="주제 3 초저속 구조 관리 3파전 후보 1 (최소 복잡도 기준)",
        ),
        DNACard(
            dna_id="T3-B2_neg_detector_c13",
            name="T3-B2 오답 검출기 억제 보존형 (c-13)",
            origin="bionet_chunk14_c13",
            slot=DNASlot.SLOW_PLASTICITY,
            physics_law="오답 경로를 제거하지 않고 음의 위상/억제 필터 채널로 보존해 재발 오답 사전 차단",
            status=DNAStatus.INCUBATING,
            absorption_notes="주제 3 초저속 구조 관리 3파전 후보 2",
        ),
        DNACard(
            dna_id="T3-B3_dev_invariant_rewiring_v8",
            name="T3-B3 발달 불변식 기반 이웃 재배선형 (v8.0 / d-11)",
            origin="bionet_chunk9_v8_chunk15_d11",
            slot=DNASlot.SLOW_PLASTICITY,
            physics_law="최소 용량 하한(60%) 및 기여도 기반 불변식 하에서 비효율 노드만 고기여 이웃 구조로 재배선",
            status=DNAStatus.INCUBATING,
            absorption_notes="주제 3 초저속 구조 관리 3파전 후보 3 (생태계 재배선 대비 복잡도 효율 판결)",
        ),
        DNACard(
            dna_id="D_hub_ratio_evo_d14",
            name="허브 비율(6:1:3) 및 장거리 반경 구조 진화",
            origin="bionet_chunk15_d14",
            slot=DNASlot.SLOW_PLASTICITY,
            physics_law="장거리 전파 허브 밀도와 도달 반경의 다중 규모 최적화",
            status=DNAStatus.DORMANT,
            scale_trigger=ScaleTrigger(
                min_grid_size=64,
                min_param_count=1000000,
                description="대규모 64x64+ 격자 및 멀티도메인 확장 시 소환",
            ),
        ),
        DNACard(
            dna_id="D_octopus_hierarchical_dist",
            name="문어식 계층 분산 vs 완전 분산 처리 비교 구조",
            origin="youtube_20261207_item3_octopus",
            slot=DNASlot.SLOW_PLASTICITY,
            physics_law="하위 국소 반사 모듈의 독립 처리 + 경량 중앙 합의(Raft/Condenser) 계층화",
            status=DNAStatus.DORMANT,
            scale_trigger=ScaleTrigger(
                min_continual_tasks=3,
                required_tags=["multitask_orchestration"],
                description="복수 감각/행동 모듈을 병렬 조율하는 멀티태스크 단계에서 소환",
            ),
        ),
        DNACard(
            dna_id="D_redis_single_loop_commit",
            name="Redis식 단일 결정론적 이벤트 루프 전역 커밋",
            origin="youtube_20261207_item6_redis",
            slot=DNASlot.SLOW_PLASTICITY,
            physics_law="병렬 국소 연산 후 전역 상태 합의·기억 커밋을 무충돌 단일 직렬 루프로 처리",
            status=DNAStatus.DORMANT,
            scale_trigger=ScaleTrigger(
                required_tags=["multi_module_async"],
                description="비동기 다중 규칙/모듈이 동시에 기억을 갱신하는 런타임 단계에서 소환",
            ),
        ),
        # =====================================================================
        # [Slot 4] memory_geometry — 기억 압축 · 기하 제약 추론 · 공간 색인
        # =====================================================================
        DNACard(
            dna_id="G1_nonogram_tomography_memory",
            name="G1 네모로직 이산 토모그래피 다축 투영 기억 압축·복원",
            origin="youtube_20261207_item16_nonogram",
            slot=DNASlot.MEMORY_GEOMETRY,
            physics_law="2D/3D 파동장을 4방향(수평·수직·±45도 대각) 라돈 투영 O(H+W)로 압축 저장 및 교차 투영 복원",
            status=DNAStatus.INCUBATING,
            scale_trigger=ScaleTrigger(
                min_grid_size=24,
                min_num_episodes=500,
                description="143b 해마 기억 압축 및 투영-교차 추론 실험에 우선 투입",
            ),
            absorption_notes="가로·세로 2축 스위칭 모호성 방지를 위해 4축(±45도 포함) 또는 복소 위상 투영 사용",
        ),
        DNACard(
            dna_id="G1_wave_dirichlet_memory",
            name="G1-Wave 4축 네모로직 + 유한 디리클레/푸리에 복소 파동 중첩 기억",
            origin="user_wave_riemann_insight_20261208",
            slot=DNASlot.MEMORY_GEOMETRY,
            physics_law="선발 숫자 집합 S -> 복소 파동 W_lin(이동불변) + 유한 디리클레 D_S(크기불변) + 위상키·DG버킷 중첩 + 간섭계 배경 소거 (0% BP)",
            status=DNAStatus.INCUBATING,
            scale_trigger=ScaleTrigger(
                min_continual_tasks=2,
                description="요동치는 장 자체를 기억으로 사용 — 연속 학습 망각 방어 및 교집합 무왜곡 보존 검증",
            ),
            absorption_notes="3대 안전장치(복소 위상 보존, 위상키 바인딩, DG 희소 버킷)로 결합 문제·용량 한계 해결",
        ),
        DNACard(
            dna_id="G2_minesweeper_constraint_prop",
            name="G2 지뢰찾기 국소 8이웃 제약 전파 (Local Belief Propagation)",
            origin="youtube_20261207_item9_minesweeper",
            slot=DNASlot.MEMORY_GEOMETRY,
            physics_law="국소 이웃 합/개수 제약의 반복 연립 차분으로 0% 어텐션 장거리 논리 추론 수행",
            status=DNAStatus.INCUBATING,
            absorption_notes="부분 관측 좌표 추론 벤치마크 및 G1 토모그래피와 결합 시 강력한 비-어텐션 추론기",
        ),
        DNACard(
            dna_id="D_bvh_spatial_index",
            name="BVH 계층적 바운딩 볼륨 공간 색인 (O(N log N))",
            origin="youtube_20261207_item14_bvh",
            slot=DNASlot.MEMORY_GEOMETRY,
            physics_law="3D 입자 군집을 계층 트리로 분할해 O(N^2) 상호작용을 O(N log N)으로 감축",
            status=DNAStatus.DORMANT,
            scale_trigger=ScaleTrigger(
                min_grid_size=64,
                required_tags=["many_particles"],
                description="입자 수가 수백 개 이상으로 커져 O(N^2) 병목이 발생할 때 소환",
            ),
        ),
        DNACard(
            dna_id="D_fastcdc_episodic_chunk",
            name="FastCDC 내용 기반 동적 에피소드 분절",
            origin="youtube_20261207_item14_fastcdc",
            slot=DNASlot.MEMORY_GEOMETRY,
            physics_law="고정 길이 절단 대신 상태 변화량/롤링 해시 경계에서 기억을 의미 단위로 동적 분절",
            status=DNAStatus.DORMANT,
            scale_trigger=ScaleTrigger(
                min_num_episodes=5000,
                description="장기 스트리밍 시퀀스 기억 축적 단계에서 소환",
            ),
        ),
        DNACard(
            dna_id="D_rag_hierarchical_gate",
            name="대규모 해마 기억 계층적 검색-파동 리랭킹 파이프라인",
            origin="youtube_20261207_item5_rag",
            slot=DNASlot.MEMORY_GEOMETRY,
            physics_law="거친 색인 필터(1차) -> 정밀 파동 공명 리랭킹(2차) 2단계 검색",
            status=DNAStatus.DORMANT,
            scale_trigger=ScaleTrigger(
                min_num_episodes=10000,
                description="143b 해마 저장 에피소드가 1만 건 이상으로 커질 때 소환",
            ),
        ),
        DNACard(
            dna_id="D_yarn_freq_scale",
            name="YaRN식 주파수 대역별 비균일 좌표 해상도 외삽",
            origin="youtube_20261207_item14_yarn",
            slot=DNASlot.MEMORY_GEOMETRY,
            physics_law="푸리에 고조파에서 저주파 대역은 확장하고 고주파 미세 경계는 보존해 OOD 해상도 일반화",
            status=DNAStatus.DORMANT,
            scale_trigger=ScaleTrigger(
                min_grid_size=48,
                required_tags=["resolution_extrapolation"],
                description="24x24 학습 후 48x48+ 고해상도 OOD 외삽 검증 시 소환",
            ),
        ),
        DNACard(
            dna_id="D_jello_frame_stabilizer",
            name="동적 입력 좌표계 강체 흔들림 보정 (Reference-Frame Stabilization)",
            origin="youtube_20261207_item10_jello",
            slot=DNASlot.MEMORY_GEOMETRY,
            physics_law="관측자 좌표계 전역 변환(호모그래피/회전)과 물체 고유 운동을 분리 역보정",
            status=DNAStatus.DORMANT,
            scale_trigger=ScaleTrigger(
                required_tags=["noisy_video_worldmodel"],
                description="실제 흔들리는 센서/비디오 관측 월드모델 단계에서 소환",
            ),
        ),
        DNACard(
            dna_id="D_rubik_commutator_curved_metric",
            name="루빅스 교환자 국소 가역 연산 & 정보밀도 곡률 적응 스텝",
            origin="youtube_20261207_item13_rubik_gravity",
            slot=DNASlot.MEMORY_GEOMETRY,
            physics_law="교환자 ABA^{-1}B^{-1}형 국소 불변 수정 + 에너지 밀도에 비례한 시공간 스텝 세분화",
            status=DNAStatus.DORMANT,
            scale_trigger=ScaleTrigger(
                min_grid_size=64,
                required_tags=["high_dim_reasoning"],
                description="복합 심볼릭-기하 추론 및 비균일 시공간 동역학 단계에서 소환",
            ),
        ),
        # =====================================================================
        # [Slot 5] eval_harness — 포렌식 검증기 · 커리큘럼 · 라쳇 정책
        # =====================================================================
        DNACard(
            dna_id="E1_forensic_shuffle_control",
            name="E1 포렌식 구조 증명 + shuffle(y) 순열 음성 대조군",
            origin="bionet_chunk11_phase5c",
            slot=DNASlot.EVAL_HARNESS,
            physics_law="방화벽 0.0 증명 + 가중치 실제 갱신 확인 + 무작위 라벨 셔플 시 찬스 레벨 수렴 필수",
            status=DNAStatus.ACTIVE_CORE,
            evidence_log=[
                EvidenceRecord(
                    run_id="step1_bootstrap",
                    task="forensic_unit_suite",
                    accuracy=1.0,
                    ood_accuracy=1.0,
                    forensic_passed=True,
                    shuffle_control_passed=True,
                    notes="Step 1 필수 공통 검증 하네스로 기본 탑재",
                ),
            ],
        ),
        DNACard(
            dna_id="E2_d169_occam_ratchet_strict",
            name="E2 D169 엄격 간결성 라쳇 정책 (Strict Occam Tax)",
            origin="topic4_discussion_20261207",
            slot=DNASlot.EVAL_HARNESS,
            physics_law="dU = dOOD - lambda*(dParam + dVRAM + dTime) >= tau_strict 일 때만 승격 제안",
            status=DNAStatus.INCUBATING,
            absorption_notes="주제 4에서 E3(관대 정책)와 비교 테스트 예정",
        ),
        DNACard(
            dna_id="E3_d169_occam_ratchet_lenient",
            name="E3 D169 관대 승격 + 주기적 가지치기 라쳇 정책",
            origin="topic4_discussion_20261207",
            slot=DNASlot.EVAL_HARNESS,
            physics_law="dU > 0 시 승격 허용 후 주기적 압축/가지치기로 복잡도 회수",
            status=DNAStatus.INCUBATING,
            absorption_notes="주제 4에서 E2(엄격 정책) 및 단계적 이양 방식과 비교 테스트 예정",
        ),
        DNACard(
            dna_id="E4_champion_floor_curriculum",
            name="E4 1등 데이터 하한선(Floor) + 점진적 소목표 커리큘럼",
            origin="youtube_20261207_item1_mariokart",
            slot=DNASlot.EVAL_HARNESS,
            physics_law="초반 탐색 붕괴 방지용 기준 하한선 설정 후 1->2->3계단 점진 난이도 상승 및 후반 하한 해제",
            status=DNAStatus.DORMANT,
            scale_trigger=ScaleTrigger(
                required_tags=["curriculum_training"],
                description="국소/0-BP 학습 초반 수렴 불안정 시 커리큘럼 변종으로 소환",
            ),
        ),
        DNACard(
            dna_id="E5_incremental_constraint_stress",
            name="E5 인크리멘탈/자가 제약 스트레스 테스트 (최적화 함정 탈출)",
            origin="youtube_20261207_item7_game_design",
            slot=DNASlot.EVAL_HARNESS,
            physics_law="동일 과제에 부분 연결 차단·위상 외란·연속 전환 제약을 걸어 편법 고착 여부 판별",
            status=DNAStatus.DORMANT,
            scale_trigger=ScaleTrigger(
                required_tags=["anti_mode_collapse"],
                description="챔피언 후보가 편법에 고착되지 않았는지 2차 스트레스 검증 시 소환",
            ),
        ),
        # =====================================================================
        # [RETIRED] 실패 백신 로그 — 동일 실수 영구 재발 방지
        # =====================================================================
        DNACard(
            dna_id="R1_blind_stack_m4_hybrid123",
            name="R1 [실패 백신] 근사 3종 맹목 중첩 (Phase 5-C M4 hybrid_123)",
            origin="phase5c_20261207_t4",
            slot=DNASlot.FEEDBACK_RULE,
            physics_law="M1 + M2 + M3(섭동 노이즈) 동시 중첩 -> 오차 누적으로 Task C 84.0%, Task S 57.78% 하락",
            status=DNAStatus.RETIRED,
            absorption_notes="교훈: 다중 기법은 반드시 1변수 독립 검증 후 상호 간섭 없는 축만 결합한다 (T1-A로 계승)",
        ),
        DNACard(
            dna_id="R2_binary_reward_no_decay",
            name="R2 [실패 백신] 감쇄 없는 이진 ±1 전역 보상 (클립 레일 99.8% 포화)",
            origin="bionet_chunk8_forensic",
            slot=DNASlot.FEEDBACK_RULE,
            physics_law="RPE 감쇄 및 Oja 정규화 없는 이진 보상 누적 -> 활성 가중치 99.8%가 ±clip 벽에 고착",
            status=DNAStatus.RETIRED,
            absorption_notes="교훈: 모든 국소 가소성 규칙은 반드시 Oja/노름 보존 또는 RPE 감쇄를 포함해야 함",
        ),
        DNACard(
            dna_id="R3_silent_default_bias",
            name="R3 [실패 백신] 침묵 기본값 편향 (0.0 >= 0 -> +1.0 착시 승리)",
            origin="bionet_chunk11_forensic",
            slot=DNASlot.EVAL_HARNESS,
            physics_law="발화율 1.7% 상태에서 0.0 >= 0 기본 클래스 쏠림으로 불균형 데이터에서 가짜 정확도 상승",
            status=DNAStatus.RETIRED,
            absorption_notes="교훈: E1 포렌식 하네스의 발화 엔트로피 하한과 shuffle(y) 대조군으로 영구 봉인",
        ),
    ]

    for card in seed_cards:
        reg.register(card, overwrite=True)
    return reg


def ensure_seed_registry_file(path: Optional[Path] = None, force: bool = False) -> Path:
    """`vault_registry.json`이 없거나 force=True일 때 초기 시드 파일을 생성·저장한다."""
    target = Path(path) if path is not None else DEFAULT_REGISTRY_PATH
    if force or not target.exists():
        reg = build_initial_seed_registry(path=target)
        return reg.save(target)
    return target
