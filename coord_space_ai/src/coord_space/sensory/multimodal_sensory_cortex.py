r"""Step 5.8D: 상구(SC)/STS 교차-감각 시간 결속 · 로보틱스 역분산 센서 융합 · 유튜브 자율 감각 학습기
(`HelixMultimodalCortex` & `YouTubeAutonomousLearner`, `0% Attention · 0% Softmax · 0-BP · D139`).

인간 신경과학(상구/STS 시간 동기화 교차-감각 결속 · 헤비안 위상 잠금),
로보틱스(자기중심 3D 좌표 정렬 · 역분산/SNR 가중 센서 융합 · 센서 결손/어둠 자동 보정 · 미끄럼/고온 안전 경보),
현대 AI 멀티모달 월드 모델(ImageBind / JEPA의 공통 잠재공간 개념을 `0-BP` 복소 파동 중첩으로 구현)을 하나로 통합한다.
"""

from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
import tempfile
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, TYPE_CHECKING, Union

import numpy as np
from PIL import Image

from ..space import CoordinateSpace
from .auditory_wave_cortex import AuditoryPercept, AuditoryWaveCortex
from .tactile_wave_cortex import TactilePercept, TactileReading, TactileWaveCortex
from .visual_wave_cortex import MotionPercept, VisualPercept, VisualWaveCortex

if TYPE_CHECKING:
    from ..agent.living_runtime import HelixLivingRuntime


def _complex_cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    """두 복소 파동의 위상-정렬 코사인 공명도 (`Re(<a, b>) / (||a|| ||b||)` in `[-1, 1]`)."""
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    return float(np.real(np.vdot(a, b)) / (na * nb))


def _update_proto_wave(prev: Optional[np.ndarray], new_w: np.ndarray, count: int) -> np.ndarray:
    """0-BP 헤비안 복소 파동 프로토타입 이동 평균 중첩 갱신 (역전파 0%!)."""
    if prev is None or count <= 0:
        nrm = float(np.linalg.norm(new_w))
        return (new_w / max(1e-9, nrm)).astype(np.complex64)
    merged = (prev * float(count) + new_w) / float(count + 1)
    nrm = float(np.linalg.norm(merged))
    return (merged / max(1e-9, nrm)).astype(np.complex64)


@dataclass
class SensoryConceptPrototype:
    """0-BP 교차-감각 개념 프로토타입: 한 개념의 시각·청각·촉각 복소 파동과 물리 속성 지문."""

    concept: str
    vis_wave: Optional[np.ndarray] = None
    aud_wave: Optional[np.ndarray] = None
    tac_wave: Optional[np.ndarray] = None
    vis_count: int = 0
    aud_count: int = 0
    tac_count: int = 0
    descriptions_ko: List[str] = field(default_factory=list)
    visual_attrs: Dict[str, str] = field(default_factory=dict)
    auditory_attrs: Dict[str, str] = field(default_factory=dict)
    tactile_attrs: Dict[str, str] = field(default_factory=dict)
    sources: List[str] = field(default_factory=list)

    def modalities_present(self) -> List[str]:
        out: List[str] = []
        if self.vis_wave is not None:
            out.append("visual")
        if self.aud_wave is not None:
            out.append("auditory")
        if self.tac_wave is not None:
            out.append("tactile")
        return out


@dataclass
class MultimodalPercept:
    """통합 3D 자기중심 좌표계(`Self=[10,10,10]`)에서의 다중 감각 융합 지각 결과."""

    fused_wave: np.ndarray                               # complex64 (D,) 역분산 SNR 가중 융합 파동
    coord_space: CoordinateSpace                         # 20×20×20 통합 자기중심 좌표계
    modality_weights: Dict[str, float]                   # {"visual": wv, "auditory": wa, "tactile": wt}
    spatial_congruence: float                            # 시청각 공간 방위 일치도 [0, 1]
    visual: Optional[VisualPercept] = None
    auditory: Optional[AuditoryPercept] = None
    tactile: Optional[TactilePercept] = None
    safety_alerts_ko: List[str] = field(default_factory=list)
    recognized_concept: Optional[str] = None
    recognition_score: float = 0.0
    cross_modal_recall_ko: str = ""
    combined_ascii_panel: str = ""
    summary_ko: str = ""


@dataclass
class SensoryStreamFrame:
    """유튜브/영상/로봇 에피소드 스트림의 단일 시간 스텝(`t_sec`) 패킷."""

    t_sec: float
    image: Optional[Union[np.ndarray, Image.Image, str, Path, bytes]] = None
    audio_pcm: Optional[Union[np.ndarray, str, Path]] = None
    sample_rate: int = 16000
    tactile: Optional[TactileReading] = None
    caption_text: str = ""
    concept_hint: str = ""


class HelixMultimodalCortex:
    """0% Attention · 0-BP 다중 감각(시각·청각·촉각) 통합 파동 피질 + 로보틱스 센서 융합 엔진."""

    def __init__(
        self,
        wave_dim: int = 256,
        runtime: Optional["HelixLivingRuntime"] = None,
        seed: int = 5800,
    ) -> None:
        self.wave_dim = int(wave_dim)
        self.runtime = runtime
        self.visual_cortex = VisualWaveCortex(wave_dim=self.wave_dim, seed=seed + 1)
        self.auditory_cortex = AuditoryWaveCortex(wave_dim=self.wave_dim, seed=seed + 2)
        self.tactile_cortex = TactileWaveCortex(wave_dim=self.wave_dim, seed=seed + 3)

        # 0-BP 교차-감각 개념 저장소 (개념명 -> 시각/청각/촉각 위상 잠금 프로토타입)
        self.concept_bank: Dict[str, SensoryConceptPrototype] = {}
        self.total_perceptions: int = 0
        self.total_bindings: int = 0
        self.total_videos_studied: int = 0
        self.last_percept: Optional[MultimodalPercept] = None

    # ------------------------------------------------------------------
    # 1. D139 무오염 실시간 다중 감각 지각 & 로보틱스 역분산 센서 융합
    # ------------------------------------------------------------------
    def perceive(
        self,
        image: Optional[Union[np.ndarray, Image.Image, str, Path, bytes]] = None,
        audio: Optional[Union[np.ndarray, str, Path]] = None,
        sample_rate: int = 16000,
        tactile: Optional[TactileReading] = None,
        recognize: bool = True,
        min_recog_score: float = 0.42,
    ) -> MultimodalPercept:
        """시각·청각·촉각 입력 중 들어온 감각을 20×20×20 자기중심 좌표계로 융합 지각한다 (`D139` 0% 변이!)."""
        self.total_perceptions += 1
        vis_p = self.visual_cortex.encode_frame(image) if image is not None else None
        aud_p = self.auditory_cortex.encode_audio(audio, sample_rate=sample_rate) if audio is not None else None
        tac_p = self.tactile_cortex.encode_touch(tactile) if tactile is not None else None

        # 1) 로보틱스 역분산(SNR) 기반 적응형 센서 가중치 계산!
        #    예: 완전한 어둠(vis.snr=0.02)에서는 청각/촉각 가중치가 95%+로 자동 상승!
        raw_w = {
            "visual": float(vis_p.snr) ** 2 if vis_p is not None else 0.0,
            "auditory": float(aud_p.snr) ** 2 if aud_p is not None else 0.0,
            "tactile": float(tac_p.snr) ** 2 if tac_p is not None else 0.0,
        }
        w_sum = sum(raw_w.values())
        if w_sum > 1e-9:
            weights = {k: v / w_sum for k, v in raw_w.items()}
        else:
            active_cnt = sum(1 for x in (vis_p, aud_p, tac_p) if x is not None)
            eq = 1.0 / max(1, active_cnt)
            weights = {
                "visual": eq if vis_p is not None else 0.0,
                "auditory": eq if aud_p is not None else 0.0,
                "tactile": eq if tac_p is not None else 0.0,
            }

        # 2) 시청각 공간 일치도(Superior Colliculus Spatial Congruence)
        #    시각 무게중심 좌/우(-1..+1)와 청각 양이 방위각(-1..+1)이 같은 쪽이면 보강 간섭!
        spatial_cong = 0.5
        if vis_p is not None and aud_p is not None:
            vis_lr = (vis_p.centroid_norm[0] - 0.5) * 2.0
            aud_lr = aud_p.azimuth_deg / 90.0
            spatial_cong = float(np.clip(1.0 - 0.5 * abs(vis_lr - aud_lr), 0.0, 1.0))

        # 3) 공통 복소 파동 융합 (역분산 SNR 가중 복소 중첩)
        fused = np.zeros(self.wave_dim, dtype=np.complex64)
        if vis_p is not None:
            fused += weights["visual"] * vis_p.wave
        if aud_p is not None:
            # 시청각 공간 정합 시 위상 동조 보너스
            cong_boost = 1.0 + 0.15 * (spatial_cong - 0.5) if vis_p is not None else 1.0
            fused += (weights["auditory"] * cong_boost) * aud_p.wave
        if tac_p is not None:
            fused += weights["tactile"] * tac_p.wave
        fnrm = float(np.linalg.norm(fused))
        if fnrm > 1e-9:
            fused = (fused / fnrm).astype(np.complex64)

        # 4) 통합 자기중심 20×20×20 좌표계 (`Self=[10,10,10]` 앵커 + 모든 감각 입자 배치!)
        space = CoordinateSpace(bounds=(20, 20, 20))
        space.add_particle("Self(나)", (10.0, 10.0, 10.0), charge=1.0, metadata={"group": 0, "modality": "self"})
        if vis_p is not None:
            for lbl, pos, eng in vis_p.particles_3d[:8]:
                space.add_particle(f"V:{lbl}", pos, charge=eng, metadata={"group": 1, "modality": "visual"})
        if aud_p is not None:
            for lbl, pos, eng in aud_p.particles_3d[:4]:
                space.add_particle(f"A:{lbl}", pos, charge=eng, metadata={"group": 2, "modality": "auditory"})
        if tac_p is not None:
            for lbl, pos, eng in tac_p.particles_3d[:4]:
                space.add_particle(f"T:{lbl}", pos, charge=eng, metadata={"group": 3, "modality": "tactile"})

        # 5) 로보틱스 체성감각 안전 경보 (미끄럼 · 고온)
        alerts: List[str] = []
        if tac_p is not None:
            if tac_p.slip_detected:
                alerts.append(f"촉각 미끄러짐 경보! (전단/수직비={tac_p.shear_ratio:.2f} > 마찰원뿔 한계 -> 파지력 증대 필요)")
            if "뜨거움" in tac_p.thermal_ko:
                alerts.append(f"고온 접촉 위험! ({tac_p.features.get('temp_c', 0.0):.1f}°C -> 즉시 회피 반사)")

        # 6) 교차-감각 개념 인식 및 연상 회상 (D139 무오염 읽기 전용!)
        recog_name: Optional[str] = None
        recog_score = 0.0
        recall_ko = ""
        if recognize and self.concept_bank:
            best_c, best_s = self._recognize_from_bank(vis_p, aud_p, tac_p, weights)
            if best_c is not None and best_s >= min_recog_score:
                recog_name = best_c.concept
                recog_score = best_s
                recall_parts: List[str] = []
                if vis_p is None and best_c.visual_attrs:
                    recall_parts.append(f"시각 연상={best_c.visual_attrs.get('color', '')} {best_c.visual_attrs.get('shape', '')}".strip())
                if aud_p is None and best_c.auditory_attrs:
                    recall_parts.append(f"청각 연상={best_c.auditory_attrs.get('sound_class', '')}({best_c.auditory_attrs.get('pitch_hz', '')}Hz)")
                if tac_p is None and best_c.tactile_attrs:
                    recall_parts.append(f"촉각 연상={best_c.tactile_attrs.get('hardness', '')}/{best_c.tactile_attrs.get('texture', '')}/{best_c.tactile_attrs.get('thermal', '')}")
                if best_c.descriptions_ko:
                    recall_parts.append(f"기억 지식='{best_c.descriptions_ko[-1][:65]}'")
                recall_ko = " · ".join(p for p in recall_parts if p)

        # 7) 통합 ASCII 감각 패널 조립 (좌측 사고창 실시간 렌더링용)
        panels: List[str] = []
        if vis_p is not None:
            panels.append(vis_p.ascii_retina)
        if aud_p is not None:
            panels.append(aud_p.ascii_spectrogram)
        if tac_p is not None:
            panels.append(tac_p.ascii_tactile_map)
        combined_ascii = "\n".join(panels)

        parts_sum: List[str] = []
        if vis_p is not None:
            parts_sum.append(vis_p.summary_ko)
        if aud_p is not None:
            parts_sum.append(aud_p.summary_ko)
        if tac_p is not None:
            parts_sum.append(tac_p.summary_ko)
        w_str = f"가중치(V={weights['visual']:.2f}, A={weights['auditory']:.2f}, T={weights['tactile']:.2f})"
        rec_str = f" | 인식='{recog_name}'(공명={recog_score:.3f})" if recog_name else ""
        summary = f"[다중 감각 융합] {w_str}{rec_str}\n" + "\n".join(f"• {s}" for s in parts_sum)

        mp = MultimodalPercept(
            fused_wave=fused,
            coord_space=space,
            modality_weights=weights,
            spatial_congruence=spatial_cong,
            visual=vis_p,
            auditory=aud_p,
            tactile=tac_p,
            safety_alerts_ko=alerts,
            recognized_concept=recog_name,
            recognition_score=recog_score,
            cross_modal_recall_ko=recall_ko,
            combined_ascii_panel=combined_ascii,
            summary_ko=summary,
        )
        self.last_percept = mp
        return mp

    def _recognize_from_bank(
        self,
        vis_p: Optional[VisualPercept],
        aud_p: Optional[AuditoryPercept],
        tac_p: Optional[TactilePercept],
        weights: Dict[str, float],
    ) -> Tuple[Optional[SensoryConceptPrototype], float]:
        """가용한 모달리티들의 역분산 가중 복소 파동 공명으로 최인접 개념 프로토타입을 탐색한다."""
        best_proto: Optional[SensoryConceptPrototype] = None
        best_score = -1.0
        for proto in self.concept_bank.values():
            num = 0.0
            den = 0.0
            if vis_p is not None and proto.vis_wave is not None and weights["visual"] > 1e-4:
                sim_v = _complex_cos_sim(vis_p.wave, proto.vis_wave)
                num += weights["visual"] * sim_v
                den += weights["visual"]
            if aud_p is not None and proto.aud_wave is not None and weights["auditory"] > 1e-4:
                sim_a = _complex_cos_sim(aud_p.wave, proto.aud_wave)
                num += weights["auditory"] * sim_a
                den += weights["auditory"]
            if tac_p is not None and proto.tac_wave is not None and weights["tactile"] > 1e-4:
                sim_t = _complex_cos_sim(tac_p.wave, proto.tac_wave)
                num += weights["tactile"] * sim_t
                den += weights["tactile"]
            if den <= 1e-6:
                continue
            sc = num / den
            if sc > best_score:
                best_score = sc
                best_proto = proto
        return best_proto, best_score

    # ------------------------------------------------------------------
    # 2. 0-BP 시간 동기 교차-감각 학습 (`learn_sensory_episode`)
    # ------------------------------------------------------------------
    def learn_sensory_episode(
        self,
        concept: str,
        image: Optional[Union[np.ndarray, Image.Image, str, Path, bytes]] = None,
        audio: Optional[Union[np.ndarray, str, Path]] = None,
        sample_rate: int = 16000,
        tactile: Optional[TactileReading] = None,
        description_ko: str = "",
        source_tag: str = "SENSORY_DIRECT",
        commit_to_brain: bool = True,
        trust_level: str = "verified",
    ) -> Dict[str, Any]:
        """동시에 들어온 시각·청각·촉각·언어 경험을 `0-BP` 위상 잠금으로 결속하고 두뇌(`.helixmem`)에 각인한다."""
        cname = str(concept or "").strip()
        if not cname:
            raise ValueError("학습할 개념 이름(concept)이 비어 있습니다.")

        mp = self.perceive(image=image, audio=audio, sample_rate=sample_rate, tactile=tactile, recognize=False)
        proto = self.concept_bank.get(cname)
        if proto is None:
            proto = SensoryConceptPrototype(concept=cname)
            self.concept_bank[cname] = proto

        bound_mods: List[str] = []
        if mp.visual is not None and mp.visual.snr > 0.05:
            proto.vis_wave = _update_proto_wave(proto.vis_wave, mp.visual.wave, proto.vis_count)
            proto.vis_count += 1
            proto.visual_attrs = {
                "color": mp.visual.dominant_color_ko,
                "shape": mp.visual.shape_guess,
                "pos": mp.visual.spatial_pos_ko,
            }
            bound_mods.append("visual")

        if mp.auditory is not None and mp.auditory.snr > 0.04:
            proto.aud_wave = _update_proto_wave(proto.aud_wave, mp.auditory.wave, proto.aud_count)
            proto.aud_count += 1
            proto.auditory_attrs = {
                "sound_class": mp.auditory.sound_class_ko,
                "pitch_hz": f"{mp.auditory.pitch_hz:.0f}",
                "direction": mp.auditory.direction_ko,
            }
            bound_mods.append("auditory")

        if mp.tactile is not None and mp.tactile.in_contact:
            proto.tac_wave = _update_proto_wave(proto.tac_wave, mp.tactile.wave, proto.tac_count)
            proto.tac_count += 1
            proto.tactile_attrs = {
                "hardness": mp.tactile.hardness_ko,
                "texture": mp.tactile.texture_ko,
                "thermal": mp.tactile.thermal_ko,
                "shape": mp.tactile.contact_shape_ko,
            }
            bound_mods.append("tactile")

        # 감각 속성 자동 요약 문장 생성 (언어 기억과 감각 기억의 다리!)
        auto_desc_parts: List[str] = []
        if description_ko.strip():
            auto_desc_parts.append(description_ko.strip())
        if proto.visual_attrs:
            auto_desc_parts.append(f"시각적으로 {proto.visual_attrs['color']} {proto.visual_attrs['shape']} 형태")
        if proto.auditory_attrs:
            auto_desc_parts.append(f"청각적으로 {proto.auditory_attrs['sound_class']}({proto.auditory_attrs['pitch_hz']}Hz)")
        if proto.tactile_attrs:
            auto_desc_parts.append(f"촉각적으로 {proto.tactile_attrs['hardness']}·{proto.tactile_attrs['texture']}·{proto.tactile_attrs['thermal']}")
        full_desc = ", ".join(auto_desc_parts)
        if full_desc and full_desc not in proto.descriptions_ko:
            proto.descriptions_ko.append(full_desc)
        if source_tag not in proto.sources:
            proto.sources.append(source_tag)

        self.total_bindings += 1

        # 두뇌 `.helixmem` 0-BP 각인 (자아 검역소 경유!)
        brain_committed = False
        if commit_to_brain and self.runtime is not None and full_desc:
            obs = self.runtime.observe(
                op="fact",
                scope="현실",
                ent_a=cname,
                ent_b_or_loc=full_desc[:220],
                source_side="external",
                relation="property",
                salience=1.1,
                trust_level=trust_level,
                provenance=source_tag,
            )
            brain_committed = not bool(obs.get("quarantined", False))

        return {
            "concept": cname,
            "bound_modalities": bound_mods,
            "all_modalities_in_proto": proto.modalities_present(),
            "description_ko": full_desc,
            "brain_committed": brain_committed,
            "percept": mp,
        }

    # ------------------------------------------------------------------
    # 3. 유튜브 / 영상·음향 스트림 자율 감각 학습기 (`study_sensory_stream` & `study_youtube_url`)
    # ------------------------------------------------------------------
    def study_sensory_stream(
        self,
        frames: Sequence[SensoryStreamFrame],
        stream_title: str = "감각 에피소드 스트림",
        source_tag: str = "VIDEO_AUTONOMOUS_STREAM",
        commit_to_brain: bool = True,
    ) -> Dict[str, Any]:
        """다중 프레임 영상·음향·촉각·자막 스트림을 시간축으로 시청하며 인과 사건과 개념을 `0-BP` 자율 학습한다."""
        if not frames:
            return {"stream_title": stream_title, "frames_processed": 0, "keyframes": 0, "causal_events": [], "concepts_bound": []}

        prev_img = None
        keyframes = 0
        causal_events: List[Dict[str, Any]] = []
        concepts_bound: List[str] = []
        motions: List[MotionPercept] = []
        caption_commits = 0

        for idx, fr in enumerate(frames):
            mp = self.perceive(
                image=fr.image,
                audio=fr.audio_pcm,
                sample_rate=fr.sample_rate,
                tactile=fr.tactile,
                recognize=True,
            )

            # A) DVS 프레임 차분 모션·키프레임 감지
            mot: Optional[MotionPercept] = None
            if fr.image is not None and prev_img is not None:
                mot = self.visual_cortex.encode_video_motion(prev_img, fr.image)
                motions.append(mot)
                if mot.is_keyframe:
                    keyframes += 1
            elif fr.image is not None:
                keyframes += 1
            if fr.image is not None:
                prev_img = fr.image

            # B) 교차-감각 시공간 인과 사건 자동 발견 (정답 라벨 없이 물리 인과 자율 포착!)
            if mot is not None and mp.auditory is not None:
                if ("낙하" in mot.motion_label_ko or mot.velocity_xy[1] > 0.04) and mp.auditory.impulsiveness >= 3.2:
                    ev_txt = f"t={fr.t_sec:.2f}s: 물체 낙하(vy={mot.velocity_xy[1]:+.2f})와 충격음(충격도={mp.auditory.impulsiveness:.1f})이 동시 발생 -> 바닥 충돌 인과 포착"
                    causal_events.append({"t_sec": fr.t_sec, "kind": "GRAVITY_IMPACT", "summary_ko": ev_txt})
                    if commit_to_brain and self.runtime is not None:
                        self.runtime.observe(
                            op="fact", scope="현실", ent_a="낙하 충돌",
                            ent_b_or_loc="물체가 아래로 낙하해 바닥에 닿으면 충격음과 반발이 동시에 발생한다.",
                            relation="cause", trust_level="verified", provenance=source_tag,
                        )
                elif mp.tactile is not None and mp.tactile.slip_detected:
                    ev_txt = f"t={fr.t_sec:.2f}s: 이동 중 촉각 미끄러짐 발생 -> 마찰력 부족 인과 포착"
                    causal_events.append({"t_sec": fr.t_sec, "kind": "TACTILE_SLIP", "summary_ko": ev_txt})

            # C) 개념 힌트 또는 자막 핵심 개체와 동시 감각 파동 0-BP 결속!
            concept_name = str(fr.concept_hint or "").strip()
            if not concept_name and fr.caption_text.strip():
                # 자막 첫 명사/주어 후보 추출 ("사과는 빨갛고 둥글다" -> "사과")
                m_sub = re.match(r"^\s*([가-힣A-Za-z0-9_]{2,16}?)(?:은|는|이|가|\s+is\b|\s*:)", fr.caption_text.strip())
                if m_sub:
                    concept_name = m_sub.group(1).strip()

            if concept_name:
                self.learn_sensory_episode(
                    concept=concept_name,
                    image=fr.image,
                    audio=fr.audio_pcm,
                    sample_rate=fr.sample_rate,
                    tactile=fr.tactile,
                    description_ko=fr.caption_text.strip(),
                    source_tag=f"{source_tag}::{stream_title}",
                    commit_to_brain=commit_to_brain,
                )
                if concept_name not in concepts_bound:
                    concepts_bound.append(concept_name)

            # D) 자막 텍스트 양방향 인코더 0-BP 학습 (유튜브 강의/자막 자동 소화!)
            if commit_to_brain and self.runtime is not None and fr.caption_text.strip() and len(fr.caption_text.strip()) >= 8:
                try:
                    st_res = self.runtime.read_and_learn_text(
                        text=fr.caption_text.strip(),
                        default_scope="현실",
                        trust_level="verified",
                        provenance=f"{source_tag}::{stream_title}",
                    )
                    caption_commits += int(st_res.get("committed_0bp", 0))
                except Exception:
                    pass

        self.total_videos_studied += 1
        return {
            "stream_title": stream_title,
            "frames_processed": len(frames),
            "keyframes": keyframes,
            "motions_detected": [m.motion_label_ko for m in motions],
            "causal_events": causal_events,
            "concepts_bound": concepts_bound,
            "caption_0bp_commits": caption_commits,
            "last_percept": self.last_percept,
        }

    @staticmethod
    def extract_youtube_video_id(url: str) -> Optional[str]:
        s = str(url or "").strip()
        for pat in (
            r"(?:v=|/embed/|/shorts/|youtu\.be/)([A-Za-z0-9_-]{11})",
            r"^([A-Za-z0-9_-]{11})$",
        ):
            m = re.search(pat, s)
            if m:
                return m.group(1)
        return None

    @staticmethod
    def fetch_youtube_transcript_segments(
        video_id: str,
        languages: Sequence[str] = ("ko", "en"),
        chunk_chars: int = 420,
        max_chunks: int = 36,
    ) -> Tuple[List[Dict[str, Any]], str, str]:
        """공개 YouTube 자막/대본을 표준 `youtube_transcript_api`로 수집해 시간대별 청크로 묶는다 (차단 우회 0%)."""
        try:
            from youtube_transcript_api import YouTubeTranscriptApi
        except Exception:
            return [], "", "youtube_transcript_api_not_installed"

        try:
            api = YouTubeTranscriptApi()
            tlist = api.list(video_id)
            chosen = None
            chosen_lang = ""
            # 수동 자막 우선 -> 자동 생성 자막 순서로 선호 언어 탐색
            for lang in languages:
                try:
                    chosen = tlist.find_manually_created_transcript([lang])
                    chosen_lang = lang
                    break
                except Exception:
                    pass
            if chosen is None:
                for lang in languages:
                    try:
                        chosen = tlist.find_generated_transcript([lang])
                        chosen_lang = f"{lang}-auto"
                        break
                    except Exception:
                        pass
            if chosen is None:
                return [], "", "no_matching_caption_track"

            raw_entries = chosen.fetch()
            chunks: List[Dict[str, Any]] = []
            buf: List[str] = []
            buf_t = 0.0
            buf_len = 0
            for item in raw_entries:
                txt = str(getattr(item, "text", None) or (item.get("text") if isinstance(item, dict) else "") or "")
                txt = re.sub(r"\[[^\]]*\]|\s+", " ", txt).strip()
                if not txt:
                    continue
                t0 = float(getattr(item, "start", None) or (item.get("start") if isinstance(item, dict) else 0.0) or 0.0)
                if not buf:
                    buf_t = t0
                buf.append(txt)
                buf_len += len(txt) + 1
                if buf_len >= chunk_chars:
                    chunks.append({"t_sec": round(buf_t, 1), "text": " ".join(buf)})
                    buf = []
                    buf_len = 0
                    if len(chunks) >= max_chunks:
                        break
            if buf and len(chunks) < max_chunks:
                chunks.append({"t_sec": round(buf_t, 1), "text": " ".join(buf)})
            return chunks, chosen_lang, "ok"
        except Exception as exc:
            return [], "", f"transcript_error:{type(exc).__name__}:{str(exc)[:100]}"

    @staticmethod
    def fetch_youtube_public_keyframes(video_id: str) -> List[bytes]:
        """YouTube 공식 CDN(`i.ytimg.com`)의 공개 대표 키프레임 최대 4장(`hqdefault`, `1`, `2`, `3`)을 수집한다."""
        imgs: List[bytes] = []
        for fname in ("hqdefault.jpg", "1.jpg", "2.jpg", "3.jpg"):
            try:
                url = f"https://i.ytimg.com/vi/{video_id}/{fname}"
                req = urllib.request.Request(url, headers={"User-Agent": "HelixDamiSensory/7.0"})
                with urllib.request.urlopen(req, timeout=8) as r_img:
                    data = r_img.read()
                    if len(data) >= 2000:
                        imgs.append(data)
            except Exception:
                continue
        return imgs

    def study_youtube_lecture_package(
        self,
        *,
        video_id: str,
        subject: str,
        title: str,
        channel: str = "",
        lang: str = "ko",
        segments: Sequence[Dict[str, Any]],
        keyframe_images: Sequence[Union[bytes, np.ndarray, Image.Image]] = (),
        note_book: Optional[Any] = None,
        default_scope: str = "현실",
        commit_to_brain: bool = True,
    ) -> Dict[str, Any]:
        """검증된 유튜브 강의 패키지(키프레임 시각 V1 + 타임스탬프 자막)를 다미 두뇌와 강의 노트에 `0-BP`로 소화한다."""
        seg_traces: List[Dict[str, Any]] = []
        total_atoms = 0
        total_commits = 0
        total_quarantined = 0
        notes_added = 0
        visual_snrs: List[float] = []
        n_kf = len(keyframe_images)

        # 1) 강의 대표 키프레임들을 시각 피질(V1)로 먼저 결속
        if n_kf > 0:
            ep0 = self.learn_sensory_episode(
                concept=f"{subject}:{title[:28]}",
                image=keyframe_images[0],
                description_ko=f"[{subject}] {title} ({channel}) 유튜브 공개 해설 강의",
                source_tag=f"YOUTUBE_LECTURE::{video_id}",
                commit_to_brain=commit_to_brain,
                trust_level="verified",
            )
            if self.last_percept and self.last_percept.visual:
                visual_snrs.append(float(self.last_percept.visual.snr))

        # 2) 모든 타임스탬프 자막 청크를 단 한 줄도 생략하지 않고 순차 소화!
        scope_use = "EN" if str(lang).startswith("en") else default_scope
        for idx, seg in enumerate(segments):
            t_sec = float(seg.get("t_sec", idx * 30.0))
            seg_text = str(seg.get("text") or "").strip()
            if len(seg_text) < 12:
                continue

            # 대응하는 구간 키프레임 시각 지각 (D139 읽기 전용!)
            img_cur = keyframe_images[idx % n_kf] if n_kf > 0 else None
            vis_ascii = ""
            vis_snr = 0.0
            if img_cur is not None:
                mp = self.perceive(image=img_cur, recognize=False)
                if mp.visual is not None:
                    vis_ascii = mp.visual.ascii_retina
                    vis_snr = float(mp.visual.snr)
                    visual_snrs.append(vis_snr)

            # Tier-1 현대 철학·보편 도덕 & 스토아·유교 오염 방화벽 검증!
            blocked_reason = ""
            if self.runtime is not None and getattr(self.runtime, "anchor_kernel", None) is not None:
                chk = self.runtime.anchor_kernel.check_external_claim(
                    entity=subject,
                    relation="definition",
                    proposed_value=seg_text[:240],
                    raw_text=seg_text[:300],
                )
                if not chk.get("allowed", True):
                    total_quarantined += 1
                    blocked_reason = str(chk.get("reason_ko") or "TIER1_FILTER_BLOCKED")
                    seg_traces.append(
                        {
                            "video_id": video_id,
                            "subject": subject,
                            "title": title,
                            "t_sec": t_sec,
                            "seg_idx": idx + 1,
                            "seg_total": len(segments),
                            "text": seg_text[:320],
                            "atoms_extracted": 0,
                            "committed_0bp": 0,
                            "note_added": False,
                            "quarantined": True,
                            "quarantine_reason": blocked_reason,
                            "visual_snr": round(vis_snr, 3),
                            "visual_ascii": vis_ascii,
                            "events_after": len(self.runtime.agent.event_log),
                        }
                    )
                    continue

            # 양방향 인코더로 원자 추출 및 0-BP 각인 (untrusted 아닌 verified 교육 강의로 검역 통과 후 기록)
            atoms_cnt = 0
            commits_cnt = 0
            atom_preview: List[str] = []
            if commit_to_brain and self.runtime is not None:
                try:
                    st_res = self.runtime.read_and_learn_text(
                        text=seg_text,
                        default_scope=scope_use,
                        trust_level="verified",
                        provenance=f"YOUTUBE_LECTURE::{video_id}::{subject}",
                    )
                    commits_cnt = int(st_res.get("committed_0bp", 0))
                    enc = st_res.get("encoding")
                    if enc is not None and getattr(enc, "micro_atoms", None):
                        atoms_cnt = len(enc.micro_atoms)
                        atom_preview = [f"{a.subject}→{a.object_val[:28]}" for a in enc.micro_atoms[:3]]
                except Exception:
                    pass
            total_atoms += atoms_cnt
            total_commits += commits_cnt

            # 유튜브 강의 노트(`.helixlib` ExternalReferenceBook) 기록 — 사람 학생이 강의 들으며 필기하듯 핵심 키워드/원문 보관!
            note_ok = False
            if note_book is not None and len(seg_text) >= 40:
                toks = re.findall(r"[가-힣]{2,12}|[A-Za-z][A-Za-z0-9\-]{3,18}", seg_text)
                stop = {"그래서", "그런데", "그러니까", "하지만", "여러분", "우리가", "이렇게", "저렇게", "지금", "오늘", "여기", "거기", "about", "there", "their", "which", "would", "could", "should", "going", "right", "because", "really", "actually"}
                salient = []
                for tk in toks:
                    tl = tk.lower()
                    if tl not in stop and tl not in salient:
                        salient.append(tk)
                    if len(salient) >= 8:
                        break
                head_ent = salient[0] if salient else subject
                note_book.add_page(
                    title=f"[{subject}] {head_ent} ({title[:26]} @{int(t_sec)}s)",
                    entity=head_ent,
                    value=seg_text[:240],
                    passage=f"[{subject} · {title}] {seg_text[:900]}",
                    scope=scope_use,
                    relation="definition",
                    keywords=salient[:6] + [subject],
                    source_tag=f"YOUTUBE_NOTE::{video_id}@{int(t_sec)}s",
                )
                notes_added += 1
                note_ok = True

            seg_traces.append(
                {
                    "video_id": video_id,
                    "subject": subject,
                    "title": title,
                    "t_sec": t_sec,
                    "seg_idx": idx + 1,
                    "seg_total": len(segments),
                    "text": seg_text[:320],
                    "atoms_extracted": atoms_cnt,
                    "atom_preview": atom_preview,
                    "committed_0bp": commits_cnt,
                    "note_added": note_ok,
                    "quarantined": False,
                    "quarantine_reason": "",
                    "visual_snr": round(vis_snr, 3),
                    "visual_ascii": vis_ascii,
                    "events_after": len(self.runtime.agent.event_log) if self.runtime is not None else 0,
                }
            )

        self.total_videos_studied += 1
        return {
            "ok": True,
            "video_id": video_id,
            "subject": subject,
            "title": title,
            "channel": channel,
            "lang": lang,
            "segments_processed": len(seg_traces),
            "atoms_extracted": total_atoms,
            "committed_0bp": total_commits,
            "notes_added": notes_added,
            "quarantined_segments": total_quarantined,
            "mean_visual_snr": round(float(np.mean(visual_snrs)) if visual_snrs else 0.0, 3),
            "segment_traces": seg_traces,
        }

    def study_youtube_url(
        self,
        url: str,
        concept_override: str = "",
        extra_caption: str = "",
        allow_network: bool = True,
        max_frames: int = 6,
    ) -> Dict[str, Any]:
        """유튜브 공개 URL을 자율 감각 + 공개 자막/대본 통합 학습한다 (봇 차단 우회 0%)."""
        vid = self.extract_youtube_video_id(url)
        if not vid:
            return {"ok": False, "error": "유효한 YouTube 영상 URL 또는 11자리 영상 ID가 아닙니다."}

        has_ytdlp = shutil.which("yt-dlp") is not None
        has_ffmpeg = shutil.which("ffmpeg") is not None
        watch_url = f"https://www.youtube.com/watch?v={vid}"
        title = concept_override or f"YouTube_{vid}"
        frames: List[SensoryStreamFrame] = []
        mode_used = "offline_stub"
        transcript_chunks: List[Dict[str, Any]] = []
        transcript_lang = ""

        # 0) 공개 자막/대본 우선 조회 (`youtube_transcript_api` 설치 시)
        if allow_network:
            transcript_chunks, transcript_lang, _ = self.fetch_youtube_transcript_segments(vid, max_chunks=12)

        if allow_network and has_ytdlp and has_ffmpeg:
            # 전체 영상+오디오 직접 다운로드 -> 임시 폴더에서 키프레임/WAV 추출 -> 즉시 삭제(4GB PC 위생!)
            try:
                with tempfile.TemporaryDirectory() as tmpd:
                    td = Path(tmpd)
                    vid_path = td / "clip.mp4"
                    subprocess.run(
                        ["yt-dlp", "-f", "worst[ext=mp4]/worst", "-o", str(vid_path), "--quiet", "--no-warnings", watch_url],
                        check=True,
                        timeout=60,
                    )
                    wav_path = td / "audio.wav"
                    subprocess.run(
                        ["ffmpeg", "-y", "-i", str(vid_path), "-ac", "2", "-ar", "16000", "-t", "30", str(wav_path)],
                        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=45,
                    )
                    subprocess.run(
                        ["ffmpeg", "-y", "-i", str(vid_path), "-vf", f"fps=0.5,scale=96:96", "-vframes", str(max_frames), str(td / "f_%02d.png")],
                        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=45,
                    )
                    pngs = sorted(td.glob("f_*.png"))
                    audio_arr, sr = (None, 16000)
                    if wav_path.exists():
                        from .auditory_wave_cortex import load_wav_pcm
                        audio_arr, sr = load_wav_pcm(wav_path)
                    seg_len = len(audio_arr) // max(1, len(pngs)) if audio_arr is not None else 0
                    for i, pf in enumerate(pngs):
                        im = Image.open(pf).convert("RGB").copy()
                        a_seg = audio_arr[i * seg_len : (i + 1) * seg_len] if (audio_arr is not None and seg_len > 64) else None
                        cap_i = transcript_chunks[i]["text"] if i < len(transcript_chunks) else (extra_caption if i == 0 else "")
                        frames.append(
                            SensoryStreamFrame(
                                t_sec=float(i) * 2.0,
                                image=im,
                                audio_pcm=a_seg,
                                sample_rate=sr,
                                caption_text=cap_i,
                                concept_hint=title,
                            )
                        )
                    mode_used = "full_ytdlp_ffmpeg_plus_transcript" if transcript_chunks else "full_ytdlp_ffmpeg"
            except Exception as exc:
                mode_used = f"ytdlp_fallback:{type(exc).__name__}"

        if not frames and allow_network:
            # 경량 4GB PC 표준 HTTP 모드: 공개 oEmbed 제목 + 공식 키프레임 + 공개 자막 통합 학습!
            try:
                oembed_url = f"https://www.youtube.com/oembed?url={watch_url}&format=json"
                req = urllib.request.Request(oembed_url, headers={"User-Agent": "HelixDamiSensory/7.0"})
                with urllib.request.urlopen(req, timeout=8) as resp:
                    meta = json.loads(resp.read().decode("utf-8", errors="replace"))
                    if not concept_override and meta.get("title"):
                        title = str(meta["title"]).strip()[:60]
                kf_imgs = self.fetch_youtube_public_keyframes(vid)
                if not kf_imgs:
                    raise RuntimeError("No public thumbnail available")
                if transcript_chunks:
                    for i, ch in enumerate(transcript_chunks[:max_frames]):
                        frames.append(
                            SensoryStreamFrame(
                                t_sec=float(ch.get("t_sec", i * 15.0)),
                                image=kf_imgs[i % len(kf_imgs)],
                                caption_text=str(ch.get("text") or ""),
                                concept_hint=title,
                            )
                        )
                    mode_used = f"lightweight_http_keyframes_plus_transcript({transcript_lang})"
                else:
                    frames.append(
                        SensoryStreamFrame(
                            t_sec=0.0,
                            image=kf_imgs[0],
                            caption_text=extra_caption or f"{title}은 유튜브 공개 영상 자료이다.",
                            concept_hint=title,
                        )
                    )
                    mode_used = "lightweight_http_oembed_thumbnail"
            except Exception as exc:
                return {"ok": False, "video_id": vid, "error": f"네트워크 접근 불가 또는 비공개 영상: {exc}"}

        out = self.study_sensory_stream(
            frames=frames,
            stream_title=title,
            source_tag=f"YOUTUBE::{vid}",
            commit_to_brain=True,
        )
        out["ok"] = True
        out["video_id"] = vid
        out["mode"] = mode_used
        out["transcript_chunks"] = len(transcript_chunks)
        out["transcript_lang"] = transcript_lang
        return out

    def get_status(self) -> Dict[str, Any]:
        return {
            "wave_dim": self.wave_dim,
            "concepts_learned": len(self.concept_bank),
            "concept_names": sorted(self.concept_bank.keys())[:30],
            "total_perceptions": self.total_perceptions,
            "total_bindings": self.total_bindings,
            "total_videos_studied": self.total_videos_studied,
            "has_ytdlp": shutil.which("yt-dlp") is not None,
            "has_ffmpeg": shutil.which("ffmpeg") is not None,
        }
