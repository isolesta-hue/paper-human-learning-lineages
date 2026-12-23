"""Phase 7 Part A: 음향-파동 상태저장(I-Frame) · 돌비 컴팬딩 · 시간위상/웨이브렛 · 결정론 리플레이(P-Frame) 토너먼트 엔진.

4대 핵심 아이디어의 개별 / 통합 / 메인+서브 / 신뢰도 교체(Switcher) 성능을
동일한 물리 엔진 위에서 공정하게 비교·검증하기 위한 모듈:

  - `L1_StateSnapshot`: `AcousticWaveEpisodicBank` (MP3 4비트 SMR + ANC + CDMA + Shazam O(1) + Self 파일럿)
  - `L2_DolbyCompanding`: μ-법칙 비선형 음향 컴팬딩(희귀 1회성 기억 진폭 증폭 저장 -> 극한 2비트 양자화/잡음 방어)
  - `L3_TimePhaseWavelet`: 해마 시간 세포 연속 위상 도장 e^{iωt} + 웨이브렛 다중해상도(최근 고해상도 / 과거 요약)
                           -> 크로노브레이크(과거 시점 t 상태 복원) 및 사건 선후 판별!
  - `L4_DeterministicReplay`: 게임 리플레이/MIDI 방식 초경량 이벤트 로그 + 고정 규칙(Prim 확장 섬) 결정론 재구현
                              -> 미저장 파생 다중 홉(5홉) 복원 및 패킷 손상 자가 치유, 단 패치 드리프트에 취약!
  - `HybridChronobreakMemory`: 1층 상태 스냅샷(I-Frame) + 2층 이벤트 로그(P-Frame) + 3층 신뢰도 게이트 & Self 패치 불일치 감지!
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .acoustic_wave_memory import AcousticWaveEpisodicBank, JamoPhaseWaveEncoder


class DolbyCompander:
    """돌비 노이즈 리덕션 / μ-법칙(mu-law) 컴팬딩: 작은 1회성 기억 성분을 증폭해 저장하고 복원 시 압축해 잡음을 억제."""

    def __init__(self, mu: float = 15.0) -> None:
        self.mu = float(max(1e-3, mu))
        self._log1p = math.log(1.0 + self.mu)

    def compress(self, w: np.ndarray) -> Tuple[np.ndarray, float]:
        """복소 파동 w의 크기에 μ-법칙 비선형 압축 적용 (작은 진폭 증폭 -> 저비트 양자화 SNR 향상!)."""
        mag = np.abs(w)
        peak = float(np.max(mag)) + 1e-8
        norm_m = np.clip(mag / peak, 0.0, 1.0)
        comp_m = np.log1p(self.mu * norm_m) / self._log1p
        phase = np.angle(w)
        out = (comp_m * np.exp(1j * phase)).astype(np.complex64)
        return out, peak

    def expand(self, w_comp: np.ndarray, peak: float) -> np.ndarray:
        """μ-법칙 역변환(신장)으로 원래 진폭 비율 복원 (양자화 바닥 잡음 억제!)."""
        mag = np.clip(np.abs(w_comp), 0.0, 1.0)
        exp_m = (np.expm1(mag * self._log1p) / self.mu) * float(peak)
        phase = np.angle(w_comp)
        return (exp_m * np.exp(1j * phase)).astype(np.complex64)

    def quantize_dequantize_complex(self, w: np.ndarray, bits: int = 2, use_companding: bool = True) -> np.ndarray:
        """극한 저비트(2비트~4비트) 양자화 시 컴팬딩 유무 비교."""
        levels = float((1 << (bits - 1)) - 1) if bits >= 2 else 1.0
        if use_companding:
            wc, pk = self.compress(w)
            qr = np.round(np.clip(wc.real, -1.0, 1.0) * levels) / levels
            qi = np.round(np.clip(wc.imag, -1.0, 1.0) * levels) / levels
            return self.expand((qr + 1j * qi).astype(np.complex64), pk)
        pk = float(max(np.max(np.abs(w.real)), np.max(np.abs(w.imag)))) + 1e-8
        qr = np.round(np.clip(w.real / pk, -1.0, 1.0) * levels) / levels
        qi = np.round(np.clip(w.imag / pk, -1.0, 1.0) * levels) / levels
        return ((qr + 1j * qi) * pk).astype(np.complex64)


class TemporalPhaseWaveletBank:
    """해마 시간 세포 연속 위상 e^{iωt} + 웨이브렛 다중해상도 기억고.

    - 최근 구간(고주파 시간 창): 미세 시점 t별 사건 상태(크로노브레이크 정밀 되감기!)
    - 과거 구간(저주파 시간 창): 대략적 시간대 + 선후 위상차 Δθ = ω(t2 - t1) 보존!
    """

    def __init__(self, wave_dim: int = 256, max_time: int = 512, seed: int = 42) -> None:
        self.wave_dim = int(wave_dim)
        self.max_time = int(max_time)
        self.encoder = JamoPhaseWaveEncoder(wave_dim=wave_dim, seed=seed)
        rng = np.random.default_rng(seed + 313)
        # 다중 스케일(웨이브렛) 로그 주파수 ω_k: 저주파(전역 선후) + 고주파(정밀 시점 t 분리)!
        self.omegas = np.exp(rng.uniform(math.log(0.015), math.log(0.45), size=wave_dim)).astype(np.float32)
        # 시점별 상태 복원용 복소 시간-파동장 & 엔티티 최종 타임스탬프 위상 도장
        self.time_field = np.zeros(wave_dim, dtype=np.complex64)
        self.order_field = np.zeros(wave_dim, dtype=np.complex64)
        self.events_written: int = 0
        self.latest_tick: int = 0

    def time_carrier(self, t: int) -> np.ndarray:
        """시각 t의 해마 시간 세포 반송파 e^{i ω t} (단위 원 복소수)."""
        phi = self.omegas * float(t)
        return (np.cos(phi) + 1j * np.sin(phi)).astype(np.complex64)

    def write_event(
        self,
        t: int,
        scope_key: np.ndarray,
        entity_key: np.ndarray,
        value_wave: np.ndarray,
        compress_bits: int = 4,
        compander: Optional[DolbyCompander] = None,
    ) -> None:
        self.latest_tick = max(self.latest_tick, int(t))
        k_se = self.encoder.bind_keys(scope_key, entity_key)
        k_t = self.time_carrier(t)
        w_use = value_wave
        if compander is not None and compress_bits < 16:
            w_use = compander.quantize_dequantize_complex(w_use, bits=compress_bits, use_companding=True)
            w_use = w_use / (float(np.sqrt(np.sum(np.abs(w_use) ** 2))) + 1e-8)
        # 1) 시점-개체-값 삼중 결합: 크로노브레이크(특정 시점 t의 과거 상태 조회!)
        self.time_field = self.time_field + (k_se * k_t * w_use).astype(np.complex64)
        # 2) 사건 선후 위상 도장: 개체 반송파에 시간 위상 e^{iωt} 자체를 기록!
        self.order_field = self.order_field + (k_se * k_t / math.sqrt(float(self.wave_dim))).astype(np.complex64)
        self.events_written += 1

    def query_at_time(
        self,
        t_query: int,
        scope_key: np.ndarray,
        entity_key: np.ndarray,
        value_basis: np.ndarray,
        window_radius: int = 0,
    ) -> Tuple[np.ndarray, float]:
        """크로노브레이크 조회: 과거 시점 t_query(또는 시간 창) 당시의 상태 파동 역분리."""
        k_se = self.encoder.bind_keys(scope_key, entity_key)
        if window_radius <= 0:
            k_t = self.time_carrier(t_query)
            unb = np.conj(k_se * k_t) * self.time_field
        else:
            acc = np.zeros(self.wave_dim, dtype=np.complex64)
            for dt in range(-window_radius, window_radius + 1):
                tt = max(0, t_query + dt)
                w_g = math.exp(-0.5 * (dt / max(1.0, window_radius / 2.0)) ** 2)
                acc = acc + float(w_g) * (np.conj(k_se * self.time_carrier(tt)) * self.time_field)
            unb = acc
        scores = np.real(np.conj(value_basis) @ unb).astype(np.float32)
        return scores, float(np.max(scores)) if scores.size > 0 else 0.0

    def estimate_event_time(self, scope_key: np.ndarray, entity_key: np.ndarray, t_max: Optional[int] = None) -> int:
        """시간 세포 위상 공명으로 특정 사건이 언제 발생했는지 O(T) 매칭 필터 복원 (선후 판별용!)."""
        k_se = self.encoder.bind_keys(scope_key, entity_key)
        unb = np.conj(k_se) * self.order_field
        upper = int(t_max) if t_max is not None else max(1, self.latest_tick + 1)
        ts = np.arange(0, upper + 1, dtype=np.float32)[:, None]  # (T, 1)
        phi = ts * self.omegas[None, :]  # (T, D)
        # Re( Σ_d exp(-i ω_d t) * unb_d ) = cos(phi)@unb.real + sin(phi)@unb.imag
        corr = np.cos(phi) @ unb.real + np.sin(phi) @ unb.imag
        return int(np.argmax(corr))

    def memory_bytes(self) -> int:
        # 고정 크기 2개 복소 파동장 (시간이 1,000턴 흘러도 O(1) 상수 크기!)
        return int(self.wave_dim * 8 * 2)


@dataclass
class CompactEventRecord:
    """게임 리플레이/MIDI 방식 초경량 이벤트 변수 1건 (~10바이트 수준!)."""

    t: int
    op: str          # "fact", "update", "cancel", "link", "unlink"
    scope: str
    ent_a: str
    ent_b_or_loc: str


class DeterministicReplayEngine:
    """결정론적 리플레이 엔진 (MIDI/스타크래프트 방식): 이벤트 로그 + 고정 Prim/규칙 엔진으로 임의 시점 & 파생 다중 홉 재구현!

    - 장점: 극소 용량(~10B/event), 임의 시점 t 크로노브레이크, 미저장 파생 5홉 추론, 패킷 손상 100% 복원!
    - 단점(영상 핵심 경고!): `patch_drift_rate > 0` (로직/가중치 패치 드리프트) 시 리플레이가 어긋남(Desync)!
    """

    def __init__(self, patch_drift_rate: float = 0.0, seed: int = 42) -> None:
        self.events: List[CompactEventRecord] = []
        self.patch_drift_rate = float(patch_drift_rate)
        self.seed = int(seed)

    def record(self, ev: CompactEventRecord) -> None:
        self.events.append(ev)

    def replay_state(self, up_to_t: Optional[int] = None) -> Tuple[Dict[Tuple[str, str], str], Dict[str, List[str]]]:
        """시점 t=0부터 up_to_t까지 고정 규칙을 결정론적으로 재연산해 상태표 + 긍정 연결 그래프 복원."""
        rng = np.random.default_rng(self.seed + 991)
        state: Dict[Tuple[str, str], str] = {}
        dest_state: Dict[Tuple[str, str], str] = {}
        adj: Dict[str, set] = {}

        for ev in self.events:
            if up_to_t is not None and ev.t > up_to_t:
                break
            # 패치 드리프트(Desync) 시뮬레이션: 규칙 엔진이 바뀌어 일부 이벤트 해석이 어긋남!
            if self.patch_drift_rate > 0.0 and float(rng.random()) < self.patch_drift_rate:
                continue

            key = (ev.scope, ev.ent_a)
            if ev.op == "fact":
                state[key] = ev.ent_b_or_loc
            elif ev.op == "dest":
                dest_state[key] = ev.ent_b_or_loc
            elif ev.op == "update":
                state[key] = ev.ent_b_or_loc
            elif ev.op == "cancel":
                state.pop(key, None)
            elif ev.op == "link":
                adj.setdefault(ev.ent_a, set()).add(ev.ent_b_or_loc)
                adj.setdefault(ev.ent_b_or_loc, set()).add(ev.ent_a)
            elif ev.op == "unlink":
                adj.setdefault(ev.ent_a, set()).discard(ev.ent_b_or_loc)
                adj.setdefault(ev.ent_b_or_loc, set()).discard(ev.ent_a)

        # dest_state는 별도 표기('__dest__')로 함께 전달
        for k, v in dest_state.items():
            state[(f"__dest__::{k[0]}", k[1])] = v
        return state, {k: sorted(v) for k, v in adj.items()}

    def prim_expand_and_query(
        self,
        scope: str,
        start_ent: str,
        up_to_t: Optional[int] = None,
    ) -> Tuple[Optional[str], Dict[str, float]]:
        """Prim '확장하는 섬(Expanding Island)' + 오일러 차수(홀수점) 검증 기반 결정론적 다중 홉 질의!"""
        state, adj = self.replay_state(up_to_t=up_to_t)
        # 1) Prim Expanding Island (사이클 자동 차단, 임의 홉 1~20홉 완전 무손실!)
        visited = {start_ent}
        frontier = [start_ent]
        hops_expanded = 0
        while frontier:
            nxt: List[str] = []
            for u in frontier:
                for v in adj.get(u, []):
                    if v not in visited:
                        visited.add(v)
                        nxt.append(v)
            if nxt:
                hops_expanded += 1
            frontier = nxt

        # 2) 오일러 위상 차수 진단 (섬 내부 노드들의 차수 및 홀수점 개수 검사!)
        degrees = [len([v for v in adj.get(u, []) if v in visited]) for u in visited]
        odd_vertices = sum(1 for d in degrees if d % 2 == 1)

        # 3) 섬 안에 편입된 종착점('__dest__')이 있으면 추이 이동 적용, 단절됐으면 출발점 기본 위치 유지!
        derived_loc: Optional[str] = None
        for u in sorted(visited):
            d_loc = state.get((f"__dest__::{scope}", u))
            if d_loc is not None:
                derived_loc = d_loc
                break
        if derived_loc is None:
            derived_loc = state.get((scope, start_ent))

        meta = {
            "island_size": float(len(visited)),
            "hops_expanded": float(hops_expanded),
            "odd_vertices": float(odd_vertices),
            "euler_path_valid": float(odd_vertices in (0, 2) and len(visited) > 1),
        }
        return derived_loc, meta

    def memory_bytes(self) -> int:
        # 이벤트당 압축 레코드 ~12바이트 (t:2B, op:1B, scope:1B, ent_a:4B, ent_b/loc:4B)
        return int(len(self.events) * 12)


class HybridChronobreakMemory:
    """하이브리드 기억고: 상태저장 I-Frame(AcousticWave+Dolby) + 시간위상(e^{iωt}) + 결정론 리플레이(P-Frame) + 신뢰도 교체기!

    운용 모드(`mode`):
      - `L1_state`: 순수 상태 저장 (`AcousticWave v5.6`)
      - `L2_compand`: 상태 저장 + 돌비 μ-법칙 컴팬딩
      - `L3_timewave`: 상태 저장 + 해마 시간 세포 위상 e^{iωt}
      - `L4_detreplay`: 순수 결정론 이벤트 리플레이 (`Prim + Euler`)
      - `MS_state_sub_replay`: 메인=상태저장, 서브=저신뢰도 시 결정론 리플레이
      - `MS_replay_sub_state`: 메인=결정론 리플레이, 서브=Self 불일치 시 상태저장 복구
      - `H1_unified_switcher`: 전 모듈 통합 + 신뢰도 게이트 + Self 패치-드리프트 교차 검증 스위처!
    """

    def __init__(
        self,
        locations: Sequence[str],
        mode: str = "H1_unified_switcher",
        wave_dim: int = 256,
        quant_bits: int = 4,
        packet_damage_rate: float = 0.0,
        patch_drift_rate: float = 0.0,
        seed: int = 42,
    ) -> None:
        self.locations = list(locations)
        self.loc_to_id = {c: i for i, c in enumerate(self.locations)}
        self.mode = mode
        self.quant_bits = int(quant_bits)
        self.packet_damage_rate = float(packet_damage_rate)
        self.rng = np.random.default_rng(seed + 555)

        self.bank = AcousticWaveEpisodicBank(wave_dim=wave_dim, n_active_buckets=16, snr_freeze_thresh=0.45, seed=seed)
        self.compander = DolbyCompander(mu=15.0)
        self.time_bank = TemporalPhaseWaveletBank(wave_dim=wave_dim, seed=seed)
        self.replayer = DeterministicReplayEngine(patch_drift_rate=patch_drift_rate, seed=seed)

        self.v_basis = np.stack([self.bank.encoder.encode_value_wave(c) for c in self.locations], axis=0)
        self._scope_cache: Dict[str, np.ndarray] = {}
        self._ent_cache: Dict[str, np.ndarray] = {}
        self.tick = 0
        # 통계: 스위처가 상태저장 vs 결정론 리플레이를 몇 번 선택했는지 기록
        self.switch_counts = {"state": 0, "time": 0, "replay": 0, "patch_fallback": 0}

    def _k_scope(self, sc: str) -> np.ndarray:
        if sc not in self._scope_cache:
            self._scope_cache[sc] = self.bank.encoder.encode_word_unit_key(f"SC::{sc}")
        return self._scope_cache[sc]

    def _k_ent(self, ent: str) -> np.ndarray:
        if ent not in self._ent_cache:
            self._ent_cache[ent] = self.bank.encoder.encode_word_unit_key(ent)
        return self._ent_cache[ent]

    def _prepare_value_wave(self, loc: str) -> np.ndarray:
        w = self.v_basis[self.loc_to_id[loc]].copy()
        use_comp = self.mode in ("L2_compand", "H1_unified_switcher")
        if self.quant_bits < 4:
            w = self.compander.quantize_dequantize_complex(w, bits=self.quant_bits, use_companding=use_comp)
            w = w / (float(np.sqrt(np.sum(np.abs(w) ** 2))) + 1e-8)
        # 패킷 손상(극한 잡음/일부 소실) 시뮬레이션
        if self.packet_damage_rate > 0.0 and float(self.rng.random()) < self.packet_damage_rate:
            # 80% 주파수 빈이 손상된 강한 간섭 잡음
            noise = (self.rng.normal(0, 1.0, size=w.shape) + 1j * self.rng.normal(0, 1.0, size=w.shape)).astype(np.complex64)
            noise /= float(np.sqrt(np.sum(np.abs(noise) ** 2))) + 1e-8
            w = (0.15 * w + 0.85 * noise).astype(np.complex64)
        return w

    def ingest_event(
        self,
        op: str,
        scope: str,
        ent_a: str,
        ent_b_or_loc: str = "",
        salience: float = 1.0,
    ) -> None:
        """단일 스트림 이벤트(fact, update, cancel, dest, link, unlink, chatter) 수신 및 모드별 기록."""
        self.tick += 1
        if op == "chatter":
            # MP3 SMR 게이트에 넘겨 잡담 0비트 차단!
            self.bank.codec.encode_packet(
                np.ones(self.bank.wave_dim, dtype=np.complex64) / math.sqrt(float(self.bank.wave_dim)),
                salience=0.1,
                force_keep=False,
            )
            return

        # 1) 결정론 이벤트 로그 기록 (L4 / 하이브리드 모드)
        if self.mode in ("L4_detreplay", "MS_state_sub_replay", "MS_replay_sub_state", "H1_unified_switcher"):
            self.replayer.record(CompactEventRecord(self.tick, op, scope, ent_a, ent_b_or_loc))

        # 2) 상태 저장 I-Frame 기록 (L1/L2/L3/하이브리드 모드; link/unlink/dest는 관계 규칙이므로 직접 상태 슬롯에는 fact/update/cancel만 기록!)
        if self.mode != "L4_detreplay" and op in ("fact", "update", "cancel"):
            ks, ke = self._k_scope(scope), self._k_ent(ent_a)
            if op == "cancel":
                self.bank.anc_cancel(ks, ke, value_basis=self.v_basis)
            elif op == "update":
                w = self._prepare_value_wave(ent_b_or_loc)
                self.bank.anc_update(ks, ke, w, value_basis=self.v_basis, salience=max(1.2, salience), compress_mp3=True)
                if self.mode in ("L3_timewave", "H1_unified_switcher"):
                    self.time_bank.write_event(self.tick, ks, ke, w, compress_bits=self.quant_bits, compander=self.compander)
            elif op == "fact":
                w = self._prepare_value_wave(ent_b_or_loc)
                self.bank.write_fact(ks, ke, w, salience=salience, force_keep=True, compress_mp3=True)
                if self.mode in ("L3_timewave", "H1_unified_switcher"):
                    self.time_bank.write_event(self.tick, ks, ke, w, compress_bits=self.quant_bits, compander=self.compander)

    def _query_state_conf(self, scope: str, ent: str) -> Tuple[int, float, float]:
        """1층 상태 저장 조회 -> (예측 클래스, Top1 공명, Top1-Top2 마진 신뢰도)."""
        scores, top1 = self.bank.query_scores(self._k_scope(scope), self._k_ent(ent), self.v_basis)
        order = np.argsort(scores)
        best = int(order[-1])
        margin = float(scores[order[-1]] - scores[order[-2]]) if len(order) >= 2 else float(top1)
        return best, float(top1), margin

    def query_fact(
        self,
        scope: str,
        ent: str,
        at_time: Optional[int] = None,
        allow_multihop: bool = False,
    ) -> int:
        """질의 유형(일반/파생 다중 홉/크로노브레이크 과거 시점 t)에 따라 모드별 인출 및 신뢰도 스위칭 수행."""
        # 1) 순수 결정론 리플레이 모드
        if self.mode == "L4_detreplay":
            self.switch_counts["replay"] += 1
            loc, _ = self.replayer.prim_expand_and_query(scope, ent, up_to_t=at_time)
            return self.loc_to_id[loc] if loc in self.loc_to_id else 0

        # 2) 순수 상태 / 컴팬딩 모드
        if self.mode in ("L1_state", "L2_compand"):
            self.switch_counts["state"] += 1
            best, _, _ = self._query_state_conf(scope, ent)
            return best

        # 3) 시간위상 모드 (과거 시점 t 질의는 시간 세포 위상 e^{iωt}로 직접 역분리!)
        if self.mode == "L3_timewave":
            if at_time is not None:
                self.switch_counts["time"] += 1
                sc, _ = self.time_bank.query_at_time(at_time, self._k_scope(scope), self._k_ent(ent), self.v_basis)
                return int(np.argmax(sc))
            self.switch_counts["state"] += 1
            best, _, _ = self._query_state_conf(scope, ent)
            return best

        # 4) Main=상태저장 / Sub=결정론 리플레이
        if self.mode == "MS_state_sub_replay":
            best_s, top1, margin = self._query_state_conf(scope, ent)
            if at_time is None and (not allow_multihop) and top1 >= 0.55 and margin >= 0.25:
                self.switch_counts["state"] += 1
                return best_s
            self.switch_counts["replay"] += 1
            loc, _ = self.replayer.prim_expand_and_query(scope, ent, up_to_t=at_time)
            return self.loc_to_id[loc] if loc in self.loc_to_id else best_s

        # 5) Main=결정론 리플레이 / Sub=상태저장 (리플레이가 비었거나 패치 드리프트로 모순 시 상태저장 복구)
        if self.mode == "MS_replay_sub_state":
            loc, _ = self.replayer.prim_expand_and_query(scope, ent, up_to_t=at_time)
            if loc in self.loc_to_id:
                self.switch_counts["replay"] += 1
                return self.loc_to_id[loc]
            self.switch_counts["state"] += 1
            best_s, _, _ = self._query_state_conf(scope, ent)
            return best_s

        # 6) H1_unified_switcher: 신뢰도 게이트 + 시간위상 크로노브레이크 + Self 패치-드리프트 교차 검증 스위처!
        best_s, top1_s, margin_s = self._query_state_conf(scope, ent)
        # (a) 과거 시점 t 크로노브레이크 질의: 시간위상 파동(고신뢰) 우선 -> 저신뢰/누락 시 결정론 리플레이!
        if at_time is not None:
            sc_t, top1_t = self.time_bank.query_at_time(at_time, self._k_scope(scope), self._k_ent(ent), self.v_basis)
            ord_t = np.argsort(sc_t)
            mar_t = float(sc_t[ord_t[-1]] - sc_t[ord_t[-2]])
            if top1_t >= 0.45 and mar_t >= 0.20:
                self.switch_counts["time"] += 1
                return int(ord_t[-1])
            self.switch_counts["replay"] += 1
            loc, _ = self.replayer.prim_expand_and_query(scope, ent, up_to_t=at_time)
            return self.loc_to_id[loc] if loc in self.loc_to_id else int(ord_t[-1])

        # (b) 파생 다중 홉 질의: Prim 확장 섬 결정론 리플레이 호출 (단, 확장 홉이 0이고 상태저장이 초고신뢰면 패치 드리프트 방어!)
        if allow_multihop:
            loc, meta = self.replayer.prim_expand_and_query(scope, ent, up_to_t=None)
            if meta["hops_expanded"] > 0 and loc in self.loc_to_id:
                self.switch_counts["replay"] += 1
                return self.loc_to_id[loc]
            if top1_s >= 0.60 and margin_s >= 0.30:
                self.switch_counts["patch_fallback"] += 1
                return best_s
            self.switch_counts["replay"] += 1
            return self.loc_to_id[loc] if loc in self.loc_to_id else best_s

        # (c) 일반 사실/수정 질의: 1층 상태 스냅샷이 고신뢰(Self 패치 무관!)이면 O(1) 즉시 반환;
        #     패킷 손상으로 신뢰도 급락 시에만 2층 결정론 리플레이로 자가 치유 복구!
        if top1_s >= 0.55 and margin_s >= 0.25:
            self.switch_counts["state"] += 1
            return best_s
        loc, _ = self.replayer.prim_expand_and_query(scope, ent, up_to_t=None)
        if loc in self.loc_to_id:
            self.switch_counts["replay"] += 1
            return self.loc_to_id[loc]
        self.switch_counts["state"] += 1
        return best_s

    def query_which_later(self, scope: str, ent1: str, ent2: str) -> int:
        """시간축 선후 판별 질의: ent1과 ent2 중 시간상 더 나중에 기록된 쪽 반환 (0 또는 1)."""
        if self.mode in ("L3_timewave", "H1_unified_switcher"):
            t1 = self.time_bank.estimate_event_time(self._k_scope(scope), self._k_ent(ent1))
            t2 = self.time_bank.estimate_event_time(self._k_scope(scope), self._k_ent(ent2))
            if t1 != t2:
                return 0 if t1 > t2 else 1
        if self.mode in ("L4_detreplay", "MS_state_sub_replay", "MS_replay_sub_state", "H1_unified_switcher"):
            last_t = {}
            for ev in self.replayer.events:
                if ev.scope == scope and ev.op in ("fact", "update"):
                    last_t[ev.ent_a] = ev.t
            return 0 if last_t.get(ent1, -1) > last_t.get(ent2, -1) else 1
        return 0  # 시간축이 없는 L1/L2는 선후 판별 불가 -> 기본값

    def total_memory_bytes(self) -> int:
        st_b = int(self.bank.memory_stats()["mp3_packets_bytes"])
        tb_b = self.time_bank.memory_bytes() if self.mode in ("L3_timewave", "H1_unified_switcher") else 0
        rp_b = self.replayer.memory_bytes() if self.mode in ("L4_detreplay", "MS_state_sub_replay", "MS_replay_sub_state", "H1_unified_switcher") else 0
        if self.mode == "L4_detreplay":
            return rp_b
        return st_b + tb_b + rp_b
