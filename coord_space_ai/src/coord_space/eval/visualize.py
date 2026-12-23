"""3D 분자 좌표계 및 3면도(정면 XY · 측면 ZY · 상면 XZ) 시각화 모듈 (v1.1).

- render_three_view_ascii: 순수 Python(로컬 PC 즉시 실행 가능) 3면도 ASCII 투영 (Phase 4 초석).
- plot_3d_and_three_views: Colab에서 고정 Self(나) 앵커(별표), 3D 방향축(orient),
  원자가 포화 희소 결합, 180도 스핀 반전(보라 테두리)을 한 장에 저장.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence


def render_three_view_ascii(
    positions: Sequence[Sequence[float]],
    labels: Optional[Sequence[str]] = None,
    bounds: float = 20.0,
    grid_size: int = 10,
) -> str:
    """20x20x20 좌표계의 입자들을 정면(XY)·측면(ZY)·상면(XZ) 3면도 ASCII 문자열로 변환한다."""
    def _empty():
        return [["." for _ in range(grid_size)] for _ in range(grid_size)]

    xy = _empty()  # 정면: x(가로), y(세로, 위가 큼)
    zy = _empty()  # 측면: z(가로), y(세로, 위가 큼)
    xz = _empty()  # 상면: x(가로), z(세로)

    def _idx(val: float) -> int:
        return max(0, min(grid_size - 1, int((val / max(1e-6, bounds)) * grid_size)))

    for i, pos in enumerate(positions):
        x, y, z = float(pos[0]), float(pos[1]), float(pos[2])
        ch = labels[i][0] if (labels and i < len(labels) and labels[i]) else str(i % 10)
        ix, iy, iz = _idx(x), _idx(y), _idx(z)
        xy[grid_size - 1 - iy][ix] = ch
        zy[grid_size - 1 - iy][iz] = ch
        xz[grid_size - 1 - iz][ix] = ch

    w = grid_size * 2 - 1
    header = f"{'정면 (XY)':<{w}}   |   {'측면 (ZY)':<{w}}   |   {'상면 (XZ)':<{w}}"
    lines = [header, "-" * len(header)]
    for r in range(grid_size):
        row_xy = " ".join(xy[r])
        row_zy = " ".join(zy[r])
        row_xz = " ".join(xz[r])
        lines.append(f"{row_xy}   |   {row_zy}   |   {row_xz}")
    return "\n".join(lines)


def plot_3d_and_three_views(
    snapshot: Dict[str, object],
    token_labels: Optional[Sequence[str]] = None,
    title: str = "coord-space-ai v2.2 (20x20x20)",
    save_path: Optional[Path] = None,
    bond_threshold: float = 0.15,
) -> None:
    """Colab/Matplotlib 환경에서 고정 Self 앵커 · 3D 방향축 · 희소 결합 + 3면도(XY/ZY/XZ)를 저장한다."""
    import matplotlib.pyplot as plt

    positions: List[List[float]] = snapshot["pos"]  # type: ignore[assignment]
    orients: Optional[List[List[float]]] = snapshot.get("orient")  # type: ignore[assignment]
    intensities: List[float] = snapshot["intensity"]  # type: ignore[assignment]
    charges: List[float] = snapshot["charge"]  # type: ignore[assignment]
    bonds: List[List[float]] = snapshot["bonds"]  # type: ignore[assignment]
    qmask: List[float] = snapshot.get("query_mask", [0.0] * len(positions))  # type: ignore[assignment]
    smask: List[bool] = snapshot.get("self_mask", [False] * len(positions))  # type: ignore[assignment]
    p_vs_self: Optional[List[float]] = snapshot.get("phase_vs_self")  # type: ignore[assignment]
    bounds = float(snapshot.get("bounds", 20.0))

    fig = plt.figure(figsize=(14, 10))
    ax3d = fig.add_subplot(2, 2, 1, projection="3d")
    ax_xy = fig.add_subplot(2, 2, 2)
    ax_zy = fig.add_subplot(2, 2, 3)
    ax_xz = fig.add_subplot(2, 2, 4)

    n = len(positions)
    arrow_len = 1.2

    for i in range(n):
        x, y, z = positions[i]
        is_self = bool(smask[i]) if i < len(smask) else False
        is_query = (qmask[i] > 0.5) if i < len(qmask) else False
        is_flipped = (p_vs_self is not None and i < len(p_vs_self) and p_vs_self[i] < -0.3)

        if is_self:
            color = "limegreen"
            marker = "*"
            size = 260.0
            edge = "darkgreen"
            lw = 1.8
            tag = "SELF"
        else:
            color = "crimson" if charges[i] >= 0 else "royalblue"
            marker = "o"
            size = 45.0 + 135.0 * max(0.05, intensities[i])
            if is_query:
                edge, lw = "gold", 2.2
            elif is_flipped:
                edge, lw = "darkviolet", 1.8
            else:
                edge, lw = "black", 0.6
            tag = f"#{i}" if not token_labels else f"{i}"

        ax3d.scatter(x, y, z, c=color, s=size, marker=marker, edgecolors=edge, linewidths=lw)
        ax3d.text(x, y, z + 0.45, tag, fontsize=8, fontweight="bold" if is_self else "normal")
        ax_xy.scatter(x, y, c=color, s=size * 0.8, marker=marker, edgecolors=edge, linewidths=lw)
        ax_zy.scatter(z, y, c=color, s=size * 0.8, marker=marker, edgecolors=edge, linewidths=lw)
        ax_xz.scatter(x, z, c=color, s=size * 0.8, marker=marker, edgecolors=edge, linewidths=lw)

        # p-오비탈 3D 방향축 미니 화살표 (3면도 투영에 표시)
        if orients is not None and i < len(orients):
            ox, oy, oz = orients[i]
            ax_xy.plot([x, x + ox * arrow_len], [y, y + oy * arrow_len], color=edge, lw=0.9, alpha=0.75)
            ax_zy.plot([z, z + oz * arrow_len], [y, y + oy * arrow_len], color=edge, lw=0.9, alpha=0.75)
            ax_xz.plot([x, x + ox * arrow_len], [z, z + oz * arrow_len], color=edge, lw=0.9, alpha=0.75)

    for i in range(n):
        for j in range(i + 1, n):
            b = bonds[i][j]
            if b >= bond_threshold:
                p1, p2 = positions[i], positions[j]
                alpha = min(0.95, max(0.25, b))
                col = "seagreen" if (smask[i] or smask[j]) else "gray"
                ax3d.plot([p1[0], p2[0]], [p1[1], p2[1]], [p1[2], p2[2]], color=col, alpha=alpha, lw=1.3)
                ax_xy.plot([p1[0], p2[0]], [p1[1], p2[1]], color=col, alpha=alpha, lw=1.1)
                ax_zy.plot([p1[2], p2[2]], [p1[1], p2[1]], color=col, alpha=alpha, lw=1.1)
                ax_xz.plot([p1[0], p2[0]], [p1[2], p2[2]], color=col, alpha=alpha, lw=1.1)

    ax3d.set_xlim(0, bounds); ax3d.set_ylim(0, bounds); ax3d.set_zlim(0, bounds)
    ax3d.set_xlabel("X"); ax3d.set_ylabel("Y"); ax3d.set_zlabel("Z")
    ax3d.set_title("3D Molecular Assembly (Star=SELF, Purple=180deg Flip)")

    for ax, xl, yl, ttl in [
        (ax_xy, "X", "Y", "Front View (XY)"),
        (ax_zy, "Z", "Y", "Side View (ZY)"),
        (ax_xz, "X", "Z", "Top View (XZ)"),
    ]:
        ax.set_xlim(0, bounds); ax.set_ylim(0, bounds)
        ax.set_xlabel(xl); ax.set_ylabel(yl); ax.set_title(ttl)
        ax.grid(True, linestyle=":", alpha=0.5)

    mean_int = snapshot.get("mean_ext_intensity")
    mean_b = snapshot.get("mean_bonds_per_atom")
    sub_info = ""
    if mean_int is not None and mean_b is not None:
        sub_info = f" | ext_intensity={mean_int:.2f}, sparse_bonds/atom={mean_b:.2f}"
    fig.suptitle(f"{title}{sub_info}", fontsize=13)
    plt.tight_layout()
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150)
    plt.show()
    plt.close(fig)


def plot_phase4_triplane_comparison(
    vision_snapshot: Dict[str, object],
    title: str = "Helix v4.0 Phase 4 — Bidirectional 3-View Resolution Transform",
    save_path: Optional[Path] = None,
) -> None:
    """Phase 4 양방향 3면도 비교 시각화 (4행 x 3열: 입력 / 정답 미래 / Helix 미래 / 상면(XZ) 가림 복원)."""
    import matplotlib.pyplot as plt
    import numpy as np

    def _to_rgb(plane_4gg) -> "np.ndarray":
        # 4채널 [Q=금색/빨강, S=파랑, C=초록, M=보라]을 선명한 RGB 도트 이미지로 합성
        arr = np.clip(np.asarray(plane_4gg, dtype=np.float32), 0.0, 1.0)  # (4, G, G)
        G = arr.shape[1]
        rgb = np.ones((G, G, 3), dtype=np.float32) * 0.96  # 밝은 도트 캔버스
        colors = [
            np.array([0.92, 0.18, 0.15]),  # Q-block: 빨강
            np.array([0.15, 0.42, 0.85]),  # Support: 파랑
            np.array([0.14, 0.68, 0.34]),  # Container: 초록
            np.array([0.62, 0.22, 0.78]),  # Mover: 보라
        ]
        for ch in range(min(4, arr.shape[0])):
            w = arr[ch][..., None]
            rgb = rgb * (1.0 - 0.85 * w) + colors[ch] * (0.85 * w)
        return np.clip(rgb, 0.0, 1.0)

    rows_data = [
        ("1. Input Init (XY/ZY/XZ)", vision_snapshot["init_target"]),
        ("2. Ground-Truth Future", vision_snapshot["true_future"]),
        ("3. Helix v4.0 Pred Future", vision_snapshot["pred_future"]),
        ("4. D17 Occluded XZ -> Pred Future", vision_snapshot["pred_missing_xz_future"]),
    ]
    plane_names = ["Front (XY)", "Side (ZY)", "Top (XZ)"]

    fig, axes = plt.subplots(4, 3, figsize=(10.5, 12.5))
    for r_idx, (row_lbl, views_3x4) in enumerate(rows_data):
        for p_idx in range(3):
            ax = axes[r_idx, p_idx]
            img = _to_rgb(views_3x4[p_idx])
            ax.imshow(img, origin="lower", interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if r_idx == 0:
                ax.set_title(plane_names[p_idx], fontsize=11, fontweight="bold")
            if p_idx == 0:
                ax.set_ylabel(row_lbl, fontsize=9.5, fontweight="bold")
            if r_idx == 3 and p_idx == 2:
                # 가려졌던 상면(XZ) 복원 강조 테두리
                for sp in ax.spines.values():
                    sp.set_edgecolor("crimson")
                    sp.set_linewidth(2.5)

    meta = vision_snapshot.get("meta_str", "")
    fig.suptitle(f"{title}\n{meta}\n[Red=Q-Block, Blue=Support, Green=Container, Purple=Mover]", fontsize=11)
    plt.tight_layout()
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150)
    plt.show()
    plt.close(fig)


def plot_phase4_5_memory_dashboard(
    ablation_report: Dict[str, object],
    title: str = "Helix v4.5 (Phase 4.5-A) — Zero-Backprop One-Shot Hippocampal Memory",
    save_path: Optional[Path] = None,
) -> None:
    """Phase 4.5-A 해마 원샷 기억 2x2 대시보드 시각화 (0-역전파 76턴 스트림 + 비트 초압축 + 잡음 차단)."""
    import matplotlib.pyplot as plt
    import numpy as np

    stream_abl: Dict[str, Dict[str, object]] = ablation_report.get("oneshot_stream_ablation", {})  # type: ignore[assignment]
    if not stream_abl:
        return

    full_b = int(stream_abl.get("helix_v4_5_full", {}).get("bits_per_episode", 143))
    ver_str = str(ablation_report.get("version", "v4.5"))
    attn_free = bool(ablation_report.get("attention_free", False))
    if ver_str.startswith("v5.") or attn_free:
        full_lbl = f"Helix {ver_str.split('-')[0]}\n(0% Attn {full_b}b)"
    else:
        full_lbl = f"Helix v4.5\n(Full {full_b}b)"
    order = [
        ("helix_v4_5_full", full_lbl),
        ("ablate_dense_uncomp", "Helix\n(Dense 4096b)"),
        ("trained_no_vq_mem", "Helix\n(No VQ)"),
        ("ablate_no_scope_tag", "No Scope\n(D22 OFF)"),
        ("ablate_no_cancel_recon", "No Cancel\n(D188/190 OFF)"),
        ("ablate_no_promote_gate", "No Promote\n(LSM OFF)"),
        ("tf_dense_cache", "TF +\nDenseCache"),
        ("tf_no_memory", "TF\n(No Mem)"),
        ("ablate_no_hippocampus", "Helix\n(Hippo OFF)"),
    ]
    present = [(k, lbl) for k, lbl in order if k in stream_abl]
    if not present:
        return

    labels = [lbl for _, lbl in present]
    x = np.arange(len(present))
    overall = [float(stream_abl[k].get("overall_oneshot_acc", 0.0)) for k, _ in present]
    basic = [float(stream_abl[k].get("basic_oneshot_acc", 0.0)) for k, _ in present]
    scope = [float(stream_abl[k].get("scope_isolation_acc", 0.0)) for k, _ in present]
    update = [float(stream_abl[k].get("rule_update_acc", 0.0)) for k, _ in present]
    bits = [float(stream_abl[k].get("bits_per_episode", 0.0)) for k, _ in present]
    nrej = [float(stream_abl[k].get("noise_rejection_rate", 0.0)) for k, _ in present]

    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    # 1) 전체 0-역전파 원샷 정확도 비교
    ax0 = axes[0, 0]
    bar_colors = ["#1f77b4" if k == "helix_v4_5_full" else ("#2ca02c" if k == "ablate_dense_uncomp" else ("#d62728" if "tf_" in k else "#7f7f7f")) for k, _ in present]
    bars = ax0.bar(x, overall, color=bar_colors, alpha=0.9)
    ax0.axhline(0.125, color="black", linestyle="--", lw=1.0, label="Chance (1/8 = 12.5%)")
    ax0.set_ylim(0.0, 1.08)
    ax0.set_xticks(x)
    ax0.set_xticklabels(labels, fontsize=8)
    ax0.set_ylabel("Accuracy")
    ax0.set_title("1. Overall Zero-Backprop 1-Shot Acc (84 Turns, Cap=32)")
    ax0.legend(loc="upper right", fontsize=8)
    ax0.grid(axis="y", linestyle=":", alpha=0.5)
    for b, val in zip(bars, overall):
        ax0.text(b.get_x() + b.get_width() / 2.0, val + 0.02, f"{val:.2f}", ha="center", va="bottom", fontsize=8, fontweight="bold")

    # 2) 3대 인지 기억 세부 분해 (Basic 1-Shot / D22 Scope / D188-D190 Update)
    ax1 = axes[0, 1]
    w = 0.26
    ax1.bar(x - w, basic, width=w, label="Basic 1-Shot", color="#4c78a8")
    ax1.bar(x, scope, width=w, label="D22 Scope Isolation", color="#f58518")
    ax1.bar(x + w, update, width=w, label="D188/190 Rule Update", color="#54a24b")
    ax1.set_ylim(0.0, 1.08)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8)
    ax1.set_ylabel("Accuracy")
    ax1.set_title("2. Cognitive Memory Breakdown (Novel Unseen Entities)")
    ax1.legend(loc="upper right", fontsize=8)
    ax1.grid(axis="y", linestyle=":", alpha=0.5)

    # 3) 바이오넷 E 10 초압축 저장량 비교 (bits/episode, 로그 축)
    ax2 = axes[1, 0]
    mem_keys = [(k, lbl, b) for (k, lbl), b in zip(present, bits) if b > 0]
    if mem_keys:
        mx = np.arange(len(mem_keys))
        m_bits = [b for _, _, b in mem_keys]
        m_lbls = [lbl for _, lbl, _ in mem_keys]
        m_cols = ["#1f77b4" if k == "helix_v4_5_full" else ("#d62728" if "tf_" in k else "#8c564b") for k, _, _ in mem_keys]
        mbars = ax2.bar(mx, m_bits, color=m_cols, alpha=0.88)
        ax2.set_yscale("log")
        ax2.set_ylim(50, 12000)
        ax2.set_xticks(mx)
        ax2.set_xticklabels(m_lbls, fontsize=8)
        ax2.set_ylabel("Bits per Episode (log scale)")
        ax2.set_title("3. BatonNet 1/96 DG + 5-bit VQ Memory Compression")
        ax2.grid(axis="y", linestyle=":", alpha=0.5)
        for b, val in zip(mbars, m_bits):
            ax2.text(b.get_x() + b.get_width() / 2.0, val * 1.15, f"{int(val)}b", ha="center", va="bottom", fontsize=8, fontweight="bold")

    # 4) LSM-Tree PromoteScore 잡음 차단율 vs 실제 활성 슬롯 비율
    ax3 = axes[1, 1]
    nbars = ax3.bar(x, nrej, color="#17becf", alpha=0.88)
    ax3.set_ylim(0.0, 1.08)
    ax3.set_xticks(x)
    ax3.set_xticklabels(labels, fontsize=8)
    ax3.set_ylabel("Noise Rejection Rate")
    ax3.set_title("4. LSM-Tree PromoteScore Chatter Filtering (40 Noise Turns)")
    ax3.grid(axis="y", linestyle=":", alpha=0.5)
    for b, val in zip(nbars, nrej):
        ax3.text(b.get_x() + b.get_width() / 2.0, val + 0.02, f"{val:.2f}", ha="center", va="bottom", fontsize=8)

    fig.suptitle(title, fontsize=13, fontweight="bold")
    plt.tight_layout()
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150)
    plt.show()
    plt.close(fig)


def plot_phase4_6_wavefield_dashboard(
    ablation_report: Dict[str, object],
    title: str = "Helix v5.0-WaveField (Phase 4.6) — 0% Attention Pure-Physics vs Transformer",
    save_path: Optional[Path] = None,
) -> None:
    """Phase 4.6 어텐션 0% 순수 파동장·입자물리 코어 4자 정면 대조 & NH 166 물리 장기 기여도 대시보드."""
    import matplotlib.pyplot as plt
    import numpy as np

    tasks_d = ablation_report.get("tasks", {})
    if not isinstance(tasks_d, dict) or not tasks_d:
        return

    task_keys = list(tasks_d.keys())
    has_no_wf = all("helix_v5_no_wavefield" in tasks_d[tk] for tk in task_keys)
    model_order = [
        ("helix_v5_pure_wavefield", "Helix v5.0.1 PurePhys\n(WaveField, 0% Attn)", "#1f77b4"),
        (
            ("helix_v5_no_wavefield", "Helix PurePhys\n(No WaveField, 0% Attn)", "#7f7f7f")
            if has_no_wf
            else ("small_mlp", "SmallMLP\n(Verified Ref)", "#7f7f7f")
        ),
        ("helix_v4_dual_attention", "Helix v4 Dual\n(With Attention)", "#2ca02c"),
        ("small_transformer", "SmallTransformer\n(Verified Ref)", "#d62728"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4))

    # 1) 과제별 4자 정확도 비교
    ax0 = axes[0]
    x = np.arange(len(task_keys))
    w = 0.19
    for idx, (mk, mlbl, col) in enumerate(model_order):
        vals = [float(tasks_d[tk].get(mk, {}).get("test_acc", 0.0)) for tk in task_keys]
        bars = ax0.bar(x + (idx - 1.5) * w, vals, w, label=mlbl, color=col, alpha=0.88)
        for b, v in zip(bars, vals):
            ax0.text(b.get_x() + b.get_width() / 2.0, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    ax0.set_ylim(0.0, 1.08)
    ax0.set_xticks(x)
    ax0.set_xticklabels([tk.upper() for tk in task_keys], fontsize=10, fontweight="bold")
    ax0.set_ylabel("Test Accuracy")
    ax0.set_title("1. Pure-Physics WaveField (0% Attn) vs Dual & Transformer")
    ax0.legend(loc="upper right", fontsize=8)
    ax0.grid(axis="y", linestyle=":", alpha=0.5)

    # 2) 첫 번째 텍스트 과제 NH 166 순수 물리 장기 기여도 (Δacc)
    ax1 = axes[1]
    probe_task = task_keys[0]
    nh = tasks_d[probe_task].get("helix_v5_pure_wavefield", {}).get("nh166_probe", {})
    probes = nh.get("probes", {}) if isinstance(nh, dict) else {}
    if probes:
        p_keys = list(probes.keys())
        p_vals = [float(probes[k]["contribution"]) for k in p_keys]
        p_cols = ["#1f77b4" if v >= 0 else "#d62728" for v in p_vals]
        y_pos = np.arange(len(p_keys))
        ax1.barh(y_pos, p_vals, color=p_cols, alpha=0.88)
        ax1.axvline(0.0, color="black", linewidth=0.9)
        ax1.set_yticks(y_pos)
        ax1.set_yticklabels(p_keys, fontsize=8.5)
        ax1.invert_yaxis()
        ax1.set_xlabel("Accuracy Drop When Removed (Δacc)")
        ax1.set_title(f"2. NH 166 Pure-Physics Organ Contributions ({probe_task.upper()})")
        ax1.grid(axis="x", linestyle=":", alpha=0.5)
        for y, v in zip(y_pos, p_vals):
            ax1.text(v + (0.005 if v >= 0 else -0.005), y, f"{v:+.3f}", va="center", ha="left" if v >= 0 else "right", fontsize=8)

    fig.suptitle(title, fontsize=12.5, fontweight="bold")
    plt.tight_layout()
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150)
    plt.show()
    plt.close(fig)


def plot_phase4_5_ab_comparison(
    ab_report: Dict[str, object],
    title: str = "Helix Phase 4.5-B A/B Comparison: v5.1.1-Memory vs v5.2-CodecMemory (0% Attention)",
    save_path: Optional[Path] = None,
) -> None:
    """선택 A(v5.1.1-Memory) vs 선택 B(v5.2-CodecMemory) 4패널 정면 대조 대시보드."""
    import matplotlib.pyplot as plt
    import numpy as np

    summ = ab_report.get("summary", {})
    variants = ab_report.get("variants", {})
    if not isinstance(summ, dict) or "A_v5_1_1_memory" not in summ or "B_v5_2_codec_memory" not in summ:
        return

    a_s = summ["A_v5_1_1_memory"]
    b_s = summ["B_v5_2_codec_memory"]
    v4_s = summ.get("ref_v4_5_4_dual_attn", {})
    tf_s = summ.get("ref_tf_dense_cache", {})

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.2))

    # 1) 6턴 & 84턴 3대 인지 지표 정면 대조
    ax0 = axes[0, 0]
    metrics = [
        ("6-Turn\nTest", "test_6turn_acc"),
        ("6-Turn\n143b Bank", "bank_6turn_parity_acc"),
        ("84-Turn\nOverall", "stream_overall_acc"),
        ("84-Turn\nBasic 1-Shot", "stream_basic_acc"),
        ("84-Turn\nD22 Scope", "stream_scope_acc"),
        ("84-Turn\nD188 Update", "stream_update_acc"),
    ]
    x = np.arange(len(metrics))
    w = 0.20
    series = [
        ("A: v5.1.1 (0% Attn)", a_s, "#1f77b4"),
        ("B: v5.2 Codec+CA1 (0% Attn)", b_s, "#2ca02c"),
        ("Ref: v4.5.4 Dual (With Attn)", v4_s, "#ff7f0e"),
        ("Ref: TF + DenseCache", tf_s, "#d62728"),
    ]
    for idx, (lbl, d, col) in enumerate(series):
        vals = [float(d.get(k, 0.0) or 0.0) for _, k in metrics]
        bars = ax0.bar(x + (idx - 1.5) * w, vals, w, label=lbl, color=col, alpha=0.88)
        for b, val in zip(bars, vals):
            if val > 0.0:
                ax0.text(b.get_x() + b.get_width() / 2.0, val + 0.015, f"{val:.2f}", ha="center", va="bottom", fontsize=7.2)
    ax0.axhline(0.125, color="black", linestyle="--", lw=0.9, label="Chance (12.5%)")
    ax0.set_ylim(0.0, 1.08)
    ax0.set_xticks(x)
    ax0.set_xticklabels([m[0] for m in metrics], fontsize=8.5)
    ax0.set_ylabel("Accuracy")
    ax0.set_title("1. Head-to-Head Accuracy (6-Turn & 84-Turn Zero-Backprop)")
    ax0.legend(loc="upper right", fontsize=7.5)
    ax0.grid(axis="y", linestyle=":", alpha=0.5)

    # 2) 2x2 역할별 게이트 진리표 (p_write & p_suppress: fact / update / cancel / chatter)
    ax1 = axes[0, 1]
    roles = ["fact", "update", "cancel", "chatter"]
    rx = np.arange(len(roles))
    rw = 0.19
    a_pw = [float((a_s.get("p_write_by_role") or {}).get(r, 0.0)) for r in roles]
    a_ps = [float((a_s.get("p_suppress_by_role") or {}).get(r, 0.0)) for r in roles]
    b_pw = [float((b_s.get("p_write_by_role") or {}).get(r, 0.0)) for r in roles]
    b_ps = [float((b_s.get("p_suppress_by_role") or {}).get(r, 0.0)) for r in roles]
    ax1.bar(rx - 1.5 * rw, a_pw, rw, label="A: p_write", color="#1f77b4", alpha=0.9)
    ax1.bar(rx - 0.5 * rw, a_ps, rw, label="A: p_suppress", color="#aec7e8", alpha=0.9)
    ax1.bar(rx + 0.5 * rw, b_pw, rw, label="B: p_write (CA1)", color="#2ca02c", alpha=0.9)
    ax1.bar(rx + 1.5 * rw, b_ps, rw, label="B: p_suppress (CA1)", color="#98df8a", alpha=0.9)
    ax1.set_ylim(0.0, 1.08)
    ax1.set_xticks(rx)
    ax1.set_xticklabels(["fact\n(H / L)", "update\n(H / H)", "cancel\n(L / H)", "chatter\n(L / L)"], fontsize=8.5)
    ax1.set_ylabel("Gate Probability")
    ax1.set_title("2. 2x2 Role Gate Truth Table (Target in Parentheses)")
    ax1.legend(loc="upper right", fontsize=7.8, ncol=2)
    ax1.grid(axis="y", linestyle=":", alpha=0.5)

    # 3) 에포크별 발달 학습 곡선 (val_acc, val_p_write, val_p_suppress — 블랙홀 차단 실증!)
    ax2 = axes[1, 0]
    a_hist = ((variants.get("A_v5_1_1_memory") or {}).get("in_episode_models") or {}).get("helix_v4_5_full", {}).get("history", [])
    b_hist = ((variants.get("B_v5_2_codec_memory") or {}).get("in_episode_models") or {}).get("helix_v4_5_full", {}).get("history", [])
    if a_hist:
        ep_a = [h["epoch"] for h in a_hist]
        ax2.plot(ep_a, [h["val_acc"] for h in a_hist], "-o", markersize=3.5, color="#1f77b4", label="A: val_acc")
        if "val_p_write" in a_hist[0]:
            ax2.plot(ep_a, [h.get("val_p_write", 0.0) for h in a_hist], "--", color="#1f77b4", alpha=0.65, label="A: p_write")
    if b_hist:
        ep_b = [h["epoch"] for h in b_hist]
        ax2.plot(ep_b, [h["val_acc"] for h in b_hist], "-s", markersize=3.5, color="#2ca02c", label="B: val_acc (CA1)")
        if "val_p_write" in b_hist[0]:
            ax2.plot(ep_b, [h.get("val_p_write", 0.0) for h in b_hist], "--", color="#2ca02c", alpha=0.65, label="B: p_write")
        if "val_p_suppress" in b_hist[0]:
            ax2.plot(ep_b, [h.get("val_p_suppress", 0.0) for h in b_hist], ":", color="#d62728", alpha=0.8, label="B: p_suppress")
    n_ep = int(ab_report.get("epochs", 18))
    warm_ep = max(3, min(5, n_ep // 4)) if n_ep >= 8 else 0
    if warm_ep > 0:
        ax2.axvline(warm_ep + 0.5, color="gray", linestyle="-.", lw=1.0, label=f"Warmup->Main (ep {warm_ep})")
    ax2.set_ylim(0.0, 1.05)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy / Gate")
    ax2.set_title("3. Developmental Learning Curve (Zero Black-Hole Proof)")
    ax2.legend(loc="lower right", fontsize=7.5, ncol=2)
    ax2.grid(linestyle=":", alpha=0.5)

    # 4) 유튜브 코덱식 프레임 분포 (I / P / Cut / Skip per 84-turn trial)
    ax3 = axes[1, 1]
    ftypes = ["I", "P", "Cut", "Skip"]
    fx = np.arange(len(ftypes))
    fw = 0.34
    a_cf = [float((a_s.get("codec_frames") or {}).get(f, 0.0)) for f in ftypes]
    b_cf = [float((b_s.get("codec_frames") or {}).get(f, 0.0)) for f in ftypes]
    ba = ax3.bar(fx - fw / 2.0, a_cf, fw, label=f"A: v5.1.1 (vqPerp={a_s.get('codebook_perplexity', 0)})", color="#1f77b4", alpha=0.88)
    bb = ax3.bar(fx + fw / 2.0, b_cf, fw, label=f"B: v5.2 CA1 (vqPerp={b_s.get('codebook_perplexity', 0)})", color="#2ca02c", alpha=0.88)
    for b, val in list(zip(ba, a_cf)) + list(zip(bb, b_cf)):
        ax3.text(b.get_x() + b.get_width() / 2.0, val + 0.8, f"{val:.1f}", ha="center", va="bottom", fontsize=8)
    ax3.set_xticks(fx)
    ax3.set_xticklabels(["I-Frame\n(New Key)", "P-Frame\n(Update Δ)", "Cut\n(Cancel Only)", "Skip-Frame\n(0-bit Noise)"], fontsize=8.5)
    ax3.set_ylabel("Frames per 84-Turn Trial")
    ax3.set_title("4. YouTube-Style Time-Axis Codec Frame Breakdown (84 Turns)")
    ax3.legend(loc="upper right", fontsize=8)
    ax3.grid(axis="y", linestyle=":", alpha=0.5)

    fig.suptitle(title, fontsize=13, fontweight="bold")
    plt.tight_layout()
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150)
    plt.show()
    plt.close(fig)


def plot_phase4_5_c_cognition_dashboard(
    cog_report: Dict[str, object],
    title: str = "Helix v5.3-Cognition (Phase 4.5-C · 0% Attn) — Dami-1 Cognitive Operations & Threshold Suite",
    save_path: Optional[Path] = None,
) -> None:
    """Phase 4.5-C 다미 1판 지능 운용 3대 실험 + 진입 문턱 7종 정밀 비교 6패널(2x3) 대시보드."""
    import matplotlib.pyplot as plt
    import numpy as np

    t1 = cog_report.get("test1_self_review_emotion", {})
    t2 = cog_report.get("test2_d141_faster_learning", {})
    t3 = cog_report.get("test3_trust_hedge_mode", {})
    if not isinstance(t1, dict) or not isinstance(t2, dict) or not isinstance(t3, dict):
        return

    fig, axes = plt.subplots(2, 3, figsize=(20.5, 10.6))

    # 1) Test 1: Module A/B/C 이중세계 자가복습 + D165 감정=모드 vs 블라인드 복습(파국적 망각) 대조
    ax0 = axes[0, 0]
    bef = t1.get("before", {})
    hlx = t1.get("helix_d165_ratchet", {})
    bld = t1.get("blind_review_control", {})
    has_comb = "combined_dual_world_acc" in hlx
    if has_comb:
        cats = ["New World 2\n(Acquire)", "Old World 1\n(Retention)", "Dual-World\nCombined"]
        b_vals = [float(bef.get("hard_test_acc", 0.0)), float(bef.get("retain_test_acc", 0.0)), float(bef.get("combined_dual_world_acc", 0.0))]
        h_vals = [float(hlx.get("hard_test_acc", 0.0)), float(hlx.get("retain_test_acc", 0.0)), float(hlx.get("combined_dual_world_acc", 0.0))]
        bl_vals = [float(bld.get("hard_test_acc", 0.0)), float(bld.get("retain_test_acc", 0.0)), float(bld.get("combined_dual_world_acc", 0.0))]
    else:
        cats = ["Hard Episodes\n(Update/Cancel)", "Old Memory Retention\n(Basic/Scope)"]
        b_vals = [float(bef.get("hard_test_acc", 0.0)), float(bef.get("retain_test_acc", 0.0))]
        h_vals = [float(hlx.get("hard_test_acc", 0.0)), float(hlx.get("retain_test_acc", 0.0))]
        bl_vals = [float(bld.get("hard_test_acc", 0.0)), float(bld.get("retain_test_acc", 0.0))]
    x0 = np.arange(len(cats))
    w0 = 0.25
    bars1 = ax0.bar(x0 - w0, b_vals, w0, label="Before Self-Review", color="#7f7f7f", alpha=0.88)
    bars2 = ax0.bar(x0, h_vals, w0, label="Helix D165+CLS+Ratchet (ModA Frozen)", color="#1f77b4", alpha=0.92)
    bars3 = ax0.bar(x0 + w0, bl_vals, w0, label="Blind Review Ctrl (Unfrozen)", color="#d62728", alpha=0.85)
    for b_grp in (bars1, bars2, bars3):
        for b in b_grp:
            v = b.get_height()
            ax0.text(b.get_x() + b.get_width() / 2.0, v + 0.018, f"{v:.2f}", ha="center", va="bottom", fontsize=7.8)
    ax0.set_ylim(0.0, 1.15)
    ax0.set_xticks(x0)
    ax0.set_xticklabels(cats, fontsize=8.5)
    ax0.set_ylabel("Unseen Test Accuracy")
    mod_a_ok = (hlx.get("module_a_audit") or {}).get("module_a_byte_identical", False)
    ax0.set_title(f"1. Test 1: Continual Self-Review + D165 (ModA Exact={mod_a_ok})")
    ax0.legend(loc="lower right", fontsize=7.4)
    ax0.grid(axis="y", linestyle=":", alpha=0.5)

    # 2) Test 1 Timeline: D165 감정=모드 전이 & 분리 검증 래칫 사이클 궤적
    ax_tl = axes[0, 1]
    r_log = hlx.get("ratchet_log", [])
    if r_log:
        cycs = [int(r["cycle"]) for r in r_log]
        fb_aft = [float(r["hard_acc_after"]) for r in r_log]
        ret_aft = [float(r["retain_acc_after"]) for r in r_log]
        ax_tl.plot(cycs, fb_aft, "-o", lw=2.0, color="#1f77b4", label="New World 2 Val Acc")
        ax_tl.plot(cycs, ret_aft, "-s", lw=2.0, color="#2ca02c", label="Old World 1 Val Acc")
        mode_colors = {"EXPLORE": "#17becf", "REVIEW": "#ff7f0e", "PROTECT": "#9467bd", "QUIET": "#7f7f7f"}
        for r in r_log:
            c_x = int(r["cycle"])
            m_col = mode_colors.get(str(r.get("mode", "")), "#333333")
            ax_tl.axvspan(c_x - 0.45, c_x + 0.45, color=m_col, alpha=0.14)
            if bool(r.get("committed", False)):
                ax_tl.scatter([c_x], [float(r["hard_acc_after"])], color="#2ca02c", s=45, zorder=5, edgecolors="black", linewidths=0.6)
    ax_tl.set_ylim(0.0, 1.08)
    ax_tl.set_xlabel("Cycle (Cyan=EXPLORE, Orange=REVIEW, Purple=PROTECT, Gray=QUIET)")
    ax_tl.set_ylabel("Held-Out Val Accuracy")
    ax_tl.set_title(
        f"2. Test 1 Timeline: D165 Emotion-Mode & Ratchet ({hlx.get('n_committed', 0)}/{t1.get('n_cycles', 0)} Committed)"
    )
    ax_tl.legend(loc="lower right", fontsize=8)
    ax_tl.grid(linestyle=":", alpha=0.5)

    # 3) Test 2: D141 (발견 257) 이름만 바뀐 World 2 가속 학습 곡선
    ax1 = axes[0, 2]
    tr_c = (t2.get("transfer_same_rule") or {}).get("curve", [])
    co_c = (t2.get("cold_start_world2") or {}).get("curve", [])
    br_c = (t2.get("transfer_broken_rule_control") or {}).get("curve", [])
    if tr_c:
        ax1.plot([c["epoch"] for c in tr_c], [c["test_acc"] for c in tr_c], "-o", lw=2.1, markersize=4, color="#2ca02c", label="Life-1 Transfer -> World 2 (Same Rules)")
    if co_c:
        ax1.plot([c["epoch"] for c in co_c], [c["test_acc"] for c in co_c], "-s", lw=1.9, markersize=4, color="#1f77b4", label="Cold-Start Helix -> World 2 (From Scratch)")
    if br_c:
        ax1.plot([c["epoch"] for c in br_c], [c["test_acc"] for c in br_c], "--^", lw=1.6, markersize=4, color="#d62728", label="Control: Transfer -> Broken/Shuffled Rules")
    ax1.axhline(0.125, color="black", linestyle=":", lw=1.0, label="Chance (12.5%)")
    ax1.set_ylim(0.0, 1.05)
    ax1.set_xlabel("Adaptation Epoch (World 2: 100% Brand-New Words)")
    ax1.set_ylabel("Unseen Test Accuracy")
    sp_ratio = t2.get("auc_speedup_ratio", 1.0)
    ep50_sp = t2.get("ep50_speedup_ratio", 0.0)
    ax1.set_title(f"3. Test 2 (D141): Meta-Learning (AUC={sp_ratio:.2f}x | Ep50={ep50_sp:.2f}x)")
    ax1.legend(loc="upper left", fontsize=7.8)
    ax1.grid(linestyle=":", alpha=0.5)

    # 4) Test 3-A: D60 출처 신뢰도 진화 & 정면 충돌 방어
    ax2 = axes[1, 0]
    d60 = t3.get("test3a_d60_source_trust", {})
    trace = d60.get("sample_trust_trace", [])
    if trace:
        st_x = [row["step"] for row in trace]
        rel_y = [float((row.get("snapshot") or {}).get("reliable_teacher", 0.8)) for row in trace]
        rum_y = [float((row.get("snapshot") or {}).get("unreliable_rumor", 0.8)) for row in trace]
        ax2.plot(st_x, rel_y, "-o", lw=2.2, color="#2ca02c", label=f"Reliable Teacher (final={d60.get('final_trust_reliable', 0):.2f})")
        ax2.plot(st_x, rum_y, "-x", lw=2.2, color="#d62728", label=f"Unreliable Rumor (final={d60.get('final_trust_rumor', 0):.2f})")
    ax2.set_ylim(0.0, 1.08)
    ax2.set_xlabel("External Feedback Step (0-Backprop)")
    ax2.set_ylabel("Source Trust Score")
    ax2.set_title(
        f"4. Test 3-A (D60, {d60.get('total_contested_queries', 0)}q): "
        f"{d60.get('without_d60_acc', 0):.2f} -> {d60.get('with_d60_acc', 0):.2f} ({d60.get('d60_gain', 0):+.2f})"
    )
    ax2.legend(loc="center right", fontsize=8)
    ax2.grid(linestyle=":", alpha=0.5)

    # 5) Test 3-B: D193 겸손 출력("모르면 모른다고 말하기") + 환각 차단율
    ax3 = axes[1, 1]
    d193 = t3.get("test3b_d193_honest_hedge", {})
    m_lbls = ["Known\nRecall Acc", "Unknown\nAbstain %", "Cancelled\nAbstain %", "Selective Acc\n(Answering)"]
    mx = np.arange(len(m_lbls))
    mw = 0.34
    ag_vals = [
        float(d193.get("always_guess_known_acc", 0.0)),
        0.0,
        0.0,
        float(d193.get("always_guess_overall_selective_acc", 0.0)),
    ]
    hd_vals = [
        float(d193.get("hedge_known_acc", 0.0)),
        float(d193.get("hedge_unknown_abstain_rate", 0.0)),
        float(d193.get("hedge_cancelled_abstain_rate", 0.0)),
        float(d193.get("hedge_selective_acc", 0.0)),
    ]
    ba = ax3.bar(mx - mw / 2.0, ag_vals, mw, label="Always-Guess (No Hedge)", color="#d62728", alpha=0.82)
    bh = ax3.bar(mx + mw / 2.0, hd_vals, mw, label=f"Helix D193 Hedge (F1={d193.get('hedge_honesty_f1', 0):.2f})", color="#1f77b4", alpha=0.92)
    for b in list(ba) + list(bh):
        v = b.get_height()
        ax3.text(b.get_x() + b.get_width() / 2.0, v + 0.018, f"{v:.2f}", ha="center", va="bottom", fontsize=7.8)
    ax3.set_ylim(0.0, 1.14)
    ax3.set_xticks(mx)
    ax3.set_xticklabels(m_lbls, fontsize=8.3)
    ax3.set_ylabel("Rate / Accuracy")
    ax3.set_title(f"5. Test 3-B (D193, {d193.get('total_queries', 0)}q): Anti-Hallucination Abstention")
    ax3.legend(loc="upper right", fontsize=7.8)
    ax3.grid(axis="y", linestyle=":", alpha=0.5)

    # 6) Test 3-C: 25칸 2D DNA 진입 문턱 정밀 히트맵 (없으면 7종 바 차트로 폴백)
    ax4 = axes[1, 2]
    d165g = t3.get("test3c_dna_vs_d165_mode_gate", {})
    g2d = d165g.get("dna_2d_grid", {})
    cells_2d = g2d.get("cells", []) if isinstance(g2d, dict) else []
    if cells_2d:
        m_cuts = [float(v) for v in g2d.get("mean_cuts", [])]
        x_cuts = [float(v) for v in g2d.get("max_cuts", [])]
        h_mat = np.zeros((len(m_cuts), len(x_cuts)), dtype=float)
        cell_map = {(round(float(c["mean_cut"]), 3), round(float(c["max_cut"]), 3)): c for c in cells_2d}
        for i_m, mc in enumerate(m_cuts):
            for j_x, xc in enumerate(x_cuts):
                c_obj = cell_map.get((round(mc, 3), round(xc, 3)), {})
                h_mat[i_m, j_x] = float(c_obj.get("harm_score", 0.0))
        im = ax4.imshow(h_mat, cmap="YlGnBu", aspect="auto")
        best_c = g2d.get("best_cell", {})
        for i_m, mc in enumerate(m_cuts):
            for j_x, xc in enumerate(x_cuts):
                c_obj = cell_map.get((round(mc, 3), round(xc, 3)), {})
                acc_c = float(c_obj.get("overall_acc", 0.0))
                rej_c = float(c_obj.get("noise_rejection_rate", 0.0))
                hrm_c = float(c_obj.get("harm_score", 0.0))
                is_cur = abs(mc - 0.78) < 1e-3 and abs(xc - 0.58) < 1e-3
                is_bst = abs(mc - float(best_c.get("mean_cut", -1))) < 1e-3 and abs(xc - float(best_c.get("max_cut", -1))) < 1e-3
                tag = "★" if is_bst else ("●" if is_cur else "")
                txt_col = "white" if hrm_c > float(h_mat.min() + 0.55 * max(1e-4, h_mat.max() - h_mat.min())) else "black"
                ax4.text(
                    j_x, i_m,
                    f"{tag}{hrm_c:.3f}\n({acc_c:.2f}/{rej_c:.2f})",
                    ha="center", va="center", fontsize=7.0, color=txt_col, fontweight="bold" if (is_bst or is_cur) else "normal",
                )
        ax4.set_xticks(np.arange(len(x_cuts)))
        ax4.set_xticklabels([f"{v:.2f}" for v in x_cuts], fontsize=8.2)
        ax4.set_yticks(np.arange(len(m_cuts)))
        ax4.set_yticklabels([f"{v:.2f}" for v in m_cuts], fontsize=8.2)
        ax4.set_xlabel("DNA max_cut (●=Current 0.78/0.58, ★=2D Best)")
        ax4.set_ylabel("DNA mean_cut")
        ax4.set_title(
            f"6. Test 3-C ({d165g.get('queries_per_policy', 0)}q/cell): 25-Cell 2D DNA Grid (Harm: Acc/Rej)"
        )
        plt.colorbar(im, ax=ax4, fraction=0.046, pad=0.04)
    else:
        sweep = d165g.get("threshold_sweep_summary", [])
        if sweep:
            short_lbls = {
                "fixed_very_loose": "Fix\n-0.16",
                "fixed_loose": "Fix\n-0.08",
                "fixed_dna_baseline": "DNA\n0.00",
                "fixed_strict": "Fix\n+0.08",
                "fixed_very_strict": "Fix\n+0.16",
                "d165_mode_bounded": "D165\n±0.08",
                "unbounded_drift_control": "Drift\nCtrl",
            }
            x4 = np.arange(len(sweep))
            w4 = 0.36
            acc_v = [float(row.get("overall_acc", 0.0)) for row in sweep]
            rej_v = [float(row.get("noise_rejection_rate", 0.0)) for row in sweep]
            lbl_v = [short_lbls.get(str(row.get("policy", "")), str(row.get("policy", ""))) for row in sweep]
            b_acc = ax4.bar(x4 - w4 / 2.0, acc_v, w4, label="84-Turn Recall Acc", color="#1f77b4", alpha=0.92)
            b_rej = ax4.bar(x4 + w4 / 2.0, rej_v, w4, label="Chatter Rejection %", color="#ff7f0e", alpha=0.86)
            for b in list(b_acc) + list(b_rej):
                v = b.get_height()
                ax4.text(b.get_x() + b.get_width() / 2.0, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7)
            ax4.set_xticks(x4)
            ax4.set_xticklabels(lbl_v, fontsize=8)
        ax4.set_ylim(0.0, 1.14)
        ax4.set_ylabel("Score (84-Turn Stream)")
        ax4.set_title(f"6. Test 3-C ({d165g.get('queries_per_policy', 0)}q/policy): 7-Way Entry Threshold Precision")
        ax4.legend(loc="lower right", fontsize=7.8)
        ax4.grid(axis="y", linestyle=":", alpha=0.5)

    fig.suptitle(title, fontsize=13.5, fontweight="bold")
    plt.tight_layout()
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150)
    plt.show()
    plt.close(fig)


def plot_phase5_multimodal_dashboard(
    mm_report: Dict[str, object],
    title: str = "Helix v6.0.1-GrokkingMultimodal (Phase 5 · 0% Attn) — Task M / Molecular Phase / Grokking Geometry",
    save_path: Optional[Path] = None,
    show: bool = True,
) -> None:
    """Phase 5 (Helix v6.0.1) 8패널(2x4) 멀티모달·분자상전이·유효장·기하학적 그로킹 진행도 대시보드."""
    import matplotlib.pyplot as plt
    import numpy as np

    hlx = mm_report.get("helix_v6", {})
    tf = mm_report.get("multimodal_transformer", {})
    shuf = mm_report.get("shuffled_control", {})
    nh = mm_report.get("nh166_ablations", {})
    onl = mm_report.get("online_multimodal_stream", {})
    if not isinstance(hlx, dict) or not isinstance(tf, dict):
        return

    fig, axes = plt.subplots(2, 4, figsize=(25.5, 11.2))

    # 1) Task M 종합 + 4종 교차모달 하위유형 1:1 대조 (Helix v6.0 vs Multimodal-TF vs Shuffled)
    ax0 = axes[0, 0]
    sub_keys = [
        ("overall", "Overall"),
        ("vision_memory_binding", "Vision\nBind"),
        ("cross_modal_compound", "Cross-Modal\nCompound"),
        ("scope_visual_isolation", "D22 Scope\nVisual"),
        ("multimodal_cancel_update", "D188/190\nCancel/Upd"),
    ]
    h_subs = hlx.get("test_subtypes", {}) or {}
    t_subs = tf.get("test_subtypes", {}) or {}
    s_subs = shuf.get("test_subtypes", {}) or {}
    h_v = [float(hlx.get("test_acc", 0.0))] + [float(h_subs.get(k, 0.0)) for k, _ in sub_keys[1:]]
    t_v = [float(tf.get("test_acc", 0.0))] + [float(t_subs.get(k, 0.0)) for k, _ in sub_keys[1:]]
    s_v = [float(shuf.get("test_acc", 0.0))] + [float(s_subs.get(k, 0.0)) for k, _ in sub_keys[1:]]
    x0 = np.arange(len(sub_keys))
    w0 = 0.26
    b1 = ax0.bar(x0 - w0, h_v, w0, label=f"Helix v6.0 0%Attn ({hlx.get('params', 0)//1000}k)", color="#1f77b4", alpha=0.92)
    b2 = ax0.bar(x0, t_v, w0, label=f"Multimodal-TF ({tf.get('params', 0)//1000}k)", color="#ff7f0e", alpha=0.88)
    b3 = ax0.bar(x0 + w0, s_v, w0, label="Shuffled Ctrl (Chance 16.7%)", color="#7f7f7f", alpha=0.75)
    for grp in (b1, b2, b3):
        for b in grp:
            v = b.get_height()
            ax0.text(b.get_x() + b.get_width() / 2.0, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7.2)
    ax0.axhline(1.0 / 6.0, color="black", linestyle=":", lw=1.0)
    ax0.set_ylim(0.0, 1.14)
    ax0.set_xticks(x0)
    ax0.set_xticklabels([lbl for _, lbl in sub_keys], fontsize=8)
    ax0.set_ylabel("Unseen Novel Entity Test Acc")
    ax0.set_title("1. Task M Cross-Modal Breakdown (Unseen Novel Entities)")
    ax0.legend(loc="upper right", fontsize=7.5)
    ax0.grid(axis="y", linestyle=":", alpha=0.5)

    # 2) 학습 곡선 (Helix v6.0.2 vs 초장기 Multimodal-TF 300ep vs Shuffled)
    ax1 = axes[0, 1]
    hc = hlx.get("curve", []) or []
    tc = tf.get("curve", []) or []
    sc = shuf.get("curve", []) or []
    h_ep = int(hlx.get("epochs", len(hc)))
    t_ep = int(tf.get("epochs", len(tc)))
    if hc:
        ax1.plot([c["epoch"] for c in hc], [c["test_acc"] for c in hc], "-o", lw=2.2, markersize=3.5, color="#1f77b4", label=f"Helix 0%Attn ({h_ep}ep)")
    if tc:
        ax1.plot([c["epoch"] for c in tc], [c["test_acc"] for c in tc], "-s", lw=1.9, markersize=3.0, color="#ff7f0e", label=f"Multimodal-TF ({t_ep}ep)")
    if sc:
        ax1.plot([c["epoch"] for c in sc], [c["test_acc"] for c in sc], "--^", lw=1.4, markersize=3.5, color="#7f7f7f", label="Shuffled Control")
    ax1.axhline(1.0 / 6.0, color="black", linestyle=":", lw=1.0, label="Chance (16.7%)")
    if t_ep >= 100:
        ax1.set_xscale("symlog", linthresh=10.0)
        ax1.set_xlabel("Epoch (symlog scale: Helix vs Long-Run TF)")
    else:
        ax1.set_xlabel("Epoch")
    ax1.set_ylim(0.0, 1.06)
    ax1.set_ylabel("Unseen Test Accuracy")
    ax1.set_title("2. Grokking Speed: Helix vs Long-Run Equal-Param TF")
    ax1.legend(loc="lower right", fontsize=7.6)
    ax1.grid(linestyle=":", alpha=0.5)

    # 3) NH 166 8대 장기 제거 탐침 (기여도 Δacc)
    ax2 = axes[0, 2]
    if isinstance(nh, dict) and nh:
        ab_lbls = {
            "no_vision_stream": "Vision\nStream",
            "no_text_stream": "Korean\nText",
            "no_molecular_phase": "Molecular\nPhase",
            "no_multiscale_condense": "MultiScale\nField",
            "no_wave_field": "Wave\nField",
            "no_hippocampus": "143b\nHippo",
            "no_scope_tag": "D22\nScope",
            "no_cancel_reconsol": "D188\nCancel",
        }
        keys = list(nh.keys())
        deltas = [float((nh[k] or {}).get("contribution_delta", 0.0)) for k in keys]
        cols = ["#2ca02c" if d >= 0.0 else "#d62728" for d in deltas]
        x2 = np.arange(len(keys))
        bars = ax2.bar(x2, deltas, 0.62, color=cols, alpha=0.88)
        for b, d in zip(bars, deltas):
            ax2.text(b.get_x() + b.get_width() / 2.0, d + (0.012 if d >= 0 else -0.025), f"{d:+.2f}", ha="center", va="bottom", fontsize=7.5)
        ax2.axhline(0.0, color="black", lw=0.9)
        ax2.set_xticks(x2)
        ax2.set_xticklabels([ab_lbls.get(k, k) for k in keys], fontsize=7.6)
        ax2.set_ylabel("Accuracy Drop When Removed (Δacc)")
        ax2.set_title("3. NH 166 Organ Synergy Audit (+ = Essential Organ)")
        ax2.grid(axis="y", linestyle=":", alpha=0.5)

    # 4) D17 상면(XZ) 가림 복원 & 잡음 내성(0.0 -> 0.6)
    ax3 = axes[1, 0]
    hd17 = hlx.get("d17_occluded_xz", {}) or {}
    td17 = tf.get("d17_occluded_xz", {}) or {}
    hnr = hlx.get("noise_resilience", {}) or {}
    tnr = tf.get("noise_resilience", {}) or {}
    m_lbls = ["D17 XZ\nInit IoU", "D17 XZ\nFut IoU", "Noise\n0.0", "Noise\n0.3", "Noise\n0.6"]
    h_m = [
        float(hd17.get("occ_xz_only_init_iou", 0.0)),
        float(hd17.get("occ_xz_only_future_iou", 0.0)),
        float(hnr.get("0.0", 0.0)),
        float(hnr.get("0.3", 0.0)),
        float(hnr.get("0.6", 0.0)),
    ]
    t_m = [
        float(td17.get("occ_xz_only_init_iou", 0.0)),
        float(td17.get("occ_xz_only_future_iou", 0.0)),
        float(tnr.get("0.0", 0.0)),
        float(tnr.get("0.3", 0.0)),
        float(tnr.get("0.6", 0.0)),
    ]
    x3 = np.arange(len(m_lbls))
    w3 = 0.34
    ba = ax3.bar(x3 - w3 / 2.0, h_m, w3, label="Helix v6.0 (0% Attn)", color="#1f77b4", alpha=0.92)
    bb = ax3.bar(x3 + w3 / 2.0, t_m, w3, label="Multimodal-TF", color="#ff7f0e", alpha=0.86)
    for b in list(ba) + list(bb):
        v = b.get_height()
        ax3.text(b.get_x() + b.get_width() / 2.0, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5)
    ax3.set_ylim(0.0, 1.14)
    ax3.set_xticks(x3)
    ax3.set_xticklabels(m_lbls, fontsize=8.2)
    ax3.set_ylabel("IoU / Accuracy")
    ax3.set_title("4. D17 Occluded-XZ Restoration & Noise Resilience")
    ax3.legend(loc="upper right", fontsize=8)
    ax3.grid(axis="y", linestyle=":", alpha=0.5)

    # 5) 0-역전파 온라인 멀티모달 장거리 스트림 (143b 해마)
    ax4 = axes[1, 1]
    if isinstance(onl, dict) and onl:
        o_lbls = ["Overall\nAcc", "Vision\nBind", "D22 Scope\nVisual", "D188/190\nUpdate", "Chatter\nReject"]
        o_vals = [
            float(onl.get("overall_acc", 0.0)),
            float(onl.get("vision_binding_acc", 0.0)),
            float(onl.get("scope_visual_acc", 0.0)),
            float(onl.get("multimodal_update_acc", 0.0)),
            float(onl.get("noise_rejection_rate", 0.0)),
        ]
        o_cols = ["#1f77b4", "#17becf", "#2ca02c", "#9467bd", "#ff7f0e"]
        x4 = np.arange(len(o_lbls))
        bo = ax4.bar(x4, o_vals, 0.56, color=o_cols, alpha=0.90)
        for b in bo:
            v = b.get_height()
            ax4.text(b.get_x() + b.get_width() / 2.0, v + 0.018, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
        ax4.axhline(1.0 / 6.0, color="black", linestyle=":", lw=1.0)
        ax4.set_ylim(0.0, 1.14)
        ax4.set_xticks(x4)
        ax4.set_xticklabels(o_lbls, fontsize=8.2)
        ax4.set_ylabel("Accuracy / Rate")
        ax4.set_title(
            f"5. 0-Backprop Online Multimodal Stream ({onl.get('bits_per_episode', 143)}b, {onl.get('total_queries', 0)}q)"
        )
        ax4.grid(axis="y", linestyle=":", alpha=0.5)

    # 6) 응집물질 분자 상전이 & 다중 스케일 유효장 진공 응집 텔레메트리
    ax5 = axes[1, 2]
    tel = hlx.get("telemetry", {}) or {}
    if tel:
        t_lbls = ["Crystal\nOrder Q", "Fluid\nRatio", "Hardness\nK", "Compound\nRatio", "L1 Cond\nVacuum", "L2 Macro\nVacuum"]
        t_vals = [
            float(tel.get("mol_crystal_order", 0.0)),
            float(tel.get("mol_fluid_ratio", 0.0)),
            float(tel.get("mol_hardness_mean", 0.0)),
            float(tel.get("mol_compound_ratio", 0.0)),
            float(tel.get("condense_vacuum", 0.0)),
            float(tel.get("macro_vacuum", 0.0)),
        ]
        t_cols = ["#17becf", "#1f77b4", "#8c564b", "#9467bd", "#2ca02c", "#ff7f0e"]
        x5 = np.arange(len(t_lbls))
        bt = ax5.bar(x5, t_vals, 0.56, color=t_cols, alpha=0.90)
        for b in bt:
            v = b.get_height()
            ax5.text(b.get_x() + b.get_width() / 2.0, v + 0.018, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
        ax5.set_ylim(0.0, 1.12)
        ax5.set_xticks(x5)
        ax5.set_xticklabels(t_lbls, fontsize=8)
        ax5.set_ylabel("Physical State Value [0..1]")
        ax5.set_title("6. Molecular Phase & Multi-Scale Effective Field Telemetry")
        ax5.grid(axis="y", linestyle=":", alpha=0.5)

    # 7) 기하학적 그로킹 진행도 곡선 (Train vs Unseen Test + 결정질서 Q + 푸리에 집중도 + 유효 차원)
    ax6 = axes[0, 3]
    if hc:
        eps_h = [float(c["epoch"]) for c in hc]
        if "train_acc" in hc[0]:
            ax6.plot(eps_h, [float(c["train_acc"]) for c in hc], "--", lw=1.6, color="#aec7e8", label="Helix Train Acc")
        ax6.plot(eps_h, [float(c["test_acc"]) for c in hc], "-o", lw=2.2, markersize=3.8, color="#1f77b4", label="Helix Unseen Test")
        if "mol_crystal_order" in hc[0]:
            ax6.plot(eps_h, [float(c["mol_crystal_order"]) for c in hc], "-^", lw=1.6, markersize=3.5, color="#17becf", label="Crystal Order Q")
        if "wave_spectral_conc" in hc[0]:
            ax6.plot(eps_h, [float(c["wave_spectral_conc"]) for c in hc], "-d", lw=1.6, markersize=3.5, color="#2ca02c", label="Fourier Spectral Conc")
        if "weight_eff_rank_ratio" in hc[0]:
            ax6.plot(eps_h, [float(c["weight_eff_rank_ratio"]) for c in hc], "-s", lw=1.6, markersize=3.5, color="#d62728", label="Weight Eff-Rank Ratio")
        gf = hlx.get("grokking_final", {}) or {}
        phase_str = str(gf.get("grokking_phase", ""))
        ax6.set_ylim(0.0, 1.08)
        ax6.set_xlabel("Epoch")
        ax6.set_ylabel("Acc / Geometric Progress [0..1]")
        ax6.set_title(f"7. Helix Geometric Grokking Progress ({phase_str})")
        ax6.legend(loc="best", fontsize=7.2)
        ax6.grid(linestyle=":", alpha=0.5)

    # 8) Part B 저데이터 그로킹 자기-인식 피드백 3파전 (또는 기하 지표 대조)
    ax7 = axes[1, 3]
    gfs = mm_report.get("grokking_feedback_study", None)
    if isinstance(gfs, dict) and "helix_self_aware" in gfs and "helix_blind_fixed" in gfs:
        sa = gfs["helix_self_aware"]
        bl = gfs["helix_blind_fixed"]
        lt = gfs.get("tf_long", {})
        c_sa = sa.get("curve", []) or []
        c_bl = bl.get("curve", []) or []
        c_lt = lt.get("curve", []) or []
        if c_sa:
            ax7.plot([c["epoch"] for c in c_sa], [c["test_acc"] for c in c_sa], "-o", lw=2.1, markersize=3.2, color="#1f77b4", label=f"SelfAware-ON ({sa.get('test_acc', 0):.2f} / pk {sa.get('peak_test_acc', 0):.2f})")
        if c_bl:
            ax7.plot([c["epoch"] for c in c_bl], [c["test_acc"] for c in c_bl], "--s", lw=1.8, markersize=3.0, color="#2ca02c", label=f"Blind-Fixed ({bl.get('test_acc', 0):.2f} / pk {bl.get('peak_test_acc', 0):.2f})")
        if c_lt:
            ax7.plot([c["epoch"] for c in c_lt], [c["test_acc"] for c in c_lt], "-.", lw=1.7, color="#ff7f0e", label=f"TF {gfs.get('tf_epochs', 300)}ep ({lt.get('test_acc', 0):.2f})")
        if int(gfs.get("tf_epochs", 0)) >= 100:
            ax7.set_xscale("symlog", linthresh=10.0)
        ax7.axhline(1.0 / 6.0, color="black", linestyle=":", lw=1.0)
        ax7.set_ylim(0.0, 1.08)
        ax7.set_xlabel("Epoch (symlog)")
        ax7.set_ylabel("Low-Data Unseen Test Acc")
        ax7.set_title(f"8. Low-Data Grokking Study (N={gfs.get('n_samples', 420)}): SelfAware vs Blind vs TF")
        ax7.legend(loc="lower right", fontsize=7.0)
        ax7.grid(linestyle=":", alpha=0.5)
    else:
        hg = hlx.get("grokking_final", {}) or {}
        tg = tf.get("grokking_final", {}) or {}
        g_lbls = ["Fourier\nSpecConc", "Eff-Rank\nRatio", "Atom ETF\nSimplex", "Crystal\nOrder Q", "Gen Gap\n(Tr-Val)"]
        h_gv = [
            float(hg.get("wave_spectral_conc", 0.0)),
            float(hg.get("weight_eff_rank_ratio", 0.0)),
            float(hg.get("atom_simplex_isotropy", 0.0)),
            float(hg.get("mol_crystal_order", 0.0)),
            max(0.0, float(hg.get("grokking_gap", 0.0))),
        ]
        t_gv = [
            float(tg.get("wave_spectral_conc", 0.0)),
            float(tg.get("weight_eff_rank_ratio", 0.0)),
            float(tg.get("atom_simplex_isotropy", 0.0)),
            float(tg.get("mol_crystal_order", 0.0)),
            max(0.0, float(tg.get("grokking_gap", 0.0))),
        ]
        x7 = np.arange(len(g_lbls))
        w7 = 0.34
        bg1 = ax7.bar(x7 - w7 / 2.0, h_gv, w7, label=f"Helix ({hg.get('grokking_phase', '')})", color="#1f77b4", alpha=0.92)
        bg2 = ax7.bar(x7 + w7 / 2.0, t_gv, w7, label=f"TF ({tg.get('grokking_phase', '')})", color="#ff7f0e", alpha=0.86)
        for b in list(bg1) + list(bg2):
            v = b.get_height()
            ax7.text(b.get_x() + b.get_width() / 2.0, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7.4)
        ax7.set_ylim(0.0, 1.15)
        ax7.set_xticks(x7)
        ax7.set_xticklabels(g_lbls, fontsize=8.0)
        ax7.set_ylabel("Geometric Progress Score")
        ax7.set_title("8. Grokking Geometry Audit: Helix vs Equal-Param TF")
        ax7.legend(loc="upper right", fontsize=7.6)
        ax7.grid(axis="y", linestyle=":", alpha=0.5)

    fig.suptitle(title, fontsize=14.0, fontweight="bold")
    plt.tight_layout()
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150)
    if show:
        plt.show()
    plt.close(fig)


def plot_phase5b_ascii_ladder_dashboard(
    report: Dict[str, object],
    title: str = "Helix v6.1-AsciiLadder (Phase 5-B · 0% Attn) — 24x24 ASCII Developmental Ladder & 3 Cognitive Geometry Gems",
    save_path: Optional[Path] = None,
    show: bool = True,
) -> None:
    """Phase 5-B (Helix v6.1-AsciiLadder) 8패널(2x4) OOD 아스키 사다리 · 3대 수학 메커니즘 · 복원 갤러리 대시보드."""
    import matplotlib.pyplot as plt
    import numpy as np

    hlx = report.get("helix_v6_1", {}) or {}
    tf = report.get("ascii_transformer", {}) or {}
    shuf = report.get("shuffled_control", {}) or {}
    nh = report.get("nh166_ablations", {}) or {}
    c1 = report.get("test_c1_covering_early_exit", {}) or {}
    c2 = report.get("test_c2_orthogonal_invariance", {}) or {}
    c3 = report.get("test_c3_raft_byzantine", {}) or {}
    c4 = report.get("test_c4_stage3_inpainting", {}) or {}
    gal = report.get("gallery_preview", {}) or {}
    if not isinstance(hlx, dict) or not isinstance(tf, dict):
        return

    fig, axes = plt.subplots(2, 4, figsize=(26.0, 11.4))

    # 1) OOD 종합 + 5대 발달 하위유형 (1~3계단) 1:1 대조
    ax0 = axes[0, 0]
    sub_keys = [
        ("overall", "OOD\nAll"),
        ("stage1_invariance", "S1\nInvar"),
        ("stage1_d22_scope", "S1\nD22"),
        ("stage2_covering_novelty", "S2\n20%Occ"),
        ("stage3_masked_inpainting", "S3 40%\nInpaint"),
        ("stage2_compression_identity", "S2-3\nWord4D"),
    ]
    hs = hlx.get("test_subtypes", {}) or {}
    ts = tf.get("test_subtypes", {}) or {}
    ss = shuf.get("test_subtypes", {}) or {}
    hv = [float(hlx.get("test_acc", 0.0))] + [float(hs.get(k, 0.0)) for k, _ in sub_keys[1:]]
    tv = [float(tf.get("test_acc", 0.0))] + [float(ts.get(k, 0.0)) for k, _ in sub_keys[1:]]
    sv = [float(shuf.get("test_acc", 0.0))] + [float(ss.get(k, 0.0)) for k, _ in sub_keys[1:]]
    x0 = np.arange(len(sub_keys))
    w0 = 0.26
    b1 = ax0.bar(x0 - w0, hv, w0, label=f"Helix v6.1 0%Attn ({hlx.get('params', 0)//1000}k)", color="#1f77b4", alpha=0.92)
    b2 = ax0.bar(x0, tv, w0, label=f"Ascii-TF ({tf.get('params', 0)//1000}k)", color="#ff7f0e", alpha=0.88)
    b3 = ax0.bar(x0 + w0, sv, w0, label="Shuffled Ctrl (12.5%)", color="#7f7f7f", alpha=0.72)
    for grp in (b1, b2, b3):
        for b in grp:
            v = b.get_height()
            ax0.text(b.get_x() + b.get_width() / 2.0, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7.2)
    ax0.axhline(0.125, color="black", linestyle=":", lw=1.0)
    ax0.set_ylim(0.0, 1.15)
    ax0.set_xticks(x0)
    ax0.set_xticklabels([lbl for _, lbl in sub_keys], fontsize=8.0)
    ax0.set_ylabel("Strict OOD Test Acc (Unseen Scale/Shift/Charset)")
    ax0.set_title("1. Phase 5-B Strict OOD Developmental Breakdown")
    ax0.legend(loc="lower right", fontsize=7.4)
    ax0.grid(axis="y", linestyle=":", alpha=0.5)

    # 2) 학습 곡선 (Helix 48ep vs Long-Run TF 120ep)
    ax1 = axes[0, 1]
    hc = hlx.get("curve", []) or []
    tc = tf.get("curve", []) or []
    sc = shuf.get("curve", []) or []
    if hc:
        ax1.plot([c["epoch"] for c in hc], [c["test_acc"] for c in hc], "-o", lw=2.2, markersize=3.5, color="#1f77b4", label=f"Helix 0%Attn ({hlx.get('epochs', 0)}ep)")
    if tc:
        ax1.plot([c["epoch"] for c in tc], [c["test_acc"] for c in tc], "-s", lw=1.9, markersize=3.2, color="#ff7f0e", label=f"Ascii-TF ({tf.get('epochs', 0)}ep)")
    if sc:
        ax1.plot([c["epoch"] for c in sc], [c["test_acc"] for c in sc], "--^", lw=1.4, markersize=3.2, color="#7f7f7f", label="Shuffled Ctrl")
    ax1.axhline(0.125, color="black", linestyle=":", lw=1.0)
    ax1.set_ylim(0.0, 1.08)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Strict OOD Test Accuracy")
    ax1.set_title("2. OOD Grokking Speed: Helix vs 2.5x Longer TF")
    ax1.legend(loc="lower right", fontsize=7.6)
    ax1.grid(linestyle=":", alpha=0.5)

    # 3) NH 166 10대 장기 제거 탐침 (Δacc)
    ax2 = axes[0, 2]
    if isinstance(nh, dict) and nh:
        ab_lbls = {
            "no_ascii_stream": "ASCII\nStream",
            "no_text_stream": "Korean\nText",
            "no_wave_field": "Wave\nField",
            "no_molecular_phase": "Mol\nPhase",
            "no_multiscale_condense": "Multi\nScale",
            "no_covering_gate": "Cover\nGate",
            "no_ortho_decomp": "Ortho\nDoF",
            "no_raft_quorum": "Raft\nQuorum",
            "no_topo_homology": "Topo\nβ0/β1",
            "no_codebook": "5b VQ\n4D Pt",
        }
        keys = list(nh.keys())
        deltas = [float((nh[k] or {}).get("contribution_delta", 0.0)) for k in keys]
        cols = ["#2ca02c" if d >= 0.0 else "#d62728" for d in deltas]
        x2 = np.arange(len(keys))
        bars = ax2.bar(x2, deltas, 0.65, color=cols, alpha=0.88)
        for b, d in zip(bars, deltas):
            ax2.text(b.get_x() + b.get_width() / 2.0, d + (0.012 if d >= 0 else -0.025), f"{d:+.2f}", ha="center", va="bottom", fontsize=6.9)
        ax2.axhline(0.0, color="black", lw=0.9)
        ax2.set_xticks(x2)
        ax2.set_xticklabels([ab_lbls.get(k, k) for k in keys], fontsize=7.0)
        ax2.set_ylabel("Accuracy Drop When Removed (Δacc)")
        ax2.set_title("3. NH 166 10-Organ Synergy Audit (+ = Essential)")
        ax2.grid(axis="y", linestyle=":", alpha=0.5)

    # 4) 양방향 24x24 복원/생성 IoU + 3계단 40% 빈칸 복원 + 4D 압축 동일성 + 잡음 내성
    ax3 = axes[0, 3]
    hnr = hlx.get("noise_resilience", {}) or {}
    tnr = tf.get("noise_resilience", {}) or {}
    c4_h = c4.get("helix", {}) if isinstance(c4, dict) else {}
    c4_t = c4.get("ascii_transformer", {}) if isinstance(c4, dict) else {}
    m_lbls = ["ASCII->\n24x24 IoU", "Word->\n24x24 IoU", "S3 40%\nBlindRec", "4D Cross\nCosMargin", "Noise\n0.6"]
    hm = [
        float(hlx.get("ascii_recon_iou", 0.0)),
        float(hlx.get("word_to_ascii_iou", 0.0)),
        float(c4_h.get("erased_zone_recall", 0.0)),
        max(0.0, float(hlx.get("cross_modal_4d_margin", 0.0))),
        float(hnr.get("0.6", 0.0)),
    ]
    tm = [
        float(tf.get("ascii_recon_iou", 0.0)),
        float(tf.get("word_to_ascii_iou", 0.0)),
        float(c4_t.get("erased_zone_recall", 0.0)),
        max(0.0, float(tf.get("cross_modal_4d_margin", 0.0))),
        float(tnr.get("0.6", 0.0)),
    ]
    x3 = np.arange(len(m_lbls))
    w3 = 0.34
    ba = ax3.bar(x3 - w3 / 2.0, hm, w3, label=f"Helix (4b VQ match={float(hlx.get('cross_modal_vq_match', 0.0)):.2f})", color="#1f77b4", alpha=0.92)
    bb = ax3.bar(x3 + w3 / 2.0, tm, w3, label="Ascii-TF", color="#ff7f0e", alpha=0.86)
    for b in list(ba) + list(bb):
        v = b.get_height()
        ax3.text(b.get_x() + b.get_width() / 2.0, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7.3)
    ax3.set_ylim(0.0, 1.15)
    ax3.set_xticks(x3)
    ax3.set_xticklabels(m_lbls, fontsize=7.5)
    ax3.set_ylabel("Score / IoU / Recall")
    ax3.set_title("4. Stage 2-3 Bidirectional Inpaint & 4D VQ Identity")
    ax3.legend(loc="lower right", fontsize=7.4)
    ax3.grid(axis="y", linestyle=":", alpha=0.5)

    # 5) Test C1: Conway-Soifer 커버링 가능성 + 미지 낙서 AUROC + 조기 종료
    ax4 = axes[1, 0]
    c1_lbls = ["Cov:\nClean", "Cov:\nOOD-Occ", "Cov:\nScribble", "AUROC:\nHelix", "AUROC:\nTF", "EarlyExit\nSkip%"]
    c1_vals = [
        float(c1.get("mean_cov_known_clean", 0.0)),
        float(c1.get("mean_cov_ood_occluded", 0.0)),
        float(c1.get("mean_cov_unknown_scribble", 0.0)),
        float(c1.get("helix_scribble_auroc_vs_clean", 0.0)),
        float(c1.get("tf_scribble_auroc_vs_clean", 0.0)),
        float(c1.get("early_exit_skip_rate", 0.0)),
    ]
    c1_cols = ["#2ca02c", "#1f77b4", "#d62728", "#9467bd", "#ff7f0e", "#17becf"]
    x4 = np.arange(len(c1_lbls))
    b4 = ax4.bar(x4, c1_vals, 0.62, color=c1_cols, alpha=0.90)
    for b, v in zip(b4, c1_vals):
        ax4.text(b.get_x() + b.get_width() / 2.0, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7.4)
    ax4.set_ylim(0.0, 1.15)
    ax4.set_xticks(x4)
    ax4.set_xticklabels(c1_lbls, fontsize=7.5)
    ax4.set_ylabel("Coverage / AUROC / Skip Rate")
    ax4.set_title(f"5. Gem 1 Covering Feasibility & Early-Exit (Δacc={float(c1.get('early_exit_acc_delta', 0.0)):+.3f})")
    ax4.grid(axis="y", linestyle=":", alpha=0.5)

    # 6) Test C3: 5대 물리 법칙 비잔틴 고장 주입 vs Raft 정족수 자율 방어!
    ax5 = axes[1, 1]
    per_law = c3.get("per_law", {}) or {}
    if isinstance(per_law, dict) and per_law:
        l_names = list(per_law.keys())
        r_on = [float(per_law[k].get("raft_on_acc", 0.0)) for k in l_names]
        r_off = [float(per_law[k].get("raft_off_acc", 0.0)) for k in l_names]
        x5 = np.arange(len(l_names))
        w5 = 0.35
        b_on = ax5.bar(x5 - w5 / 2.0, r_on, w5, label="Raft Quorum ON", color="#2ca02c", alpha=0.92)
        b_off = ax5.bar(x5 + w5 / 2.0, r_off, w5, label="Raft OFF (Raw Sum)", color="#d62728", alpha=0.82)
        for b in list(b_on) + list(b_off):
            v = b.get_height()
            ax5.text(b.get_x() + b.get_width() / 2.0, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7.2)
        ax5.set_xticks(x5)
        ax5.set_xticklabels([k.replace("molecular_phase", "mol_phase") for k in l_names], fontsize=7.6)
    ax5.set_ylim(0.0, 1.15)
    ax5.set_ylabel("OOD Test Acc Under 5x Byzantine Fault")
    ax5.set_title(f"6. Gem 3a Raft Byzantine Recovery (Mean +{float(c3.get('mean_recovery_gain', 0.0))*100:.1f}%p)")
    ax5.legend(loc="lower right", fontsize=7.5)
    ax5.grid(axis="y", linestyle=":", alpha=0.5)

    # 7) 물리·응집물질·직교자유도·공백절삭·위상 텔레메트리 요약
    ax6 = axes[1, 2]
    tel = hlx.get("telemetry", {}) or {}
    t_lbls = ["Space\nPruned", "Ortho\nDoF", "Cross-Char\nPure Cos", "Mol\nCrystal", "Mol\nComp", "Wave\nVacuum"]
    t_vals = [
        float(tel.get("whitespace_pruned_ratio", 0.0)),
        float(tel.get("dof_ratio", 0.0)),
        max(0.0, float(c2.get("h_pure_cross_charset_cos", 0.0))),
        float(tel.get("mol_crystal_order", 0.0)),
        float(tel.get("mol_compound_ratio", 0.0)),
        float(tel.get("wave_vacuum_ratio", 0.0)),
    ]
    x6 = np.arange(len(t_lbls))
    b6 = ax6.bar(x6, t_vals, 0.62, color=["#17becf", "#9467bd", "#2ca02c", "#1f77b4", "#e377c2", "#8c564b"], alpha=0.90)
    for b, v in zip(b6, t_vals):
        ax6.text(b.get_x() + b.get_width() / 2.0, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7.4)
    ax6.set_ylim(0.0, 1.15)
    ax6.set_xticks(x6)
    ax6.set_xticklabels(t_lbls, fontsize=7.4)
    ax6.set_ylabel("Measured Ratio / Order")
    ax6.set_title(f"7. Physics & Ortho Telemetry (Avg β0={float(tel.get('topo_b0_mean', 0.0)):.2f}, β1={float(tel.get('topo_b1_mean', 0.0)):.2f})")
    ax6.grid(axis="y", linestyle=":", alpha=0.5)

    # 8) 실제 24x24 복원·생성 시각 타일 비교 (상단: OOD 입력->Helix->TF, 하단: Word->Helix->TF)
    ax7 = axes[1, 3]
    ood_list = gal.get("ood_recon", []) if isinstance(gal, dict) else []
    w2a_list = gal.get("word_to_ascii", []) if isinstance(gal, dict) else []
    if ood_list and w2a_list:
        # 2행 x 3열 미니 24x24 모자이크 (공백 2픽셀 테두리)
        def _pad24(mat):
            arr = np.array(mat, dtype=np.float32)
            out_a = np.ones((26, 26), dtype=np.float32) * 0.25
            out_a[1:25, 1:25] = arr
            return out_a

        o0 = ood_list[0]
        w0 = w2a_list[0]
        row1 = np.concatenate([_pad24(o0["input_ink"]), _pad24(o0["helix_prob"]), _pad24(o0["tf_prob"])], axis=1)
        row2 = np.concatenate([_pad24(w0["target_occ"]), _pad24(w0["helix_prob"]), _pad24(w0["tf_prob"])], axis=1)
        mosaic = np.concatenate([row1, row2], axis=0)
        ax7.imshow(mosaic, cmap="inferno", vmin=0.0, vmax=1.0)
        ax7.set_xticks([13, 39, 65])
        ax7.set_xticklabels(["Input / GT", "Helix 4D-VQ", "Ascii-TF"], fontsize=8.0)
        ax7.set_yticks([13, 39])
        ax7.set_yticklabels([f"OOD\n({o0['helix_iou']:.2f}/{o0['tf_iou']:.2f})", f"Word->Img\n({w0['helix_iou']:.2f}/{w0['tf_iou']:.2f})"], fontsize=7.6)
        ax7.set_title("8. Live 24x24 ASCII Recon (Top) & Word->ASCII (Bot)")
    else:
        ax7.axis("off")
        ax7.set_title("8. 24x24 Visual Gallery (See ascii_art_gallery.txt)")

    fig.suptitle(title, fontsize=14.0, fontweight="bold")
    plt.tight_layout()
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150)
    if show:
        plt.show()
    plt.close(fig)


def plot_phase5c_feedback_dashboard(
    report: Dict[str, object],
    title: str = "Helix Phase 5-C: Backprop vs Stage-1 (1-Step Eq) vs Stage-2 (Local PC) vs Stage-3 (0-BP EqProp) vs Hybrid (1+2+3)",
    save_path: Optional[Path] = None,
    show: bool = True,
) -> None:
    """Phase 5-C 6패널(2x3) 피드백 학습 5파전(정확도 · 속도/VRAM · 복원/MAE · 학습곡선 · 중간부품 교체) 대시보드."""
    import matplotlib.pyplot as plt
    import numpy as np

    tasks = report.get("tasks", {}) or {}
    tc = (tasks.get("task_c", {}) or {}).get("modes", {}) or {}
    ts = (tasks.get("task_s", {}) or {}).get("modes", {}) or {}
    if not tc or not ts:
        return

    mode_order = ("full_bptt", "eq_1step", "local_pc", "eqprop_0bp", "hybrid_123")
    short_lbls = ["M0\nFull BPTT", "M1 S1\n1-Step Eq", "M2 S2\nLocal PC", "M3 S3\n0-BP EqP", "M4\nHybrid123"]
    colors = ["#4c78a8", "#2ca02c", "#ff7f0e", "#d62728", "#9467bd"]

    fig, axes = plt.subplots(2, 3, figsize=(21.0, 10.8))

    # 1) Task C (3D Physics) vs Task S (OOD ASCII) 정확도 비교
    ax0 = axes[0, 0]
    x = np.arange(len(mode_order))
    w = 0.35
    vc = [float((tc.get(m) or {}).get("test_acc", 0.0)) for m in mode_order]
    vs = [float((ts.get(m) or {}).get("test_acc", 0.0)) for m in mode_order]
    b1 = ax0.bar(x - w / 2.0, vc, w, label="Task C (3D Physics)", color="#1f77b4", alpha=0.92)
    b2 = ax0.bar(x + w / 2.0, vs, w, label="Task S (24x24 OOD ASCII)", color="#2ca02c", alpha=0.88)
    for b in list(b1) + list(b2):
        v = b.get_height()
        ax0.text(b.get_x() + b.get_width() / 2.0, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7.8)
    ax0.set_ylim(0.0, 1.15)
    ax0.set_xticks(x)
    ax0.set_xticklabels(short_lbls, fontsize=8.3)
    ax0.set_ylabel("Test Accuracy")
    ax0.set_title("1. Accuracy Showdown Across 5 Feedback Modes")
    ax0.legend(loc="lower right", fontsize=8.0)
    ax0.grid(axis="y", linestyle=":", alpha=0.5)

    # 2) 학습 속도(sec/ep) 및 Peak GPU VRAM 절감 비교 (Task S 기준)
    ax1 = axes[0, 1]
    spd = [float((ts.get(m) or {}).get("speedup_vs_bptt", 1.0)) for m in mode_order]
    vram_pct = [float((ts.get(m) or {}).get("vram_ratio_vs_bptt", 1.0)) for m in mode_order]
    b_sp = ax1.bar(x - w / 2.0, spd, w, label="Speedup vs BPTT (x, Higher=Faster)", color="#17becf", alpha=0.90)
    b_vr = ax1.bar(x + w / 2.0, vram_pct, w, label="Peak VRAM Ratio (Lower=Lighter)", color="#e377c2", alpha=0.88)
    for b in list(b_sp) + list(b_vr):
        v = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2.0, v + 0.03, f"{v:.2f}", ha="center", va="bottom", fontsize=7.8)
    ax1.axhline(1.0, color="black", linestyle=":", lw=1.0)
    ax1.set_ylim(0.0, max(1.8, max(spd + vram_pct) * 1.22))
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_lbls, fontsize=8.3)
    ax1.set_ylabel("Ratio vs Full BPTT (Task S)")
    ax1.set_title("2. Speedup & GPU Activation VRAM Savings")
    ax1.legend(loc="upper right", fontsize=7.8)
    ax1.grid(axis="y", linestyle=":", alpha=0.5)

    # 3) 정밀 기하 성능: Task C 3D pos_MAE (낮을수록 우수) & Task S 24x24 IoU (높을수록 우수)
    ax2 = axes[0, 2]
    asc_iou = [float((ts.get(m) or {}).get("ascii_recon_iou", 0.0)) for m in mode_order]
    w2a_iou = [float((ts.get(m) or {}).get("word_to_ascii_iou", 0.0)) for m in mode_order]
    b_a = ax2.bar(x - w / 2.0, asc_iou, w, label="ASCII->24x24 IoU", color="#1f77b4", alpha=0.90)
    b_w = ax2.bar(x + w / 2.0, w2a_iou, w, label="Word->24x24 IoU", color="#ff7f0e", alpha=0.86)
    for b in list(b_a) + list(b_w):
        v = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2.0, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7.8)
    ax2.set_ylim(0.0, 1.15)
    ax2.set_xticks(x)
    ax2.set_xticklabels(short_lbls, fontsize=8.3)
    ax2.set_ylabel("24x24 Reconstruction / Generation IoU")
    ax2.set_title("3. Bidirectional 24x24 ASCII Fidelity by Feedback Mode")
    ax2.legend(loc="lower right", fontsize=7.8)
    ax2.grid(axis="y", linestyle=":", alpha=0.5)

    # 4) Task C 학습 곡선
    ax3 = axes[1, 0]
    for m, col, sl in zip(mode_order, colors, short_lbls):
        cv = (tc.get(m) or {}).get("curve", []) or []
        if cv:
            ax3.plot([c["epoch"] for c in cv], [c["test_acc"] for c in cv], "-o", lw=2.0, markersize=4.0, color=col, label=sl.replace("\n", " "))
    ax3.set_ylim(0.0, 1.06)
    ax3.set_xlabel("Epoch")
    ax3.set_ylabel("Task C Test Accuracy")
    ax3.set_title("4. Task C (3D Physics) Learning Dynamics")
    ax3.legend(loc="lower right", fontsize=7.5)
    ax3.grid(linestyle=":", alpha=0.5)

    # 5) Task S 학습 곡선
    ax4 = axes[1, 1]
    for m, col, sl in zip(mode_order, colors, short_lbls):
        cv = (ts.get(m) or {}).get("curve", []) or []
        if cv:
            ax4.plot([c["epoch"] for c in cv], [c["test_acc"] for c in cv], "-s", lw=2.0, markersize=4.0, color=col, label=sl.replace("\n", " "))
    ax4.set_ylim(0.0, 1.06)
    ax4.set_xlabel("Epoch")
    ax4.set_ylabel("Task S OOD Test Accuracy")
    ax4.set_title("5. Task S (OOD ASCII 1-3) Learning Dynamics")
    ax4.legend(loc="lower right", fontsize=7.5)
    ax4.grid(linestyle=":", alpha=0.5)

    # 6) 중간 부품 교체/추가 시험 (Plug-and-Play Swap Recovery: 0ep Raft 생존 -> 6ep 국지 재적응!)
    ax5 = axes[1, 2]
    sw_pre = [float(((ts.get(m) or {}).get("plug_and_play_swap") or {}).get("pre_swap_acc", 0.0)) for m in mode_order]
    sw_0 = [float(((ts.get(m) or {}).get("plug_and_play_swap") or {}).get("post_swap_0ep_acc", 0.0)) for m in mode_order]
    sw_6 = [float(((ts.get(m) or {}).get("plug_and_play_swap") or {}).get("recovered_6ep_acc", 0.0)) for m in mode_order]
    w3 = 0.26
    bp0 = ax5.bar(x - w3, sw_pre, w3, label="Before Swap", color="#4c78a8", alpha=0.85)
    bp1 = ax5.bar(x, sw_0, w3, label="0ep After Swap (Raft)", color="#ff7f0e", alpha=0.85)
    bp2 = ax5.bar(x + w3, sw_6, w3, label="6ep Local Re-Adapt", color="#2ca02c", alpha=0.92)
    for b in list(bp0) + list(bp1) + list(bp2):
        v = b.get_height()
        ax5.text(b.get_x() + b.get_width() / 2.0, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7.0)
    ax5.set_ylim(0.0, 1.15)
    ax5.set_xticks(x)
    ax5.set_xticklabels(short_lbls, fontsize=8.3)
    ax5.set_ylabel("Task S OOD Test Accuracy")
    ax5.set_title("6. Mid-Model Plug-and-Play Swap (WaveField Replaced, Rest Frozen)")
    ax5.legend(loc="lower right", fontsize=7.4)
    ax5.grid(axis="y", linestyle=":", alpha=0.5)

    fig.suptitle(title, fontsize=13.5, fontweight="bold")
    plt.tight_layout()
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150)
    if show:
        plt.show()
    plt.close(fig)
