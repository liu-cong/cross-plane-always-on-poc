#!/usr/bin/env python3
"""Generate publication-grade charts directly from bench/results/ablation_results.json.

Outputs:
  - bench/results/ablation_savings.png
  - bench/results/latency_overhead_and_sensitivity.png

All plotted values are loaded strictly from ablation_results.json (zero hardcoded metrics).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DEFAULT_RESULTS_PATH = Path(__file__).resolve().parent / "results" / "ablation_results.json"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "results"

# Clean, colorblind-safe technical palette
C_BLUE = "#1d4ed8"
C_TEAL = "#0d9488"
C_AMBER = "#d97706"
C_SLATE = "#475569"
C_RED = "#dc2626"
C_PURPLE = "#7c3aed"
C_LIGHT_GRID = "#e2e8f0"


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.edgecolor": "#cbd5e1",
            "axes.linewidth": 0.9,
            "xtick.labelsize": 9.2,
            "ytick.labelsize": 9.2,
            "legend.fontsize": 8.8,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def plot_ablation_savings(data: dict[str, Any], out_path: Path) -> None:
    """Create 2-panel chart: 5-arm resource savings attribution + prewarm strategy Pareto."""
    grpc_arms = data["profiles"]["grpc_control_plane"]["arms"]
    prewarm = data["sensitivity"]["prewarm_strategy_comparison"]["grpc_control_plane"]
    prov = data["provenance"]

    arm_keys = [
        ("baseline", "Baseline\n(Always-On)"),
        ("plane_a_actor_only", "Plane A\n(Actor Only)"),
        ("plane_b_kv_only", "Plane B\n(KV Only)"),
        ("combined_cross_plane", "Combined\n(Plane A+B)"),
        ("oracle_upper_bound", "Oracle\n(Ceiling)"),
    ]

    labels = [lbl for _, lbl in arm_keys]
    actor_save = [grpc_arms[k]["actor_vcpu_savings_pct"] for k, _ in arm_keys]
    hbm_save = [grpc_arms[k]["hbm_gib_sec_savings_pct"] for k, _ in arm_keys]
    tool_hbm_save = [grpc_arms[k]["tool_idle_hbm_savings_pct"] for k, _ in arm_keys]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.2), gridspec_kw={"width_ratios": [1.3, 1.0]})

    # Panel A: 5-Arm Grouped Bar Chart
    x = np.arange(len(labels))
    w = 0.25
    b1 = ax1.bar(x - w, actor_save, width=w, color=C_BLUE, label="Actor vCPU-sec Saved (%)", zorder=3)
    b2 = ax1.bar(x, hbm_save, width=w, color=C_TEAL, label="Total HBM GiB-sec Saved (%)", zorder=3)
    b3 = ax1.bar(x + w, tool_hbm_save, width=w, color=C_AMBER, label="Tool-Idle HBM Freed (%)", zorder=3)

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            if h > 0.05:
                ax1.annotate(
                    f"{h:.1f}%",
                    xy=(bar.get_x() + bar.get_width() / 2.0, h),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=7.8,
                    fontweight="bold",
                    color="#1e293b",
                )

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Resource Savings (%)")
    ax1.set_ylim(0, 102)
    ax1.set_title("5-Arm Cross-Plane Ablation (gRPC 64ms/293ms)")
    ax1.grid(axis="y", color=C_LIGHT_GRID, linestyle="--", linewidth=0.8, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#e2e8f0")

    # Panel B: Prewarm Strategy Trade-off (Actor vCPU Savings vs Net Turn Latency Overhead)
    strat_specs = [
        ("predictor_p50", "Predictor (p50)", C_SLATE, "o", (-6, 10)),
        ("predictor_mean", "Predictor (Mean)", C_BLUE, "s", (10, -14)),
        ("sse_frame1_streaming", "SSE Frame-1", C_TEAL, "D", (10, 4)),
        ("demand_wake_on_complete", "Demand Wake", C_AMBER, "^", (-112, -26)),
    ]

    for key, lbl, col, marker, offset in strat_specs:
        row = prewarm[key]
        x_val = row["net_latency_overhead_pct"]
        y_val = row["actor_vcpu_savings_pct"]
        hit_pct = row["prewarm_hit_rate"] * 100.0
        ax2.scatter([x_val], [y_val], s=115, color=col, marker=marker, zorder=4, edgecolors="white", linewidths=1.2)
        ax2.annotate(
            f"{lbl}\n({y_val:.1f}% save, {hit_pct:.0f}% hit)",
            xy=(x_val, y_val),
            xytext=offset,
            textcoords="offset points",
            fontsize=8.2,
            fontweight="bold",
            color=col,
        )

    # Plot Oracle ceiling point
    ora = grpc_arms["oracle_upper_bound"]
    ax2.scatter([0.0], [ora["actor_vcpu_savings_pct"]], s=140, color=C_PURPLE, marker="*", zorder=5)
    ax2.annotate(
        f"Oracle Ceiling ({ora['actor_vcpu_savings_pct']:.1f}%, 0% OH)",
        xy=(0.0, ora["actor_vcpu_savings_pct"]),
        xytext=(10, -4),
        textcoords="offset points",
        fontsize=8.4,
        fontweight="bold",
        color=C_PURPLE,
    )
    ax2.axhline(ora["actor_vcpu_savings_pct"], color=C_PURPLE, linestyle=":", linewidth=1.1, alpha=0.6)

    ax2.set_xlabel("Combined Net Turn Latency Overhead (%)")
    ax2.set_ylabel("Actor vCPU-sec Saved (%)")
    ax2.set_xlim(-0.15, max(2.6, max(prewarm[k]["net_latency_overhead_pct"] for k in prewarm) + 0.45))
    ax2.set_ylim(20, 76)
    ax2.set_title("Plane A Prewarm Strategy Trade-off (Combined Arm)")
    ax2.grid(True, color=C_LIGHT_GRID, linestyle="--", linewidth=0.8, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle(
        f"TraceLab v0.0.2 Held-Out Evaluation ({prov['test_sessions']} Test Sessions, "
        f"{prov['test_rounds']:,} Rounds, Zero Train/Test Overlap)",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_latency_and_sensitivity(data: dict[str, Any], out_path: Path) -> None:
    """Create 2x2 sensitivity dashboard: lifecycle profiles, threshold sweeps, provider split."""
    grpc_arms = data["profiles"]["grpc_control_plane"]["arms"]
    cli_arms = data["profiles"]["cli_http_wake"]["arms"]
    sweep_a_grpc = data["sensitivity"]["plane_a_suspend_threshold_sweep"]["grpc_control_plane"]
    sweep_a_cli = data["sensitivity"]["plane_a_suspend_threshold_sweep"]["cli_http_wake"]
    sweep_b = data["sensitivity"]["plane_b_kv_offload_threshold_sweep"]
    prov_split = data["provider_breakdown_grpc"]

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.2))
    ax_tl, ax_tr, ax_bl, ax_br = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    # Top-Left: Actor Lifecycle Profile Sensitivity (gRPC vs HTTP/CLI)
    groups = ["Combined\n(gRPC)", "Oracle\n(gRPC)", "Combined\n(HTTP/CLI)", "Oracle\n(HTTP/CLI)"]
    vcpu_vals = [
        grpc_arms["combined_cross_plane"]["actor_vcpu_savings_pct"],
        grpc_arms["oracle_upper_bound"]["actor_vcpu_savings_pct"],
        cli_arms["combined_cross_plane"]["actor_vcpu_savings_pct"],
        cli_arms["oracle_upper_bound"]["actor_vcpu_savings_pct"],
    ]
    oh_vals = [
        grpc_arms["combined_cross_plane"]["net_latency_overhead_pct"],
        grpc_arms["oracle_upper_bound"]["net_latency_overhead_pct"],
        cli_arms["combined_cross_plane"]["net_latency_overhead_pct"],
        cli_arms["oracle_upper_bound"]["net_latency_overhead_pct"],
    ]
    x0 = np.arange(len(groups))
    bars_v = ax_tl.bar(x0 - 0.18, vcpu_vals, width=0.36, color=C_BLUE, label="Actor vCPU Saved (%)", zorder=3)
    ax_tl2 = ax_tl.twinx()
    bars_o = ax_tl2.bar(x0 + 0.18, oh_vals, width=0.36, color=C_RED, alpha=0.85, label="Net Turn Latency OH (%)", zorder=3)

    for b in bars_v:
        h = b.get_height()
        ax_tl.annotate(f"{h:.1f}%", (b.get_x() + b.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8.2, fontweight="bold", color=C_BLUE)
    for b in bars_o:
        h = b.get_height()
        ax_tl2.annotate(f"{h:.2f}%", (b.get_x() + b.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8.2, fontweight="bold", color=C_RED)

    ax_tl.set_xticks(x0)
    ax_tl.set_xticklabels(groups)
    ax_tl.set_ylabel("Actor vCPU Saved (%)", color=C_BLUE)
    ax_tl.set_ylim(0, 82)
    ax_tl2.set_ylabel("Net Turn Latency Overhead (%)", color=C_RED)
    ax_tl2.set_ylim(0, 6.0)
    ax_tl.set_title("Actor Lifecycle Profile: gRPC (64/293ms) vs CLI (182/803ms)")
    ax_tl.grid(axis="y", color=C_LIGHT_GRID, linestyle="--", linewidth=0.8, zorder=0)
    ax_tl.spines["top"].set_visible(False)
    ax_tl2.spines["top"].set_visible(False)

    # Top-Right: Plane A Suspend Threshold Sweep
    th_a = [r["suspend_threshold_ms"] for r in sweep_a_grpc]
    ax_tr.plot(th_a, [r["actor_vcpu_savings_pct"] for r in sweep_a_grpc], marker="o", linewidth=2.2, color=C_BLUE, label="gRPC: vCPU Saved (%)")
    ax_tr.plot(th_a, [r["actor_vcpu_savings_pct"] for r in sweep_a_cli], marker="s", linewidth=2.2, linestyle="--", color=C_PURPLE, label="HTTP/CLI: vCPU Saved (%)")
    ax_tr2 = ax_tr.twinx()
    ax_tr2.plot(th_a, [r["added_wake_latency_mean_ms"] for r in sweep_a_grpc], marker="^", linewidth=1.8, color=C_TEAL, label="gRPC: Mean Wake Stall (ms)")
    ax_tr2.plot(th_a, [r["added_wake_latency_mean_ms"] for r in sweep_a_cli], marker="v", linewidth=1.8, linestyle=":", color=C_RED, label="HTTP/CLI: Mean Wake Stall (ms)")

    ax_tr.set_xlabel("Plane A Suspend Threshold (ms)")
    ax_tr.set_ylabel("Actor vCPU Saved (%)")
    ax_tr.set_ylim(30, 45)
    ax_tr2.set_ylabel("Mean Added Wake Latency (ms)")
    ax_tr2.set_ylim(0, 750)
    ax_tr.set_title("Plane A Sensitivity: Suspend Threshold Sweep")
    ax_tr.grid(True, color=C_LIGHT_GRID, linestyle="--", linewidth=0.8)
    ax_tr.spines["top"].set_visible(False)
    ax_tr2.spines["top"].set_visible(False)
    h1, l1 = ax_tr.get_legend_handles_labels()
    h2, l2 = ax_tr2.get_legend_handles_labels()
    ax_tr.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=7.8, frameon=True, facecolor="white")

    # Bottom-Left: Plane B KV Offload Threshold Sweep
    th_b = [r["kv_offload_threshold_ms"] for r in sweep_b]
    ax_bl.plot(th_b, [r["tool_idle_hbm_savings_pct"] for r in sweep_b], marker="o", linewidth=2.2, color=C_AMBER, label="Tool-Idle HBM Freed (%)")
    ax_bl.plot(th_b, [r["hbm_gib_sec_savings_pct"] for r in sweep_b], marker="s", linewidth=2.2, color=C_TEAL, label="Total HBM GiB-sec Saved (%)")
    ax_bl2 = ax_bl.twinx()
    ax_bl2.plot(th_b, [r["kv_reload_stall_mean_ms"] for r in sweep_b], marker="D", linewidth=1.8, linestyle="--", color=C_RED, label="Mean KV Reload Stall (ms)")

    ax_bl.set_xlabel("Plane B KV Offload Threshold (ms)")
    ax_bl.set_ylabel("HBM Savings (%)")
    ax_bl.set_ylim(0, 95)
    ax_bl2.set_ylabel("Mean KV Reload Stall (ms)", color=C_RED)
    ax_bl2.set_ylim(0, 220)
    ax_bl.set_title("Plane B Sensitivity: KV Offload Threshold Sweep")
    ax_bl.grid(True, color=C_LIGHT_GRID, linestyle="--", linewidth=0.8)
    ax_bl.spines["top"].set_visible(False)
    ax_bl2.spines["top"].set_visible(False)
    hb1, lb1 = ax_bl.get_legend_handles_labels()
    hb2, lb2 = ax_bl2.get_legend_handles_labels()
    ax_bl.legend(hb1 + hb2, lb1 + lb2, loc="upper right", fontsize=8.0, frameon=True, facecolor="white")

    # Bottom-Right: Per-Provider Breakdown (Claude vs Codex)
    provs = sorted(prov_split.keys())
    xp = np.arange(len(provs))
    wp = 0.2
    c_vcpu = [prov_split[p]["arms"]["combined_cross_plane"]["actor_vcpu_savings_pct"] for p in provs]
    o_vcpu = [prov_split[p]["arms"]["oracle_upper_bound"]["actor_vcpu_savings_pct"] for p in provs]
    c_thbm = [prov_split[p]["arms"]["combined_cross_plane"]["tool_idle_hbm_savings_pct"] for p in provs]
    o_thbm = [prov_split[p]["arms"]["oracle_upper_bound"]["tool_idle_hbm_savings_pct"] for p in provs]

    bp1 = ax_br.bar(xp - 1.5 * wp, c_vcpu, width=wp, color=C_BLUE, label="Combined Actor vCPU (%)", zorder=3)
    bp2 = ax_br.bar(xp - 0.5 * wp, o_vcpu, width=wp, color="#93c5fd", label="Oracle Actor vCPU (%)", zorder=3)
    bp3 = ax_br.bar(xp + 0.5 * wp, c_thbm, width=wp, color=C_AMBER, label="Combined Tool-Idle HBM (%)", zorder=3)
    bp4 = ax_br.bar(xp + 1.5 * wp, o_thbm, width=wp, color="#fcd34d", label="Oracle Tool-Idle HBM (%)", zorder=3)

    for bars in (bp1, bp2, bp3, bp4):
        for b in bars:
            h = b.get_height()
            ax_br.annotate(f"{h:.1f}%", (b.get_x() + b.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=7.6, fontweight="bold")

    ax_br.set_xticks(xp)
    ax_br.set_xticklabels(
        [f"{p.capitalize()}\n({prov_split[p]['session_count']} sess, {prov_split[p]['round_count']} rnds)" for p in provs]
    )
    ax_br.set_ylabel("Savings (%)")
    ax_br.set_ylim(0, 124)
    ax_br.set_title("Provider Breakdown at Default Thresholds (500ms / 1500ms)")
    ax_br.grid(axis="y", color=C_LIGHT_GRID, linestyle="--", linewidth=0.8, zorder=0)
    ax_br.spines["top"].set_visible(False)
    ax_br.spines["right"].set_visible(False)
    ax_br.legend(loc="upper center", ncol=2, fontsize=7.8, frameon=True, facecolor="white")

    fig.suptitle(
        "Cross-Plane Sensitivity Analysis: Lifecycle Profiles, Threshold Sweeps & Provider Attribution",
        fontsize=12.8,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate charts from TraceLab ablation results JSON.")
    parser.add_argument("--input", type=Path, default=DEFAULT_RESULTS_PATH, help="Path to ablation_results.json")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Output directory for PNG charts")
    args = parser.parse_args()

    if not args.input.is_file():
        raise FileNotFoundError(f"Ablation results JSON not found: {args.input}")

    data = json.loads(args.input.read_text(encoding="utf-8"))
    _apply_style()

    p1 = args.output_dir / "ablation_savings.png"
    p2 = args.output_dir / "latency_overhead_and_sensitivity.png"
    plot_ablation_savings(data, p1)
    plot_latency_and_sensitivity(data, p2)
    print(f"Wrote {p1}")
    print(f"Wrote {p2}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
