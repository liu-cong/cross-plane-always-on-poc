#!/usr/bin/env python3
"""Generate publication-grade charts directly from live GKE capacity benchmark JSON.

Outputs:
  - bench/results/live_gke_capacity_sweep.png
  - bench/results/live_gke_latency_and_resources.png

All plotted values are loaded strictly from bench/results/live_gke_capacity_results.json
(zero hardcoded metrics, zero U+2014 em-dashes).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DEFAULT_RESULTS_PATH = (
    Path(__file__).resolve().parent / "results" / "live_gke_capacity_results.json"
)
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "results"

# Colorblind-safe technical palette matching bench/generate_charts.py
ARM_ORDER = [
    ("baseline", "Baseline", "#64748b"),
    ("plane_b_kv_only", "Plane B Only (KV)", "#d97706"),
    ("plane_a_actor_only", "Plane A Only (Actor)", "#1d4ed8"),
    ("combined_cross_plane", "Combined (Plane A+B)", "#0d9488"),
]
C_RED = "#dc2626"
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
            "xtick.labelsize": 9.3,
            "ytick.labelsize": 9.3,
            "legend.fontsize": 8.6,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def _index_cells(data: dict[str, Any]) -> tuple[list[int], dict[tuple[str, int], dict[str, Any]]]:
    cells = data.get("cells") or []
    if not cells:
        raise ValueError("No cells found in benchmark results JSON")
    concurrencies = sorted({int(c["concurrency"]) for c in cells})
    by_key = {(str(c["arm"]), int(c["concurrency"])): c for c in cells}
    return concurrencies, by_key


def plot_capacity_sweep(data: dict[str, Any], out_path: Path) -> None:
    """2-panel chart: Concurrent Sessions Served & User Throughput vs. Concurrency."""
    concurrencies, by_key = _index_cells(data)
    pool_cap = int(
        (data.get("fixed_pool") or {}).get("fixed_max_simultaneous_running_actors", 4)
    )
    turns_per_sess = int((data.get("parameters") or {}).get("turns_per_session", 3))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.6))
    x = np.arange(len(concurrencies))
    width = 0.19
    offsets = np.linspace(-1.5 * width, 1.5 * width, len(ARM_ORDER))

    # Panel A: Concurrent Sessions Succeeded
    for idx, (arm_key, arm_label, color) in enumerate(ARM_ORDER):
        vals = [
            int(by_key[(arm_key, n)]["sessions_succeeded"])
            if (arm_key, n) in by_key
            else 0
            for n in concurrencies
        ]
        bars = ax1.bar(
            x + offsets[idx], vals, width=width, color=color, label=arm_label, zorder=3
        )
        for bar, n, v in zip(bars, concurrencies, vals):
            ax1.annotate(
                f"{v}/{n}",
                xy=(bar.get_x() + bar.get_width() / 2.0, v),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.6,
                fontweight="bold",
                color="#1e293b",
            )

    ax1.axhline(
        pool_cap,
        color=C_RED,
        linestyle="--",
        linewidth=1.5,
        zorder=4,
        label=f"Fixed Pool Hard Cap ({pool_cap} RUNNING slots)",
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(
        [f"N = {n}\n({n / pool_cap:.0f}x Pool Cap)" for n in concurrencies]
    )
    ax1.set_ylabel("Concurrent Sessions Completed")
    ax1.set_ylim(0, max(concurrencies) + 3.2)
    ax1.set_title("Concurrent Sessions Served on Fixed 4-Slot Pool")
    ax1.grid(axis="y", color=C_LIGHT_GRID, linestyle="--", linewidth=0.8, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#e2e8f0", ncol=1)

    # Panel B: User-Facing Throughput (Turns / min)
    max_tpm = 0.0
    for idx, (arm_key, arm_label, color) in enumerate(ARM_ORDER):
        vals = [
            float(by_key[(arm_key, n)]["user_throughput_turns_per_min"])
            if (arm_key, n) in by_key
            else 0.0
            for n in concurrencies
        ]
        max_tpm = max(max_tpm, max(vals, default=0.0))
        bars = ax2.bar(
            x + offsets[idx], vals, width=width, color=color, label=arm_label, zorder=3
        )
        for bar, v in zip(bars, vals):
            ax2.annotate(
                f"{v:.1f}",
                xy=(bar.get_x() + bar.get_width() / 2.0, v),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.6,
                fontweight="bold",
                color="#1e293b",
            )

    ax2.set_xticks(x)
    ax2.set_xticklabels(
        [f"N = {n}\n({n * turns_per_sess} target turns)" for n in concurrencies]
    )
    ax2.set_ylabel("User-Facing Throughput (Completed Turns / min)")
    ax2.set_ylim(0, max(25.0, max_tpm * 1.24))
    ax2.set_title("Sustained User Throughput Across Fixed-Pool Oversubscription")
    ax2.grid(axis="y", color=C_LIGHT_GRID, linestyle="--", linewidth=0.8, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#e2e8f0")

    fig.suptitle(
        "Live GKE Fixed-Capacity Benchmark: 4-Slot gVisor Pool + 8x A100 Qwen3-32B (Live GKE)",
        fontsize=12.6,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_latency_and_resources(data: dict[str, Any], out_path: Path) -> None:
    """2x2 dashboard: Turn Latency, vLLM TTFT, Pool Multiplexing, Prefix Cache & KV Offload."""
    concurrencies, by_key = _index_cells(data)
    pool_cap = int(
        (data.get("fixed_pool") or {}).get("fixed_max_simultaneous_running_actors", 4)
    )

    fig, axes = plt.subplots(2, 2, figsize=(14.4, 9.6))
    ax_tl, ax_tr, ax_bl, ax_br = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    x = np.arange(len(concurrencies))
    width = 0.19
    offsets = np.linspace(-1.5 * width, 1.5 * width, len(ARM_ORDER))

    # Top-Left: Client Turn Latency p50 (s)
    max_lat_s = 0.0
    for idx, (arm_key, arm_label, color) in enumerate(ARM_ORDER):
        vals = []
        for n in concurrencies:
            c = by_key.get((arm_key, n))
            v = float(c["turn_latency_p50_ms"]) / 1000.0 if c and c.get("turn_latency_p50_ms") else 0.0
            vals.append(v)
        max_lat_s = max(max_lat_s, max(vals, default=0.0))
        bars = ax_tl.bar(x + offsets[idx], vals, width=width, color=color, label=arm_label, zorder=3)
        for bar, v in zip(bars, vals):
            if v > 0:
                ax_tl.annotate(
                    f"{v:.1f}s",
                    xy=(bar.get_x() + bar.get_width() / 2.0, v),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=7.3,
                    fontweight="bold",
                    color="#1e293b",
                )
    ax_tl.set_xticks(x)
    ax_tl.set_xticklabels([f"N = {n}" for n in concurrencies])
    ax_tl.set_ylabel("Completed-Turn Latency p50 (s)")
    ax_tl.set_ylim(0, max(15.0, max_lat_s * 1.28))
    ax_tl.set_title("Client End-to-End Turn Latency p50 (Completed Turns)")
    ax_tl.grid(axis="y", color=C_LIGHT_GRID, linestyle="--", linewidth=0.8, zorder=0)
    ax_tl.spines["top"].set_visible(False)
    ax_tl.spines["right"].set_visible(False)
    ax_tl.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#e2e8f0", ncol=2, fontsize=7.8)

    # Top-Right: Real vLLM TTFT p50 (ms)
    max_ttft = 0.0
    for idx, (arm_key, arm_label, color) in enumerate(ARM_ORDER):
        vals = []
        for n in concurrencies:
            c = by_key.get((arm_key, n))
            v = float(c["ttft_p50_ms"]) if c and c.get("ttft_p50_ms") is not None else 0.0
            vals.append(v)
        max_ttft = max(max_ttft, max(vals, default=0.0))
        bars = ax_tr.bar(x + offsets[idx], vals, width=width, color=color, label=arm_label, zorder=3)
        for bar, v in zip(bars, vals):
            if v > 0:
                ax_tr.annotate(
                    f"{v:.0f}",
                    xy=(bar.get_x() + bar.get_width() / 2.0, v),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=7.4,
                    fontweight="bold",
                    color="#1e293b",
                )
    ax_tr.set_xticks(x)
    ax_tr.set_xticklabels([f"N = {n}" for n in concurrencies])
    ax_tr.set_ylabel("vLLM TTFT p50 (ms)")
    ax_tr.set_ylim(0, max(250.0, max_ttft * 1.28))
    ax_tr.set_title("Real vLLM Time-to-First-Token p50 (Prometheus Histogram Delta)")
    ax_tr.grid(axis="y", color=C_LIGHT_GRID, linestyle="--", linewidth=0.8, zorder=0)
    ax_tr.spines["top"].set_visible(False)
    ax_tr.spines["right"].set_visible(False)
    ax_tr.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#e2e8f0", ncol=2, fontsize=7.8)

    # Bottom-Left: Peak Running Actors & Mid-LLM Suspends / Replay Hits (Plane A Proof)
    # Show Peak Running vs xplane Actor Suspends (secondary axis) for each arm at each N
    for idx, (arm_key, arm_label, color) in enumerate(ARM_ORDER):
        susp_vals = [
            int(by_key[(arm_key, n)]["xplane_deltas"]["actor_suspends"])
            if (arm_key, n) in by_key
            else 0
            for n in concurrencies
        ]
        bars = ax_bl.bar(
            x + offsets[idx], susp_vals, width=width, color=color, label=arm_label, zorder=3
        )
        for bar, n, v in zip(bars, concurrencies, susp_vals):
            c = by_key.get((arm_key, n))
            rep = int(c["xplane_deltas"]["replay_hits"]) if c else 0
            if v > 0:
                ax_bl.annotate(
                    f"{v}\n({rep}r)",
                    xy=(bar.get_x() + bar.get_width() / 2.0, v),
                    xytext=(0, 2),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=7.0,
                    fontweight="bold",
                    color="#1e293b",
                )
            else:
                ax_bl.annotate(
                    "0",
                    xy=(bar.get_x() + bar.get_width() / 2.0, 0),
                    xytext=(0, 2),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=7.2,
                    color="#64748b",
                )

    max_susp = max(
        (
            int(by_key[(ak, n)]["xplane_deltas"]["actor_suspends"])
            for ak, _, _ in ARM_ORDER
            for n in concurrencies
            if (ak, n) in by_key
        ),
        default=10,
    )
    ax_bl.set_xticks(x)
    ax_bl.set_xticklabels(
        [
            f"N = {n}\n(Peak RUNNING <= {pool_cap})"
            for n in concurrencies
        ]
    )
    ax_bl.set_ylabel("Live gVisor SuspendActor Count (r = Replay Hits)")
    ax_bl.set_ylim(0, max(12, max_susp * 1.32))
    ax_bl.set_title("Plane A Telemetry: Mid-LLM Actor Suspends & Replay Hits (Zero Dup LLM)")
    ax_bl.grid(axis="y", color=C_LIGHT_GRID, linestyle="--", linewidth=0.8, zorder=0)
    ax_bl.spines["top"].set_visible(False)
    ax_bl.spines["right"].set_visible(False)
    ax_bl.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#e2e8f0", ncol=2, fontsize=7.8)

    # Bottom-Right: vLLM Prefix Cache Hit Rate (%) & Plane B KV Prewarms
    for idx, (arm_key, arm_label, color) in enumerate(ARM_ORDER):
        hit_vals = [
            float(by_key[(arm_key, n)]["vllm_deltas"]["prefix_cache_hit_rate"]) * 100.0
            if (arm_key, n) in by_key
            else 0.0
            for n in concurrencies
        ]
        bars = ax_br.bar(
            x + offsets[idx], hit_vals, width=width, color=color, label=arm_label, zorder=3
        )
        for bar, n, v in zip(bars, concurrencies, hit_vals):
            c = by_key.get((arm_key, n))
            pre = int(c["xplane_deltas"]["kv_prewarms"]) if c else 0
            g2c_gb = float(c["vllm_deltas"]["kv_offload_gpu_to_cpu_bytes"]) / 1e9 if c else 0.0
            lbl = f"{v:.1f}%\n({pre}p)" if pre > 0 else f"{v:.1f}%"
            ax_br.annotate(
                lbl,
                xy=(bar.get_x() + bar.get_width() / 2.0, v),
                xytext=(0, 2),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.0,
                fontweight="bold",
                color="#1e293b",
            )
            _ = g2c_gb

    ax_br.set_xticks(x)
    ax_br.set_xticklabels([f"N = {n}" for n in concurrencies])
    ax_br.set_ylabel("vLLM Prefix Cache Hit Rate (%)  [p = KV Prewarms]")
    ax_br.set_ylim(0, 118)
    ax_br.set_title("Plane B Telemetry: vLLM Prefix Cache Hit Rate & Proactive KV Prewarms")
    ax_br.grid(axis="y", color=C_LIGHT_GRID, linestyle="--", linewidth=0.8, zorder=0)
    ax_br.spines["top"].set_visible(False)
    ax_br.spines["right"].set_visible(False)
    ax_br.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#e2e8f0", ncol=2, fontsize=7.8)

    fig.suptitle(
        "Live GKE Latency, vLLM TTFT & Cross-Plane Control Telemetry (8x A100 + gVisor Substrate)",
        fontsize=12.6,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Render live GKE fixed-capacity benchmark charts from raw JSON."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_RESULTS_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    if not args.input.is_file():
        print(f"ERROR: input JSON not found: {args.input}", file=sys.stderr)
        return 1

    with args.input.open("r", encoding="utf-8") as fh:
        data = json.load(fh)

    _apply_style()
    p1 = args.output_dir / "live_gke_capacity_sweep.png"
    p2 = args.output_dir / "live_gke_latency_and_resources.png"
    plot_capacity_sweep(data, p1)
    plot_latency_and_resources(data, p2)
    print(f"Rendered:\n  - {p1}\n  - {p2}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
