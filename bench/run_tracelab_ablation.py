#!/usr/bin/env python3
"""Deterministic TraceLab v0.0.2 5-arm cross-plane ablation simulator.

Evaluates dual-plane orchestration (Plane A: Actor Suspend/Prewarm during LLM
waits; Plane B: vLLM KV Offload/Prewarm during Tool waits) on the 200-session
stratified TraceLab v0.0.2 replay corpus using a strict, target-blind 50/50
session-level train/test split (100 train sessions, 100 held-out test sessions)
with zero data leakage.

Outputs:
  - bench/results/ablation_results.json
  - bench/results/predictor_accuracy.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_DATASET_PATH = Path(
    os.environ.get(
        "DATASET_PATH",
        str(Path.home() / "projects/benchmarks/run-20261208-kv-demotion-poc/data/replay_sessions.jsonl"),
    )
)
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "results"

# ---------------------------------------------------------------------------
# Calibrated GKE & vLLM Physics Constants (recorded verbatim in output JSON)
# ---------------------------------------------------------------------------

# Modeled H200 Qwen3-32B LLM throughput constants (120 ms base TTFT, 12,000 tok/s prefill, 50 tok/s decode)
BASE_TTFT_MS = 120.0
PREFILL_TOK_PER_SEC = 12_000.0
PREFIX_LOOKUP_MS_PER_TOK = 0.002
DECODE_TOK_PER_SEC = 50.0

# Actor resource footprint (Agent Substrate sandbox)
ACTOR_VCPU_ACTIVE = 2.0
ACTOR_RAM_GIB_ACTIVE = 4.0

# Exact Qwen3-32B BF16 GQA KV cache footprint per token:
# 2 (K & V) * 64 layers * 8 KV heads * 128 head_dim * 2 bytes (BF16) = 262,144 B/tok (256 KiB/tok)
KV_NUM_LAYERS = 64
KV_NUM_HEADS = 8
KV_HEAD_DIM = 128
KV_DTYPE_BYTES = 2
KV_BYTES_PER_TOKEN = 2 * KV_NUM_LAYERS * KV_NUM_HEADS * KV_HEAD_DIM * KV_DTYPE_BYTES
KV_GIB_PER_TOKEN = KV_BYTES_PER_TOKEN / float(1024**3)

# PCIe Gen5 HBM <-> Host-DRAM transfer bandwidth (vLLM OffloadingConnector TieringOffloadingSpec)
PCIE_GEN5_NOMINAL_GB_S = 32.0
PCIE_GEN5_SUSTAINED_GB_S = 24.0
PCIE_SUSTAINED_BYTES_PER_MS = (PCIE_GEN5_SUSTAINED_GB_S * 1e9) / 1000.0

# Single-replica HBM KV cache capacity budget
HBM_KV_CAPACITY_GIB = 80.0

# Clean-evict hold window for speculative KV prewarm (Host-DRAM retains immutable copy -> 0 ms drop)
KV_PREWARM_HOLD_WINDOW_MS = 1000.0

# Default decision thresholds (aligned with CPO types.go)
DEFAULT_SUSPEND_THRESHOLD_MS = 500.0
DEFAULT_KV_OFFLOAD_THRESHOLD_MS = 1500.0

SUSPEND_THRESHOLD_SWEEP_MS = [500.0, 1000.0, 1500.0, 2500.0, 5000.0]
KV_OFFLOAD_THRESHOLD_SWEEP_MS = [500.0, 1000.0, 1500.0, 3000.0, 5000.0]

ARMS = (
    "baseline",
    "plane_a_actor_only",
    "plane_b_kv_only",
    "combined_cross_plane",
    "oracle_upper_bound",
)


@dataclass(frozen=True)
class ActorLifecycleProfile:
    name: str
    provenance: str
    t_suspend_ms: float
    t_resume_ms: float
    http_readiness_margin_ms: float
    t_wake_total_ms: float


ACTOR_PROFILES: dict[str, ActorLifecycleProfile] = {
    "grpc_control_plane": ActorLifecycleProfile(
        name="grpc_control_plane",
        provenance=(
            "Prior gRPC control-plane measurement recorded in llmd-substrate-poc memory (b34fbee7): "
            "gRPC SuspendActor 64 ms, ResumeActor 93 ms + 200 ms HTTP readiness/replay margin "
            "(warm checkpoint/restore; archived cold-to-warm logs in "
            "llmd-substrate-poc/benchmarks/run-gke-live/ show 1,769-2,318 ms)"
        ),
        t_suspend_ms=64.0,
        t_resume_ms=93.0,
        http_readiness_margin_ms=200.0,
        t_wake_total_ms=293.0,
    ),
    "cli_http_wake": ActorLifecycleProfile(
        name="cli_http_wake",
        provenance=(
            "Prior CLI/HTTP wake measurement recorded on GKE always-on-agents (poc-ab-51ea): "
            "CLI suspend 182 ms, full HTTP wake 803 ms (warm restore; archived cold-to-warm logs in "
            "llmd-substrate-poc/benchmarks/run-gke-live/ show 1,769-2,318 ms)"
        ),
        t_suspend_ms=182.0,
        t_resume_ms=803.0,
        http_readiness_margin_ms=0.0,
        t_wake_total_ms=803.0,
    ),
}


def percentile(values: list[float], p: float) -> float:
    """Linear-interpolation percentile matching numpy/Go tracelab.go."""
    if not values:
        return 0.0
    s = sorted(values)
    if p <= 0.0:
        return s[0]
    if p >= 1.0:
        return s[-1]
    idx = p * (len(s) - 1)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return s[lo]
    w = idx - lo
    return s[lo] * (1.0 - w) + s[hi] * w


def round4(val: float) -> float:
    r = round(val, 4)
    return 0.0 if r == 0.0 else r


def round2(val: float) -> float:
    r = round(val, 2)
    return 0.0 if r == 0.0 else r


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_sessions(path: Path) -> list[dict[str, Any]]:
    """Load TraceLab JSONL sessions; fail hard if file is missing or malformed."""
    if not path.is_file():
        raise FileNotFoundError(f"TraceLab dataset not found: {path}")
    sessions: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_no} of {path}: {exc}") from exc
            if not rec.get("session_id") or "rounds" not in rec:
                raise ValueError(f"Missing session_id or rounds on line {line_no} of {path}")
            sessions.append(rec)
    if not sessions:
        raise ValueError(f"Dataset {path} contains 0 sessions")
    return sessions


def split_sessions_stratified_50_50(
    sessions: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministic, target-blind 50/50 session-level split stratified by provider.

    Sorts sessions within each provider lexicographically by deterministic
    SHA-256-derived session_id (independent of outcomes) and alternates by
    sorted index (even -> train, odd -> test).
    """
    by_provider: dict[str, list[dict[str, Any]]] = {}
    for s in sessions:
        prov = str(s.get("provider", "unknown")).strip().lower()
        by_provider.setdefault(prov, []).append(s)

    train: list[dict[str, Any]] = []
    test: list[dict[str, Any]] = []
    for prov in sorted(by_provider):
        group = sorted(by_provider[prov], key=lambda x: str(x["session_id"]))
        for idx, sess in enumerate(group):
            if idx % 2 == 0:
                train.append(sess)
            else:
                test.append(sess)

    train_ids = {s["session_id"] for s in train}
    test_ids = {s["session_id"] for s in test}
    if train_ids & test_ids:
        raise AssertionError("Train and test session splits are not disjoint")
    if len(train_ids) + len(test_ids) != len(sessions):
        raise AssertionError("Duplicate session_id detected in dataset")
    return train, test


def compute_round_llm_timing(round_rec: dict[str, Any]) -> tuple[float, float, float]:
    """Return calibrated (ttft_ms, decode_ms, total_llm_ms) for a TraceLab round."""
    newly_append = max(int(round_rec.get("newly_append_tokens", 0)), 0)
    prefix = max(int(round_rec.get("prefix_tokens", 0)), 0)
    output_tokens = max(int(round_rec.get("output_tokens", 0)), 0)

    ttft_ms = (
        BASE_TTFT_MS
        + (newly_append / PREFILL_TOK_PER_SEC) * 1000.0
        + prefix * PREFIX_LOOKUP_MS_PER_TOK
    )
    decode_ms = (output_tokens / DECODE_TOK_PER_SEC) * 1000.0
    return ttft_ms, decode_ms, ttft_ms + decode_ms


def estimate_frame1_fraction(round_rec: dict[str, Any]) -> float:
    """Deterministic Frame-1 tool-call decode fraction in [0.35, 0.65] (matches tracelab.go)."""
    tool_calls = round_rec.get("tool_calls") or []
    base = 0.50
    if tool_calls:
        first_tool = str(tool_calls[0].get("tool_name", "")).strip().lower()
        if first_tool in ("write", "edit", "multiedit", "notebookedit", "apply_patch"):
            base = 0.40
        elif first_tool in ("bash", "shell", "shell_command", "exec_command", "exec", "write_stdin"):
            base = 0.48
        elif first_tool in ("read", "grep", "glob"):
            base = 0.57
        else:
            base = 0.52
    if len(tool_calls) > 1:
        base -= 0.04 * min(len(tool_calls) - 1, 3)

    seed = abs(
        int(round_rec.get("round_pk", 0))
        + int(round_rec.get("round_index", 0)) * 31
        + int(round_rec.get("output_tokens", 0)) * 7
    )
    jitter = ((seed % 9) - 4.0) * 0.01
    return min(0.65, max(0.35, base + jitter))


def _bucket_input(tok: int) -> int:
    if tok < 16_000:
        return 0
    if tok < 32_000:
        return 1
    if tok < 64_000:
        return 2
    return 3


def _bucket_append(tok: int) -> int:
    if tok < 2_000:
        return 0
    if tok < 8_000:
        return 1
    return 2


def _bucket_output(tok: float) -> int:
    if tok < 100:
        return 0
    if tok < 300:
        return 1
    if tok < 700:
        return 2
    return 3


@dataclass(frozen=True)
class QuantileSummary:
    count: int
    mean_ms: float
    p25_ms: float
    p50_ms: float
    p75_ms: float
    p90_ms: float


def _summarize(samples: list[float]) -> QuantileSummary:
    if not samples:
        return QuantileSummary(0, 0.0, 0.0, 0.0, 0.0, 0.0)
    return QuantileSummary(
        count=len(samples),
        mean_ms=statistics.mean(samples),
        p25_ms=percentile(samples, 0.25),
        p50_ms=percentile(samples, 0.50),
        p75_ms=percentile(samples, 0.75),
        p90_ms=percentile(samples, 0.90),
    )


class CausalTraceLabPredictor:
    """Strictly causal empirical latency predictor fitted ONLY on training sessions.

    Zero target leakage:
      - At PreRequest (Plane A), predicts decode duration using ONLY prompt token
        buckets, provider, and the session's prior-round causal EWMA of output
        tokens (never peeks at the current round's true output_tokens).
      - At ResponseComplete (Plane B), predicts tool wall span using ONLY the
        emitted tool_names' empirical quantiles learned from training tool calls.
    """

    MIN_BUCKET_SAMPLES = 5

    def __init__(self) -> None:
        self._dec_b4: dict[tuple[str, int, int, int], QuantileSummary] = {}
        self._dec_b3: dict[tuple[str, int, int], QuantileSummary] = {}
        self._dec_b2: dict[tuple[str, int], QuantileSummary] = {}
        self._dec_b1: dict[str, QuantileSummary] = {}
        self._dec_global: QuantileSummary = QuantileSummary(0, 0.0, 0.0, 0.0, 0.0, 0.0)

        self._tool_stats: dict[str, QuantileSummary] = {}
        self._tool_global: QuantileSummary = QuantileSummary(0, 0.0, 0.0, 0.0, 0.0, 0.0)

        self.train_sessions = 0
        self.train_rounds = 0
        self.train_tool_calls = 0

    @classmethod
    def fit(cls, train_sessions: list[dict[str, Any]]) -> "CausalTraceLabPredictor":
        if not train_sessions:
            raise ValueError("Cannot fit CausalTraceLabPredictor on empty training set")
        pred = cls()
        pred.train_sessions = len(train_sessions)

        raw_b4: dict[tuple[str, int, int, int], list[float]] = {}
        raw_b3: dict[tuple[str, int, int], list[float]] = {}
        raw_b2: dict[tuple[str, int], list[float]] = {}
        raw_b1: dict[str, list[float]] = {}
        raw_glob: list[float] = []

        raw_tools: dict[str, list[float]] = {}
        raw_all_tools: list[float] = []

        for sess in train_sessions:
            prov = str(sess.get("provider", "unknown")).strip().lower()
            prev_out_ewma: float | None = None
            for r in sess["rounds"]:
                _, dec_ms, _ = compute_round_llm_timing(r)
                in_b = _bucket_input(int(r.get("input_tokens_total", 0)))
                app_b = _bucket_append(int(r.get("newly_append_tokens", 0)))
                prev_b = _bucket_output(prev_out_ewma) if prev_out_ewma is not None else -1

                raw_b4.setdefault((prov, in_b, app_b, prev_b), []).append(dec_ms)
                raw_b3.setdefault((prov, in_b, prev_b), []).append(dec_ms)
                raw_b2.setdefault((prov, prev_b), []).append(dec_ms)
                raw_b1.setdefault(prov, []).append(dec_ms)
                raw_glob.append(dec_ms)
                pred.train_rounds += 1

                out_tok = float(max(int(r.get("output_tokens", 0)), 0))
                prev_out_ewma = out_tok if prev_out_ewma is None else 0.5 * out_tok + 0.5 * prev_out_ewma

                for tc in r.get("tool_calls") or []:
                    tname = str(tc.get("tool_name", "")).strip().lower()
                    if not tname:
                        continue
                    lat = float(max(int(tc.get("tool_wall_latency_ms", 0)), 0))
                    raw_tools.setdefault(tname, []).append(lat)
                    raw_all_tools.append(lat)
                    pred.train_tool_calls += 1

        pred._dec_b4 = {k: _summarize(v) for k, v in raw_b4.items()}
        pred._dec_b3 = {k: _summarize(v) for k, v in raw_b3.items()}
        pred._dec_b2 = {k: _summarize(v) for k, v in raw_b2.items()}
        pred._dec_b1 = {k: _summarize(v) for k, v in raw_b1.items()}
        pred._dec_global = _summarize(raw_glob)

        pred._tool_stats = {k: _summarize(v) for k, v in raw_tools.items()}
        pred._tool_global = _summarize(raw_all_tools)
        return pred

    def predict_llm(
        self,
        provider: str,
        input_tokens_total: int,
        prefix_tokens: int,
        newly_append_tokens: int,
        prev_output_ewma: float | None,
    ) -> dict[str, Any]:
        """Causal PreRequest LLM latency prediction (never inspects current output_tokens)."""
        prov = provider.strip().lower()
        ttft_ms = (
            BASE_TTFT_MS
            + (max(newly_append_tokens, 0) / PREFILL_TOK_PER_SEC) * 1000.0
            + max(prefix_tokens, 0) * PREFIX_LOOKUP_MS_PER_TOK
        )
        in_b = _bucket_input(max(input_tokens_total, 0))
        app_b = _bucket_append(max(newly_append_tokens, 0))
        prev_b = _bucket_output(prev_output_ewma) if prev_output_ewma is not None else -1

        bucket_level = "global"
        summary = self._dec_global
        k4 = (prov, in_b, app_b, prev_b)
        k3 = (prov, in_b, prev_b)
        k2 = (prov, prev_b)
        if k4 in self._dec_b4 and self._dec_b4[k4].count >= self.MIN_BUCKET_SAMPLES:
            summary = self._dec_b4[k4]
            bucket_level = "4d"
        elif k3 in self._dec_b3 and self._dec_b3[k3].count >= self.MIN_BUCKET_SAMPLES:
            summary = self._dec_b3[k3]
            bucket_level = "3d"
        elif k2 in self._dec_b2 and self._dec_b2[k2].count >= self.MIN_BUCKET_SAMPLES:
            summary = self._dec_b2[k2]
            bucket_level = "2d"
        elif prov in self._dec_b1 and self._dec_b1[prov].count >= 1:
            summary = self._dec_b1[prov]
            bucket_level = "1d"

        return {
            "ttft_ms": ttft_ms,
            "estimated_ms": ttft_ms + summary.mean_ms,
            "mean_ms": ttft_ms + summary.mean_ms,
            "p25_ms": ttft_ms + summary.p25_ms,
            "p50_ms": ttft_ms + summary.p50_ms,
            "p75_ms": ttft_ms + summary.p75_ms,
            "p90_ms": ttft_ms + summary.p90_ms,
            "bucket_level": bucket_level,
            "sample_count": summary.count,
        }

    def predict_tool_round(self, tool_names: list[str]) -> dict[str, Any]:
        """Causal ResponseComplete tool wall-span prediction (parallel max across round tools)."""
        if not tool_names:
            return {
                "estimated_ms": 0.0,
                "p25_ms": 0.0,
                "p50_ms": 0.0,
                "p75_ms": 0.0,
                "p90_ms": 0.0,
                "mean_ms": 0.0,
                "dominant_tool": "",
                "sample_count": 0,
            }

        best_p75 = -1.0
        best_p50 = 0.0
        best_p25 = 0.0
        best_p90 = 0.0
        best_mean = 0.0
        dominant = ""
        dominant_count = 0

        for raw_name in tool_names:
            norm = raw_name.strip().lower()
            st = self._tool_stats.get(norm, self._tool_global)
            if st.p75_ms > best_p75:
                best_p75 = st.p75_ms
                best_p50 = st.p50_ms
                best_p25 = st.p25_ms
                best_p90 = st.p90_ms
                best_mean = st.mean_ms
                dominant = norm
                dominant_count = st.count

        return {
            # Use p75 as the decision estimate (aligned with CPO predictor.go) to capture
            # heavy-tailed shell/network tools while keeping fast Read/Edit/Grep in HBM.
            "estimated_ms": best_p75,
            "p25_ms": best_p25,
            "p50_ms": best_p50,
            "p75_ms": best_p75,
            "p90_ms": best_p90,
            "mean_ms": best_mean,
            "dominant_tool": dominant,
            "sample_count": dominant_count,
        }

    def learned_tool_table(self) -> dict[str, dict[str, Any]]:
        return {
            name: {
                "train_count": st.count,
                "train_mean_ms": round2(st.mean_ms),
                "train_p50_ms": round2(st.p50_ms),
                "train_p75_ms": round2(st.p75_ms),
                "train_p90_ms": round2(st.p90_ms),
            }
            for name, st in sorted(
                self._tool_stats.items(), key=lambda kv: (-kv[1].count, kv[0])
            )
        }


def _binary_classification_metrics(
    actuals: list[float],
    predictions: list[float],
    threshold_ms: float,
    weights: list[float] | None = None,
) -> dict[str, Any]:
    tp = fp = tn = fn = 0
    pos_weight_total = 0.0
    pos_weight_captured = 0.0
    for idx, (act, pred) in enumerate(zip(actuals, predictions)):
        act_pos = act > threshold_ms
        pred_pos = pred > threshold_ms
        w = weights[idx] if weights is not None else act
        if act_pos:
            pos_weight_total += w
            if pred_pos:
                pos_weight_captured += w
        if act_pos and pred_pos:
            tp += 1
        elif not act_pos and pred_pos:
            fp += 1
        elif not act_pos and not pred_pos:
            tn += 1
        else:
            fn += 1

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    accuracy = (tp + tn) / max(len(actuals), 1)
    weighted_recall = (
        pos_weight_captured / pos_weight_total if pos_weight_total > 0 else 0.0
    )
    return {
        "threshold_ms": threshold_ms,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": round4(precision),
        "recall": round4(recall),
        "f1": round4(f1),
        "accuracy": round4(accuracy),
        "wall_time_weighted_recall": round4(weighted_recall),
    }


def evaluate_predictor_holdout(
    predictor: CausalTraceLabPredictor,
    test_sessions: list[dict[str, Any]],
) -> dict[str, Any]:
    """Evaluate causal LLM and Tool predictors strictly on held-out test sessions."""
    llm_actual: list[float] = []
    llm_pred_mean: list[float] = []
    llm_pred_p50: list[float] = []
    llm_bucket_hits: dict[str, int] = {}

    tool_actual: list[float] = []
    tool_pred_p75: list[float] = []
    tool_pred_p50: list[float] = []
    test_tool_latencies: dict[str, list[float]] = {}

    for sess in test_sessions:
        prov = str(sess.get("provider", "unknown")).strip().lower()
        prev_out_ewma: float | None = None
        for r in sess["rounds"]:
            _, _, actual_llm_ms = compute_round_llm_timing(r)
            pred = predictor.predict_llm(
                provider=prov,
                input_tokens_total=int(r.get("input_tokens_total", 0)),
                prefix_tokens=int(r.get("prefix_tokens", 0)),
                newly_append_tokens=int(r.get("newly_append_tokens", 0)),
                prev_output_ewma=prev_out_ewma,
            )
            llm_actual.append(actual_llm_ms)
            llm_pred_mean.append(pred["mean_ms"])
            llm_pred_p50.append(pred["p50_ms"])
            lvl = pred["bucket_level"]
            llm_bucket_hits[lvl] = llm_bucket_hits.get(lvl, 0) + 1

            out_tok = float(max(int(r.get("output_tokens", 0)), 0))
            prev_out_ewma = out_tok if prev_out_ewma is None else 0.5 * out_tok + 0.5 * prev_out_ewma

            tcalls = r.get("tool_calls") or []
            if tcalls:
                tnames = [str(tc.get("tool_name", "")) for tc in tcalls]
                tpred = predictor.predict_tool_round(tnames)
                tool_actual.append(float(max(int(r.get("round_tool_wall_span_ms", 0)), 0)))
                tool_pred_p75.append(tpred["p75_ms"])
                tool_pred_p50.append(tpred["p50_ms"])
                for tc in tcalls:
                    norm = str(tc.get("tool_name", "")).strip().lower()
                    if norm:
                        test_tool_latencies.setdefault(norm, []).append(
                            float(max(int(tc.get("tool_wall_latency_ms", 0)), 0))
                        )

    def reg_metrics(actuals: list[float], preds: list[float]) -> dict[str, Any]:
        errs = [p - a for a, p in zip(actuals, preds)]
        abs_errs = [abs(e) for e in errs]
        sq_errs = [e * e for e in errs]
        return {
            "count": len(actuals),
            "mae_ms": round2(statistics.mean(abs_errs)) if abs_errs else 0.0,
            "median_ae_ms": round2(percentile(abs_errs, 0.50)),
            "p90_ae_ms": round2(percentile(abs_errs, 0.90)),
            "rmse_ms": round2(math.sqrt(statistics.mean(sq_errs))) if sq_errs else 0.0,
            "bias_ms": round2(statistics.mean(errs)) if errs else 0.0,
        }

    train_table = predictor.learned_tool_table()
    top_tools_comparison: list[dict[str, Any]] = []
    for tname, tinfo in list(train_table.items())[:15]:
        test_vals = test_tool_latencies.get(tname, [])
        top_tools_comparison.append(
            {
                "tool_name": tname,
                **tinfo,
                "test_count": len(test_vals),
                "test_p50_ms": round2(percentile(test_vals, 0.50)) if test_vals else None,
                "test_p75_ms": round2(percentile(test_vals, 0.75)) if test_vals else None,
                "test_p90_ms": round2(percentile(test_vals, 0.90)) if test_vals else None,
            }
        )

    return {
        "llm_predictor": {
            "estimator_for_suspend_and_prewarm": "conditional_mean_4d_causal_bucket",
            "regression_mean_estimator": reg_metrics(llm_actual, llm_pred_mean),
            "regression_p50_estimator": reg_metrics(llm_actual, llm_pred_p50),
            "bucket_level_usage": llm_bucket_hits,
            "suspend_classification_by_threshold": {
                str(int(th)): _binary_classification_metrics(llm_actual, llm_pred_mean, th)
                for th in SUSPEND_THRESHOLD_SWEEP_MS
            },
        },
        "tool_predictor": {
            "estimator_for_kv_offload": "per_tool_p75_parallel_max",
            "regression_p75_estimator": reg_metrics(tool_actual, tool_pred_p75),
            "regression_p50_estimator": reg_metrics(tool_actual, tool_pred_p50),
            "kv_offload_classification_by_threshold": {
                str(int(th)): _binary_classification_metrics(tool_actual, tool_pred_p75, th)
                for th in KV_OFFLOAD_THRESHOLD_SWEEP_MS
            },
            "top_tools_train_vs_test": top_tools_comparison,
        },
    }


def _simulate_plane_a_round(
    t_llm_ms: float,
    t_suspend_ms: float,
    t_wake_ms: float,
    mode: str,
    e_llm_decision_ms: float,
    e_llm_prewarm_ms: float,
    suspend_threshold_ms: float,
    frame1_abs_ms: float | None = None,
) -> tuple[float, float, bool, bool, float]:
    """Simulate Plane A actor lifecycle for one LLM round.

    Returns:
        (active_llm_ms, suspended_ms, did_suspend, prewarm_hit, added_wake_latency_ms)

    Invariants:
        - active_llm_ms >= 0, suspended_ms >= 0, added_wake_latency_ms >= 0
        - For oracle: active_llm_ms <= any non-oracle mode for every round.
    """
    if mode == "off":
        return t_llm_ms, 0.0, False, False, 0.0

    if mode == "oracle":
        if t_llm_ms > t_suspend_ms + t_wake_ms:
            suspended_ms = t_llm_ms - t_suspend_ms - t_wake_ms
            return t_suspend_ms + t_wake_ms, suspended_ms, True, True, 0.0
        return t_llm_ms, 0.0, False, False, 0.0

    # Predicted modes (predictor_mean, predictor_p50, demand_wake_on_complete, sse_frame1_streaming)
    # Aligned with xplane pkg/policy/policy.go:864 (suspend when waitEstMs >= threshold).
    if e_llm_decision_ms < suspend_threshold_ms:
        return t_llm_ms, 0.0, False, False, 0.0

    if mode == "demand_wake_on_complete":
        t_prewarm_start = float("inf")
    elif mode == "sse_frame1_streaming":
        if frame1_abs_ms is not None and frame1_abs_ms > 0.0:
            t_prewarm_start = max(t_suspend_ms, frame1_abs_ms)
        else:
            # No tool call in this round -> wake on completion
            t_prewarm_start = float("inf")
    else:
        # Open-loop predictor timer: lead = T_wake_total
        t_prewarm_start = max(t_suspend_ms, e_llm_prewarm_ms - t_wake_ms)

    if t_llm_ms <= t_suspend_ms:
        # LLM completed while suspend was still in flight -> immediate wake after suspend finishes
        t_actor_ready = t_suspend_ms + t_wake_ms
        suspended_ms = 0.0
        added_wake_ms = max(0.0, t_actor_ready - t_llm_ms)
        active_llm_ms = t_suspend_ms + t_wake_ms
        return active_llm_ms, suspended_ms, True, False, added_wake_ms

    if t_prewarm_start <= t_llm_ms:
        suspended_ms = t_prewarm_start - t_suspend_ms
        t_actor_ready = t_prewarm_start + t_wake_ms
        if t_actor_ready <= t_llm_ms:
            # Prewarm hit: actor woke early and waited on CPO pending waiter channel -> 0 wake stall
            added_wake_ms = 0.0
            active_llm_ms = t_llm_ms - suspended_ms
            return active_llm_ms, suspended_ms, True, True, added_wake_ms
        # Partial overlap: prewarm started before LLM finished, completed shortly after
        added_wake_ms = t_actor_ready - t_llm_ms
        active_llm_ms = t_suspend_ms + t_wake_ms
        return active_llm_ms, suspended_ms, True, False, added_wake_ms

    # LLM finished before scheduled prewarm timer -> CPO cancels timer and wakes immediately
    suspended_ms = t_llm_ms - t_suspend_ms
    added_wake_ms = t_wake_ms
    active_llm_ms = t_suspend_ms + t_wake_ms
    return active_llm_ms, suspended_ms, True, False, added_wake_ms


def _simulate_plane_b_round(
    t_tool_ms: float,
    kv_gib: float,
    t_xfer_ms: float,
    mode: str,
    e_tool_decision_ms: float,
    e_tool_prewarm_ms: float,
    kv_offload_threshold_ms: float,
    hold_window_ms: float = KV_PREWARM_HOLD_WINDOW_MS,
) -> tuple[float, bool, bool, float]:
    """Simulate Plane B vLLM KV offload/prewarm during a round's tool wait.

    Returns:
        (hbm_tool_gib_sec, did_offload, kv_prewarm_hit, kv_reload_stall_ms)

    Invariants:
        - For oracle: hbm_tool_gib_sec <= any non-oracle mode for every round.
        - When t_tool_ms <= 0: returns (0.0, False, False, 0.0).
    """
    if t_tool_ms <= 0.0:
        return 0.0, False, False, 0.0

    if mode == "off":
        return kv_gib * (t_tool_ms / 1000.0), False, False, 0.0

    if mode == "oracle":
        if t_tool_ms > 2.0 * t_xfer_ms:
            return kv_gib * ((2.0 * t_xfer_ms) / 1000.0), True, True, 0.0
        return kv_gib * (t_tool_ms / 1000.0), False, False, 0.0

    # Predicted mode
    if e_tool_decision_ms <= kv_offload_threshold_ms:
        return kv_gib * (t_tool_ms / 1000.0), False, False, 0.0

    if t_tool_ms <= t_xfer_ms:
        # Tool finished while async offload DMA was still in flight -> blocks still in HBM, 0 stall
        return kv_gib * (t_tool_ms / 1000.0), True, False, 0.0

    t_prewarm_start = max(t_xfer_ms, e_tool_prewarm_ms - t_xfer_ms)
    if t_tool_ms < t_prewarm_start:
        # Tool finished before scheduled KV prewarm -> demand reload at t_tool_ms
        hbm_occ_ms = 2.0 * t_xfer_ms
        return kv_gib * (hbm_occ_ms / 1000.0), True, False, t_xfer_ms

    t_kv_ready = t_prewarm_start + t_xfer_ms
    if t_tool_ms <= t_kv_ready + hold_window_ms:
        if t_kv_ready <= t_tool_ms:
            # Prewarm hit: KV back in HBM before tool finished -> 0 reload stall
            hbm_occ_ms = t_xfer_ms + (t_tool_ms - t_prewarm_start)
            return kv_gib * (hbm_occ_ms / 1000.0), True, True, 0.0
        # Partial reload overlap
        stall_ms = t_kv_ready - t_tool_ms
        hbm_occ_ms = 2.0 * t_xfer_ms
        return kv_gib * (hbm_occ_ms / 1000.0), True, False, stall_ms

    # Heavy-tail tool still running past speculative prewarm hold window:
    # Host-DRAM retains immutable copy -> clean HBM drop (0 ms write-back), demand reload at t_tool_ms
    hbm_occ_ms = 3.0 * t_xfer_ms + hold_window_ms
    return kv_gib * (hbm_occ_ms / 1000.0), True, False, t_xfer_ms


def simulate_arm(
    arm: str,
    sessions: list[dict[str, Any]],
    predictor: CausalTraceLabPredictor,
    profile: ActorLifecycleProfile,
    suspend_threshold_ms: float,
    kv_offload_threshold_ms: float,
    plane_a_prewarm_strategy: str = "predictor_mean",
    baseline_ref: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run deterministic discrete-event simulation for one ablation arm."""
    if arm not in ARMS:
        raise ValueError(f"Unknown arm: {arm}")

    if arm == "baseline":
        plane_a_mode = "off"
        plane_b_mode = "off"
    elif arm == "plane_a_actor_only":
        plane_a_mode = plane_a_prewarm_strategy
        plane_b_mode = "off"
    elif arm == "plane_b_kv_only":
        plane_a_mode = "off"
        plane_b_mode = "predicted"
    elif arm == "combined_cross_plane":
        plane_a_mode = plane_a_prewarm_strategy
        plane_b_mode = "predicted"
    else:
        plane_a_mode = "oracle"
        plane_b_mode = "oracle"

    total_rounds = 0
    total_tool_rounds = 0
    active_actor_ms = 0.0
    suspended_actor_ms = 0.0
    suspend_count = 0
    actor_prewarm_hits = 0
    added_wake_latencies_ms: list[float] = []

    hbm_llm_gib_sec = 0.0
    hbm_tool_gib_sec = 0.0
    kv_offload_count = 0
    kv_prewarm_hits = 0
    kv_reload_stalls_ms: list[float] = []

    cross_plane_kv_stall_actor_ms = 0.0
    cross_plane_wake_stall_hbm_gib_sec = 0.0

    turn_durations_ms: list[float] = []
    baseline_turn_durations_ms: list[float] = []

    for sess in sessions:
        prov = str(sess.get("provider", "unknown")).strip().lower()
        prev_out_ewma: float | None = None

        for r in sess["rounds"]:
            total_rounds += 1
            ttft_ms, decode_ms, t_llm_ms = compute_round_llm_timing(r)
            tcalls = r.get("tool_calls") or []
            has_tools = len(tcalls) > 0
            t_tool_ms = float(max(int(r.get("round_tool_wall_span_ms", 0)), 0)) if has_tools else 0.0
            if has_tools:
                total_tool_rounds += 1

            in_tok = max(int(r.get("input_tokens_total", 0)), 0)
            out_tok = max(int(r.get("output_tokens", 0)), 0)
            kv_tok_after_llm = in_tok + out_tok
            kv_bytes = kv_tok_after_llm * KV_BYTES_PER_TOKEN
            kv_gib = kv_tok_after_llm * KV_GIB_PER_TOKEN
            t_xfer_ms = kv_bytes / PCIE_SUSTAINED_BYTES_PER_MS

            # Active LLM HBM residency (invariant across arms: KV is actively computed in HBM)
            round_llm_hbm_gib_sec = (
                (ttft_ms / 1000.0) * (in_tok * KV_GIB_PER_TOKEN)
                + (decode_ms / 1000.0) * ((in_tok + 0.5 * out_tok) * KV_GIB_PER_TOKEN)
            )
            hbm_llm_gib_sec += round_llm_hbm_gib_sec

            # Causal Plane A prediction (strictly before observing current output_tokens)
            llm_pred = predictor.predict_llm(
                provider=prov,
                input_tokens_total=in_tok,
                prefix_tokens=max(int(r.get("prefix_tokens", 0)), 0),
                newly_append_tokens=max(int(r.get("newly_append_tokens", 0)), 0),
                prev_output_ewma=prev_out_ewma,
            )
            e_llm_decision = llm_pred["mean_ms"]
            e_llm_prewarm = (
                llm_pred["p50_ms"]
                if plane_a_prewarm_strategy == "predictor_p50"
                else llm_pred["mean_ms"]
            )
            frame1_abs_ms = (
                ttft_ms + decode_ms * estimate_frame1_fraction(r) if has_tools else None
            )

            act_llm_ms, sus_ms, did_sus, a_hit, add_wake_ms = _simulate_plane_a_round(
                t_llm_ms=t_llm_ms,
                t_suspend_ms=profile.t_suspend_ms,
                t_wake_ms=profile.t_wake_total_ms,
                mode=plane_a_mode,
                e_llm_decision_ms=e_llm_decision,
                e_llm_prewarm_ms=e_llm_prewarm,
                suspend_threshold_ms=suspend_threshold_ms,
                frame1_abs_ms=frame1_abs_ms,
            )

            active_actor_ms += act_llm_ms + t_tool_ms
            suspended_actor_ms += sus_ms
            if did_sus:
                suspend_count += 1
                if a_hit:
                    actor_prewarm_hits += 1
            added_wake_latencies_ms.append(add_wake_ms)

            # Causal Plane B prediction (at ResponseComplete, observing emitted tool names only)
            tool_names = [str(tc.get("tool_name", "")) for tc in tcalls]
            tool_pred = predictor.predict_tool_round(tool_names)

            round_tool_hbm, did_offload, kv_hit, kv_stall_ms = _simulate_plane_b_round(
                t_tool_ms=t_tool_ms,
                kv_gib=kv_gib,
                t_xfer_ms=t_xfer_ms,
                mode=plane_b_mode,
                e_tool_decision_ms=tool_pred["p75_ms"],
                e_tool_prewarm_ms=tool_pred["p75_ms"],
                kv_offload_threshold_ms=kv_offload_threshold_ms,
            )
            hbm_tool_gib_sec += round_tool_hbm
            if did_offload:
                kv_offload_count += 1
                if kv_hit:
                    kv_prewarm_hits += 1
            if has_tools:
                kv_reload_stalls_ms.append(kv_stall_ms)

            # Track secondary cross-plane stall coupling transparently
            cross_plane_kv_stall_actor_ms += kv_stall_ms
            cross_plane_wake_stall_hbm_gib_sec += kv_gib * (add_wake_ms / 1000.0)

            base_turn_ms = t_llm_ms + t_tool_ms
            arm_turn_ms = base_turn_ms + add_wake_ms + kv_stall_ms
            baseline_turn_durations_ms.append(base_turn_ms)
            turn_durations_ms.append(arm_turn_ms)

            # Update strictly causal session output-token EWMA AFTER round completes
            prev_out_ewma = (
                float(out_tok)
                if prev_out_ewma is None
                else 0.5 * float(out_tok) + 0.5 * prev_out_ewma
            )

    active_actor_sec = active_actor_ms / 1000.0
    suspended_actor_sec = suspended_actor_ms / 1000.0
    actor_vcpu_sec = active_actor_sec * ACTOR_VCPU_ACTIVE
    actor_ram_gib_sec = active_actor_sec * ACTOR_RAM_GIB_ACTIVE

    hbm_gib_sec = hbm_llm_gib_sec + hbm_tool_gib_sec
    total_wall_sec = sum(turn_durations_ms) / 1000.0
    baseline_wall_sec = sum(baseline_turn_durations_ms) / 1000.0

    if baseline_ref is None:
        base_vcpu_sec = actor_vcpu_sec
        base_hbm_gib_sec = hbm_gib_sec
        base_tool_hbm_gib_sec = hbm_tool_gib_sec
        base_turn_total_ms = sum(baseline_turn_durations_ms)
    else:
        base_vcpu_sec = baseline_ref["actor_vcpu_sec"]
        base_hbm_gib_sec = baseline_ref["hbm_gib_sec"]
        base_tool_hbm_gib_sec = baseline_ref["tool_idle_hbm_gib_sec"]
        base_turn_total_ms = baseline_ref["_raw_total_turn_ms"]

    actor_vcpu_savings_pct = (
        (1.0 - actor_vcpu_sec / base_vcpu_sec) * 100.0 if base_vcpu_sec > 0 else 0.0
    )
    hbm_gib_sec_savings_pct = (
        (1.0 - hbm_gib_sec / base_hbm_gib_sec) * 100.0 if base_hbm_gib_sec > 0 else 0.0
    )
    tool_idle_hbm_savings_pct = (
        (1.0 - hbm_tool_gib_sec / base_tool_hbm_gib_sec) * 100.0
        if base_tool_hbm_gib_sec > 0
        else 0.0
    )
    effective_kv_concurrency_multiplier = (
        base_hbm_gib_sec / hbm_gib_sec if hbm_gib_sec > 0 else 1.0
    )
    mean_hbm_gib_per_session = hbm_gib_sec / baseline_wall_sec if baseline_wall_sec > 0 else 0.0
    avg_concurrent_sessions_in_80gib_hbm = (
        HBM_KV_CAPACITY_GIB / mean_hbm_gib_per_session if mean_hbm_gib_per_session > 0 else 0.0
    )

    arm_turn_total_ms = sum(turn_durations_ms)
    net_latency_overhead_pct = (
        ((arm_turn_total_ms - base_turn_total_ms) / base_turn_total_ms) * 100.0
        if base_turn_total_ms > 0
        else 0.0
    )

    return {
        "arm": arm,
        "rounds_evaluated": total_rounds,
        "tool_rounds_evaluated": total_tool_rounds,
        # Actor Plane metrics
        "active_actor_sec": round2(active_actor_sec),
        "suspended_actor_sec": round2(suspended_actor_sec),
        "actor_vcpu_sec": round2(actor_vcpu_sec),
        "actor_ram_gib_sec": round2(actor_ram_gib_sec),
        "actor_vcpu_savings_pct": round2(actor_vcpu_savings_pct),
        "suspend_count": suspend_count,
        "prewarm_hit_rate": round4(actor_prewarm_hits / suspend_count) if suspend_count > 0 else 0.0,
        "added_wake_latency_p50_ms": round2(percentile(added_wake_latencies_ms, 0.50)),
        "added_wake_latency_p90_ms": round2(percentile(added_wake_latencies_ms, 0.90)),
        "added_wake_latency_mean_ms": round2(statistics.mean(added_wake_latencies_ms))
        if added_wake_latencies_ms
        else 0.0,
        # KV Plane metrics
        "hbm_gib_sec": round2(hbm_gib_sec),
        "hbm_gib_sec_savings_pct": round2(hbm_gib_sec_savings_pct),
        "llm_active_hbm_gib_sec": round2(hbm_llm_gib_sec),
        "tool_idle_hbm_gib_sec": round2(hbm_tool_gib_sec),
        "tool_idle_hbm_savings_pct": round2(tool_idle_hbm_savings_pct),
        "kv_offload_count": kv_offload_count,
        "kv_prewarm_hit_rate": round4(kv_prewarm_hits / kv_offload_count)
        if kv_offload_count > 0
        else 0.0,
        "kv_reload_stall_mean_ms": round2(statistics.mean(kv_reload_stalls_ms))
        if kv_reload_stalls_ms
        else 0.0,
        "kv_reload_stall_p90_ms": round2(percentile(kv_reload_stalls_ms, 0.90)),
        "effective_kv_concurrency_multiplier": round4(effective_kv_concurrency_multiplier),
        "avg_concurrent_sessions_in_80gib_hbm": round2(avg_concurrent_sessions_in_80gib_hbm),
        # End-to-End Turn Latency metrics
        "total_turn_ms_mean": round2(statistics.mean(turn_durations_ms))
        if turn_durations_ms
        else 0.0,
        "total_turn_ms_p50": round2(percentile(turn_durations_ms, 0.50)),
        "total_turn_ms_p90": round2(percentile(turn_durations_ms, 0.90)),
        "net_latency_overhead_pct": round4(net_latency_overhead_pct),
        # Transparent secondary cross-plane stall accounting
        "cross_plane_kv_stall_actor_vcpu_sec": round2(
            (cross_plane_kv_stall_actor_ms / 1000.0) * ACTOR_VCPU_ACTIVE
        ),
        "cross_plane_wake_stall_hbm_gib_sec": round2(cross_plane_wake_stall_hbm_gib_sec),
        "total_session_wall_sec": round2(total_wall_sec),
        "_raw_total_turn_ms": arm_turn_total_ms,
    }


def _strip_internal(arm_dict: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in arm_dict.items() if not k.startswith("_")}


def run_five_arm_matrix(
    test_sessions: list[dict[str, Any]],
    predictor: CausalTraceLabPredictor,
    profile: ActorLifecycleProfile,
    suspend_threshold_ms: float = DEFAULT_SUSPEND_THRESHOLD_MS,
    kv_offload_threshold_ms: float = DEFAULT_KV_OFFLOAD_THRESHOLD_MS,
    plane_a_prewarm_strategy: str = "predictor_mean",
) -> dict[str, dict[str, Any]]:
    """Run all 5 ablation arms and return keyed results dict."""
    base = simulate_arm(
        arm="baseline",
        sessions=test_sessions,
        predictor=predictor,
        profile=profile,
        suspend_threshold_ms=suspend_threshold_ms,
        kv_offload_threshold_ms=kv_offload_threshold_ms,
        plane_a_prewarm_strategy=plane_a_prewarm_strategy,
        baseline_ref=None,
    )
    results: dict[str, dict[str, Any]] = {"baseline": _strip_internal(base)}
    for arm in ARMS[1:]:
        res = simulate_arm(
            arm=arm,
            sessions=test_sessions,
            predictor=predictor,
            profile=profile,
            suspend_threshold_ms=suspend_threshold_ms,
            kv_offload_threshold_ms=kv_offload_threshold_ms,
            plane_a_prewarm_strategy=plane_a_prewarm_strategy,
            baseline_ref=base,
        )
        results[arm] = _strip_internal(res)
    return results


def run_full_experiment(dataset_path: Path = DEFAULT_DATASET_PATH) -> tuple[dict[str, Any], dict[str, Any]]:
    """Execute complete TraceLab 5-arm ablation + sensitivity sweeps + holdout accuracy."""
    sessions = load_sessions(dataset_path)
    dataset_sha256 = sha256_file(dataset_path)
    train_sessions, test_sessions = split_sessions_stratified_50_50(sessions)

    train_ids = sorted(s["session_id"] for s in train_sessions)
    test_ids = sorted(s["session_id"] for s in test_sessions)
    overlap = set(train_ids) & set(test_ids)
    if overlap:
        raise AssertionError(f"Data leakage detected: {len(overlap)} overlapping sessions")

    predictor = CausalTraceLabPredictor.fit(train_sessions)
    holdout_accuracy = evaluate_predictor_holdout(predictor, test_sessions)

    # 1. Primary 5-arm matrix for BOTH calibrated GKE actor lifecycle profiles
    profiles_out: dict[str, Any] = {}
    for prof_name, prof in ACTOR_PROFILES.items():
        arms = run_five_arm_matrix(
            test_sessions=test_sessions,
            predictor=predictor,
            profile=prof,
            suspend_threshold_ms=DEFAULT_SUSPEND_THRESHOLD_MS,
            kv_offload_threshold_ms=DEFAULT_KV_OFFLOAD_THRESHOLD_MS,
            plane_a_prewarm_strategy="predictor_mean",
        )
        profiles_out[prof_name] = {
            "profile": asdict(prof),
            "default_thresholds_ms": {
                "suspend_threshold_ms": DEFAULT_SUSPEND_THRESHOLD_MS,
                "kv_offload_threshold_ms": DEFAULT_KV_OFFLOAD_THRESHOLD_MS,
            },
            "arms": arms,
        }

    # 2. Threshold Sensitivity Sweeps
    plane_a_sweep: dict[str, list[dict[str, Any]]] = {}
    for prof_name, prof in ACTOR_PROFILES.items():
        base_raw = simulate_arm(
            arm="baseline",
            sessions=test_sessions,
            predictor=predictor,
            profile=prof,
            suspend_threshold_ms=DEFAULT_SUSPEND_THRESHOLD_MS,
            kv_offload_threshold_ms=DEFAULT_KV_OFFLOAD_THRESHOLD_MS,
        )
        rows: list[dict[str, Any]] = []
        for th in SUSPEND_THRESHOLD_SWEEP_MS:
            res = simulate_arm(
                arm="plane_a_actor_only",
                sessions=test_sessions,
                predictor=predictor,
                profile=prof,
                suspend_threshold_ms=th,
                kv_offload_threshold_ms=DEFAULT_KV_OFFLOAD_THRESHOLD_MS,
                baseline_ref=base_raw,
            )
            rows.append(
                {
                    "suspend_threshold_ms": th,
                    **_strip_internal(res),
                }
            )
        plane_a_sweep[prof_name] = rows

    grpc_prof = ACTOR_PROFILES["grpc_control_plane"]
    base_grpc_raw = simulate_arm(
        arm="baseline",
        sessions=test_sessions,
        predictor=predictor,
        profile=grpc_prof,
        suspend_threshold_ms=DEFAULT_SUSPEND_THRESHOLD_MS,
        kv_offload_threshold_ms=DEFAULT_KV_OFFLOAD_THRESHOLD_MS,
    )
    plane_b_sweep: list[dict[str, Any]] = []
    for th in KV_OFFLOAD_THRESHOLD_SWEEP_MS:
        res = simulate_arm(
            arm="plane_b_kv_only",
            sessions=test_sessions,
            predictor=predictor,
            profile=grpc_prof,
            suspend_threshold_ms=DEFAULT_SUSPEND_THRESHOLD_MS,
            kv_offload_threshold_ms=th,
            baseline_ref=base_grpc_raw,
        )
        plane_b_sweep.append(
            {
                "kv_offload_threshold_ms": th,
                **_strip_internal(res),
            }
        )

    # 3. Prewarm Strategy Sensitivity (open-loop predictor vs demand wake vs closed-loop SSE Frame-1)
    prewarm_strategies = (
        "predictor_p50",
        "predictor_mean",
        "demand_wake_on_complete",
        "sse_frame1_streaming",
    )
    prewarm_sensitivity: dict[str, dict[str, Any]] = {}
    for prof_name, prof in ACTOR_PROFILES.items():
        base_raw = simulate_arm(
            arm="baseline",
            sessions=test_sessions,
            predictor=predictor,
            profile=prof,
            suspend_threshold_ms=DEFAULT_SUSPEND_THRESHOLD_MS,
            kv_offload_threshold_ms=DEFAULT_KV_OFFLOAD_THRESHOLD_MS,
        )
        strat_map: dict[str, Any] = {}
        for strat in prewarm_strategies:
            res = simulate_arm(
                arm="combined_cross_plane",
                sessions=test_sessions,
                predictor=predictor,
                profile=prof,
                suspend_threshold_ms=DEFAULT_SUSPEND_THRESHOLD_MS,
                kv_offload_threshold_ms=DEFAULT_KV_OFFLOAD_THRESHOLD_MS,
                plane_a_prewarm_strategy=strat,
                baseline_ref=base_raw,
            )
            strat_map[strat] = _strip_internal(res)
        prewarm_sensitivity[prof_name] = strat_map

    # 4. Per-provider breakdown on held-out test sessions (gRPC profile)
    provider_breakdown: dict[str, Any] = {}
    for prov in sorted({str(s["provider"]).lower() for s in test_sessions}):
        sub = [s for s in test_sessions if str(s["provider"]).lower() == prov]
        provider_breakdown[prov] = {
            "session_count": len(sub),
            "round_count": sum(len(s["rounds"]) for s in sub),
            "arms": run_five_arm_matrix(
                test_sessions=sub,
                predictor=predictor,
                profile=grpc_prof,
                suspend_threshold_ms=DEFAULT_SUSPEND_THRESHOLD_MS,
                kv_offload_threshold_ms=DEFAULT_KV_OFFLOAD_THRESHOLD_MS,
            ),
        }

    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    provenance = {
        "generated_at_utc": generated_at,
        "dataset_name": "UW-SyFI/TraceLab v0.0.2 (replay_sessions.jsonl)",
        "dataset_path": str(dataset_path),
        "dataset_sha256": dataset_sha256,
        "total_sessions": len(sessions),
        "train_sessions": len(train_sessions),
        "test_sessions": len(test_sessions),
        "train_rounds": sum(len(s["rounds"]) for s in train_sessions),
        "test_rounds": sum(len(s["rounds"]) for s in test_sessions),
        "train_tool_calls": sum(
            len(r.get("tool_calls") or []) for s in train_sessions for r in s["rounds"]
        ),
        "test_tool_calls": sum(
            len(r.get("tool_calls") or []) for s in test_sessions for r in s["rounds"]
        ),
        "train_test_overlap_count": len(overlap),
        "split_method": "stratified_by_provider_even_odd_sorted_session_id (target-blind 50/50)",
        "test_sessions_by_provider": {
            prov: sum(1 for s in test_sessions if str(s["provider"]).lower() == prov)
            for prov in sorted({str(s["provider"]).lower() for s in test_sessions})
        },
        "causal_zero_leakage_guarantee": (
            "LLM predictor fits strictly on 100 train sessions and uses only prompt token counts, "
            "provider, and prior-round causal EWMA output tokens (never current round output_tokens). "
            "Tool predictor fits strictly on 100 train sessions and uses only emitted tool names."
        ),
    }

    physics_constants = {
        "llm_timing": {
            "provenance": "Modeled H200 Qwen3-32B throughput constants (120 ms base TTFT, 12,000 tok/s prefill, 50 tok/s decode)",
            "base_ttft_ms": BASE_TTFT_MS,
            "prefill_tok_per_sec": PREFILL_TOK_PER_SEC,
            "prefix_lookup_ms_per_tok": PREFIX_LOOKUP_MS_PER_TOK,
            "decode_tok_per_sec": DECODE_TOK_PER_SEC,
            "formula": "T_llm_ms = 120.0 + (newly_append_tokens / 12000.0) * 1000.0 + prefix_tokens * 0.002 + (output_tokens / 50.0) * 1000.0",
        },
        "actor_plane": {
            "actor_vcpu_active": ACTOR_VCPU_ACTIVE,
            "actor_ram_gib_active": ACTOR_RAM_GIB_ACTIVE,
            "actor_vcpu_suspended": 0.0,
            "actor_ram_gib_suspended": 0.0,
            "profiles": {k: asdict(v) for k, v in ACTOR_PROFILES.items()},
        },
        "kv_plane": {
            "model_reference": "Qwen3-32B BF16 GQA (vLLM OffloadingConnector TieringOffloadingSpec on H200)",
            "num_layers": KV_NUM_LAYERS,
            "num_kv_heads": KV_NUM_HEADS,
            "head_dim": KV_HEAD_DIM,
            "dtype_bytes": KV_DTYPE_BYTES,
            "kv_bytes_per_token": KV_BYTES_PER_TOKEN,
            "kv_kib_per_token": KV_BYTES_PER_TOKEN / 1024.0,
            "kv_gib_per_token": KV_GIB_PER_TOKEN,
            "formula": "2 (K,V) * 64 layers * 8 kv_heads * 128 head_dim * 2 bytes (BF16) = 262,144 B/tok (256 KiB/tok)",
            "pcie_gen5_nominal_gb_s": PCIE_GEN5_NOMINAL_GB_S,
            "pcie_gen5_sustained_gb_s": PCIE_GEN5_SUSTAINED_GB_S,
            "hbm_kv_capacity_gib_per_replica": HBM_KV_CAPACITY_GIB,
            "kv_prewarm_clean_evict_hold_window_ms": KV_PREWARM_HOLD_WINDOW_MS,
        },
    }

    metric_definitions = {
        "active_actor_sec": "Total seconds the actor sandbox is active (tool execution + non-suspended LLM wait + suspend/resume transitions).",
        "suspended_actor_sec": "Total seconds the actor sandbox is checkpointed at 0 vCPU / 0 GiB RAM during LLM calls.",
        "actor_vcpu_sec": "active_actor_sec * 2.0 vCPU.",
        "actor_ram_gib_sec": "active_actor_sec * 4.0 GiB.",
        "actor_vcpu_savings_pct": "(1 - arm.actor_vcpu_sec / baseline.actor_vcpu_sec) * 100.",
        "prewarm_hit_rate": "Fraction of suspended LLM rounds where actor wake completed at or before T_llm (0 ms added wake latency).",
        "added_wake_latency_*_ms": "Distribution across all evaluated rounds of max(0, t_actor_ready - T_llm) incurred waiting for actor restore/replay.",
        "hbm_gib_sec": "Total HBM KV cache residency (GiB-seconds) across active LLM compute + tool execution waits.",
        "hbm_gib_sec_savings_pct": "(1 - arm.hbm_gib_sec / baseline.hbm_gib_sec) * 100.",
        "tool_idle_hbm_gib_sec": "Subset of hbm_gib_sec spent sitting idle in HBM during tool execution (the addressable pool for Plane B).",
        "tool_idle_hbm_savings_pct": "(1 - arm.tool_idle_hbm_gib_sec / baseline.tool_idle_hbm_gib_sec) * 100.",
        "kv_prewarm_hit_rate": "Fraction of KV-offloaded tool rounds where Host-DRAM -> HBM reload finished at or before T_tool (0 ms reload stall).",
        "kv_reload_stall_*_ms": "Distribution across tool-bearing rounds of HBM reload stall incurred when KV was not yet resident at T_tool.",
        "effective_kv_concurrency_multiplier": "baseline.hbm_gib_sec / arm.hbm_gib_sec.",
        "avg_concurrent_sessions_in_80gib_hbm": "80.0 GiB / (hbm_gib_sec / baseline_session_wall_sec).",
        "net_latency_overhead_pct": "((sum(arm_turn_ms) - sum(baseline_turn_ms)) / sum(baseline_turn_ms)) * 100.",
    }

    ablation_results = {
        "provenance": provenance,
        "physics_constants": physics_constants,
        "metric_definitions": metric_definitions,
        "primary_profile": "grpc_control_plane",
        "profiles": profiles_out,
        "sensitivity": {
            "plane_a_suspend_threshold_sweep": plane_a_sweep,
            "plane_b_kv_offload_threshold_sweep": plane_b_sweep,
            "prewarm_strategy_comparison": prewarm_sensitivity,
        },
        "provider_breakdown_grpc": provider_breakdown,
    }

    predictor_accuracy = {
        "provenance": provenance,
        "physics_constants": {
            "llm_timing": physics_constants["llm_timing"],
        },
        "holdout_evaluation": holdout_accuracy,
    }

    return ablation_results, predictor_accuracy


def main() -> int:
    parser = argparse.ArgumentParser(description="Run TraceLab v0.0.2 5-arm cross-plane ablation.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="Path to TraceLab replay_sessions.jsonl",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory to write ablation_results.json and predictor_accuracy.json",
    )
    args = parser.parse_args()

    ablation_results, predictor_accuracy = run_full_experiment(args.dataset)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    ablation_path = args.output_dir / "ablation_results.json"
    accuracy_path = args.output_dir / "predictor_accuracy.json"

    ablation_path.write_text(json.dumps(ablation_results, indent=2) + "\n", encoding="utf-8")
    accuracy_path.write_text(json.dumps(predictor_accuracy, indent=2) + "\n", encoding="utf-8")

    # Print concise headline summary from freshly computed JSON
    grpc_arms = ablation_results["profiles"]["grpc_control_plane"]["arms"]
    cli_arms = ablation_results["profiles"]["cli_http_wake"]["arms"]
    print(f"Wrote {ablation_path}")
    print(f"Wrote {accuracy_path}")
    print("\nHeadline 5-Arm Results (100 Held-Out Test Sessions, 2,330 Rounds) - gRPC Profile (64ms/293ms):")
    for arm in ARMS:
        a = grpc_arms[arm]
        print(
            f"  {arm:22s} | Actor vCPU save: {a['actor_vcpu_savings_pct']:6.2f}% "
            f"| HBM save: {a['hbm_gib_sec_savings_pct']:6.2f}% (tool-idle: {a['tool_idle_hbm_savings_pct']:6.2f}%) "
            f"| KV mult: {a['effective_kv_concurrency_multiplier']:.3f}x "
            f"| Turn OH: {a['net_latency_overhead_pct']:+.3f}%"
        )
    print("\nHeadline Combined vs Oracle - HTTP/CLI Profile (182ms/803ms):")
    for arm in ("baseline", "combined_cross_plane", "oracle_upper_bound"):
        a = cli_arms[arm]
        print(
            f"  {arm:22s} | Actor vCPU save: {a['actor_vcpu_savings_pct']:6.2f}% "
            f"| HBM save: {a['hbm_gib_sec_savings_pct']:6.2f}% "
            f"| Turn OH: {a['net_latency_overhead_pct']:+.3f}%"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
