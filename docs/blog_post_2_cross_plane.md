# Serving 2x-3x More Always-On Coding Agents on Fixed Hardware with Cross-Plane Optimization

In [Part 1](blog_post_1_always_on_agent.md), we built a cloud-hosted always-on coding agent on **Agent Substrate** and **`llm-d`** using **LibreChat (MIT)** and a thin `691`-line `session-router`. Idle suspend reclaims sandbox compute between user turns whenever an engineer steps away from the keyboard.

Running *active* multi-turn coding sessions blindly is still expensive on both sides of every turn. While the LLM thinks for 6 to 30 seconds, each `2 vCPU / 4 GiB` gVisor sandbox sits idle holding compute and blocking fixed worker slots. While the sandbox runs `go test` or a build script, 14 to 33 GiB of KV cache sits pinned in GPU HBM doing nothing [1][4].

Building on Part 1's foundation and our [Agent Substrate x llm-d: Co-Design Ideas](https://docs.google.com/document/d/1LoRJpnDmBof1hgrDYo0T_aYr9jYO7ubMhiL1Ybmd2Mg/edit?usp=drivesdk&resourcekey=0-As34s4cNFZxGDH7UjYQAPg) [9], we implemented a **co-located** cross-plane proof of concept where the coding harness runs directly inside each gVisor sandbox. It runs **off-the-shelf coding harnesses (Hermes Agent and OpenCode) without forking or changing them**, adding only lightweight adapters around a reusable cross-plane orchestrator (`xplane`) [2].

We tested this stack live on GKE with a fixed 4-slot gVisor worker pool and fixed `8x A100` `Qwen/Qwen3-32B` `vLLM` replicas [3]. On the exact same hardware, cross-plane coordination (`Plane A + Plane B`) serves **`100%` of concurrent sessions at `2x` (`8/8` vs. `4/8` baseline) and `3x` (`12/12` vs. `7/12` baseline) worker-pool oversubscription** [3]. Sustained throughput climbs by **`+51.1%`** turns per minute at `2x` load (`33.34` vs. `22.07`) and up to **`+22.3%`** output tokens per second at `3x` load (`98.04` vs. `80.15` for Plane A, `88.69` Combined) [3]. Live `vLLM` prefix-cache hit rates rise by **`+2.9` to `+8.1` percentage points** (`87.0%` vs. `79.0%` at `N=12`). Live `vLLM` TTFT p50 drops by **`-5.3%` to `-11.3%`** (`172.9-182.5 ms` vs. `191.7-196.0 ms`) with **zero duplicate LLM calls** [3].

---

## Why Active Cloud Coding Sessions Waste Both CPUs and GPUs

Idle suspend from [Part 1](blog_post_1_always_on_agent.md) stops sandboxes between human turns, but active interactive coding agents execute a strict alternating loop within every turn:

1. **LLM Generation Phase (Sandbox is idle).** In the UW-SyFI TraceLab `v0.0.2` replay corpus (`200` sessions, `5,080` rounds), median prompt context is `58,615` tokens (`134,440` tokens at p90) [1]. For Qwen3-32B BF16 (`256 KiB/token` of KV cache), a median-context round pins **14.3 GiB** of GPU HBM [4]. Under our timing model (`120 ms` base TTFT, `12,000 tok/s` prefill, `50 tok/s` decode), generation takes **6.32 s** at p50 and **29.14 s** at p90 across all 200 sessions (**6.18 s** p50 and **24.96 s** p90 on the 100 held-out sessions) [4]. During those seconds, the `2 vCPU / 4 GiB` sandbox does no work and blocks a worker slot that another session could use.
2. **Tool Execution Phase (GPU HBM is idle).** The LLM returns tool calls such as `Bash`, `exec_command`, `write_stdin`, `Read`, and `Edit`. Across all `743,050` timed tool calls in TraceLab `v0.0.2`, `82.7%` finish under 5 seconds [1]. The remaining `17.3%` account for **97.1%** of total tool wall time (`94.6%` excluding outliers over one hour) [1]. While tests compile or scripts run, that 14.3 GiB of KV cache remains locked in GPU HBM.

Optimizing only one side leaves half the waste untouched. A cross-plane orchestrator (`xplane`) suspends the sandbox during LLM calls (**Plane A**) and coordinates KV cache offload and proactive prewarm during long tool calls (**Plane B**) [2][9].

---

## Extending Part 1 with Cross-Plane Optimization

Because [Part 1](blog_post_1_always_on_agent.md) kept the interactive stack modular around off-the-shelf components, adding cross-plane optimization requires zero harness forks and zero UI rewrites.

We keep the exact five off-the-shelf building blocks from Part 1: **LibreChat (MIT)**, **Agent Substrate**, unmodified **Agent Harnesses**, **`llm-d-router` and `vLLM`**, and **Prometheus and Grafana**. Around them, we insert one reusable cross-plane orchestrator (**`xplane`**) and keep two thin co-located topology adapters (**Session Router** from Part 1 and **Retry Hook** inside the sandbox). Replacing an earlier bespoke frontend and gateway with LibreChat and Prometheus/Grafana cut UI and session-routing glue by **91.7%** (`8,304` down to `691` lines of Python in `session-router/server.py`) [7].

![Cross-Plane Always-On Agent Architecture](images/architecture_overview.png)

### Reusable Stack vs. Minimal New Glue

| Component | Status | Role | Why Built or Reused |
| :--- | :--- | :--- | :--- |
| **LibreChat (MIT)** | Existing (Off-the-Shelf) | Zero-wake chat UI, MongoDB conversation DB, official Helm chart, OIDC/SSO, and `GET /v1/models` harness picker (`librechat.yaml` `endpoints.custom` forwarding `X-Session-Id: {{LIBRECHAT_BODY_CONVERSATIONID}}`) [7]. | Eliminates a custom frontend and transcript DB under a permissive MIT license, cutting UI and gateway glue by `91.7%` (`8,304` to `691` LoC). |
| **Agent Substrate** | Existing (Off-the-Shelf) | `ate-api-server`, `atenet-router`, `atenet-egress`, and gVisor `SNAPSHOT_FIDELITY_MEMORY` `SuspendActor` and `ResumeActor` (`0 vCPU / 0 GiB`) [6]. | Upstream sandbox checkpoint, restore, and SPIFFE mTLS networking plane. |
| **Agent Harness (Hermes Agent / OpenCode)** | Existing (Off-the-Shelf) | The off-the-shelf coding agent loop running unmodified inside Agent Substrate's `2 vCPU / 4 GiB` gVisor worker [9]. | Zero harness fork required. Standard OpenAI chat clients work unchanged. |
| **`llm-d-router` + `vLLM`** (with POC TraceLab predictor in `router-plugin/`) | Existing (Off-the-Shelf) + POC Predictor | EPP `SessionControlAPI` (`/v1alpha/sessions/{id}/{archive,prefetch}`), `vLLM` `OffloadingConnector` for GPU HBM to Host-DRAM KV tiering [8], and a POC-only TraceLab latency predictor (`router-plugin/`) emitting `PreRequest` (`E[T_llm]`) and `ResponseComplete` (`E[T_tool]`) hints [7]. | Upstream inference serving and KV tiering. The TraceLab latency predictor is strictly for this POC experiment. Building a general production-grade predictor is follow-up work. |
| **Prometheus & Grafana** | Existing (Off-the-Shelf) | Scrapes `/metrics` from `vLLM`, `llm-d` EPP, Agent Substrate, and `xplane` into `deploy/observability/grafana-cross-plane-dashboard.json` [7]. | Replaces bespoke dashboard charts with standard observability. |
| **`xplane`** (`github.com/liu-cong/xplane`) | **New (Reusable)** | Bounded `X-Agent-Call-Id` replay store, detached upstream LLM calls, Plane A `SuspendActor` and `ResumeActor` control, and Plane B KV offload and prewarm coordination [2]. | Core reusable cross-plane orchestrator that coordinates both idle windows with zero duplicate LLM calls. |
| **Session Router** (`session-router/`) | **New (Topology Adapter / Shim)** | `691` LoC OpenAI-compatible router from Part 1: `GET /v1/models`, `X-Session-Id` to actor mapping (`agent-<sha256[:8]>`), SPIFFE mTLS, SSE tool-progress Markdown deltas, and `IdleSuspender` [7]. | Thin headless adapter bridging LibreChat to Agent Substrate actors without owning a UI or chat DB. |
| **Retry Hook** (`actor-shim/cpo_retry_hook.py`) | **New (Topology Adapter / Shim)** | In-actor `httpx` and `aiohttp` shim that stamps deterministic `X-Agent-Call-Id` headers and replays after mid-LLM suspend disconnects or `503 X-CPO-Suspended: true` [7]. | Lets unmodified synchronous harnesses survive mid-LLM suspension without crashing or duplicating LLM calls (see Appendix). |

### Router-Side Latency Hints (POC Predictor Scope)

Cross-plane decisions rely on two advisory hooks shaped like `llm-d-router` EPP callbacks, run in this POC as a standalone proxy (`router-plugin/epp_plugin.go`) [7]:

- **`PreRequest` (Plane A):** Before forwarding to `vLLM`, the proxy estimates `E[T_llm]` and emits `X-LLM-Wait-Estimate-Ms` and `X-CPO-Suspend-Recommended`.
- **`ResponseComplete` (Plane B):** When `vLLM` returns `tool_calls`, the proxy estimates `E[T_tool]` from the tool names and emits `X-Tool-Wait-Estimate-Ms`, `X-KV-Offload-Recommended`, and `X-KV-Prewarm-Delay-Ms`.

> [!NOTE]
> **POC-only predictor caveat:** The empirical TraceLab lookup table in `router-plugin/` is **strictly for this POC experiment**. It validates the cross-plane header and control contracts without training an online model. Building a general production-grade predictor (using command-prefix features such as `go test` vs. `ls`, live queue depth, and per-session online EWMA) is follow-up work.

We evaluated this predictor on a strict target-blind 50/50 split of the 200-session TraceLab replay corpus (`100` train sessions, `100` held-out test sessions, `2,330` rounds, `0` overlap) [5]:

- **Plane A suspend classifier (`500 ms` threshold):** Reaches `95.84%` precision, `100.0%` recall, and `F1 = 0.9787` (`100.0%` wall-time-weighted recall). That reflects the workload base rate (`2,233` of `2,330` rounds exceed `500 ms`). Point-estimate MAE stays high (`11.88 s` mean estimator, `9.28 s` p50) because output length varies sharply across turns [5].
- **Plane B KV-offload classifier (per-tool p75 parallel-max):** Reaches `79.99%` wall-time-weighted recall at `1,500 ms` (`71.34%` recall, `37.68%` precision). Lowering the threshold to `500 ms` lifts wall-time-weighted recall to **`95.80%`** (`93.17%` recall, `40.64%` precision) [5].

---

## Live GKE Fixed-Capacity Benchmark: 2x-3x Concurrency on Fixed Hardware

To measure cross-plane coordination under real cluster contention, we built and ran a live GKE fixed-capacity concurrent-session benchmark runner (`bench/run_live_gke_capacity_bench.py`) sweeping 12 cells end-to-end on real hardware [3]:

- **Fixed Actor Pool (Plane A):** `2` `ateworker-gvisor` replicas (`4 vCPU` and `8,448 MiB` RAM each) run actors sized at `2 vCPU` and `4 GiB` RAM. This sets a hard physical cap of **`4` simultaneous `RUNNING` actors** [3].
- **Fixed Inference Pool (Plane B):** `2` `Qwen/Qwen3-32B` replicas run across `8x NVIDIA A100-SXM4-40GB` GPUs (`TP=4`) on `vLLM v0.31.0` with `OffloadingConnector` (`128 GiB` Host-DRAM offload per pod) behind `llm-d` EPP [3].
- **Workload:** We swept `N = 4, 8, 12` concurrent multi-turn coding sessions (`1x`, `2x`, and `3x` worker-pool capacity). Each session ran `3` turns carrying `135` context modules with real in-sandbox `Bash` execution (`3.0 s` tool duration, `0.4 s` launch stagger, `22 s` admission timeout). All four arms (`Baseline`, `Plane A Only`, `Plane B Only`, `Combined`) were toggled live via `POST /v1alpha/config` [3].

| N | Arm | Sessions Served | Turns Done | Turns / min | Out tok/s | Turn p50 (ms) | vLLM TTFT p50 (ms) | vLLM Prefix Hit | Actor Susp / Replay |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | `baseline` | 4/4 (`100%`) | 12/12 | 22.32 | 68.29 | 7,798 | 192.7 | 80.5% | 0 / 0 |
| 4 | `plane_a_actor_only` | 4/4 (`100%`) | 12/12 | 21.05 | 75.42 | 8,539 | 190.0 | 82.9% | 24 / 24 |
| 4 | `plane_b_kv_only` | 4/4 (`100%`) | 12/12 | 22.08 | 65.59 | 7,803 | 175.0 | 85.4% | 0 / 0 |
| 4 | `combined_cross_plane` | 4/4 (`100%`) | 12/12 | 21.65 | 60.61 | 8,064 | 182.5 | 84.3% | 19 / 19 |
| 8 | `baseline` | 4/8 (`50%`) | 12/24 | 22.07 | 71.15 | 7,736 | 191.7 | 81.4% | 0 / 0 |
| 8 | `plane_a_actor_only` | **8/8 (`100%`)** | **24/24** | 29.85 | 88.41 | 7,694 | 193.2 | 80.1% | 11 / 11 |
| 8 | `plane_b_kv_only` | 6/8 (`75%`) | 18/24 | 30.73 | 85.31 | 7,618 | 183.3 | 84.7% | 0 / 0 |
| 8 | `combined_cross_plane` | **8/8 (`100%`)** | **24/24** | **33.34** | 84.10 | **4,755** | **172.9** | 84.3% | 9 / 9 |
| 12 | `baseline` | 7/12 (`58%`) | 21/36 | 27.96 | 80.15 | 7,672 | 196.0 | 79.0% | 0 / 0 |
| 12 | `plane_a_actor_only` | **12/12 (`100%`)** | **36/36** | **30.63** | **98.04** | 7,873 | 190.0 | 80.8% | 15 / 15 |
| 12 | `plane_b_kv_only` | 6/12 (`50%`) | 18/36 | 26.72 | 78.11 | 7,541 | 175.0 | 85.4% | 0 / 0 |
| 12 | `combined_cross_plane` | **12/12 (`100%`)** | **36/36** | 29.83 | 88.69 | 7,777 | **173.8** | **87.0%** | 14 / 14 |

*Source: `bench/results/live_gke_capacity_results.json` [3]. Every failed session in `baseline` and `plane_b_kv_only` failed admission with live Agent Substrate `HTTP 503` (`turn_1:no_worker_room_503`). Peak running actors stayed `<= 4` in every cell, and all `12` cells finished with zero cleanup errors.*

![Live GKE Fixed-Capacity Benchmark: Concurrent Sessions Served and Sustained User Throughput](../bench/results/live_gke_capacity_sweep.png)

![Live GKE Latency, vLLM TTFT, and Cross-Plane Control Telemetry](../bench/results/live_gke_latency_and_resources.png)

### What the Live GKE Sweep Proved

1. **Plane A breaks the 4-slot hard cap with zero duplicate LLM calls.** Without mid-LLM suspension, sandboxes stay `RUNNING` while waiting on `Qwen/Qwen3-32B`. Arriving sessions hit `HTTP 503` admission failures. `baseline` completes only `4/8` (`50%`) at `N=8` and `7/12` (`58%`) at `N=12`, while `plane_b_kv_only` completes `6/8` and `6/12`. With Plane A active, **100% of sessions (`8/8` and `12/12`) and 100% of turns (`24/24` and `36/36`) finish** while `peak_running_actors` stays `<= 4` [3]. Sustained throughput rises by **`+51.1%`** turns per minute at `N=8` (`33.34` vs. `22.07` Combined vs. Baseline) and **`+22.3%`** output tokens per second at `N=12` (`98.04` vs. `80.15` Plane A, `88.69` Combined at `+10.7%`). At `N=4` with no contention, Combined adds only `+3.1%` wall time (`33.26 s` vs. `32.26 s`) while cutting mean running actors by `57.6%` (`3.40` down to `1.44`). Every suspended call replayed cleanly (`replay_hits == actor_suspends`: `24/24`, `19/19`, `11/11`, `9/9`, `15/15`, `14/14`) with zero duplicate upstream LLM calls [3].
2. **Plane B lifts live `vLLM` prefix-cache hit rate and lowers TTFT.** Real proactive prewarms (`7` to `33` `prefetch_vllm_ok` calls per cell) succeeded with zero errors in 11 of 12 cells and `1` error in `34` calls at `N=12` Combined [3]. Across `N = 4, 8, 12`, Combined lifts live `vLLM` prefix-cache hit rates by **`+2.9` to `+8.1` percentage points** (`84.3%` vs. `80.5%` at `N=4`, `84.3%` vs. `81.4%` at `N=8`, and `87.0%` vs. `79.0%` at `N=12`). Live `vLLM` TTFT p50 drops by **`-5.3%` to `-11.3%`** in Combined (`172.9-182.5 ms` vs. `191.7-196.0 ms` baseline) and **`-4.4%` to `-10.7%`** in Plane B alone [3].

### Two Honest Production Discoveries from Real Hardware

Running on live GKE uncovered two real system behaviors that offline simulation would never catch:

1. **`xplane`'s shared `tool_breaker` tripped on transient `ResourceExhausted` during `ResumeActor`.** At `N=8` and `N=12`, calling `ResumeActor` while all `4` worker slots were busy running `Bash` tools returned `ResourceExhausted`. Because `xplane` shares one `tool_breaker` across `SuspendActor` and `ResumeActor`, those capacity rejections opened the breaker (`1-2` opens, `34-67` short-circuited `SuspendActor` calls per cell) [2][3]. That throttled oversubscribed slot turnover below its theoretical ceiling. Exempting `ResourceExhausted` on `ResumeActor` from tripping `SuspendActor`'s breaker (or splitting the two breakers) fixes this directly.
2. **`vLLM v0.31.0` `OffloadingConnector` mirrored across all arms with ample HBM headroom.** `OffloadingConnector` copied `18.0` to `55.5 GB` (`GPU->CPU`) across every arm, even when `baseline` and `plane_a_actor_only` set per-request `kv_transfer_params.max_offload_tokens=0` [3]. Meanwhile, `8x A100` stayed at `15.6%` to `36.2%` peak KV cache usage (`0` `CPU->GPU` reloads in all 12 cells). That confirms the live Plane B prefix-cache and TTFT gains came from proactive prewarms warming the target `vLLM` replica, and motivates the HBM-constrained offline sweep below.

---

## Complementary Offline Analysis: HBM-Constrained Ceilings and Wake Policies

Our `8x A100` pool did not reach HBM eviction pressure at `N <= 12`. To quantify HBM-constrained savings, wake policies, and threshold sensitivity, we ran a deterministic trace-driven replay of 100 held-out TraceLab `v0.0.2` sessions (`2,330` rounds, `bench/run_tracelab_ablation.py`) [4]. The replay enforces an `80 GiB` per-replica HBM budget and uses reported Agent Substrate gRPC timings (`64 ms` suspend, `293 ms` total wake) with Qwen3-32B BF16 KV transfer physics (`256 KiB/tok`, `24 GB/s` sustained PCIe Gen5) [4][10].

| Experimental Arm | Actor vCPU-s Saved | Total HBM GiB-s Saved | Tool-Idle HBM Freed | Avg Sessions / 80 GiB HBM (`Mult`) | Net Turn Latency Overhead |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1. `baseline` (Always-On) | 0.00% | 0.00% | 0.00% | 3.96 (`1.000x`) | +0.000% |
| 2. `plane_a_actor_only` | **38.80%** | 0.00% | 0.00% | 3.96 (`1.000x`) | +1.180% |
| 3. `plane_b_kv_only` | 0.00% | **14.71%** | **59.95%** | 4.64 (`1.172x`) | +0.516% |
| 4. `combined_cross_plane` (A + B) | **38.80%** | **14.71%** | **59.95%** | **4.64 (`1.172x`)** | **+1.696%** |
| 5. `oracle_upper_bound` | 67.85% | 21.39% | 87.18% | 5.04 (`1.272x`) | +0.000% |

![5-Arm Cross-Plane Resource Savings and Prewarm Strategy Pareto Frontier](../bench/results/ablation_savings.png)

Three findings guide policy tuning under tight HBM budgets [4]:

1. **Cross-plane gains are cleanly additive.** Plane A cuts Actor vCPU-seconds by **38.80%** at `+1.180%` turn overhead. Plane B frees **59.95%** of tool-idle HBM (**14.71%** of total HBM GiB-seconds) at `+0.516%` overhead. Running both delivers the exact sum of savings at `+1.696%` combined turn overhead.
2. **Event-driven wake beats open-loop timers on Plane A.** Because causal pre-request prediction cannot predict output length accurately, timer prewarm hits only `25.54%` of rounds (`predictor_mean`). Two event-driven strategies dominate it on the Pareto frontier [4]:

| Plane A Wake Strategy (Combined A+B, gRPC Profile) | Actor vCPU-s Saved | Prewarm Hit Rate | Mean Wake Stall | Combined Turn OH |
| --- | ---: | ---: | ---: | ---: |
| `predictor_p50` (timer) | 27.51% | 50.21% | 141.37 ms | +1.288% |
| `predictor_mean` (default timer) | 38.80% | 25.54% | 216.06 ms | +1.696% |
| **`sse_frame1_streaming` (wake on first tool token)** | **40.33%** | **83.65%** | **44.93 ms (`0.0 ms` p50)** | **+0.761%** |
| **`demand_wake_on_complete` (wake on completion)** | **67.84%** | 0.00% | 293.00 ms | **+2.116%** |

`demand_wake_on_complete` captures **99.99%** of the Oracle Actor vCPU ceiling (`67.84%` vs. `67.85%`) for `+2.116%` combined overhead and ships in `xplane` today [2]. `sse_frame1_streaming` lowers combined overhead to **`+0.761%`** (`40.33%` Actor vCPU saved, `83.65%` prewarm hit rate). It remains simulation-only today because `xplane`'s detached upstream path currently buffers non-streaming responses [2][4].

3. **Harness tool names dictate the Plane B offload threshold.** At `1,500 ms`, Plane B frees **79.33%** of tool-idle HBM on Claude sessions (`bash` training p75 is `2,004 ms`). On Codex sessions, it frees only **16.11%** because `exec_command` has a training p75 of `608 ms` [4][5]. Lowering `kv_offload_threshold_ms` to **`500 ms`** captures `exec_command` [4]. Tool-idle HBM freed jumps from **59.95%** to **78.77%** (**19.32%** total HBM, **90.35%** of Oracle, **1.240x** effective KV concurrency) for just `0.278` percentage points of extra latency (`+0.516%` to `+0.794%`) [4].

![Latency Overhead, Threshold Sensitivity, and Provider Breakdown](../bench/results/latency_overhead_and_sensitivity.png)

---

## Production Follow-Ups

Four concrete items bridge this POC to production rollout:

1. **Split `xplane`'s suspend and resume circuit breakers.** Exempt transient `ResourceExhausted` responses on `ResumeActor` from tripping `SuspendActor`'s circuit breaker so slot reclamation stays active at peak oversubscription [2][3].
2. **Replace the POC-only TraceLab predictor with an online production predictor.** Move latency prediction inside `llm-d-router`'s `predictedlatency` plugin using lightweight command-prefix features (`go test`, `pytest`, `cargo build` vs. `ls`), live queue depth, and per-session online EWMA [7].
3. **Validate selective offload gating and HBM-saturated reloads in `vLLM`.** Verify per-request selective offload enforcement (`selectivekv`) in upstream `vLLM` [8]. Run tighter HBM-cap or `N >= 24` sweeps to measure live `CPU->GPU` KV reload stalls directly on GPU pods.
4. **Add streaming Frame-1 wake and direct gRPC `ActorPlane` to `xplane`.** Wire SSE Frame-1 tool-call detection into `xplane`'s detached inference path and benchmark a direct gRPC `ActorPlane` backend alongside `ateapi-http`. Validate `cpo_retry_hook.py` inside live Hermes Agent and OpenCode pods.

---

## Deploy on GKE or Reproduce the Benchmarks

The full POC source, parameterized GKE manifests (`deploy/gke/01-router-predictor.yaml`, `02-cpo.yaml`, `03-librechat-and-session-router.yaml`), live GKE benchmark runner, and Grafana dashboard (`deploy/observability/grafana-cross-plane-dashboard.json`) are published at:

- **Cross-plane POC repository:** <https://github.com/liu-cong/cross-plane-always-on-poc>
- **Community `llm-d` demo collection:** <https://github.com/llm-d-incubation/llm-d-demos>

```bash
git clone https://github.com/liu-cong/cross-plane-always-on-poc.git
cd cross-plane-always-on-poc

# Validate or deploy the GKE stack
./deploy/gke/deploy.sh --dry-run

# Re-run the live GKE fixed-capacity sweep and regenerate charts
python3 bench/run_live_gke_capacity_bench.py
python3 bench/generate_live_gke_charts.py

# Reproduce the offline 5-arm TraceLab ablation and sensitivity charts
python3 bench/run_tracelab_ablation.py
python3 bench/generate_charts.py
```

See [Part 1](blog_post_1_always_on_agent.md) for the base cloud-hosted always-on agent walkthrough, and [README.md](../README.md) plus [docs/user_guide.md](user_guide.md) for the full deployment steps, API reference, and Grafana telemetry setup.

---

## Appendix: How Mid-LLM Suspension Works Inside a Single Actor

Agent Substrate checkpoints a running gVisor sandbox via `SuspendActor` (`SNAPSHOT_FIDELITY_MEMORY`), dropping its footprint to `0 vCPU` and `0 GiB RAM`. However, naively calling `SuspendActor` in the middle of an LLM call breaks unmodified synchronous harnesses.

Before taking the gVisor snapshot, Agent Substrate's `CheckpointWorkload` calls `s.tunnel.Deactivate()` (`cmd/ateworker-gvisor/main.go:850`) to stop and drain the actor's `atunnel` ingress and egress streams [6]. Listening sockets inside the sandbox survive memory snapshots, but outbound `CONNECT` tunnels to `atenet-egress` do not. When the sandbox wakes up, a synchronous client blocked on `POST /v1/chat/completions` gets a severed TCP pipe (`RemoteProtocolError` or `ConnectionResetError`). It either crashes or triggers a duplicate LLM generation.

### Solving It Without Forking the Harness

Instead of rewriting agent harnesses around async webhooks, we split idempotency across two small components: a transport hook inside the sandbox (`actor-shim/cpo_retry_hook.py`) and a bounded single-flight replay store inside `xplane` (`pkg/replay/store.go`) [2][7]:

1. **Deterministic Call Identity.** The transport hook wraps `httpx` or `aiohttp` and stamps every outbound `/v1/chat/completions` (or `/v1/responses`) call with `X-Agent-Call-Id: <session_id>:<turn_seq>:<call_seq>`, `X-Session-Id`, and `X-Actor-Name` [7].
2. **Detach, Suspend, Then `503`.** When `xplane` receives a slow LLM request (`E[T_llm] >= 500 ms` by default) carrying `X-Agent-Call-Id`, it claims a single-flight entry in `replay.Store` (`4,096` entries, `64 MiB` cached payloads, `10 min` TTL). It detaches the upstream `vLLM` call from the actor socket, invokes `SuspendActor`, and answers `HTTP 503` with `X-CPO-Suspended: true` and `Retry-After` if the socket is still open. If `SuspendActor` fails, `xplane` skips the `503` and returns the live response inline [2].
3. **Wake and Replay.** When the LLM finishes (or slightly ahead via prewarm), `xplane` calls `ResumeActor`. The transport hook catches either the `tunnel.Deactivate()` disconnect or `503 X-CPO-Suspended: true` and retries the identical `X-Agent-Call-Id` with bounded exponential backoff (`8` retries, `50 ms` initial delay, `1.6x` growth, `2 s` cap). `xplane` serves the completed `200 OK` payload directly from `replay.Store` (`X-CPO-Replay-Hit: true`), or waits cleanly if the actor woke early while the call is still `pending`. Non-suspend errors (`4xx`, `500`, plain `503`) fail hard immediately with zero retries [2][7].

![Single-Actor Mid-LLM Suspension, Replay, and Mid-Tool KV Offload Sequence](images/mid_llm_suspend_sequence.png)

---

## References

Every number in this post traces to one of these sources:

1. **UW-SyFI TraceLab `v0.0.2`.** Dataset release: <https://github.com/uw-syfi/TraceLab/releases/tag/v0.0.2>. Full-corpus statistics (`8,058` sessions, `665,453` rounds, `743,050` timed tool calls, `<5 s` call and wall-time shares) come from `tracelab_profile.json`. Replay-corpus statistics (`200` sessions, `5,080` rounds, context p50 `58,615` and p90 `134,439.7`) come from `replay_sessions.jsonl` (SHA-256 `47c35596add1b26f1b0fc500f77ac0ee4857e9382d9c7e91130f56d9d7432564`).
2. **Shared `xplane` orchestrator.** <https://github.com/liu-cong/xplane> (replay store `pkg/replay/store.go`, detached suspend and replay flow `pkg/cpo/topo1_flow.go`, `ateapi-http` and `session-control` adapters `pkg/cpo/adapters_topo1.go`, shared `toolBreaker` in `pkg/cpo/orchestrator.go`).
3. **Live GKE Fixed-Capacity Benchmark.** [`bench/results/live_gke_capacity_results.json`](../bench/results/live_gke_capacity_results.json), produced by [`bench/run_live_gke_capacity_bench.py`](../bench/run_live_gke_capacity_bench.py) and plotted by [`bench/generate_live_gke_charts.py`](../bench/generate_live_gke_charts.py) on a fixed 4-slot `ateworker-gvisor` pool paired with `2x` `Qwen/Qwen3-32B` replicas on `8x NVIDIA A100-SXM4-40GB` (`vLLM v0.31.0`, `OffloadingConnector`).
4. **Offline 5-arm TraceLab ablation.** [`bench/results/ablation_results.json`](../bench/results/ablation_results.json), produced by [`bench/run_tracelab_ablation.py`](../bench/run_tracelab_ablation.py). Keys: `profiles.grpc_control_plane.arms`, `sensitivity.prewarm_strategy_comparison`, `sensitivity.plane_b_kv_offload_threshold_sweep`, `provider_breakdown_grpc`, and `physics_constants`.
5. **Predictor holdout accuracy.** [`bench/results/predictor_accuracy.json`](../bench/results/predictor_accuracy.json). Keys: `provenance`, `holdout_evaluation.llm_predictor`, and `holdout_evaluation.tool_predictor`.
6. **Agent Substrate `ateworker-gvisor`.** [`cmd/ateworker-gvisor/main.go` line 850](https://github.com/agent-substrate/substrate/blob/v1.0.0/cmd/ateworker-gvisor/main.go#L850) (`v1.0.0`): `CheckpointWorkload` calls `s.tunnel.Deactivate` before taking the gVisor snapshot, draining active outbound streams.
7. **POC source and deployment manifests.** [`session-router/server.py`](../session-router/server.py) (headless OpenAI-compatible session router), [`actor-shim/cpo_retry_hook.py`](../actor-shim/cpo_retry_hook.py) (call identity and suspend retry hook), [`router-plugin/epp_plugin.go`](../router-plugin/epp_plugin.go) and [`router-plugin/predictor.go`](../router-plugin/predictor.go) (POC-only TraceLab predictor proxy), [`deploy/observability/grafana-cross-plane-dashboard.json`](../deploy/observability/grafana-cross-plane-dashboard.json) (Grafana dashboard), and `deploy/gke/` (parameterized GKE manifests and `deploy.sh`).
8. **`llm-d-router` Session Control and selective KV.** Upstream `selectivekv`: <https://github.com/llm-d/llm-d-router/tree/main/pkg/epp/framework/plugins/requesthandling/selectivekv>; `SessionControlAPI` routes (`/v1alpha/sessions/{id}/{archive,prefetch}`) on POC branch `poc/ab-51ea-session-kv-substrate` paired with `vLLM >= v0.31.0` `OffloadingConnector`.
9. **Public Cross-Plane Co-Design Doc.** [Agent Substrate x llm-d: Co-Design Ideas](https://docs.google.com/document/d/1LoRJpnDmBof1hgrDYo0T_aYr9jYO7ubMhiL1Ybmd2Mg/edit?usp=drivesdk&resourcekey=0-As34s4cNFZxGDH7UjYQAPg).
10. **Technical report and lifecycle calibration provenance.** [`docs/tech_report.md`](tech_report.md) details the full live GKE telemetry, offline physics assumptions, and reported warm gRPC lifecycle timings (`64 ms` suspend, `93 ms` resume, plus `200 ms` readiness margin) used in the offline sensitivity sweep.
