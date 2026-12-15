# Building a Cloud-Hosted Always-On Coding Agent with Agent Substrate and llm-d

In [Scale stateful agents on Google Cloud with Agent Substrate and llm-d](https://discuss.google.dev/t/scale-stateful-agents-on-google-cloud-with-agent-substrate-and-llm-d/417061), we showed how Agent Substrate and `llm-d` scale 1,000 stateful agents at benchmark scale. This post builds directly on that foundation. It wires those same building blocks into an interactive, always-on cloud coding agent stack with minimal glue code and automatic idle suspend on user inactivity.

Engineering teams are moving interactive coding agents such as Hermes Agent and OpenCode off developer laptops and into the cloud. Local setups leave source code and credentials on endpoints, run autonomous shell commands on host operating systems, and drop active workspaces whenever a laptop sleeps.

Cloud hosting solves those problems, but building a custom agent platform from scratch is risky while coding harnesses evolve every month. Instead of maintaining a bespoke frontend and gateway, you can compose five off-the-shelf systems with one thin adapter: **LibreChat** (MIT-licensed), **Agent Substrate**, unmodified **Agent Harnesses**, **`llm-d-router` and `vLLM`**, and **Prometheus and Grafana**, bridged by a `691`-line headless Python **Session Router** (`session-router/server.py`).

Every chat session gets an isolated `2 vCPU / 4 GiB` gVisor sandbox connected to self-hosted open-weight models on `llm-d`. When an engineer stops typing, `session-router` automatically suspends the idle sandbox to `0 vCPU` and `0 GiB RAM` while preserving its full filesystem and process state. When the user returns hours later, `atenet-router` wakes the sandbox transparently on the next message with zero lost context.

---

## Why Move Desktop Coding Agent Sessions to the Cloud

Moving coding agent sessions from local laptops to a shared Kubernetes cluster delivers four immediate gains:

1. **Strong sandbox isolation.** Running an autonomous coding harness inside a per-session gVisor sandbox isolates arbitrary `Bash` commands, package installs, and test runs from corporate laptops and neighboring tenants.
2. **Persistent workspaces across devices and reloads.** Refreshing a browser tab, closing a laptop, or switching machines never kills an active workspace. LibreChat stores conversation transcripts in MongoDB, while Agent Substrate preserves sandbox filesystems and process memory across disconnects.
3. **Centralized security and egress policies.** Every inbound request travels over SPIFFE mTLS through `atenet-router`. Each sandbox inherits a centralized `egress-policy.yaml` enforced by `atenet-egress`, and model API keys stay inside Kubernetes secrets instead of developer dotfiles.
4. **Self-hosted open-weight models on `llm-d`.** Serving open-weight models such as `Qwen/Qwen3-32B` behind `llm-d-router` and `vLLM` keeps proprietary source code inside your cluster while giving platform teams centralized control over routing policies and GPU capacity.

---

## Minimal-Glue Architecture Built from Off-the-Shelf Pieces

The agent infrastructure ecosystem is moving fast, and no single monolithic stack has settled. This design avoids custom UIs, custom chat databases, and forked coding harnesses. It composes five off-the-shelf building blocks and adds only one lightweight adapter (`session-router/server.py`, `691` lines of Python):

- **User Browser** opens **LibreChat**, a permissive MIT-licensed chat UI with an official Helm chart, OIDC/SSO support, persistent MongoDB conversation history, and a model dropdown.
- **LibreChat** talks to **Session Router** over the standard OpenAI API (`GET /v1/models` and `POST /v1/chat/completions`), configured via `librechat.yaml` `endpoints.custom` to forward the conversation identifier as `X-Session-Id: {{LIBRECHAT_BODY_CONVERSATIONID}}`.
- **Session Router** discovers available `ActorTemplate` definitions from Agent Substrate, maps each chat to a deterministic sandbox actor, and forwards requests over SPIFFE mTLS to **Agent Substrate** (`atenet-router`).
- **Agent Substrate** runs unmodified **Agent Harnesses** (Hermes Agent or OpenCode) inside isolated gVisor sandboxes (`2 vCPU / 4 GiB`), enforcing per-actor egress policies via `atenet-egress`.
- Each harness sends its inference calls to **`llm-d-router` + `vLLM`** for self-hosted open-weight generation.
- **Prometheus & Grafana** scrape standard `/metrics` endpoints from Agent Substrate, `llm-d-router`, and `vLLM`.

![Cloud-Hosted Always-On Sandboxed Agent Architecture](images/architecture_blog1_always_on.png)

### Off-the-Shelf Building Blocks vs. Thin Adapter

| Component | Status | Role | Why Built or Reused |
| :--- | :--- | :--- | :--- |
| **LibreChat (MIT)** | Existing (Off-the-Shelf) | Zero-wake chat UI with MongoDB conversation history, official Helm chart, OIDC/SSO, and `GET /v1/models` harness picker (`librechat.yaml` `endpoints.custom` forwarding `X-Session-Id: {{LIBRECHAT_BODY_CONVERSATIONID}}`). | Eliminates a bespoke web frontend and chat transcript database under a permissive MIT license. |
| **Agent Substrate** | Existing (Off-the-Shelf) | `ate` API server, `atenet-router`, `atenet-egress`, and gVisor `SNAPSHOT_FIDELITY_MEMORY` checkpoint and restore (`0 vCPU / 0 GiB` when suspended). | Upstream sandbox isolation, SPIFFE mTLS ingress, egress control, and memory-faithful suspend and resume. |
| **Agent Harness (Hermes Agent / OpenCode)** | Existing (Off-the-Shelf) | Off-the-shelf coding agent loop running unmodified inside each `2 vCPU / 4 GiB` gVisor sandbox. | Zero harness fork required. Standard OpenAI-compatible chat clients work unchanged. |
| **`llm-d-router` + `vLLM`** | Existing (Off-the-Shelf) | Self-hosted open-weight model routing and GPU serving (`Qwen/Qwen3-32B` or any OpenAI-compatible model served on `vLLM`). | Prefix-cache and session-affinity routing, tiered KV cache offloading, priority flow control (`x-llm-d-inference-objective`), and full data residency. |
| **Prometheus & Grafana** | Existing (Off-the-Shelf) | Scrapes `/metrics` from Agent Substrate, `llm-d-router`, and `vLLM` into standard cluster dashboards. | Replaces custom monitoring frontends with standard observability. |
| **Session Router** (`session-router/server.py`) | **New (Thin Adapter)** | `691`-line headless OpenAI-compatible router: `GET /v1/models` `ActorTemplate` discovery, `X-Session-Id` to deterministic actor mapping (`agent-<sha256[:8]>`), SPIFFE mTLS forwarding, egress policy attachment, SSE tool-progress Markdown deltas, and `IdleSuspender`. | The only custom code in the stack. Bridges LibreChat to Agent Substrate actors without owning a UI or chat database. |

Because `session-router` speaks the standard OpenAI API, teams standardizing on other protocols or ecosystems can swap the front end without changing the sandbox or inference layers:

- **kagent (CNCF Sandbox, Apache-2.0):** Teams standardizing on CNCF A2A and Kubernetes-native agent management can front `session-router` with `kagent` through a thin A2A adapter.
- **Google ADK Web (Apache-2.0):** Teams building on Google's Agent Development Kit can front `session-router` with ADK Web through a thin ADK runner adapter.

### How a Single Chat Turn Flows

1. **Dynamic harness discovery.** LibreChat queries `GET /v1/models` (`fetch: true` in `librechat.yaml`). `session-router` runs `kubectl ate get actor-templates` (cached for `15 s`) and returns the cluster's `ActorTemplate` names, turning LibreChat's model selector into a live harness picker (for example, `hermes` or `opencode`).
2. **Deterministic session-to-actor binding.** When the user submits a prompt, LibreChat attaches `X-Session-Id: {{LIBRECHAT_BODY_CONVERSATIONID}}`. `session-router` hashes that session ID together with the selected `ActorTemplate` into a deterministic actor name (`agent-<sha256[:8]>`). On the first turn of a chat, `session-router` creates the actor via `kubectl ate create actor` and attaches `egress-policy.yaml` via `kubectl ate create egress-policy`.
3. **SPIFFE mTLS routing and live tool streaming.** `session-router` forwards the chat completion request to `atenet-router` over SPIFFE mTLS (`router-ca.pem` and `credential-bundle.pem`) with `ate-target-actor: <atespace>/<actor_name>`. As the harness executes shell commands or edits files, `session-router` translates `agent.tool.progress` and `hermes.tool.progress` SSE frames into Markdown blockquote deltas so LibreChat streams live tool progress inline.

### Why `llm-d` Fits Interactive Always-On Coding Sessions

Interactive coding agents generate long, multi-turn tool loops with sporadic idle pauses. Placing `llm-d` behind the sandboxes brings three direct benefits for this workload without extra glue code:

- **Prefix-cache and session-affinity routing.** Coding agents resend growing conversation histories on every tool call. `llm-d` routes returning turns to the warm replica holding their KV prefix instead of recomputing from scratch.
- **Tiered KV cache storage (Host DRAM and Managed Lustre).** Offloading KV state beyond GPU HBM keeps long session histories warm across idle gaps, so resumed chats avoid full prompt recomputation.
- **Session-aware priority flow control.** Routing policies using `x-llm-d-inference-objective` and `agent-identity` keep interactive developer turns responsive behind background or batch agent bursts.

See [Scale stateful agents on Google Cloud with Agent Substrate and llm-d](https://discuss.google.dev/t/scale-stateful-agents-on-google-cloud-with-agent-substrate-and-llm-d/417061) for the `llm-d` architecture deep dive and 1,000-agent benchmark numbers.

---

## Automatic Idle Actor Suspend on User Inactivity

Interactive coding is highly bursty. Engineers spend most of their day reading diffs, reviewing docs, or sitting in meetings rather than actively running commands. Leaving a `2 vCPU / 4 GiB` gVisor sandbox running continuously for every open chat tab wastes cluster CPU and memory.

`session-router/server.py` solves this with `IdleSuspender`, a lightweight background controller that automatically suspends inactive sandboxes and lets `atenet-router` wake them on demand.

### How `IdleSuspender` Reclaims Idle Sandboxes Safely

1. **Per-actor state and lock discipline.** `session-router` tracks an `ActorEntry` for every provisioned session: `created`, `state` (`RUNNING` or `SUSPENDED`), `inflight` request counter, `last_active_at` timestamp, and a per-actor `asyncio.Lock`.
2. **Background inactivity polling.** `IdleSuspender` runs a loop every `IDLE_POLL_INTERVAL_SECONDS=5` (default `5 s`). It scans for actors where `state == "RUNNING"`, `inflight == 0`, and elapsed inactivity exceeds `IDLE_TIMEOUT_SECONDS=60` (default `60 s`).
3. **Race-free double check.** Before suspending an actor, `IdleSuspender` acquires the actor's `asyncio.Lock` and re-verifies that `state == "RUNNING"`, `inflight == 0`, and the idle timeout still holds. An incoming user message that arrives right at the 60-second boundary increments `inflight` under the same lock, so an active turn is never interrupted.
4. **Memory-faithful checkpoint to zero active compute.** For eligible idle actors, `session-router` invokes `kubectl ate suspend actor -a <atespace> <actor_name>`. Agent Substrate checkpoints the gVisor sandbox with `SNAPSHOT_FIDELITY_MEMORY`, reclaiming its `2 vCPU` and `4 GiB RAM` immediately while preserving the full filesystem, git checkout, environment variables, and running process state.

### Zero-Wake Browsing and Transparent On-Demand Resume

Because LibreChat stores conversation history in MongoDB (`mongodb-data`), opening past threads, searching transcripts, or copying code snippets never hits `session-router` and never wakes a suspended sandbox.

When the user sends a follow-up prompt in a suspended chat:

1. `session-router` computes the exact same deterministic `agent-<sha256[:8]>` actor name from `X-Session-Id` and the chosen `ActorTemplate`, then posts the request to `atenet-router` with `ate-target-actor`.
2. `atenet-router` detects that the target actor is `SUSPENDED` and transparently restores its gVisor snapshot onto an available worker.
3. While the sandbox restores, `atenet-router` may briefly return `HTTP 503` or `504`. `session-router` handles this transparently with bounded wake retries (`WAKE_RETRY_ATTEMPTS=3`, `WAKE_RETRY_DELAY_SECONDS=2.0`) before returning an error.
4. The resumed harness picks up from the exact filesystem and process state it held before suspension and streams the reply back to LibreChat with zero lost context.

### Key `session-router` Idle and Wake Settings

| Environment Variable | Default | Purpose |
| :--- | :--- | :--- |
| `IDLE_TIMEOUT_SECONDS` | `60.0` | Inactivity window with `inflight == 0` before `IdleSuspender` runs `kubectl ate suspend actor`. |
| `IDLE_POLL_INTERVAL_SECONDS` | `5.0` | Interval between `IdleSuspender` background sweeps. |
| `WAKE_RETRY_ATTEMPTS` | `3` | Maximum attempts when `atenet-router` returns transient `HTTP 503` or `504` during actor resume. |
| `WAKE_RETRY_DELAY_SECONDS` | `2.0` | Delay between wake retry attempts. |
| `ROUTER_TIMEOUT_SECONDS` | `600.0` | End-to-end deadline for a single multi-tool agent turn. |

---

## Live End-to-End Walkthrough and Quickstart

The screenshot below captures a live multi-turn session on GKE running LibreChat (`v0.8.7`) -> `session-router` -> an unmodified `hermes` gVisor actor on Agent Substrate -> `llm-d` (`Qwen/Qwen3-32B`). After the agent creates and verifies `/workspace/hello.py`, `IdleSuspender` checkpoints the actor to `SUSPENDED` (`0 vCPU / 0 GiB`). On the next prompt in the same LibreChat conversation, `atenet-router` restores the snapshot transparently onto a worker pod and `hermes` executes `/workspace/hello.py` with the workspace intact:

![LibreChat Live E2E Multi-Turn Chat with Idle Suspend and Resume](images/e2e_librechat_chat.png)

The complete `session-router` source code, container build, and parameterized Kubernetes manifests are available in two public repositories:

- **Deployable reference implementation:** <https://github.com/liu-cong/cross-plane-always-on-poc> (`session-router/server.py`, `deploy/gke/03-librechat-and-session-router.yaml`, and `docs/user_guide.md`)
- **Community `llm-d` demo collection:** <https://github.com/llm-d-incubation/llm-d-demos>

On a Kubernetes or GKE cluster already running Agent Substrate and `llm-d`, you can inspect the rendered LibreChat and `session-router` manifests and deploy the interactive front door in minutes:

```bash
git clone https://github.com/liu-cong/cross-plane-always-on-poc.git
cd cross-plane-always-on-poc

# Validate rendered Kubernetes manifests without mutating the cluster
./deploy/gke/deploy.sh --dry-run

# Apply MongoDB + LibreChat + headless session-router (after setting your image and cluster env vars)
envsubst < deploy/gke/03-librechat-and-session-router.yaml | kubectl -n llm-d-agent-substrate apply -f -

# Expose LibreChat locally
kubectl -n llm-d-agent-substrate port-forward svc/librechat 3080:3080
```

Open `http://localhost:3080` in your browser:

1. Select the **Always-On Agent** custom endpoint and pick your Agent Substrate `ActorTemplate` (such as `hermes` or `hermes-interactive`) from LibreChat's model dropdown.
2. Start a coding task and watch live tool progress stream inline while commands run inside your gVisor sandbox.
3. Stop typing for `60` seconds and verify with `kubectl ate get actors` that `IdleSuspender` transitions the actor to `SUSPENDED` (`0 vCPU / 0 GiB`).
4. Send a follow-up question referencing files you created in the previous turn. `atenet-router` wakes the sandbox transparently and preserves your entire workspace.

See [README.md](../README.md) and [docs/user_guide.md](user_guide.md) for prerequisite secrets (`hermes-api-key`, `librechat-secrets`), `interactive-egress-policy`, and SPIFFE allowlist configuration.

---

## What Comes Next: Optimizing Active Sessions Across Planes

Automatic idle suspend eliminates wasted compute *between* user turns, when an engineer steps away from the keyboard.

*During* an active multi-turn coding session, however, compute still sits idle on both sides of every turn. While the LLM thinks and generates tokens for several seconds, the `2 vCPU / 4 GiB` gVisor sandbox sits idle holding worker capacity. While the sandbox executes a long build or test command, gigabytes of conversation KV cache sit pinned in GPU HBM doing nothing.

In [Part 2: Cross-Plane Optimization for Always-On Coding Agents](blog_post_2_cross_plane.md), we build directly on this cloud-hosted always-on agent foundation to coordinate sandbox suspension and KV cache lifecycle across both Agent Substrate and `llm-d` on fixed GKE hardware.
