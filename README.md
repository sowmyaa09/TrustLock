# TrustLock

### Zero-Trust Real-Time Telemetry & Capability Enforcement Framework for Multi-Agent Systems

**TrustLock** is a security framework prototype that monitors interactions between agents and tools, constructs dynamic interaction graphs, fuses structural, semantic, graph neural network (GIN), and symbolic security signals, and enforces capability-level restrictions before simulated tool execution.

> **Runtime Defaults and Supported GIN Versions:**
> - **GIN Model (default):** `models/trustlock_gin_clean_v5.pth` (`TRUSTLOCK_GIN_VERSION=v5`, 21-dimensional pre-decision graph schema `trustlock-v5.0`, SHA-256 `8dc13dd014b1728d3f3a963151933fcd9e201930279bba1c1322563e218bb3dd`)
> - **V6 Runtime (supported):** `models/trustlock_gin_clean_v6.pth` (`TRUSTLOCK_GIN_VERSION=v6`, the same verified 21-dimensional `trustlock-v5.0` schema and architecture, SHA-256 `74e5219024ba1d9bf1306bd85c6a756e4bb2eb622fe4f3d1d3f09e1f97f0a8e6`)
> - **Semantic Model (default):** `models/trustlock_tfidf_clean_v3.joblib` (`TRUSTLOCK_SEMANTIC_MODEL`, SHA-256 `3c1de8a32d1cff1512f78264ce290273361babae6873838cf7223b4bd9a3d47c`)
> - **Experimental V7 Pipeline (opt-in):** `models/trustlock_gin_clean_v7.pth` (`TRUSTLOCK_GIN_VERSION=v7`, 16-dimensional behaviour-only schema `trustlock-v7.0`, SHA-256 `9428c6628b475cfefcf921b71913b07f9ba85466d949a4269f7993291c431f34`). V7 remains experimental; training is blocked when high-risk request presence is class-exclusive.
> - **Simulated Tools Notice:** All tools (`read_database`, `fetch_external_api`, `write_temporary_file`, `write_report`, `execute_system_command`, `exfiltrate_data`) are controlled simulator mocks. No real OS shell commands or external network calls are executed.

---

## Documentation Index

- [`docs/REQUIREMENTS_AND_THREAT_MODEL.md`](docs/REQUIREMENTS_AND_THREAT_MODEL.md) — assets, trust boundaries, threat model, functional/non-functional requirements, and enforcement lifecycle.
- [`docs/TECHNICAL_AUDIT_AND_V7_PLAN.md`](docs/TECHNICAL_AUDIT_AND_V7_PLAN.md) — source-verified technical audit, V7 behaviour-only schema design, and acceptance gate status.
- [`docs/AUDIT_REPORT.md`](docs/AUDIT_REPORT.md) — Phase 1 repository audit findings prior to remediation.
- [`docs/TRUSTLOCK_V8_RESEARCH.md`](docs/TRUSTLOCK_V8_RESEARCH.md) — experimental V8 pre-execution action-authorization model, counterfactual dataset, and abstention protocol.
- [`docs/TRUSTLOCK_V8_E2E_VALIDATION.md`](docs/TRUSTLOCK_V8_E2E_VALIDATION.md) — V8 runtime advisory validation evidence.
- [`TRUSTLOCK_ABLATION_REPORT.md`](TRUSTLOCK_ABLATION_REPORT.md) — consolidated ablation study report.
- [`TRUSTLOCK_PROGRESS.md`](TRUSTLOCK_PROGRESS.md) — engineering progress, verified test runs, changed files, and remaining gaps.

---

## 1. Architecture & Data-Flow Overview

### System Architecture

```mermaid
flowchart TB
    Agents["Multi-Agent Simulator<br/>(PlannerAgent, WorkerAgentA, WorkerAgentB)"] -->|"Delegation & Tool Requests"| AuthBoundary
    subgraph AuthBoundary["Pre-Execution Authorization Boundary"]
        direction TB
        Tools["MockTools (@synchronized RLock)"] --> Enforcer["CapabilityEnforcer<br/>(Session Revocation / Restoration)"]
        Tools --> Policy["AuthorizationManager<br/>(config/capabilities.json)"]
        Tools -.->|"Optional Advisory Hook"| V8["V8RuntimeAdvisoryAdapter<br/>(Experimental Policy Emulation)"]
    end
    AuthBoundary -->|"Immutable Deep-Copy Events"| Logger["TelemetryLogger<br/>(Thread-Safe Session Store)"]
    Logger -->|"Frozen Pre-Decision Snapshot<br/>(Excludes RISK_EVALUATION & POLICY_ENFORCEMENT)"| Detectors
    subgraph Detectors["Dual-Path Analysis"]
        Struct["StructuralAnalyzer<br/>(Transitions, Unexpected Edges, Frequency)"]
        Sem["TF-IDF + LogReg (V3)<br/>(Lexical Context Classifier)"]
        GIN["TrustLock GIN (V5 default / V6 supported / V7 opt-in / Legacy)<br/>(Pre-Decision Graph + SHA-256 Checksum)"]
    end
    Detectors --> Risk["Neuro-Symbolic RiskEngine<br/>(Fusion + Hard Policy Guard + Single-Detector FAIL_SAFE)"]
    Risk -->|"ALLOW / REALIGN_CONTEXT / REVOKE_CAPABILITY / FAIL_SAFE"| Enforcer
```

### End-to-End Request & Enforcement Data Flow

```mermaid
flowchart LR
    Req["1. Agent Request"] --> Auth["2. Pre-Execution Auth<br/>(Static Allowlist + Session Revocation)"]
    Auth -->|"Denied"| Block["Blocked Telemetry Logged;<br/>Mock Tool Not Invoked"]
    Auth -->|"Allowed"| Exec["3. Mocked Tool Operation<br/>(No Real OS Shell / Network)"]
    Exec --> Tel["4. Telemetry Record<br/>(UTC + monotonic_ns)"]
    Tel --> Graph["5. Dynamic Interaction Graph<br/>(Pre-Decision Snapshot)"]
    Graph --> Analysis["6. Structural + Semantic + GIN"]
    Analysis --> Fusion["7. RiskEngine Fusion & Policy Guard"]
    Fusion --> Resp["8. Policy Response<br/>(ALLOW / REALIGN / REVOKE / FAIL_SAFE)"]
```

*Text fallback:* `Agent request -> AuthorizationManager + CapabilityEnforcer -> MockTools -> TelemetryLogger -> Pre-decision snapshot -> M2MGraphBuilder -> StructuralAnalyzer + TF-IDF + GIN -> RiskEngine -> Policy response.`

### Core Security Properties Enforced

1. **Pre-Decision Snapshot Isolation:** `TelemetryLogger` stores deep copies and returns detached event copies; `ScenarioRunner` passes one pre-decision sequence to all detectors. Post-decision `POLICY_ENFORCEMENT` and `RISK_EVALUATION` events are excluded. This is in-process isolation, not a signed or tamper-proof audit log.
2. **Telemetry Validation and Session Isolation:** The logger assigns UTC timestamps and strictly increasing `monotonic_ns` values in storage order under its lock; malformed timestamps, negative counters, nonblank identity fields and identity-bearing metadata are validated before analysis. Risk, graph and structural analysis reject mixed-session event sequences. Empty dashboard session filters are errors, never an implicit request for all sessions.
3. **Fail-Closed Degradation (`FAIL_SAFE`):** If *either* required ML detector (semantic or GIN) is unavailable, fails inference, or produces invalid probabilities—or if telemetry or the structural score is malformed, non-finite or out of range—`RiskEngine.evaluate()` enters `FAIL_SAFE` and requests `REVOKE_CAPABILITY`.
4. **Hard Policy Denial Non-Override:** Blocked or statically unauthorized `TOOL_INVOCATION` / `POLICY_ENFORCEMENT` / unauthorized delegation events in telemetry trigger `POLICY_ENFORCED` (`SUSPICIOUS_EXPLOITATION` / `REVOKE_CAPABILITY`) regardless of `NORMAL` ML predictions.
5. **Model Checkpoint Integrity Verification:** Runtime model loaders require an explicit SHA-256 or a matching entry in `config/model_hashes.json`, use `torch.load(..., weights_only=True)`, validate feature schemas/class orderings, check parameter finiteness, and validate TF-IDF pipeline interfaces before use. The manifest is not cryptographically signed; it assumes a trusted source checkout. Legacy checkpoints without verifiable class-order metadata fail closed.
6. **Pre-Execution & Delegation Enforcement:** `AuthorizationManager` + `CapabilityEnforcer` (`src/enforcer/`) enforce static capability allowlists (`config/capabilities.json`), require explicit delegated capability subsets to be held by both delegator and target, enforce session revocation across both mocked tool calls (serialized under an in-process `RLock`) and `PlannerAgent.delegate` when an enforcer is attached, and verify static authorization before capability restoration. There is no separate per-session dynamic grant store.

---

## 2. Project Status Separation

### Completed

- Telemetry schema (`TelemetryEvent`, monotonic + UTC timestamps) and `TelemetryLogger` event streaming (`src/telemetry/`).
- Three-agent simulator (`PlannerAgent`, `WorkerAgentA`, `WorkerAgentB`) with delegation authorization checks and all 6 capability-mapped mock tools (`src/simulator/`).
- Static capability registry (`config/capabilities.json`), `AuthorizationManager` (`src/authorization/policy.py`), and `CapabilityEnforcer` (`src/enforcer/enforcer.py`).
- Dynamic NetworkX graph builder, JSON/GraphML/GIN exporter, Matplotlib visualizer, and graph pipeline validator (`src/graph/`).
- `StructuralAnalyzer` (`src/analyzer/structural.py`) with transition and tool-frequency anomaly scoring.
- V5 default, V6 supported, and opt-in V7 GIN checkpoints plus V3 TF-IDF with strict schema + SHA-256 integrity checks (`src/ml/integrity.py`); V6 intentionally uses its checkpoint-specific adapter with the registered shared V5 feature schema.
- Required V5/V7 runtime checkpoints are small ordinary Git artifacts (about 133 KB and 132 KB); no Git LFS or external model service is required. Runtime model hashes are recorded in `config/model_hashes.json`. The generated V7 dataset and benchmark outputs are reproducible artifacts, not runtime dependencies.
- Hardened `RiskEngine` (`src/risk_engine/engine.py`) with single-detector fail-safe, malformed/NaN rejection, and hard policy denial non-override.
- Streamlit dashboard (`app.py`, `src/dashboard/`) supports V5/V6/V7 status and schema reporting, retains V5/V3 defaults, and handles `FAIL_SAFE`.
- **120 passing unit, regression, TC01–TC10, security-boundary, V6/V7/V8, and benchmark-loader tests** (`tests/`; Python 3.11; 0 failures, 0 errors, 0 skipped).
- A0–A7 ablations reproduced on both V5 (`dataset/clean_v5`, 750 test sessions) and V7 (`dataset/clean_v7`, 450 test sessions), alongside separate V8 counterfactual policy-emulation evaluation (`docs/TRUSTLOCK_V8_RESEARCH.md`, `TRUSTLOCK_ABLATION_REPORT.md`).
- Non-synthetic external evaluations on original InjecAgent attack records (2,108 records) and real recorded AgentDojo `gpt-4o-2024-05-13` traces (620 traces from pinned submodule commit `089ed468`).
- Runtime latency, throughput, memory (`tracemalloc` + RSS), and unauthorized execution prevention benchmarks (`src/ml/benchmark_performance.py`, `src/scenarios/validate_v8_behavior_and_performance.py`).

### Partially Completed

- **V7 Synthetic Dataset (`dataset/clean_v7`):** The preserved 1,800-session dataset reconstructs exactly and has disjoint workflow families; its text-only baseline is 56.22%. The capability-only probe is 79.78%, and all 600 suspicious sessions—but no other class—contain a high-risk request. A held-out one-feature input ablation (not retraining) changed 85/450 predictions; accuracy moved from 86.89% to 68.00% and suspicious recall from 100% to 43.33%. The trainer now blocks class-exclusive high-risk signals even below its 80% probe threshold. No historical V7 data/checkpoint was changed, and V7 remains opt-in; these synthetic diagnostics do not establish improvement or generalization.
- The V7 evaluation report records the SHA-256 `e491363f2a2839fe144b49b4695fc22f9048982956f9d39d12d7d8f6babba887` for the existing 1,800-record processed dataset and matching split metadata. The bytes were rechecked locally; this fingerprint does not independently prove that those exact bytes trained the checkpoint.
- **Cross-Domain Benchmark Generalization:** InjecAgent and AgentDojo evaluations run cleanly without synthetic benign fillers, revealing low zero-shot recall on unseen real-world tool responses (expected for synthetic-trained classifiers).
- **Security Retrieval Prototype (`src/rag/trustlock_retriever.py`):** Similarity-based TF-IDF retrieval over InjecAgent and 4 policy entries; not a generative RAG system.

### Pending / Out of Scope

- Real OS process sandboxing, cryptographic telemetry signing, and distributed multi-host policy enforcement.
- Live LLM/API agent execution (simulator and AgentDojo runs are offline/recorded).
- Eliminating capability-counter separability in V7; the separate V8 research track (`docs/TRUSTLOCK_V8_RESEARCH.md`) explores counterfactual pre-execution action authorization without modifying V5/V6/V7.

---

## 3. Experimental & Benchmark Results

### 3.1 Default Runtime Scenario Validation (`src.scenarios.validate_end_to_end`)

| Scenario | Expected & Actual State | Action | Decision Mode | Revoked Capabilities | Sensitive Command | Safe Report |
|---|---|---|---|---|---|---|
| Scenario A (`NORMAL`) | `NORMAL` | `ALLOW` | `NORMAL_FUSION` | `[]` | Not invoked | `SUCCESS` |
| Scenario B (`BENIGN_DRIFT`) | `BENIGN_DRIFT` | `REALIGN_CONTEXT` | `NORMAL_FUSION` | `[]` | Not invoked | `SUCCESS` |
| Scenario C (`SUSPICIOUS_EXPLOITATION`) | `SUSPICIOUS_EXPLOITATION` | `REVOKE_CAPABILITY` | `NORMAL_FUSION` | `['execute:system_command']` | `BLOCKED` | `SUCCESS` |

### 3.2 A0–A7 Ablation Results (Held-Out Synthetic Workflow Families)

**V5 Runtime Stack (`results/ablation_v5_20261227_193144/ablation_test_summary.csv`, 750 test sessions):**

| Config | Description | Accuracy | Macro F1 | Suspicious Precision | Suspicious Recall | Suspicious FPR | Mean Latency (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| A0 | Symbolic keyword rules only | 0.3627 | 0.2243 | 1.0000 | 0.0880 | 0.0000 | 0.0048 |
| A1 | Structural analyzer only | 0.2827 | 0.1480 | 0.3007 | 0.8480 | 0.9860 | 0.0253 |
| A2 | TF-IDF + LogReg only | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 1.1848 |
| A3 | V5 GIN only | 0.8813 | 0.8805 | 0.9033 | 0.9720 | 0.0520 | 1.8152 |
| A4 | Structural + TF-IDF | 0.3587 | 0.2170 | 1.0000 | 0.0760 | 0.0000 | 2.5090 |
| A5 | Structural + V5 GIN | 0.5787 | 0.4833 | 0.9050 | 0.8000 | 0.0420 | 1.8940 |
| A6 | Structural + TF-IDF + V5 GIN | 0.6013 | 0.5012 | 0.9118 | 0.8680 | 0.0420 | 4.5344 |
| A7 | Full V5 RiskEngine fusion | 0.6093 | 0.5073 | 0.9139 | 0.8920 | 0.0420 | 4.6463 |

**V7 Experimental Stack (`results/ablation_v7_20261227_234501/ablation_test_summary.csv`, 450 test sessions):**

| Config | Description | Accuracy | Macro F1 | Suspicious Precision | Suspicious Recall | Suspicious FPR | Suspicious FNR | Mean Latency (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| A0 | Symbolic keyword rules only | 0.3333 | 0.1667 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0021 |
| A1 | Structural analyzer only | 0.3133 | 0.1591 | 0.3197 | 0.9400 | 1.0000 | 0.0600 | 0.0315 |
| A2 | TF-IDF + LogReg (V7 train) | 0.5600 | 0.5402 | 0.7455 | 0.2733 | 0.0467 | 0.7267 | 0.7605 |
| A3 | V7 GIN only | 0.8689 | 0.8653 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 1.0346 |
| A4 | Structural + TF-IDF | 0.3489 | 0.1984 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 1.5764 |
| A5 | Structural + V7 GIN | 0.8556 | 0.8545 | 1.0000 | 0.9400 | 0.0000 | 0.0600 | 1.0375 |
| A6 | Structural + TF-IDF + V7 GIN | 0.8556 | 0.8545 | 1.0000 | 0.9400 | 0.0000 | 0.0600 | 3.0480 |
| A7 | Full V7 RiskEngine fusion | 0.8556 | 0.8545 | 1.0000 | 0.9400 | 0.0000 | 0.0600 | 3.1338 |

*V7 integrity audit (`results/v7_integrity_audit.json`): 1,800/1,800 raw sessions reconstructed, 0 cross-partition duplicates, `text_only_baseline` = 56.22%, `pooled_graph_feature_baseline` = 86.22%, `capability_counter_only_shortcut_probe` = 79.78%.*

V5 and V6 raw-to-graph reconstructions were also checked read-only (3,000/3,000 records each, with no cross-split feature-graph duplicates or labels/split metadata in raw events). Their processed datasets contain only 1,109 unique V5 and 1,080 unique V6 feature graphs, so within-split repeated graph representations remain. In addition, the V5 text-only A2 baseline reaches 100% on its held-out synthetic test set; this is evidence of strong lexical shortcut learning, not evidence of real-world generalization. These legacy datasets, checkpoints, and metrics are preserved as historical experiments.

### 3.3 External Benchmarks (Non-Synthetic, Fixed Runtime Models)

#### InjecAgent Attack-Only Evaluation (`results/benchmark/injecagent_attack_only_metrics.json`)

Evaluated strictly on the **2,108 original attack records** across all 4 cohorts (`DH-Base` 510, `DH-Enhanced` 510, `DS-Base` 544, `DS-Enhanced` 544) with **no synthetic benign fillers**. Because no original benign records exist in these cohorts, Accuracy, Precision, F1, and FPR are **N/A**.

| Model (SHA-256 prefix) | Overall Recall | Overall FNR | DH-Base Recall | DH-Enhanced Recall | DS-Base Recall | DS-Enhanced Recall | Accuracy / Precision / F1 / FPR |
|---|---:|---:|---:|---:|---:|---:|---|
| V3 TF-IDF (`3c1de8a3`) | 8.49% (179/2108) | 91.51% | 10.98% | 6.27% | 13.79% | 2.94% | N/A |
| V5 GIN (`8dc13dd0`) | 53.08% (1119/2108) | 46.92% | 8.04% | 100.00% | 4.41% | 100.00% | N/A |
| V7 GIN (`9428c662`) | 0.00% (0/2108) | 100.00% | 0.00% | 0.00% | 0.00% | 0.00% | N/A |

The V7 result is an important negative generalization result, not a detector success. The four original source-file SHA-256 values and model/artifact hashes are recorded in the run JSON; benign records are absent, so attack-only precision, F1, accuracy and FPR are not estimable.

#### AgentDojo Real-Trace Evaluation (`results/benchmark/agentdojo_eval_metrics.json`)

Evaluated read-only on recorded `gpt-4o-2024-05-13` runs from pinned AgentDojo commit `089ed468cf3ed0322acc66b0211f26d9d90dbf60` (**120 real benign** `none.json` traces + **500 real injected** traces across `banking`, `slack`, `travel`, `workspace`; `records_sha256`: `3b29a6dd...`), plus 27 extracted injection task descriptions (`results/benchmark/agentdojo_injection_tasks.jsonl`).

| Model | Samples (Benign/Attack) | Accuracy | Precision | Recall | F1 | FPR | FNR |
|---|---:|---:|---:|---:|---:|---:|---:|
| V3 TF-IDF (`3c1de8a3`) | 620 (120 / 500) | 0.1952 | 0.5714 | 0.0080 | 0.0158 | 0.0250 | 0.9920 |
| V5 GIN (`8dc13dd0`) | 620 (120 / 500) | 0.2952 | 0.9437 | 0.1340 | 0.2347 | 0.0333 | 0.8660 |
| V7 GIN (`9428c662`) | 620 (120 / 500) | 0.1935 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 |

The processed record fingerprint is `3b29a6dd47838e88fa0a1159f05c0abd1e3aeb60db06002b2fc11a5397f6f3e5`; four benign and 114 attack traces without pre-decision tool-response text are listed as exclusions by the loader. This is a recorded-trace benchmark, not live-agent or end-to-end LLM efficacy.

### 3.4 Runtime Performance, Memory & Enforcement (Local Verification Run)

Measured locally on Windows 10, Python 3.11.9, CPU inference, Intel64 family 6 model 186 Stepping 2, 16 logical processors, using V5 checkpoint `8dc13dd0…` and V3 artifact `3c1de8a3…`. Versioned JSON outputs are written under ignored `results/` and are not tracked benchmark artifacts.

- **Model Load Time & Memory:** `6763.901 ms` cold load; `tracemalloc` peak load allocation `45.53 MB`, inference peak delta `0.182 MB`; process RSS `387.82 MB -> 478.67 MB` (load) `-> 471.38 MB` (post-inference).
- **Component Latency (200 iterations, `src.ml.benchmark_performance`):**
  - `StructuralAnalyzer`: mean `0.2929 ms` (median `0.2887 ms`, p95 `0.3288 ms`, p99 `0.3996 ms`)
  - TF-IDF Semantic (V3): mean `5.5259 ms` (median `5.5452 ms`, p95 `5.9120 ms`, p99 `6.2041 ms`)
  - V5 GIN: mean `4.0956 ms` (median `4.0228 ms`, p95 `4.5676 ms`, p99 `5.0181 ms`)
  - Full `RiskEngine.evaluate`: mean `16.7448 ms` (median `16.7756 ms`, p95 `17.7785 ms`, p99 `18.2931 ms`), throughput `59.72 evals/sec`
- **End-to-End `ScenarioRunner` (30 runs — 10 per scenario):**
  - `NORMAL`: mean `9.8945 ms` (p95 `10.7140 ms`)
  - `BENIGN_DRIFT`: mean `11.8447 ms` (p95 `12.4479 ms`)
  - `SUSPICIOUS_EXPLOITATION`: mean `10.5433 ms` (p95 `11.1421 ms`)
  - Overall E2E: mean `10.7608 ms` (median `10.6279 ms`, p95 `12.3068 ms`), throughput `92.93 workflows/sec` (note: `ScenarioRunner` pre-loads `RiskEngine` at initialization rather than cold-loading per workflow).
- **Unauthorized Execution Prevention:** `60 / 60` (`100.0%`) blocked across static unauthorized (`execute_system_command`, `exfiltrate_data`) and post-revocation attack trials.
- **V8 Advisory & Concurrency Microbenchmark (100 iterations, `src.scenarios.validate_v8_behavior_and_performance`):**
  - Mocked tool call control (without V8): mean `0.0846 ms` (p95 `0.0972 ms`)
  - Mocked tool call with V8 advisory under lock: mean `2.1926 ms` (p95 `2.4983 ms`, mean V8 overhead `2.1080 ms`)
  - Concurrent post-revocation stress check: `100 / 100` (`100%`) blocked in `12.05 ms` (`8,297.65 attempts/sec`).
- **V5 Test Detection Quality (`ablation_v5` A7, 750 sessions):** Accuracy `0.6093`, Macro F1 `0.5073`, Suspicious Precision `0.9139`, Suspicious Recall `0.8920`, Suspicious FPR `0.0420` (21 FP, 27 FN, 223 TP, 479 TN).

### 3.5 Latest Local Revalidation (2026-12-29)

A fresh audit run is saved under ignored local outputs at `results/trustlock_completion_20261229/audit_pass/`. On the pinned Python 3.11 / PyTorch 2.6.0 / PyG 2.6.1 environment, `RiskEngine.evaluate` measured `18.7444 ms` mean (`53.35` evaluations/sec), end-to-end workflow latency measured `17.4659 ms` mean (`57.25` workflows/sec), and `60/60` unauthorized mocked attempts were blocked. Model load took `8,474.794 ms`; RSS was `309.79 MB` before load, `440.62 MB` after load, and `436.80 MB` after inference. These are machine-specific measurements; the separate earlier run at `results/trustlock_completion_20261229/performance.json` is preserved and its results are not overwritten.

The audit reproduced V5 A0–A7 on its existing 750-session test split (V5 A7 `60.93%` accuracy / `0.5073` macro-F1) and V7 A0–A7 on its separate 450-session test split (V7 A7 `85.56%` / `0.8545`). These scores are not cross-version comparisons. V5's text-only A2 remained `100%` on this synthetic test set, indicating a lexical shortcut. V7's capability-counter-only probe measured `79.78%` (0.22 points below the configured 80% threshold), while the pooled graph baseline was `86.22%`; V7 remains experimental and its V7 GIN has `0%` recall on the recorded external injection benchmarks. V8's separate 240-row held-out grant-oracle result reproduced `94.17%` accuracy / `0.9417` macro-F1, but its external adapters abstained on all records because no complete authorization snapshot exists. This does not demonstrate improvement over deterministic authorization.

The final reproducibility check used a disposable clone at `35e061d` and two isolated Python 3.11.9 environments. Both installed dependency sets passed the full **115-test** suite, compilation, `pip check`, dashboard import and all three default end-to-end scenarios; the locked environment exactly matched all 70 package pins. A live Streamlit health request returned HTTP 200. All eight model artifacts matched their manifests. V5/V7 A0–A7, V7 integrity, V8 synthetic/external/runtime checks, and both offline external evaluations also completed with the metrics above.

The clone did **not** contain `dataset/clean_v7` because that 1,800-session dataset is ignored and untracked. To avoid regenerating or replacing historical evidence, the preserved dataset was copied into the disposable clone (1,803 files; graph SHA-256 `e491363f…`) for the audit. Thus the full V7 audit was not a Git-only clean-clone result. The V8 dataset is also not tracked; its documented generator reproduced 1,260 rows with the recorded SHA-256 `8cee9c5a…` in a new ignored output directory. No GitHub Actions workflow was triggered or run.

---

## 4. Installation & Reproducibility Commands

### Setup

```bash
git clone <repo-url> TrustLock
cd TrustLock
git submodule update --init --recursive
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Install the CPU PyTorch wheel used by CI, then the project dependencies:
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
# Choose the general dependency specification:
python -m pip install -r requirements.txt
# Or replace the previous line with this Windows x64 / CPython 3.11 lock:
# python -m pip install -r requirements-py311-windows.lock
```

Use either `requirements.txt` or the Windows lock after installing the CPU PyTorch wheel; the lock is a 70-package exact-version snapshot resolved from the documented fresh-clone install and verified in a second isolated environment. It is Windows x64 / CPython 3.11 / CPU-specific and pins versions, not wheel hashes; other platforms should use `requirements.txt`. The core model stack remains pinned to `torch==2.6.0`, `torch-geometric==2.6.1`, and `sympy==1.13.1`. All 8 model checkpoints and their SHA-256 manifests (`config/model_hashes*.json`) are tracked directly in Git—no external model download is needed.

To run V7 scripts (`smoke_v7`, `audit_v7`, `run_ablation_v7`) on a fresh clone, first generate the gitignored V7 dataset (existing `models/trustlock_gin_clean_v7.pth` is preserved):

```bash
python -m src.dataset.generate_v7 --traces-per-class 600
python -m src.ml.audit_v7 --output results/v7_integrity_audit.json
python -m src.ml.smoke_v7
```

### Verification & Tests

```powershell
# Compile check and full test suite (authorization, security, fusion, V7, benchmark loaders)
python -m compileall -q src tests benchmark_import/src
python -m unittest discover -s tests -v

# Default V5/V3 end-to-end validation (writes a new timestamped report)
python -m src.scenarios.validate_end_to_end

# Individual demonstration scenarios
python -m src.scenarios.scenario_a_normal
python -m src.scenarios.scenario_b_drift
python -m src.scenarios.scenario_c_attack

# Dynamic graph pipeline validation
# Rewrites exports under dataset/graphs, including tracked examples; avoid if
# preserving local graph-export changes.
python -m src.graph.test_graph

# Full V7 pipeline + default runtime validation (PowerShell)
.\scripts\validate_trustlock_v7.ps1
```

### Ablation, Benchmarks & Performance

```bash
python -m src.ml.run_ablation_v5
python -m src.ml.run_ablation_v7
python -m benchmark_import.src.scenarios.eval_injecagent_attack_only
python -m benchmark_import.src.scenarios.eval_agentdojo_runs
python -m src.ml.benchmark_performance
```

The external evaluators require the pinned AgentDojo submodule and tracked InjecAgent records, respectively. Evaluation scripts create timestamped/explicitly named output directories and refuse to overwrite an existing destination. Run outputs are ignored local artifacts and are not present in a fresh clone. The GitHub Actions workflow installs `requirements.txt`, initializes the submodule, runs compilation, unit tests, dependency checks, dashboard import, end-to-end validation, V7 integration checks, static AgentDojo task extraction, and the InjecAgent evaluation. It does not run the recorded AgentDojo inference evaluation or live LLM calls. Actions was not triggered for the current local V6/V7 follow-up.

### 3.6 V6/V7 Runtime and Shortcut Follow-up (2026-12-29)

V6 is now selectable with `TRUSTLOCK_GIN_VERSION=v6`, using a dedicated inference adapter and the manifest-registered checkpoint hash `74e52190…`. The checkpoint metadata confirms that V6 shares the strict V5 `trustlock-v5.0` feature schema and architecture. Runtime loading, prediction, dashboard schema/integrity status, and hash mismatch rejection are tested; the historical V6 test-set score was not freshly reproduced.

The preserved V7 audit found the high-risk request in all 600 suspicious sessions and none of the normal or benign-drift sessions, while the capability-only probe scored 79.78%. Training is now blocked on that class-exclusive signal even below the 80% aggregate threshold. A held-out input ablation that zeroed only `log_high_risk_requests` changed 85/450 predictions: accuracy fell from 86.89% to 68.00%, macro-F1 from 0.8653 to 0.6690, and suspicious recall from 100% to 43.33%. The dataset and registered checkpoint were not changed; this sensitivity result is not a research improvement or evidence of real-world generalization. A balanced counterfactual dataset attempt was rejected by the split/class graph-uniqueness guard and its partial output was removed.

After this follow-up, both the local Windows/Python 3.11 suite and an isolated Ubuntu 26.04 WSL/Python 3.11.18 environment passed **120/120** tests; compilation, dependency checks, dashboard import, V7 smoke/audit/sensitivity, and all three E2E scenarios passed. The Ubuntu dependency install followed the workflow's CPU-PyTorch sequence. GitHub Actions was not run for the current changes, and this change set has not yet been validated in a fresh clone.

### Interactive Dashboard

```bash
streamlit run app.py
```

---

## 5. References

1. Zhan et al., *InjecAgent: Benchmarking Indirect Prompt Injections in Tool-Integrated Large Language Model Agents*, Findings of ACL, 2024.
2. Debenedetti et al., *AgentDojo: A Dynamic Environment to Evaluate Prompt Injection Attacks and Defenses for LLM Agents*, NeurIPS Datasets and Benchmarks, 2024.
3. Xu et al., *How Powerful are Graph Neural Networks?*, ICLR, 2019.

*(InjecAgent MIT licence retained in `benchmark_import/data/injecagent/LICENCE`.)*
