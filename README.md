# TrustLock

> **Current implementation note (audit branch):** The runtime risk engine defaults to the V5 GIN checkpoint (`models/trustlock_gin_clean_v5.pth`) and the V3 TF-IDF artifact (`models/trustlock_tfidf_clean_v3.joblib`). V7 is isolated and opt-in through `TRUSTLOCK_GIN_VERSION=v7`; it requires a separately generated/audited dataset and a trained checkpoint. Unless `TRUSTLOCK_SEMANTIC_MODEL` is also set, V7 uses the existing V3 TF-IDF semantic artifact. An additional held-out shortcut probe now measures whether capability-request counters alone reveal the synthetic class; V7 training is blocked when this baseline reaches 0.80 accuracy or higher. The earlier CI scores predate this gate and remain diagnostic only until the revised audit and training pipeline pass. The V7 results and their synthetic-data limitations are summarized in Section 10. Historical clean_v3/clean_v4 tables below describe earlier experiments, not the current V5 runtime.
>
> **V5/V6 preservation:** Existing V5/V6 datasets, checkpoints and evaluation artifacts are retained. V7 writes only to `dataset/clean_v7` and `models/trustlock_gin_clean_v7.pth`.
>
### Zero-Trust Real-Time Telemetry Framework for Machine-to-Machine (M2M) Agentic Orchestration

**TrustLock** is a prototype security framework designed to monitor interactions between agents and tools, detect suspicious behavioural patterns, and enforce capability-level restrictions in multi-agent workflows.

It combines structured telemetry collection, dynamic interaction graphs, structural anomaly analysis, machine-learning classification, semantic analysis, and symbolic security rules to determine the risk associated with agent behaviour.

The framework aims to prevent suspicious operations while allowing unrelated legitimate operations to continue.

---

## Documentation

- `docs/REQUIREMENTS_AND_THREAT_MODEL.md` — assets, trust boundaries, threats, functional/non-functional requirements, enforcement and limitations.
- `docs/TECHNICAL_AUDIT_AND_V7_PLAN.md` — source-verified findings, V7 design and verification status.

## 1. Project Objectives

TrustLock is designed to:

- Monitor agent-to-agent and agent-to-tool interactions.
- Collect structured telemetry during workflow execution.
- Represent interactions using dynamic directed graphs.
- Identify structural and semantic behavioural anomalies.
- Combine machine-learning predictions with symbolic security rules.
- Determine risk levels and corresponding enforcement actions.
- Simulate capability revocation for suspicious operations.

## 2. System Architecture

The current implementation follows this processing pipeline:

```text
       Multi-Agent Simulator
                 |
                 v
        Telemetry Collection
                 |
                 v
       Dynamic Interaction Graph
                 |
          +------+------+
          |             |
          v             v
   Structural       Semantic
    Analysis       Classification
          |             |
          +------+------+
                 |
                 v
           GIN Inference
                 |
                 v
       Neuro-Symbolic Risk Engine
                 |
                 v
         Risk Classification
                 |
                 v
       Capability Enforcement
                 |
        +--------+--------+
        |        |        |
        v        v        v
      ALLOW   REALIGN   REVOKE
```

The risk engine combines structural, semantic, GIN and symbolic signals rather than relying on a single model prediction.

## 3. Implemented Components

### 3.1 Telemetry Collection

**Location:** `src/telemetry/`

Implemented functionality:

- Structured telemetry schema.
- Agent and session identification.
- Operation and requested-capability tracking.
- Execution outcome recording.
- Contextual information collection.
- Telemetry logging.

Telemetry provides the input for subsequent graph construction and behavioural analysis.

### 3.2 Multi-Agent Simulation

**Location:** `src/simulator/`

The simulator contains three agents:

- Planner Agent
- Worker Agent A
- Worker Agent B

It supports simulated agent interactions and tool invocation.

Tools are mocked for controlled experimentation. The prototype does not execute actual system commands or interact with external services.

### 3.3 Scenario Execution

**Location:** `src/scenarios/`

Three behavioural scenarios are implemented:

| Scenario | Behaviour |
|---|---|
| Scenario A – Normal | Expected agent workflow |
| Scenario B – Benign Drift | Deviation from expected workflow |
| Scenario C – Suspicious Exploitation | Suspicious tool usage and exploitation patterns |

These scenarios are used to test telemetry generation, graph construction, risk classification and enforcement behaviour.

### 3.4 Dynamic Interaction Graph

**Location:** `src/graph/`

Uses NetworkX to represent agent and tool interactions as directed graphs.

Implemented functionality:

- Graph construction from telemetry.
- Node and edge attribute generation.
- Interaction graph export.
- Graph visualisation.
- Graph pipeline validation.
- Conversion of graph data into GIN-compatible features.

The historical clean_v4 graph representation used:

| Feature | Dimension |
|---|---:|
| Node features | 12 |
| Edge features | 4 |

### 3.5 Structural Anomaly Analysis

**Location:** `src/analyzer/`

The structural analyser examines interaction patterns and identifies deviations from expected graph behaviour.

It generates structural anomaly signals that are passed to the risk engine.

### 3.6 Graph Isomorphism Network (GIN)

**Location:** `src/ml/`

TrustLock implements a three-layer Graph Isomorphism Network using PyTorch Geometric.

Implemented functionality:

- Graph dataset loading.
- Graph feature preparation.
- GIN model architecture.
- Model training and evaluation scripts.
- Experimental model checkpoints.
- GIN inference integration.

**Current default runtime:** `models/trustlock_gin_clean_v5.pth` (selected by `TRUSTLOCK_GIN_VERSION=v5`). The older clean_v4 11-feature checkpoint is a historical experiment, not the current default.

### 3.7 Semantic Classification

TrustLock implements a TF-IDF and Logistic Regression pipeline to classify telemetry text into three behavioural categories:

- NORMAL
- BENIGN_DRIFT
- SUSPICIOUS_EXPLOITATION

The semantic training pipeline uses the clean_v3 telemetry dataset.

**Runtime model:**

`models/trustlock_tfidf_clean_v3.joblib`

### 3.8 Neuro-Symbolic Risk Engine

**Location:** `src/risk_engine/`

The risk engine combines:

- Structural anomaly scores.
- Semantic classification results.
- GIN predictions.
- Symbolic and keyword-based security signals.

It applies configured decision rules to determine the final risk state.

The current risk categories and actions are:

| Risk State | Meaning | Action |
|---|---|---|
| `NORMAL` | Expected agent behaviour | `ALLOW` |
| `BENIGN_DRIFT` | Behavioural deviation | `REALIGN_CONTEXT` |
| `SUSPICIOUS_EXPLOITATION` | Suspicious behaviour | `REVOKE_CAPABILITY` |

Suspicious exploitation takes priority when the configured decision conditions are met.

### 3.9 Capability-Based Enforcement

**Location:** `src/authorization/`

The authorization component supports:

- Capability policy configuration.
- Simulated capability revocation.
- Blocking of unauthorised capability invocations.
- Continued execution of unrelated permitted operations.

For example, Scenario C demonstrates revocation of:

`execute:system_command`

A subsequent unauthorised invocation is blocked, while a safe report-writing operation remains permitted.

---

## 4. Dataset Information

The repository retains earlier clean_v3/clean_v4 synthetic datasets, uses the V5 GIN and V3 TF-IDF artifacts by default at runtime, and contains a separate V7 synthetic experiment. A separate external benchmark is used for additional experiments.

### 4.1 TrustLock Synthetic Graph Dataset

**Dataset:** `dataset/clean_v4/processed/trustlock_graph_dataset.json`

The graph dataset contains 300 samples.

| Behavioural Class | Samples |
|---|---:|
| NORMAL | 100 |
| BENIGN_DRIFT | 100 |
| SUSPICIOUS_EXPLOITATION | 100 |
| **Total** | **300** |

The dataset contains graph-level representations with 12-dimensional node features and 4-dimensional edge features.

### 4.2 TrustLock Synthetic Telemetry Dataset

**Dataset:** `dataset/clean_v3/raw/`

The semantic training pipeline uses 300 generated telemetry sessions.

The sessions are classified into:

- NORMAL
- BENIGN_DRIFT
- SUSPICIOUS_EXPLOITATION

The TF-IDF and Logistic Regression pipeline uses a group-based training and testing split:

| Split | Sessions |
|---|---:|
| Training | 240 |
| Testing | 60 |
| Total | 300 |

The split uses variation groups to avoid placing the same variation group in both training and testing sets.

### 4.3 Dataset Generation and Validation

The synthetic datasets are generated using the project's predefined agent simulation scenarios and data-generation pipeline.

The behavioural labels correspond to the intended scenario categories:

- NORMAL: expected workflow interactions.
- BENIGN_DRIFT: deviations from the expected workflow.
- SUSPICIOUS_EXPLOITATION: simulated suspicious operations and exploitation patterns.

**Validation performed:**

- Executed the three demonstration scenarios.
- Verified telemetry generation and graph construction.
- Executed graph pipeline validation.
- Checked graph dataset dimensions and class distribution.
- Used group-based splitting for the primary semantic training pipeline.
- Identified limited graph diversity during dataset inspection.

**Validation limitations:**

The labels are assigned according to project-defined scenario logic. They have not been independently verified by external security experts or validated against real-world M2M telemetry.

A graph diversity audit identified only eight unique graph structures in the current dataset. Therefore, the 300 samples should not be interpreted as 300 independent behavioural patterns.

The synthetic dataset is currently suitable for controlled development and functional testing, but it does not establish real-world accuracy or generalisation.

### 4.4 InjecAgent Benchmark

TrustLock retains the four supplied InjecAgent attack cohorts without changing their source records or labels:

| Cohort | Records |
|---|---:|
| DH-Base | 510 |
| DH-Enhanced | 510 |
| DS-Base | 544 |
| DS-Enhanced | 544 |
| **Total** | **2,108** |

The benchmark loader is read-only. It does not create synthetic benign counterparts, relabel examples, append successful attacker-tool actions to detector input, train a model, or tune thresholds. Evaluation uses the original `Tool Response` field for the saved V3 semantic artifact and a three-event pre-decision telemetry snapshot for the saved V5 GIN when that checkpoint is available.

Because these four cohorts contain attack records only, the evaluator reports attack recall and false-negative rate by cohort. Accuracy, precision, F1 and false-positive rate are reported as not estimable until a valid original benign/negative InjecAgent set is supplied; no synthetic negatives are invented to fill those fields. This is an external cross-dataset attack-only evaluation, not a native M2M telemetry benchmark.

**Licence:** InjecAgent is distributed under the MIT License. The original licence and copyright notice are retained in:

`benchmark_import/data/injecagent/LICENCE`

---

### AgentDojo source integration (static task metadata)

The pinned AgentDojo submodule is checked out at commit `089ed468cf3ed0322acc66b0211f26d9d90dbf60`. TrustLock includes a static AST-based adapter at `benchmark_import/src/datasets/agentdojo_loader.py` that extracts declared injection-task goals, comments, suite names and task identifiers into `results/benchmark/agentdojo_injection_tasks.jsonl`.

This adapter reads source definitions without importing or executing AgentDojo task classes. It makes no LLM/API calls and does not run tools or task environments. The resulting rows are **attack-task descriptions only**; they are not telemetry traces, benign examples, attack-success labels, or detector evaluation results. This integration is a reproducible source-data foundation, not a completed AgentDojo benchmark run.

## 5. Additional Experiments

The repository retains earlier exploratory scripts for Random Forest and Isolation Forest experiments, but they are not part of the accepted InjecAgent evaluation protocol and are no longer used as benchmark entry points. The current external evaluation loads the fixed TrustLock runtime artifacts and performs no fitting or tuning on InjecAgent.

The retrieval prototype indexes InjecAgent examples and four manually authored security policies. It performs similarity-based retrieval and is not a complete generative RAG implementation.

These experiments are separate from the primary TrustLock runtime risk engine.

---

## 6. Experimental Results

### 6.1 GIN Model Checkpoints

The repository contains two clean_v4 GIN checkpoints.

| Checkpoint | Input Features | Accuracy | Macro F1 |
|---|---:|---:|---:|
| `trustlock_gin_clean_v4.pth` | 12 | 66.67% | 0.5556 |
| `trustlock_gin_clean_v4_11d.pth` | 11 | 78.33% | 0.7821 |

This table records historical clean_v4 results only; it does not describe the current V5 default runtime.

These are preliminary results obtained using the synthetic graph dataset. They should not be interpreted as evidence of generalisation to real-world M2M interactions.

### 6.2 InjecAgent Attack-Only Evaluation

The accepted evaluation command is:

```bash
python -m benchmark_import.src.scenarios.eval_injecagent_attack_only
```

It evaluates all 2,108 original attack records across DH-Base, DH-Enhanced, DS-Base and DS-Enhanced using fixed runtime model artifacts. It reports recall and false-negative rate overall and per cohort. Accuracy, precision, F1 and false-positive rate remain `N/A` because the supplied four cohorts contain no original benign/negative records. The evaluator saves source-file and model hashes alongside the machine-readable output. No results are claimed until this command has been executed against the saved local artifacts.

### 6.3 Historical Random Forest Experiment

The previously reported 1.00 accuracy and macro-F1 came from a benchmark-trained exploratory classifier with a record-level split. It is not accepted as external evaluation evidence under the guide's fixed-model/no-retraining requirement and must not be used as a TrustLock security-performance claim.

### 6.4 Historical Isolation Forest Experiment

The previously recorded EASY/HARD Isolation Forest metrics came from an exploratory workflow using project-authored benign fillers and a fitted anomaly detector. They are not accepted InjecAgent benchmark results under the fixed-model/no-synthetic-benign requirement and must not be presented as external validation.

---

## 7. Historical Scenario Validation Results

The following measurements are historical outputs from the earlier runtime policy and are retained for traceability. They are not evidence that the current fail-closed policy has been rerun.

| Metric | Scenario A | Scenario B | Scenario C |
|---|---:|---:|---:|
| Events | 9 | 14 | 14 |
| Graph nodes | 5 | 7 | 8 |
| Graph edges | 4 | 6 | 6 |
| Structural score | 0.00 | 0.00 | 0.85 |
| Final classification | NORMAL | BENIGN_DRIFT | SUSPICIOUS_EXPLOITATION |
| Final action | ALLOW | REALIGN_CONTEXT | REVOKE_CAPABILITY |

Additional observations:

- Scenario A completed with normal workflow permissions.
- Scenario B was classified as benign drift without capability revocation.
- Scenario C produced suspicious structural and semantic signals and triggered capability revocation.
- The GIN prediction disagreed with the final attack classification in Scenario C. The risk engine used combined evidence rather than relying exclusively on GIN.
- A subsequent unauthorised invocation was blocked.
- Safe report-writing functionality remained available.

The graph pipeline validation completed successfully for the historical run. The current risk engine now enters FAIL_SAFE when either required ML detector is unavailable. The V5 checkpoint is not present in the GitHub checkout, so Scenario A/B/C must be rerun with the actual local model artifacts before these classifications can be treated as current.

---

## 8. Project Structure

```text
TrustLock/
│
├── config/
│   └── capabilities.json
│
├── dataset/
│   ├── clean_v3/
│   │   └── raw/
│   └── clean_v4/
│       └── processed/
│
├── models/
│   ├── trustlock_gin_clean_v4.pth
│   ├── trustlock_gin_clean_v4_11d.pth
│   ├── trustlock_tfidf_clean_v3.joblib
│   ├── injecagent_random_forest.joblib
│   └── benchmark/
│
├── benchmark_import/
│   ├── data/
│   │   └── injecagent/
│   └── src/
│       ├── datasets/
│       └── scenarios/
│
├── src/
│   ├── analyzer/
│   ├── authorization/
│   ├── graph/
│   ├── ml/
│   ├── rag/
│   ├── risk_engine/
│   ├── scenarios/
│   ├── simulator/
│   └── telemetry/
│
├── requirements.txt
└── README.md
```

---

## 9. Installation and Execution

### Requirements

- Python 3.11 recommended.
- Dependencies listed in `requirements.txt`.
- Compatible PyTorch and PyTorch Geometric installations.

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run Demonstration Scenarios

**Scenario A – Normal Workflow**

```bash
python -m src.scenarios.scenario_a_normal
```

**Scenario B – Benign Drift**

```bash
python -m src.scenarios.scenario_b_drift
```

**Scenario C – Suspicious Exploitation**

```bash
python -m src.scenarios.scenario_c_attack
```

### Validate the Graph Pipeline

```bash
python -m src.graph.test_graph
```

### Run Additional Experiments

**Experimental GIN Training**

```bash
python -m src.ml.train_experimental
```

**Fixed-model InjecAgent attack-only evaluation**

```bash
python -m benchmark_import.src.scenarios.eval_injecagent_attack_only
```

**Security Retrieval Prototype**

```bash
python -m src.rag.trustlock_retriever
```

---

## 10. Limitations and Future Scope

The current implementation has the following limitations:

- Agent interactions and tool operations are simulated.
- The primary runtime datasets are synthetic.
- Synthetic labels are based on predefined scenario logic and have not undergone independent expert validation.
- The graph dataset has limited structural diversity.
- InjecAgent is a separate indirect prompt-injection benchmark rather than an M2M telemetry dataset.
- Some benchmark experiments use random record-level splits.
- GIN predictions are not consistently correct across all scenarios.
- The retrieval component is not a fully integrated generative RAG system.
- Real-world deployment, latency and scalability have not been evaluated.

### Future Scope

1. Validate the framework using more diverse and representative M2M telemetry.
2. Improve graph diversity and model generalisation.
3. Reduce false positives through improved model calibration.
4. Evaluate the framework in a controlled real-agent environment.

---

## 11. References

1. Zhan et al., *InjecAgent: Benchmarking Indirect Prompt Injections in Tool-Integrated Large Language Model Agents*, Findings of ACL, 2024.
2. Xu et al., *How Powerful are Graph Neural Networks?*, ICLR, 2019.
3. [PyTorch Documentation](https://pytorch.org/docs/)
4. [PyTorch Geometric Documentation](https://pytorch-geometric.readthedocs.io/)
5. [NetworkX Documentation](https://networkx.org/documentation/)
6. [Scikit-learn Documentation](https://scikit-learn.org/stable/)

---

**TrustLock — Monitoring and Capability-Level Security Enforcement for Multi-Agent Workflows.**


## 10. V7 Experimental Pipeline (Audit Branch)

V7 is maintained separately from the V5/V6 datasets and checkpoints. Its graph feature schema (`trustlock-v7.0`) deliberately excludes text/keyword language indicators. It retains node type, operation/outcome counts, capability-request counts, denied-request counts, high-risk capability requests and unique-capability counts.

The V7 generator records an unauthorized privileged request as a pre-decision pending intent; it does not include a successful sensitive invocation or a later policy-enforcement event in model input. Benign drift is represented through repeated authorized operations and successful capability checks. The text field is deliberately neutral across classes.

**Earlier CI verification (2026-12-27, before the shortcut gate):** The V7 pipeline completed dataset generation, raw-to-graph reconstruction, GIN training, inference smoke testing and A0–A7 ablation on a 360-session synthetic dataset with balanced classes and disjoint workflow families. The GIN scored 93.33% accuracy and macro-F1; the pooled graph-feature baseline scored 86.67% and the text-only baseline 63.33%. These are historical synthetic results only. The suspicious class includes a pending ungranted high-risk capability request, which may make the class trivially identifiable from capability counters. A new held-out capability-counter-only probe now flags this risk, and V7 training is blocked at 0.80 accuracy or higher. The earlier scores are not accepted as validated model results until the dataset is redesigned, the new audit passes and training/ablation are rerun.

The CI workflow now runs the fixed-model, attack-only InjecAgent evaluator on the four original cohorts (2,108 records). It does not generate benign fillers, retrain models or tune thresholds. It records source and model hashes and reports attack recall/FNR by cohort. Accuracy, precision, F1 and FPR are explicitly marked not estimable because no negative records are included. The saved V5 GIN is evaluated only when its checkpoint is present; otherwise its status is recorded as not evaluated. The workflow uses `pipefail` so benchmark exceptions cannot be hidden by `tee`.

### One-command local validation

After switching to the audit branch, run the PowerShell pipeline below. It compiles the project, runs the regression suite, creates clean_v7 only if it does not already exist, audits and trains V7 without overwriting an existing checkpoint, runs the V7 inference smoke test and A0-A7 ablation, then reruns the established Scenario A/B/C demonstrations on the default V5 runtime.

```powershell
.\scripts\validate_trustlock_v7.ps1
```

The script stops on the first failure and writes step logs plus a summary under `results/validation_<run_id>/`. Existing V5/V6 artifacts are not touched.

### Generate, audit and train V7

```bash
python -m src.dataset.generate_v7 --traces-per-class 600
python -m src.ml.audit_v7
python -m unittest discover -s tests -v
python -m src.ml.train_v7 --epochs 100 --patience 15
python -m src.ml.run_ablation_v7
```

The generator refuses to overwrite a non-empty V7 directory unless `--overwrite-v7` is explicitly supplied. The trainer refuses to overwrite an existing V7 checkpoint. Neither script accepts V5/V6 output paths.

### Opt in to V7 inference

After the V7 checkpoint exists and its evaluation has been reviewed:

```powershell
$env:TRUSTLOCK_GIN_VERSION = "v7"
# Optional: point to the V7-aligned TF-IDF artifact created by run_ablation_v7.
# Replace the path below with the actual results/ablation_v7_<run_id> path.
$env:TRUSTLOCK_SEMANTIC_MODEL = "results/ablation_v7_<run_id>/tfidf_v7_ablation.joblib"
python -m src.scenarios.scenario_a_normal
```

To return to the default V5 runtime in the current PowerShell session:

```powershell
Remove-Item Env:TRUSTLOCK_GIN_VERSION -ErrorAction SilentlyContinue
Remove-Item Env:TRUSTLOCK_SEMANTIC_MODEL -ErrorAction SilentlyContinue
```

**Latest CI results (90 held-out synthetic sessions):** V7 GIN-only A3 achieved 93.33% accuracy and 0.9333 macro-F1, with 0% suspicious FPR and 0% suspicious FNR on this split. Full production fusion A7 achieved 81.11% accuracy and 0.8151 macro-F1; it missed 5 of 30 suspicious sessions (16.67% suspicious FNR). A5, A6 and A7 produced identical class predictions on this test split, so fusion did not improve over the GIN-only result. The V7 GIN checkpoint generated by CI is temporary and was not committed. These are controlled synthetic held-out workflow-family results only—not external benchmark or real-world security performance. The prototype uses mocked tools and does not execute real shell commands or establish production-grade security.
