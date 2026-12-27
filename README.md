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

TrustLock also includes a separate integration of the InjecAgent indirect prompt-injection benchmark.

The imported original base test cases contain:

| Category | Records |
|---|---:|
| Data and Harm (DH) | 510 |
| Data and Security (DS) | 544 |
| **Total** | **1,054** |

A custom loader adapts benchmark examples into TrustLock telemetry sessions.

Paired benign examples used in the experiments are harmless filler examples authored for this project. They are not original InjecAgent benign samples.

InjecAgent is an indirect prompt-injection benchmark, not a native M2M telemetry dataset. Its experiments are separate from the primary runtime model-training pipeline.

**Licence:** InjecAgent is distributed under the MIT License. The original licence and copyright notice are retained in:

`benchmark_import/data/injecagent/LICENCE`

---

### AgentDojo source integration (static task metadata)

The pinned AgentDojo submodule is checked out at commit `089ed468cf3ed0322acc66b0211f26d9d90dbf60`. TrustLock includes a static AST-based adapter at `benchmark_import/src/datasets/agentdojo_loader.py` that extracts declared injection-task goals, comments, suite names and task identifiers into `results/benchmark/agentdojo_injection_tasks.jsonl`.

This adapter reads source definitions without importing or executing AgentDojo task classes. It makes no LLM/API calls and does not run tools or task environments. The resulting rows are **attack-task descriptions only**; they are not telemetry traces, benign examples, attack-success labels, or detector evaluation results. This integration is a reproducible source-data foundation, not a completed AgentDojo benchmark run.

## 5. Additional Experiments

The repository contains separate experiments using InjecAgent-derived data.

| Experiment | Purpose |
|---|---|
| Random Forest | Classification of six InjecAgent attack categories |
| Isolation Forest | Anomaly-detection experiment |
| TF-IDF and Logistic Regression | Semantic evaluation |
| TF-IDF Cosine Similarity | Security-related retrieval prototype |

The retrieval prototype indexes InjecAgent examples and four manually authored security policies.

It performs similarity-based retrieval and is not a complete generative RAG implementation.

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

### 6.2 InjecAgent Semantic Evaluation

| Condition | Precision | Recall | F1-score | False Positive Rate |
|---|---:|---:|---:|---:|
| EASY | 0.610 | 1.000 | 0.757 | 0.641 |
| HARD | 0.578 | 1.000 | 0.733 | 0.729 |

The high false-positive rates indicate that the semantic classification pipeline requires better benign data and calibration.

### 6.3 Random Forest Experiment

| Metric | Result |
|---|---:|
| Original records | 1,054 |
| Training records | 843 |
| Test records | 211 |
| Accuracy | 1.00 |
| Macro F1 | 1.00 |
| Weighted F1 | 1.00 |

This experiment performs attack-category classification, not malicious-versus-benign detection. It uses a random record-level split.

### 6.4 Isolation Forest Experiment

| Condition | Precision | Recall | F1-score | False Positive Rate |
|---|---:|---:|---:|---:|
| EASY | 0.459 | 0.235 | 0.311 | 0.278 |
| HARD | 0.431 | 0.284 | 0.343 | 0.376 |

These are exploratory results based on the experimental dataset and configured contamination settings.

---

## 7. Scenario Validation Results

The three demonstration scenarios were executed through the telemetry, graph analysis and risk-classification pipeline.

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

The graph pipeline validation completed successfully for all three scenarios.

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

**InjecAgent Random Forest**

```bash
python -m src.ml.random_forest_injecagent
```

**InjecAgent Isolation Forest**

```bash
python -m src.ml.isolation_forest_injecagent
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

**CI verification (2026-12-27):** The V7 pipeline completed dataset generation, raw-to-graph reconstruction and integrity audits, GIN training, RiskEngine inference smoke testing, and A0–A7 ablation in GitHub Actions. The generated 360-session dataset was balanced across three classes and used disjoint workflow families for train/validation/test. No duplicate graph fingerprints crossed partitions. The text-only baseline scored 63.33% accuracy and 0.6403 macro-F1; the pooled graph-feature baseline scored 86.67% and 0.8653. These baselines indicate that non-text aggregate behaviour is highly predictive, so the GIN result should not be attributed solely to message passing.

The CI workflow also runs the existing InjecAgent semantic-path evaluation against held-out attacker-instruction groups, with easy and instruction-like benign filler sets. This is a limited cross-dataset semantic check: the attack cases are from InjecAgent, but benign counterparts are project-authored fillers, and the tool mapping is an assumption. It does not evaluate the full RiskEngine or establish performance on original benign agent traces. The machine-readable console log is retained as `results/benchmark/injecagent_semantic_audit.txt` in the CI evidence artifact.
A second, separate benchmark step loads the **saved V3 semantic artifact used by the default RiskEngine** and evaluates it without retraining or tuning on InjecAgent. It reports binary attack precision/recall/F1, FPR/FNR, prediction distribution and both tool-response-only and full-session text scopes across easy/hard benign fillers and base/enhanced attack sets. Its outputs are `results/benchmark/runtime_v3_injecagent_audit.txt` and `results/benchmark/runtime_v3_injecagent_metrics.json`. This is the relevant fixed-model cross-dataset diagnostic; it still inherits the synthetic-benign and assumed-tool-mapping limitations above.
A V5 GIN cross-dataset evaluation script is present, but the current GitHub Actions checkout does not contain `models/trustlock_gin_clean_v5.pth`; therefore the V5 benchmark is explicitly marked **SKIPPED** in CI until the checkpoint is made available to the runner. No V5 GIN metrics are claimed. The workflow uses `pipefail` so benchmark exceptions cannot be hidden by `tee`.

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
