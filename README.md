# TrustLock
## Zero-Trust Real-Time Telemetry Framework for Machine-to-Machine (M2M) Agentic Orchestration

## 1. Project Overview

TrustLock is a prototype security framework designed to monitor interactions between agents and tools in multi-agent M2M workflows.

It collects structured telemetry, constructs dynamic interaction graphs, analyses structural and semantic behaviour, combines machine-learning predictions with symbolic security rules, and simulates fine-grained capability revocation.

The primary objective is to restrict suspicious agent actions while allowing unrelated safe workflow operations to continue.

### Risk States

1. **NORMAL:** Expected agent behaviour.
2. **BENIGN_DRIFT:** Behavioural deviation that triggers context realignment without capability revocation.
3. **SUSPICIOUS_EXPLOITATION:** Suspicious behaviour that can trigger capability revocation.

## 2. Implemented Architecture

### Telemetry Collection
Structured telemetry records agent identifiers, session identifiers, operations, requested capabilities, outcomes and contextual information.

### Multi-Agent Simulator
The prototype includes:
- Planner Agent
- Worker Agent A
- Worker Agent B

Tools are mocked for controlled experimentation. No real system commands or external services are executed.

### Dynamic Interaction Graph
NetworkX directed graphs represent agent-to-agent and agent-to-tool interactions. Node and edge attributes capture interaction statistics and execution outcomes.

### Structural Anomaly Analysis
A rule-based analyser compares observed interaction patterns against predefined baselines and identifies suspicious transitions.

### Graph Isomorphism Network (GIN)
A three-layer GIN architecture implemented using PyTorch Geometric performs graph-level classification.

An experimental checkpoint is available separately from the original checkpoint.

### Semantic Classification
A TF-IDF and Logistic Regression pipeline classifies telemetry text into NORMAL, BENIGN_DRIFT and SUSPICIOUS_EXPLOITATION categories.

### Neuro-Symbolic Risk Engine
The risk engine combines structural analysis, symbolic checks, semantic classification and GIN predictions to determine a risk state and enforcement action.

### Capability Enforcement
The prototype supports simulated capability revocation. For example, it can revoke `execute:system_command` for Worker Agent B while allowing safe report-writing operations to continue.

## 3. Dataset Information

### Synthetic TrustLock Dataset

The experimental graph dataset contains 300 samples:

| Class | Samples |
|---|---:|
| NORMAL | 100 |
| BENIGN_DRIFT | 100 |
| SUSPICIOUS_EXPLOITATION | 100 |
| Total | 300 |

The graph dataset contains eight-dimensional node features and four-dimensional edge attributes.

**Limitation:** A diversity audit identified only eight unique graph structures. Therefore, the current model results are preliminary and do not establish generalization to unseen real-world interactions.

### InjecAgent Benchmark

The project imports 1,054 original base test cases from InjecAgent:
- 510 Data and Harm-related cases.
- 544 Data and Security-related cases.

A custom loader adapts benchmark examples into simulated TrustLock telemetry sessions. Paired benign examples use harmless filler text authored for this project; these are not original InjecAgent benign samples.

**Dataset attribution:** InjecAgent is distributed under the MIT License.
Copyright (c) 2023 Qiusi Zhan. The original licence and copyright notice
are retained in `benchmark_import/data/injecagent/LICENCE`.
## 4. Additional Experiments

The following experimental components are included:

- Random Forest classification of six InjecAgent attack categories.
- Isolation Forest anomaly-detection experiment.
- TF-IDF and Logistic Regression semantic evaluation.
- TF-IDF cosine-similarity security retrieval prototype.

The retrieval component indexes benchmark examples and four manually authored security policies. It is a retrieval-only prototype, not a fully integrated generative RAG system.

These benchmark experiments are separate from the primary runtime risk engine unless explicitly stated otherwise.

## 5. Experimental Results

### GIN Experimental Model

- Training samples: 240
- Test samples: 60
- Training accuracy: 100%
- Test accuracy: 100%
- Precision: 1.00
- Recall: 1.00
- F1-score: 1.00

These are preliminary results on a small synthetic dataset with limited graph diversity.

### InjecAgent Semantic Classification

| Condition | Precision | Recall | F1 | FPR |
|---|---:|---:|---:|---:|
| EASY | 0.610 | 1.000 | 0.757 | 0.641 |
| HARD | 0.578 | 1.000 | 0.733 | 0.729 |

The high false-positive rates indicate the need for improved benign data and calibration.

### Random Forest Experiment

- Original records: 1,054
- Training records: 843
- Test records: 211
- Accuracy: 1.00
- Macro F1: 1.00
- Weighted F1: 1.00

This is a preliminary random record-level attack-category classification result, not malicious-versus-benign detection.

### Isolation Forest Experiment

| Condition | Precision | Recall | F1 | FPR |
|---|---:|---:|---:|---:|
| EASY | 0.459 | 0.235 | 0.311 | 0.278 |
| HARD | 0.431 | 0.284 | 0.343 | 0.376 |

These results are exploratory and depend on the synthetic benign data and experimental contamination setting.

## 6. Project Structure

```text
TrustLock/
├── config/
├── dataset/
│   ├── raw/
│   ├── processed/
│   ├── graphs/
│   ├── metadata/
│   ├── expanded/
│   └── experimental_v2/
├── benchmark_import/
│   ├── data/
│   └── src/
├── models/
│   ├── trustlock_gin.pth
│   ├── trustlock_gin_experimental_v2.pth
│   ├── trustlock_tfidf.joblib
│   ├── injecagent_random_forest.joblib
│   ├── benchmark/
│   └── rag/
├── src/
│   ├── analyzer/
│   ├── authorization/
│   ├── dataset/
│   ├── graph/
│   ├── ml/
│   ├── rag/
│   ├── risk_engine/
│   ├── scenarios/
│   ├── simulator/
│   └── telemetry/
├── requirements.txt
└── README.md
```

## 7. Installation

Requirements:
- Python 3.11 recommended.
- Dependencies listed in `requirements.txt`.

Install dependencies:

```bash
pip install -r requirements.txt
```

## 8. Running Demonstration Scenarios

Run the following commands from the project root:

### Normal Workflow

```bash
python -m src.scenarios.scenario_a_normal
```

### Benign Drift

```bash
python -m src.scenarios.scenario_b_drift
```

### Suspicious Exploitation

```bash
python -m src.scenarios.scenario_c_attack
```

### Graph Pipeline Validation

```bash
python -m src.graph.test_graph
```

## 9. Additional Experiments

### Experimental GIN Training

```bash
python -m src.ml.train_experimental
```

This saves a separate experimental checkpoint. The original checkpoint should be preserved.

### InjecAgent Random Forest

```bash
python -m src.ml.random_forest_injecagent
```

### InjecAgent Isolation Forest

```bash
python -m src.ml.isolation_forest_injecagent
```

### Security Retrieval Prototype

```bash
python -m src.rag.trustlock_retriever
```

The InjecAgent evaluation script uses a custom import-path workaround because both the main project and benchmark use a package named `src`. Refer to the project evaluation instructions for that command.

## 10. Future Work

The following are planned extensions, not completed features:

- Expand graph dataset diversity and collect additional telemetry.
- Perform stronger group-based and scenario-based model evaluation.
- Integrate retrieval results into the primary risk engine.
- Extend the retrieval prototype into a complete generative RAG pipeline.
- Reduce false positives and calibrate risk thresholds.
- Connect the framework to a controlled real agent environment.
- Improve structural baselines for legitimate new interactions.
- Develop an interactive monitoring dashboard.
- Conduct latency, scalability and deployment evaluations.
- Perform ablation studies and broader quantitative evaluation.

## 11. Limitations

- The current simulator uses mocked tools.
- The telemetry and graph datasets are synthetic.
- InjecAgent is an indirect prompt-injection benchmark, not an M2M telemetry dataset.
- The benchmark's benign counterparts are project-generated.
- The graph dataset has limited structural diversity.
- Some experimental evaluations use random splits and may overestimate generalization.
- The retrieval prototype is not a complete generative RAG implementation.
- The dashboard and production deployment are not implemented.

## 12. References

1. Zhan et al., "InjecAgent: Benchmarking Indirect Prompt Injections in Tool-Integrated Large Language Model Agents," Findings of ACL, 2024.
2. Xu et al., "How Powerful are Graph Neural Networks?", ICLR, 2019.
3. PyTorch: https://pytorch.org/docs/
4. PyTorch Geometric: https://pytorch-geometric.readthedocs.io/
5. NetworkX: https://networkx.org/documentation/
6. Scikit-learn: https://scikit-learn.org/stable/

---

**TrustLock – Project Implementation Documentation**

This README distinguishes implemented prototype components, separate experimental components and proposed future work. Reported experimental results should not be interpreted as production performance guarantees.