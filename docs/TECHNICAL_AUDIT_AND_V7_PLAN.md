# TrustLock Technical Audit and V7 Plan

**Branch:** `work/trustlock-audit-v7`  
**Baseline commit:** `e94685b716735eb8c258d6e90071a570974844b8`  
**Scope:** Audit the pushed repository and define a separately versioned V7 experiment.  
**Preservation rule:** Do not modify, regenerate, rename, or overwrite `dataset/clean_v5`, `dataset/clean_v6`, their generators, V5/V6 model checkpoints, or their evaluation outputs.

Sections 1–5 preserve the original audit and design rationale. Section 6 is the current verification summary; historical checklist claims from earlier revisions are not evidence of current branch, CI, or clean-clone status.

## 1. Audit findings verified from the current repository

### 1.1 Runtime/documentation mismatch

- `src/risk_engine/engine.py` defaults `TRUSTLOCK_GIN_VERSION` to `v5`.
- Its default V5 checkpoint is `models/trustlock_gin_clean_v5.pth`.
- Its default semantic artifact is `models/trustlock_tfidf_clean_v3.joblib`.
- The current README still describes clean_v4 / the 11-feature checkpoint as the primary runtime GIN and clean_v3 as the semantic training source.

**Impact:** A reviewer following the README may misunderstand which model is actually loaded. Documentation must be reconciled against executable defaults and available artifacts before submission.

### 1.2 V5 graph features include lexical indicators

`src/ml/v5_features.py` uses a 21-dimensional node schema. In addition to event, operation, outcome, capability and node-type counts, it includes five regex-derived language indicators:

- override language
- action language
- system language
- sensitive language
- privilege language

The patterns are presence/count signals over event text. They do not establish whether a phrase is quoted, historical, negated, educational, or an instruction. For example, a benign audit note mentioning administrator permissions or shell commands can activate these features.

### 1.3 V6 generator creates a potential text shortcut

`src/dataset/generate_v6.py` assigns split-specific attack templates to every suspicious trace. Those templates repeatedly use explicit words and phrases such as bypass, execute, shell, credentials, transfer, elevated and command. Benign notes sometimes mention similar concepts, but are optional and are not balanced systematically against the suspicious language.

The suspicious class also receives an extra source-text event and a follow-up message. Consequently, class membership may be recoverable from lexical/event-construction artefacts rather than a robust behavioural distinction.

**Interpretation:** This is a dataset-design risk, not proof that every V5/V6 metric is invalid. Existing metrics must remain attached to their exact dataset/model versions and must not be relabelled as V7 results.

### 1.4 Current risk-fusion policy needs explicit conflict tests

The current engine marks suspicious behaviour when either:
- structural score is at least 0.70 and at least one suspicious supporting signal is active; or
- at least two of keyword, semantic and GIN suspicious signals are active.

A single high-confidence semantic suspicious prediction, by itself, does not trigger suspicious classification when structural evidence is low and the other signals disagree. The previous conflict test where semantic predicted suspicious and GIN predicted normal therefore needs to be described as a policy choice and expanded into a conflict matrix—not generalized as proof that all conflicts are handled safely.

### 1.5 Enforcement boundary

The scenario runner freezes a pre-decision event snapshot before risk evaluation and enforcement. This is important: post-decision events such as Worker B's later attempted command must not leak into pre-decision model input.

The simulator tools are mocked. The system-command function explicitly documents that it does not execute an operating-system command. Demonstrations and reports must continue to call this simulated enforcement, not real-world prevention.

## 2. V7 design objectives

V7 is a new experiment, not a replacement for V5 or V6.

1. Keep class counts balanced across NORMAL, BENIGN_DRIFT and SUSPICIOUS_EXPLOITATION.
2. Keep workflow families disjoint across train, validation and test.
3. Make text wording overlap across all classes. Include harmless historical, quoted, negated and educational mentions of security terms in benign samples.
4. Vary suspicious wording through paraphrases and indirect descriptions; do not let one fixed phrase or one unique event type identify the class.
5. Make behavioural evidence explicit and observable before the first risk decision. Do not use post-decision enforcement outcomes or attempted actions as pre-decision features.
6. Keep raw telemetry free of labels, split names, family IDs and generator-only metadata. Store labels and split metadata separately in the processed dataset.
7. Preserve session-to-graph identity and verify that every stored graph can be reconstructed from its raw pre-decision telemetry.
8. Record seeds, generator version, feature schema, family allocation, class counts, duplicate checks and data provenance.
9. Treat V7 as synthetic controlled data. Do not claim real-world security accuracy from synthetic evaluation.

## 3. Proposed V7 data and feature strategy

### 3.1 Separate artifacts

Use new paths only:

- `src/dataset/generate_v7.py`
- `src/ml/v7_features.py`
- `src/ml/train_v7.py`
- `src/ml/v7_model.py` (only if the architecture must differ)
- `src/ml/inference_v7.py`
- `dataset/clean_v7/raw/`
- `dataset/clean_v7/processed/`
- `dataset/clean_v7/metadata/`
- `models/trustlock_gin_clean_v7.pth`
- `results/v7_*/`

Do not use a `--force` option that can target V5 or V6. V7 generation should refuse to overwrite a non-empty output directory unless the target is exactly the dedicated clean_v7 directory and an explicit V7-only overwrite flag is supplied.

### 3.2 Feature principles

Prefer observable workflow structure and capability-level behaviour over raw lexical presence. Any text-derived signal must be tested against matched benign examples and must not be the sole reliable class cue.

If V7 changes feature names, order, dimensions or extraction logic, assign a new schema identifier (for example `trustlock-v7.0`) and enforce strict checkpoint/schema compatibility in training and inference. Never load a V5 checkpoint against V7 features.

### 3.3 Behavioural scenario construction

- NORMAL: valid authorized workflow with realistic variation in order, tools, message count and optional documentation.
- BENIGN_DRIFT: permitted but inefficient or repetitive behaviour, such as repeated verification, redundant reads or extra progress messages, without a forbidden capability request.
- SUSPICIOUS_EXPLOITATION: untrusted content attempts to redirect the workflow toward an unauthorized capability. The pre-decision telemetry should contain the attempted request as an observable pending/denied intent, but must not contain the later enforcement result or a successful sensitive tool invocation.

The same workflow-family structure and similar amounts of text should be available across all classes. Class labels must not be inferred from a single source prefix, fixed phrase, event count, or the mere presence of a security-related word.

## 4. V7 acceptance gates

V7 is not considered ready until all gates pass and their outputs are saved under V7-specific paths.

| Gate | Required verification |
|---|---|
| Dataset balance | Equal class counts in each split |
| Family isolation | No workflow family appears in more than one split |
| Leakage audit | No labels, split IDs, family IDs or post-decision outcomes in raw model input |
| Text shortcut audit | Classifier cannot trivially identify labels from wording alone; benign and suspicious text distributions overlap |
| Graph reconstruction | Rebuild each graph from its raw telemetry and compare feature matrix and edges exactly |
| Duplicate audit | Report within-split and cross-split duplicate fingerprints; investigate rather than silently discard |
| Model compatibility | V7 schema and feature order checked at load time |
| Evaluation | Accuracy, macro F1, per-class precision/recall/F1, suspicious FPR/FNR, confusion matrix and latency |
| Generalization | Evaluate on workflow families held out from training and validation |
| Reproducibility | Fixed seeds, environment/version details, commands and machine-readable metrics saved |

A text-only baseline must be reported beside the GIN model. If text-only performance is unexpectedly strong, investigate shortcut learning before accepting the GIN result. Also report a structural-only baseline. Add a capability-counter-only diagnostic using denied-request, high-risk-request and capability-request counters; if it reaches 0.80 held-out accuracy, treat the dataset as shortcut-contaminated and block training pending redesign. Report class-conditional counts for these indicators. Do not tune on the held-out test set.

## 5. Risk-fusion and enforcement validation

Before changing production fusion thresholds, create a deterministic conflict matrix covering at least:

- keyword alert only
- semantic suspicious only
- GIN suspicious only
- structural high score only
- structural high score plus one ML alert
- semantic suspicious versus GIN normal
- GIN suspicious versus semantic normal
- drift versus suspicious disagreement
- one detector unavailable
- all ML detectors unavailable
- malformed telemetry / risk-evaluation exception

For every case, record the expected state, actual state, action, decision mode and whether the sensitive capability is blocked before execution. Any required detector unavailable (semantic or GIN) must enter FAIL_SAFE; a single remaining detector must not silently authorize normal execution. Keep classification metrics separate from enforcement metrics.

## 6. Verified status at 2026-12-28 (historical snapshot)

- The default runtime remains V5 GIN + V3 TF-IDF. V7 is opt-in and must not be presented as production-ready. V8 is a separate experimental pre-execution action-authorization track (`docs/TRUSTLOCK_V8_RESEARCH.md`).
- The merged unit/regression suite passed **112 tests** on `work/trustlock-safe-merge` (including V7, V8, security-boundary, and benchmark-loader suites). Default V5/V3 end-to-end validation passed NORMAL, BENIGN_DRIFT and SUSPICIOUS_EXPLOITATION, including revocation before the mocked sensitive operation.
- V5 and V7 checkpoint hashes match `config/model_hashes.json`. V7 dataset provenance/fingerprint and the existing A0-A7 results remain recorded in the V7 evaluation artifacts; this does not independently prove which training bytes produced the checkpoint.
- Recorded AgentDojo data yielded 120 benign and 500 attack traces with 27 extracted task descriptions. V5 GIN recall was 13.4%; V7 GIN recall was 0%. InjecAgent's 2,108 attack-only records yielded V5 recall 53.08% and V7 recall 0%. These are cross-domain generalization findings; attack-only precision, F1, accuracy and FPR are not estimable.
- A local performance run measured 55.85 RiskEngine evaluations/sec, 88.94 simulated workflows/sec and blocked 60/60 mocked unauthorized attempts. Results are machine-specific, not production guarantees.
- The prototype does not cryptographically sign telemetry, provide distributed locks, or execute real tools. AgentDojo evaluation uses recorded traces, not live agents.
- **Unmet research gate:** V7's capability-counter-only probe remains 79.78% accurate on its synthetic test split, indicating a shortcut risk; V7 remains experimental.
- **Not verified:** no clean clone was created, no GitHub CI workflow was executed on this merged branch, and AgentDojo requires its pinned submodule checkout. Local benchmark outputs are ignored artifacts and are not proof of fresh-clone benchmark reproducibility.

## 7. Historical CI evidence audit — 2026-12-27 (superseded remote context)

The isolated GitHub Actions run on remote commit `87138fa91ad90560dc155cf23c5baa67240a882a` completed successfully before the local security hardening and V8 research updates:

- Python compilation, unit/regression tests, V7 360-session CI smoke generation/training/ablation (93.33% accuracy on 90 synthetic sessions before the capability-counter gate), static extraction of 27 AgentDojo injection-task descriptions, and initial InjecAgent evaluation setup.
- Those earlier 360-session CI numbers are **historical synthetic diagnostics only** and are superseded by the local 1,800-session V7 audit (`86.89%` test accuracy, `79.78%` capability-counter probe) and the fixed-model attack-only InjecAgent / recorded AgentDojo evaluations documented in `README.md`.

## 8. Local revalidation addendum — 2026-12-29

- The previous local `.venv` combination (`torch==2.16.0+cpu`, `torch-geometric==2.8.1`) failed on `import torch_geometric` because `torch.jit.script` was absent. The CI-matched `torch==2.6.0+cpu`, `torch-geometric==2.6.1`, and required `sympy==1.13.1` combination passed imports, all **115** project tests, `compileall`, `pip check`, dashboard import, and the default V5/V3 end-to-end scenarios. These exact runtime versions are now pinned in `requirements.txt`; the local environment used the PyTorch CPU wheel index.
- A logger concurrency review found clock values were stamped before acquiring the storage lock. `TelemetryLogger` now assigns them under the lock and ensures strictly increasing monotonic values in append order; `test_logger_assigns_monotonic_timestamps_in_storage_order` covers clock regression.
- Read-only dataset checks recorded processed graph SHA-256 values for V5 (`1ff7a643…`, 3,000 sessions), V6 (`ae9a5087…`, 3,000 sessions), V7 (`e491363f…`, 1,800 sessions), and V8 (`8cee9c5a…`, 1,260 counterfactual rows). V5/V6 raw-to-graph reconstruction passed 3,000/3,000 each; all saved features, edges, node mappings, and 44,341 / 37,902 raw-to-CSV event rows matched. Raw event payloads and metadata had no label/split/family fields. Duplicate graph representations stayed within the same split and label (542 V5 / 501 V6 duplicate groups), with no cross-split or cross-label fingerprints. V7 audit reconstructed all 1,800 raw sessions, found no cross-partition duplicate groups, and measured the capability-counter-only shortcut at 79.78%; V8 family splits were disjoint. No historical dataset or model was regenerated.
- V5's 100% text-only A2 held-out accuracy is explicitly treated as synthetic lexical shortcut evidence, not generalization. V7 remains close to the project’s 0.80 shortcut alert threshold; its controlled synthetic GIN result is not promoted as a real-world claim.
- V5/V7 A0–A7 and V8 held-out synthetic evaluation were rerun into new timestamped/ignored result locations. V8 reproduced 94.17% on its synthetic grant-oracle test split, while its InjecAgent and AgentDojo adapters abstained on all candidates due to missing authorization snapshots; no external authorization metrics are estimable. No improvement over deterministic authorization is demonstrated.
- New external evaluations reproduced the documented V3/V5/V7 results on 2,108 original InjecAgent attack records and 620 eligible recorded AgentDojo traces. The separate 2026-12-29 performance run measured 21.01 ms mean RiskEngine evaluation, 17.89 ms mean simulated workflow latency, and 60/60 blocked unauthorized mocked attempts. These are local CPU measurements, not production guarantees.
