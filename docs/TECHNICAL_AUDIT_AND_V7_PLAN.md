# TrustLock Technical Audit and V7 Plan

**Branch:** `work/trustlock-audit-v7`  
**Baseline commit:** `e94685b716735eb8c258d6e90071a570974844b8`  
**Scope:** Audit the pushed repository and define a separately versioned V7 experiment.  
**Preservation rule:** Do not modify, regenerate, rename, or overwrite `dataset/clean_v5`, `dataset/clean_v6`, their generators, V5/V6 model checkpoints, or their evaluation outputs.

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

## 6. Current status

- [x] Latest local work pushed to GitHub and verified on `main`.
- [x] Isolated working branch created from the pushed baseline.
- [x] Runtime/documentation mismatch identified.
- [x] V5 lexical-feature and V6 generator shortcut risks identified from source.
- [x] Pre-decision boundary identified in the scenario runner.
- [x] V7 generator, behaviour-only feature schema, GIN model, trainer and strict inference loader authored as isolated files.
- [x] V7 raw-to-graph reconstruction and text-only / pooled-feature baseline audit script authored.
- [x] Unit tests authored for lexical-feature exclusion, pending capability intent, pre-decision filtering and shared detector snapshot.
- [x] A0-A7 V7 ablation runner authored for the same family-separated partitions, including class metrics, suspicious FPR/FNR and latency.
- [x] One-command PowerShell validation runner authored to execute tests, V7 generation/audit/training/ablation/smoke test and established Scenario A/B/C checks without overwriting existing V5/V6/V7 artifacts.
- [x] Fusion-policy conflict tests and mock authorization/revocation/concurrency/recovery regression tests authored.
- [x] End-to-end simulator orchestration tests authored for TC01 normal workflow, TC02 benign-drift realignment and TC03 suspicious injection with pre-execution revocation.
- [x] TC08 extended from a model-forward shape check to strict-schema checkpoint loading and inference on an unseen telemetry graph.
- [x] InjecAgent loader and evaluation entry points converted to read-only original-record handling; synthetic benign generation and benchmark retraining removed from accepted entry points.
- [x] InjecAgent regression tests authored for the four source cohorts, 2,108-record count, source-label preservation and pre-decision-only telemetry.
- [x] Scenario runner changed so structural, semantic and graph detectors use the same frozen pre-decision snapshot during both initial and final reporting.
- [x] Risk engine supports opt-in V7 inference; V5 remains the default.
- [x] README updated with current runtime status and V7 commands.
- [ ] V7 generator, tests, reconstruction audit and training executed locally (GitHub source editing cannot execute the user's Python environment).
- [ ] Review V7 duplicate counts and baseline metrics; revise generator if needed.
- [ ] Execute the new fusion-policy and enforcement tests locally; they are authored but not yet run.
- [ ] Run the TC01–TC03 end-to-end simulator tests and TC04–TC10 component/model regression tests locally; the newly authored tests have not yet been executed in the user's Windows environment.
- [ ] Run strict default-runtime Scenario A/B/C validation with the actual V5/V3 artifacts. The validation script now asserts expected classifications, selective revocation and safe-operation continuation; it fails if either detector is unavailable.
- [ ] Only after those checks: decide whether V7 is suitable to merge or use in the demo.

## 7. CI evidence audit — 2026-12-27

The isolated GitHub Actions run on commit `87138fa91ad90560dc155cf23c5baa67240a882a` completed successfully. The push and pull-request validation runs both reported success. The push run executed the following steps successfully:

- Python compilation and unit/regression tests.
- End-to-end Scenario A, B and C on the default V5 runtime.
- V7 dataset generation, raw telemetry reconstruction and shortcut audit.
- Temporary V7 checkpoint training and RiskEngine inference smoke test.
- V7 A0-A7 ablation.
- Static extraction of pinned AgentDojo injection-task descriptions.
- InjecAgent semantic evaluation and saved V3 runtime-model evaluation.
- Evidence artifact upload.

### 7.1 V7 synthetic evaluation

The CI artifact records 360 synthetic sessions, balanced across three classes in train (60/class), validation (30/class) and test (30/class). Workflow families are disjoint across the three partitions. All 360 raw sessions were reconstructed exactly; the audit reports 22 duplicate fingerprint groups and zero cross-partition duplicate groups.

The V7 GIN test partition contains 90 synthetic sessions and reports 93.33% accuracy and 0.9333 macro-F1. Suspicious-class precision and recall are both 1.00 on this partition. These numbers are **synthetic held-out workflow-family results only**. The suspicious generator includes a pending, ungranted high-risk capability request before the decision point; this is a strong class-specific cue and remains a shortcut-learning risk. The metrics must not be presented as real-world security accuracy.

The pooled graph-feature baseline reports 86.67% accuracy and 0.8653 macro-F1; the text-only baseline reports 63.33% accuracy and 0.6403 macro-F1. These are diagnostic baselines on the same synthetic data, not independent external validation.

### 7.2 External-source integration status

The static AgentDojo adapter exported 27 injection-task descriptions from four pinned v1 suites: banking (9), travel (7), workspace (6) and slack (5). The exported rows are attack-task descriptions only. No AgentDojo task environment, agent, tool, LLM or API was executed; there are no attack-success labels or benign counterpart records. Therefore this is source metadata ingestion, not an AgentDojo detector benchmark.

### 7.3 External evaluation protocol correction

The earlier exploratory InjecAgent scripts paired attack cases with project-authored benign fillers and, in one case, fitted a new classifier on benchmark data. Those outputs do not satisfy the guide's external-evaluation protocol and are superseded; do not use them as accepted benchmark results.

The loader and entry points have been changed to preserve the four original attack cohorts (DH-Base, DH-Enhanced, DS-Base and DS-Enhanced; 2,108 records), avoid synthetic benign examples, avoid benchmark fitting/tuning, and exclude the post-injection tool action from pre-decision telemetry. The fixed V3 semantic artifact is evaluated on the original Tool Response field. The fixed V5 GIN is evaluated on the corresponding three-event pre-decision snapshot only when its checkpoint is available.

These four supplied cohorts contain attack records only. Attack recall and false-negative rate are estimable; accuracy, precision, F1 and false-positive rate require original benign/negative records and must be reported as not estimable rather than fabricated. The new evaluator records the source-file and model hashes. **This corrected evaluator has been authored but has not yet been executed locally or in CI.**

### 7.4 Acceptance status after CI

- [x] Earlier CI compilation and unit/regression tests passed. The earlier Scenario A/B/C commands had no result assertions and are not accepted as end-to-end model validation.
- [ ] Latest CI run must confirm the new tests and strict runtime validation step; if the V5/V3 artifacts are absent, CI explicitly skips model-backed scenarios and reports no runtime validation.
- [x] Earlier CI ran V7 synthetic generation, reconstruction, training, inference smoke test and A0-A7 ablation before the new shortcut gate was added.
- [ ] Current V7 trainer is gated by a digest-matched capability-counter shortcut audit; the latest CI result must show whether the dataset passes.
- [x] Static AgentDojo source extraction ran and its output was included in the evidence artifact.
- [ ] Remove or neutralize the V7 pending-high-risk-request class shortcut, then regenerate a new isolated V7 experiment and re-evaluate. A capability-counter-only held-out probe is now included in the audit, and the trainer refuses to train when its accuracy is at least 0.80.
- [ ] Execute the corrected fixed-model InjecAgent attack-only evaluator and review the four cohort recall/FNR results. Obtain original benign/negative benchmark records before claiming accuracy, precision, F1 or FPR.
- [ ] Obtain the saved V5 checkpoint in CI through a safe, reproducible path before reporting V5 benchmark metrics.
- [ ] Run a genuine AgentDojo evaluation with a documented safe/offline pipeline, or continue to describe the current integration as static metadata extraction.
- [ ] Complete full TC01–TC10 end-to-end validation and local Windows-environment checks.
- [ ] Review the open draft PR before any merge decision.

The V7 experiment is technically reproducible in CI, but its synthetic shortcut and weak external semantic recall prevent a claim of validated real-world detection performance.
