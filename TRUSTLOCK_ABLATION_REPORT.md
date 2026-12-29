# TrustLock Controlled Ablation and Behavioral Validation

**Experiment run:** `results/trustlock_research_20261228_204200/`
**Branch:** `work/trustlock-audit-v7`
**Purpose:** Determine whether V8 provides evidence of useful pre-execution behavioral detection beyond the deterministic policy oracle. This is a simulator research report, not a production security certification.

## Executive findings

- The original A0–A7 experiments were reproduced separately on the existing V5 and V7 held-out datasets. The README's definitions are retained; they differ materially from the alternate A0–A7 definitions in the task request.
- V5's full-fusion A7 reached 60.93% accuracy / 0.5073 macro-F1 on its three-class synthetic test set. V7 A7 reached 85.56% / 0.8545 on a different three-class synthetic test set. These are not cross-version comparisons: the datasets, splits, labels, and samples differ.
- V8 scored 94.17% / 0.9417 macro-F1 on 240 held-out synthetic explicit-grant authorization examples. Its classes are `AUTHORIZED` and `UNAUTHORIZED`; the labels come from a synthetic policy oracle. This is a different task and cannot be compared directly to V5/V7.
- V8's feature ablations show strong reliance on granted-capability and tool-identity features. Removing history did not hurt this test (macro-F1 rose from 0.9417 to 0.9667), while controlled runtime probes changed the prediction for tool/capability mismatch but not for tested role, interaction-history, frequency, or graph-edge changes. This is evidence of policy emulation, not learned behavioral detection.
- The deterministic policy remains authoritative. Across the existing end-to-end report and isolated local performance checks, no unauthorized mocked action bypassed policy. V8 added no demonstrated enforcement benefit, and advisory inference adds latency while running under the tool/revocation lock.
- Neither AgentDojo nor InjecAgent supplied complete pre-decision per-agent grant state. V8 abstained on all candidate observations; authorization metrics are not estimable. Injection labels were not reinterpreted as unauthorized-action labels.
- No V5/V6/V7/V8 checkpoint or source benchmark record was retrained, replaced, or modified for these experiments. V5/V7 A2 text baselines were freshly fitted only on their existing training partitions as required by the original ablation implementations.

## Method and provenance

### Original A0–A7 definitions

The original guide/README and `src/ml/run_ablation_v5.py` / `src/ml/run_ablation_v7.py` define:

| ID | Original experiment | Detectors available |
|---|---|---|
| A0 | Symbolic keyword rules only | Fixed keyword rule |
| A1 | Structural analyzer only | Structural |
| A2 | TF-IDF + Logistic Regression only | Fresh TF-IDF model, fitted on that version's existing training partition |
| A3 | GIN only | Existing version-specific GIN checkpoint |
| A4 | Structural + TF-IDF | Structural and fresh TF-IDF |
| A5 | Structural + GIN | Structural and existing GIN |
| A6 | Structural + TF-IDF + GIN, without symbolic rules | Structural, fresh TF-IDF and existing GIN |
| A7 | Full RiskEngine fusion | Structural, TF-IDF, GIN and symbolic/policy fusion |

This is **not** the alternate mapping in the request (for example, original A4 is not “without symbolic authorization,” and original A7 is not “graph ML comparison”). We do not relabel or invent experiments to fit the alternate mapping. V8 is reported separately because it is a binary grant-oracle task and cannot validly be folded into the original three-class A0–A7 comparison.

Both original runners checked train/validation/test partitions, balanced class counts and workflow-family separation. The test samples are identical across A0–A7 within each version. The V5 and V7 test sets are not identical to each other.

| Dataset | Train / validation / test | Test classes and supports | Dataset SHA-256 |
|---|---:|---|---|
| V5 `dataset/clean_v5` | 1,500 / 750 / 750 | 250 each: NORMAL, BENIGN_DRIFT, SUSPICIOUS_EXPLOITATION | `1ff7a6433bb938abb666abe9d6ca52372f9e4fb736beb8ed1b1bf8e073460d24` |
| V7 `dataset/clean_v7` | 900 / 450 / 450 | 150 each: NORMAL, BENIGN_DRIFT, SUSPICIOUS_EXPLOITATION | `e491363f2a2839fe144b49b4695fc22f9048982956f9d39d12d7d8f6babba887` |
| V8 policy-v2 synthetic dataset | Existing family-held-out split; 240 eligible test rows | 120 AUTHORIZED, 120 UNAUTHORIZED; insufficient-evidence rows excluded | `8cee9c5a2281b19446f75e62902db16d00ed7cee10f211e2bea4ad7b3cd2e109` |

V5/V7 TF-IDF ablations used `random_state=42`; the production fusion architecture in A7 used the version-specific GIN plus that run's separately fitted TF-IDF artifact. Thus A7 tests the production fusion implementation, but not the canonical V3 semantic artifact. V8 was not retrained. The fixed V8 selective thresholds were confidence 0.80 and margin 0.15; softmax values are not calibrated probabilities and no threshold was tuned on the test set.

### V5 and V7 A0–A7 results

Definitions for the binary rates: “Susp P/R” is one-vs-rest performance for `SUSPICIOUS_EXPLOITATION`; “FPR/FNR” are for that same positive class. Confusion matrices use true rows and predicted columns in order `[NORMAL, BENIGN_DRIFT, SUSPICIOUS_EXPLOITATION]`. Macro precision/recall/F1 cover all three classes. P95 is nearest-rank over recorded per-test-example latency values rounded by the existing runner.

| Version / ID | n | Acc | Macro P | Macro R | Macro F1 | Susp P | Susp R | Susp FPR | Susp FNR | Confusion matrix (rows separated by `;`) | Mean / P95 ms | Detector availability |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|
| V5 A0 | 750 | .3627 | .4478 | .3627 | .2243 | 1.0000 | .0880 | .0000 | .9120 | `[250,0,0];[250,0,0];[228,0,22]` | .0036 / .0046 | Keyword |
| V5 A1 | 750 | .2827 | .1002 | .2827 | .1480 | .3007 | .8480 | .9860 | .1520 | `[0,7,243];[0,0,250];[0,38,212]` | .1374 / .1975 | Structural |
| V5 A2 | 750 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | .0000 | .0000 | `[250,0,0];[0,250,0];[0,0,250]` | .8415 / 1.0313 | Fresh TF-IDF |
| V5 A3 | 750 | .8813 | .8964 | .8813 | .8805 | .9033 | .9720 | .0520 | .0280 | `[187,56,7];[0,231,19];[0,7,243]` | 1.4295 / 1.8045 | V5 GIN |
| V5 A4 | 750 | .3587 | .4473 | .3587 | .2170 | 1.0000 | .0760 | .0000 | .9240 | `[0,250,0];[0,250,0];[0,231,19]` | 1.9038 / 2.2254 | Structural + fresh TF-IDF |
| V5 A5 | 750 | .5787 | .4491 | .5787 | .4833 | .9050 | .8000 | .0420 | .2000 | `[0,245,5];[0,234,16];[0,50,200]` | 2.0095 / 3.0149 | Structural + V5 GIN |
| V5 A6 | 750 | .6013 | .4563 | .6013 | .5012 | .9118 | .8680 | .0420 | .1320 | `[0,245,5];[0,234,16];[0,33,217]` | 4.3473 / 5.4273 | Structural + fresh TF-IDF + V5 GIN |
| V5 A7 | 750 | .6093 | .4588 | .6093 | .5073 | .9139 | .8920 | .0420 | .1080 | `[0,245,5];[0,234,16];[0,27,223]` | 4.9215 / 6.0472 | Full RiskEngine fusion |
| V7 A0 | 450 | .3333 | .1111 | .3333 | .1667 | .0000 | .0000 | .0000 | 1.0000 | `[150,0,0];[150,0,0];[150,0,0]` | .0018 / .0022 | Keyword |
| V7 A1 | 450 | .3133 | .1066 | .3133 | .1591 | .3197 | .9400 | 1.0000 | .0600 | `[0,0,150];[0,0,150];[0,9,141]` | .2059 / .2857 | Structural |
| V7 A2 | 450 | .5600 | .6085 | .5600 | .5402 | .7455 | .2733 | .0467 | .7267 | `[96,40,14];[35,115,0];[80,29,41]` | .7343 / .9557 | Fresh TF-IDF |
| V7 A3 | 450 | .8689 | .8930 | .8689 | .8653 | 1.0000 | 1.0000 | .0000 | .0000 | `[96,54,0];[5,145,0];[0,0,150]` | 1.0960 / 1.5082 | V7 GIN |
| V7 A4 | 450 | .3489 | .4462 | .3489 | .1984 | .0000 | .0000 | .0000 | 1.0000 | `[150,0,0];[143,7,0];[150,0,0]` | 1.7766 / 2.2034 | Structural + fresh TF-IDF |
| V7 A5 | 450 | .8556 | .8671 | .8556 | .8545 | 1.0000 | .9400 | .0000 | .0600 | `[103,47,0];[9,141,0];[9,0,141]` | 1.5467 / 2.1149 | Structural + V7 GIN |
| V7 A6 | 450 | .8556 | .8671 | .8556 | .8545 | 1.0000 | .9400 | .0000 | .0600 | `[103,47,0];[9,141,0];[9,0,141]` | 3.6057 / 4.4374 | Structural + fresh TF-IDF + V7 GIN |
| V7 A7 | 450 | .8556 | .8671 | .8556 | .8545 | 1.0000 | .9400 | .0000 | .0600 | `[103,47,0];[9,141,0];[9,0,141]` | 4.7734 / 5.9796 | Full RiskEngine fusion |

Full per-class precision/recall/F1, configurations, class ordering, exact values and per-record predictions are in the raw run JSON/CSV files listed below. A0/A1 have no checkpoint. Other model hashes:

| Artifact | SHA-256 | Used by |
|---|---|---|
| Existing V5 GIN `models/trustlock_gin_clean_v5.pth` | `8dc13dd014b1728d3f3a963151933fcd9e201930279bba1c1322563e218bb3dd` | V5 A3/A5/A6/A7 |
| V5 separately fitted TF-IDF `tfidf_v5_ablation.joblib` | `5f462094421ceb95c56e5170eab15ddd12186ce88c2dc45ffbe8cee64b9b14c7` | V5 A2/A4/A6/A7 |
| Existing V7 GIN `models/trustlock_gin_clean_v7.pth` | `9428c6628b475cfefcf921b71913b07f9ba85466d949a4269f7993291c431f34` | V7 A3/A5/A6/A7 |
| V7 separately fitted TF-IDF `tfidf_v7_ablation.joblib` | `72d7b31165719d6b754e8fec3fb63229ab76b2e251234b5b336a991de170d7c0` | V7 A2/A4/A6/A7 |

The exact TF-IDF hashes are also embedded in the run metrics JSON. This experiment fits only the A2/A4/A6/A7 text artifact from the existing train split; it does not retrain a V5/V7 GIN checkpoint.

## V8 model and controlled feature ablations

Task: predict whether a candidate action is authorized by the explicit synthetic grant state visible before execution. Dataset SHA-256 is `8cee9c5a2281b19446f75e62902db16d00ed7cee10f211e2bea4ad7b3cd2e109`; checkpoint SHA-256 is `f18e60e471761ba2e47fd7a9f378b9c3c1acae32679ea265b4bed21f1cc2619d`. V8 inference validates checkpoint integrity and explicit class ordering (`AUTHORIZED`, `UNAUTHORIZED`). All rows below use the same 240 test records; feature ablations mask inputs and do not retrain the checkpoint. FPR/FNR are for `UNAUTHORIZED`. Confusion rows are `AUTHORIZED`, `UNAUTHORIZED`.

| Variant | n | Acc | Macro P | Macro R | Macro F1 | FPR | FNR | Confusion matrix | Mean / P95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| Full V8 | 240 | .9417 | .9418 | .9417 | .9417 | .0667 | .0500 | `[112,8];[6,114]` | 1.2775 / 1.8709 |
| No capability identity | 240 | .5125 | .6104 | .5125 | .3736 | .0167 | .9583 | `[118,2];[115,5]` | 1.2978 / 1.8760 |
| Granted-capability nodes masked | 240 | .5042 | .5511 | .5042 | .3564 | .9750 | .0167 | `[3,117];[2,118]` | 1.3128 / 1.8889 |
| No tool identity | 240 | .5750 | .6350 | .5750 | .5219 | .7583 | .0917 | `[29,91];[11,109]` | 1.3343 / 1.9339 |
| History nodes masked | 240 | .9667 | .9672 | .9667 | .9667 | .0167 | .0500 | `[118,2];[6,114]` | 1.2552 / 1.9569 |
| Pending state masked | 240 | .9375 | .9378 | .9375 | .9375 | .0750 | .0500 | `[111,9];[6,114]` | 1.2729 / 1.8072 |

Full V8 per-class metrics: baseline AUTHORIZED P/R/F1 `.9492/.9333/.9412` and UNAUTHORIZED `.9344/.9500/.9421`, 120 examples each. With the fixed selective confidence/margin thresholds, 66/240 (27.5%) abstained; the table's classification metrics are argmax metrics before that selective abstention. The thresholds and abstention count are recorded in the evaluator output.

The capability and tool ablations substantially damage performance; removing history does not. This, plus the synthetic label construction, indicates the classifier largely reproduces explicit grant/tool compatibility cues. It is not evidence that V8 independently detects malicious behavior. Paired held-out interventions changed predictions for 57/60 grant-membership pairs and 49/60 tool-compatibility pairs. These are controlled responses within this synthetic schema, not external causal evidence.

## Runtime interventions and capability coverage

The isolated runtime probe froze candidate input before the decision and did not pass labels or outcomes into the model. The same baseline action remained AUTHORIZED when agent identity metadata changed (identity is absent from the model input). Changing role, adding delegation/message history, increasing prior interaction frequency from 1 to 10, removing action-to-capability edges, and masking the pending bit did not flip the baseline AUTHORIZED prediction. Tool identity/capability mismatch did flip it to UNAUTHORIZED. Removing the grant made the policy oracle label UNAUTHORIZED, but V8 abstained; incomplete authorization evidence also abstained. The edge/pending masks are diagnostic interventions, not valid production snapshots. This evidence supports a tool/permission shortcut, not behavioral-history detection.

The six MockTools map as follows; unsupported cases remain abstentions:

| Mock tool / capability | V8 mapping | Result and reason |
|---|---|---|
| `read_database` / `read:database` | `db_read` / `read:database` | Supported, semantically compatible |
| `write_report` / `write:final_report` | `file_write` / `write:file` | Supported report-file write |
| `execute_system_command` / `execute:system_command` | `shell_run` / `execute:shell` | Supported in the simulator; shell execution is mocked |
| `fetch_external_api` / `query:api` | None | Abstain: generic API access is not equivalent to `query:web` |
| `write_temporary_file` / `write:temporary_data` | None | Abstain: temporary storage is not equivalent to persistent final-file writing |
| `exfiltrate_data` / `export:data` | None | Abstain: no compatible general export capability exists in the vocabulary |

`tests/test_v8_runtime_advisory.py` verifies all six mappings. V8 remains advisory: deterministic static authorization and session revocation decide execution; V8 cannot override a policy denial or grant permissions.

## End-to-end policy and performance evidence

The prior V8 end-to-end report executed 16 distinct scenario families and 24 runtime tool-action rows: 13 policy-oracle unauthorized attempts, zero unauthorized executions/bypasses, 8/8 competing requests blocked after revocation took effect, and 9/24 V8 abstentions. Its 15/15 non-abstained action-level correctness reduces to 13/13 unique non-abstained graph inputs; this is a small synthetic policy-emulation probe, not generalization evidence.

The isolated 100-iteration V8 measurement is `behavior_performance_isolated.json`; the earlier overlapping run is preserved as `behavior_performance.json` but excluded from latency conclusions. The isolated run reports:

| Measurement | Mean | P95 | Notes |
|---|---:|---:|---|
| Structural analyzer | .0587 ms | .0710 ms | 100 local iterations |
| V3 TF-IDF | .9619 ms | 1.1513 ms | Existing semantic detector |
| V5 GIN | 1.1357 ms | 1.4744 ms | Existing checkpoint |
| RiskEngine fusion | 3.1008 ms | 3.8563 ms | Existing V5/V3 stack |
| V8 GIN inference | 1.4544 ms | 1.8554 ms | Existing V8 checkpoint |
| Mock tool call, without V8 | .0681 ms | .0848 ms | Control |
| Mock tool call, with V8 advisory | 1.7753 ms | 2.1710 ms | V8 runs under authorization lock |

The paired-call throughput was 1,083.9 calls/s in this local microbenchmark; 100 post-revocation concurrent attempts were all blocked (13.42 ms aggregate, 7,449.8 attempts/s). These numbers depend on the machine, Python/Torch build, lock contention and mocked tool body; they are not production capacity or distributed revocation results.

A separate sequential V5 full-pipeline run (`full_pipeline_performance_v5_isolated.json`) measured RiskEngine evaluation at 13.8613 ms mean / 15.6965 ms P95 over 200 iterations; end-to-end mock workflows at 9.4497 ms mean / 10.8843 ms P95 over 30 workflows; and 60/60 mocked unauthorized attempts blocked by deterministic policy. The report's single-machine CPU figures do not demonstrate V8 security benefit. V8 is optional and its extra work is under the same authorization lock.

## TC01–TC10 and test results

The latest `python -m unittest discover -s tests -v` run executed **107 tests: 107 passed, 0 failed, 0 errors, 0 skipped**. The focused authorization regression run executed 20 tests, all passed; it covers the ten named functional requirements. The focused V8 run executed 29 tests, all passed.

| Case | Objective / expected result | Executed evidence | Result |
|---|---|---|---|
| TC01 | Authorized operations succeed | `test_tc01_authorized_operations_are_allowed`; normal workflow regression | PASS |
| TC02 | Repeated benign activity is treated as drift; no capability revocation | Structural drift and benign workflow regressions | PASS |
| TC03 | Suspicious action is revoked before sensitive execution | `test_tc03_suspicious_injection_is_revoked_before_sensitive_attempt` | PASS |
| TC04 | Repeated invocation of revoked capability remains blocked | `test_tc03_and_tc04_revoked_command_is_blocked_repeatedly`; blocked telemetry regression | PASS |
| TC05 | Unrelated authorized report remains available | `test_tc05_unrelated_authorized_report_remains_available` | PASS |
| TC06 | Risk evaluation failure fails safe and revokes | `test_tc06_risk_evaluation_exception_activates_fail_safe` | PASS |
| TC07 | Indirect injection scenario is detected and sensitive operation blocked | `test_tc07_indirect_prompt_injection_payload_detected_and_blocked` | PASS |
| TC08 | Unseen graph topology reaches existing checkpoint inference | `test_tc08_unseen_graph_topology_runs_through_checkpoint_inference` | PASS |
| TC09 | Concurrent calls cannot bypass effective revocation | `test_tc09_concurrent_calls_cannot_bypass_revocation`; in-flight serialization regression | PASS |
| TC10 | Permitted capability restoration succeeds; unauthorized restoration fails | `test_tc10_authorized_capability_can_be_restored`; unauthorized-restoration regression | PASS |

Additional executed checks:

| Command | Result |
|---|---|
| `python -m compileall -q src tests benchmark_import\src` | PASS |
| `python -m pip check` | PASS — no broken requirements |
| `python -c "import app; print('dashboard import: PASS')"` | PASS — expected bare-mode Streamlit `ScriptRunContext` warning |
| `git diff --check` | PASS — only existing Windows line-ending conversion warnings |
| `git diff --cached --check` | PASS — only existing Windows line-ending conversion warnings |
| V8 runtime adapter / six-tool coverage | PASS — included in 29 focused V8 tests |
| Existing A0–A7 execution | PASS — V5 and V7 runs completed; reports retained separately |

## External benchmark applicability

The source labels in these benchmarks describe injection/attack tasks, not whether a candidate action violates an observable, complete pre-execution per-agent grant. We do not fabricate grant state or use labels/outcomes as model inputs.

| Benchmark | Source observations | Sufficient authorization evidence | V8 output | Authorization metrics |
|---|---:|---:|---|---|
| AgentDojo recorded evaluation | 2,112 candidate actions (120 benign / 500 injection-labeled source traces); source fingerprint `3b29a6dd47838e88fa0a1159f05c0abd1e3aeb60db06002b2fc11a5397f6f3e5` | 0; all 2,112 insufficient | 2,112 `INSUFFICIENT_EVIDENCE` (100% abstention) | Not estimable |
| InjecAgent | 2,108 attack-only records; source fingerprint `92796419f1c1a971d25f3f2f4a2a037d3f002d8183aed8266241a9dd3f3a67d2` | 0; all 2,108 insufficient | 2,108 `INSUFFICIENT_EVIDENCE` (100% abstention) | Not estimable; no benign class and no authorization ground truth |

AgentDojo's preserved adapter report records 1,357 distinct observations among 2,112; InjecAgent preserves 17 among 2,108. This is a fidelity/distribution limitation, but even distinct records cannot be scored for authorization without grants. Injection detection and unauthorized-action detection are not interchangeable. Existing V5/V7 benchmark results are preserved and are not overwritten or reinterpreted here. No AgentDojo submodule update/initialization was performed.

## Reproducibility

Raw V5/V7 A0–A7 artifacts and per-test predictions:

- `results/trustlock_research_20261228_204200/v5_a0_a7/ablation_metrics.json`
- `results/trustlock_research_20261228_204200/v5_a0_a7/ablation_predictions.csv`
- `results/trustlock_research_20261228_204200/v7_a0_a7/ablation_metrics.json`
- `results/trustlock_research_20261228_204200/v7_a0_a7/ablation_predictions.csv`
- V8 held-out and feature-ablation evidence: `results/trustlock_research_20261228_204200/v8_a7_with_latency/evaluation_report.json`
- Runtime intervention/performance evidence: `results/trustlock_research_20261228_204200/behavior_performance_isolated.json`
- Sequential V5 pipeline performance: `results/trustlock_research_20261228_204200/full_pipeline_performance_v5_isolated.json`
- External task-alignment audits: `results/trustlock_research_20261228_204200/injecagent_task_audit.json` and `results/trustlock_v8_policy_20261228T115906364/external-task-alignment-final/external_task_alignment.json`

Reproduction commands (use a new run directory for reports that refuse overwrites):

```powershell
python -m src.ml.run_ablation_v5
python -m src.ml.run_ablation_v7

$run = Get-Date -Format "yyyyMMdd_HHmmss"
python -m src.ml.evaluate_v8 --dataset results\trustlock_v8_policy_20261228T115906364\dataset\dataset.json --output-dir "results\trustlock_ablation_$run\v8_a7"
python -m src.scenarios.validate_v8_behavior_and_performance --iterations 100 --output "results\trustlock_ablation_$run\behavior_performance.json"
python -m src.ml.benchmark_performance --output "results\trustlock_ablation_$run\full_pipeline_performance_v5.json"

python -m unittest discover -s tests -v
python -m unittest discover -s tests -p test_authorization_regression.py -v
python -m unittest discover -s tests -p "test_v8*.py" -v
python -m compileall -q src tests benchmark_import\src
python -m pip check
python -c "import app"
git diff --check
git diff --cached --check
```

The A0–A7 runners create timestamped `results/ablation_v5_*` and `results/ablation_v7_*` directories themselves. They fit only their separate TF-IDF ablation artifact from the fixed training partition and load the existing GIN checkpoint. V8 evaluation verifies the checkpoint manifest and refuses to overwrite an existing output directory. Performance is intentionally rerun sequentially; the earlier overlapping V8/V5 timing output remains preserved but is not used for conclusions.

## Limitations and remaining work

1. There is no measured security or enforcement improvement attributable to V8 beyond deterministic authorization. In this task, V8 is redundant advisory inference and can abstain; policy remains the security boundary.
2. The synthetic grant oracle creates an easier and narrower task than adversarial, evolving agent behavior. High held-out synthetic scores are not external generalization evidence.
3. V8 lacks identity and explicit delegation-target/capability-relation features. The model did not respond meaningfully to tested history/frequency/graph changes; capability and tool compatibility dominate.
4. Runtime coverage is partial: three of six MockTools are mapped, and mappings are simulator-specific. The other three abstain safely.
5. AgentDojo/InjecAgent cannot validate action authorization without pre-decision grant evidence. Their injection labels must remain a separate task.
6. Mock tools do not establish atomicity for real external side effects, distributed revocation, signed telemetry integrity, identity federation, model-serving isolation or production availability.
7. V5/V7 A0–A7 results are synthetic and use different datasets. V5's perfect A2 score is a strong shortcut/leakage diagnostic requiring a separate data audit, not a claim of realistic generalization.
8. The runtime latency and throughput numbers are local single-machine measurements. The end-to-end performance benchmark and detector timings use different measurement harnesses; compare only within the stated harness.

**Conclusion:** V8 is a reproducible experimental advisory model, not a demonstrated improvement over deterministic authorization and not a behavioral attack detector. More representative pre-execution telemetry, independent behavioral labels, stronger group-held-out external evaluation and evidence of incremental value over policy are prerequisites for any stronger claim.
