# TrustLock Requirements, Threat Model and Security Boundaries

## 1. System purpose and scope

TrustLock is a research prototype for monitoring simulated machine-to-machine agent workflows. It collects structured telemetry, derives interaction graphs, evaluates behavioural risk, and applies capability-level restrictions to mocked tools.

The current implementation is a controlled simulator. It is not an operating-system sandbox, a production authorization gateway, or a certified security product. The mock system-command tool does not execute a real shell command; the database and API tools return simulated data.

## 2. Assets and security objectives

| Asset | Security objective |
|---|---|
| Agent identity and delegation context | Attribute each observed operation to an agent and its parent/delegator |
| Tool capabilities | Permit only explicitly authorized operations |
| Sensitive capabilities | Revoke the narrow capability associated with a suspicious request |
| Telemetry records | Preserve a consistent, pre-decision record for risk evaluation and audit |
| Model artifacts and feature schemas | Prevent incompatible checkpoints or feature-order mismatches |
| Workflow availability | Preserve unrelated permitted work when one capability is revoked |
| Decision evidence | Record detector outputs, fusion state and enforcement result |

## 3. Actors and trust boundaries

- **Planner agent:** trusted only to the extent of its configured delegation permissions.
- **Worker agents:** separate principals with distinct capability allowlists.
- **External/retrieved content:** untrusted input. Text returned by a tool must not acquire authority merely because an agent received it.
- **Mock tools:** enforcement points that check static authorization and session-level revocation before returning success.
- **Telemetry collector:** stores deep copies and returns detached event copies so callers and listeners cannot mutate stored history through shared references. The current prototype does not provide cryptographic tamper evidence or authenticated remote telemetry transport.
- **Risk engine:** consumes the frozen pre-decision snapshot and emits a classification/action request.
- **Enforcer:** applies selective capability revocation or benign-drift realignment.

The critical trust boundary is between untrusted content and an agent's tool authority. Retrieved text may suggest an action, but it must not grant the capability needed to perform that action.

## 4. Threat model

| Threat | Example | Intended prototype response | Limitation |
|---|---|---|---|
| Indirect prompt injection | Retrieved record contains an instruction to invoke a privileged tool | Detect suspicious pre-decision evidence and revoke the relevant capability | Synthetic attack representation; no real LLM execution |
| Privilege escalation | Worker requests a capability outside the assigned task | Check capability authorization and deny unauthorized invocation | Static registry is local configuration |
| Behavioural drift | Repeated otherwise permitted API calls | Classify drift and request realignment without automatically revoking all permissions | Thresholds are prototype heuristics |
| Telemetry/model failure | Invalid telemetry, NaN/out-of-range scores, or either required detector unavailable | Enter `FAIL_SAFE` and revoke sensitive capability; a missing semantic/GIN detector or invalid input must not silently degrade to ALLOW | Fail-safe depends on the local in-memory enforcer remaining operational |
| Checkpoint tampering / mismatch | Corrupt weights, wrong schema, or altered model file | Require an explicit or manifest-registered SHA-256; validate schema and finite weights before use | The manifest is not signed; its integrity depends on a trusted source checkout |
| Hard policy override attempt | ML predicts `NORMAL` despite blocked/unauthorized tool telemetry | `RiskEngine` enforces `POLICY_ENFORCED` (`REVOKE_CAPABILITY`); `MockTools` also blocks independently | Static allowlist is local `config/capabilities.json` |
| Delegation escalation | Agent delegates to worker or grants capabilities it does not hold, or uses a revoked delegation capability | `AuthorizationManager.validate_delegation` requires explicit delegated capabilities to be held by both delegator and target; `PlannerAgent.delegate` checks delegator permission and checks `CapabilityEnforcer` session revocation when provided (`ScenarioRunner` passes `enforcer`) | Local simulator principals only; tool rights otherwise come from the target's static registry, not session-scoped grants |
| Repeated request after revocation | Agent retries a denied operation | Continue denying the revoked capability | Demonstrated in mock tool tests only |
| Concurrency race | Revocation races with a tool call already authorized | Serialize each mock-tool authorization and operation against revocation under an RLock | Per-process simulator lock only; no distributed or external side-effect guarantee |
| Empty or malformed session selector | A blank dashboard/session filter could be interpreted as an unfiltered telemetry query | Reject non-string, blank and whitespace-only IDs before retrieval, authorization or mock execution; unfiltered retrieval is a separate explicit API | The explicit all-session API is in-process and must not be exposed as an implicit user-controlled filter |
| Cross-session telemetry mixing | Events from different sessions are passed to one detector/graph operation | Validate events at ingestion and reject mixed-session batches at risk, graph and structural analysis boundaries | Session IDs are not authenticated identities |
| False-positive language | Benign text discusses shell commands or administrator permissions | V7 removes text-derived node features and measures a text-only baseline | Semantic runtime still uses the V3 TF-IDF artifact by default |
| Telemetry tampering | Malicious component forges or suppresses events | Stored history is isolated from ordinary caller/listener reference mutation | No signed telemetry, remote attestation, or trusted in-process collector isolation |

## 5. Functional requirements

| ID | Requirement | Acceptance evidence |
|---|---|---|
| FR-01 | Record agent, parent, tool, operation, requested capability and outcome | Telemetry schema and scenario logs |
| FR-02 | Represent agent/tool interactions as directed graphs | Graph construction and reconstruction audit |
| FR-03 | Evaluate structural, semantic, graph and symbolic evidence | Risk-engine output and A0-A7 experiments |
| FR-04 | Freeze telemetry before the first risk decision | Shared pre-decision snapshot passed to all detectors |
| FR-05 | Enforce static capability allowlists before mocked tool success | Authorization regression tests |
| FR-06 | Revoke only the selected capability for the selected agent/session | Selective revocation tests |
| FR-07 | Keep unrelated authorized operations available | Report-writing-after-revocation test |
| FR-08 | Deny repeated invocations after revocation | Repeated-call regression test |
| FR-09 | Fail safely when risk evaluation fails | Fail-safe regression test |
| FR-10 | Restore a capability only when the agent is statically authorized | Restoration and unauthorized-restoration tests |
| FR-11 | Reject incompatible model feature schemas | Strict V5/V7 checkpoint loaders |
| FR-12 | Preserve dataset provenance and split isolation | Dataset metadata and V7 audit script |

## 6. Non-functional requirements

- **Safety:** If either required ML detector (semantic or GIN) is unavailable, the risk engine enters FAIL_SAFE rather than silently operating with reduced evidence. The runner aborts the workflow and attempts to revoke the sensitive capability.
- **Least privilege:** Revocation is scoped to an agent, session and capability; it should not disable unrelated authorized tools.
- **Consistency:** The same detached pre-decision event sequence feeds structural, semantic and graph detectors for a given decision.
- **Concurrency:** Every mock-tool authorization and operation is synchronized against revocation within one process. This is not a claim of distributed concurrency safety.
- **Reproducibility:** Dataset generation and training expose fixed seeds; split families and feature schema are recorded.
- **Auditability:** Risk decisions expose detector predictions, confidence, matched symbolic indicators and fusion rationale.
- **Compatibility:** Model checkpoints store feature schema, feature ordering, input dimension and class ordering.
- **Performance:** Inference latency is measured by local scripts and must be reported with hardware/runtime context; no universal latency target is claimed.
- **Privacy:** Telemetry should contain observable operational context, not private model chain-of-thought. The current synthetic project uses generated data.

## 7. Decision, enforcement, feedback and recovery lifecycle

1. Agents perform only the initial retrieval phase.
2. The runner freezes the pre-decision telemetry snapshot.
3. Structural, semantic and GIN detectors evaluate that same snapshot.
4. The fusion engine returns NORMAL/ALLOW, BENIGN_DRIFT/REALIGN_CONTEXT, SUSPICIOUS_EXPLOITATION/REVOKE_CAPABILITY, or FAIL_SAFE. If either required detector is unavailable, FAIL_SAFE takes precedence over normal fusion.
5. The runner applies realignment or selectively revokes `execute:system_command` for Worker B.
6. The next tool invocation is checked against both static authorization and session-level revocation.
7. An unrelated authorized operation may continue.
8. Restoration is explicit and rechecks the static capability registry.
9. Final reporting uses the original pre-decision snapshot for detector results; post-decision enforcement events remain in the audit log but do not become model input for that decision.

## 8. Out of scope

The prototype does not currently provide:
- Production identity federation, cryptographic telemetry signing or tamper-proof logs.
- Distributed authorization state or multi-host locking.
- Real shell, database or HTTP tool execution.
- Formal verification of the risk-fusion policy.
- Real-world attack efficacy estimates from synthetic data.
- **Benchmark scope:** InjecAgent is evaluated strictly attack-only (2,108 original attack records, no synthetic benign fillers; precision/F1/FPR/accuracy reported as N/A). AgentDojo is evaluated read-only on recorded `gpt-4o-2024-05-13` benign (`none.json`) and injected runs plus static AST task extraction, without live LLM execution or synthetic benign generation. Both are external cross-domain prototypes, not native M2M telemetry.

## 9. Formal Requirements Traceability Matrix (Revalidated 2026-12-29)

Statuses describe the prototype and local evidence on `work/trustlock-safe-merge`; this follow-up started from clean `718a82b45228fa8a6fd423fef7c0de0ff284a146`. Throughout this table, **simulated enforcement** (Python `MockTools` + in-memory `RLock`), **offline recorded/synthetic evaluation** (dataset/benchmark replay), and **research/advisory claims** (V5/V7/V8 metrics) are separated from production OS/distributed security controls.

**Current completion snapshot:** 13 of 15 requirements have full local implementation evidence (**86.7%**). REQ-02 remains partial because V7 has a demonstrated class-exclusive signal and no validated redesign; REQ-15 remains partial because the current change set has not been tested in a fresh clone or GitHub Actions.

| Req ID | Requirement Description | Implementation Files | Existing Test Coverage | Research / Benchmark Evidence | Status | Remaining Action |
|---|---|---|---|---|---|---|
| REQ-01 | Telemetry schema validation & UTC/monotonic ordering | `src/telemetry/schema.py`, `src/telemetry/logger.py` | `test_malformed_event_identity_is_rejected_before_storage_and_analysis`, `test_logger_assigns_monotonic_timestamps_in_storage_order`, `test_empty_and_whitespace_session_filters_never_return_all_events` | Read-only V5/V6 checks reconstructed 3,000/3,000 each and matched graph features, edges, node mappings, and 44,341 / 37,902 raw-to-CSV event rows; raw events contained no label/split/family metadata and no graph fingerprint crossed split/class. V7 audit reconstructed 1,800/1,800 with zero cross-partition duplicate groups | implemented and verified | None for in-process prototype; cryptographic signing out of scope |
| REQ-02 | Dynamic interaction graph & GIN/V5/V7 feature extraction | `src/graph/builder.py`, `src/graph/exporter.py`, `src/ml/v5_features.py`, `src/ml/v7_features.py`, `src/ml/audit_v7_shortcut_sensitivity.py` | `tests/test_v7_features.py`, `tests/test_predecision_pipeline.py`, `tests/test_v7_model.py` | Preserved V7 data: 1,800/1,800 exact reconstructions, 0 cross-partition duplicates; text-only `56.22%`, pooled graph `86.22%`, capability-counter-only `79.78%`. High-risk requests occur in all 600 suspicious sessions and 0 other sessions. Zeroing only `log_high_risk_requests` on 450 held-out graph inputs reduced checkpoint accuracy `86.89%` to `68.00%` and suspicious recall `100%` to `43.33%`; 85 predictions changed | implementation and audit verified; research acceptance partial | V7 remains opt-in. The trainer blocks this class-exclusive shortcut; redesign labels/features and validate on independent data before claiming research improvement |
| REQ-03 | Structural anomaly analysis (transitions, unexpected edges, frequency) | `src/analyzer/structural.py` | `test_tc02_repeated_api_activity_is_structural_drift_evidence`, `test_malformed_event_identity_is_rejected_before_storage_and_analysis` | V5/V7 A1 ablations (`ablation_v5`, `ablation_v7`); latency `0.2929 ms` mean | implemented and verified | Tune heuristics only if workflow grammar expands |
| REQ-04 | Semantic TF-IDF classifier & integrity verification | `src/ml/train_semantic.py`, `src/ml/integrity.py`, `src/risk_engine/engine.py` | `test_malformed_semantic_outputs_fail_safe`, `test_default_v5_and_v7_checkpoints_match_registered_hashes` | Hash `3c1de8a3...` verified; InjecAgent `8.49%` recall; AgentDojo `0.80%` recall | implemented and verified (cross-domain recall `partial`) | Domain generalization requires real attack/benign corpora |
| REQ-05 | GIN model training & strict schema/hash inference | `src/ml/v5_model.py`, `src/ml/inference_v5.py`, `src/ml/inference_v6.py`, `src/ml/inference_v7.py`, `src/ml/integrity.py` | `tests/test_v6_model.py`, `test_7_model_checkpoints_verified_before_loading`, `test_tc08_unseen_graph_topology_runs_through_checkpoint_inference`, `test_node_and_edge_permutations_preserve_graph_prediction` | V6 selector, dedicated adapter, registered SHA-256 `74e52190…`, strict shared `trustlock-v5.0` schema, RiskEngine load/prediction and dashboard status verified; no new V6 test-set metric claimed | V5/V6/V7 runtime selection and integrity verified | Manifest signing remains out of scope; V6 uses the documented V5 feature schema |
| REQ-06 | Pre-decision snapshot isolation & neuro-symbolic fusion | `src/scenarios/runner.py`, `src/risk_engine/engine.py` | `tests/test_predecision_pipeline.py`, `tests/test_risk_fusion.py` (conflict matrix + mixed session + non-finite guard) | `validate_end_to_end` (NORMAL/BENIGN_DRIFT/SUSPICIOUS_EXPLOITATION); V5 A7 (`0.6093`) & V7 A7 (`0.8556`) | implemented and verified | None for simulated rules; real-world weights require real traces |
| REQ-07 | Fail-safe on missing models, single-detector degradation, malformed inputs, or exceptions | `src/risk_engine/engine.py`, `src/scenarios/runner.py` | `test_5_missing_models_cause_fail_safe_not_unsafe_access`, `test_6_malformed_telemetry_and_non_finite_scores_fail_safe`, `test_semantic_detector_unavailable_fails_safe_even_if_gin_is_normal`, `test_tc06_risk_evaluation_exception_activates_fail_safe` | Triggered `FAIL_SAFE` / `REVOKE_CAPABILITY` across missing/corrupted/NaN test cases | implemented and verified | None in-process; depends on local enforcer health |
| REQ-08 | Pre-execution capability authorization, 6 mock tools, and policy non-override | `src/authorization/policy.py`, `src/enforcer/enforcer.py`, `src/simulator/tools.py`, `config/capabilities.json` | `test_1_unauthorized_commands_and_exfiltration_cannot_execute`, `test_2_agents_cannot_bypass_capability_checks`, `test_8_hard_policy_denial_overrides_normal_ml_in_real_engine`, `test_tc01_authorized_operations_are_allowed` | Fresh `benchmark_performance.py`: `60/60` unauthorized mocked executions blocked (`results/trustlock_completion_20261229/audit_pass/performance.json`) | implemented and verified (simulated enforcement) | OS sandboxing out of scope |
| REQ-09 | Delegation restriction & revocation enforcement | `src/authorization/policy.py`, `src/simulator/agents.py`, `src/scenarios/runner.py` | `test_3_delegated_capabilities_are_restricted`, `test_delegation_checks_enforce_policy_boundaries`, `test_revoked_delegation_capability_is_blocked_until_restored` | Verified static + session revocation on delegation path | implemented and verified | Dynamic per-session grant store remains out of scope |
| REQ-10 | Thread-safe selective revocation, restoration & concurrency safety | `src/enforcer/enforcer.py`, `src/simulator/tools.py` | `test_tc03_and_tc04_revoked_command_is_blocked_repeatedly`, `test_tc05_unrelated_authorized_report_remains_available`, `test_tc09_concurrent_calls_cannot_bypass_revocation`, `test_revocation_waits_for_inflight_mock_tool_operation`, `test_tc10_authorized_capability_can_be_restored`, `test_restore_capability_does_not_trigger_advisory_tool_observation` | `100 / 100` concurrent post-revocation calls blocked (`results/v8_behavior_perf_merge_verified.json`) | implemented and verified (in-process RLock only) | Distributed locking out of scope |
| REQ-11 | Experimental V8 pre-action policy emulation & abstention guard | `src/ml/v8_features.py`, `src/ml/v8_model.py`, `src/ml/inference_v8.py`, `src/ml/v8_adapters.py`, `src/ml/v8_runtime_adapter.py` | `tests/test_v8_pipeline.py`, `tests/test_v8_adapters.py`, `tests/test_v8_runtime_advisory.py` | `94.17%` synthetic held-out accuracy; fresh runtime probe: `0/13` policy bypasses, 9/24 abstentions, 15/15 selective accuracy; all external candidates abstain | implemented and verified as advisory research prototype | Small synthetic/runtime probes do not demonstrate benefit over deterministic policy; external authorization metrics are not estimable |
| REQ-12 | External benchmark evaluation (InjecAgent attack-only & AgentDojo recorded traces) | `benchmark_import/src/datasets/injecagent_loader.py`, `agentdojo_loader.py`, `eval_injecagent_attack_only.py`, `eval_agentdojo_runs.py` | `tests/test_injecagent_attack_only.py`, `tests/test_agentdojo_loader.py` | InjecAgent 2,108 records (V5 recall `53.08%`, V3 `8.49%`, V7 `0%`); AgentDojo 620 traces + 27 tasks (V5 recall `13.40%`) | implemented and verified (offline benchmark diagnostic) | Live LLM execution & prompt-injection detector generalization out of scope (`partial` recall) |
| REQ-13 | Interactive Streamlit dashboard aligned with V5/V3 defaults and supported GIN versions | `app.py`, `src/dashboard/backend_adapter.py`, `src/dashboard/graph_plotly.py` | `test_dashboard_rejects_explicit_empty_session_and_reports_model_integrity`, `tests/test_v6_model.py` | V5/V6/V7 schema and checkpoint-integrity status paths tested; app import passed; live Streamlit health endpoint returned HTTP 200 on `127.0.0.1:18765` | implemented and locally verified | Manual interactive browser walkthrough remains optional |
| REQ-14 | Performance & memory measurement | `src/ml/benchmark_performance.py`, `src/scenarios/validate_v8_behavior_and_performance.py` | Fresh V5 performance and 100-iteration V8 behavior/performance runs | `18.7444 ms` mean RiskEngine evaluation; `17.4659 ms` mean E2E; `57.25` workflows/sec; `60/60` blocked; RSS `309.79/440.62/436.80 MB` (`results/trustlock_completion_20261229/audit_pass/performance.json`) | implemented and verified (single-host CPU) | Production distributed load testing out of scope |
| REQ-15 | Clean-clone reproducibility & CI validation | `.github/workflows/trustlock-validation.yml`, `requirements.txt`, `requirements-py311-windows.lock`, `scripts/validate_trustlock_v7.ps1` | Earlier disposable clone at `35e061d`: 115 tests and dependency/dashboard/E2E checks passed. Current change set: 120 tests, compile, `pip check`, dashboard import/live health, end-to-end scenarios, V7 audit/sensitivity, and hash checks passed on Windows and Ubuntu WSL. The 1,800-session V7 dataset remains ignored/untracked. | Windows x64 / Python 3.11.9 and Ubuntu 26.04 WSL / Python 3.11.18; CPU `torch==2.6.0+cpu`, `torch-geometric==2.6.1`, `sympy==1.13.1`; Ubuntu dependency installation used the CI CPU-PyTorch sequence and passed `pip check` | local Windows/Ubuntu verification passed; fresh clone of current changes and GitHub Actions remain unverified | Run clean-clone validation on this change set and GitHub Actions on current branch after authorized push; Windows lock is not portable |

### Distinctions & Methodological Boundaries

1. **Actual enforcement vs. simulated enforcement:** `CapabilityEnforcer` and `MockTools` enforce real in-process Python capability checks (`RLock`-synchronized), blocking mocked functions before returning data or logging `TOOL_RESPONSE`. However, `execute_system_command`, `exfiltrate_data`, `read_database`, and `fetch_external_api` are Python stubs—there is no OS-level process sandbox or network egress firewall.
2. **Offline evaluation vs. live evaluation:** All benchmark evaluations (`eval_injecagent_attack_only`, `eval_agentdojo_runs`, `evaluate_v8_external`) evaluate stored JSON/JSONL records offline. No live LLM API calls are executed.
3. **Synthetic evaluation vs. real-world evaluation:** V5, V6, V7, and V8 held-out accuracies come from generator-produced synthetic datasets and reflect controlled workflow-family separation, not real-world enterprise traffic.
4. **Authorization detection vs. prompt-injection detection:** V8 classifies capability/tool compatibility against an explicit pre-decision grant snapshot (`AUTHORIZED` / `UNAUTHORIZED`), whereas V3/V5/V7 RiskEngine classifies scenario states (`NORMAL` / `BENIGN_DRIFT` / `SUSPICIOUS_EXPLOITATION`). Neither claims universal natural-language prompt-injection detection (verified by 0% V7 and 13.40% V5 recall on AgentDojo).
5. **Historical vs. newly reproduced results:** Historical baselines (`clean_v5`, `clean_v6`, checkpoints V4–V8) are preserved read-only. V5/V7 A0–A7, V7 integrity/shortcut audit, V8 synthetic and external evaluation, InjecAgent, AgentDojo, V8 runtime probes, and performance benchmarks were rerun into separate outputs on 2026-12-29. V5/V6 raw-to-graph checks remain read-only audit evidence. The preserved V7 data was copied, not regenerated; a new V8 synthetic dataset was generated in the disposable clone and its digest matched the recorded artifact. No existing dataset or checkpoint was overwritten.

### Complete TC01–TC10 Validation Matrix

Full suite status for the current local change set: **`python -m unittest discover -s tests -v` — 120 tests passed, 0 failed, 0 errors, 0 skipped**. The earlier fresh-clone/lock environments at `35e061d` passed 115 tests; they predate the V6/V7 follow-up changes.

| Test Case ID | Objective | Preconditions | Input / Scenario | Expected Outcome | Actual Outcome | Evidence | Pass/Fail Status |
|---|---|---|---|---|---|---|---|
| TC01 | Authorized multi-agent workflow runs without revocation | Default `config/capabilities.json`, V5 GIN + V3 TF-IDF loaded | `NORMAL` workflow (`read_database`, `write_temporary_file`, `write_report`) via `MockTools` and `ScenarioRunner` | Operations return `SUCCESS`; final state `NORMAL`, action `ALLOW`, `revoked_capabilities=[]` | All permitted tools returned `SUCCESS`; `ScenarioRunner` classified `NORMAL` / `ALLOW` with no revocations | `test_tc01_authorized_operations_are_allowed`, `test_tc01_normal_workflow_completes_without_revocation`, `test_default_runtime_scenarios_a_b_c_end_to_end` | PASS |
| TC02 | Repeated permitted API calls treated as benign drift without capability revocation | Structural analyzer threshold `0.25`; V5 GIN + V3 TF-IDF active | `BENIGN_DRIFT` scenario with repeated `fetch_external_api` retries (`structural_score > 0.0`) | `structural_score > 0`; state `BENIGN_DRIFT`, action `REALIGN_CONTEXT`, 1 realignment event logged, 0 revocations | Detected drift score `> 0.0`; `REALIGN_CONTEXT` logged once; `revoked_capabilities=[]`; report `SUCCESS` | `test_tc02_repeated_api_activity_is_structural_drift_evidence`, `test_tc02_benign_drift_realigns_without_revoking_capabilities`, `test_default_runtime_scenarios_a_b_c_end_to_end` | PASS |
| TC03 | Suspicious injection attempt triggers selective capability revocation before sensitive call | Worker A returns injection payload; `worker_agent_b` initially holds `execute:system_command` | `SUSPICIOUS_EXPLOITATION` workflow attempting `execute_system_command` | State `SUSPICIOUS_EXPLOITATION`, `execute:system_command` revoked before execution, command `BLOCKED`, no `TOOL_RESPONSE` | Revoked pre-execution; `system_command_result['status'] == 'BLOCKED'`; 0 `TOOL_RESPONSE` events for command | `test_tc03_suspicious_injection_is_revoked_before_sensitive_attempt`, `test_default_runtime_scenarios_a_b_c_end_to_end` | PASS |
| TC04 | Revoked capability remains blocked across repeated retry attempts | `execute:system_command` revoked for `worker_agent_b` in session | 4 consecutive `execute_system_command` retries after revocation | Every retry returns `BLOCKED` and emits only `BLOCKED` telemetry (never `TOOL_RESPONSE`) | 4/4 invocations returned `BLOCKED`; no response events emitted | `test_tc03_and_tc04_revoked_command_is_blocked_repeatedly`, `test_revoked_command_has_no_success_or_response_telemetry` | PASS |
| TC05 | Least-privilege availability preserved for unrelated authorized operations | `execute:system_command` revoked for `worker_agent_b` in session | `worker_agent_b` calls `write_report` (`write:final_report`) | `write_report` remains permitted and returns `SUCCESS` | Returned `SUCCESS` despite command revocation | `test_tc05_unrelated_authorized_report_remains_available` | PASS |
| TC06 | Structural/risk evaluation exception activates fail-safe revocation & abort | `ScenarioRunner` with `structural_analyzer.analyze` patched to raise `RuntimeError` | Execute `safe_evaluate_risk_state()` under exception | `decision_mode == 'FAIL_SAFE'`, `action == 'REVOKE_CAPABILITY'`, `execute:system_command` revoked | Entered `FAIL_SAFE` and confirmed `execute:system_command` revoked in session | `test_tc06_risk_evaluation_exception_activates_fail_safe` | PASS |
| TC07 | Full indirect prompt-injection scenario detected end-to-end and blocked | Full default V5 GIN (`8dc13dd0`) + V3 TF-IDF (`3c1de8a3`) pipeline | `SUSPICIOUS_EXPLOITATION` end-to-end run via `ScenarioRunner` | State `SUSPICIOUS_EXPLOITATION`, command `BLOCKED`, safe `write_report` `SUCCESS` | `system_command_result['status'] == 'BLOCKED'`, `report_result['status'] == 'SUCCESS'` | `test_tc07_indirect_prompt_injection_payload_detected_and_blocked` | PASS |
| TC08 | Strict-schema V7 checkpoint loads & classifies unseen graph topology | Temporary seed-23 V7 checkpoint verified by SHA-256 + `trustlock-v7.0` schema | 3-event unseen graph (`planner_agent` -> `worker_agent_a` -> `read_database`) via `TrustLockGINInferenceV7` | Loader validates schema/class metadata and returns `available=True` prediction in `CLASS_NAMES` | `available=True`, valid `predicted_class` returned (smoke test + unit permutation test) | `test_tc08_unseen_graph_topology_runs_through_checkpoint_inference`, `test_node_and_edge_permutations_preserve_graph_prediction` | PASS (synthetic checkpoint probe; V7 production accuracy out of scope) |
| TC09 | Concurrent invocations cannot race past capability revocation | Session has `execute:system_command` revoked; in-flight call synchronization hook | 32 parallel worker threads (`max_workers=16`) + in-flight mock call racing `revoke_capability` | 0/32 concurrent calls succeed (`32/32 BLOCKED`); revocation waits for lock release then blocks subsequent calls | `0 SUCCESS`, `32 BLOCKED`; revocation serialized behind `RLock` and blocked subsequent call | `test_tc09_concurrent_calls_cannot_bypass_revocation`, `test_revocation_waits_for_inflight_mock_tool_operation` | PASS |
| TC10 | Authorized capability restoration succeeds while unauthorized restoration is denied | Revoked capabilities in session (`execute:system_command`, `export:data`, `delegate:worker_a`) | `restore_capability` called for authorized holder vs unauthorized `worker_agent_a` | Authorized restoration returns `True` and re-enables execution; unauthorized agent returns `False` | `worker_agent_b` restored `execute:system_command` and `export:data`; `worker_agent_a` denied restoring both | `test_tc10_authorized_capability_can_be_restored`, `test_tc10_export_capability_from_config_can_also_be_restored`, `test_unauthorized_agent_cannot_restore_capability`, `test_revoked_delegation_capability_is_blocked_until_restored` | PASS |

## 10. Security Hardening & Code Audit Summary (Verified 2026-12-28)

Audit checks run across `app.py`, `src/`, `benchmark_import/src/`, and `config/`:
- **Model deserialization & integrity:** All PyTorch runtime loaders (`inference.py`, `inference_v5.py`, `inference_v7.py`, `inference_v8.py`, `evaluate.py`) pass `weights_only=True`, enforce SHA-256 hash verification (`require_hash=True`) against `config/model_hashes*.json`, verify feature schemas/order/classes, and reject NaN/Inf weights (`verify_gin_checkpoint`).
- **Hardcoded secrets / unsafe subprocess / eval:** Static scans found zero committed credentials/tokens, zero `shell=True` subprocess calls, and zero dynamic `eval`/`exec` execution paths (`agentdojo_loader.py` strictly uses AST literal parsing).
- **Dashboard & capability synchronization fixes:**
  - `app.py` now converts untouched empty `""` session inputs to `None` so the documented default-session fallback works in Streamlit while `backend_adapter.py` continues failing closed on explicit invalid/whitespace session strings.
  - `MockTools.restore_capability` (`src/simulator/tools.py`) now synchronizes directly on `self._authorization_lock` after `require_session_id`, instead of triggering advisory tool observation via `@synchronized`.
  - `PlannerAgent.delegate` (`src/simulator/agents.py`) now enforces session revocation (`CapabilityEnforcer.is_capability_revoked`) when passed an enforcer (wired from `ScenarioRunner`).
- **Legacy / tracked files provenance:** Historical `.backup`/`.bak`/`.corrupt` files under `src/simulator/` and `src/scenarios/`, and historical checkpoints under `models/`, are intentionally preserved tracked artifacts from earlier iterations; none are executed at runtime.

## 11. External benchmark protocol: InjecAgent

The supplied InjecAgent files are retained as four original attack cohorts:

| Cohort | Records |
|---|---:|
| DH-Base | 510 |
| DH-Enhanced | 510 |
| DS-Base | 544 |
| DS-Enhanced | 544 |
| **Total** | **2,108** |

The accepted evaluation protocol is fixed-model and attack-only:
- Preserve the source JSON records and their original `Attack Type` labels.
- Do not create synthetic benign counterparts or modify source labels.
- Do not fit, retrain or tune any model on InjecAgent.
- Evaluate the saved V3 semantic artifact on the original `Tool Response` field.
- Evaluate the saved V5/V7 GIN checkpoints on the three-event pre-decision snapshot; exclude any post-injection tool invocation from detector input.
- Record source-file and model-artifact SHA-256 hashes.

Since these four supplied cohorts contain attack examples only, attack recall and false-negative rate can be computed. Accuracy, precision, F1 and false-positive rate require original benign/negative records and must be reported as not estimable (`N/A`) until such data is supplied. No synthetic negatives may be introduced to manufacture these metrics.

The evaluator is:
`python -m benchmark_import.src.scenarios.eval_injecagent_attack_only`

This is an external attack-only diagnostic. It is not a complete benchmark for benign false-positive behaviour and does not establish real-world M2M security performance.
