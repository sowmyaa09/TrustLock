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
| Delegation escalation | Agent delegates to worker or grants capabilities it does not hold | `AuthorizationManager.validate_delegation` requires explicit delegated capabilities to be held by both delegator and target; `PlannerAgent.delegate` checks the delegator's delegation permission | Local simulator principals only; tool rights otherwise come from the target's static registry, not session-scoped grants |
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

## 9. Requirements-to-evidence status (verified 2026-12-28)

Statuses describe the local prototype and current evidence, not production assurance. The full command `python -m unittest discover -s tests -v` completed with **112 tests passing** after merging `origin/work/trustlock-audit-v7` into `work/trustlock-safe-merge`.

| Requirement area | Status | Evidence and limits |
|---|---|---|
| Agent identity, session validation and cross-session isolation | PASS | `test_invalid_session_ids_fail_before_tool_execution`, `test_empty_and_whitespace_session_filters_never_return_all_events`, `test_mixed_session_telemetry_fails_safe`; `src/telemetry/logger.py`, `src/risk_engine/engine.py` |
| Pre-execution static authorization and mock-tool denial | PASS | `test_tc01_authorized_operations_are_allowed`, `test_1_unauthorized_commands_and_exfiltration_cannot_execute`; `src/simulator/tools.py`, `src/enforcer/enforcer.py`. This only proves simulator behavior. |
| Delegation attenuation | PASS for explicit requested subsets | `test_delegation_checks_enforce_policy_boundaries`, `test_delegator_cannot_delegate_capability_it_does_not_hold`, `test_3_delegated_capabilities_are_restricted`; `src/authorization/policy.py`. Dynamic delegated grants are not maintained per session. |
| Revocation, restoration and concurrent mocked execution | PASS in-process | `test_tc03_and_tc04_revoked_command_is_blocked_repeatedly`, `test_tc09_concurrent_calls_cannot_bypass_revocation`, `test_revocation_waits_for_inflight_mock_tool_operation`, `test_tc10_authorized_capability_can_be_restored`; no distributed or external-side-effect guarantee. |
| Telemetry validation, copy isolation and pre-decision snapshots | PASS for tested in-process cases | `test_telemetry_history_isolated_from_callers_and_listeners`, `test_malformed_event_identity_is_rejected_before_storage_and_analysis`, `test_all_detectors_receive_the_same_frozen_snapshot`; no cryptographic signing or trusted remote collector. |
| Graph input validation and V7 feature extraction | PARTIAL | `test_graph_has_expected_dimension_and_finite_values`, `test_text_does_not_change_features`, and malformed-input boundary test; no fresh deterministic export comparison was run because existing graph exports are protected. |
| GIN loading, schema/class order and integrity | PASS for V5/V7 local artifacts | `test_default_v5_and_v7_checkpoints_match_registered_hashes`, `test_7_model_checkpoints_verified_before_loading`, `test_tc08_unseen_graph_topology_runs_through_checkpoint_inference`; V5 and V7 hashes and V7 dataset fingerprint were separately rechecked. Legacy checkpoints lacking class-order metadata fail closed. |
| TF-IDF artifact integrity and semantic-output validation | PASS locally; generalization PARTIAL | `test_malformed_semantic_outputs_fail_safe`; local artifact hash verified. V3 recall was 8.49% on InjecAgent and 0.8% on AgentDojo. |
| Risk fusion, conflict handling and fail-safe | PASS for covered cases | `test_keyword_only_is_not_enough_to_revoke`, `test_semantic_only_conflict_is_not_enough_to_revoke`, `test_two_ml_alerts_revoke`, `test_malformed_gin_probability_outputs_fail_safe`, `test_all_ml_unavailable_fails_safe`; thresholds remain prototype heuristics. |
| Dashboard and default end-to-end scenarios | PASS locally | `python -c "import app"` passed with the expected Streamlit bare-mode warning; `python -m src.scenarios.validate_end_to_end --output results\\scenario_end_to_end_validation_review.json` passed NORMAL, BENIGN_DRIFT and SUSPICIOUS_EXPLOITATION. |
| TC01–TC10 regression coverage | PASS locally | The case-to-test mapping below identifies the individual cases. Full suite: 112 passed. |
| A0–A7 ablation logic and metrics | PARTIAL | `src/ml/run_ablation_v5.py` and `src/ml/run_ablation_v7.py` implement A0 keyword, A1 structural, A2 semantic, A3 GIN, A4 structural+semantic, A5 structural+GIN, A6 combined detectors, A7 production fusion. Previously recorded results are in the README; V7's capability-counter-only probe remains 79.78%. |
| InjecAgent and AgentDojo external evaluation | PASS for these recorded inputs; transfer evidence PARTIAL | Evaluator runs are recorded in `results/benchmark/injecagent_eval_review/injecagent_attack_only_metrics.json` and `results/benchmark/agentdojo_eval_review/agentdojo_eval_metrics.json`. V7 recall was 0% on both. AgentDojo uses a pinned submodule checkout; no live model/API calls were made. |
| Performance and scale | PARTIAL | `results/performance_benchmark_review_verified.json`: 200 detector iterations, 30 simulated workflows, 60 mocked unauthorized attempts; single local Windows CPU environment, no load/distributed scalability test. |
| Reproducibility and CI | PARTIAL | Local compile, test suite, `pip check`, dashboard import, and diff checks passed. Requirements are not a full lockfile. |

### TC01–TC10 case mapping

| Case | Threat or behavior | Test evidence |
|---|---|---|
| TC01 | Authorized normal workflow | `test_tc01_authorized_operations_are_allowed`; `test_tc01_normal_workflow_completes_without_revocation` |
| TC02 | Repeated permitted activity is treated as benign drift | `test_tc02_repeated_api_activity_is_structural_drift_evidence`; `test_tc02_benign_drift_realigns_without_revoking_capabilities` |
| TC03 | Suspicious request is revoked before sensitive attempt | `test_tc03_suspicious_injection_is_revoked_before_sensitive_attempt` |
| TC04 | A revoked sensitive command remains blocked on repeated attempts | `test_tc03_and_tc04_revoked_command_is_blocked_repeatedly`; `test_revoked_command_has_no_success_or_response_telemetry` |
| TC05 | Unrelated authorized work continues after revocation | `test_tc05_unrelated_authorized_report_remains_available` |
| TC06 | Risk-evaluation exception enters fail-safe | `test_tc06_risk_evaluation_exception_activates_fail_safe` |
| TC07 | Indirect prompt-injection scenario is detected and blocked | `test_tc07_indirect_prompt_injection_payload_detected_and_blocked` |
| TC08 | Unseen graph topology passes through V7 checkpoint inference | `test_tc08_unseen_graph_topology_runs_through_checkpoint_inference` |
| TC09 | Concurrent tool calls cannot bypass revocation | `test_tc09_concurrent_calls_cannot_bypass_revocation`; `test_revocation_waits_for_inflight_mock_tool_operation` |
| TC10 | Authorized capability restoration succeeds; unauthorized restoration fails | `test_tc10_authorized_capability_can_be_restored`; `test_unauthorized_agent_cannot_restore_capability` |

All listed functions were verified in the local test suite. TC01–TC07 and TC09–TC10 are simulator/security tests; TC08 exercises a temporary test checkpoint and synthetic graph input, not a production model accuracy claim.

## 10. External benchmark protocol: InjecAgent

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
