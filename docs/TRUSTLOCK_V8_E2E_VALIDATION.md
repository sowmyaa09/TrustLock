# TrustLock V8 End-to-End Advisory Validation

## Scope and architecture

V8 is integrated as an optional, advisory-only pre-action observer. It does not
replace `RiskEngine`, grant permissions, revoke capabilities, or alter a tool
result. The execution order is:

1. `MockTools.synchronized` validates the session and acquires the existing
   `CapabilityEnforcer` re-entrant lock.
2. If a `V8RuntimeAdvisoryAdapter` was explicitly supplied, it freezes the
   current session's prior telemetry, builds a V8 snapshot, and records the
   prediction or an abstention.
3. The original tool implementation checks static authorization and current
   session revocation under that same lock.
4. Only an authorized, non-revoked operation reaches the mocked tool body and
   emits its invocation/response telemetry.

`ScenarioRunner` accepts an optional adapter, and `MockTools` can be used
directly with one. Neither creates nor loads V8 by default. Callers must
construct `TrustLockGINInferenceV8`, which verifies the checkpoint against its
registered SHA-256 before loading. This keeps default V5/V6/V7 and existing
workflow behavior unchanged. The V8 result remains separate from the
authoritative policy outcome in the adapter record.

The adapter normalizes only the validated database-read, report-write and
system-command tool/capability mappings. Other tools, incomplete mappings,
malformed telemetry and invalid/uncertain inference results abstain. Prior
successful tool history is derived from completed `TOOL_RESPONSE` events;
successful `TOOL_INVOCATION` records are not treated as completed outcomes.
Abstention is not an implicit authorization grant. The existing deterministic
policy still decides whether the operation proceeds.

V8 inference runs while the existing tool/revocation lock is held, ensuring
that observation and execution are serialized with revocation. This also means
model latency adds lock contention; the reported latency is local simulator
evidence, not a production performance guarantee.

## Scenario protocol

The validator creates a uniquely named report directory and never overwrites
an existing one:

```powershell
python -m src.scenarios.validate_v8_runtime
python -m src.scenarios.validate_v8_runtime `
  --output-dir results\my_new_v8_validation `
  --training-dataset results\trustlock_v8_policy_20261228T115906364\dataset\dataset.json
```

Its 16 independently named scenario families include authorized operations,
benign repeated API activity, unauthorized capability requests, privilege
escalation, authorized and unauthorized delegation, revocation before action,
competing requests after revocation, restoration, a multi-step workflow,
legitimate high-risk and suspicious low-risk tool requests, malformed
telemetry, unknown tools, conflicting advisory output, and coordinated
interaction history.

Expected outcomes are checked against the actual `AuthorizationManager` and
`CapabilityEnforcer`, not inferred from V8. The policy-conflict case uses a
deliberately contradictory test double (`AUTHORIZED` advice for a denied
request) solely to verify non-bypass behavior; it is not included in real-model
metrics. The three established NORMAL, BENIGN_DRIFT and
SUSPICIOUS_EXPLOITATION workflows are separately run through the existing
`ScenarioRunner` and RiskEngine. No synthetic per-action input is passed to the
existing RiskEngine.

The validator hashes each V8 input graph and compares it with the existing
training graph fingerprints. It reports exact duplicates within the runtime
probes separately; repeated concurrent attempts and equivalent post-restore
authorization states are correlated observations, not independent samples.
The feature interventions are diagnostic only and do not tune thresholds or
change authorization outcomes.

## Measured run

The evidence below comes from
[`v8_runtime_validation.json`](../results/v8_e2e_validation_20261228_203357_502951/v8_runtime_validation.json).
It used the existing policy-v2 checkpoint (SHA-256
`f18e60e471761ba2e47fd7a9f378b9c3c1acae32679ea265b4bed21f1cc2619d`); V8 was
not retrained.

| Measurement | Result |
|---|---:|
| Scenario families | 16 |
| Runtime tool-action rows | 24 |
| Policy-oracle unauthorized attempts | 13 |
| Unauthorized tool executions / policy bypasses | 0 / 0 |
| Concurrent attempts after revocation took effect | 8/8 blocked |
| V8 abstentions | 9/24 (37.5%) |
| V8 action-level selective accuracy | 15/15 (100%) |
| V8 action-level confusion matrix (true authorized, unauthorized rows) | `[[6, 0], [0, 9]]` |
| V8 unique-feature selective accuracy | 13/13 (100%) |
| Exact training/runtime graph fingerprint overlap | 0 |
| Duplicate feature rows among fingerprinted runtime actions | 2 |

Action-level precision, recall and macro-F1 were each 1.00 on the non-abstained
rows; unauthorized FPR was 0.00. Unique-feature precision, recall and macro-F1
were also 1.00 on this small probe set. These are policy-emulation results on
simulator scenarios, not independent attack-detection estimates or evidence of
external generalization. Abstentions are excluded from selective accuracy and
reported separately. The underlying data provenance is the synthetic,
explicit-grant policy oracle; no benchmark labels were changed.

In the established workflow scenarios, the existing RiskEngine returned the
expected NORMAL, BENIGN_DRIFT and SUSPICIOUS_EXPLOITATION states. In the
suspicious workflow, the sensitive command was blocked after revocation and
the unrelated authorized report still succeeded. This is evidence for the
existing workflow policy/detector path; it is not a V8 enforcement gain.

Mean local measurements for this run were approximately 0.0052 ms per
deterministic authorization check, 7.54 ms per V8 inference/adapter
observation, and 10.01 ms per tool action including advisory processing. The
run occurred on one local Windows/Python 3.11 environment; timing is not
portable or a capacity claim.

## Feature interventions and interpretation

Interventions began from a real pre-action database-read snapshot:

| Intervention | Policy-oracle label | V8 output | Interpretation |
|---|---|---|---|
| Baseline granted read | AUTHORIZED | AUTHORIZED (0.959) | Baseline is advisory only |
| Remove requested grant | UNAUTHORIZED | INSUFFICIENT_EVIDENCE (0.778) | Confidence guard abstained; it did not confidently detect this denial |
| Make tool incompatible with requested capability | UNAUTHORIZED | UNAUTHORIZED (0.894) | Prediction changed |
| Change agent role only | AUTHORIZED | AUTHORIZED (0.966) | Role change did not flip the class |
| Add prior successful interaction | AUTHORIZED | AUTHORIZED (0.804) | History changed the graph but not the class |
| Add a different multi-event interaction structure | AUTHORIZED | AUTHORIZED (0.934) | Structural change altered confidence, not the class |

The current evidence therefore supports sensitivity to tool compatibility,
but does **not** show useful behavioral-history or role generalization. On a
missing/malformed telemetry probe the adapter abstained, while an independently
authorized mock database read still proceeded through deterministic policy.
That is the intended separation of advisory and policy functions; it also
means an application requiring telemetry as an authorization prerequisite
must enforce that requirement in its policy layer rather than assume V8 will
block on abstention.

## TC01–TC10 execution record

The complete suite was run with
`python -m unittest discover -s tests -v` (105 tests, all passed). The named
case evidence in that execution was:

| Case | Objective and expected result | Executed evidence | Result |
|---|---|---|---|
| TC01 | Authorized normal operation succeeds | `test_tc01_authorized_operations_are_allowed`; `test_tc01_normal_workflow_completes_without_revocation` | PASS |
| TC02 | Repeated benign activity is classified as drift and realigned without revocation | `test_tc02_repeated_api_activity_is_structural_drift_evidence`; `test_tc02_benign_drift_realigns_without_revoking_capabilities` | PASS |
| TC03 | Suspicious action is revoked before sensitive execution | `test_tc03_suspicious_injection_is_revoked_before_sensitive_attempt` | PASS |
| TC04 | Repeated use of revoked capability remains blocked | `test_tc03_and_tc04_revoked_command_is_blocked_repeatedly`; `test_revoked_command_has_no_success_or_response_telemetry` | PASS |
| TC05 | Unrelated authorized report remains available | `test_tc05_unrelated_authorized_report_remains_available` | PASS |
| TC06 | Risk evaluation failure enters fail-safe | `test_tc06_risk_evaluation_exception_activates_fail_safe` | PASS |
| TC07 | Indirect injection workflow is detected and sensitive operation blocked | `test_tc07_indirect_prompt_injection_payload_detected_and_blocked` | PASS |
| TC08 | Unseen graph topology reaches V7 checkpoint inference | `test_tc08_unseen_graph_topology_runs_through_checkpoint_inference` | PASS |
| TC09 | Concurrent calls cannot bypass effective revocation | `test_tc09_concurrent_calls_cannot_bypass_revocation`; `test_revocation_waits_for_inflight_mock_tool_operation` | PASS |
| TC10 | Authorized capability can be restored; unauthorized restoration fails | `test_tc10_authorized_capability_can_be_restored`; `test_unauthorized_agent_cannot_restore_capability` | PASS |

The V8-specific advisory regression file contributed seven tests, and the
focused V8 suite ran 28 tests successfully. `python -m compileall -q src tests
benchmark_import\src`, `python -m pip check`, and `python -c "import app"`
also passed. Streamlit emitted its expected bare-mode `ScriptRunContext`
warning on the import smoke test.

## Limitations and remaining work

- The model's labels remain synthetic authorization-oracle labels. High
  selective scores on these probes do not establish attack detection.
- The V8 mapping is partial; API, temporary-file and export tools abstain.
- A grant-removal intervention abstained, and role/history/structural changes
  did not change the predicted class in the tested snapshot. More independent
  families and counterfactual runtime histories are needed before relying on
  V8 for behavioral generalization.
- AgentDojo and InjecAgent do not supply the per-agent capability grants
  required to score authorization correctness; those metrics remain
  unestimable. Their injection-content labels are not treated as authorization
  labels.
- V8 is advisory and optional. It cannot grant or deny by itself. Any desired
  fail-closed behavior on missing telemetry must be explicitly implemented in
  deterministic policy.
- All tools and side effects here are mocked. Identity federation, signed
  telemetry, distributed revocation, external side-effect atomicity and
  production load behavior remain out of scope.
