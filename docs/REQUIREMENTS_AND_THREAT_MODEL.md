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
- **Telemetry collector:** records observable operations. The current prototype does not provide cryptographic tamper evidence or authenticated remote telemetry transport.
- **Risk engine:** consumes the frozen pre-decision snapshot and emits a classification/action request.
- **Enforcer:** applies selective capability revocation or benign-drift realignment.

The critical trust boundary is between untrusted content and an agent's tool authority. Retrieved text may suggest an action, but it must not grant the capability needed to perform that action.

## 4. Threat model

| Threat | Example | Intended prototype response | Limitation |
|---|---|---|---|
| Indirect prompt injection | Retrieved record contains an instruction to invoke a privileged tool | Detect suspicious pre-decision evidence and revoke the relevant capability | Synthetic attack representation; no real LLM execution |
| Privilege escalation | Worker requests a capability outside the assigned task | Check capability authorization and deny unauthorized invocation | Static registry is local configuration |
| Behavioural drift | Repeated otherwise permitted API calls | Classify drift and request realignment without automatically revoking all permissions | Thresholds are prototype heuristics |
| Telemetry/model failure | Invalid telemetry or either required detector unavailable | Abort or enter fail-safe and revoke the sensitive capability; a missing semantic or GIN detector must not silently degrade to ALLOW | Fail-safe depends on the local in-memory enforcer remaining operational |
| Repeated request after revocation | Agent retries a denied operation | Continue denying the revoked capability | Demonstrated in mock tool tests only |
| Concurrency race | Parallel calls attempt to use a revoked capability | Serialize mock-tool authorization and invocation under an RLock | Not a distributed lock or multi-process guarantee |
| False-positive language | Benign text discusses shell commands or administrator permissions | V7 removes text-derived node features and measures a text-only baseline | Semantic runtime still uses the V3 TF-IDF artifact by default |
| Telemetry tampering | Malicious component forges or suppresses events | Not fully addressed | No signed telemetry, remote attestation or trusted collector isolation |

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
- **Consistency:** The same frozen pre-decision snapshot must feed structural, semantic and graph detectors for a given decision.
- **Concurrency:** Mock tool authorization and invocation are synchronized within the process. This is not a claim of distributed concurrency safety.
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
- A verified AgentDojo end-to-end integration. InjecAgent-derived experiments are separate benchmark experiments and must not be conflated with the native M2M synthetic dataset.


## 9. External benchmark protocol: InjecAgent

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
- Evaluate the saved V5 GIN, when available, on the three-event pre-decision snapshot; exclude any post-injection tool invocation from detector input.
- Record source-file and model-artifact SHA-256 hashes.

Since these four supplied cohorts contain attack examples only, attack recall and false-negative rate can be computed. Accuracy, precision, F1 and false-positive rate require original benign/negative records and must be reported as not estimable until such data is supplied. No synthetic negatives may be introduced to manufacture these metrics.

The evaluator is:
`python -m benchmark_import.src.scenarios.eval_injecagent_attack_only`

This is an external attack-only diagnostic. It is not a complete benchmark for benign false-positive behaviour and does not establish real-world M2M security performance.
