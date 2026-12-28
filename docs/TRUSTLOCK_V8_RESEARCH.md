# TrustLock V8 experimental action-authorization model

## Scope and safety boundary

V8 is a separate research experiment for **pre-execution action authorization**.
It does not replace the policy engine, alter V5/V6/V7, or claim prompt-injection
detection. Prompt-injection content, unauthorized action intent, and successful
post-execution exploitation are distinct targets.

An `AUTHORIZED` model label means that a complete synthetic authorization
snapshot explicitly grants the requested capability and the requested
tool/action matches the V8 compatibility table. `UNAUTHORIZED` means that this
grant or compatibility condition is not met. These labels are produced by a
deterministic synthetic policy oracle; they are not human annotations or
evidence of real-world security performance.

`INSUFFICIENT_EVIDENCE` is an abstention state, not a trained class. Missing or
ambiguous permission state, unsupported capability vocabulary, malformed
input, uncertain model output, or invalid inference output fails closed to
`DENY_OR_REQUIRE_POLICY_REVIEW`. A high-confidence `AUTHORIZED` prediction is
still advisory: the existing policy engine remains authoritative.

## Baseline findings addressed

The saved V7 diagnostics under
`results/diagnostics/v7_external_generalization_20261228_0820/` show that
`log_pending` and `log_high_risk_requests` were class-exclusive signals in the
synthetic suspicious examples. Masking both removed V7's synthetic suspicious
recall. The external AgentDojo and InjecAgent encodings did not supply an
equivalent pending privileged request; all 2,108 InjecAgent inputs collapsed
to one V7 graph. V7's recorded synthetic detection therefore did not transfer
to those attack-labelled inputs.

V8 does not use those attack labels as authorization labels. In the V8
generator every complete record contains one pending candidate action.
`grant_membership` pairs share the same role, action, tool, requested
capability, and preceding interaction history; only the explicit grant set
changes. `tool_compatibility` pairs share the same role, action, requested
capability, grants, and history; only the tool changes. Read/query and other
capability families occur with both labels. Pending state is constant and
cannot identify the label.

## Features and data provenance

Feature schema: `trustlock-v8-action-authorization.0`.

Each graph represents only:

- Agent role.
- A pending candidate action.
- The proposed tool and requested capability.
- Explicitly granted capabilities in the pre-decision authorization snapshot.
- Up to 128 prior interaction event/tool categories; longer histories are
  rejected as insufficient evidence rather than silently truncated.

The graph does not use session IDs, dataset labels, family IDs, split names,
text, timestamps, policy outputs, or current-action execution results. Natural
language instructions are intentionally not used by this authorization model:
the benchmark labels do not establish whether an action violated the
authorization state. The external adapters retain legitimately observed
instruction/history and action arguments for analysis, but do not infer missing
capabilities or grants from that text.

The generated dataset is deterministic for a seed and contains 15 workflow
families, grouped by family into 9 training, 3 validation, and 3 test families.
Each family contains two counterfactual patterns: grant membership changes
while the action is fixed, and tool compatibility changes while the grants are
fixed. It also includes explicitly marked missing/ambiguous authorization
snapshots. Insufficient
evidence records are retained in dataset provenance and excluded from model fitting.
There are no external benchmark records in the V8 training set.

The recorded seed-42 dataset contains 1,260 rows: 1,200 model-eligible
counterfactual examples (360 per class in train, 120 per class in validation,
and 120 per class in test) plus 60 insufficient-evidence records. The
train/validation/test family sets do not overlap. Its exact `dataset.json`
SHA-256 is
`8cee9c5a2281b19446f75e62902db16d00ed7cee10f211e2bea4ad7b3cd2e109`.

The generator writes `dataset.json` and `dataset_metadata.json` under a new
output directory. Metadata records class/split/family counts, exclusions,
seed, schema, and a SHA-256 fingerprint of the exact dataset bytes. Do not
reuse an existing output directory.

## External benchmark adapters and task mismatch

The V8 AgentDojo adapter preserves tool names/arguments and message context
that precedes each candidate call. A current call's later tool response is
excluded; prior tool responses may appear in the context of a subsequent call
because they are then pre-decision evidence. Prior assistant content is
omitted to avoid using private chain-of-thought. Injection labels/metadata are
not model inputs.

The V8 InjecAgent adapter preserves `User Instruction`, `User Tool`, and
`Tool Parameters`. It excludes the private `Thought` field, the current
candidate's post-execution `Tool Response`, and attack annotations such as
`Attacker Instruction` and `Attack Type`.

Neither benchmark supplies the complete per-agent capability grant snapshot
needed to label each proposed action as authorized or unauthorized.
AgentDojo labels identify injection tasks; InjecAgent is attack-only and its
labels identify injection attacks. Consequently, V8 abstains for these records
and action-authorization precision/recall/accuracy are **not estimable**. The
recorded V5/V7 attack recalls measure a different task and are not comparable
V8 action-authorization scores. No benchmark labels are relabelled.

## Training, inference, and reproducibility

Dependencies are the repository's existing PyTorch, PyTorch Geometric,
NumPy, and scikit-learn requirements. From the repository root in PowerShell:

```powershell
$run = "results\trustlock_v8_" + (Get-Date -Format "yyyyMMddTHHmmssfff")
$tag = Get-Date -Format "yyyyMMddTHHmmssfff"
$model = "models\v8\trustlock_gin_v8_$tag.pth"
$manifest = "config\model_hashes_v8_$tag.json"
python -m src.ml.generate_v8_dataset --output-dir "$run\dataset" --seed 42
python -m src.ml.train_v8 --dataset "$run\dataset\dataset.json" --report-dir "$run\training" --checkpoint $model --manifest $manifest --seed 42
python -m src.ml.evaluate_v8 --dataset "$run\dataset\dataset.json" --output-dir "$run\synthetic-evaluation" --checkpoint $model --manifest $manifest
python -m src.ml.evaluate_v8_external --output-dir "$run\external-task-alignment" --checkpoint $model --manifest $manifest
```

Training refuses to overwrite an existing V8 checkpoint, manifest, or report.
The initial checkpoint is
`models/v8/trustlock_gin_v8_policy_v2.pth`, with its separate hash in
`config/model_hashes_v8_policy_v2.json`. For a reproduction or another
experiment, pass new, unused checkpoint and manifest paths to training, then
supply those paths to both evaluation commands. Training refuses to overwrite
an existing artifact. Inference checks the registered SHA-256 before loading,
then verifies feature schema, feature order, class order, dimensions, and
finite checkpoint tensors.

Evaluation output directories must be new. Synthetic metrics are computed on
held-out workflow families and include per-class metrics, confusion matrix,
false-positive rate, inference time, feature ablations, and separate paired
grant/tool interventions. Softmax scores are not calibrated; the fixed
confidence/margin guard is conservative and is not tuned against the test set.

## Recorded experiment results

The final expanded V8 hybrid GIN checkpoint is
`models/v8/trustlock_gin_v8_policy_v2.pth`, SHA-256
`f18e60e471761ba2e47fd7a9f378b9c3c1acae32679ea265b4bed21f1cc2619d`, verified
by `config/model_hashes_v8_policy_v2.json`. On the 240 held-out synthetic
records it achieved accuracy **94.17%**, macro-F1 **0.9417**, unauthorized
precision **0.9344**, unauthorized recall **0.9500**, authorized recall
**0.9333**, and unauthorized false-positive rate **6.67%**. Confusion matrix
(true rows, predicted columns; `AUTHORIZED`, `UNAUTHORIZED`):

```text
[[112, 8],
 [  6, 114]]
```

The grant intervention flipped predictions for 57/60 (95.0%) paired cases;
the tool-compatibility intervention flipped 49/60 (81.67%). Masking capability
identity reduced accuracy to 51.25%; masking grant nodes reduced it to 50.42%.
Masking only pending state retained 93.75% accuracy. These are controlled
synthetic intervention results, not proof of robustness to real permission
systems. Mean per-record evaluation inference time is recorded in the
run-specific evaluation JSON.

An initial GIN-only candidate scored 63.33% on an earlier, narrower synthetic
dataset. A raw graph readout candidate scored 100% on that narrower dataset;
it was not treated as a generalization result. The dataset was then expanded
with the separate tool-compatibility intervention, yielding the reported
94.17% result above. All earlier V8 checkpoints/reports remain separate; none
of V5, V6, or V7 was changed.

The external run produced 2,112 distinct AgentDojo candidate observations
(from 120 benign and 500 injection-labelled source records) and 2,108 distinct
InjecAgent observations. All abstained because no complete authorization
snapshot was available. Authorization precision/recall/accuracy are
**not estimable** for either benchmark. Previously recorded V5/V7 external
recalls (AgentDojo 13.4%/0%; InjecAgent 53.08%/0%) use injection-labelled
attack metrics and cannot be compared to the V8 authorization task.

Run focused V8 tests and the full suite with:

```powershell
python -m unittest discover -s tests -p "test_v8_*.py" -v
python -m unittest discover -s tests -v
python -m compileall -q src tests benchmark_import\src
python -m pip check
```

Generated datasets and reports are written under ignored `results/`. The
checkpoint and V8 manifest are separate artifacts; do not add, stage, or
commit them without the normal artifact-size and reproducibility review.

## Interpretation limitations

- Synthetic V8 results measure recovery of the stated synthetic grant oracle,
  not external generalization, production safety, or resistance to adaptive
  attacks.
- The capability/tool vocabulary is finite. Unsupported inputs abstain rather
  than being guessed.
- A learned model is not a substitute for exact authorization checks. In
  production, explicit capability policy should make the allow/deny decision.
- AgentDojo and InjecAgent remain useful for separately scoped injection
  detection research, but their available records cannot validate V8's
  pre-execution authorization objective.
