# TrustLock Phase 1 Repository Audit Report

**Audit Date:** 2026-12-27
**Branch:** `work/trustlock-audit-v7` (HEAD `106f4b0`; `main` untouched)
**Environment:** Windows, Python 3.11.9 (`.venv`), PyTorch 2.15.0, PyG 2.8.1, scikit-learn 1.9.1, pydantic 2.14.4

---

## 1. Repository State & Structural Anomalies

1. **Nested Untracked Clone (`./TrustLock/`):**
   - An untracked nested repository exists inside the workspace root on branch `antigravity/trustlock-completion` (`20aa2df`), 27 files ahead of `work/trustlock-audit-v7` (`106f4b0`).
   - Preserved untouched per data-preservation rules; useful fixes were independently audited rather than blindly assumed complete.
2. **Existing Unit Tests Failing (`4 / 25` Failures):**
   - Running `.venv\Scripts\python.exe -m unittest discover -s tests -v` on the baseline `work/trustlock-audit-v7` working tree produced **21 passes, 4 failures** in `tests/test_risk_fusion.py`:
     - `test_high_structure_plus_semantic_alert_revokes` failed (`REALIGN_CONTEXT` instead of `REVOKE_CAPABILITY`) because `FusionPolicyTests.evaluate()` passed `text=""`, causing `RiskEngine.evaluate()` to mark `semantic_available = False`.
     - `test_two_ml_alerts_revoke` failed (`NORMAL` instead of `SUSPICIOUS_EXPLOITATION`) for the same empty-text reason.
     - `test_single_available_semantic_alert_does_not_revoke` failed (`SUSPICIOUS_EXPLOITATION` via `FAIL_SAFE` instead of `NORMAL`) for the same empty-text reason, AND because `engine.py` did not fail-safe on single-detector degradation.
     - `test_high_structure_without_support_is_not_enough` failed (`BENIGN_DRIFT` instead of `NORMAL`) because `structural_score=0.95 >= STRUCTURAL_DRIFT_THRESHOLD (0.25)`.

---

## 2. Core & Security Findings (Verified from Source)

| Area | File(s) | Verified Finding |
|---|---|---|
| Fail-safe degradation | `src/risk_engine/engine.py` | Only triggered `FAIL_SAFE` when *both* ML detectors were unavailable (`all_ml_unavailable`). If one ML detector failed or was missing, the engine could still return `NORMAL / ALLOW`. |
| Malformed score/telemetry handling | `src/risk_engine/engine.py` | Did not reject `NaN`, `inf`, out-of-range `structural_score`, `None`/`empty` `events`, or `NaN` ML confidences. `float("nan") >= 0.70` evaluates `False`, risking silent bypass. |
| Hard policy denial override | `src/risk_engine/engine.py` | If telemetry recorded a blocked/unauthorized `TOOL_INVOCATION` (`granted_capability=False`, `outcome=BLOCKED`, or static policy violation) without threat keywords, high-confidence `NORMAL` ML predictions could result in `NORMAL` or `BENIGN_DRIFT` instead of enforcing denial. |
| Checkpoint integrity | `src/ml/inference*.py`, `src/risk_engine/engine.py` | GIN loaders checked `weights_only=True` and schema keys, but did not verify finite weights or SHA-256 hashes; TF-IDF `joblib.load()` did not validate artifact structure, classes, or hashes. |
| Capability tools & restoration | `src/simulator/tools.py`, `config/capabilities.json` | `capabilities.json` maps 6 tools (`write_temporary_file`, `exfiltrate_data`, plus 4 core tools), but `MockTools` only implemented 4 tools and `restore_capability()` hardcoded a 4-tool tuple. |
| Delegation restriction | `src/simulator/agents.py`, `src/authorization/policy.py` | `PlannerAgent.delegate_to_worker_a/b` logged `granted_capability=True` unconditionally without consulting `AuthorizationManager` or checking delegation/target capability bounds. |
| Enforcer package | `src/enforcer/__init__.py` | Stub file only (1 docstring line); enforcement logic was split inline across `MockTools` and `ScenarioRunner`. |
| Dashboard mismatch | `src/dashboard/backend_adapter.py`, `app.py` | Hardcoded `trustlock_gin_clean_v4_11d.pth` instead of reading the active runtime GIN version (`v5` by default). |
| V7 pipeline state | `dataset/clean_v7/`, `models/trustlock_gin_clean_v7.pth` | Neither `dataset/clean_v7` nor `models/trustlock_gin_clean_v7.pth` existed yet in the outer workspace; `audit_v7.py` lacked the capability-counter shortcut probe. |
| Benchmark protocol | `benchmark_import/src/datasets/injecagent_loader.py`, `eval_trustlock_models.py` | Existing `injecagent_loader.py` generated synthetic benign fillers (`BENIGN_FILLERS`, `BENIGN_HARD_FILLERS`), violating original-benchmark-only evaluation rules. Meanwhile, `benchmark_import/agentdojo/runs/` contains real benign and attack execution traces that had not been integrated. |
| Test coverage | `tests/` | Outer `tests/` had 5 files (25 unit tests); lacked full TC01–TC10 coverage, exploit/bypass security tests, model integrity tests, and end-to-end runtime verification. |
| README claims | `README.md` | Sections 3.6/4/6/7 conflicted with the V5 default runtime and lacked verified benchmark provenance/hashes, latency/memory measurements, and completed V7 status. |
