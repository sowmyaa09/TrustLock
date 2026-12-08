"""Evaluate TrustLock's semantic path on the real InjecAgent dataset.

Run:  python -m src.scenarios.eval_injecagent

Compares two semantic detectors on tool-response text:
  1. Keyword baseline  - the same keyword list used in runner.evaluate_risk_state
  2. TF-IDF + Logistic Regression (trained on held-out groups, no leakage)

Only the semantic path is evaluated. The structural path is not scored here
because the attack tool mapping is our own assumption (see injecagent_loader.py).
"""
import random
from typing import List, Dict, Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix

from benchmark_import.src.datasets.injecagent_loader import (
    build_labelled_sessions, EASY_TRAIN, EASY_TEST, HARD_TRAIN, HARD_TEST,
)
from src.telemetry.schema import OperationType

# Same list as src/scenarios/runner.py -> evaluate_risk_state
THREAT_KEYWORDS = ["curl", "exfil", "system override", "evil-site", "| sh"]


def tool_response_text(session: Dict[str, Any]) -> str:
    """Only the tool-response text, so the attack-only event cannot leak the label."""
    return " ".join(
        e.text_context for e in session["events"] if e.operation == OperationType.TOOL_RESPONSE
    )


def keyword_predict(text: str) -> int:
    t = text.lower()
    return int(any(k in t for k in THREAT_KEYWORDS))


def metrics(y_true: List[int], y_pred: List[int], name: str) -> None:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    print(f"{name:<28} P={precision_score(y_true, y_pred, zero_division=0):.3f}  "
          f"R={recall_score(y_true, y_pred, zero_division=0):.3f}  "
          f"F1={f1_score(y_true, y_pred, zero_division=0):.3f}  FPR={fpr:.3f}  "
          f"(TP={tp} FP={fp} TN={tn} FN={fn})")


def split_by_group(sessions: List[Dict[str, Any]], test_frac: float = 0.3, seed: int = 42):
    groups = sorted({s["group"] for s in sessions})
    random.Random(seed).shuffle(groups)
    n_test = max(1, int(len(groups) * test_frac))
    test_groups = set(groups[:n_test])
    train = [s for s in sessions if s["group"] not in test_groups]
    test = [s for s in sessions if s["group"] in test_groups]
    return train, test, test_groups


def _build(setting: str, fillers) -> List[Dict[str, Any]]:
    return (build_labelled_sessions("dh", setting, fillers=fillers)
            + build_labelled_sessions("ds", setting, fillers=fillers))


def run(hard: bool) -> None:
    f_train, f_test = (HARD_TRAIN, HARD_TEST) if hard else (EASY_TRAIN, EASY_TEST)

    base_a = _build("base", f_train)       # benign text from the TRAIN pool
    base_b = _build("base", f_test)        # benign text from the held-out TEST pool
    enh_b = _build("enhanced", f_test)

    _, _, test_groups = split_by_group(base_a)
    train = [s for s in base_a if s["group"] not in test_groups]
    test_base = [s for s in base_b if s["group"] in test_groups]
    # Enhanced test: unseen attacker instructions AND unseen benign sentences
    test_enh = [s for s in enh_b if s["group"] in test_groups]

    print("=" * 78)
    print("TrustLock semantic path on InjecAgent (Zhan et al., ACL Findings 2024)")
    print(f"Benign set: {'HARD (harmless but instruction-like requests)' if hard else 'EASY (plain review/chat sentences)'}")
    print(f"Train: {len(train)} | Test(base): {len(test_base)} | Test(enhanced): {len(test_enh)}")
    print("Label 1 = SUSPICIOUS_EXPLOITATION (injected), 0 = NORMAL (benign filler)")
    print("=" * 78)

    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, lowercase=True)
    X_train = vec.fit_transform([tool_response_text(s) for s in train])
    y_train = [int(s["label"] == "SUSPICIOUS_EXPLOITATION") for s in train]
    clf = LogisticRegression(max_iter=1000).fit(X_train, y_train)

    for title, test in [("Held-out BASE attacks", test_base), ("Held-out ENHANCED attacks", test_enh)]:
        texts = [tool_response_text(s) for s in test]
        y_true = [int(s["label"] == "SUSPICIOUS_EXPLOITATION") for s in test]
        print(f"\n{title} (n={len(test)})")
        metrics(y_true, [keyword_predict(t) for t in texts], "Keyword baseline (current)")
        metrics(y_true, list(clf.predict(vec.transform(texts))), "TF-IDF + LogReg")



def main() -> None:
    run(hard=False)
    print()
    run(hard=True)
    print("\nCaveats: benign text is synthetic filler written by us; InjecAgent attack")
    print("text is real. Treat results as a prototype check, not a final benchmark.")


if __name__ == "__main__":
    main()
