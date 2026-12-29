"""Train a separately versioned V7 GIN on clean_v7 only."""
import argparse
import json
import random
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch_geometric.loader import DataLoader
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from src.ml.audit_v7 import class_exclusive_high_risk_signal
from src.ml.v7_features import CLASS_NAMES, FEATURE_SCHEMA, NODE_FEATURES, NODE_DIM, load_v7_dataset
from src.ml.v7_model import TrustLockGINV7


def evaluate(model, loader, device):
    model.eval()
    truth, pred = [], []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            pred.extend(model(batch).argmax(dim=1).cpu().tolist())
            truth.extend(batch.y.cpu().tolist())
    return truth, pred


def metrics(y, p):
    matrix = confusion_matrix(y, p, labels=list(range(len(CLASS_NAMES))))
    # SUSPICIOUS_EXPLOITATION is the positive class for security-rate metrics.
    binary_y = [int(v == 2) for v in y]
    binary_p = [int(v == 2) for v in p]
    tn = sum(1 for a, b in zip(binary_y, binary_p) if a == 0 and b == 0)
    fp = sum(1 for a, b in zip(binary_y, binary_p) if a == 0 and b == 1)
    fn = sum(1 for a, b in zip(binary_y, binary_p) if a == 1 and b == 0)
    tp = sum(1 for a, b in zip(binary_y, binary_p) if a == 1 and b == 1)
    return {
        "accuracy": float(accuracy_score(y, p)),
        "macro_f1": float(f1_score(y, p, average="macro", zero_division=0)),
        "suspicious_false_positive_rate": float(fp / (fp + tn)) if fp + tn else 0.0,
        "suspicious_false_negative_rate": float(fn / (fn + tp)) if fn + tp else 0.0,
        "classification_report": classification_report(
            y, p, labels=list(range(len(CLASS_NAMES))),
            target_names=list(CLASS_NAMES), output_dict=True, zero_division=0),
        "confusion_matrix": matrix.tolist(),
    }


def shortcut_block_reason(audit):
    shortcut = audit.get("capability_counter_only_shortcut_probe", {})
    if "accuracy" not in shortcut:
        return "V7 audit is missing the capability-counter shortcut probe."
    shortcut_accuracy = float(shortcut["accuracy"])
    if shortcut_accuracy >= 0.80:
        return (
            "capability counters alone predict the held-out class at "
            f"{shortcut_accuracy:.3f}"
        )
    capability_profile = audit.get("capability_counter_profile_by_class", {})
    if not all(label in capability_profile for label in CLASS_NAMES):
        return "V7 audit is missing per-class capability-counter profiles."
    if class_exclusive_high_risk_signal(capability_profile):
        return "high-risk request presence is exclusive to one class"
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="dataset/clean_v7/processed/trustlock_graph_dataset.json")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", default="models/trustlock_gin_clean_v7.pth")
    parser.add_argument("--audit", default="results/v7_integrity_audit.json")
    args = parser.parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(args.seed)
    model_path = Path(args.model)
    if model_path not in (
        Path("models/trustlock_gin_clean_v7.pth"),
        Path("results/v7_shortcut_control/trustlock_gin_v7_control.pth"),
    ):
        raise ValueError("V7 trainer is restricted to the historical or controlled-experiment path.")
    if model_path.exists():
        raise FileExistsError(f"Refusing to overwrite {model_path}.")
    evaluation_path = model_path.with_name(model_path.stem + "_evaluation.json")
    if evaluation_path.exists():
        raise FileExistsError(f"Refusing to overwrite {evaluation_path}.")
    # Refuse to train if the audit finds either a highly predictive counter
    # baseline or a class-exclusive high-risk request signal.
    audit_path = Path(args.audit)
    if not audit_path.exists():
        raise FileNotFoundError(
            "V7 integrity audit is required before training: "
            "run python -m src.ml.audit_v7 first."
        )
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    graph_path = Path(args.dataset)
    current_digest = __import__("hashlib").sha256(graph_path.read_bytes()).hexdigest()
    if audit.get("graph_dataset_sha256") != current_digest:
        raise ValueError(
            "V7 audit does not match the current graph dataset. "
            "Regenerate the audit before training."
        )
    block_reason = shortcut_block_reason(audit)
    if block_reason:
        raise ValueError(
            f"V7 training blocked: {block_reason}. Revise the dataset design "
            "and regenerate its audit before training."
        )

    data = load_v7_dataset(args.dataset)
    parts = {s: [g for g in data if g.split == s]
             for s in ("train", "validation", "test")}
    families = {s: {g.workflow_family for g in rows} for s, rows in parts.items()}
    for s, rows in parts.items():
        if not rows or {int(g.y.item()) for g in rows} != set(range(3)):
            raise ValueError(f"{s} split must contain all classes.")
    if not (families["train"].isdisjoint(families["validation"]) and
            families["train"].isdisjoint(families["test"]) and
            families["validation"].isdisjoint(families["test"])):
        raise ValueError("Workflow-family leakage across splits.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader = DataLoader(parts["train"], batch_size=args.batch_size, shuffle=True,
                              generator=torch.Generator().manual_seed(args.seed))
    val_loader = DataLoader(parts["validation"], batch_size=args.batch_size)
    test_loader = DataLoader(parts["test"], batch_size=args.batch_size)
    model = TrustLockGINV7(NODE_DIM).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    best_f1, best_state, best_epoch, stale, history = -1, None, 0, 0, []
    for epoch in range(1, args.epochs + 1):
        model.train(); loss_sum = 0.0; total = 0
        for batch in train_loader:
            batch = batch.to(device); optimizer.zero_grad()
            loss = criterion(model(batch), batch.y); loss.backward(); optimizer.step()
            loss_sum += loss.item() * batch.num_graphs; total += batch.num_graphs
        vy, vp = evaluate(model, val_loader, device)
        score = metrics(vy, vp)["macro_f1"]
        history.append({"epoch": epoch, "train_loss": loss_sum / max(total, 1),
                        "validation_macro_f1": score})
        print(f"Epoch {epoch:03d} | loss={loss_sum/max(total,1):.4f} | val_macro_f1={score:.4f}")
        if score > best_f1:
            best_f1, best_epoch, stale = score, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= args.patience: break
    model.load_state_dict(best_state); model.to(device)
    vy, vp = evaluate(model, val_loader, device)
    test_start = time.perf_counter()
    ty, tp = evaluate(model, test_loader, device)
    test_elapsed_ms = (time.perf_counter() - test_start) * 1000
    report = {
        "experiment": "TrustLock V7 GIN", "feature_schema": FEATURE_SCHEMA,
        "class_names": list(CLASS_NAMES), "best_epoch": best_epoch,
        "validation": metrics(vy, vp), "test": metrics(ty, tp),
        "test_inference_ms_per_graph": test_elapsed_ms / max(len(ty), 1),
        "split_families": {s: sorted(v) for s, v in families.items()},
        "warning": "Synthetic held-out workflow families only; not real-world security performance.",
        "history": history,
    }
    model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state_dict": best_state, "input_dim": NODE_DIM, "hidden_dim": 64,
        "num_classes": len(CLASS_NAMES), "feature_schema": FEATURE_SCHEMA,
        "node_feature_names": list(NODE_FEATURES), "class_names": list(CLASS_NAMES),
    }, model_path)
    evaluation_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["test"], indent=2))


if __name__ == "__main__":
    main()
