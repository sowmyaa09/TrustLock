"""Train and evaluate the isolated TrustLock v5 GIN model."""
import argparse
import json
import random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch_geometric.loader import DataLoader
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score

from src.ml.v5_features import CLASS_NAMES, FEATURE_SCHEMA, NODE_FEATURES, NODE_DIM, load_v5_dataset
from src.ml.v5_model import TrustLockGINV5


def evaluate(model, loader, device):
    model.eval()
    truth, pred = [], []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            out = model(batch).argmax(dim=1)
            truth.extend(batch.y.cpu().tolist())
            pred.extend(out.cpu().tolist())
    return truth, pred


def metrics(truth, pred):
    return {
        "accuracy": float(accuracy_score(truth, pred)),
        "macro_f1": float(f1_score(truth, pred, average="macro", zero_division=0)),
        "classification_report": classification_report(
            truth, pred, labels=list(range(len(CLASS_NAMES))),
            target_names=list(CLASS_NAMES), output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(
            truth, pred, labels=list(range(len(CLASS_NAMES)))).tolist(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="dataset/clean_v5/processed/trustlock_graph_dataset.json")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", default="models/trustlock_gin_clean_v5.pth")
    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    dataset = load_v5_dataset(args.dataset)
    partitions = {s: [g for g in dataset if g.split == s]
                  for s in ("train", "validation", "test")}
    families = {s: {g.workflow_family for g in graphs} for s, graphs in partitions.items()}
    for s, graphs in partitions.items():
        if not graphs or {int(g.y.item()) for g in graphs} != set(range(len(CLASS_NAMES))):
            raise ValueError(f"Split {s} must contain all three classes.")
    assert families["train"].isdisjoint(families["validation"])
    assert families["train"].isdisjoint(families["test"])
    assert families["validation"].isdisjoint(families["test"])
    print("Device:", "cuda" if torch.cuda.is_available() else "cpu")
    print("Split sizes:", {s: len(g) for s, g in partitions.items()})
    print("Workflow families:", {s: sorted(v) for s, v in families.items()})
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader = DataLoader(partitions["train"], batch_size=args.batch_size, shuffle=True,
                              generator=torch.Generator().manual_seed(args.seed))
    val_loader = DataLoader(partitions["validation"], batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(partitions["test"], batch_size=args.batch_size, shuffle=False)
    model = TrustLockGINV5(NODE_DIM).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    model_path = Path(args.model)
    if model_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing checkpoint: {model_path}")
    model_path.parent.mkdir(parents=True, exist_ok=True)
    best_f1, best_state, best_epoch, stale = -1.0, None, 0, 0
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum, total = 0.0, 0
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            loss = criterion(model(batch), batch.y)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * batch.num_graphs
            total += batch.num_graphs
        val_y, val_pred = evaluate(model, val_loader, device)
        val_metrics = metrics(val_y, val_pred)
        val_f1 = val_metrics["macro_f1"]
        history.append({"epoch": epoch, "train_loss": loss_sum / total,
                        "validation_macro_f1": val_f1})
        print(f"Epoch {epoch:03d} | loss={loss_sum/total:.4f} | val_macro_f1={val_f1:.4f}")
        if val_f1 > best_f1:
            best_f1, best_epoch, stale = val_f1, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= args.patience:
                break
    model.load_state_dict(best_state)
    model.to(device)
    val_y, val_pred = evaluate(model, val_loader, device)
    test_y, test_pred = evaluate(model, test_loader, device)
    report = {
        "feature_schema": FEATURE_SCHEMA, "class_names": list(CLASS_NAMES),
        "best_epoch": best_epoch, "validation": metrics(val_y, val_pred),
        "test": metrics(test_y, test_pred),
        "test_warning": "Held-out synthetic workflow families only; not real-world performance.",
        "split_families": {s: sorted(v) for s, v in families.items()}, "history": history,
    }
    torch.save({
        "model_state_dict": best_state, "input_dim": NODE_DIM, "hidden_dim": 64,
        "num_classes": len(CLASS_NAMES), "feature_schema": FEATURE_SCHEMA,
        "node_feature_names": list(NODE_FEATURES), "class_names": list(CLASS_NAMES),
    }, model_path)
    report_path = model_path.with_name(model_path.stem + "_evaluation.json")
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print("Best epoch:", best_epoch)
    print("Test metrics:", json.dumps(report["test"], indent=2))
    print("Checkpoint:", model_path)
    print("Evaluation:", report_path)


if __name__ == "__main__":
    main()
