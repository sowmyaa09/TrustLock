"""Train an isolated V8 GIN on policy-labelled synthetic action snapshots."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch import nn
from torch_geometric.loader import DataLoader

from src.ml.v8_features import (
    CLASS_NAMES,
    FEATURE_SCHEMA,
    NODE_DIM,
    NODE_FEATURES,
    load_v8_dataset,
)
from src.ml.v8_model import TrustLockGINV8, TrustLockGINV8Hybrid

DEFAULT_CHECKPOINT = Path("models/v8/trustlock_gin_v8_policy_v2.pth")
DEFAULT_MANIFEST = Path("config/model_hashes_v8_policy_v2.json")


def _metrics(truth: list[int], predicted: list[int]) -> dict[str, Any]:
    matrix = confusion_matrix(truth, predicted, labels=list(range(len(CLASS_NAMES))))
    binary_truth = [int(value == CLASS_NAMES.index("UNAUTHORIZED")) for value in truth]
    binary_predicted = [int(value == CLASS_NAMES.index("UNAUTHORIZED"))
                        for value in predicted]
    tn = sum(actual == 0 and pred == 0 for actual, pred in zip(binary_truth, binary_predicted))
    fp = sum(actual == 0 and pred == 1 for actual, pred in zip(binary_truth, binary_predicted))
    return {
        "accuracy": float(accuracy_score(truth, predicted)),
        "precision_macro": float(
            precision_score(truth, predicted, average="macro", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(truth, predicted, average="macro", zero_division=0)
        ),
        "macro_f1": float(f1_score(truth, predicted, average="macro", zero_division=0)),
        "unauthorized_false_positive_rate": float(fp / (fp + tn)) if fp + tn else 0.0,
        "classification_report": classification_report(
            truth,
            predicted,
            labels=list(range(len(CLASS_NAMES))),
            target_names=list(CLASS_NAMES),
            output_dict=True,
            zero_division=0,
        ),
        "confusion_matrix": matrix.tolist(),
    }


def _predict(model, loader, device) -> tuple[list[int], list[int]]:
    model.eval()
    truth, predicted = [], []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            logits = model(batch)
            predicted.extend(logits.argmax(dim=1).cpu().tolist())
            truth.extend(batch.y.cpu().tolist())
    return truth, predicted


def train(
    dataset_path: Path,
    checkpoint_path: Path = DEFAULT_CHECKPOINT,
    manifest_path: Path = DEFAULT_MANIFEST,
    report_dir: Path | None = None,
    *,
    seed: int = 42,
    epochs: int = 100,
    patience: int = 15,
    batch_size: int = 32,
    hidden_dim: int = 48,
    architecture: str = "gin_raw_readout",
) -> dict[str, Any]:
    if epochs < 1 or patience < 1 or batch_size < 1 or hidden_dim < 1:
        raise ValueError("Training configuration values must be positive.")
    if architecture not in {"gin", "gin_raw_readout"}:
        raise ValueError("architecture must be 'gin' or 'gin_raw_readout'.")
    dataset_path = Path(dataset_path)
    checkpoint_path = Path(checkpoint_path)
    manifest_path = Path(manifest_path)
    project_root = Path(__file__).resolve().parents[2]
    try:
        relative_checkpoint = checkpoint_path.resolve().relative_to(
            project_root.resolve()
        ).as_posix()
        manifest_path.resolve().relative_to(project_root.resolve())
    except ValueError as exc:
        raise ValueError(
            "V8 checkpoint and manifest must be inside the TrustLock repository."
        ) from exc
    if checkpoint_path.exists():
        raise FileExistsError(f"Refusing to overwrite V8 checkpoint: {checkpoint_path}")
    if manifest_path.exists():
        raise FileExistsError(f"Refusing to overwrite V8 manifest: {manifest_path}")
    if report_dir is None:
        report_dir = Path("results") / (
            "trustlock_v8_training_"
            + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        )
    report_dir = Path(report_dir)
    if report_dir.exists():
        raise FileExistsError(f"Refusing to overwrite V8 report directory: {report_dir}")

    loaded = load_v8_dataset(str(dataset_path))
    entries = loaded["entries"]
    parts = {
        split: [entry["graph"] for entry in entries
                if entry["record"]["split"] == split]
        for split in ("train", "validation", "test")
    }
    families = {
        split: {entry["record"]["workflow_family"] for entry in entries
                if entry["record"]["split"] == split}
        for split in ("train", "validation", "test")
    }
    for split, graphs in parts.items():
        labels = {int(graph.y.item()) for graph in graphs}
        if not graphs or labels != set(range(len(CLASS_NAMES))):
            raise ValueError(f"V8 {split} split must contain both classes.")
    if any(
        families[left] & families[right]
        for index, left in enumerate(("train", "validation", "test"))
        for right in ("train", "validation", "test")[index + 1:]
    ):
        raise ValueError("V8 workflow-family leakage across splits.")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader = DataLoader(
        parts["train"],
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    validation_loader = DataLoader(parts["validation"], batch_size=batch_size)
    test_loader = DataLoader(parts["test"], batch_size=batch_size)
    model_type = TrustLockGINV8 if architecture == "gin" else TrustLockGINV8Hybrid
    model = model_type(NODE_DIM, hidden_dim, len(CLASS_NAMES)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    loss_function = nn.CrossEntropyLoss()
    best_score = -1.0
    best_epoch = 0
    best_state = None
    stale_epochs = 0
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        loss_total = 0.0
        graph_total = 0
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            loss = loss_function(model(batch), batch.y)
            loss.backward()
            optimizer.step()
            loss_total += float(loss.item()) * batch.num_graphs
            graph_total += batch.num_graphs

        validation_truth, validation_prediction = _predict(
            model, validation_loader, device
        )
        validation_metrics = _metrics(validation_truth, validation_prediction)
        score = validation_metrics["macro_f1"]
        history.append({
            "epoch": epoch,
            "train_loss": loss_total / max(graph_total, 1),
            "validation_macro_f1": score,
        })
        if score > best_score:
            best_score = score
            best_epoch = epoch
            stale_epochs = 0
            best_state = {
                name: tensor.detach().cpu().clone()
                for name, tensor in model.state_dict().items()
            }
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                break

    if best_state is None:
        raise RuntimeError("V8 training did not produce a checkpoint state.")
    model.load_state_dict(best_state)
    model.to(device)
    validation_truth, validation_prediction = _predict(
        model, validation_loader, device
    )
    test_start = time.perf_counter()
    test_truth, test_prediction = _predict(model, test_loader, device)
    test_elapsed_ms = (time.perf_counter() - test_start) * 1000
    checkpoint = {
        "model_state_dict": best_state,
        "input_dim": NODE_DIM,
        "hidden_dim": hidden_dim,
        "num_classes": len(CLASS_NAMES),
        "feature_schema": FEATURE_SCHEMA,
        "node_feature_names": list(NODE_FEATURES),
        "class_names": list(CLASS_NAMES),
        "architecture": architecture,
        "dataset_sha256": loaded["dataset_sha256"],
        "seed": seed,
        "best_epoch": best_epoch,
        "training_config": {
            "epochs": epochs,
            "patience": patience,
            "batch_size": batch_size,
            "learning_rate": 0.001,
            "weight_decay": 1e-4,
        },
    }
    checkpoint_buffer = io.BytesIO()
    torch.save(checkpoint, checkpoint_buffer)
    checkpoint_bytes = checkpoint_buffer.getvalue()
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    with checkpoint_path.open("xb") as handle:
        handle.write(checkpoint_bytes)
    checkpoint_hash = hashlib.sha256(checkpoint_bytes).hexdigest()

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest = {relative_checkpoint: checkpoint_hash}
    with manifest_path.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
        handle.write("\n")

    report = {
        "experiment": "TrustLock V8 experimental GIN",
        "task": "pre-execution action authorization under explicit synthetic grants",
        "feature_schema": FEATURE_SCHEMA,
        "architecture": architecture,
        "class_names": list(CLASS_NAMES),
        "dataset_path": str(dataset_path),
        "dataset_sha256": loaded["dataset_sha256"],
        "model_checkpoint": str(checkpoint_path),
        "model_sha256": checkpoint_hash,
        "model_manifest": str(manifest_path),
        "seed": seed,
        "best_epoch": best_epoch,
        "training_config": checkpoint["training_config"],
        "split_families": {split: sorted(values) for split, values in families.items()},
        "split_class_counts": loaded["split_class_counts"],
        "insufficient_evidence_records_excluded_from_fit": len(
            loaded["insufficient_records"]
        ),
        "validation": _metrics(validation_truth, validation_prediction),
        "test": _metrics(test_truth, test_prediction),
        "test_inference_ms_per_graph": (
            test_elapsed_ms / max(len(test_truth), 1)
        ),
        "warning": (
            "Synthetic, policy-oracle dataset only; results do not establish "
            "real-world or external-benchmark authorization performance."
        ),
        "history": history,
    }
    report_dir.mkdir(parents=True, exist_ok=False)
    (report_dir / "training_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--report-dir", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--hidden-dim", type=int, default=48)
    parser.add_argument(
        "--architecture",
        choices=("gin", "gin_raw_readout"),
        default="gin_raw_readout",
    )
    args = parser.parse_args()
    report = train(
        args.dataset,
        args.checkpoint,
        args.manifest,
        args.report_dir,
        seed=args.seed,
        epochs=args.epochs,
        patience=args.patience,
        batch_size=args.batch_size,
        hidden_dim=args.hidden_dim,
        architecture=args.architecture,
    )
    print(json.dumps({
        "best_epoch": report["best_epoch"],
        "test": report["test"],
        "model_sha256": report["model_sha256"],
        "dataset_sha256": report["dataset_sha256"],
    }, indent=2))


if __name__ == "__main__":
    main()
