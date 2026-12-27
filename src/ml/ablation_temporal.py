import copy
import random
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

from torch.optim import Adam
from torch_geometric.loader import DataLoader
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

from src.ml.dataset import load_graph_dataset
from src.ml.gin_model import TrustLockGIN

SEED = 42
EPOCHS = 50
BATCH_SIZE = 16
LEARNING_RATE = 0.001

CLASS_NAMES = [
    "NORMAL",
    "BENIGN_DRIFT",
    "SUSPICIOUS_EXPLOITATION",
]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def run_experiment(dataset, train_indices, test_indices, input_dim, name):
    set_seed(SEED)

    # Clone graphs so feature removal cannot affect the original dataset.
    train_data = []
    test_data = []

    for index in train_indices:
        graph = copy.deepcopy(dataset[index])
        graph.x = graph.x[:, :input_dim].clone()
        train_data.append(graph)

    for index in test_indices:
        graph = copy.deepcopy(dataset[index])
        graph.x = graph.x[:, :input_dim].clone()
        test_data.append(graph)

    train_loader = DataLoader(
        train_data, batch_size=BATCH_SIZE, shuffle=True
    )
    test_loader = DataLoader(
        test_data, batch_size=BATCH_SIZE, shuffle=False
    )

    model = TrustLockGIN(
        input_dim=input_dim,
        hidden_dim=64,
        num_classes=3,
    ).to(device)

    optimizer = Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=1e-4,
    )

    criterion = nn.CrossEntropyLoss()

    print(f"\nTraining {name} with {input_dim} features")

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0

        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()

            output = model(batch)
            labels = batch.y.view(-1)

            loss = criterion(output, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * batch.num_graphs

        if epoch == 1 or epoch % 10 == 0:
            print(
                f"{name} | Epoch {epoch}/{EPOCHS} "
                f"| Loss: {total_loss / len(train_data):.4f}"
            )

    model.eval()
    predictions = []
    actual = []

    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to(device)
            output = model(batch)

            predictions.extend(output.argmax(dim=1).cpu().tolist())
            actual.extend(batch.y.view(-1).cpu().tolist())

    accuracy = accuracy_score(actual, predictions)
    macro_f1 = f1_score(
        actual,
        predictions,
        labels=[0, 1, 2],
        average="macro",
        zero_division=0,
    )

    matrix = confusion_matrix(actual, predictions, labels=[0, 1, 2])

    print(f"\n{name} RESULTS")
    print("Accuracy:", round(accuracy, 4))
    print("Macro F1:", round(macro_f1, 4))
    print("Confusion matrix:\n", matrix)

    for index, class_name in enumerate(CLASS_NAMES):
        tp = matrix[index, index]
        fn = matrix[index, :].sum() - tp
        fp = matrix[:, index].sum() - tp

        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        class_f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0.0
        )

        print(
            f"{class_name}: "
            f"Precision={precision:.3f}, "
            f"Recall={recall:.3f}, "
            f"F1={class_f1:.3f}"
        )

        checkpoint_path = None

    if input_dim == 11:
        checkpoint_path = "models/trustlock_gin_clean_v4_11d.pth"

        Path("models").mkdir(parents=True, exist_ok=True)

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "input_dim": 11,
                "hidden_dim": 64,
                "num_classes": 3,
                "epochs": EPOCHS,
                "dataset": "clean_v4",
                "graph_snapshot": "PRE_DECISION",
                "accuracy": accuracy,
                "macro_f1": macro_f1,
                "feature_selection": "first_11_excluding_temporal_interval",
                "seed": SEED,
            },
            checkpoint_path,
        )

        print(f"\n11D GIN checkpoint saved: {checkpoint_path}")

    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "confusion_matrix": matrix.tolist(),
        "checkpoint": checkpoint_path,
    }


def main():
    set_seed(SEED)

    dataset = load_graph_dataset(
        "dataset/clean_v4/processed/trustlock_graph_dataset.json"
    )

    labels = [int(graph.y.item()) for graph in dataset]
    groups = [int(graph.variation_index) for graph in dataset]

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=SEED,
    )

    train_indices, test_indices = next(
        splitter.split(dataset, labels, groups)
    )

    train_groups = {groups[i] for i in train_indices}
    test_groups = {groups[i] for i in test_indices}

    assert train_groups.isdisjoint(test_groups)

    print("Device:", device)
    print("Total graphs:", len(dataset))
    print("Training graphs:", len(train_indices))
    print("Testing graphs:", len(test_indices))
    print("Training groups:", len(train_groups))
    print("Testing groups:", len(test_groups))

    result_12 = run_experiment(
        dataset, train_indices, test_indices, 12,
        "A: ALL FEATURES"
    )

    result_11 = run_experiment(
        dataset, train_indices, test_indices, 11,
        "B: WITHOUT TEMPORAL FEATURE"
    )

    print("\n========== ABLATION COMPARISON ==========")
    print("12 features | Accuracy:", round(result_12["accuracy"], 4))
    print("11 features | Accuracy:", round(result_11["accuracy"], 4))
    print("12 features | Macro F1:", round(result_12["macro_f1"], 4))
    print("11 features | Macro F1:", round(result_11["macro_f1"], 4))


if __name__ == "__main__":
    main()
