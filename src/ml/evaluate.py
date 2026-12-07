
"""Evaluate the trained TrustLock GIN model."""

import torch
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
from torch_geometric.loader import DataLoader

from src.ml.dataset import load_graph_dataset
from src.ml.gin_model import TrustLockGIN


def evaluate():

    torch.manual_seed(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    dataset = load_graph_dataset()

    _, test_data = train_test_split(
        dataset,
        test_size=0.2,
        random_state=42,
        stratify=[int(graph.y.item()) for graph in dataset]
    )

    test_loader = DataLoader(
        test_data,
        batch_size=16,
        shuffle=False
    )

    checkpoint = torch.load(
        "models/trustlock_gin.pth",
        map_location=device,
        weights_only=True
    )

    model = TrustLockGIN(
        input_dim=checkpoint["input_dim"],
        hidden_dim=checkpoint["hidden_dim"],
        num_classes=checkpoint["num_classes"]
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    all_predictions = []
    all_labels = []

    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to(device)

            output = model(batch)
            predictions = output.argmax(dim=1)

            all_predictions.extend(
                predictions.cpu().tolist()
            )

            all_labels.extend(
                batch.y.view(-1).cpu().tolist()
            )

    class_names = [
        "NORMAL",
        "BENIGN_DRIFT",
        "SUSPICIOUS_EXPLOITATION"
    ]

    print("\n========== TRUSTLOCK GIN EVALUATION ==========")

    print("Test samples:", len(test_data))

    print(
        "Accuracy:",
        round(accuracy_score(all_labels, all_predictions) * 100, 2),
        "%"
    )

    print("\nClassification Report:\n")

    print(
        classification_report(
            all_labels,
            all_predictions,
            labels=[0, 1, 2],
            target_names=class_names,
            zero_division=0
        )
    )

    print("Confusion Matrix:\n")

    print(
        confusion_matrix(
            all_labels,
            all_predictions,
            labels=[0, 1, 2]
        )
    )


if __name__ == "__main__":
    evaluate()
