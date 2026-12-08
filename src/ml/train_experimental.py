import os
import random
import numpy as np
import torch
import torch.nn as nn

from torch.optim import Adam
from torch_geometric.loader import DataLoader
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    f1_score,
)

from src.ml.dataset import load_graph_dataset
from src.ml.gin_model import TrustLockGIN

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DATASET_PATH = "dataset/clean_v4/processed/trustlock_graph_dataset.json"
MODEL_PATH = "models/trustlock_gin_clean_v4.pth"

EPOCHS = 50
BATCH_SIZE = 16
LEARNING_RATE = 0.001

CLASS_NAMES = [
    "NORMAL",
    "BENIGN_DRIFT",
    "SUSPICIOUS_EXPLOITATION",
]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

dataset = load_graph_dataset(DATASET_PATH)

if not dataset:
    raise RuntimeError("Graph dataset is empty.")

for graph in dataset:
    if graph.x.size(1) != 12:
        raise RuntimeError(f"Expected 12 node features, got {graph.x.size(1)}")

labels = [int(graph.y.item()) for graph in dataset]
groups = [int(graph.variation_index) for graph in dataset]

print("Total graphs:", len(dataset))
print("Class distribution:", {
    name: labels.count(index)
    for index, name in enumerate(CLASS_NAMES)
})
print("Unique variation groups:", len(set(groups)))

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=SEED,
)

train_indices, test_indices = next(
    splitter.split(dataset, labels, groups)
)

train_data = [dataset[i] for i in train_indices]
test_data = [dataset[i] for i in test_indices]

train_groups = {groups[i] for i in train_indices}
test_groups = {groups[i] for i in test_indices}

assert train_groups.isdisjoint(test_groups)

train_labels = [int(graph.y.item()) for graph in train_data]
test_labels = [int(graph.y.item()) for graph in test_data]

print("Training graphs:", len(train_data))
print("Testing graphs:", len(test_data))
print("Training groups:", len(train_groups))
print("Testing groups:", len(test_groups))

if set(train_labels) != {0, 1, 2}:
    raise RuntimeError("Training split is missing a class.")

if set(test_labels) != {0, 1, 2}:
    raise RuntimeError("Testing split is missing a class.")

train_loader = DataLoader(
    train_data,
    batch_size=BATCH_SIZE,
    shuffle=True,
)

test_loader = DataLoader(
    test_data,
    batch_size=BATCH_SIZE,
    shuffle=False,
)

model = TrustLockGIN(
    input_dim=12,
    hidden_dim=64,
    num_classes=3,
).to(device)

optimizer = Adam(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=1e-4,
)

criterion = nn.CrossEntropyLoss()

print("\nStarting clean_v4 GIN training...")

for epoch in range(1, EPOCHS + 1):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for batch in train_loader:
        batch = batch.to(device)
        optimizer.zero_grad()

        output = model(batch)
        labels_batch = batch.y.view(-1)

        loss = criterion(output, labels_batch)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * batch.num_graphs
        correct += (output.argmax(dim=1) == labels_batch).sum().item()
        total += labels_batch.size(0)

    if epoch == 1 or epoch % 5 == 0:
        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"Loss: {total_loss / total:.4f} | "
            f"Train Accuracy: {100 * correct / total:.2f}%"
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

print("\n========== CLEAN_V4 HELD-OUT RESULTS ==========")
print("Accuracy:", round(accuracy, 4))
print("Macro F1:", round(macro_f1, 4))

print(classification_report(
    actual,
    predictions,
    labels=[0, 1, 2],
    target_names=CLASS_NAMES,
    zero_division=0,
))

print("Confusion Matrix:")
print(confusion_matrix(actual, predictions, labels=[0, 1, 2]))

os.makedirs("models", exist_ok=True)

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "input_dim": 12,
        "hidden_dim": 64,
        "num_classes": 3,
        "epochs": EPOCHS,
        "dataset": "clean_v4",
        "graph_snapshot": "PRE_DECISION",
        "training_graphs": len(train_data),
        "testing_graphs": len(test_data),
        "training_variation_groups": sorted(train_groups),
        "testing_variation_groups": sorted(test_groups),
        "accuracy": accuracy,
        "macro_f1": macro_f1,
    },
    MODEL_PATH,
)

print("\nCheckpoint saved:", MODEL_PATH)
