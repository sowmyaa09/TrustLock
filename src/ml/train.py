
"""Train the TrustLock Graph Isomorphism Network."""

import os
import torch
import torch.nn as nn

from torch.optim import Adam
from torch_geometric.loader import DataLoader
from sklearn.model_selection import train_test_split

from src.ml.dataset import load_graph_dataset
from src.ml.gin_model import TrustLockGIN


def train():

    # Reproducibility
    torch.manual_seed(42)

    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # Load dataset
    dataset = load_graph_dataset()
    print("Total graphs:", len(dataset))

    # Train/test split
    train_data, test_data = train_test_split(
        dataset,
        test_size=0.2,
        random_state=42,
        stratify=[int(graph.y.item()) for graph in dataset]
    )

    print("Training graphs:", len(train_data))
    print("Testing graphs:", len(test_data))

    # Data loaders
    train_loader = DataLoader(
        train_data,
        batch_size=16,
        shuffle=True
    )

    test_loader = DataLoader(
        test_data,
        batch_size=16,
        shuffle=False
    )

    # Model
    model = TrustLockGIN(
        input_dim=8,
        hidden_dim=64,
        num_classes=3
    ).to(device)

    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=0.001)

    epochs = 50

    print("\nStarting GIN training...\n")

    for epoch in range(1, epochs + 1):

        model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for batch in train_loader:
            batch = batch.to(device)

            optimizer.zero_grad()

            output = model(batch)
            labels = batch.y.view(-1)

            loss = criterion(output, labels)
            loss.backward()

            optimizer.step()

            total_loss += loss.item() * batch.num_graphs

            predictions = output.argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

        average_loss = total_loss / total
        train_accuracy = 100.0 * correct / total

        if epoch == 1 or epoch % 5 == 0:
            print(
                f"Epoch [{epoch:02d}/{epochs}] "
                f"Loss: {average_loss:.4f} "
                f"Accuracy: {train_accuracy:.2f}%"
            )

    # Save model
    os.makedirs("models", exist_ok=True)

    model_path = "models/trustlock_gin.pth"

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "input_dim": 8,
            "hidden_dim": 64,
            "num_classes": 3,
            "epochs": epochs
        },
        model_path
    )

    print("\nTraining completed!")
    print("Model saved to:", model_path)


if __name__ == "__main__":
    train()
