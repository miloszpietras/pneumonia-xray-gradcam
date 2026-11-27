import torch
import torch.nn as nn
from model import PneumoniaCNN, get_resnet18
from preprocessing import get_dataloaders
import time

EPOCHS = 10
MODEL_NAME = "Resnet18_aug"

LEARNING_RATES = {
    "Resnet18": 0.0001,
    "Resnet18_aug": 0.0001,
    "PneumoniaCNN": 0.001
}

if __name__ == "__main__":
    print(f"Training began with mode: {MODEL_NAME}")
    torch.manual_seed(23)
    if torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    # Data loaders
    train_loader, val_loader = get_dataloaders()
    # Model
    if MODEL_NAME in ("Resnet18", "Resnet18_aug"):
        model = get_resnet18().to(device)
    else:
        model = PneumoniaCNN().to(device)

    # Class weights (rarer class gets a larger weight)
    train_labels = train_loader.dataset.labels
    n0 = train_labels.count(0)
    n1 = train_labels.count(1)
    n0weight = len(train_labels) / (2 * n0)
    n1weight = len(train_labels) / (2 * n1)
    weight_tensor = torch.tensor([n0weight, n1weight], dtype=torch.float).to(device)
    loss_fn = nn.CrossEntropyLoss(weight=weight_tensor)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATES[MODEL_NAME])
    start = time.perf_counter()
    best_val_loss = float("inf")
    for epoch in range(EPOCHS):
        model.train()
        sum_train_loss = 0
        sum_val_loss = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = loss_fn(outputs, labels)
            loss.backward()
            optimizer.step()
            sum_train_loss += loss.item()
        print(f"Training done: epoch {epoch}")

        avg_train_loss = sum_train_loss / len(train_loader)
        model.eval()

        with torch.no_grad():
            correct = 0
            val_labels = val_loader.dataset.labels
            total = len(val_labels)
            TP = TN = FP = FN = 0
            # TP: pneumonia detected, TN: normal recognized, FP: false alarm, FN: missed pneumonia

            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = loss_fn(outputs, labels)
                sum_val_loss += loss.item()
                guess = outputs.argmax(1)
                correct += (guess == labels).sum().item()
                TP += ((guess == 1) & (labels == 1)).sum().item()
                TN += ((guess == 0) & (labels == 0)).sum().item()
                FP += ((guess == 1) & (labels == 0)).sum().item()
                FN += ((guess == 0) & (labels == 1)).sum().item()
            print(f"Validation done: epoch {epoch}")
            accuracy = correct / total * 100
            sensitivity = TP / (TP + FN) * 100
            specificity = TN / (TN + FP) * 100

        avg_val_loss = sum_val_loss / len(val_loader)
        print(f"Epoch: {epoch}")
        print(f"Mean train loss: {avg_train_loss:.3f}")
        print(f"Mean val loss: {avg_val_loss:.3f}")
        print(f"Accuracy: {accuracy:.1f} %")
        print(f"Sensitivity: {sensitivity:.1f} %")
        print(f"Specificity: {specificity:.1f} %")

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), f"{MODEL_NAME}.pt")
            print(f"Saved model from epoch {epoch}")

    elapsed = time.perf_counter() - start
    print(f"Training time for {EPOCHS} epochs: {elapsed / 60:.1f} min")
