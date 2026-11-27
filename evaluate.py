import torch
from model import get_resnet18
from preprocessing import get_test_loader


# One-off evaluation of the chosen model on the test set
if __name__ == "__main__":
    if torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    model = get_resnet18().to(device)
    state_dict = torch.load("Resnet18_aug.pt", map_location=device)
    model.load_state_dict(state_dict)
    model.eval()
    test_loader = get_test_loader()
    with torch.no_grad():
        correct = 0
        test_labels = test_loader.dataset.labels
        total = len(test_labels)
        TP = TN = FP = FN = 0
        # TP: pneumonia detected, TN: normal recognized, FP: false alarm, FN: missed pneumonia

        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            guess = outputs.argmax(1)
            correct += (guess == labels).sum().item()
            TP += ((guess == 1) & (labels == 1)).sum().item()
            TN += ((guess == 0) & (labels == 0)).sum().item()
            FP += ((guess == 1) & (labels == 0)).sum().item()
            FN += ((guess == 0) & (labels == 1)).sum().item()
        accuracy = correct / total * 100
        sensitivity = TP / (TP + FN) * 100
        specificity = TN / (TN + FP) * 100
        print(f"TP: {TP} TN: {TN} FP: {FP} FN: {FN}")
        print(f"Accuracy: {accuracy:.1f} %")
        print(f"Sensitivity: {sensitivity:.1f} %")
        print(f"Specificity: {specificity:.1f} %")
