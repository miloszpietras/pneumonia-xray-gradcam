import torch
import matplotlib.pyplot as plt
from model import get_resnet18
from preprocessing import get_test_loader
from gradcam import grad_cam, save_activations, save_gradients

# Test-set indices to check (0-233 = normal, 234-623 = pneumonia)
patients = [400, 434, 450, 500, 534, 53, 452, 567, 456, 397, 110, 120, 130, 140, 150]

if __name__ == "__main__":
    if torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    model = get_resnet18().to(device)
    state_dict = torch.load("Resnet18_aug.pt", map_location=device)
    model.load_state_dict(state_dict)
    model.eval()
    model.layer4.register_forward_hook(save_activations)
    model.layer4.register_full_backward_hook(save_gradients)
    test_ds = get_test_loader().dataset

    # False alarms: normal images (0-233) classified as pneumonia
    false_positives = []
    with torch.no_grad():
        for idx in range(0, 234):
            img, _ = test_ds[idx]
            batch = img.unsqueeze(0).to(device)
            pred = model(batch).argmax().item()
            if pred == 1:
                false_positives.append(idx)
    print(f"Number of false alarms: {len(false_positives)}")
    print(false_positives[:10])

    patient_n = []
    before_l = []
    after_l = []

    for patient in patients:
        img, label = test_ds[patient]

        # before occlusion: logit margin (pneumonia - normal) and confidence
        batch = img.unsqueeze(0).to(device)
        outputs = model(batch)
        before = (outputs[0, 1] - outputs[0, 0]).item()
        before_confidence = torch.softmax(outputs, dim=1)[0, 1].item() * 100

        # occlude the top-left 50x50 corner (typical position of the "R" marker)
        img_clone = img.clone()
        img_clone[0, :50, :50] = img.min()
        batch = img_clone.unsqueeze(0).to(device)
        outputs = model(batch)
        after = (outputs[0, 1] - outputs[0, 0]).item()
        after_confidence = torch.softmax(outputs, dim=1)[0, 1].item() * 100

        patient_n.append(patient)
        before_l.append(before)
        after_l.append(after)

        print(f"Patient: {patient}")
        print(f"Margin before: {before:.2f}, after: {after:.2f}")
        print(f"Confidence before: {before_confidence:.4f} %, after: {after_confidence:.4f} %")

        # Grad-CAM before and after occlusion
        batch = img.unsqueeze(0).to(device)
        batch_clone = img_clone.unsqueeze(0).to(device)
        heatmap, _ = grad_cam(model, batch, target_class=1)
        heatmap_clone, _ = grad_cam(model, batch_clone, target_class=1)
        plt.subplot(1, 2, 1)
        plt.imshow(img[0], cmap="gray")
        plt.imshow(heatmap, cmap="jet", alpha=0.4)
        plt.suptitle(f"Patient {patient}: {"Pneumonia" if label == 1 else "Normal"}")
        plt.title("Before")
        plt.subplot(1, 2, 2)
        plt.imshow(img_clone[0], cmap="gray")
        plt.imshow(heatmap_clone, cmap="jet", alpha=0.4)
        plt.title("After occlusion")
        plt.show()

    # Bar chart: how much the "pneumonia" margin drops after the occlusion
    drops = [b - a for b, a in zip(before_l, after_l)]
    names = [str(p) for p in patient_n]
    plt.figure(figsize=(12, 5))
    plt.bar(names, drops)
    plt.ylabel("Drop")
    plt.xlabel("Patient (index in the test set)")
    plt.title("Drop of the 'pneumonia' margin after occluding\nthe corner with the 'R' marker")
    plt.tight_layout()
    plt.show()
