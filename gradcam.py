import torch
from model import get_resnet18
from preprocessing import get_test_loader, IMG_SIZE
import matplotlib.pyplot as plt
import torch.nn.functional as F

# Filled by the hooks: feature maps of layer4 (forward) and their gradients (backward)
saved = {
    "activations": None,
    "gradients": None,
}


def save_activations(module, input, output):
    """Forward hook: store the feature maps of the layer."""
    saved["activations"] = output


def save_gradients(module, grad_input, grad_output):
    """Backward hook: store the gradients of the class score with respect to the feature maps."""
    saved["gradients"] = grad_output[0]


def grad_cam(model, batch, target_class):
    """Grad-CAM for one image: return a heatmap (IMG_SIZE x IMG_SIZE, values 0-1) for target_class
    and the model's prediction. The hooks must be registered on model.layer4."""
    model.zero_grad()
    output = model(batch)
    output[0, target_class].backward()
    activations = saved["activations"]
    gradients = saved["gradients"]
    # importance of each feature map = mean gradient over the 7x7 grid
    channel_weights = gradients.mean(dim=(2, 3), keepdim=True)
    # weighted sum of the feature maps, keep only positive evidence for the class
    weights_sum = (channel_weights * activations).sum(dim=1, keepdim=True)
    cam = torch.relu(weights_sum)
    cam = F.interpolate(cam, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)
    cam = cam - cam.min()
    cam = cam / (cam.max() + 1e-8)
    # [batch, channel, height, width] -> [height, width]
    heatmap = cam[0, 0].detach().cpu()
    return heatmap, output.argmax().item()


if __name__ == "__main__":
    # Grad-CAM for one test image with the final model (v2)
    if torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    model = get_resnet18().to(device)
    model.layer4.register_forward_hook(save_activations)
    model.layer4.register_full_backward_hook(save_gradients)
    state_dict = torch.load("Resnet18_aug.pt", map_location=device)
    model.load_state_dict(state_dict)
    model.eval()
    patient_id = 434
    img, label = get_test_loader().dataset[patient_id]
    batch = img.unsqueeze(0).to(device)

    heatmap, pred = grad_cam(model, batch, target_class=1)

    # [1, 224, 224] -> drop the channel dimension
    image = img[0]
    plt.subplot(1, 2, 1)  # rows, columns, index
    plt.imshow(image, cmap="gray")
    plt.title(f"Patient {patient_id}: {"Pneumonia" if label == 1 else "Normal"}")
    plt.subplot(1, 2, 2)
    plt.imshow(image, cmap="gray")
    plt.imshow(heatmap, cmap="jet", alpha=0.4)
    plt.title(f"Model: {"Pneumonia" if pred == 1 else "Normal"}")
    plt.show()
