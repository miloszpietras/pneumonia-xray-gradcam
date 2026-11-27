import torch
import streamlit as st
from model import get_resnet18
from gradcam import grad_cam, save_activations, save_gradients
from preprocessing import val_transform
from PIL import Image
from matplotlib import pyplot as plt
import torch.nn.functional as F

st.set_page_config(layout="wide")
st.title("Pneumonia detection on chest X-rays")
st.write(
    "Upload a chest X-ray. The model predicts whether pneumonia is visible, "
    "and the Grad-CAM heatmap shows which regions it looked at.")


@st.cache_resource
def load_model():
    """Load the final model (v2) once; Streamlit caches it because the script re-runs on every interaction."""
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
    return model, device


model, device = load_model()
uploaded = st.file_uploader("Upload a chest X-ray", type=["jpeg", "jpg", "png"])
if uploaded is not None:
    img = Image.open(uploaded).convert("L")
    tensor = val_transform(img)
    batch = tensor.unsqueeze(0).to(device)
    with torch.no_grad():
        output = model(batch)
        prob = torch.softmax(output, dim=1)
        pred = output.argmax().item()
        confidence = prob[0, pred].item() * 100
    heatmap, _ = grad_cam(model, batch, target_class=pred)
    # resize the heatmap to the original image size
    heatmap = heatmap.unsqueeze(0).unsqueeze(0)
    width, height = img.size
    heatmap = F.interpolate(heatmap, size=(height, width), mode="bilinear", align_corners=False)
    heatmap = heatmap.squeeze()
    fig, ax = plt.subplots(1, 2, facecolor="black")
    ax[0].imshow(img, cmap="gray")
    ax[1].imshow(img, cmap="gray")
    ax[1].imshow(heatmap, cmap="jet", alpha=0.4)
    ax[0].set_title("Chest X-ray", color="white")
    ax[1].set_title("Grad-CAM", color="white")
    ax[0].axis("off")
    ax[1].axis("off")
    fig.subplots_adjust(left=0, right=1, bottom=0, top=0.9, wspace=0, hspace=0)
    st.pyplot(fig)
    plt.close(fig)  # free the figure, otherwise every upload keeps a new one in memory
    st.write(f"Model prediction: {"Pneumonia" if pred == 1 else "Normal"}")
    st.write(f"Confidence: {confidence:.3f} %")
    st.warning(
        "Demo application. Not intended for diagnosis. The model's confidence is not a clinical probability.")
