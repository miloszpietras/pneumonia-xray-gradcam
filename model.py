import torch
import torch.nn as nn
import torchvision.models as models


def get_resnet18(num_classes=2):
    """ResNet18 with ImageNet weights adapted to grayscale X-rays.

    conv1 takes 1 channel (its weights are the sum of the pretrained RGB filters),
    fc outputs num_classes.
    """
    resnet18_model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    old_conv = resnet18_model.conv1
    new_conv = nn.Conv2d(in_channels=1, out_channels=old_conv.out_channels, kernel_size=old_conv.kernel_size,
                         stride=old_conv.stride, padding=old_conv.padding, bias=False)
    with torch.no_grad():
        new_conv.weight[:] = old_conv.weight.sum(dim=1, keepdim=True)

    resnet18_model.conv1 = new_conv
    resnet18_model.fc = nn.Linear(resnet18_model.fc.in_features, num_classes)
    return resnet18_model


class PneumoniaCNN(nn.Module):
    """Small CNN trained from scratch (baseline): 4 x (conv -> ReLU -> max-pool), then global average pooling."""

    def __init__(self, num_classes=2):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
        )

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


if __name__ == "__main__":
    # Quick check: output shape and number of parameters
    model = get_resnet18()
    x = torch.randn(4, 1, 224, 224)
    out = model(x)
    print(out.shape)
    print(sum(p.numel() for p in model.parameters()))
