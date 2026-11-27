from pathlib import Path
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
import random
from torchvision.transforms import v2 as transforms

CLASS_TO_LABEL = {"NORMAL": 0,
                  "PNEUMONIA": 1}

IMG_SIZE = 224
MEAN = 0.4822  # pixel mean of the training split, computed with calculate_mean_std()
STD = 0.2361   # pixel std of the training split, computed with calculate_mean_std()


class ChestXrayDataset(Dataset):
    """Chest X-ray dataset: stores image paths and labels, loads the images lazily."""

    def __init__(self, paths, labels, transform=None):
        """Store the paths, the labels (0 = normal, 1 = pneumonia) and the transform."""
        self.paths = paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        """Number of images."""
        return len(self.paths)

    def __getitem__(self, idx):
        """Return one grayscale image (after the transform) and its label."""
        path = self.paths[idx]
        label = self.labels[idx]
        img = Image.open(path).convert("L")
        if self.transform is not None:
            img = self.transform(img)
        return img, label


def collect_samples(split_dir):
    """Collect image paths from split_dir and assign labels from the folder name (0 = normal, 1 = pneumonia)."""
    paths, labels = [], []
    for path in Path(split_dir).rglob("*.jpeg"):
        paths.append(str(path))
        labels.append(CLASS_TO_LABEL[path.parent.name])
    return paths, labels


def get_patient_id(path):
    """Extract the patient ID from the file name, keeping the prefix so that different series do not collide.

    PNEUMONIA: "person1000_bacteria_2931" -> "person1000"
    NORMAL:    "IM-0115-0001" -> "IM-0115",  "NORMAL2-IM-0383-0001" -> "NORMAL2-IM-0383"
    """
    name = path.stem.split("_")[0]
    parts = name.split("-")
    if name.startswith("NORMAL2"):
        n = 3
    else:
        n = 2
    return "-".join(parts[:n])


def split_by_patient(paths, labels, val_fraction=0.15, seed=23):
    """Split the training images by PATIENT: val_fraction of patients go to validation,
    so all images of one patient end up in the same set (no data leakage)."""
    ids = []
    for p in paths:
        patient_id = get_patient_id(Path(p))
        ids.append(patient_id)
    unique_ids = sorted(set(ids))
    rng = random.Random(seed)
    rng.shuffle(unique_ids)
    val_ids = set(unique_ids[:int(len(unique_ids) * val_fraction)])
    train_paths, train_labels = [], []
    val_paths, val_labels = [], []
    for p, label, pid in zip(paths, labels, ids):
        if pid in val_ids:
            val_paths.append(p)
            val_labels.append(label)
        else:
            train_paths.append(p)
            train_labels.append(label)
    return train_paths, train_labels, val_paths, val_labels


# Training: augmentation -> tensor -> float32 in [0, 1] -> normalization
train_transform = transforms.Compose([
    transforms.RandomResizedCrop(IMG_SIZE, scale=(0.8, 1.0)),
    transforms.RandomAffine(degrees=10, translate=(0.1, 0.1)),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToImage(),
    transforms.ToDtype(torch.float32, scale=True),
    transforms.Normalize(mean=[MEAN], std=[STD]),
    transforms.RandomErasing(p=0.5, scale=(0.02, 0.1)),
])

# Validation / test / app: the same steps without augmentation
val_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToImage(),
    transforms.ToDtype(torch.float32, scale=True),
    transforms.Normalize(mean=[MEAN], std=[STD])
])

# To calculate mean and std (no normalization, no augmentation)
stats_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToImage(),
    transforms.ToDtype(torch.float32, scale=True),
])


def get_dataloaders(batch_size=32):
    """Train and validation loaders built from the training folder, split by patient."""
    paths, labels = collect_samples("Data/chest_xray/train")
    tr_p, tr_l, va_p, va_l = split_by_patient(paths, labels)
    train_ds = ChestXrayDataset(tr_p, tr_l, transform=train_transform)
    val_ds = ChestXrayDataset(va_p, va_l, transform=val_transform)
    train_loader = DataLoader(train_ds, batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size, shuffle=False)
    return train_loader, val_loader


def get_test_loader(batch_size=32):
    """Test loader (the official test folder, no augmentation)."""
    paths, labels = collect_samples("Data/chest_xray/test")
    test_ds = ChestXrayDataset(paths, labels, transform=val_transform)
    test_loader = DataLoader(test_ds, batch_size, shuffle=False)
    return test_loader


def calculate_mean_std():
    """Mean and std of all pixels in the training split (computed once, then written into MEAN and STD)."""
    paths, labels = collect_samples("Data/chest_xray/train")
    tr_p, tr_l, va_p, va_l = split_by_patient(paths, labels)
    data_ds = ChestXrayDataset(tr_p, tr_l, transform=stats_transform)
    data_loader = DataLoader(data_ds, batch_size=64, shuffle=False)
    pixel_sum = sqr_sum = pixel_n = 0
    for data in data_loader:
        img, _ = data
        pixel_sum += img.sum().item()
        sqr_sum += (img ** 2).sum().item()
        pixel_n += img.numel()
    mean = pixel_sum / pixel_n
    std = (sqr_sum / pixel_n - mean ** 2) ** 0.5
    return mean, std


if __name__ == "__main__":
    # Quick check: shape of one training batch and the size of the test set
    train_loader, val_loader = get_dataloaders()
    images, labels = next(iter(train_loader))
    print(images.shape, labels.shape)
    print(len(get_test_loader().dataset))
