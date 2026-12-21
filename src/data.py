from PIL import Image, ImageFile
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

ImageFile.LOAD_TRUNCATED_IMAGES = True


class EyeDataset(Dataset):
    def __init__(self, manifest, split, image_size=224, train=False):
        self.df = pd.read_csv(manifest)
        self.df = self.df[self.df.split == split].reset_index(drop=True)

        all_labels = pd.read_csv(manifest).label.unique().tolist()
        self.classes = sorted(all_labels)
        self.class_to_idx = {name: index for index, name in enumerate(self.classes)}

        if train:
            self.tf = transforms.Compose([
                transforms.Resize((image_size, image_size)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(8),
                transforms.ColorJitter(
                    brightness=0.08,
                    contrast=0.08,
                    saturation=0.05
                ),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=(0.485, 0.456, 0.406),
                    std=(0.229, 0.224, 0.225)
                )
            ])
        else:
            self.tf = transforms.Compose([
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=(0.485, 0.456, 0.406),
                    std=(0.229, 0.224, 0.225)
                )
            ])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        with Image.open(row.path) as image_file:
            image = self.tf(image_file.convert("RGB"))
        label = self.class_to_idx[row.label]
        return image, label, str(row.path)


def make_loaders(cfg):
    manifest = cfg["manifest"]
    train_dataset = EyeDataset(manifest, "train", cfg["image_size"], train=True)
    val_dataset = EyeDataset(manifest, "val", cfg["image_size"], train=False)
    test_dataset = EyeDataset(manifest, "test", cfg["image_size"], train=False)

    common = {
        "batch_size": cfg["batch_size"],
        "num_workers": cfg["num_workers"],
        "pin_memory": torch.cuda.is_available()
    }

    return (
        DataLoader(train_dataset, shuffle=True, **common),
        DataLoader(val_dataset, shuffle=False, **common),
        DataLoader(test_dataset, shuffle=False, **common),
        train_dataset.classes
    )
