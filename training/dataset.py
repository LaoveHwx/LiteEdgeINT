from pathlib import Path

import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms


def build_loaders(
    dataset: str,
    data_dir: str,
    batch_size: int,
    num_workers: int,
    fake_size: int,
) -> tuple[DataLoader, DataLoader]:
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]
    )
    root = Path(data_dir)
    root.mkdir(parents=True, exist_ok=True)

    if dataset == "fake":
        full = datasets.FakeData(
            size=fake_size,
            image_size=(3, 32, 32),
            num_classes=10,
            transform=transform,
        )
    elif dataset == "cifar10":
        full = datasets.CIFAR10(root=str(root), train=True, download=True, transform=transform)
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")

    train_len = int(len(full) * 0.8)
    val_len = len(full) - train_len
    generator = torch.Generator().manual_seed(42)
    train_set, val_set = random_split(full, [train_len, val_len], generator=generator)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, val_loader
