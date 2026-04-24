import torch
from torchvision import datasets
from torch.utils.data import DataLoader, WeightedRandomSampler
from pathlib import Path
from collections import Counter
import sys

# Add the current directory to sys.path to import transforms
sys.path.append(str(Path(__file__).parent))
from transforms import get_transforms

def get_dataloaders(data_dir, batch_size=32):
    """
    Creates DataLoaders for train, val, and test sets.
    Handles class imbalance using WeightedRandomSampler.
    """
    data_dir = Path(data_dir)
    train_dir = data_dir / "train"
    val_dir = data_dir / "val"
    test_dir = data_dir / "test"

    train_transform, val_test_transform = get_transforms()

    # Load datasets using ImageFolder
    train_dataset = datasets.ImageFolder(train_dir, transform=train_transform)
    val_dataset = datasets.ImageFolder(val_dir, transform=val_test_transform)
    test_dataset = datasets.ImageFolder(test_dir, transform=val_test_transform)

    # Print class distribution
    print(f"Classes found: {train_dataset.classes}")
    
    def print_distribution(dataset, name):
        counts = Counter(dataset.targets)
        print(f"{name} set distribution:")
        for idx, count in counts.items():
            print(f"  - {train_dataset.classes[idx]}: {count}")

    print_distribution(train_dataset, "Train")
    print_distribution(val_dataset, "Validation")
    print_distribution(test_dataset, "Test")

    # WeightedRandomSampler for training set to handle imbalance
    targets = torch.tensor(train_dataset.targets)
    class_sample_count = torch.tensor([(targets == t).sum() for t in torch.unique(targets, sorted=True)])
    weight = 1. / class_sample_count.float()
    samples_weight = torch.tensor([weight[t] for t in targets])
    sampler = WeightedRandomSampler(weights=samples_weight, num_samples=len(samples_weight), replacement=True)

    # Create DataLoaders
    # num_workers is set to 0 for macOS compatibility
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        sampler=sampler, 
        num_workers=0
    )
    
    val_loader = DataLoader(
        val_dataset, 
        batch_size=batch_size, 
        shuffle=False, 
        num_workers=0
    )
    
    test_loader = DataLoader(
        test_dataset, 
        batch_size=batch_size, 
        shuffle=False, 
        num_workers=0
    )

    return train_loader, val_loader, test_loader

if __name__ == "__main__":
    # Base directory is one level up from src
    base_dir = Path(__file__).resolve().parent.parent
    data_path = base_dir / "data"
    
    train_l, val_l, test_l = get_dataloaders(data_path)
    
    # Check a batch
    images, labels = next(iter(train_l))
    print(f"\nBatch size: {images.size(0)}")
    print(f"Image shape: {images.shape}")
    print(f"Labels shape: {labels.shape}")
