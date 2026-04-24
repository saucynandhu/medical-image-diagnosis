import torchvision.transforms as T

def get_transforms():
    """
    Returns the training and validation/test transforms for chest X-ray images.
    """
    # Mean and standard deviation for ImageNet normalization
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    # Training transforms with augmentation
    train_transform = T.Compose([
        T.RandomHorizontalFlip(),
        T.RandomRotation(10),
        T.RandomResizedCrop(224),
        T.ColorJitter(brightness=0.2, contrast=0.2),
        T.ToTensor(),
        T.Normalize(mean=mean, std=std)
    ])

    # Validation and test transforms (no augmentation, only resizing and cropping)
    val_test_transform = T.Compose([
        T.Resize(256),
        T.CenterCrop(224),
        T.ToTensor(),
        T.Normalize(mean=mean, std=std)
    ])

    return train_transform, val_test_transform

if __name__ == "__main__":
    train_t, val_t = get_transforms()
    print("Training transforms defined:")
    print(train_t)
    print("\nValidation/Test transforms defined:")
    print(val_t)
