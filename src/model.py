import torch
import torch.nn as nn
from torchvision import models

def get_model(num_classes=2):
    """
    Initializes a ResNet-18 model with ImageNet weights.
    Freezes all layers and replaces the final fully connected layer.
    """
    # Load ResNet-18 with pretrained weights
    model = models.resnet18(weights='IMAGENET1K_V1')
    
    # Freeze all layers initially
    for param in model.parameters():
        param.requires_grad = False
        
    # Replace the final fully connected layer
    # ResNet-18 fc input features is 512
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, num_classes)
    
    # Ensure the new layer is trainable
    for param in model.fc.parameters():
        param.requires_grad = True
        
    return model

if __name__ == "__main__":
    # Test model creation
    model = get_model(num_classes=2)
    print("Model Architecture Summary:")
    print(model)
    
    # Check if parameters are frozen correctly
    frozen_count = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    trainable_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"\nFrozen parameters: {frozen_count}")
    print(f"Trainable parameters (only FC layer): {trainable_count}")
