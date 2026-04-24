import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim import lr_scheduler
from pathlib import Path
import matplotlib.pyplot as plt
from tqdm import tqdm
import numpy as np
from sklearn.utils.class_weight import compute_class_weight
import sys

# Set up paths and imports
src_dir = Path(__file__).parent
sys.path.append(str(src_dir))

from dataset import get_dataloaders
from model import get_model

def train_model():
    # Device configuration
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device: {device}")

    # Paths
    base_dir = src_dir.parent
    data_dir = base_dir / "data"
    models_dir = base_dir / "models"
    models_dir.mkdir(exist_ok=True)

    # Parameters
    batch_size = 32
    num_epochs = 20
    unfreeze_epoch = 5

    # Get dataloaders
    train_loader, val_loader, test_loader = get_dataloaders(data_dir, batch_size=batch_size)
    
    # Compute class weights for loss function
    # train_dataset targets are needed
    train_dataset = train_loader.dataset
    y_train = train_dataset.targets
    classes = np.unique(y_train)
    class_weights = compute_class_weight(class_weight='balanced', classes=classes, y=y_train)
    class_weights_tensor = torch.tensor(class_weights, dtype=torch.float).to(device)
    print(f"Computed class weights: {class_weights}")

    # Initialize model
    model = get_model(num_classes=2).to(device)

    # Loss, Optimizer, and Scheduler
    criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)
    optimizer = optim.Adam(model.fc.parameters(), lr=1e-4)
    scheduler = lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.5)

    # Metrics storage
    history = {
        'train_loss': [],
        'val_loss': [],
        'val_acc': []
    }

    best_val_loss = float('inf')
    best_model_path = models_dir / "best_model.pth"

    # Training Loop
    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch+1}/{num_epochs}")
        
        # Check for unfreezing
        if epoch == unfreeze_epoch:
            print("Unfreezing all layers and updating learning rate...")
            for param in model.parameters():
                param.requires_grad = True
            # Re-initialize optimizer with all parameters and lower LR
            optimizer = optim.Adam(model.parameters(), lr=1e-5)
            # Re-initialize scheduler if needed, or continue with current step count
            scheduler = lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.5)

        # Training phase
        model.train()
        running_loss = 0.0
        
        pbar = tqdm(train_loader, desc="Training")
        for inputs, labels in pbar:
            inputs, labels = inputs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * inputs.size(0)
            pbar.set_postfix({'loss': loss.item()})
            
        epoch_train_loss = running_loss / len(train_loader.dataset)
        history['train_loss'].append(epoch_train_loss)

        # Validation phase
        model.eval()
        running_val_loss = 0.0
        corrects = 0
        
        with torch.no_grad():
            for inputs, labels in tqdm(val_loader, desc="Validation"):
                inputs, labels = inputs.to(device), labels.to(device)
                
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                
                running_val_loss += loss.item() * inputs.size(0)
                _, preds = torch.max(outputs, 1)
                corrects += torch.sum(preds == labels.data)
                
        epoch_val_loss = running_val_loss / len(val_loader.dataset)
        epoch_val_acc = corrects.float() / len(val_loader.dataset)
        
        history['val_loss'].append(epoch_val_loss)
        history['val_acc'].append(epoch_val_acc.item())
        
        print(f"Train Loss: {epoch_train_loss:.4f} | Val Loss: {epoch_val_loss:.4f} | Val Acc: {epoch_val_acc:.4f}")

        # Update scheduler
        scheduler.step()

        # Save best model
        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            torch.save(model.state_dict(), best_model_path)
            print(f"Saved new best model to {best_model_path}")

    # Save training curves
    plt.figure(figsize=(12, 5))
    
    # Loss plot
    plt.subplot(1, 2, 1)
    plt.plot(history['train_loss'], label='Train Loss')
    plt.plot(history['val_loss'], label='Val Loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    
    # Accuracy plot
    plt.subplot(1, 2, 2)
    plt.plot(history['val_acc'], label='Val Accuracy')
    plt.title('Validation Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    
    plt.tight_layout()
    plot_path = models_dir / "training_curves.png"
    plt.savefig(plot_path)
    plt.close()
    print(f"Saved training curves to {plot_path}")

if __name__ == "__main__":
    train_model()
