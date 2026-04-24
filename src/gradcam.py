import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import cv2
import random
from PIL import Image
import sys

# Set up paths and imports
src_dir = Path(__file__).parent
sys.path.append(str(src_dir))

from dataset import get_dataloaders
from model import get_model
from transforms import get_transforms

class GradCAM:
    """
    Grad-CAM implementation for ResNet-18.
    Registers hooks to capture gradients and activations from model.layer4.
    """
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        # Register hooks
        self.target_layer.register_forward_hook(self.save_activations)
        self.target_layer.register_full_backward_hook(self.save_gradients)

    def save_activations(self, module, input, output):
        self.activations = output

    def save_gradients(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def generate_heatmap(self, input_tensor, class_idx=None):
        # Forward pass
        output = self.model(input_tensor)
        
        if class_idx is None:
            class_idx = output.argmax(dim=1).item()
            
        # Backward pass
        self.model.zero_grad()
        output[0, class_idx].backward()
        
        # Pool the gradients across the channels
        weights = torch.mean(self.gradients, dim=(2, 3), keepdim=True)
        
        # Weight the activations by the gradients
        cam = torch.sum(weights * self.activations, dim=1).squeeze()
        
        # Apply ReLU to keep only positive features
        cam = F.relu(cam)
        
        # Normalize between 0 and 1
        cam -= cam.min()
        cam /= cam.max()
        
        return cam.detach().cpu().numpy()

def overlay_heatmap(img_path, heatmap, alpha=0.5):
    """
    Overlays the Grad-CAM heatmap on the original image using OpenCV.
    """
    # Load original image
    img = cv2.imread(str(img_path))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (224, 224))
    
    # Resize heatmap to match image size
    heatmap = cv2.resize(heatmap, (224, 224))
    
    # Convert heatmap to 0-255 range and apply colormap
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    
    # Superimpose the heatmap on the image
    superimposed_img = heatmap * alpha + img * (1 - alpha)
    superimposed_img = np.clip(superimposed_img, 0, 255).astype(np.uint8)
    
    return img, superimposed_img

def run_gradcam():
    # Device configuration
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device: {device}")

    # Paths
    base_dir = src_dir.parent
    data_dir = base_dir / "data"
    models_dir = base_dir / "models"
    best_model_path = models_dir / "best_model.pth"

    if not best_model_path.exists():
        print(f"Error: {best_model_path} not found. Please train the model first.")
        return

    # Get model and load weights
    model = get_model(num_classes=2)
    model.load_state_dict(torch.load(best_model_path, map_location=device))
    model.to(device)
    model.eval()

    # Initialize Grad-CAM on layer4
    grad_cam = GradCAM(model, model.layer4)

    # Get test dataset paths
    test_dir = data_dir / "test"
    all_images = list(test_dir.glob("*/*.jpeg")) + list(test_dir.glob("*/*.jpg")) + list(test_dir.glob("*/*.png"))
    
    # Randomly select 10 images
    selected_images = random.sample(all_images, 10)
    
    # Get transforms
    _, transform = get_transforms()

    # Plotting setup
    plt.figure(figsize=(20, 10))
    
    for i, img_path in enumerate(selected_images):
        # Prepare input tensor
        img_pil = Image.open(img_path).convert('RGB')
        input_tensor = transform(img_pil).unsqueeze(0).to(device)
        input_tensor.requires_grad = True
        
        # Generate heatmap
        heatmap = grad_cam.generate_heatmap(input_tensor)
        
        # Overlay heatmap
        original, overlay = overlay_heatmap(img_path, heatmap)
        
        # Predict class
        with torch.no_grad():
            output = model(input_tensor)
            pred_idx = output.argmax(dim=1).item()
            class_name = "PNEUMONIA" if pred_idx == 1 else "NORMAL"
            actual_name = img_path.parent.name
        
        # Plot
        plt.subplot(2, 5, i + 1)
        plt.imshow(overlay)
        plt.title(f"Act: {actual_name}\nPred: {class_name}")
        plt.axis('off')

    plt.tight_layout()
    output_path = models_dir / "gradcam_samples.png"
    plt.savefig(output_path)
    plt.close()
    print(f"Saved Grad-CAM samples to {output_path}")

if __name__ == "__main__":
    run_gradcam()
