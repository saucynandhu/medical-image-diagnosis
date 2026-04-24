import torch
from pathlib import Path
from PIL import Image
import sys

# Set up paths and imports
src_dir = Path(__file__).parent
sys.path.append(str(src_dir))

from model import get_model
from transforms import get_transforms

def predict(image_path):
    """
    Predicts the class of a single image and prints the result.
    """
    image_path = Path(image_path)
    if not image_path.exists():
        print(f"Error: Image path {image_path} does not exist.")
        return

    # Device configuration
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    # Paths
    base_dir = src_dir.parent
    models_dir = base_dir / "models"
    best_model_path = models_dir / "best_model.pth"

    if not best_model_path.exists():
        print(f"Error: {best_model_path} not found. Please train the model first.")
        return

    # Load model
    model = get_model(num_classes=2)
    model.load_state_dict(torch.load(best_model_path, map_location=device))
    model.to(device)
    model.eval()

    # Get transforms
    _, transform = get_transforms()

    # Prepare image
    try:
        img_pil = Image.open(image_path).convert('RGB')
        input_tensor = transform(img_pil).unsqueeze(0).to(device)
    except Exception as e:
        print(f"Error loading image: {e}")
        return

    # Inference
    with torch.no_grad():
        outputs = model(input_tensor)
        probabilities = torch.softmax(outputs, dim=1)
        confidence, predicted_idx = torch.max(probabilities, 1)
        
        confidence_pct = confidence.item() * 100
        class_names = ["NORMAL", "PNEUMONIA"]
        predicted_class = class_names[predicted_idx.item()]

    print(f"Prediction: {predicted_class} (confidence: {confidence_pct:.1f}%)")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python predict.py <image_path>")
    else:
        predict(sys.argv[1])
