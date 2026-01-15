# """
# Prediction script for crop classification.
# Loads trained model and predicts crop type from image.
# """

# import torch
# import torch.nn as nn
# from torchvision import transforms
# from PIL import Image
# import argparse
# from pathlib import Path
# import sys


# # Crop class names (fallback)
# FALLBACK_CLASS_NAMES = [
#     'Cotton',
#     'Ground nut',
#     'Maize',
#     'Pigeon pea',
#     'Sorghum',
#     'Soyabean',
#     'Sugarcane'
# ]

# # Model configuration
# MODEL_PATH = Path(__file__).parent / "models" / "best_model.pth"
# IMAGE_SIZE = (224, 224)
# NORMALIZE_MEAN = [0.485, 0.456, 0.406]  # ImageNet normalization
# NORMALIZE_STD = [0.229, 0.224, 0.225]


# def load_class_names(model_path: Path):
#     """
#     Load class names from class_indices.json in the same directory as the model.
#     Returns list of class names sorted by index.
#     """
#     import json
    
#     class_map_path = model_path.parent / "class_indices.json"
    
#     if class_map_path.exists():
#         try:
#             with open(class_map_path, 'r') as f:
#                 class_to_idx = json.load(f)
#             # Sort by index to get correct order
#             sorted_classes = sorted(class_to_idx.items(), key=lambda x: x[1])
#             class_names = [k for k, v in sorted_classes]
#             print(f"[OK] Loaded class names from {class_map_path}")
#             return class_names
#         except Exception as e:
#             print(f"[!] Error loading class map: {e}")
            
#     print(f"[!] Warning: class_indices.json not found at {class_map_path}")
#     print("    Using fallback/hardcoded class names. Verify this matches training!")
#     return FALLBACK_CLASS_NAMES


# def load_model(model_path: Path, num_classes: int, device: str = 'cpu'):
#     """
#     Load the trained ResNet50 model from checkpoint.

#     Args:
#         model_path: Path to model checkpoint (.pth file)
#         num_classes: Number of output classes
#         device: Device to load model on ('cuda' or 'cpu')

#     Returns:
#         Loaded PyTorch model in evaluation mode
#     """
#     try:
#         from torchvision import models
#     except ImportError:
#         print("[X] Error: torchvision not installed. Install with: pip install torchvision")
#         sys.exit(1)

#     # Check if model file exists
#     if not model_path.exists():
#         print(f"[X] Error: Model file not found at {model_path}")
#         print(f"  Please ensure the model has been trained and saved.")
#         sys.exit(1)

#     # Build ResNet50 architecture (same as training)
#     try:
#         # Try new API first
#         if hasattr(models, 'ResNet50_Weights'):
#             model = models.resnet50(weights=None)
#         else:
#             # Fallback to old API
#             model = models.resnet50(pretrained=False)

#         # Replace final layer to match training architecture
#         num_features = model.fc.in_features
#         model.fc = nn.Sequential(
#             nn.Dropout(0.3),
#             nn.Linear(num_features, num_classes)
#         )

#         # Load trained weights
#         checkpoint = torch.load(model_path, map_location=device)
#         model.load_state_dict(checkpoint['model_state_dict'])

#         # Set to evaluation mode
#         model.eval()
#         model.to(device)

#         print(f"[OK] Model loaded successfully from {model_path}")
#         return model

#     except Exception as e:
#         print(f"[X] Error loading model: {e}")
#         sys.exit(1)


# def preprocess_image(image_path: Path):
#     """
#     Load and preprocess image for prediction.
#     Applies same transforms as training (resize + normalize).

#     Args:
#         image_path: Path to input image

#     Returns:
#         Preprocessed image tensor (1, 3, 224, 224)
#     """
#     # Check if image exists
#     if not image_path.exists():
#         print(f"[X] Error: Image file not found at {image_path}")
#         sys.exit(1)

#     try:
#         # Load image and convert to RGB
#         image = Image.open(image_path).convert('RGB')

#         # Apply same transforms as validation/test data
#         transform = transforms.Compose([
#             transforms.Resize(IMAGE_SIZE),
#             transforms.ToTensor(),
#             transforms.Normalize(mean=NORMALIZE_MEAN, std=NORMALIZE_STD)
#         ])

#         # Transform and add batch dimension
#         image_tensor = transform(image).unsqueeze(0)  # (1, 3, 224, 224)

#         return image_tensor

#     except Exception as e:
#         print(f"[X] Error loading image: {e}")
#         print(f"  Supported formats: .jpg, .jpeg, .png, .bmp, .tif, .tiff")
#         sys.exit(1)


# def predict(model, image_tensor, class_names, device: str = 'cpu'):
#     """
#     Run inference and get prediction probabilities.

#     Args:
#         model: Trained PyTorch model
#         image_tensor: Preprocessed image tensor
#         class_names: List of class names
#         device: Device to run inference on

#     Returns:
#         Dictionary mapping class names to confidence scores (0-1)
#     """
#     try:
#         # Move image to device
#         image_tensor = image_tensor.to(device)

#         # Run inference (no gradient computation needed)
#         with torch.no_grad():
#             outputs = model(image_tensor)

#             # Apply softmax to get probabilities
#             probabilities = torch.nn.functional.softmax(outputs, dim=1)

#             # Convert to numpy and get values
#             probs = probabilities.cpu().numpy()[0]

#         # Create dictionary mapping class names to probabilities
#         predictions = {class_names[i]: float(probs[i]) for i in range(len(class_names))}

#         return predictions

#     except Exception as e:
#         print(f"[X] Error during prediction: {e}")
#         sys.exit(1)


# def display_results(image_path: Path, predictions: dict):
#     """
#     Display prediction results in formatted console output.
#     Shows all crop classes with confidence scores sorted by probability.

#     Args:
#         image_path: Path to input image
#         predictions: Dictionary of class names to confidence scores
#     """
#     # Sort predictions by confidence (highest first)
#     sorted_preds = sorted(predictions.items(), key=lambda x: x[1], reverse=True)

#     # Print header
#     print("\n" + "="*60)
#     print(f"Image: {image_path}")
#     print("="*60)
#     print("\nPredictions (sorted by confidence):")
#     print("-" * 60)

#     # Display all classes with visual bar
#     for class_name, confidence in sorted_preds:
#         # Create visual bar (20 characters max)
#         bar_length = int(confidence * 20)
#         bar = "#" * bar_length + "." * (20 - bar_length)

#         # Format percentage
#         percentage = confidence * 100

#         # Print with proper spacing
#         print(f"  {class_name:15s} {bar} {percentage:5.2f}%")

#     print("-" * 60)

#     # Highlight top prediction
#     top_class, top_confidence = sorted_preds[0]
#     print(f"\n[RESULT] Predicted Crop: {top_class} ({top_confidence*100:.2f}% confidence)")
#     print("="*60 + "\n")


# def main():
#     """
#     Main entry point for prediction script.
#     Handles command-line arguments and orchestrates prediction pipeline.
#     """
#     # Parse command-line arguments
#     parser = argparse.ArgumentParser(
#         description="Predict crop type from image using trained ResNet50 model",
#         formatter_class=argparse.RawDescriptionHelpFormatter,
#         epilog="""
# Examples:
#   python predict.py path/to/crop_image.jpg
#   python predict.py C:/Images/cotton.jpg

# Supported image formats:
#   .jpg, .jpeg, .png, .bmp, .tif, .tiff
#         """
#     )
#     parser.add_argument(
#         'image_path',
#         type=str,
#         help='Path to input crop image'
#     )
#     parser.add_argument(
#         '--model',
#         type=str,
#         default=str(MODEL_PATH),
#         help=f'Path to model checkpoint (default: {MODEL_PATH})'
#     )
#     parser.add_argument(
#         '--device',
#         type=str,
#         choices=['cuda', 'cpu', 'auto'],
#         default='auto',
#         help='Device to run inference on (default: auto-detect)'
#     )

#     args = parser.parse_args()

#     # Convert paths to Path objects
#     image_path = Path(args.image_path)
#     model_path = Path(args.model)

#     # Auto-detect device
#     if args.device == 'auto':
#         device = 'cuda' if torch.cuda.is_available() else 'cpu'
#     else:
#         device = args.device

#     # Verify CUDA availability if requested
#     if device == 'cuda' and not torch.cuda.is_available():
#         print("[!] Warning: CUDA not available, falling back to CPU")
#         device = 'cpu'

#     print(f"Using device: {device.upper()}")
    
#     # Load class names
#     class_names = load_class_names(model_path)

#     # Load model
#     model = load_model(model_path, num_classes=len(class_names), device=device)

#     # Preprocess image
#     image_tensor = preprocess_image(image_path)

#     # Run prediction
#     predictions = predict(model, image_tensor, class_names, device=device)

#     # Display results
#     display_results(image_path, predictions)


# if __name__ == '__main__':
#     main()
