"""
Configuration file for generic image classification pipeline.
Centralizes all hyperparameters and settings.
"""

from pathlib import Path

import json
from datetime import datetime

# Task Metadata
TASK_METADATA = {
    "task_name": "Image Classification",
    "task_description": "Generic pipeline for image classification tasks"
}

# Project paths
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "processed"
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"

# Default paths (backward compatibility / inference)
MODELS_DIR = PROJECT_ROOT / "models"
LOGS_DIR = PROJECT_ROOT / "logs"
RESULTS_DIR = PROJECT_ROOT / "results"

def setup_experiment():
    """
    Creates a new timestamped experiment directory and updates global paths.
    Returns the new paths for the current run.
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    experiment_dir = EXPERIMENTS_DIR / f"run_{timestamp}"
    
    # Create experiment subdirectories
    new_models_dir = experiment_dir / "models"
    new_logs_dir = experiment_dir / "logs"
    new_results_dir = experiment_dir / "results"
    
    for directory in [new_models_dir, new_logs_dir, new_results_dir]:
        directory.mkdir(parents=True, exist_ok=True)
        
    return experiment_dir, new_models_dir, new_logs_dir, new_results_dir

def save_config(experiment_dir):
    """Saves the current configuration to the experiment directory."""
    config_data = {
        "TASK_METADATA": TASK_METADATA,
        "DATASET_CONFIG": DATASET_CONFIG,
        "TRAINING_CONFIG": TRAINING_CONFIG,
        "MODEL_CONFIG": MODEL_CONFIG,
        "AUGMENTATION_CONFIG": AUGMENTATION_CONFIG,
        "AUGMENTATION_CONFIG_ADVANCED": AUGMENTATION_CONFIG_ADVANCED,
        "QUALITY_CONTROL_CONFIG": QUALITY_CONTROL_CONFIG,
        "CHECKPOINT_CONFIG": {k: str(v) for k, v in CHECKPOINT_CONFIG.items()},
        "EVALUATION_CONFIG": {k: str(v) for k, v in EVALUATION_CONFIG.items()}
    }
    
    with open(experiment_dir / "config.json", "w") as f:
        json.dump(config_data, f, indent=4)

# Create default directories
for directory in [DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR, LOGS_DIR, RESULTS_DIR, EXPERIMENTS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)


# Split Configuration
# Options: 'on_disk', 'on_fly'
SPLIT_CONFIG = {
    "mode": "on_disk"  # Change to 'on_fly' for in-memory splitting without physical copies
}

# Dataset configuration
DATASET_CONFIG = {
    "train_split": 0.7,
    "val_split": 0.15,
    "test_split": 0.15,
    "random_seed": 42,
    "image_size": (224, 224),  # Resize images to this size
    "normalize_mean": [0.485, 0.456, 0.406],  # ImageNet normalization
    "normalize_std": [0.229, 0.224, 0.225],
}

# Augmentation Selection
# Options: 'on_disk', 'on_fly', 'both', 'none'
# 'on_disk': Apply augmentation physically to files before training (Dataset Balancing/Enrichment).
# 'on_fly': Apply augmentation dynamically in memory during training (PyTorch Transforms).
# 'both': Apply both.
# 'none': No augmentation.
AUGMENTATION_SELECTION = 'on_disk'

# Dataset Augmentation Strategy
# Controls how the dataset is augmented on disk before training.
DATASET_AUGMENTATION_STRATEGY = {
    # Mode: 
    #   'balance'   : Augment classes to match a target size (oversampling).
    #   'fixed_add' : Add a fixed number of augmented images to ALL classes.
    #   None        : Do not perform any augmentation (just copy data).
    "mode": "balance", 
    
    # Configuration for 'balance' mode:
    #   'max' : Balance to the count of the largest class.
    #   int   : Balance to this specific number (e.g., 1000).
    "balance_target": "max",
    
    # Configuration for 'fixed_add' mode:
    #   int   : Number of images to add to every class.
    "fixed_amount": 200,
}

# Training configuration
TRAINING_CONFIG = {
    "batch_size": 16,
    "num_epochs": 5,
    "learning_rate": 1e-3,
    "weight_decay": 1e-4,
    "optimizer": "adam",  # adam, sgd
    "scheduler": "cosine",  # cosine, step, exponential
    "early_stopping_patience": 10,
    "early_stopping_min_delta": 1e-4,
    "num_workers": 0,# Set to 0 for Windows compatibility
    "pin_memory": True,  # Set to True for GPU training (faster data transfer)
    "device": "cuda",  # cuda or cpu
}

# Model configuration
MODEL_CONFIG = {
    "architecture": "resnet50",  # Options: resnet50, resnet18, mobilenet_v2, efficientnet_b0
    "pretrained": True,  # Use ImageNet pretrained weights
    "freeze_backbone": True,  # Freeze backbone weights

    "num_classes": None,  # Will be set dynamically based on dataset
    "dropout_rate": 0.3,
}

# Data augmentation configuration
AUGMENTATION_CONFIG = {
    "train": {
        "rotation": 20,
        "horizontal_flip": True,
        "vertical_flip": False,
        "brightness": 0.2,
        "contrast": 0.2,
        "saturation": 0.2,
        "hue": 0.1,
        "zoom": 0.2,
        "shift": 0.1,
    },
    "val_test": {
        "horizontal_flip": False,
        "vertical_flip": False,
        "brightness": 0,
        "contrast": 0,
    }
}

# On-disk augmentation configuration for dataset balancing and enrichment
# Used for Stage 1 (balancing) and Stage 2 (enrichment)
# TIP: Adjust these ranges based on your data type (e.g., use smaller rotations for rigid objects)
AUGMENTATION_CONFIG_ADVANCED = {
    # Basic transformations
    # Use tuples for ranges: (min, max) or specific lists
    "rotation_range": (-20, 20),  # Random rotation between -30 and 30 degrees
    "horizontal_flip": True,   # Set to False if orientation matters (e.g., text, traffic signs)
    "vertical_flip": False,    # Set to True for aerial/microscope images, False for natural scenes
    
    # Color adjustments (1.0 is original)
    "brightness_range": (0.8, 1.2), # Random brightness factor
    "contrast_range": (0.8, 1.2),   # Random contrast factor
    "saturation_range": (0.8, 1.2), # Random saturation factor
    
    # Complex combination augmentations
    "use_combinations": True,
    "combinations": {
        "rotate_flip": {
            "angle_limit": 15,         # +/- 15 degrees
            "flip_type": "horizontal"  # horizontal or vertical
        },
        "rotate_brightness": {
            "angle_limit": 10,
            "brightness_limit": 0.1    # +/- 0.1 change
        }
    }
}

# Image Quality Control Configuration
QUALITY_CONTROL_CONFIG = {
    # Threshold for blur detection (Laplacian variance)
    # Variance < threshold => Blur (Typically 100 is a good starting point)
    "blur_threshold": 100.0,
    
    # Thresholds for brightness detection (0-255)
    # Mean pixel value < min => Too Dark
    # Mean pixel value > max => Too Bright
    "brightness_min": 40.0,  
    "brightness_max": 220.0, 
}

# Logging configuration
LOGGING_CONFIG = {
    "log_level": "INFO",
    "log_file": LOGS_DIR / "training.log",
}

# Checkpoint configuration
CHECKPOINT_CONFIG = {
    "save_best": True,
    "best_model_path": MODELS_DIR / "best_model.pth",
    "final_model_path": MODELS_DIR / "final_model.pth",
}

# Evaluation configuration
EVALUATION_CONFIG = {
    "metrics": ["accuracy", "precision", "recall", "f1", "confusion_matrix"],
    "save_predictions": True,
    "predictions_file": RESULTS_DIR / "predictions.csv",
}