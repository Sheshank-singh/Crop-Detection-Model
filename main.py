"""
Main training pipeline for generic image classification.
Orchestrates data loading, model training, and evaluation.
Terminal output only - PyTorch based.
"""

import argparse
from pathlib import Path
import torch
import numpy as np
from sklearn.utils.class_weight import compute_class_weight

# Import modules
import config
from preprocessing import DataProcessor
from logger import setup_logging

from models import ModelBuilder
from training import ModelTrainer
from evaluation import ModelEvaluator


def print_header(title):
    """Print formatted header."""
    print("\n" + "="*70)
    print(f"  {title}")
    print("="*70)

def print_step(step_num, title):
    """Print formatted step."""
    print(f"\n[STEP {step_num}] {title}")
    print("-" * 70)


def main(args):
    """
    Main training pipeline.

    Args:
        args: Command line arguments
    """
    # Initialize Experiment
    if args.mode in ['train', 'all']:
        experiment_dir, models_dir, logs_dir, results_dir = config.setup_experiment()
        
        # Override config paths for this run
        config.MODELS_DIR = models_dir
        config.LOGS_DIR = logs_dir
        config.RESULTS_DIR = results_dir
        
        # Update config dictionaries to use new paths
        config.CHECKPOINT_CONFIG['best_model_path'] = models_dir / "best_model.pth"
        config.CHECKPOINT_CONFIG['final_model_path'] = models_dir / "final_model.pth"
        config.EVALUATION_CONFIG['predictions_file'] = results_dir / "predictions.csv"
        config.LOGGING_CONFIG['log_file'] = logs_dir / "training.log"
        
        # Save experiment config
        config.save_config(experiment_dir)
        
        print(f"\n✓ Experiment initialized at: {experiment_dir}")
    else:
        # For eval-only mode, we use default paths or paths from args (future improvement)
        print("\n⚠ Evaluation mode: Using default/existing paths defined in config.py")

    # Setup logging to save all outputs to log file
    log_file = setup_logging(log_dir=str(config.LOGS_DIR))

    print_header(f"{config.TASK_METADATA['task_name'].upper()} PIPELINE - PyTorch")
    print(f"Description: {config.TASK_METADATA['task_description']}")
    
    # Check device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nDevice Configuration:")
    print(f"  - Requested device: {device}")
    print(f"  - CUDA available: {torch.cuda.is_available()}")
    print(f"  - PyTorch version: {torch.__version__}")

    if device == 'cuda':
        if not torch.cuda.is_available():
            print("⚠ CUDA not available, switching to CPU")
            print("If you have a GPU, reinstall PyTorch with CUDA support:")
            print("pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118")
            device = 'cpu'
        else:
            print(f"✓ Using GPU: {torch.cuda.get_device_name(0)}")
            print(f"  - CUDA version: {torch.version.cuda}")
            print(f"  - Number of GPUs: {torch.cuda.device_count()}")
    else:
        print("✓ Using CPU")
    
    # Step 1: Data preprocessing (Quality Control)
    print_step(1, "DATA PREPROCESSING (Quality Control)")
    
    data_processor = DataProcessor(config)
    
    if not Path(args.data_dir).exists():
        print(f"✗ Error: Data directory not found: {args.data_dir}")
        return
    
    # Run Corrupted Image Removal
    print("\nRunning Corrupted Image Removal...")
    data_processor.remove_corrupted_images(args.data_dir)

    # Run Duplicate Removal
    print("\nRunning Duplicate Removal...")
    data_processor.remove_duplicates(args.data_dir)

    # # Run Quality Control
    # print("\nRunning Quality Control Check...")
    # data_processor.filter_low_quality_images(args.data_dir)
    
    # Step 2: Dataset Splitting & Augmentation
    print_step(2, "DATASET SPLITTING & AUGMENTATION")

    aug_selection = getattr(config, 'AUGMENTATION_SELECTION', 'on_disk')
    print(f"Augmentation Selection: {aug_selection}")
    
    # Define paths
    processed_dir = Path(args.data_dir).parent / "processed"
    split_dir = Path(args.data_dir).parent / "split"
    
    # 1. SPLIT raw data into train/val/test
    print("Splitting dataset into Train/Val/Test...")
    train_raw_dir, val_raw_dir, test_raw_dir = data_processor.split_dataset(
        data_dir=args.data_dir,
        output_dir=str(split_dir)
    )
    
    # Check if split was performed on disk
    if train_raw_dir is None:
        # ON-FLY MODE
        print("✓ ON-FLY MODE: Dataset splitting will happen during dataloader creation.")
        if aug_selection == 'on_disk':
            print("⚠ Warning: 'on_disk' augmentation selected but split mode is 'on_fly'.") 
            print("  On-disk augmentation requires physical split files. Skipping on-disk augmentation.")
        
        train_load_dir = None # Indicate to prepare_dataloaders to use data_dir
        
    else:
        # ON-DISK MODE
        if not args.skip_processing and aug_selection in ['on_disk', 'both']:
            print("\nRunning dataset augmentation ON TRAINING SET ONLY...")
            
            # We process ONLY the training directory
            # Output will be in processed/train_augmented
            
            augmented_out = processed_dir / "train_augmented"
            
            data_processor.augment_dataset(
                data_dir=train_raw_dir,
                output_dir=str(augmented_out)
            )
            
            train_load_dir = str(augmented_out)
            print(f"\n✓ Training data prepared at: {train_load_dir}")
            
        else:
            print(f"Skipping on-disk augmentation (Selection: {aug_selection} or skip_processing arg).")
            train_load_dir = train_raw_dir

    # Step 3: Prepare Dataloaders
    print_step(3, "PREPARE DATALOADERS")
    
    if train_load_dir:
        print(f"Loading Training data from: {train_load_dir}")
        print(f"Loading Validation data from: {val_raw_dir}")
        print(f"Loading Test data from: {test_raw_dir}")

        train_loader, val_loader, test_loader, class_to_idx = \
            data_processor.prepare_dataloaders(
                train_dir=train_load_dir,
                val_dir=val_raw_dir,
                test_dir=test_raw_dir
            )
    else:
        # Fallback to auto-split (on-fly mode)
        print(f"Loading and splitting data on-fly from: {args.data_dir}")
         
        train_loader, val_loader, test_loader, class_to_idx = \
            data_processor.prepare_dataloaders(
                data_dir=args.data_dir
            )
    
    print(f"✓ Number of classes: {len(class_to_idx)}")
    print(f"✓ Classes: {list(class_to_idx.keys())}")

    # Save class_map to JSON
    import json
    class_map_path = models_dir / "class_indices.json"
    with open(class_map_path, 'w') as f:
        json.dump(class_to_idx, f, indent=4)
    print(f"✓ Class map saved to: {class_map_path}")
    
    # Step 4: Build model
    print_step(4, "MODEL BUILDING")
    
    model_config = config.MODEL_CONFIG.copy()
    model_config['num_classes'] = len(class_to_idx)
    
    model = ModelBuilder.build_model(
        num_classes=model_config['num_classes'],
        architecture=model_config.get('architecture', 'resnet50'),
        pretrained=model_config['pretrained'],
        dropout_rate=model_config['dropout_rate']
    )

    # Freeze backbone if requested
    if model_config.get('freeze_backbone', False):
        print("\nFreezing backbone layers...")
        ModelBuilder.freeze_backbone(model)    
    # Move model to device
    model = model.to(device)

    # Verify model is on correct device
    print(f"\n✓ Model device: {next(model.parameters()).device}")

    # Count parameters
    trainable_params, total_params = ModelBuilder.count_parameters(model)
    
    # Step 5: Train model
    if args.mode == 'train' or args.mode == 'all':
        print_step(5, "MODEL TRAINING")
        
        # Calculate class weights for imbalance handling
        print("\nCalculating class weights...")
        train_labels = train_loader.dataset.labels
        classes = np.unique(train_labels)
        class_weights = compute_class_weight(class_weight='balanced', classes=classes, y=train_labels)
        class_weights = torch.tensor(class_weights, dtype=torch.float).to(device)
        print(f"✓ Class weights: {class_weights}")
        
        trainer = ModelTrainer(model, config, class_weights=class_weights)
        history = trainer.train(train_loader, val_loader)
        
        print("\n✓ Training completed!")
        print(f"✓ Best validation accuracy: {max(history['val_acc']):.4f}")
    
    # Step 6: Evaluate model
    if args.mode == 'eval' or args.mode == 'all':
        print_step(6, "MODEL EVALUATION")
        
        # Load best model
        evaluator = ModelEvaluator(model, config, device=device)
        
        try:
            checkpoint = torch.load(
                config.CHECKPOINT_CONFIG['best_model_path'],
                map_location=device
            )
            model.load_state_dict(checkpoint['model_state_dict'])
            print("✓ Loaded best model for evaluation")
        except FileNotFoundError:
            print("⚠ Best model checkpoint not found, using current model")
        
        # Evaluate
        metrics, preds, labels, probs = evaluator.evaluate(test_loader, class_to_idx)
        
        # Print metrics
        evaluator.print_metrics(metrics)
        
        # Save results
        evaluator.save_results(metrics, preds, labels, class_to_idx)
    
    print_header("PIPELINE COMPLETED SUCCESSFULLY")
    print("✓ All tasks finished!")
    print(f"✓ Complete log saved to: {log_file}")
    print("="*70)


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Generic Image Classification Pipeline"
    )
    
    parser.add_argument(
        '--data-dir',
        type=str,
        default="data",
        help='Path to raw data directory (default: data)'
    )
    
    parser.add_argument(
        '--skip-processing',
        action='store_true',
        help='Skip dataset balancing and augmentation steps'
    )
    
    parser.add_argument(
        '--load-from-raw',
        action='store_true',
        help='If skipping processing, load directly from data-dir instead of looking for processed/stage2'
    )
    
    parser.add_argument(
        '--mode',
        type=str,
        default='all',
        choices=['train', 'eval', 'all'],
        help='Pipeline mode: train only, eval only, or both (default: all)'
    )
    
    parser.add_argument(
        '--device',
        type=str,
        default='cuda',
        choices=['cuda', 'cpu'],
        help='Device to use (default: cuda)'
    )
    
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_arguments()
    
    # Override device if specified
    if args.device:
        config.TRAINING_CONFIG['device'] = args.device
    
    main(args)
