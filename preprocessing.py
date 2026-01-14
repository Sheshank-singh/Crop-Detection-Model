"""
Data preprocessing module for generic image classification.
Handles image loading, normalization, augmentation, and dataset preparation.
Includes: duplication removal, resizing, augmentation, normalization.
Also includes: image counting, dataset balancing, and on-disk augmentation.
"""

from pathlib import Path
from typing import Tuple, List, Dict
import numpy as np
import cv2
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.model_selection import train_test_split
from PIL import Image
import hashlib
from collections import Counter
import random
import shutil
import os

class ImageDataset(Dataset):
    """
    Custom Dataset class for images.
    """
    def __init__(self, image_paths: List[str], labels: List[int], 
                 transforms=None):
        """
        Args:
            image_paths: List of paths to images
            labels: List of corresponding class labels
            transforms: torchvision transforms to apply
        """
        self.image_paths = image_paths
        self.labels = labels
        self.transforms = transforms
        
    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        """
        Get image and label at index.
        """
        img_path = self.image_paths[idx]
        label = self.labels[idx]

        image = Image.open(img_path).convert('RGB')

        # try:
        #     image = Image.open(img_path).convert('RGB')
        # except Exception as e:
        #     print(f"⚠ Corrupted image skipped: {img_path}")
        #     # Move to next index safely
        #     return self.__getitem__((idx + 1) % len(self.image_paths))

        # Apply transforms
        if self.transforms:
            image = self.transforms(image)

        return image, label



class DataProcessor:
    """
    Handles data loading, preprocessing, and augmentation.
    Includes duplication removal, resizing, and normalization.
    Also includes dataset balancing and on-disk augmentation.
    """
    # Minimum samples per class threshold
    MIN_PER_CLASS = 500
    
    def __init__(self, config):
        """
        Args:
            config: Configuration dictionary from config.py
        """
        self.config = config
        self.dataset_config = config.DATASET_CONFIG
        self.augmentation_strategy = config.DATASET_AUGMENTATION_STRATEGY
        self.augmentation_config = config.AUGMENTATION_CONFIG
        self.quality_control_config = getattr(config, 'QUALITY_CONTROL_CONFIG', {})
        self.augmentation_selection = getattr(config, 'AUGMENTATION_SELECTION', 'on_disk')
        self.split_config = getattr(config, 'SPLIT_CONFIG', {'mode': 'on_disk'})
        
        # Supported image extensions
        self.image_extensions = ['.jpg', '.jpeg', '.png', '.JPG', '.PNG', '.JPEG', '.bmp', '.BMP', '.tif', '.TIF', '.tiff', '.TIFF']
    

    def split_dataset(self, data_dir: str, output_dir: str = None) -> Tuple[str, str, str]:
        """
        Split the dataset into train, val, and test directories on disk.
        This ensures strict separation before any augmentation is applied.
        
        Args:
            data_dir: Path to cleaned data directory
            output_dir: Path to save split datasets (default: data/split)
            
        Returns:
            Tuple of (train_dir, val_dir, test_dir)
            Returns (None, None, None) if mode is 'on_fly'
        """
        # Check split mode
        split_mode = self.config.SPLIT_CONFIG.get('mode', 'on_disk')
        
        if split_mode == 'on_fly':
            print("\n" + "="*60)
            print("SPLIT MODE: ON-FLY")
            print("Skipping physical dataset text split. Data will be split in memory.")
            print("="*60)
            return None, None, None
        if output_dir is None:
            output_dir = Path(data_dir).parent / "split"
        else:
            output_dir = Path(output_dir)
            
        train_dir = output_dir / "train"
        val_dir = output_dir / "val"
        test_dir = output_dir / "test"
        
        # If directories exist and contain files, assume split is done (unless force overwrite logic is added)
        # For safety, we'll clear them if they exist to ensure a fresh split
        if output_dir.exists():
            print(f"⚠ Split directory {output_dir} exists. Cleaning up for fresh split...")
            shutil.rmtree(output_dir)
            
        train_dir.mkdir(parents=True, exist_ok=True)
        val_dir.mkdir(parents=True, exist_ok=True)
        test_dir.mkdir(parents=True, exist_ok=True)
        
        print("\n" + "="*60)
        print("SPLITTING DATASET (TRAIN/VAL/TEST)")
        print("="*60)
        
        # Load all images first
        image_paths, labels, class_to_idx = self.load_dataset(data_dir)
        
        # Split indices
        train_paths, temp_paths, train_labels, temp_labels = train_test_split(
            image_paths, labels,
            test_size=(self.dataset_config['val_split'] + self.dataset_config['test_split']),
            random_state=self.dataset_config['random_seed'],
            stratify=labels
        )
        
        val_size_rel = self.dataset_config['val_split'] / (
            self.dataset_config['val_split'] + self.dataset_config['test_split']
        )
        
        val_paths, test_paths, val_labels, test_labels = train_test_split(
            temp_paths, temp_labels,
            test_size=1-val_size_rel,
            random_state=self.dataset_config['random_seed'],
            stratify=temp_labels
        )
        
        # Helper to copy files
        def copy_files(paths, labels, dest_root):
            # Invert class_to_idx to get names
            idx_to_class = {v: k for k, v in class_to_idx.items()}
            
            for img_path, label in zip(paths, labels):
                class_name = idx_to_class[label]
                dest_folder = dest_root / class_name
                dest_folder.mkdir(parents=True, exist_ok=True)
                
                src = Path(img_path)
                dst = dest_folder / src.name
                shutil.copy2(src, dst)

        print(f"Copying {len(train_paths)} images to train set...")
        copy_files(train_paths, train_labels, train_dir)
        
        print(f"Copying {len(val_paths)} images to val set...")
        copy_files(val_paths, val_labels, val_dir)
        
        print(f"Copying {len(test_paths)} images to test set...")
        copy_files(test_paths, test_labels, test_dir)
        
        print(f"✓ Data split complete at: {output_dir}")
        
        return str(train_dir), str(val_dir), str(test_dir)

    def remove_duplicates(self, data_dir: str) -> Tuple[List[str], List[int], Dict[str, int]]:
        """
        Remove duplicate images using perceptual image hashing (dHash).
        Visually identical images (even if resized or re-encoded) are detected and moved to a `duplicates/` directory.
        LOGIC: First scan all images and build hash dictionary, then identify and move duplicates.
        
        LOGIC:
        1. Scan all images and compute perceptual hashes (dHash)
        2. Group images by hash
        3. Keep the first occurrence and move the rest as duplicates

        Args:
            data_dir: Path to data directory
            
        Returns:
            image_paths: List of unique image file paths
            labels: List of corresponding labels
            class_to_idx: Mapping of class names to indices
        """
        image_paths = []
        labels = []
        class_to_idx = {}
        
        data_path = Path(data_dir)
        classes = sorted([d for d in data_path.iterdir() if d.is_dir() and d.name not in ['duplicates', 'processed', 'raw', '__pycache__']])
        
        # Create duplicates directory
        duplicates_base_dir = data_path / 'duplicates'
        duplicates_base_dir.mkdir(parents=True, exist_ok=True)
        
        image_extensions = ['.jpg', '.jpeg', '.png', '.JPG', '.PNG', '.JPEG', '.bmp', '.BMP', '.tif', '.TIF', '.tiff', '.TIFF']
        
        print("\n" + "="*60)
        print("SCANNING FOR DUPLICATE IMAGES")
        print("="*60)
        
        # STEP 1: First pass - compute hashes for all images without moving anything
        hash_to_paths = {}  # hash -> list of paths with same hash
        processed_files = set()
        
        for class_idx, class_dir in enumerate(classes):
            class_name = class_dir.name
            class_to_idx[class_name] = class_idx
            
            # Get all images in this class directory
            for ext in image_extensions:
                for img_path in class_dir.glob(f'*{ext}') :
                    # Check if file already processed (handles case-insensitive filesystems)
                    try:
                        abs_path = str(img_path.resolve())
                        if abs_path.lower() in processed_files:
                            continue
                        processed_files.add(abs_path.lower())
                    except Exception:
                        continue

                    try:

                        # Compute image hash
                        img_hash = self._compute_image_hash(str(img_path))
                        
                        # Store all paths with same hash
                        if img_hash not in hash_to_paths:
                            hash_to_paths[img_hash] = []
                        hash_to_paths[img_hash].append((str(img_path), class_name))
                        
                    except Exception as e:
                        print(f"⚠ Failed to process image {img_path}: {e}")
        
        # STEP 2: Second pass - identify and move duplicates
        duplicates_removed = 0
        duplicates_by_class = {}
        
        for class_idx, class_dir in enumerate(classes):
            class_name = class_dir.name
            duplicates_by_class[class_name] = 0
        
        # For each hash, if there are multiple images with same hash, move all but the first one
        for img_hash, paths_list in hash_to_paths.items():
            if len(paths_list) > 1:
                # Found duplicates - keep first, move rest
                print(f"\n✓ Found {len(paths_list) - 1} duplicate(s) for hash {img_hash[:8]}...")
                
                # Keep first occurrence (add to image_paths)
                first_path, first_class = paths_list[0]
                class_idx = list(class_to_idx.values())[list(class_to_idx.keys()).index(first_class)]
                image_paths.append(first_path)
                labels.append(class_idx)
                
                # Move remaining duplicates
                for dup_path, dup_class in paths_list[1:]:
                    try:
                        # Create class-specific duplicates directory
                        class_duplicates_dir = duplicates_base_dir / dup_class
                        class_duplicates_dir.mkdir(parents=True, exist_ok=True)
                        
                        # Move duplicate file
                        dup_path_obj = Path(dup_path)
                        destination = class_duplicates_dir / dup_path_obj.name
                        dup_path_obj.rename(destination)
                        
                        duplicates_removed += 1
                        duplicates_by_class[dup_class] += 1
                        
                        print(f"  ↪ Moved duplicate: {dup_class}/{dup_path_obj.name} → duplicates/{dup_class}/")
                    except Exception as move_error:
                        print(f"⚠ Failed to move duplicate {dup_path}: {move_error}")
            else:
                # No duplicates for this hash - keep the image
                first_path, first_class = paths_list[0]
                class_idx = list(class_to_idx.values())[list(class_to_idx.keys()).index(first_class)]
                image_paths.append(first_path)
                labels.append(class_idx)
        
        print("\n" + "="*60)
        print("DUPLICATE REMOVAL SUMMARY")
        print("="*60)
        print(f"✓ Total duplicates found and moved: {duplicates_removed}")
        if duplicates_removed > 0:
            print(f"✓ Duplicates by class:")
            for class_name, count in duplicates_by_class.items():
                if count > 0:
                    print(f"  - {class_name}: {count} duplicates → duplicates/{class_name}/")
        else:
            print(f"✓ No duplicates found - dataset is clean!")
        
        print(f"✓ Total unique images: {len(image_paths)}")
        print(f"✓ Classes found: {list(class_to_idx.keys())}")
        print("="*60)
        
        return image_paths, labels, class_to_idx
    
    def _compute_image_hash(self, img_path: str, hash_size: int = 8) -> str:
        """
        Compute perceptual hash (dHash) of image for duplicate detection.
        Robust to resizing, format changes, and minor color variations.
        
        Args:
            img_path: Path to image file
            hash_size: Size for hashing (default 8 produces 64-bit hash)
            
        Returns:
            Hex string representing the image hash
        """
        # Read image using numpy and decode (safe for Windows paths with special chars)
        # Read as grayscale directly
        with open(img_path, "rb") as f:
            file_bytes = np.asarray(bytearray(f.read()), dtype=np.uint8)
            image = cv2.imdecode(file_bytes, cv2.IMREAD_GRAYSCALE)
        
        if image is None:
            raise ValueError(f"Failed to decode image: {img_path}")
            
        # Resize to (width=hash_size+1, height=hash_size)
        # dHash calculates difference between adjacent pixels
        resized = cv2.resize(image, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
        
        # Compute differences: pixel[x] > pixel[x+1]
        diff = resized[:, 1:] > resized[:, :-1]
        
        # Convert binary array to hex string
        decimal_value = 0
        for index, value in enumerate(diff.flatten()):
            if value:
                decimal_value += 1 << index
                
        return f"{decimal_value:016x}"
    
    def _calculate_blur_variance(self, image: np.ndarray) -> float:
        """
        Calculate the variance of the Laplacian of the image.
        Low variance indicates a blurry image.
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image
        return cv2.Laplacian(gray, cv2.CV_64F).var()
    
    def _calculate_avg_brightness(self, image: np.ndarray) -> float:
        """
        Calculate the average brightness of the image.
        """
        if len(image.shape) == 3:
            hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
            return np.mean(hsv[:, :, 2])
        else:
            return np.mean(image)
    
    def remove_corrupted_images(self, data_dir: str) -> Dict[str, int]:
        """
        Scan for corrupted images that cannot be opened or decoded.
        Moves them to 'corrupted_image' folder in parent directory.

        Args:
            data_dir: Path to data directory

        Returns:
            Dictionary with count of corrupted images removed per class
        """
        data_path = Path(data_dir)
        corrupted_dir = data_path.parent / 'corrupted_image'
        corrupted_dir.mkdir(parents=True, exist_ok=True)

        classes = sorted([d for d in data_path.iterdir()
                         if d.is_dir() and d.name not in ['duplicates', 'unwanted_image', 'corrupted_image']])

        print("\n" + "="*60)
        print("SCANNING FOR CORRUPTED IMAGES")
        print("="*60)

        corrupted_counts = {}
        total_corrupted = 0

        for class_dir in classes:
            class_name = class_dir.name
            corrupted_counts[class_name] = 0

            # Create corresponding corrupted class directory
            corrupted_class_dir = corrupted_dir / class_name

            # Get all images in this class
            unique_images = set()
            for ext in self.image_extensions:
                unique_images.update(class_dir.glob(f'*{ext}'))
            class_images = sorted(list(unique_images))

            for img_path in class_images:
                is_corrupted = False

                # Test 1: Try opening with PIL
                try:
                    with Image.open(img_path) as img:
                        img.verify()  # Verify that it's actually an image
                except Exception as e:
                    print(f"  ⚠ PIL verification failed: {class_name}/{img_path.name} - {e}")
                    is_corrupted = True

                # Test 2: Try decoding with OpenCV if PIL passed
                if not is_corrupted:
                    try:
                        with open(img_path, "rb") as f:
                            file_bytes = np.asarray(bytearray(f.read()), dtype=np.uint8)
                            img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

                        if img is None:
                            print(f"  ⚠ OpenCV decode failed: {class_name}/{img_path.name}")
                            is_corrupted = True
                        elif img.size == 0:
                            print(f"  ⚠ Empty image: {class_name}/{img_path.name}")
                            is_corrupted = True
                    except Exception as e:
                        print(f"  ⚠ OpenCV error: {class_name}/{img_path.name} - {e}")
                        is_corrupted = True

                # Move corrupted image
                if is_corrupted:
                    try:
                        corrupted_class_dir.mkdir(parents=True, exist_ok=True)
                        dest = corrupted_class_dir / img_path.name
                        img_path.rename(dest)

                        corrupted_counts[class_name] += 1
                        total_corrupted += 1
                        print(f"  ↪ Moved corrupted image: {class_name}/{img_path.name} → corrupted_image/{class_name}/")
                    except Exception as move_error:
                        print(f"  ⚠ Failed to move corrupted image {img_path}: {move_error}")

        print("\n" + "="*60)
        print("CORRUPTED IMAGE REMOVAL SUMMARY")
        print("="*60)
        print(f"✓ Total corrupted images found and moved: {total_corrupted}")
        if total_corrupted > 0:
            print(f"✓ Corrupted images by class:")
            for class_name, count in corrupted_counts.items():
                if count > 0:
                    print(f"  - {class_name}: {count} corrupted → corrupted_image/{class_name}/")
        else:
            print(f"✓ No corrupted images found - all images are valid!")
        print("="*60)

        return corrupted_counts

    def filter_low_quality_images(self, data_dir: str) -> Dict[str, int]:
        """
        Filter out images that are too blurry or have extreme brightness.
        Moves them to 'unwanted_image' folder.
        
        Args:
            data_dir: Path to data directory
            
        Returns:
            Dictionary of removed counts by reason
        """
        data_path = Path(data_dir)
        unwanted_dir = data_path.parent / 'unwanted_image'
        unwanted_dir.mkdir(parents=True, exist_ok=True)
        
        classes = sorted([d for d in data_path.iterdir() if d.is_dir() and d.name != 'duplicates'])
        image_extensions = ['.jpg', '.jpeg', '.png', '.JPG', '.PNG', '.JPEG', '.bmp', '.BMP', '.tif', '.TIF', '.tiff', '.TIFF']
        
        blur_thresh = self.quality_control_config.get('blur_threshold', 100.0)
        bright_min = self.quality_control_config.get('brightness_min', 40.0)
        bright_max = self.quality_control_config.get('brightness_max', 220.0)
        
        print("\n" + "="*60)
        print("QUALITY CONTROL CHECK")
        print("="*60)
        print(f"Thresholds: Blur < {blur_thresh}, Brightness < {bright_min} or > {bright_max}")
        
        removed_counts = {'blur': 0, 'dark': 0, 'bright': 0}
        total_removed = 0
        
        for class_dir in classes:
            class_name = class_dir.name
            
            # Create corresponding unwanted class directory
            unwanted_class_dir = unwanted_dir / class_name
            
            # Get all images in this class (deduplicated)
            unique_images = set()
            for ext in image_extensions:
                unique_images.update(class_dir.glob(f'*{ext}'))
            class_images = sorted(list(unique_images))
            
            for img_path in class_images:
                try:
                    # Read image with OpenCV
                    # imread might fail on some non-ascii paths on Windows, but python 3.6+ handles it better usually.
                    # Using numpy fromfile to be safe as in _compute_image_hash
                    with open(img_path, "rb") as f:
                        file_bytes = np.asarray(bytearray(f.read()), dtype=np.uint8)
                        img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
                    
                    if img is None:
                        print(f"⚠ Failed to decode image: {img_path}")
                        continue
                    
                    # Check Blur
                    variance = self._calculate_blur_variance(img)
                    is_blurry = variance < blur_thresh
                    
                    # Check Brightness
                    brightness = self._calculate_avg_brightness(img)
                    is_too_dark = brightness < bright_min
                    is_too_bright = brightness > bright_max
                    
                    reason = None
                    if is_blurry:
                        reason = 'blur'
                    elif is_too_dark:
                        reason = 'dark'
                    elif is_too_bright:
                        reason = 'bright'
                        
                    if reason:
                        unwanted_class_dir.mkdir(parents=True, exist_ok=True)
                        
                        # Move file
                        dest = unwanted_class_dir / img_path.name
                        img_path.rename(dest)
                        
                        removed_counts[reason] += 1
                        total_removed += 1
                        print(f"  ↪ Moved {reason} image ({variance if reason=='blur' else brightness:.1f}): {class_name}/{img_path.name}")
                        
                except Exception as e:
                    print(f"⚠ Error processing {img_path}: {e}")
        
        print("\n" + "="*60)
        print("QUALITY CONTROL SUMMARY")
        print("="*60)
        print(f"✓ Total images removed: {total_removed}")
        print(f"  - Blurry: {removed_counts['blur']}")
        print(f"  - Too Dark: {removed_counts['dark']}")
        print(f"  - Too Bright: {removed_counts['bright']}")
        print("="*60)
        
        return removed_counts
    
    def count_images(self, data_dir: str) -> Dict[str, int]:
        """
        Count total number of images per class.
        Deduplicates files since glob patterns are case-insensitive on Windows.
        
        Args:
            data_dir: Path to data directory
            
        Returns:
            Dictionary mapping class names to image counts
        """
        image_counts = {}
        data_path = Path(data_dir)
        
        # Get all classes (subdirectories), excluding special directories
        classes = sorted([
            d for d in data_path.iterdir() 
            if d.is_dir() and d.name not in ['processed', 'raw', '__pycache__', 'duplicates']
        ])
        
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff']
        
        for class_dir in classes:
            class_name = class_dir.name
            # Use set to avoid counting same file multiple times (Windows glob is case-insensitive)
            unique_images = set()
            
            for ext in image_extensions:
                # Glob for both lowercase and uppercase extensions
                unique_images.update(class_dir.glob(f'*{ext}'))
                unique_images.update(class_dir.glob(f'*{ext.upper()}'))
            
            image_counts[class_name] = len(unique_images)
        
        return image_counts
    
    def apply_augmentation_to_image(self, image: Image.Image) -> Image.Image:
        """
        Apply ONE random augmentation from the available configuration options
        to a single image. This ensures diversity by randomly selecting and
        applying a single transformation.
        
        Args:
            image: PIL Image object
            
        Returns:
            A single augmented PIL Image
        """
        aug_config = self.config.AUGMENTATION_CONFIG_ADVANCED
        
        # Build a list of possible actions based on config
        possible_actions = []
        
        # Rotations
        if aug_config.get('rotation_range'):
            rot_range = aug_config['rotation_range']
            possible_actions.append(('rotate_random', rot_range))
            
        # Flips
        if aug_config.get('horizontal_flip'):
            possible_actions.append(('flip_h', None))
        if aug_config.get('vertical_flip'):
            possible_actions.append(('flip_v', None))
            
        # Color adjustments
        if aug_config.get('brightness_range'):
            possible_actions.append(('brightness_random', aug_config['brightness_range']))
        if aug_config.get('contrast_range'):
            possible_actions.append(('contrast_random', aug_config['contrast_range']))
        if aug_config.get('saturation_range'):
            possible_actions.append(('saturation_random', aug_config['saturation_range']))
        
        # Noise
        if aug_config.get('add_noise'):
            possible_actions.append(('add_noise', aug_config.get('noise_factor', 0.05)))
            
        # Select one random action
        if not possible_actions:
            return image # Return original if no actions configured
            
        action_type, action_param = random.choice(possible_actions)
        
        try:
            aug_img = image.copy()
            if action_type == 'rotate_random':
                # action_param is (min, max)
                angle = random.uniform(action_param[0], action_param[1])
                return aug_img.rotate(angle, expand=False)
            elif action_type == 'flip_h':
                return aug_img.transpose(Image.FLIP_LEFT_RIGHT)
            elif action_type == 'flip_v':
                return aug_img.transpose(Image.FLIP_TOP_BOTTOM)
            elif action_type == 'brightness_random':
                factor = random.uniform(action_param[0], action_param[1])
                return self._adjust_brightness(aug_img, factor)
            elif action_type == 'contrast_random':
                factor = random.uniform(action_param[0], action_param[1])
                return self._adjust_contrast(aug_img, factor)
            elif action_type == 'saturation_random':
                factor = random.uniform(action_param[0], action_param[1])
                return self._adjust_saturation(aug_img, factor)
            elif action_type == 'add_noise':
                img_array = np.array(aug_img)
                noise = np.random.normal(0, 255 * action_param, img_array.shape)
                img_array = img_array + noise
                return Image.fromarray(np.clip(img_array, 0, 255).astype(np.uint8))
            else:
                return aug_img # Should not happen
                
        except Exception as e:
            print(f"⚠ Failed to apply random augmentation {action_type}: {e}")
            return image
    
    def _adjust_brightness(self, image: Image.Image, factor: float) -> Image.Image:
        """Adjust image brightness."""
        from PIL import ImageEnhance
        enhancer = ImageEnhance.Brightness(image)
        return enhancer.enhance(factor)
    
    def _adjust_contrast(self, image: Image.Image, factor: float) -> Image.Image:
        """Adjust image contrast."""
        from PIL import ImageEnhance
        enhancer = ImageEnhance.Contrast(image)
        return enhancer.enhance(factor)
    
    def _adjust_saturation(self, image: Image.Image, factor: float) -> Image.Image:
        """Adjust image saturation."""
        from PIL import ImageEnhance
        enhancer = ImageEnhance.Color(image)
        return enhancer.enhance(factor)
    
    def augment_dataset(self, data_dir: str, output_dir: str = None) -> Dict[str, int]:
        """
        Unified dataset augmentation function.
        Controlled by config.DATASET_AUGMENTATION_STRATEGY.
        
        Strategy Modes:
            - 'balance': Augment to match a target count (e.g., max class size).
            - 'fixed_add': Add a fixed number of augmented images to every class.
            - None: No augmentation, just copy original data.
            
        Args:
            data_dir: Source directory with class subfolders.
            output_dir: Destination directory (will be cleared/created).
            
        Returns:
            Dictionary of final image counts per class.
        """
        data_path = Path(data_dir)
        if output_dir is None:
            output_dir = Path(data_dir).parent / "processed" / "augmented"
        else:
            output_dir = Path(output_dir)
            
        # Clean output directory
        if output_dir.exists():
             shutil.rmtree(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Get Strategy
        strategy = self.augmentation_strategy
        mode = strategy.get('mode', None)
        
        print("\n" + "="*60)
        print("DATASET AUGMENTATION")
        print("="*60)
        print(f"Strategy Mode: {mode}")
        
        # Count current images
        image_counts = self.count_images(data_dir)
        print("\nOriginal Image Counts:")
        for class_name, count in image_counts.items():
            print(f"  {class_name}: {count}")
            
        # Determine target counts per class
        target_counts = {}
        if mode == 'balance':
            if strategy['balance_target'] == 'max':
                target_val = max(image_counts.values())
            else:
                target_val = int(strategy['balance_target'])
            
            for cls, count in image_counts.items():
                target_counts[cls] = max(count, target_val) # Don't delete if we have more
                
        elif mode == 'fixed_add':
            amount = strategy['fixed_amount']
            for cls, count in image_counts.items():
                target_counts[cls] = count + amount
                
        else: # None or invalid
            target_counts = image_counts # Just keep original count
            
        # Processing Loop
        crop_classes = sorted([
            d for d in data_path.iterdir() 
            if d.is_dir() and d.name not in ['processed', 'raw', '__pycache__', 'duplicates']
        ])
        
        final_counts = {}
        image_extensions = ['.jpg', '.jpeg', '.png', '.JPG', '.PNG', '.JPEG', '.bmp', '.BMP', '.tif', '.TIF', '.tiff', '.TIFF']
        
        print("\nProcessing Classes...")
        for crop_dir in crop_classes:
            class_name = crop_dir.name
            class_output = output_dir / class_name
            class_output.mkdir(parents=True, exist_ok=True)
            
            # Get original images
            unique_images = set()
            for ext in image_extensions:
                unique_images.update(crop_dir.glob(f'*{ext}'))
            class_images = sorted(list(unique_images))
            current_count = len(class_images)
            
            # 1. Copy Originals
            for img_path in class_images:
                try:
                    # We copy using PIL to ensure consistency, or shutil for speed.
                    # Using PIL to standardize format/strip metadata if needed, but shutil is faster.
                    # Let's use PIL to ensure valid images are passed.
                    img = Image.open(img_path).convert('RGB')
                    img.save(class_output / img_path.name)
                except Exception as e:
                    print(f"⚠ Failed to copy {img_path}: {e}")

            # 2. Augment if needed
            target = target_counts.get(class_name, current_count)
            needed = target - current_count
            
            if needed > 0 and mode is not None:
                print(f"  {class_name}: Generating {needed} augmented images...")
                aug_count = 0
                retries = 0
                max_retries = needed * 2 # Prevent infinite loops
                
                while aug_count < needed and retries < max_retries:
                     # Pick random original
                    original_img_path = random.choice(class_images)
                    try:
                        img = Image.open(original_img_path).convert('RGB')
                        augmented_img = self.apply_augmentation_to_image(img)
                        
                        stem = original_img_path.stem
                        # Clean stem if it was already augmented (unlikely in this flow, but good practice)
                        if '_aug_' in stem: stem = stem.split('_aug_')[0]
                            
                        aug_filename = f"{stem}_aug_{aug_count}.jpg"
                        augmented_img.save(class_output / aug_filename, quality=95)
                        aug_count += 1
                        
                    except Exception as e:
                        print(f"    ⚠ Augmentation failed for {original_img_path.name}: {e}")
                        
                    retries += 1
                
                final_counts[class_name] = current_count + aug_count
            else:
                print(f"  {class_name}: No augmentation needed.")
                final_counts[class_name] = current_count

        print("\n" + "="*60)
        return final_counts
    
    def load_dataset(self, data_dir: str = None) -> Tuple[List[str], List[int], Dict[str, int]]:
        """Load images and labels from the specified data_dir.
        Assumes directory structure: root/class_name/images.jpg
        
        Args:
            data_dir: Path to the directory containing class subfolders.
            
        Returns:
            image_paths: List of image file paths
            labels: List of corresponding labels
            class_to_idx: Mapping of class names to indices
        """
            
        print(f"Starting data loading from: {data_dir}")
        image_paths = []
        labels = []
        class_to_idx = {}
        
        data_path = Path(data_dir)
        
        
        # Get classes (subdirectories)
        classes = sorted([
            d for d in data_path.iterdir() 
            if d.is_dir() and d.name not in ['duplicates', 'raw', '__pycache__', 'unwanted_image']
        ])
        
        for class_idx, class_dir in enumerate(classes):
            class_name = class_dir.name
            class_to_idx[class_name] = class_idx
            
            # Collect all images
            class_images = []
            for ext in self.image_extensions:
                # Case insensitive globbing for extensions
                class_images.extend(list(class_dir.glob(f'*{ext}')))
                if ext.islower():
                     class_images.extend(list(class_dir.glob(f'*{ext.upper()}')))
            
            # Remove duplicates from the list (same file matched multiple times?)
            # glob matches exact paths, but if extensions overlap (e.g. .jpg and .JPG if filesystem is case sensitive but patterns aren't?)
            # Actually, just using a set for paths is safer
            class_images = sorted(list(set([str(p) for p in class_images])))
            
            print(f"  - Found {len(class_images)} images in class '{class_name}'")
            
            for img_path in class_images:
                image_paths.append(img_path)
                labels.append(class_idx)
                
        return image_paths, labels, class_to_idx
    
    def get_transforms(self, split: str = 'train') -> transforms.Compose:
        """
        Get data augmentation transforms.
        Includes: resizing to 224x224, augmentation, and normalization.
        
        Args:
            split: 'train', 'val', or 'test'
            
        Returns:
            Composed transforms
        """
        aug_config = self.augmentation_config.get(split, self.augmentation_config['val_test'])
        
        transform_list = []
        
        # Resize to 224x224
        transform_list.append(transforms.Resize(self.dataset_config['image_size']))
        
        # Determine if we should apply on-fly augmentation
        use_on_fly = (self.augmentation_selection in ['on_fly', 'both'])
        
        # Training augmentations
        if split == 'train' and use_on_fly:
            if aug_config.get('rotation'):
                transform_list.append(
                    transforms.RandomRotation(aug_config['rotation'])
                )
            if aug_config.get('horizontal_flip'):
                transform_list.append(
                    transforms.RandomHorizontalFlip(0.5)
                )
            if aug_config.get('vertical_flip'):
                transform_list.append(
                    transforms.RandomVerticalFlip(0.5)
                )
            if aug_config.get('brightness') or aug_config.get('contrast'):
                transform_list.append(
                    transforms.ColorJitter(
                        brightness=aug_config.get('brightness', 0),
                        contrast=aug_config.get('contrast', 0),
                        saturation=aug_config.get('saturation', 0),
                        hue=aug_config.get('hue', 0)
                    )
                )
            if aug_config.get('zoom'):
                transform_list.append(
                    transforms.RandomAffine(
                        degrees=0,
                        scale=(1 - aug_config['zoom'], 1 + aug_config['zoom'])
                    )
                )
        
        # Convert to tensor
        transform_list.append(transforms.ToTensor())
        
        # Normalization with ImageNet statistics
        transform_list.append(
            transforms.Normalize(
                mean=self.dataset_config['normalize_mean'],
                std=self.dataset_config['normalize_std']
            )
        )
        
        return transforms.Compose(transform_list)
    
    def prepare_dataloaders(self, 
                           data_dir: str = None,
                           train_dir: str = None,
                           val_dir: str = None,
                           test_dir: str = None,
                           batch_size: int = None,
                           num_workers: int = None) -> Tuple[DataLoader, DataLoader, DataLoader, Dict]:
        """
        Prepare train, validation, and test dataloaders.
        Supports two modes:
        1. Pre-split directories (RECOMMENDED): Provide train_dir, val_dir, test_dir
        2. Auto-split (LEGACY): Provide data_dir, splits data in memory (RISK OF LEAKAGE IF AUGMENTED)
        
        Args:
            data_dir: Optional path to combined data directory (Legacy mode)
            train_dir: Path to training data directory
            val_dir: Path to validation data directory
            test_dir: Path to test data directory
            batch_size: Batch size (uses config if None)
            num_workers: Number of workers (uses config if None)
            
        Returns:
            train_loader, val_loader, test_loader, class_to_idx mapping
        """
        batch_size = batch_size or self.config.TRAINING_CONFIG['batch_size']
        num_workers = num_workers or self.config.TRAINING_CONFIG['num_workers']
        pin_memory = self.config.TRAINING_CONFIG['pin_memory']
        
        train_paths, train_labels = [], []
        val_paths, val_labels = [], []
        test_paths, test_labels = [], []
        class_to_idx = {}

        if train_dir and val_dir and test_dir:
            print(f"Loading pre-split data from:\n  Train: {train_dir}\n  Val: {val_dir}\n  Test: {test_dir}")
            
            # Load each split independently
            # Note: We need to ensure class_to_idx is consistent across all splits.
            # We'll build it from the train directory and verify others match.
            
            # Load Train
            t_paths, t_labels, class_to_idx = self.load_dataset(train_dir)
            train_paths.extend(t_paths)
            train_labels.extend(t_labels)
            
            # Load Val (using same class mapping)
            v_paths, v_labels, v_map = self.load_dataset(val_dir)
            # Verify maps align roughly (names should match)
            if set(class_to_idx.keys()) != set(v_map.keys()):
                print("⚠ Warning: Validation classes differ from Training classes!")
            
            # Re-map validation labels to match training indices just in case directory order differs
            v_labels_remapped = []
            for path in v_paths:
                # Extract class name from path (parent folder name)
                cname = Path(path).parent.name
                if cname in class_to_idx:
                    v_labels_remapped.append(class_to_idx[cname])
                else:
                    print(f"⚠ Skip val image {path}: class {cname} not in train set")
            
            val_paths.extend(v_paths)
            val_labels.extend(v_labels_remapped)
            
            # Load Test
            test_p, test_l, t_map = self.load_dataset(test_dir)
            
            t_labels_remapped = []
            for path in test_p:
                cname = Path(path).parent.name
                if cname in class_to_idx:
                    t_labels_remapped.append(class_to_idx[cname])
            
            test_paths.extend(test_p)
            test_labels.extend(t_labels_remapped)
            
        else:
            print("⚠ Using LEGACY auto-split mode (splitting single directory). Ensure this data is not already augmented!")
            # Load dataset
            image_paths, labels, class_to_idx = self.load_dataset(data_dir)
            
            # Split data: train -> train+val, then split again
            train_paths, temp_paths, train_labels, temp_labels = train_test_split(
                image_paths, labels,
                test_size=(self.dataset_config['val_split'] + self.dataset_config['test_split']),
                random_state=self.dataset_config['random_seed'],
                stratify=labels
            )
            
            # Split remaining into val and test
            val_size = self.dataset_config['val_split'] / (
                self.dataset_config['val_split'] + self.dataset_config['test_split']
            )
            val_paths, test_paths, val_labels, test_labels = train_test_split(
                temp_paths, temp_labels,
                test_size=1-val_size,
                random_state=self.dataset_config['random_seed'],
                stratify=temp_labels
            )
        
        # Create datasets
        train_dataset = ImageDataset(
            train_paths, train_labels,
            transforms=self.get_transforms('train')
        )
        val_dataset = ImageDataset(
            val_paths, val_labels,
            transforms=self.get_transforms('val_test')
        )
        test_dataset = ImageDataset(
            test_paths, test_labels,
            transforms=self.get_transforms('val_test')
        )
        
        # Create dataloaders
        train_loader = DataLoader(
            train_dataset, batch_size=batch_size, shuffle=True,
            num_workers=num_workers, pin_memory=pin_memory
        )
        val_loader = DataLoader(
            val_dataset, batch_size=batch_size, shuffle=False,
            num_workers=num_workers, pin_memory=pin_memory
        )
        test_loader = DataLoader(
            test_dataset, batch_size=batch_size, shuffle=False,
            num_workers=num_workers, pin_memory=pin_memory
        )
        
        print(f"✓ Train set: {len(train_dataset)} images")
        print(f"✓ Val set: {len(val_dataset)} images")
        print(f"✓ Test set: {len(test_dataset)} images")
        
        return train_loader, val_loader, test_loader, class_to_idx