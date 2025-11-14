import os
import sys

# Add project root to Python path using absolute path resolution
script_path = os.path.abspath(__file__)
project_root = os.path.dirname(os.path.dirname(script_path))
sys.path.append(project_root)

import glob
import logging
from collections import defaultdict
import cv2
import numpy as np
from src.utils.image_processing import RetinalImageProcessor
from src.utils.image_validator import ImageValidator

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

# Using absolute paths instead of relative paths
base_dir = "/Users/pritam/Documents/College/3rd Year/6th Sem/IDP/Diabetic IDP Project"
train_dir = os.path.join(base_dir, "data/processed/train")
test_dir = os.path.join(base_dir, "data/processed/test")

def analyze_dataset(directory):
    images = os.listdir(directory)
    total_images = len(images)
    file_types = defaultdict(int)
    eye_distribution = {"left": 0, "right": 0, "other": 0}
    image_sizes = []
    corrupted_files = []
    quality_stats = defaultdict(int)
    orientation_stats = defaultdict(int)
    
    # Initialize processors
    processor = RetinalImageProcessor()
    validator = ImageValidator()
    
    # First validate all images in the directory
    validation_results = validator.validate_image_batch(directory)
    logging.info(validator.get_validation_summary())

    for img in images:
        # Check file type
        ext = os.path.splitext(img)[1].lower()
        file_types[ext] += 1
        
        # Check eye distribution
        if "left" in img.lower():
            eye_distribution["left"] += 1
        elif "right" in img.lower():
            eye_distribution["right"] += 1
        else:
            eye_distribution["other"] += 1
            
        # Process image and gather statistics
        img_path = os.path.join(directory, img)
        file_size = os.path.getsize(img_path) / (1024 * 1024)  # Size in MB
        
        # Skip processing if image was identified as corrupted
        if any(cf['file'] == img for cf in validation_results['corrupted_images']):
            corrupted_files.append(img)
            continue
            
        try:
            # Verify image integrity first
            is_valid, error_msg = validator.verify_jpeg_integrity(img_path)
            if not is_valid:
                logging.error(f"Image validation failed for {img}: {error_msg}")
                corrupted_files.append(img)
                continue
                
            image = cv2.imread(img_path)
            if image is not None:
                height, width = image.shape[:2]
                image_sizes.append((width, height, file_size))
                
                # Process image with RetinalImageProcessor
                _, metadata = processor.preprocess_image(image)
                
                # Update quality statistics
                quality_score = metadata['quality_metrics']['overall_quality']
                if quality_score < 0.3:
                    quality_stats['poor'] += 1
                elif quality_score < 0.7:
                    quality_stats['moderate'] += 1
                else:
                    quality_stats['good'] += 1
                    
                # Update orientation statistics
                if metadata['orientation']['is_inverted']:
                    orientation_stats['inverted'] += 1
                else:
                    orientation_stats['normal'] += 1
            else:
                logging.error(f"Failed to read image {img} with OpenCV")
                corrupted_files.append(img)
        except Exception as e:
            logging.error(f"Error processing image {img}: {e}")
            corrupted_files.append(img)

    return total_images, dict(file_types), eye_distribution, image_sizes, corrupted_files, dict(quality_stats), dict(orientation_stats)

# Analyze both directories
train_count, train_types, train_eyes, train_sizes, train_corrupted, train_quality, train_orientation = analyze_dataset(train_dir)
test_count, test_types, test_eyes, test_sizes, test_corrupted, test_quality, test_orientation = analyze_dataset(test_dir)

print("\nDataset Analysis:")
print(f"Training Images: {train_count}")
print(f"- Left eyes: {train_eyes['left']}")
print(f"- Right eyes: {train_eyes['right']}")
print(f"\nTesting Images: {test_count}")
print(f"- Left eyes: {test_eyes['left']}")
print(f"- Right eyes: {test_eyes['right']}")

# Verify paths exist
if not os.path.exists(train_dir) or not os.path.exists(test_dir):
    print("⚠️ One or more directories don't exist!")
    
# Check for empty directories
if train_count == 0 or test_count == 0:
    print("⚠️ One or more directories are empty!")

# Add after the existing print statements:
print("\nDetailed Analysis:")
print(f"File types found in training: {train_types}")
print(f"File types found in testing: {test_types}")

# Fix the other check
if train_eyes['other'] > 0:
    print(f"⚠️ Warning: {train_eyes['other']} files don't follow left/right naming convention")

if train_eyes['left'] != train_eyes['right']:
    print("⚠️ Warning: Unequal number of left and right eye images in training set")
if test_eyes['left'] != test_eyes['right']:
    print("⚠️ Warning: Unequal number of left and right eye images in test set")

# Add after the existing print statements:
if train_corrupted:
    print(f"\nCorrupted files in training set: {len(train_corrupted)}")
    print(train_corrupted)

if test_corrupted:
    print(f"\nCorrupted files in testing set: {len(test_corrupted)}")
    print(test_corrupted)

# Print quality and orientation statistics
print("\nImage Quality Statistics:")
print(f"Training set: {train_quality}")
print(f"Testing set: {test_quality}")

print("\nImage Orientation Statistics:")
print(f"Training set: {train_orientation}")
print(f"Testing set: {test_orientation}")
