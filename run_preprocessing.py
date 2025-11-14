import os
import sys
import glob
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Add project root to Python path
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)

# Now we can import our modules
from scripts.data_preprocessing import *
from src.utils.image_processing import RetinalImageProcessor

# Define paths
base_dir = os.path.dirname(os.path.abspath(__file__))
train_dir = os.path.join(base_dir, "data/processed/train")
test_dir = os.path.join(base_dir, "data/processed/test")

def main():
    # Initialize the image processor
    processor = RetinalImageProcessor()
    
    # Get all image files from the training directory
    image_files = glob.glob(os.path.join(train_dir, "*.jpg"))
    if not image_files:
        image_files = glob.glob(os.path.join(train_dir, "*.png"))
    
    if not image_files:
        print("No image files found in the training directory.")
        return
    
    print(f"Working with {len(image_files)} images")
    print("Image examples:")
    
    # Process and display sample images
    for i, img_path in enumerate(image_files[:3]):
        # Get just the filename
        img_name = os.path.basename(img_path)
        print(img_name)
        
        # Read and process the image
        image = cv2.imread(img_path)
        if image is None:
            print(f"Could not read image: {img_path}")
            continue
        
        # Apply preprocessing
        processed_image, metadata = processor.preprocess_image(image)
        
        # Display the image (convert from BGR to RGB for display)
        plt.figure(figsize=(5, 5))
        plt.imshow(cv2.cvtColor(processed_image, cv2.COLOR_BGR2RGB))
        plt.axis('off')
        plt.show()
        
        # Print some information about the image
        quality = metadata['quality_metrics']['overall_quality']
        is_inverted = metadata['orientation']['is_inverted']
        
        print(f"Quality score: {quality:.2f}")
        print(f"Was inverted: {is_inverted}")
        print("...")

if __name__ == "__main__":
    main()