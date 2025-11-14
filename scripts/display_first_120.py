import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import cv2

# Add project root to Python path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(project_root)

from src.utils.image_processing import RetinalImageProcessor

def display_first_120_images(data_dir, labels_file, grid_size=(10, 12)):
    """Display first 120 images in a grid layout with their severity levels"""
    # Initialize the image processor
    processor = RetinalImageProcessor()
    
    # Verify data directory exists
    if not os.path.exists(data_dir):
        raise ValueError(f"Data directory not found: {data_dir}")
    
    # Verify labels file exists
    if not os.path.exists(labels_file):
        raise ValueError(f"Labels file not found: {labels_file}")

    
    # Read labels
    labels_df = pd.read_csv(labels_file)
    
    # Sort by image name and take first 120 images
    labels_df = labels_df.sort_values('image')
    display_df = labels_df.head(120)
    
    # Create figure
    fig = plt.figure(figsize=(20, 24))
    plt.suptitle('First 120 Images with Severity Levels', fontsize=16)
    
    for idx, (_, row) in enumerate(display_df.iterrows()):
        if idx >= grid_size[0] * grid_size[1]:  # Check against grid size
            break
            
        # Find image path with proper extension handling
        img_name = row['image']
        name_without_ext = os.path.splitext(img_name)[0]
        
        # Try different combinations of suffixes and extensions
        possible_names = []
        # First try exact name from CSV
        possible_names.append(img_name)
        
        # Then try with _left/_right suffixes if not already present
        if '_left' not in name_without_ext and '_right' not in name_without_ext:
            possible_names.extend([f"{name_without_ext}_left", f"{name_without_ext}_right"])
        
        # Try all possible names and extensions
        img_path = None
        tried_paths = []
        for name in possible_names:
            base_name = os.path.splitext(name)[0]  # Remove any existing extension
            base_path = os.path.join(data_dir, base_name)
            for ext in ['.jpeg', '.jpg', '.png']:
                test_path = base_path + ext
                tried_paths.append(test_path)
                if os.path.exists(test_path):
                    img_path = test_path
                    break
            if img_path:
                break
                
        if img_path is None:
            print(f"Could not find image file for {img_name}")
            print(f"Tried the following paths:\n" + "\n".join(tried_paths))
                
        if img_path is None:
            print(f"Could not find image file for {img_name} with any supported extension")
            plt.subplot(grid_size[0], grid_size[1], idx + 1)
            plt.text(0.5, 0.5, 'Image not found',
                     ha='center', va='center')
            plt.axis('off')
            continue
        
        try:
            # Read and process image
            image = cv2.imread(img_path)
            if image is None:
                raise ValueError(f"Could not read image: {img_path}")
                
            # Preprocess image
            processed_image, _ = processor.preprocess_image(image)
            
            # Convert BGR to RGB for display
            display_image = cv2.cvtColor(processed_image, cv2.COLOR_BGR2RGB)
            
            # Create subplot
            plt.subplot(grid_size[0], grid_size[1], idx + 1)
            plt.imshow(display_image)
            plt.axis('off')
            plt.title(f'Level {row["level"]}', fontsize=8)
            
        except Exception as e:
            print(f"Error processing image {img_path}: {str(e)}")
            plt.subplot(grid_size[0], grid_size[1], idx + 1)
            plt.text(0.5, 0.5, 'Error loading image',
                     ha='center', va='center')
            plt.axis('off')
    
    plt.tight_layout()
    plt.show()

def main():
    # Set up paths
    data_dir = os.path.join(project_root, 'data', 'processed', 'train')
    labels_file = os.path.join(project_root, 'data', 'trainLabels.csv')
    
    # Display images
    display_first_120_images(data_dir, labels_file)

if __name__ == '__main__':
    main()