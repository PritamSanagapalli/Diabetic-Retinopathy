import os
import random
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import cv2
import glob
from PIL import Image
from .image_processing import RetinalImageProcessor

class DatasetSampler:
    def __init__(self, data_dir, labels_file, samples_per_class=120):
        self.data_dir = data_dir
        self.labels_df = pd.read_csv(labels_file)
        self.samples_per_class = samples_per_class
        self.preprocessor = RetinalImageProcessor()
        
    def sample_images(self):
        """Sample equal number of images from each class"""
        sampled_data = []
        
        for level in range(5):  # 5 severity levels (0-4)
            level_data = self.labels_df[self.labels_df['level'] == level]
            if len(level_data) >= self.samples_per_class:
                sampled = level_data.sample(n=self.samples_per_class, random_state=42)
            else:
                # If we don't have enough samples, take all available with replacement
                sampled = level_data.sample(n=self.samples_per_class, replace=True, random_state=42)
            sampled_data.append(sampled)
        
        return pd.concat(sampled_data, ignore_index=True)
    
    def display_samples(self, num_samples=5):
        """Display sample images from each class"""
        sampled_df = self.sample_images()
        
        fig, axes = plt.subplots(5, num_samples, figsize=(20, 15))
        fig.suptitle('Sample Images for Each Severity Level', fontsize=16)
        
        for level in range(5):
            level_samples = sampled_df[sampled_df['level'] == level]
            selected_samples = level_samples.sample(n=num_samples, random_state=42)
            
            for i, (_, row) in enumerate(selected_samples.iterrows()):
                # Find image with any extension
                base_name = os.path.join(self.data_dir, row['image'])
                pattern = base_name + '.*'
                matches = glob.glob(pattern)
                
                if not matches:
                    raise FileNotFoundError(f"No image file found for {base_name}")
                    
                img_path = matches[0]
                try:
                    # Load image
                    image = Image.open(img_path)
                    image = np.array(image)
                    # Convert BGR to RGB if needed
                    if len(image.shape) == 3 and image.shape[2] == 3:
                        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                    
                    # Display image
                    axes[level, i].imshow(image)
                    axes[level, i].axis('off')
                    if i == 0:  # Only show severity level on the leftmost image
                        axes[level, i].set_title(f'Level {level}')
                except Exception as e:
                    print(f"Error processing image {img_path}: {str(e)}")
                    axes[level, i].text(0.5, 0.5, 'Error loading image',
                                      ha='center', va='center')
                    axes[level, i].axis('off')
        
        plt.tight_layout()
        plt.show()

def main():
    # Set up paths relative to project root
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    data_dir = os.path.join(project_root, 'data', 'processed', 'train')
    labels_file = os.path.join(project_root, 'data', 'trainLabels.csv')
    
    sampler = DatasetSampler(data_dir, labels_file)
    sampler.display_samples()

if __name__ == '__main__':
    main()