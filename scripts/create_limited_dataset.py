import os
import shutil
import pandas as pd
import numpy as np
from tqdm import tqdm
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('limited_dataset_creation.log')
    ]
)

def create_limited_dataset(source_dir, target_dir, labels_file, num_samples=1000):
    """Create a limited dataset by copying a specified number of images while maintaining class distribution."""
    try:
        # Read labels file
        labels_df = pd.read_csv(labels_file)
        logging.info(f"Loaded labels file with {len(labels_df)} entries")

        # Create target directory if it doesn't exist
        os.makedirs(target_dir, exist_ok=True)

        # Calculate class distribution
        class_counts = labels_df['level'].value_counts()
        total_samples = len(labels_df)
        class_proportions = class_counts / total_samples

        # Calculate number of samples per class to maintain distribution
        samples_per_class = {}
        for level, proportion in class_proportions.items():
            samples_per_class[level] = int(np.ceil(num_samples * proportion))

        logging.info(f"Target samples per class: {samples_per_class}")

        # Sample images from each class
        copied_files = 0
        for level, n_samples in samples_per_class.items():
            class_df = labels_df[labels_df['level'] == level]
            sampled_rows = class_df.sample(n=min(n_samples, len(class_df)), random_state=42)

            for _, row in tqdm(sampled_rows.iterrows(), desc=f"Copying class {level} images"):
                img_id = row['image']
                source_path = None

                # Try different extensions
                for ext in ['.jpeg', '.jpg', '.png']:
                    test_path = os.path.join(source_dir, img_id + ext)
                    if os.path.exists(test_path):
                        source_path = test_path
                        break

                if source_path:
                    # Copy the file with its original extension
                    _, ext = os.path.splitext(source_path)
                    target_path = os.path.join(target_dir, img_id + ext)
                    shutil.copy2(source_path, target_path)
                    copied_files += 1

        logging.info(f"Successfully copied {copied_files} images to {target_dir}")
        return True

    except Exception as e:
        logging.error(f"Error creating limited dataset: {str(e)}")
        return False

def main():
    # Set up paths
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    
    # Source directories
    train_source = os.path.join(base_dir, 'data', 'raw', 'train')
    test_source = os.path.join(base_dir, 'data', 'raw', 'test')
    
    # Target directories for limited dataset
    limited_train_dir = os.path.join(base_dir, 'data', 'limited', 'train')
    limited_test_dir = os.path.join(base_dir, 'data', 'limited', 'test')
    
    # Labels file
    labels_file = os.path.join(base_dir, 'data', 'trainLabels.csv')
    
    # Create limited training dataset
    logging.info("Creating limited training dataset...")
    if create_limited_dataset(train_source, limited_train_dir, labels_file, num_samples=1000):
        logging.info("Successfully created limited training dataset")
    
    # Create limited test dataset
    logging.info("\nCreating limited test dataset...")
    if create_limited_dataset(test_source, limited_test_dir, labels_file, num_samples=500):
        logging.info("Successfully created limited test dataset")

if __name__ == '__main__':
    main()