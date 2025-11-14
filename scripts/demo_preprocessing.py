import os
import numpy as np
from src.utils.data_utils import ImagePreprocessor, create_data_splits, verify_image_corruption

def main():
    # Example paths - update these according to your dataset location
    data_dir = "data/processed/train"
    labels_file = "data/processed/train_labels.csv"
    sample_image_path = os.path.join(data_dir, "sample_image.jpg")
    
    # Initialize the image preprocessor
    preprocessor = ImagePreprocessor(target_size=(224, 224))
    
    # Demonstrate image preprocessing
    print("\nDemonstrating image preprocessing...")
    try:
        # Check if image is corrupted
        if verify_image_corruption(sample_image_path):
            print(f"Warning: Image {sample_image_path} is corrupted!")
        else:
            # Process image without augmentation
            processed_image = preprocessor.preprocess(sample_image_path, apply_augmentation=False)
            print(f"Processed image shape: {processed_image.shape}")
            print(f"Pixel value range: [{processed_image.min():.3f}, {processed_image.max():.3f}]")
            
            # Process image with augmentation
            augmented_image = preprocessor.preprocess(sample_image_path, apply_augmentation=True)
            print("\nApplied augmentation to image")
            print(f"Augmented image shape: {augmented_image.shape}")
    except Exception as e:
        print(f"Error processing image: {str(e)}")
    
    # Demonstrate data splitting
    print("\nDemonstrating data splitting...")
    try:
        train_df, val_df = create_data_splits(data_dir, labels_file)
        print(f"Training set size: {len(train_df)}")
        print(f"Validation set size: {len(val_df)}")
    except Exception as e:
        print(f"Error splitting data: {str(e)}")

if __name__ == "__main__":
    main()