import os
import cv2
import numpy as np
from PIL import Image
from torchvision import transforms
from torch.utils.data import Dataset
from albumentations import (
    Compose, RandomBrightnessContrast, RandomGamma, ShiftScaleRotate,
    GaussNoise, RandomRotate90, HorizontalFlip, VerticalFlip, OneOf
)

class ImagePreprocessor:
    def __init__(self, target_size=(224, 224)):
        self.target_size = target_size
        self.augmentation = Compose([
            RandomRotate90(p=0.5),
            HorizontalFlip(p=0.5),
            VerticalFlip(p=0.5),
            ShiftScaleRotate(shift_limit=0.1, scale_limit=0.2, rotate_limit=45, p=0.5),
            OneOf([
                RandomBrightnessContrast(p=1),
                RandomGamma(p=1),
                GaussNoise(p=1)
            ], p=0.5)
        ])
        
    def preprocess(self, image_path, apply_augmentation=False):
        """Preprocess a single image with optional augmentation"""
        # Read image
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not read image: {image_path}")
            
        # Convert BGR to RGB
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Apply augmentation if requested
        if apply_augmentation:
            augmented = self.augmentation(image=image)
            image = augmented['image']
        
        # Resize image
        image = cv2.resize(image, self.target_size)
        
        # Normalize pixel values
        image = image.astype(np.float32) / 255.0
        
        return image

def create_data_splits(data_dir, labels_file, val_split=0.2):
    """Create training and validation splits"""
    import pandas as pd
    from sklearn.model_selection import train_test_split
    
    # Read labels
    df = pd.read_csv(labels_file)
    
    # Split data
    train_df, val_df = train_test_split(
        df, test_size=val_split, stratify=df['level'],
        random_state=42
    )
    
    return train_df, val_df

def verify_image_corruption(image_path):
    """Check if an image is corrupted"""
    try:
        img = Image.open(image_path)
        img.verify()
        return False
    except Exception:
        return True

def get_class_weights(labels):
    """Calculate class weights for imbalanced dataset"""
    from sklearn.utils.class_weight import compute_class_weight
    
    class_weights = compute_class_weight(
        'balanced',
        classes=np.unique(labels),
        y=labels
    )
    
    return class_weights

class RetinopathyDataset(Dataset):
    """Dataset class for diabetic retinopathy images"""
    def __init__(self, data_frame, img_dir, transform=None, train=True):
        self.data_frame = data_frame
        self.img_dir = img_dir
        self.transform = transform
        self.train = train
        self.preprocessor = ImagePreprocessor()
        
    def __len__(self):
        return len(self.data_frame)
    
    def __getitem__(self, idx):
        img_name = self.data_frame.iloc[idx]['image']
        img_path = os.path.join(self.img_dir, img_name)
        
        # Check for image corruption
        if verify_image_corruption(img_path):
            raise ValueError(f"Corrupted image found: {img_path}")
        
        # Load and preprocess image
        image = self.preprocessor.preprocess(
            img_path,
            apply_augmentation=self.train
        )
        
        # Convert to tensor
        image = transforms.ToTensor()(image)
        
        # Get label
        label = self.data_frame.iloc[idx]['level']
        
        return image, label