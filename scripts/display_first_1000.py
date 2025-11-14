import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import cv2
import torch
from torchvision import transforms

# Add project root to Python path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(project_root)

from src.utils.image_processing import RetinalImageProcessor
from src.models.ensemble_model import DiabeticRetinopathyEnsemble

def load_ensemble_model(model_path):
    """Load the trained ensemble model"""
    model = DiabeticRetinopathyEnsemble()
    model.load_state_dict(torch.load(model_path))
    model.eval()
    return model

def get_prediction(model, image_tensor):
    """Get prediction from the model"""
    with torch.no_grad():
        output = model(image_tensor)
        probabilities = torch.softmax(output, dim=1)
        predicted_class = torch.argmax(probabilities, dim=1).item()
        confidence = probabilities[0][predicted_class].item()
    return predicted_class, confidence

def analyze_dataset(data_dir, labels_file, model_path=None, is_training=True):
    """Analyze first 1000 images from dataset"""
    # Initialize processors
    processor = RetinalImageProcessor()
    
    # Initialize model if path is provided
    model = None
    if model_path:
        model = load_ensemble_model(model_path)
        model.to('cuda' if torch.cuda.is_available() else 'cpu')
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])
    
    # Read labels
    labels_df = pd.read_csv(labels_file)
    labels_df = labels_df.sort_values('image')
    display_df = labels_df.head(1000)
    
    results = []
    quality_stats = {'poor': 0, 'moderate': 0, 'good': 0}
    orientation_stats = {'normal': 0, 'inverted': 0}
    severity_stats = {0: 0, 1: 0, 2: 0, 3: 0, 4: 0}
    
    print(f"\nAnalyzing {'Training' if is_training else 'Testing'} Dataset (First 1000 images)")
    print("-" * 50)
    
    for idx, (_, row) in enumerate(display_df.iterrows()):
        if idx >= 1000:
            break
            
        img_name = row['image']
        base_path = os.path.join(data_dir, img_name)
        
        # Try all possible extensions
        img_path = None
        for ext in ['', '.jpeg', '.jpg', '.png']:
            test_path = base_path + ext
            if os.path.exists(test_path):
                img_path = test_path
                break
        
        if img_path is None:
            print(f"Could not find image file for {img_name}")
            continue
        
        try:
            # Read and process image
            image = cv2.imread(img_path)
            if image is None:
                raise ValueError(f"Could not read image: {img_path}")
            
            # Preprocess image
            processed_image, metadata = processor.preprocess_image(image)
            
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
            
            # Update severity statistics
            severity_stats[row['level']] += 1
            
            # Get model prediction if model is available
            if model:
                image_tensor = transform(processed_image).unsqueeze(0)
                image_tensor = image_tensor.to('cuda' if torch.cuda.is_available() else 'cpu')
                predicted_class, confidence = get_prediction(model, image_tensor)
                
                results.append({
                    'image': img_name,
                    'true_level': row['level'],
                    'predicted_level': predicted_class,
                    'confidence': confidence,
                    'quality_score': quality_score
                })
            
        except Exception as e:
            print(f"Error processing {img_path}: {str(e)}")
            continue
    
    # Print statistics
    print("\nQuality Statistics:")
    total_images = sum(quality_stats.values())
    for quality, count in quality_stats.items():
        percentage = (count / total_images) * 100
        print(f"{quality.capitalize()}: {count} ({percentage:.1f}%)")
    
    print("\nOrientation Statistics:")
    for orientation, count in orientation_stats.items():
        percentage = (count / total_images) * 100
        print(f"{orientation.capitalize()}: {count} ({percentage:.1f}%)")
    
    print("\nSeverity Level Distribution:")
    for level, count in severity_stats.items():
        percentage = (count / total_images) * 100
        print(f"Level {level}: {count} ({percentage:.1f}%)")
    
    # Print model performance if available
    if results:
        results_df = pd.DataFrame(results)
        accuracy = (results_df['true_level'] == results_df['predicted_level']).mean()
        print(f"\nModel Performance:")
        print(f"Accuracy: {accuracy:.2%}")
        
        # Save results
        output_file = 'training_results_1000.csv' if is_training else 'testing_results_1000.csv'
        results_df.to_csv(output_file, index=False)
        print(f"Results saved to {output_file}")

def main():
    # Set up paths
    train_dir = os.path.join(project_root, 'data', 'processed', 'train')
    test_dir = os.path.join(project_root, 'data', 'processed', 'test')
    train_labels = os.path.join(project_root, 'data', 'trainLabels.csv')
    model_path = os.path.join(project_root, 'models', 'ensemble_model.pth')
    
    # Analyze training dataset
    analyze_dataset(train_dir, train_labels, model_path, is_training=True)
    
    # Analyze testing dataset
    analyze_dataset(test_dir, train_labels, model_path, is_training=False)

if __name__ == '__main__':
    main()