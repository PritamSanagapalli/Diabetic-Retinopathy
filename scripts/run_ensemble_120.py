import os
import sys
import torch
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import cv2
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

def run_ensemble_on_120(data_dir, labels_file, model_path, grid_size=(10, 12)):
    """Run ensemble model on first 120 images and display results"""
    # Initialize the image processor and model
    processor = RetinalImageProcessor()
    model = load_ensemble_model(model_path)
    model.to('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Image transformation for model input
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])
    
    # Read labels
    labels_df = pd.read_csv(labels_file)
    labels_df = labels_df.sort_values('image')
    display_df = labels_df.head(120)
    
    # Create figure
    fig = plt.figure(figsize=(20, 24))
    plt.suptitle('First 120 Images: True vs Predicted Severity Levels', fontsize=16)
    
    results = []
    
    for idx, (_, row) in enumerate(display_df.iterrows()):
        if idx >= grid_size[0] * grid_size[1]:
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
            processed_image, _ = processor.preprocess_image(image)
            
            # Transform for model input
            image_tensor = transform(processed_image).unsqueeze(0)
            image_tensor = image_tensor.to('cuda' if torch.cuda.is_available() else 'cpu')
            
            # Get model prediction
            predicted_class, confidence = get_prediction(model, image_tensor)
            
            # Store results
            results.append({
                'image': img_name,
                'true_level': row['level'],
                'predicted_level': predicted_class,
                'confidence': confidence
            })
            
            # Display image
            display_image = cv2.cvtColor(processed_image, cv2.COLOR_BGR2RGB)
            plt.subplot(grid_size[0], grid_size[1], idx + 1)
            plt.imshow(display_image)
            plt.axis('off')
            plt.title(f'True: {row["level"]}\nPred: {predicted_class}\nConf: {confidence:.2f}',
                      fontsize=8)
            
        except Exception as e:
            print(f"Error processing {img_path}: {str(e)}")
            continue
    
    plt.tight_layout()
    plt.show()
    
    # Print accuracy metrics
    results_df = pd.DataFrame(results)
    accuracy = (results_df['true_level'] == results_df['predicted_level']).mean()
    print(f"\nAccuracy on first 120 images: {accuracy:.2%}")
    
    # Save results
    results_df.to_csv('ensemble_results_120.csv', index=False)
    print("Results saved to ensemble_results_120.csv")

def main():
    data_dir = os.path.join(project_root, 'data', 'processed', 'train')
    labels_file = os.path.join(project_root, 'data', 'trainLabels.csv')
    model_path = os.path.join(project_root, 'models', 'ensemble_model.pth')
    
    run_ensemble_on_120(data_dir, labels_file, model_path)

if __name__ == '__main__':
    main()