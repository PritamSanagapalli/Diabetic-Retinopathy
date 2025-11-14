import os
import torch
import pandas as pd
import cv2
from torchvision import transforms
from PIL import Image
from tqdm import tqdm

from src.models.ensemble_model import DiabeticRetinopathyEnsemble

def process_image(image_path):
    # Read and preprocess image
    image = Image.open(image_path).convert('RGB')
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])
    return transform(image).unsqueeze(0)

def evaluate_images(model, data_dir, labels_df, device, num_images=1000, dataset_type='train'):
    results = []
    processed_count = 0
    
    print(f'\nProcessing {num_images} {dataset_type} images...')
    
    for _, row in tqdm(labels_df.iterrows(), total=min(len(labels_df), num_images)):
        if processed_count >= num_images:
            break
            
        img_name = row['image']
        img_path = None
        
        # Try different extensions
        for ext in ['', '.jpeg', '.jpg', '.png']:
            test_path = os.path.join(data_dir, img_name + ext)
            if os.path.exists(test_path):
                img_path = test_path
                break
        
        if img_path is None:
            continue
        
        try:
            # Process image and get prediction
            image_tensor = process_image(img_path)
            image_tensor = image_tensor.to(device)
            
            with torch.no_grad():
                output = model(image_tensor)
                probabilities = torch.softmax(output, dim=1)
                predicted_class = torch.argmax(probabilities, dim=1).item()
                confidence = probabilities[0][predicted_class].item()
            
            results.append({
                'image': img_name,
                'true_level': row['level'],
                'predicted_level': predicted_class,
                'confidence': confidence
            })
            
            processed_count += 1
            
        except Exception as e:
            print(f'Error processing {img_name}: {str(e)}')
            continue
    
    return results

def main():
    # Set up paths
    base_dir = os.path.dirname(os.path.abspath(__file__))
    train_dir = os.path.join(base_dir, 'data', 'processed', 'train')
    test_dir = os.path.join(base_dir, 'data', 'processed', 'test')
    labels_file = os.path.join(base_dir, 'data', 'trainLabels.csv')
    model_path = os.path.join(base_dir, 'models', 'ensemble_model.pth')
    
    # Load labels
    labels_df = pd.read_csv(labels_file)
    labels_df = labels_df.sort_values('image')
    
    # Initialize model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = DiabeticRetinopathyEnsemble()
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    
    # Process training images
    train_results = evaluate_images(model, train_dir, labels_df, device, num_images=1000, dataset_type='training')
    
    # Process test images
    test_results = evaluate_images(model, test_dir, labels_df, device, num_images=1000, dataset_type='testing')
    
    # Calculate and display metrics for training set
    if train_results:
        train_df = pd.DataFrame(train_results)
        train_accuracy = (train_df['true_level'] == train_df['predicted_level']).mean()
        print(f'\nTraining Accuracy on {len(train_results)} images: {train_accuracy:.2%}')
        
        # Save training results
        train_output_file = 'ensemble_results_train_1000.csv'
        train_df.to_csv(train_output_file, index=False)
        print(f'Training results saved to {train_output_file}')
    
    # Calculate and display metrics for test set
    if test_results:
        test_df = pd.DataFrame(test_results)
        test_accuracy = (test_df['true_level'] == test_df['predicted_level']).mean()
        print(f'\nTest Accuracy on {len(test_results)} images: {test_accuracy:.2%}')
        
        # Save test results
        test_output_file = 'ensemble_results_test_1000.csv'
        test_df.to_csv(test_output_file, index=False)
        print(f'Test results saved to {test_output_file}')

if __name__ == '__main__':
    main()