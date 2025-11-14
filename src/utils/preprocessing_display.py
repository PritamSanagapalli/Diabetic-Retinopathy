import os
import numpy as np
import matplotlib.pyplot as plt
import cv2
from PIL import Image
from .data_preprocessing import DataPreprocessor
from .image_processing import RetinalImageProcessor

class PreprocessingVisualizer:
    def __init__(self, data_dir):
        self.data_dir = data_dir
        self.preprocessor = DataPreprocessor()
        self.image_processor = RetinalImageProcessor()
        
    def display_preprocessing_steps(self, image_path, severity_level):
        """Display original and preprocessed versions of an image"""
        try:
            # Load original image
            original_image = Image.open(image_path)
            original_image = np.array(original_image)
            
            # Get preprocessed image and metadata
            preprocessed_image, metadata = self.preprocessor.preprocess_single_image(original_image)
            
            # Create figure with subplots
            fig, axes = plt.subplots(1, 2, figsize=(12, 6))
            fig.suptitle(f'Severity Level: {severity_level}', fontsize=14)
            
            # Display original image
            if len(original_image.shape) == 3 and original_image.shape[2] == 3:
                original_image = cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB)
            axes[0].imshow(original_image)
            axes[0].set_title('Original Image')
            axes[0].axis('off')
            
            # Display preprocessed image
            axes[1].imshow(preprocessed_image)
            axes[1].set_title('Preprocessed Image')
            axes[1].axis('off')
            
            # Add metadata as text
            metadata_text = '\n'.join([f'{k}: {v}' for k, v in metadata.items()])
            plt.figtext(0.02, 0.02, metadata_text, fontsize=8, wrap=True)
            
            plt.tight_layout()
            plt.show()
            
            return True, 'Successfully displayed preprocessing steps'
            
        except Exception as e:
            return False, f'Error processing image: {str(e)}'
    
    def display_batch_samples(self, num_samples=5):
        """Display preprocessing results for multiple samples from each severity level"""
        severity_levels = range(5)  # 0 to 4
        
        for level in severity_levels:
            level_dir = os.path.join(self.data_dir, str(level))
            if not os.path.exists(level_dir):
                print(f'Directory not found for severity level {level}')
                continue
                
            image_files = os.listdir(level_dir)[:num_samples]
            for img_file in image_files:
                img_path = os.path.join(level_dir, img_file)
                success, message = self.display_preprocessing_steps(img_path, level)
                if not success:
                    print(message)

def main():
    # Example usage
    data_dir = os.path.join('data', 'processed', 'train')
    visualizer = PreprocessingVisualizer(data_dir)
    
    # Display samples from each severity level
    visualizer.display_batch_samples(num_samples=3)

if __name__ == '__main__':
    main()