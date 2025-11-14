import os
import logging
from PIL import Image
import cv2
import numpy as np
from typing import Dict, List, Tuple, Optional

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ImageValidator:
    """A class to validate and verify image integrity"""
    
    def __init__(self):
        self.validation_results = []
        self.error_log = []
    
    def verify_jpeg_integrity(self, image_path: str) -> Tuple[bool, Optional[str]]:
        """Verify if a JPEG file is corrupted or incomplete.
        
        Args:
            image_path: Path to the image file
            
        Returns:
            Tuple of (is_valid, error_message)
        """
        try:
            with Image.open(image_path) as img:
                img.verify()
                
                # Additional check: try to load the image
                img = Image.open(image_path)
                img.load()
                
                # Try reading with OpenCV as well
                cv_img = cv2.imread(image_path)
                if cv_img is None:
                    return False, "OpenCV cannot read the image"
                
                return True, None
                
        except Exception as e:
            error_msg = f"Error validating {os.path.basename(image_path)}: {str(e)}"
            logger.error(error_msg)
            return False, error_msg
    
    def validate_image_batch(self, image_dir: str) -> Dict:
        """Validate a batch of images in a directory.
        
        Args:
            image_dir: Directory containing images
            
        Returns:
            Dictionary containing validation results
        """
        valid_images = []
        corrupted_images = []
        validation_stats = {
            'total_images': 0,
            'valid_images': 0,
            'corrupted_images': 0,
            'errors': []
        }
        
        # Check if directory exists
        if not os.path.exists(image_dir):
            error_msg = f"Directory does not exist: {image_dir}"
            logger.error(error_msg)
            validation_stats['errors'].append(error_msg)
            return validation_stats
        
        # Get all image files
        image_files = [f for f in os.listdir(image_dir) 
                      if f.lower().endswith(('.jpg', '.jpeg'))]
        validation_stats['total_images'] = len(image_files)
        
        for image_file in image_files:
            image_path = os.path.join(image_dir, image_file)
            is_valid, error_msg = self.verify_jpeg_integrity(image_path)
            
            if is_valid:
                valid_images.append(image_file)
                validation_stats['valid_images'] += 1
            else:
                corrupted_images.append({
                    'file': image_file,
                    'error': error_msg
                })
                validation_stats['corrupted_images'] += 1
                validation_stats['errors'].append(error_msg)
        
        # Store results
        self.validation_results = {
            'valid_images': valid_images,
            'corrupted_images': corrupted_images,
            'stats': validation_stats
        }
        
        return self.validation_results
    
    def get_validation_summary(self) -> str:
        """Get a formatted summary of the validation results."""
        if not self.validation_results:
            return "No validation results available. Run validate_image_batch first."
        
        stats = self.validation_results['stats']
        summary = [
            "\nImage Validation Summary:",
            f"Total images processed: {stats['total_images']}",
            f"Valid images: {stats['valid_images']}",
            f"Corrupted images: {stats['corrupted_images']}"
        ]
        
        if stats['corrupted_images'] > 0:
            summary.append("\nCorrupted Files:")
            for img in self.validation_results['corrupted_images']:
                summary.append(f"- {img['file']}: {img['error']}")
        
        return '\n'.join(summary)