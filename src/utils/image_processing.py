import cv2
import numpy as np
from typing import Tuple, Dict, Optional

class RetinalImageProcessor:
    def __init__(self):
        self.quality_threshold = 0.5  # Threshold for image quality assessment

    def detect_orientation(self, image: np.ndarray) -> Dict[str, bool]:
        """Detect if the retinal image is inverted based on macula position and notch presence.

        Args:
            image: Input retinal image in BGR format

        Returns:
            Dict containing orientation information
        """
        # Convert to grayscale for processing
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Detect optic disc and macula
        # Using simple intensity-based detection for demonstration
        # In production, this should use more sophisticated methods
        _, thresh = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Find the largest bright region (likely the optic disc)
        optic_disc_y = None
        if contours:
            largest_contour = max(contours, key=cv2.contourArea)
            _, _, _, y = cv2.boundingRect(largest_contour)
            optic_disc_y = y

        # Detect dark region (macula)
        _, thresh_dark = cv2.threshold(gray, 50, 255, cv2.THRESH_BINARY_INV)
        contours_dark, _ = cv2.findContours(thresh_dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        macula_y = None
        if contours_dark:
            largest_dark = max(contours_dark, key=cv2.contourArea)
            _, _, _, y = cv2.boundingRect(largest_dark)
            macula_y = y

        # Check for notch presence
        # Look for consistent dark region at the edges
        edge_region = gray[:, :20]  # Check left edge
        has_notch = np.mean(edge_region < 50) > 0.8

        # Determine if inverted based on macula position relative to optic disc
        is_inverted = False
        if optic_disc_y is not None and macula_y is not None:
            is_inverted = macula_y < optic_disc_y

        return {
            'is_inverted': is_inverted,
            'has_notch': has_notch
        }

    def assess_quality(self, image: np.ndarray) -> Dict[str, float]:
        """Assess the quality of the retinal image.

        Args:
            image: Input retinal image in BGR format

        Returns:
            Dict containing quality metrics
        """
        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # Calculate brightness
        brightness = np.mean(gray)
        brightness_score = 1.0 - abs(128 - brightness) / 128

        # Calculate contrast
        contrast = np.std(gray)
        contrast_score = min(contrast / 128, 1.0)

        # Calculate blur metric using Laplacian
        blur = cv2.Laplacian(gray, cv2.CV_64F).var()
        blur_score = min(blur / 500, 1.0)  # Normalize blur score

        # Calculate overall quality score
        quality_score = (brightness_score + contrast_score + blur_score) / 3

        return {
            'brightness_score': float(brightness_score),
            'contrast_score': float(contrast_score),
            'blur_score': float(blur_score),
            'overall_quality': float(quality_score)
        }

    def preprocess_image(self, image: np.ndarray) -> Tuple[np.ndarray, Dict]:
        """Preprocess the retinal image including orientation detection and quality assessment.

        Args:
            image: Input retinal image in BGR format

        Returns:
            Tuple containing processed image and metadata
        """
        # Assess image quality
        quality_metrics = self.assess_quality(image)

        # Check orientation
        orientation_info = self.detect_orientation(image)

        # Correct orientation if needed
        if orientation_info['is_inverted']:
            image = cv2.rotate(image, cv2.ROTATE_180)

        # Normalize image
        normalized = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX)

        # Apply CLAHE for better contrast in dark regions
        lab = cv2.cvtColor(normalized, cv2.COLOR_BGR2LAB)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        lab[...,0] = clahe.apply(lab[...,0])
        enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

        metadata = {
            'quality_metrics': quality_metrics,
            'orientation': orientation_info,
            'is_processable': quality_metrics['overall_quality'] > self.quality_threshold
        }

        return enhanced, metadata