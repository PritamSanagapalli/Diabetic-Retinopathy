import os
import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.utils import to_categorical
from sklearn.preprocessing import LabelEncoder
from .image_processing import RetinalImageProcessor

class DataPreprocessor:
    def __init__(self, target_size=(224, 224)):
        self.target_size = target_size
        self.image_processor = RetinalImageProcessor()
        self.label_encoder = LabelEncoder()
        
        # Initialize data generators
        self.train_datagen = ImageDataGenerator(
            rescale=1./255,
            rotation_range=20,
            width_shift_range=0.1,
            height_shift_range=0.1,
            horizontal_flip=True,
            zoom_range=0.2,
            validation_split=0.2
        )
        
        self.test_datagen = ImageDataGenerator(rescale=1./255)
    
    def prepare_data_generators(self, data_dir, batch_size=32):
        """Create train and validation generators with preprocessing."""
        train_generator = self.train_datagen.flow_from_directory(
            data_dir,
            target_size=self.target_size,
            batch_size=batch_size,
            class_mode='categorical',
            subset='training'
        )
        
        validation_generator = self.train_datagen.flow_from_directory(
            data_dir,
            target_size=self.target_size,
            batch_size=batch_size,
            class_mode='categorical',
            subset='validation'
        )
        
        return train_generator, validation_generator
    
    def prepare_test_generator(self, test_dir, batch_size=32):
        """Create test data generator."""
        return self.test_datagen.flow_from_directory(
            test_dir,
            target_size=self.target_size,
            batch_size=batch_size,
            class_mode='categorical',
            shuffle=False
        )
    
    def preprocess_single_image(self, image):
        """Preprocess a single image with quality enhancement."""
        # Apply retinal image specific preprocessing
        enhanced_image, metadata = self.image_processor.preprocess_image(image)
        
        # Resize to target size
        resized = cv2.resize(enhanced_image, self.target_size)
        
        # Normalize pixel values
        normalized = resized.astype('float32') / 255.0
        
        return normalized, metadata
    
    def encode_labels(self, labels):
        """Convert labels to one-hot encoded format."""
        encoded = self.label_encoder.fit_transform(labels)
        return to_categorical(encoded)
    
    def decode_labels(self, encoded_labels):
        """Convert one-hot encoded labels back to original format."""
        return self.label_encoder.inverse_transform(np.argmax(encoded_labels, axis=1))