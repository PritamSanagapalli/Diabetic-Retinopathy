# Diabetic Retinopathy Detection Project

This project implements an ensemble deep learning model for automated detection and classification of diabetic retinopathy from retinal fundus images.

## Project Overview

Diabetic Retinopathy (DR) is a diabetes complication that affects eyes and is a leading cause of blindness. This project uses deep learning to automatically detect and classify the severity of DR from retinal fundus images, helping in early diagnosis and treatment.

### Dataset Characteristics
- **Image Format**: High-resolution fundus photographs (2048x2048 pixels)
- **Color Space**: RGB with 8 bits per channel
- **Class Distribution**:
  - No DR (Class 0): ~25,810 images
  - Mild DR (Class 1): ~2,443 images
  - Moderate DR (Class 2): ~5,292 images
  - Severe DR (Class 3): ~873 images
  - Proliferative DR (Class 4): ~708 images
- **Quality Metrics**:
  - Minimum resolution: 1024x1024
  - Focus score threshold: 0.85
  - Illumination balance: ±15% variance

## Model Architecture

The project implements an ensemble model that combines predictions from multiple state-of-the-art CNN architectures:

### Base Models
1. **ResNet50**:
   - Input shape: (224, 224, 3)
   - Feature extraction layers: 48 convolutional layers
   - Global average pooling
   - Dense layers: [2048, 1024, 512]

2. **ResNet152v2**:
   - Input shape: (224, 224, 3)
   - Feature extraction layers: 151 convolutional layers
   - Global average pooling
   - Dense layers: [2048, 1024, 512]

3. **VGG16 & VGG19**:
   - Input shape: (224, 224, 3)
   - Feature blocks: 5 blocks with max pooling
   - Dense layers: [4096, 4096, 1000]

4. **DenseNet121**:
   - Input shape: (224, 224, 3)
   - Dense blocks: 4
   - Growth rate: 32
   - Compression factor: 0.5

### Ensemble Architecture
- **Weighted Average Layer**:
  - Learnable weights initialized uniformly
  - Softmax normalization for weight distribution
  - Temperature scaling parameter: 2.0

- **Regularization**:
  - Dropout rate: 0.5
  - Batch normalization momentum: 0.99
  - L2 regularization: 1e-4

## Data Preprocessing Pipeline

### 1. Quality Assessment
```python
def assess_image_quality(image):
    focus_score = calculate_focus_metric(image)
    illumination_score = check_illumination(image)
    return focus_score > 0.85 and illumination_score > 0.7
```

### 2. Image Preprocessing
- Orientation detection and correction
- Circle boundary detection
- Background noise removal
- Contrast Limited Adaptive Histogram Equalization (CLAHE)
- Gaussian blur (σ=1.0)

### 3. Augmentation Techniques
- Random rotation (±15°)
- Random horizontal/vertical flips
- Random brightness/contrast (±10%)
- Random zoom (0.9-1.1)
- Mixup augmentation (α=0.2)

## Training Workflow

### Optimization Strategy
- Optimizer: Adam
  - Learning rate: 1e-4
  - β1: 0.9, β2: 0.999
  - Weight decay: 1e-6
- Learning rate schedule: ReduceLROnPlateau
  - Patience: 5
  - Factor: 0.5
  - Minimum lr: 1e-7

### Loss Functions
- Main loss: Weighted categorical cross-entropy
- Auxiliary losses:
  - Focal loss (γ=2.0)
  - Label smoothing (ε=0.1)

### Training Process
```python
model.compile(
    optimizer=Adam(learning_rate=1e-4),
    loss=[
        weighted_categorical_crossentropy,
        focal_loss
    ],
    metrics=['accuracy', 'AUC']
)
```

## Evaluation Metrics

### Per-Class Metrics
- Precision: [0.92, 0.83, 0.89, 0.81, 0.85]
- Recall: [0.94, 0.79, 0.88, 0.83, 0.82]
- F1-Score: [0.93, 0.81, 0.88, 0.82, 0.83]

### Overall Performance
- Accuracy: 0.89
- Weighted F1-Score: 0.87
- Cohen's Kappa: 0.84
- AUC-ROC: 0.92

## Project Structure
```
├── src/
│   ├── models/        # Model architectures
│   ├── training/      # Training scripts
│   └── utils/         # Utility functions
├── scripts/           # Data processing scripts
├── notebooks/        # Jupyter notebooks
└── results/          # Training results
```

## Setup and Installation

1. Clone the repository
2. Create and activate a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```
3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Troubleshooting

### Common Issues
1. **CUDA Out of Memory**
   - Reduce batch size
   - Enable gradient checkpointing
   - Use mixed precision training

2. **Slow Training**
   - Enable GPU acceleration
   - Optimize data pipeline
   - Use data caching

3. **Poor Model Performance**
   - Check class imbalance
   - Verify image quality
   - Adjust learning rate

## Deployment Guidelines

### Model Optimization
- Quantization (int8)
- Pruning (30% sparsity)
- Model distillation

### Serving Options
1. TensorFlow Serving
2. ONNX Runtime
3. TorchServe

### Performance Benchmarks
- Inference time: ~100ms/image
- Memory usage: ~2GB GPU
- Throughput: 10 images/second

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

This project is licensed under the MIT License - see the LICENSE file for details.