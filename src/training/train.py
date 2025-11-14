import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image
import pandas as pd
import numpy as np
from tqdm import tqdm
import logging
import gc
import time
from src.models.ensemble_model import DiabeticRetinopathyEnsemble

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('training.log')
    ]
)

class RetinopathyDataset(Dataset):
    def __init__(self, img_dir, labels_file=None, transform=None, is_test=False, is_val=False, limit_samples=None):
        self.img_dir = img_dir
        self.transform = transform
        self.is_test = is_test
        self.is_val = is_val
        self.corrupted_images = set()
        self.limit_samples = limit_samples
        
        if not is_test:
            try:
                self.labels_df = pd.read_csv(labels_file)
                logging.info(f"Loaded labels file with {len(self.labels_df)} entries")
                
                if is_val:
                    # For validation set, filter labels to only include images in the validation directory
                    val_images = [os.path.splitext(img_name)[0] for img_name in os.listdir(img_dir) 
                                if img_name.lower().endswith(('.jpeg', '.jpg', '.png'))]
                    self.labels_df = self.labels_df[self.labels_df['image'].isin(val_images)]
                    logging.info(f"Filtered validation set to {len(self.labels_df)} entries")
                
                # Create image paths with proper handling of file extensions
                self.img_paths = []
                self.labels = []
                missing_images = 0
                
                # Limit the number of samples if specified
                if self.limit_samples:
                    self.labels_df = self.labels_df.sample(n=min(self.limit_samples, len(self.labels_df)), random_state=42)
                    logging.info(f"Limited dataset to {len(self.labels_df)} samples")
                
                for idx, row in tqdm(self.labels_df.iterrows(), desc="Loading dataset", total=len(self.labels_df)):
                    img_id = row['image']
                    img_path = None
                    
                    # Try different extensions
                    for ext in ['.jpeg', '.jpg', '.png']:
                        test_path = os.path.join(img_dir, img_id + ext)
                        if os.path.exists(test_path):
                            # Verify image can be opened
                            try:
                                with Image.open(test_path) as img:
                                    img.verify()  # Verify image integrity
                                img_path = test_path
                                break
                            except Exception as e:
                                logging.warning(f"Corrupted image found: {test_path} - {str(e)}")
                                self.corrupted_images.add(test_path)
                    
                    # If image exists and is not corrupted, add it to the dataset
                    if img_path and img_path not in self.corrupted_images:
                        self.img_paths.append(img_path)
                        self.labels.append(row['level'])
                    else:
                        missing_images += 1
                
                if missing_images > 0:
                    logging.warning(f"Could not find or load {missing_images} images")
                
                self.labels = np.array(self.labels)
                
                # Log class distribution
                unique, counts = np.unique(self.labels, return_counts=True)
                class_dist = dict(zip(unique, counts))
                logging.info(f"Class distribution: {class_dist}")
                
            except Exception as e:
                logging.error(f"Error initializing dataset: {str(e)}")
                raise
        else:
            # Test set - just load all images in directory
            self.img_paths = []
            image_list = os.listdir(img_dir)
            if self.limit_samples:
                np.random.seed(42)
                image_list = np.random.choice(image_list, size=min(self.limit_samples, len(image_list)), replace=False)
            for img_name in image_list:
                if img_name.lower().endswith(('.jpeg', '.jpg', '.png')):
                    img_path = os.path.join(img_dir, img_name)
                    try:
                        with Image.open(img_path) as img:
                            img.verify()  # Verify image integrity
                        self.img_paths.append(img_path)
                    except Exception as e:
                        logging.warning(f"Corrupted test image found: {img_path} - {str(e)}")
                        self.corrupted_images.add(img_path)
    
    def __len__(self):
        return len(self.img_paths)
    
    def __getitem__(self, idx):
        img_path = self.img_paths[idx]
        try:
            image = Image.open(img_path).convert('RGB')
            
            if self.transform:
                image = self.transform(image)
                
            if not self.is_test:
                label = torch.tensor(self.labels[idx], dtype=torch.long)
                return image, label
            return image
        except Exception as e:
            logging.error(f"Error loading image {img_path}: {str(e)}")
            # Return a placeholder image and label if there's an error
            placeholder = torch.zeros(3, 224, 224)
            if not self.is_test:
                return placeholder, torch.tensor(0, dtype=torch.long)
            return placeholder

def calculate_metrics(outputs, labels):
    _, predicted = outputs.max(1)
    correct = predicted.eq(labels).sum().item()
    total = labels.size(0)
    
    # Calculate per-class metrics
    metrics = {}
    for cls in range(5):  # 5 classes for diabetic retinopathy
        # True positives: predicted class is cls and actual class is cls
        true_positives = ((predicted == cls) & (labels == cls)).sum().item()
        
        # False positives: predicted class is cls but actual class is not cls
        false_positives = ((predicted == cls) & (labels != cls)).sum().item()
        
        # False negatives: predicted class is not cls but actual class is cls
        false_negatives = ((predicted != cls) & (labels == cls)).sum().item()
        
        # True negatives: predicted class is not cls and actual class is not cls
        true_negatives = ((predicted != cls) & (labels != cls)).sum().item()
        
        # Calculate metrics with smoothing to avoid division by zero
        sensitivity = true_positives / (true_positives + false_negatives + 1e-7)
        specificity = true_negatives / (true_negatives + false_positives + 1e-7)
        precision = true_positives / (true_positives + false_positives + 1e-7)
        f1_score = 2 * (precision * sensitivity) / (precision + sensitivity + 1e-7)
        
        metrics[f'class_{cls}_sensitivity'] = sensitivity
        metrics[f'class_{cls}_specificity'] = specificity
        metrics[f'class_{cls}_precision'] = precision
        metrics[f'class_{cls}_f1'] = f1_score
    
    return correct, total, metrics

def train_model(model, train_loader, val_loader, criterion, optimizer, scheduler, num_epochs=20, device='cuda', save_dir=None):
    # Apply gradient clipping to prevent exploding gradients
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    model = model.to(device)
    best_val_loss = float('inf')
    best_val_acc = 0.0
    
    # Create save directory if it doesn't exist
    if save_dir is None:
        save_dir = os.path.join(os.getcwd(), 'models')
    os.makedirs(save_dir, exist_ok=True)
    
    # Calculate class weights for weighted loss
    logging.info("Calculating class weights for weighted loss...")
    all_labels = []
    for _, labels in train_loader:
        all_labels.extend(labels.numpy())
    label_counts = np.bincount(all_labels)
    class_weights = torch.FloatTensor(1.0 / label_counts).to(device)
    logging.info(f"Class distribution: {label_counts}")
    logging.info(f"Class weights: {class_weights.cpu().numpy()}")
    
    # Create a CSV file to track metrics
    metrics_file = os.path.join(save_dir, 'training_metrics.csv')
    with open(metrics_file, 'w') as f:
        f.write("epoch,train_loss,train_acc,val_loss,val_acc\n")
    
    # Track training time
    start_time = time.time()
    
    for epoch in range(num_epochs):
        epoch_start = time.time()
        
        # Training phase
        model.train()
        train_loss = 0
        train_correct = 0
        train_total = 0
        
        # Initialize metrics accumulators for this epoch
        train_metrics_accum = {}
        for cls in range(5):
            for metric in ['sensitivity', 'specificity', 'precision', 'f1']:
                train_metrics_accum[f'class_{cls}_{metric}'] = []
        
        # Training loop
        for images, labels in tqdm(train_loader, desc=f'Epoch {epoch+1}/{num_epochs} - Training'):
            images, labels = images.to(device), labels.to(device)
            
            # Clear gradients
            optimizer.zero_grad()
            
            # Forward pass
            outputs = model(images)
            
            # Calculate loss with class weighting
            loss = criterion(outputs, labels)
            weighted_loss = (loss * class_weights[labels]).mean()
            
            # Backward pass and optimize
            weighted_loss.backward()
            optimizer.step()
            
            # Track metrics
            train_loss += weighted_loss.item()
            correct, total, batch_metrics = calculate_metrics(outputs, labels)
            train_correct += correct
            train_total += total
            
            # Accumulate batch metrics
            for key, value in batch_metrics.items():
                if key in train_metrics_accum:
                    train_metrics_accum[key].append(value)
            
            # Clear some memory
            del images, labels, outputs, loss, weighted_loss
            torch.cuda.empty_cache() if torch.cuda.is_available() else gc.collect()
        
        # Calculate average training metrics
        train_metrics = {}
        for key, values in train_metrics_accum.items():
            if values:  # Only calculate if we have values
                train_metrics[key] = np.mean(values)
        
        train_loss = train_loss / len(train_loader)
        train_acc = 100. * train_correct / train_total
        
        # Validation phase
        model.eval()
        val_loss = 0
        val_correct = 0
        val_total = 0
        
        # Initialize metrics accumulators for validation
        val_metrics_accum = {}
        for cls in range(5):
            for metric in ['sensitivity', 'specificity', 'precision', 'f1']:
                val_metrics_accum[f'class_{cls}_{metric}'] = []
        
        # Validation loop
        with torch.no_grad():
            for images, labels in tqdm(val_loader, desc=f'Epoch {epoch+1}/{num_epochs} - Validation'):
                images, labels = images.to(device), labels.to(device)
                
                # Forward pass
                outputs = model(images)
                loss = criterion(outputs, labels)
                
                # Track metrics
                val_loss += loss.item()
                correct, total, batch_metrics = calculate_metrics(outputs, labels)
                val_correct += correct
                val_total += total
                
                # Accumulate batch metrics
                for key, value in batch_metrics.items():
                    if key in val_metrics_accum:
                        val_metrics_accum[key].append(value)
                
                # Clear some memory
                del images, labels, outputs, loss
                torch.cuda.empty_cache() if torch.cuda.is_available() else gc.collect()
        
        # Calculate average validation metrics
        val_metrics = {}
        for key, values in val_metrics_accum.items():
            if values:  # Only calculate if we have values
                val_metrics[key] = np.mean(values)
        
        val_loss = val_loss / len(val_loader)
        val_acc = 100. * val_correct / val_total
        
        # Calculate epoch time
        epoch_time = time.time() - epoch_start
        
        # Log metrics
        logging.info(f'\nEpoch {epoch+1}/{num_epochs} completed in {epoch_time:.2f}s:')
        logging.info(f'Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%')
        logging.info(f'Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%')
        
        # Print per-class metrics
        for cls in range(5):
            logging.info(f'\nClass {cls} Metrics:')
            logging.info(f'Train - Sensitivity: {train_metrics.get(f"class_{cls}_sensitivity", 0):.4f}, '
                  f'Specificity: {train_metrics.get(f"class_{cls}_specificity", 0):.4f}, '
                  f'F1: {train_metrics.get(f"class_{cls}_f1", 0):.4f}')
            logging.info(f'Val - Sensitivity: {val_metrics.get(f"class_{cls}_sensitivity", 0):.4f}, '
                  f'Specificity: {val_metrics.get(f"class_{cls}_specificity", 0):.4f}, '
                  f'F1: {val_metrics.get(f"class_{cls}_f1", 0):.4f}')
        
        # Step the scheduler
        scheduler.step(val_loss)
        
        # Save metrics to CSV
        with open(metrics_file, 'a') as f:
            f.write(f"{epoch+1},{train_loss:.6f},{train_acc:.6f},{val_loss:.6f},{val_acc:.6f}\n")
        
        # Save best model based on validation loss
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            model_path = os.path.join(save_dir, 'best_model_loss.pth')
            torch.save(model.state_dict(), model_path)
            logging.info(f"\nSaved best model (by loss) to {model_path} with validation loss: {val_loss:.4f}")
            
            # Save checkpoint for resuming training
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'best_val_loss': best_val_loss,
                'best_val_acc': best_val_acc,
                'train_loss': train_loss,
                'val_loss': val_loss,
                'train_acc': train_acc,
                'val_acc': val_acc,
                'train_metrics': train_metrics,
                'val_metrics': val_metrics,
                'class_weights': class_weights.cpu()
            }
            torch.save(checkpoint, os.path.join(save_dir, 'checkpoint.pth'))
        
        # Also save best model based on accuracy
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            model_path = os.path.join(save_dir, 'best_model_acc.pth')
            torch.save(model.state_dict(), model_path)
            logging.info(f"Saved best model (by accuracy) to {model_path} with validation accuracy: {val_acc:.2f}%")
            
        # Save the latest model state
        latest_model_path = os.path.join(save_dir, 'latest_model.pth')
        torch.save(model.state_dict(), latest_model_path)
        
        # Force garbage collection
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    # Calculate total training time
    total_time = time.time() - start_time
    logging.info(f"\nTraining completed in {total_time/60:.2f} minutes")
    
    # Return best metrics
    return best_val_loss, best_val_acc

def main():
    import argparse
    import matplotlib.pyplot as plt
    import pandas as pd
    
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Train Diabetic Retinopathy Ensemble Model')
    parser.add_argument('--resume', action='store_true', help='Resume training from checkpoint')
    parser.add_argument('--epochs', type=int, default=20, help='Number of epochs to train')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size for training')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--num_workers', type=int, default=4, help='Number of workers for data loading')
    parser.add_argument('--weight_decay', type=float, default=1e-4, help='Weight decay for regularization')
    parser.add_argument('--pin_memory', action='store_true', help='Use pin memory for faster GPU transfer')
    parser.add_argument('--prefetch_factor', type=int, default=2, help='Number of batches to prefetch')
    parser.add_argument('--seed', type=int, default=42, help='Random seed for reproducibility')
    parser.add_argument('--checkpoint_freq', type=int, default=5, help='Save checkpoint every N epochs')
    args = parser.parse_args()
    
    # Set random seed for reproducibility
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    
    # Log the training configuration
    logging.info(f"Training configuration:")
    for arg in vars(args):
        logging.info(f"  {arg}: {getattr(args, arg)}")
    
    # Data transforms with augmentation for training
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.RandomAffine(degrees=0, translate=(0.05, 0.05), scale=(0.95, 1.05)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])
    
    # Data transforms for validation (no augmentation)
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])
    
    try:
        # Dataset paths with more robust checking
        base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        train_dir = os.path.join(base_dir, "data/processed/train")
        val_dir = os.path.join(base_dir, "data/processed/val")
        models_dir = os.path.join(base_dir, "models")
        results_dir = os.path.join(base_dir, "results")
        
        # Create directories if they don't exist
        os.makedirs(train_dir, exist_ok=True)
        os.makedirs(val_dir, exist_ok=True)
        os.makedirs(models_dir, exist_ok=True)
        os.makedirs(results_dir, exist_ok=True)
        
        # Verify directories exist and contain images
        if not os.path.exists(train_dir) or not os.listdir(train_dir):
            raise FileNotFoundError(f"Train directory is empty or missing at: {train_dir}")
        if not os.path.exists(val_dir) or not os.listdir(val_dir):
            raise FileNotFoundError(f"Validation directory is empty or missing at: {val_dir}")
        
        # Use the correct path for labels file
        labels_file = os.path.join(base_dir, "data/trainLabels.csv")
        
        # Verify labels file exists
        if not os.path.exists(labels_file):
            raise FileNotFoundError(f"Labels file not found at: {labels_file}")

        logging.info(f"\nData directories:")
        logging.info(f"Base directory: {base_dir}")
        logging.info(f"Training directory: {train_dir}")
        logging.info(f"Validation directory: {val_dir}")
        logging.info(f"Models directory: {models_dir}")
        logging.info(f"Results directory: {results_dir}")
        logging.info(f"Labels file: {labels_file}\n")

        # Create datasets with appropriate transforms
        logging.info("Creating datasets...")
        train_dataset = RetinopathyDataset(train_dir, labels_file, transform=train_transform, is_test=False, is_val=False, limit_samples=1000)
        val_dataset = RetinopathyDataset(val_dir, labels_file, transform=val_transform, is_test=False, is_val=True, limit_samples=1000)
        
        logging.info(f"Training dataset size: {len(train_dataset)}")
        logging.info(f"Validation dataset size: {len(val_dataset)}\n")
        
        # Create data loaders with optimized settings
        train_loader = DataLoader(
            train_dataset, 
            batch_size=args.batch_size, 
            shuffle=True, 
            num_workers=args.num_workers,
            pin_memory=args.pin_memory,
            prefetch_factor=args.prefetch_factor if args.num_workers > 0 else None,
            persistent_workers=args.num_workers > 0,
            drop_last=False
        )
        
        val_loader = DataLoader(
            val_dataset, 
            batch_size=args.batch_size, 
            shuffle=False, 
            num_workers=args.num_workers,
            pin_memory=args.pin_memory,
            prefetch_factor=args.prefetch_factor if args.num_workers > 0 else None,
            persistent_workers=args.num_workers > 0,
            drop_last=False
        )
        
        # Initialize model, criterion, optimizer and scheduler
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logging.info(f"Using device: {device}")
        
        # Initialize model
        model = DiabeticRetinopathyEnsemble(num_classes=5)
        
        # Count model parameters
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        logging.info(f"Model has {total_params:,} total parameters")
        logging.info(f"Model has {trainable_params:,} trainable parameters")
        
        # Initialize loss function, optimizer and scheduler
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=3, verbose=True)
        
        start_epoch = 0
        best_val_loss = float('inf')
        best_val_acc = 0.0
        
        # Check if we should resume training from a checkpoint
        checkpoint_path = os.path.join(models_dir, 'checkpoint.pth')
        if args.resume and os.path.exists(checkpoint_path):
            logging.info(f"\nResuming training from checkpoint: {checkpoint_path}")
            try:
                checkpoint = torch.load(checkpoint_path, map_location=device)
                model.load_state_dict(checkpoint['model_state_dict'])
                optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
                scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
                start_epoch = checkpoint['epoch'] + 1
                best_val_loss = checkpoint['best_val_loss']
                best_val_acc = checkpoint.get('best_val_acc', 0.0)
                logging.info(f"Loaded checkpoint from epoch {start_epoch-1}")
                logging.info(f"Best validation loss: {best_val_loss:.4f}")
                logging.info(f"Best validation accuracy: {best_val_acc:.2f}%\n")
            except Exception as e:
                logging.error(f"Error loading checkpoint: {str(e)}")
                logging.info("Starting training from scratch instead")
                start_epoch = 0
        else:
            logging.info("\nStarting training from scratch")
        
        # Train model
        logging.info(f"\nStarting training for {args.epochs} epochs from epoch {start_epoch}...\n")
        best_val_loss, best_val_acc = train_model(
            model, train_loader, val_loader, criterion, optimizer, scheduler,
            num_epochs=args.epochs, device=device, save_dir=models_dir
        )
        
        # After training, plot the training metrics
        try:
            metrics_file = os.path.join(models_dir, 'training_metrics.csv')
            if os.path.exists(metrics_file):
                metrics_df = pd.read_csv(metrics_file)
                
                # Create plots directory
                plots_dir = os.path.join(results_dir, 'plots')
                os.makedirs(plots_dir, exist_ok=True)
                
                # Plot loss curves
                plt.figure(figsize=(10, 6))
                plt.plot(metrics_df['epoch'], metrics_df['train_loss'], label='Training Loss')
                plt.plot(metrics_df['epoch'], metrics_df['val_loss'], label='Validation Loss')
                plt.xlabel('Epoch')
                plt.ylabel('Loss')
                plt.title('Training and Validation Loss')
                plt.legend()
                plt.grid(True)
                plt.savefig(os.path.join(plots_dir, 'loss_curves.png'))
                
                # Plot accuracy curves
                plt.figure(figsize=(10, 6))
                plt.plot(metrics_df['epoch'], metrics_df['train_acc'], label='Training Accuracy')
                plt.plot(metrics_df['epoch'], metrics_df['val_acc'], label='Validation Accuracy')
                plt.xlabel('Epoch')
                plt.ylabel('Accuracy (%)')
                plt.title('Training and Validation Accuracy')
                plt.legend()
                plt.grid(True)
                plt.savefig(os.path.join(plots_dir, 'accuracy_curves.png'))
                
                logging.info(f"Training plots saved to {plots_dir}")
        except Exception as e:
            logging.error(f"Error creating training plots: {str(e)}")
        
        # Print final results
        logging.info("\nTraining completed!")
        logging.info(f"Best validation loss: {best_val_loss:.4f}")
        logging.info(f"Best validation accuracy: {best_val_acc:.2f}%")
        
        # Print ensemble model weights
        try:
            model_path = os.path.join(models_dir, 'best_model_acc.pth')
            model.load_state_dict(torch.load(model_path, map_location=device))
            weights = model.get_ensemble_weights()
            logging.info("\nEnsemble model weights:")
            model_names = ['ResNet50', 'ResNet152', 'VGG16', 'VGG19', 'DenseNet121']
            for i, (name, weight) in enumerate(zip(model_names, weights)):
                logging.info(f"  {name}: {weight:.4f}")
        except Exception as e:
            logging.error(f"Error getting ensemble weights: {str(e)}")
    
    except Exception as e:
        logging.error(f"Error during training: {str(e)}")
        import traceback
        logging.error(traceback.format_exc())

if __name__ == '__main__':
    main()