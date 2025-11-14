import os
import shutil

base_dir = "/Users/pritam/Documents/College/3rd Year/6th Sem/IDP/Diabetic IDP Project"

# Source directories (processed data)
processed_train_dir = os.path.join(base_dir, "data/processed/train")
processed_test_dir = os.path.join(base_dir, "data/processed/test")

# Target directories (raw data)
raw_train_dir = os.path.join(base_dir, "data/raw/train")
raw_test_dir = os.path.join(base_dir, "data/raw/test")

# Create target directories if they don't exist
os.makedirs(raw_train_dir, exist_ok=True)
os.makedirs(raw_test_dir, exist_ok=True)

def move_images(src_dir, dst_dir):
    if not os.path.exists(src_dir):
        print(f"Source directory {src_dir} does not exist!")
        return
    
    # Get list of images
    images = [f for f in os.listdir(src_dir) if f.endswith(('.jpeg', '.jpg'))]
    
    if not images:
        print(f"No images found in {src_dir}")
        return
    
    print(f"Moving {len(images)} images from {src_dir} to {dst_dir}")
    
    # Move each image
    for img in images:
        src_path = os.path.join(src_dir, img)
        dst_path = os.path.join(dst_dir, img)
        
        # Copy the file if it doesn't exist in destination
        if not os.path.exists(dst_path):
            shutil.copy2(src_path, dst_path)

# Move training and testing images
move_images(processed_train_dir, raw_train_dir)
move_images(processed_test_dir, raw_test_dir)

# Verify the move
print("\nVerification:")
print(f"Images in raw train directory: {len(os.listdir(raw_train_dir))}")
print(f"Images in raw test directory: {len(os.listdir(raw_test_dir))}")