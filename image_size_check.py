from PIL import Image
import os

def get_image_info(directory):
    # Get all image files from the directory
    image_files = [f for f in os.listdir(directory) if f.endswith(('.jpeg', '.jpg'))]
    if not image_files:
        print(f"No images found in {directory}")
        return
    
    # Get dimensions of first image
    sample_image = os.path.join(directory, image_files[0])
    with Image.open(sample_image) as img:
        width, height = img.size
        size_kb = os.path.getsize(sample_image) / 1024
        print(f"\nDirectory: {directory}")
        print(f"Total images: {len(image_files)}")
        print(f"Image dimensions: {width}x{height} pixels")
        print(f"File size: {size_kb:.2f} KB")

# Check both raw and processed images
base_dir = r'/Users/pritam/Documents/College/3rd Year/6th Sem/IDP/Diabetic IDP Project'
directories = [
    os.path.join(base_dir, 'data/raw/train'),
    os.path.join(base_dir, 'data/processed/train')
]

for directory in directories:
    get_image_info(directory)