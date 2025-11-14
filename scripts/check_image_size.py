from PIL import Image
import os
from collections import defaultdict

def check_image_sizes(directory):
    # Get all image files from the directory
    image_files = [f for f in os.listdir(directory) if f.endswith('.jpeg')]
    if not image_files:
        print(f"No JPEG images found in {directory}")
        return
    
    print(f"\nDirectory: {directory}")
    print(f"Number of images: {len(image_files)}")
    
    # Track image dimensions and any issues
    dimensions = defaultdict(int)
    corrupted_images = []
    sizes = []
    
    # Check all images
    for image_file in image_files:
        image_path = os.path.join(directory, image_file)
        try:
            with Image.open(image_path) as img:
                width, height = img.size
                dimensions[f"{width}x{height}"] += 1
                sizes.append(os.path.getsize(image_path) / 1024)
        except Exception as e:
            corrupted_images.append((image_file, str(e)))
    
    # Report findings
    print("\nImage Dimensions Distribution:")
    for dim, count in dimensions.items():
        print(f"{dim} pixels: {count} images")
    
    if sizes:
        avg_size = sum(sizes) / len(sizes)
        print(f"\nAverage file size: {avg_size:.2f} KB")
        print(f"Min file size: {min(sizes):.2f} KB")
        print(f"Max file size: {max(sizes):.2f} KB")
    
    if corrupted_images:
        print("\nCorrupted or Unreadable Images:")
        for img, error in corrupted_images:
            print(f"- {img}: {error}")
    
    print("-" * 50)

if __name__ == '__main__':
    base_dir = '/Users/pritam/Documents/College/3rd Year/6th Sem/IDP/Diabetic IDP Project'
    
    # Check both raw and processed images
    directories = [
        os.path.join(base_dir, 'data/raw/train'),
        os.path.join(base_dir, 'data/processed/train')
    ]
    
    for directory in directories:
        check_image_sizes(directory)