from PIL import Image
import os

def print_image_info(image_path):
    with Image.open(image_path) as img:
        width, height = img.size
        size_kb = os.path.getsize(image_path) / 1024
        print(f'Image dimensions: {width}x{height} pixels')
        print(f'File size: {size_kb:.2f} KB')

# Path to a sample image in processed directory
processed_image = '/Users/pritam/Documents/College/3rd Year/6th Sem/IDP/Diabetic IDP Project/data/processed/train/10003_left.jpeg'

print('\nProcessed Image Information:')
print_image_info(processed_image)