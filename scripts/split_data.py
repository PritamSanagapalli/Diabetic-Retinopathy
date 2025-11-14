import os
import shutil
import pandas as pd
from sklearn.model_selection import train_test_split

# Set paths
base_dir = '/Users/pritam/Documents/College/3rd Year/6th Sem/IDP/Diabetic IDP Project'
train_dir = os.path.join(base_dir, 'data/processed/train')
val_dir = os.path.join(base_dir, 'data/processed/val')
labels_file = os.path.join(base_dir, 'data/trainLabels.csv')

# Create validation directory
os.makedirs(val_dir, exist_ok=True)

# Read and split data
df = pd.read_csv(labels_file)
train_df, val_df = train_test_split(df, test_size=0.2, stratify=df['level'], random_state=42)

# Move validation files
for _, row in val_df.iterrows():
    src_file = os.path.join(train_dir, row['image'] + '.jpeg')
    dst_file = os.path.join(val_dir, row['image'] + '.jpeg')
    if os.path.exists(src_file):
        shutil.move(src_file, dst_file)
        print(f'Moved {row["image"]} to validation set')

print('\nData split complete!')
print(f'Training samples: {len(train_df)}')
print(f'Validation samples: {len(val_df)}')