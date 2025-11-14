import os

base_dir = "/Users/pritam/Documents/College/3rd Year/6th Sem/IDP/Diabetic IDP Project"
data_path = os.path.join(base_dir, "data/raw")
train_path = os.path.join(data_path, "train")
test_path = os.path.join(data_path, "test")
labels_path = os.path.join(base_dir, "data", "trainLabels.csv")

# Check if directories exist
if os.path.exists(train_path):
    print(f"Train Images: {len(os.listdir(train_path))}")
else:
    print("⚠️ Train directory does not exist!")

if os.path.exists(test_path):
    print(f"Test Images: {len(os.listdir(test_path))}")
else:
    print("⚠️ Test directory does not exist!")

# Check if labels file exists
if os.path.exists(labels_path):
    print(f"Train Labels Exists: {os.path.exists(labels_path)}")
else:
    print("⚠️ Train labels file does not exist!")
