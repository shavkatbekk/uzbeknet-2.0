import os
import shutil
import random

# Source folder is "." because your 21 dish folders are sitting right here
source_folder = "."

# Target split folder names (matching the professional example)
splits = ["train_new", "val", "test"]

# Create fresh temporary directories to sort files
for s in splits:
    os.makedirs(s, exist_ok=True)

# Define percentage distribution (70%, 15%, 15%)
train_pct = 0.70
val_pct = 0.15

random.seed(42)

# Scan through every folder in this directory
for class_name in os.listdir(source_folder):
    class_path = os.path.join(source_folder, class_name)
    
    # Skip our script file and only look at the food folders
    if os.path.isdir(class_path) and class_name not in splits:
        # Create identical class folders inside train_new, val, and test
        for s in splits:
            os.makedirs(os.path.join(s, class_name), exist_ok=True)
            
        # Get all images in this food category
        images = [f for f in os.listdir(class_path) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.webp', '.jfif'))]
        random.shuffle(images)
        
        # Calculate split cutoffs for this specific class
        total = len(images)
        train_cutoff = int(total * train_pct)
        val_cutoff = train_cutoff + int(total * val_pct)
        
        # Physically move the files into their respective splits
        for i, img in enumerate(images):
            src_img_path = os.path.join(class_path, img)
            if i < train_cutoff:
                shutil.move(src_img_path, os.path.join("train_new", class_name, img))
            elif i < val_cutoff:
                shutil.move(src_img_path, os.path.join("val", class_name, img))
            else:
                shutil.move(src_img_path, os.path.join("test", class_name, img))
                
        # Remove the old folder now that it is empty
        try:
            os.rmdir(class_path)
        except OSError:
            pass

# Rename 'train_new' folder to become the official 'train' folder
if os.path.exists("train_new"):
    os.rename("train_new", "train")

print("Success! Your images are now perfectly separated into 'train', 'val', and 'test' folders at the current directory.")

