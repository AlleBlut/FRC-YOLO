import os
import random
import shutil
from pathlib import Path

def split_dataset(base_dir, train_ratio=0.8):
    base_path = Path(base_dir)
    source_dir = base_path / "obj_train_data"
    
    if not source_dir.exists():
        print(f"Source directory not found: {source_dir}")
        return

    # Define target directories
    train_img_dir = base_path / "train" / "images"
    train_lbl_dir = base_path / "train" / "labels"
    val_img_dir = base_path / "val" / "images"
    val_lbl_dir = base_path / "val" / "labels"

    for d in [train_img_dir, train_lbl_dir, val_img_dir, val_lbl_dir]:
        d.mkdir(parents=True, exist_ok=True)

    # Collect all image files
    images = [p for p in source_dir.iterdir() if p.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']]
    random.seed(42)  # For reproducibility
    random.shuffle(images)

    split_index = int(len(images) * train_ratio)
    train_images = images[:split_index]
    val_images = images[split_index:]

    def process_split(img_list, target_img_dir, target_lbl_dir, split_name):
        count = 0
        for img_path in img_list:
            # Copy image
            shutil.copy(img_path, target_img_dir / img_path.name)
            
            # Copy corresponding label file if it exists
            lbl_path = source_dir / f"{img_path.stem}.txt"
            if lbl_path.exists():
                shutil.copy(lbl_path, target_lbl_dir / lbl_path.name)
            else:
                # Create an empty txt file for true background samples
                (target_lbl_dir / f"{img_path.stem}.txt").touch()
                
            count += 1
        print(f"Copied {count} images to {split_name}")

    process_split(train_images, train_img_dir, train_lbl_dir, "Train")
    process_split(val_images, val_img_dir, val_lbl_dir, "Validation")
    print("\nDataset split complete!")

if __name__ == "__main__":
    split_dataset("datasets/custom_annotated_augmented_v1")