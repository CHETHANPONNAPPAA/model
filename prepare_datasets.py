import os
import shutil
from pathlib import Path

# === Paths ===
RAW_ROOT = Path(r"C:\Users\cheth\PycharmProjects\Mobilenetv2 model\raw_datasets")  # Folder containing 3 Kaggle datasets
TARGET_DIR = Path(r"C:\Users\cheth\PycharmProjects\Mobilenetv2 model\dataset")     # Final arranged dataset

# === Selected Classes ===
SELECTED_CLASSES = [
    "Powdery_Mildew",
    "Leaf_Rust",
    "Bacterial_Wilt",
    "Bacterial_Leaf_Spot",
    "Tobacco_Mosaic_Virus",
    "Cucumber_Mosaic_Virus",
    "Healthy"
]

# === Utility function to copy images ===
def copy_matching_images(src_root: Path, dst_root: Path, class_name: str, limit=200):
    """Copies up to `limit` images from folders/files matching the class name."""
    count = 0
    for root, _, files in os.walk(src_root):
        for f in files:
            if count >= limit:
                return
            f_lower = f.lower()
            root_lower = str(root).lower()
            # Match based on class name keywords
            if any(k in f_lower or k in root_lower for k in class_name.lower().split("_")):
                src_path = Path(root) / f
                dst_path = dst_root / class_name
                dst_path.mkdir(parents=True, exist_ok=True)
                try:
                    shutil.copy2(src_path, dst_path / f)
                    count += 1
                except Exception as e:
                    print(f"Skipped {f}: {e}")

# === Main merge ===
def prepare_dataset():
    print("🔍 Searching for classes in:", RAW_ROOT)
    for dataset_folder in RAW_ROOT.iterdir():
        if dataset_folder.is_dir():
            print(f"📂 Checking dataset: {dataset_folder.name}")
            for cname in SELECTED_CLASSES:
                copy_matching_images(dataset_folder, TARGET_DIR, cname)

    print("\n✅ Dataset prepared at:", TARGET_DIR)

# === Run ===
if __name__ == "__main__":
    prepare_dataset()
