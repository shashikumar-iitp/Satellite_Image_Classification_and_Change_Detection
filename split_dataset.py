import os
import shutil
import random
from glob import glob

# Configuration
SOURCE_DIR = 'dataset/EuroSAT/2750'  # Updated to match your dataset path
DEST_ROOT = 'dataset/classification'  # Where train/val/test will be created
TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
TEST_RATIO = 0.15
SEED = 42

random.seed(SEED)

# Create destination folders
def make_dirs(classes):
    for split in ['train', 'val', 'test']:
        for cls in classes:
            os.makedirs(os.path.join(DEST_ROOT, split, cls), exist_ok=True)

def split_and_copy():
    classes = [d for d in os.listdir(SOURCE_DIR) if os.path.isdir(os.path.join(SOURCE_DIR, d))]
    make_dirs(classes)
    summary = {}
    for cls in classes:
        img_paths = glob(os.path.join(SOURCE_DIR, cls, '*'))
        random.shuffle(img_paths)
        n_total = len(img_paths)
        n_train = int(n_total * TRAIN_RATIO)
        n_val = int(n_total * VAL_RATIO)
        n_test = n_total - n_train - n_val
        splits = {
            'train': img_paths[:n_train],
            'val': img_paths[n_train:n_train+n_val],
            'test': img_paths[n_train+n_val:]
        }
        for split, paths in splits.items():
            for src_path in paths:
                fname = os.path.basename(src_path)
                dst_path = os.path.join(DEST_ROOT, split, cls, fname)
                shutil.copy2(src_path, dst_path)
        summary[cls] = {k: len(v) for k, v in splits.items()}
    print("Split summary:")
    for cls, counts in summary.items():
        print(f"{cls}: train={counts['train']}, val={counts['val']}, test={counts['test']}")

if __name__ == "__main__":
    split_and_copy()
    print("Dataset split complete.") 