import os
import re
import numpy as np
from tqdm import tqdm
from scipy.io import loadmat
import json
import random
import shutil

# ---------------------------
# CONFIG
# ---------------------------
MAT_PATH = r"C:\Users\Adithya R\DL Project\mpii_human_pose_v1_u12_2\mpii_human_pose_v1_u12_2\mpii_human_pose_v1_u12_1.mat"
IMAGES_DIR = r"C:\Users\Adithya R\DL Project\mpii_human_pose_v1\images"
OUTPUT_DIR = r"C:\Users\Adithya R\DL Project\New_code\activity_split"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---------------------------
# UTILITIES
# ---------------------------

def safe_get(obj, attr, default=None):
    if obj is None:
        return default
    try:
        val = getattr(obj, attr, default)
        if isinstance(val, np.ndarray) and val.size == 0:
            return default
        return val
    except Exception:
        return default

def clean_label(label):
    """Sanitize activity name to be safe for Windows file system."""
    if not label:
        return "unknown"
    label = str(label).strip().lower().replace(" ", "_")
    # Remove or replace forbidden characters
    label = re.sub(r'[<>:"/\\|?*]', "", label)
    label = re.sub(r'[,;!@#$%^&()+=~`]', "", label)
    label = re.sub(r'\++', "_", label)
    return label[:100]  # limit length

def load_release(mat_path):
    data = loadmat(mat_path, struct_as_record=False, squeeze_me=True)
    return data["RELEASE"]

# ---------------------------
# PARSING
# ---------------------------

def parse_annolist(release, images_dir):
    annolist = np.atleast_1d(release.annolist)
    acts = getattr(release, "act", None)

    records = []
    for i, ann in enumerate(tqdm(annolist, desc="Parsing MPII annotations")):
        if not hasattr(ann, "image") or ann.image is None:
            continue

        img_name = ann.image.name
        if not img_name.lower().endswith((".jpg", ".jpeg", ".png")):
            img_name += ".jpg"

        img_path = os.path.join(images_dir, img_name)
        if not os.path.exists(img_path):
            continue

        if acts is None or len(acts) <= i:
            continue

        act_entry = acts[i]
        activity = (
            safe_get(act_entry, "act_name", None)
            or safe_get(act_entry, "cat_name", None)
        )

        if not activity or (isinstance(activity, np.ndarray) and activity.size == 0):
            continue

        records.append({
            "img_path": img_path,
            "activity": clean_label(activity)
        })

    return records


# ---------------------------
# SPLIT + SAVE
# ---------------------------

def split_dataset(records, train_ratio=0.8, seed=42):
    random.seed(seed)
    random.shuffle(records)
    n_train = int(len(records) * train_ratio)
    return records[:n_train], records[n_train:]

def save_split(records, output_dir, split_name):
    split_dir = os.path.join(output_dir, split_name)
    os.makedirs(split_dir, exist_ok=True)

    class_map = {}
    for rec in tqdm(records, desc=f"Saving {split_name} images"):
        label = rec["activity"]
        img_path = rec["img_path"]

        target_dir = os.path.join(split_dir, label)
        os.makedirs(target_dir, exist_ok=True)

        filename = os.path.basename(img_path)
        dest_path = os.path.join(target_dir, filename)
        if not os.path.exists(dest_path):
            try:
                shutil.copy(img_path, dest_path)
            except Exception as e:
                print(f"Skipped {img_path}: {e}")
                continue

        class_map[label] = class_map.get(label, 0) + 1

    json_path = os.path.join(output_dir, f"{split_name}_metadata.json")
    with open(json_path, "w") as f:
        json.dump(class_map, f, indent=2)

    print(f"Saved {split_name} split with {len(records)} images.")
    print(f"Metadata saved to: {json_path}")


# ---------------------------
# RUN
# ---------------------------

if __name__ == "__main__":
    print("[*] Loading MPII annotations...")
    release = load_release(MAT_PATH)

    print("[*] Parsing images and activity labels...")
    records = parse_annolist(release, IMAGES_DIR)
    print(f"Parsed {len(records)} valid annotated images with activity labels.")

    train_records, test_records = split_dataset(records)
    print(f"Train: {len(train_records)}, Test: {len(test_records)}")

    save_split(train_records, OUTPUT_DIR, "train")
    save_split(test_records, OUTPUT_DIR, "test")

    print("Dataset ready for model training!")