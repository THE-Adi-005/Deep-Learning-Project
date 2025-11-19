import os
import shutil
import re
from tqdm import tqdm

# --------------------
# CONFIG - edit these
# --------------------
SOURCE_TRAIN_DIR = r"C:\Users\Adithya R\DL Project\New_code\activity_split\train"
SOURCE_TEST_DIR  = r"C:\Users\Adithya R\DL Project\New_code\activity_split\test"
OUTPUT_DIR = r"C:\Users\Adithya R\DL Project\New_dataset\merged"  # will contain 'train' and 'test' subfolders
move_files = False  # if True, files will be moved (not copied)

# --------------------
# helpers
# --------------------
def get_main_label(folder_name):
    """
    Extract the main activity label from a folder name.
    Example:
        "archery,_non-hunting" -> "archery"
        "bicycling-road" -> "bicycling"
        "tennis_(indoor)" -> "tennis"
    """
    folder_name = folder_name.lower()
    folder_name = folder_name.replace("-", "_")
    # Take the first token before a comma, underscore, or parenthesis
    match = re.split(r"[,_\(]", folder_name)
    return match[0].strip() if match else folder_name.strip()

def safe_copy_or_move(src_file, dest_dir, move=False):
    """
    Copy (or move) src_file into dest_dir, avoiding name collisions by appending a suffix if needed.
    Returns destination path.
    """
    os.makedirs(dest_dir, exist_ok=True)
    base = os.path.basename(src_file)
    dst = os.path.join(dest_dir, base)

    if not os.path.exists(dst):
        try:
            if move:
                shutil.move(src_file, dst)
            else:
                shutil.copy2(src_file, dst)
            return dst
        except Exception as e:
            raise RuntimeError(f"Failed to copy/move {src_file} -> {dst}: {e}")
    # collision: append incremental suffix
    name, ext = os.path.splitext(base)
    i = 1
    while True:
        new_name = f"{name}__dup{i}{ext}"
        dst = os.path.join(dest_dir, new_name)
        if not os.path.exists(dst):
            try:
                if move:
                    shutil.move(src_file, dst)
                else:
                    shutil.copy2(src_file, dst)
                return dst
            except Exception as e:
                raise RuntimeError(f"Failed to copy/move {src_file} -> {dst}: {e}")
        i += 1

def merge_split(source_dir, out_split_dir, move=False):
    """
    Merge activity folders from source_dir into out_split_dir (which will contain one folder per main_label).
    Returns a dict of merged_counts {main_label: count}.
    """
    os.makedirs(out_split_dir, exist_ok=True)
    all_folders = [f for f in os.listdir(source_dir) if os.path.isdir(os.path.join(source_dir, f))]
    merged_counts = {}
    missing_count = 0

    for folder in tqdm(all_folders, desc=f"Merging ({os.path.basename(source_dir)})"):
        src_path = os.path.join(source_dir, folder)
        main_label = get_main_label(folder)
        dest_path = os.path.join(out_split_dir, main_label)
        os.makedirs(dest_path, exist_ok=True)

        files = [f for f in os.listdir(src_path) if os.path.isfile(os.path.join(src_path, f))]
        if len(files) == 0:
            missing_count += 1
            continue

        copied = 0
        for file in files:
            src_file = os.path.join(src_path, file)
            try:
                safe_copy_or_move(src_file, dest_path, move=move)
                copied += 1
            except Exception as e:
                print(f"⚠ Error copying {src_file}: {e}")

        merged_counts[main_label] = merged_counts.get(main_label, 0) + copied

    return merged_counts, missing_count

# --------------------
# Run for both splits
# --------------------
os.makedirs(OUTPUT_DIR, exist_ok=True)
out_train = os.path.join(OUTPUT_DIR, "train")
out_test  = os.path.join(OUTPUT_DIR, "test")

print("Merging train split...")
train_counts, train_missing = merge_split(SOURCE_TRAIN_DIR, out_train, move=move_files)
print("Merging test split...")
test_counts, test_missing = merge_split(SOURCE_TEST_DIR, out_test, move=move_files)

# --------------------
# Summary prints
# --------------------
print("\n=== Merge summary ===")
print(f"Output base dir : {OUTPUT_DIR}")
print(f"Train source    : {SOURCE_TRAIN_DIR} -> {out_train}")
print(f"Test source     : {SOURCE_TEST_DIR} -> {out_test}\n")

print(f"Train: merged {len(train_counts)} categories, folders with no files dropped: {train_missing}")
print(f"Test : merged {len(test_counts)} categories, folders with no files dropped: {test_missing}\n")

# show top 20 categories by count for train and test
def print_top_counts(d, title, top_n=20):
    print(f"--- {title} (top {top_n}) ---")
    items = sorted(d.items(), key=lambda x: x[1], reverse=True)
    for k, v in items[:top_n]:
        print(f"{k:<30}: {v}")
    if not items:
        print("(no categories)")

print_top_counts(train_counts, "Train")
print()
print_top_counts(test_counts, "Test")

# combined view
combined = {}
for k, v in train_counts.items():
    combined[k] = combined.get(k, 0) + v
for k, v in test_counts.items():
    combined[k] = combined.get(k, 0) + v

print()
print_top_counts(combined, "Combined dataset (train+test)", top_n=30)

print("\nDone. Check the merged directories. If you want files moved (source folders emptied), set move_files=True at the top and re-run.")
