import os
import glob
import time
import json
import re
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score, precision_score, recall_score

from scipy.io import loadmat

# =======================
# CONFIG
# =======================
BASE_DIR = r"C:\Users\Adithya R\DL Project"
TRAIN_DIR = r"C:\Users\Adithya R\DL Project\New_code\activity_split\train"   # class subfolders: train
TEST_DIR = r"C:\Users\Adithya R\DL Project\New_code\activity_split\test" # test images folder (files)
MAT_PATH = r"C:\Users\Adithya R\DL Project\mpii_human_pose_v1_u12_2\mpii_human_pose_v1_u12_2\mpii_human_pose_v1_u12_1.mat"

OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

BATCH_SIZE = 32
IMG_SIZE = (224, 224)
EPOCHS = 10
SEED = 42
TOPK_CONF_MATRIX = 20

# =======================
# UTILITIES
# =======================
def clean_label(lbl):
    if lbl is None: return "unknown"
    s = str(lbl).strip().lower()
    s = re.sub(r'\s+', '_', s)
    s = re.sub(r'\++', '_', s)
    s = re.sub(r'[^a-z0-9_]', '', s)
    return s[:150]

def load_mat_mapping(mat_path):
    """Load RELEASE from MPII .mat and return mapping: filename -> cleaned activity label."""
    data = loadmat(mat_path, squeeze_me=True, struct_as_record=False)
    release = data.get('RELEASE')
    mapping = {}
    if release is None:
        raise RuntimeError("RELEASE not found in .mat file")
    annolist = np.atleast_1d(release.annolist)
    acts = getattr(release, 'act', None)
    for i, ann in enumerate(annolist):
        imgname = None
        if hasattr(ann, 'image') and getattr(ann.image, 'name', None):
            imgname = ann.image.name
        if not imgname:
            continue
        act_name = None
        try:
            if acts is not None and len(np.atleast_1d(acts)) > i:
                a = acts[i]
                act_name = getattr(a, 'act_name', None) or getattr(a, 'cat_name', None)
        except Exception:
            act_name = None
        mapping[imgname] = clean_label(act_name)
    return mapping

def gather_test_files(test_root):
    patterns = ["**/*.jpg","**/*.jpeg","**/*.png"]
    files=[]
    for pat in patterns:
        files.extend(glob.glob(os.path.join(test_root, pat), recursive=True))
    files = sorted(files)
    return files

def build_tf_dataset_from_paths(paths, batch_size, img_size):
    paths_ds = tf.data.Dataset.from_tensor_slices(paths)
    def load_image(path):
        img = tf.io.read_file(path)
        img = tf.image.decode_jpeg(img, channels=3)
        img = tf.image.resize(img, img_size)
        img = tf.cast(img, tf.float32)
        return img, path
    ds = paths_ds.map(load_image, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds

# =======================
# LOAD TRAIN DATA
# =======================
print("Loading training dataset from:", TRAIN_DIR)
train_ds = keras.preprocessing.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode='int',
    shuffle=True,
    seed=SEED
)
class_names = train_ds.class_names
num_classes = len(class_names)
print(f"Found {num_classes} classes. Sample classes: {class_names[:10]}")

train_ds = train_ds.prefetch(tf.data.AUTOTUNE)

# =======================
# MODEL BUILDERS
# =======================
def build_resnet50(num_classes):
    base_model = keras.applications.ResNet50(weights="imagenet", include_top=False, input_shape=IMG_SIZE+(3,))
    base_model.trainable = False
    inputs = keras.Input(shape=IMG_SIZE+(3,))
    x = keras.applications.resnet50.preprocess_input(inputs)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    model = keras.Model(inputs, outputs)
    model.compile(optimizer=keras.optimizers.Adam(1e-4),
                  loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model

def build_efficientnetv2(num_classes):
    base_model = keras.applications.efficientnet_v2.EfficientNetV2B0(weights="imagenet", include_top=False, input_shape=IMG_SIZE+(3,))
    base_model.trainable = False
    inputs = keras.Input(shape=IMG_SIZE+(3,))
    x = keras.applications.efficientnet_v2.preprocess_input(inputs)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    model = keras.Model(inputs, outputs)
    model.compile(optimizer=keras.optimizers.Adam(1e-4),
                  loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model

# =======================
# BUILD & TRAIN
# =======================
print("\nBuilding models...")
resnet_model = build_resnet50(num_classes)
vit_model = build_efficientnetv2(num_classes)   # named 'vit' per previous usage, actually EfficientNetV2 backbone
print("Models built.\n")

# Optional: show summaries to console
print("ResNet50 summary:")
resnet_model.summary()
print("\nEfficientNetV2 summary:")
vit_model.summary()

# Train (if you already have saved models you can skip training and load)
print("\nTraining ResNet50...")
resnet_model.fit(train_ds, epochs=EPOCHS)
resnet_path = os.path.join(OUTPUT_DIR, "resnet50_model")
resnet_model.save(resnet_path, save_format='tf')
print("Saved ResNet to:", resnet_path)

print("\nTraining EfficientNetV2 (ViT placeholder)...")
vit_model.fit(train_ds, epochs=EPOCHS)
vit_path = os.path.join(OUTPUT_DIR, "efficientnetv2_model")
vit_model.save(vit_path, save_format='tf')
print("Saved EfficientNet to:", vit_path)

# Save model summaries text
with open(os.path.join(OUTPUT_DIR, "model_summaries.txt"), "w") as f:
    f.write("=== ResNet50 ===\n")
    resnet_model.summary(print_fn=lambda x: f.write(x+"\n"))
    f.write("\n=== EfficientNetV2 ===\n")
    vit_model.summary(print_fn=lambda x: f.write(x+"\n"))

# =======================
# PREDICTION ON TEST SET
# =======================
print("\nLoading MPII .mat mapping for true labels...")
mat_map = load_mat_mapping(MAT_PATH)
print(f"Loaded {len(mat_map)} mappings from .mat file (filename -> activity)")

print("\nGathering test images from:", TEST_DIR)
test_files = gather_test_files(TEST_DIR)
print("Found test image files:", len(test_files))

# Build batched dataset of raw resized images + file paths
test_ds = build_tf_dataset_from_paths(test_files, batch_size=BATCH_SIZE, img_size=IMG_SIZE)

def batch_preprocess_resnet(batch_imgs):
    # batch_imgs is numpy array (B,H,W,3) with float values [0..255]
    return keras.applications.resnet50.preprocess_input(batch_imgs)

def batch_preprocess_eff(batch_imgs):
    return keras.applications.efficientnet_v2.preprocess_input(batch_imgs)

# Predict function: returns list of (filepath, predicted_label_name)
def predict_on_dataset(model, preprocess_fn, files_dataset, class_names):
    preds_labels = []
    filepaths = []
    for batch_imgs, batch_paths in tqdm(files_dataset, desc="Predicting batches"):
        imgs_np = batch_imgs.numpy()
        imgs_pp = preprocess_fn(imgs_np)
        out = model.predict(imgs_pp, verbose=0)
        pred_idx = np.argmax(out, axis=1)
        # convert tf paths to python strings
        batch_paths = [p.numpy().decode('utf-8') if isinstance(p, tf.Tensor) or isinstance(p, bytes) else p for p in batch_paths]
        for p, idx in zip(batch_paths, pred_idx):
            label_name = class_names[int(idx)] if int(idx) < len(class_names) else "unknown"
            preds_labels.append(label_name)
            filepaths.append(p)
    return filepaths, preds_labels

print("\nPredicting test set with ResNet50...")
files_r, preds_r = predict_on_dataset(resnet_model, batch_preprocess_resnet, test_ds, class_names)
print("Predicting test set with EfficientNetV2...")
files_e, preds_e = predict_on_dataset(vit_model, batch_preprocess_eff, test_ds, class_names)

# Build DataFrame merging predictions and true labels (from .mat)
rows = []
for fp, pr_r, pr_e in zip(files_r, preds_r, preds_e):
    fname = os.path.basename(fp)
    true_lbl = mat_map.get(fname, "unknown")
    rows.append({
        "filepath": fp,
        "filename": fname,
        "true_label": clean_label(true_lbl),
        "pred_resnet": clean_label(pr_r),
        "pred_effnet": clean_label(pr_e)
    })
df_preds = pd.DataFrame(rows)
df_preds.to_csv(os.path.join(OUTPUT_DIR, "predictions_for_eval.csv"), index=False)
print("Saved predictions_for_eval.csv to output folder.")

# Filter to samples that have a known true label from .mat
df_eval = df_preds[df_preds['true_label'] != "unknown"].copy()
print(f"Number of test images with known .mat labels (will evaluate): {len(df_eval)} (skipped {len(df_preds)-len(df_eval)})")

# =======================
# METRICS PER MODEL
# =======================
def compute_and_save_metrics(df, pred_col, model_name):
    y_true = df['true_label'].tolist()
    y_pred = df[pred_col].tolist()
    labels = sorted(list(set(y_true)))   # only labels present in true set
    # classification report dict
    report = classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0)
    # per-class accuracy (correct / total)
    per_class_rows = []
    for lab in labels:
        support = int(report[lab]['support'])
        prec = float(report[lab]['precision'])
        rec = float(report[lab]['recall'])
        f1 = float(report[lab]['f1-score'])
        # compute per-class accuracy (same as recall for single-label, but keep for completeness)
        # In multi-class, per-class accuracy = (#correct predictions for that class) / support
        per_class_rows.append({
            "class": lab,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "support": support
        })
    df_metrics = pd.DataFrame(per_class_rows).sort_values("support", ascending=False)
    # overall accuracy and macro f1
    overall_acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
    # save CSV & report
    csv_path = os.path.join(OUTPUT_DIR, f"{model_name}_per_class_metrics.csv")
    txt_path = os.path.join(OUTPUT_DIR, f"{model_name}_classification_report.txt")
    df_metrics.to_csv(csv_path, index=False)
    with open(txt_path, "w") as f:
        f.write(classification_report(y_true, y_pred, labels=labels, zero_division=0))
    # confusion matrix full (save numeric CSV)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    cm_df = pd.DataFrame(cm, index=labels, columns=labels)
    cm_df.to_csv(os.path.join(OUTPUT_DIR, f"{model_name}_confusion_matrix_full.csv"))
    # also save a readable heatmap for top-K frequent true classes
    topk = list(df['true_label'].value_counts().index[:TOPK_CONF_MATRIX])
    if len(topk) > 0:
        topk_cm = confusion_matrix(y_true, y_pred, labels=topk)
        plt.figure(figsize=(12,10))
        sns.heatmap(topk_cm, xticklabels=topk, yticklabels=topk, cmap='Blues', annot=False)
        plt.title(f"{model_name} Confusion (top {len(topk)})")
        plt.xlabel("Predicted"); plt.ylabel("True")
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, f"{model_name}_confusion_top{len(topk)}.png"))
        plt.close()
    # save summary json
    summary = {
        "model": model_name,
        "overall_accuracy": float(overall_acc),
        "macro_f1": float(macro_f1),
        "num_test_samples": len(y_true),
        "num_classes_evaluated": len(labels)
    }
    with open(os.path.join(OUTPUT_DIR, f"{model_name}_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    return df_metrics, summary

print("\nComputing metrics for ResNet50...")
res_metrics, res_summary = compute_and_save_metrics(df_eval, 'pred_resnet', 'resnet50')

print("\nComputing metrics for EfficientNetV2...")
eff_metrics, eff_summary = compute_and_save_metrics(df_eval, 'pred_effnet', 'efficientnetv2')

# Save comparison summary
comp = pd.DataFrame([res_summary, eff_summary])
comp.to_csv(os.path.join(OUTPUT_DIR, "models_comparison_summary.csv"), index=False)

# Print quick console summary
print("\n==== EVALUATION SUMMARY ====")
print("Number of classes (train):", num_classes)
print("Test images found:", len(test_files))
print("Test images evaluated (with .mat label):", len(df_eval))
print("\nResNet50 overall:", res_summary)
print("EfficientNetV2 overall:", eff_summary)
print("\nTop 10 classes by support in test set:")
print(df_eval['true_label'].value_counts().head(10))

print("\nPer-class metrics (ResNet50) sample:")
print(res_metrics.head(10).to_string(index=False))

print("\nPer-class metrics (EfficientNetV2) sample:")
print(eff_metrics.head(10).to_string(index=False))

print(f"\nAll artifacts saved to: {OUTPUT_DIR}")
