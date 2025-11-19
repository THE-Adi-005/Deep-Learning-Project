import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from PIL import Image, ImageDraw, ImageFont
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score, precision_score, recall_score
import logging

# ---------------------------
# CONFIG - edit these paths
# ---------------------------
TRAIN_DIR = r"C:\Users\Adithya R\DL Project\New_dataset\merged\train"   # class-organized train folder
TEST_DIR  = r"C:\Users\Adithya R\DL Project\New_dataset\merged\test"     # class-organized test folder
OUTPUT_DIR = r"C:\Users\Adithya R\DL Project\New_dataset\outputs"
BATCH_SIZE = 32
IMG_SIZE = (224, 224)
EPOCHS = 10
NUM_ANNOTATED = 30   # number of annotated test images to save
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Set up logging to capture errors
logging.basicConfig(
    filename=os.path.join(OUTPUT_DIR, "error_log.txt"),
    level=logging.ERROR,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

# ---------------------------
# Load datasets (train & test)
# ---------------------------
print("Loading datasets from directories (class folders expected)...")
try:
    train_ds = tf.keras.preprocessing.image_dataset_from_directory(
        TRAIN_DIR, image_size=IMG_SIZE, batch_size=BATCH_SIZE, label_mode='int', shuffle=True, seed=1337
    )
    test_ds = tf.keras.preprocessing.image_dataset_from_directory(
        TEST_DIR, image_size=IMG_SIZE, batch_size=BATCH_SIZE, label_mode='int', shuffle=False
    )
except Exception as e:
    print(f"Error loading datasets: {e}")
    logging.error(f"Error loading datasets: {e}")
    exit()

class_names = train_ds.class_names
num_classes = len(class_names)
print(f"Found {num_classes} classes.")
print("Class names (first 20):", class_names[:20])

# Prefetch for performance
train_ds = train_ds.prefetch(tf.data.AUTOTUNE)
test_ds = test_ds.prefetch(tf.data.AUTOTUNE)

# ---------------------------
# Helpers for plotting & saving
# ---------------------------
def save_history(history, out_path):
    try:
        df = pd.DataFrame(history.history)
        df.to_csv(out_path, index=False)
        print(f"Saved training history to {out_path}")
    except Exception as e:
        print(f"Error saving history to {out_path}: {e}")
        logging.error(f"Error saving history to {out_path}: {e}")

def save_model_summary(model, out_path):
    try:
        with open(out_path, "w") as fh:
            model.summary(print_fn=lambda s: fh.write(s + "\n"))
        print(f"Saved model summary to {out_path}")
    except Exception as e:
        print(f"Error saving model summary to {out_path}: {e}")
        logging.error(f"Error saving model summary to {out_path}: {e}")

def plot_confusion(cm, labels, out_png):
    try:
        plt.figure(figsize=(min(18, len(labels)*0.25 + 6), min(14, len(labels)*0.25 + 4)))
        sns.heatmap(cm, annot=False, cmap='viridis', cbar=True)
        plt.xticks(ticks=np.arange(len(labels))+0.5, labels=labels, rotation=90, fontsize=8)
        plt.yticks(ticks=np.arange(len(labels))+0.5, labels=labels, rotation=0, fontsize=8)
        plt.xlabel("Predicted")
        plt.ylabel("True")
        plt.title("Confusion Matrix")
        plt.tight_layout()
        plt.savefig(out_png, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved confusion matrix to {out_png}")
    except Exception as e:
        print(f"Error plotting confusion matrix to {out_png}: {e}")
        logging.error(f"Error plotting confusion matrix to {out_png}: {e}")

def plot_per_class_f1(per_class_f1, labels, out_png):
    try:
        plt.figure(figsize=(max(8, len(labels)*0.12), 6))
        plt.bar(range(len(labels)), per_class_f1)
        plt.xticks(range(len(labels)), labels, rotation=90, fontsize=8)
        plt.ylabel("F1-score")
        plt.title("Per-class F1 Scores")
        plt.tight_layout()
        plt.savefig(out_png, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved per-class F1-score plot to {out_png}")
    except Exception as e:
        print(f"Error plotting per-class F1 scores to {out_png}: {e}")
        logging.error(f"Error plotting per-class F1 scores to {out_png}: {e}")

def annotate_and_save_examples(test_dir, filepaths_ordered, y_true, y_pred, out_dir, num_examples=30):
    try:
        os.makedirs(out_dir, exist_ok=True)
        font = None
        try:
            font = ImageFont.truetype("arial.ttf", 16)
        except Exception:
            font = ImageFont.load_default()

        saved = 0
        for i, fp in enumerate(filepaths_ordered):
            if saved >= num_examples:
                break
            try:
                img = Image.open(fp).convert("RGB").resize((IMG_SIZE[1], IMG_SIZE[0]))
            except Exception:
                continue
            gt = y_true[i]
            pr = y_pred[i]
            # Use try-except to handle index errors in class_names
            try:
                gt_name = class_names[gt]
                pr_name = class_names[pr]
            except IndexError:
                gt_name = f"Class_{gt}"
                pr_name = f"Class_{pr}"
                logging.error(f"IndexError: gt={gt}, pr={pr} not in class_names (len={len(class_names)})")
            text = f"GT: {gt_name}  PRED: {pr_name}"
            draw = ImageDraw.Draw(img)
            draw.rectangle([0, 0, img.width, 26], fill=(0,0,0,150))
            draw.text((6, 4), text, font=font, fill=(255,255,255))
            outp = os.path.join(out_dir, f"annot_{i}_gt{gt}_pred{pr}.png")
            img.save(outp)
            saved += 1
        print(f"Saved {saved} annotated examples to {out_dir}")
    except Exception as e:
        print(f"Error annotating examples to {out_dir}: {e}")
        logging.error(f"Error annotating examples to {out_dir}: {e}")

# ---------------------------
# Model builders
# ---------------------------
def build_resnet50(num_classes):
    try:
        base_model = keras.applications.ResNet50(weights="imagenet", include_top=False, input_shape=IMG_SIZE + (3,))
        base_model.trainable = False
        inputs = keras.Input(shape=IMG_SIZE + (3,))
        x = keras.applications.resnet50.preprocess_input(inputs)
        x = base_model(x, training=False)
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dense(256, activation="relu")(x)
        x = layers.Dropout(0.3)(x)
        outputs = layers.Dense(num_classes, activation="softmax")(x)
        model = keras.Model(inputs, outputs, name="resnet50_head")
        model.compile(
            optimizer=keras.optimizers.Adam(1e-4),
            loss="sparse_categorical_crossentropy",
            metrics=[keras.metrics.SparseCategoricalAccuracy(name="acc"),
                     keras.metrics.SparseTopKCategoricalAccuracy(k=5, name="top5")]
        )
        return model
    except Exception as e:
        print(f"Error building ResNet50 model: {e}")
        logging.error(f"Error building ResNet50 model: {e}")
        return None

def build_efficientnetv2(num_classes):
    try:
        base = keras.applications.EfficientNetV2B0(weights="imagenet", include_top=False, input_shape=IMG_SIZE + (3,))
        base.trainable = False
        inputs = keras.Input(shape=IMG_SIZE + (3,))
        x = keras.applications.efficientnet_v2.preprocess_input(inputs)
        x = base(x, training=False)
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dense(256, activation="relu")(x)
        x = layers.Dropout(0.3)(x)
        outputs = layers.Dense(num_classes, activation="softmax")(x)
        model = keras.Model(inputs, outputs, name="effnetv2_head")
        model.compile(
            optimizer=keras.optimizers.Adam(1e-4),
            loss="sparse_categorical_crossentropy",
            metrics=[keras.metrics.SparseCategoricalAccuracy(name="acc"),
                     keras.metrics.SparseTopKCategoricalAccuracy(k=5, name="top5")]
        )
        return model
    except Exception as e:
        print(f"Error building EfficientNetV2 model: {e}")
        logging.error(f"Error building EfficientNetV2 model: {e}")
        return None

# ---------------------------
# Callbacks
# ---------------------------
checkpoint_resnet = keras.callbacks.ModelCheckpoint(
    filepath=os.path.join(OUTPUT_DIR, "resnet50_best.h5"),
    monitor="val_top5", mode="max", save_best_only=True, verbose=1
)
checkpoint_eff = keras.callbacks.ModelCheckpoint(
    filepath=os.path.join(OUTPUT_DIR, "effnetv2_best.h5"),
    monitor="val_top5", mode="max", save_best_only=True, verbose=1
)
early = keras.callbacks.EarlyStopping(monitor="val_top5", mode="max", patience=6, restore_best_weights=True, verbose=1)
reduce_lr = keras.callbacks.ReduceLROnPlateau(monitor="val_top5", mode="max", factor=0.5, patience=3, verbose=1)

# ---------------------------
# Train ResNet50
# ---------------------------
print("\nBuilding ResNet50 model...")
resnet_model = build_resnet50(num_classes)
if resnet_model is None:
    print("Skipping ResNet50 training due to model build failure.")
else:
    save_model_summary(resnet_model, os.path.join(OUTPUT_DIR, "resnet_summary.txt"))
    print("Training ResNet (head frozen)...")
    try:
        hist_res = resnet_model.fit(
            train_ds, validation_data=test_ds, epochs=EPOCHS,
            callbacks=[checkpoint_resnet, early, reduce_lr], verbose=1
        )
        save_history(hist_res, os.path.join(OUTPUT_DIR, "resnet_history.csv"))
        resnet_model.save(os.path.join(OUTPUT_DIR, "resnet50_final.h5"))
        print("Saved ResNet model.")
    except Exception as e:
        print(f"Error training ResNet50: {e}")
        logging.error(f"Error training ResNet50: {e}")

# ---------------------------
# Train EfficientNetV2
# ---------------------------
print("\nBuilding EfficientNetV2B0 model...")
eff_model = build_efficientnetv2(num_classes)
if eff_model is None:
    print("Skipping EfficientNetV2 training due to model build failure.")
else:
    save_model_summary(eff_model, os.path.join(OUTPUT_DIR, "effnetv2_summary.txt"))
    print("Training EfficientNetV2B0 (head frozen)...")
    try:
        hist_eff = eff_model.fit(
            train_ds, validation_data=test_ds, epochs=EPOCHS,
            callbacks=[checkpoint_eff, early, reduce_lr], verbose=1
        )
        save_history(hist_eff, os.path.join(OUTPUT_DIR, "effnetv2_history.csv"))
        eff_model.save(os.path.join(OUTPUT_DIR, "effnetv2_final.h5"))
        print("Saved EfficientNetV2 model.")
    except Exception as e:
        print(f"Error training EfficientNetV2: {e}")
        logging.error(f"Error training EfficientNetV2: {e}")

# ---------------------------
# EVALUATION on TEST dataset
# ---------------------------
def predict_on_dataset(model, dataset, class_names):
    try:
        y_trues = []
        preds = []
        probs = []
        filepaths = []
        for cls_idx, cls_name in enumerate(class_names):
            cls_dir = os.path.join(TEST_DIR, cls_name)
            if os.path.isdir(cls_dir):
                files = [os.path.join(cls_dir, f) for f in sorted(os.listdir(cls_dir)) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
                filepaths.extend(files)
        batch_paths = [filepaths[i:i+BATCH_SIZE] for i in range(0, len(filepaths), BATCH_SIZE)]
        for batch in tqdm(batch_paths, desc="Predicting on test files"):
            imgs = []
            labs = []
            for fp in batch:
                cls_name = Path(fp).parent.name
                try:
                    labs.append(class_names.index(cls_name))
                except ValueError:
                    labs.append(-1)  # Invalid label, will filter later
                    continue
                img = keras.preprocessing.image.load_img(fp, target_size=IMG_SIZE)
                arr = keras.preprocessing.image.img_to_array(img)
                imgs.append(arr)
            if not imgs:
                continue
            imgs = np.array(imgs)
            p = model.predict(imgs, verbose=0)
            probs.extend(p)
            preds.extend(np.argmax(p, axis=1))
            y_trues.extend(labs)
        # Filter out invalid labels
        valid_indices = [i for i, lab in enumerate(y_trues) if lab != -1]
        y_trues = np.array([y_trues[i] for i in valid_indices], dtype=int)
        preds = np.array([preds[i] for i in valid_indices], dtype=int)
        probs = np.vstack([probs[i] for i in valid_indices])
        filepaths = [filepaths[i] for i in valid_indices]
        return probs, y_trues, preds, filepaths
    except Exception as e:
        print(f"Error predicting on dataset: {e}")
        logging.error(f"Error predicting on dataset: {e}")
        return np.array([]), np.array([]), np.array([]), []

# Evaluate ResNet
print("\nEvaluating ResNet on test set...")
resnet_probs, y_test, y_pred_resnet, test_filepaths = predict_on_dataset(resnet_model, test_ds, class_names)
if len(y_test) > 0:
    try:
        acc_res = accuracy_score(y_test, y_pred_resnet)
        print("ResNet test accuracy:", acc_res)
        # Use unique labels from y_test and y_pred_resnet
        unique_labels = np.unique(np.concatenate([y_test, y_pred_resnet]))
        valid_class_names = [class_names[i] for i in unique_labels if i < len(class_names)]
        try:
            report_res = classification_report(y_test, y_pred_resnet, target_names=valid_class_names, zero_division=0, output_dict=True)
            pd.DataFrame(report_res).transpose().to_csv(os.path.join(OUTPUT_DIR, "resnet_classification_report.csv"))
            print("Saved ResNet classification report.")
        except Exception as e:
            print(f"Error generating ResNet classification report: {e}")
            logging.error(f"Error generating ResNet classification report: {e}")
        try:
            cm_res = confusion_matrix(y_test, y_pred_resnet)
            pd.DataFrame(cm_res).to_csv(os.path.join(OUTPUT_DIR, "resnet_confusion_matrix.csv"), index=False)
            plot_confusion(cm_res, valid_class_names, os.path.join(OUTPUT_DIR, "resnet_confusion_matrix.png"))
        except Exception as e:
            print(f"Error generating ResNet confusion matrix: {e}")
            logging.error(f"Error generating ResNet confusion matrix: {e}")
        try:
            per_class_f1_res = [report_res[c]['f1-score'] if c in report_res else 0.0 for c in valid_class_names]
            plot_per_class_f1(per_class_f1_res, valid_class_names, os.path.join(OUTPUT_DIR, "resnet_per_class_f1.png"))
            pd.DataFrame({"class": valid_class_names, "f1": per_class_f1_res}).to_csv(os.path.join(OUTPUT_DIR, "resnet_per_class_f1.csv"), index=False)
        except Exception as e:
            print(f"Error generating ResNet per-class F1 scores: {e}")
            logging.error(f"Error generating ResNet per-class F1 scores: {e}")
        annotate_and_save_examples(TEST_DIR, test_filepaths, y_test, y_pred_resnet, os.path.join(OUTPUT_DIR, "resnet_annotated"), NUM_ANNOTATED)
    except Exception as e:
        print(f"Error evaluating ResNet: {e}")
        logging.error(f"Error evaluating ResNet: {e}")
else:
    print("No valid test data for ResNet evaluation.")

# Evaluate EfficientNet
print("\nEvaluating EfficientNetV2 on test set...")
eff_probs, y_test_eff, y_pred_eff, test_filepaths_eff = predict_on_dataset(eff_model, test_ds, class_names)
if len(y_test_eff) > 0:
    try:
        acc_eff = accuracy_score(y_test_eff, y_pred_eff)
        print("EffNet test accuracy:", acc_eff)
        # Use unique labels from y_test_eff and y_pred_eff
        unique_labels_eff = np.unique(np.concatenate([y_test_eff, y_pred_eff]))
        valid_class_names_eff = [class_names[i] for i in unique_labels_eff if i < len(class_names)]
        try:
            report_eff = classification_report(y_test_eff, y_pred_eff, target_names=valid_class_names_eff, zero_division=0, output_dict=True)
            pd.DataFrame(report_eff).transpose().to_csv(os.path.join(OUTPUT_DIR, "effnet_classification_report.csv"))
            print("Saved EfficientNet classification report.")
        except Exception as e:
            print(f"Error generating EfficientNet classification report: {e}")
            logging.error(f"Error generating EfficientNet classification report: {e}")
        try:
            cm_eff = confusion_matrix(y_test_eff, y_pred_eff)
            pd.DataFrame(cm_eff).to_csv(os.path.join(OUTPUT_DIR, "effnet_confusion_matrix.csv"), index=False)
            plot_confusion(cm_eff, valid_class_names_eff, os.path.join(OUTPUT_DIR, "effnet_confusion_matrix.png"))
        except Exception as e:
            print(f"Error generating EfficientNet confusion matrix: {e}")
            logging.error(f"Error generating EfficientNet confusion matrix: {e}")
        try:
            per_class_f1_eff = [report_eff[c]['f1-score'] if c in report_eff else 0.0 for c in valid_class_names_eff]
            plot_per_class_f1(per_class_f1_eff, valid_class_names_eff, os.path.join(OUTPUT_DIR, "effnet_per_class_f1.png"))
            pd.DataFrame({"class": valid_class_names_eff, "f1": per_class_f1_eff}).to_csv(os.path.join(OUTPUT_DIR, "effnet_per_class_f1.csv"), index=False)
        except Exception as e:
            print(f"Error generating EfficientNet per-class F1 scores: {e}")
            logging.error(f"Error generating EfficientNet per-class F1 scores: {e}")
        annotate_and_save_examples(TEST_DIR, test_filepaths_eff, y_test_eff, y_pred_eff, os.path.join(OUTPUT_DIR, "effnet_annotated"), NUM_ANNOTATED)
    except Exception as e:
        print(f"Error evaluating EfficientNet: {e}")
        logging.error(f"Error evaluating EfficientNet: {e}")
else:
    print("No valid test data for EfficientNet evaluation.")

# ---------------------------
# Save a short CSV summary
# ---------------------------
summary = {
    "model": [],
    "accuracy": []
}
if 'acc_res' in locals():
    summary["model"].append("resnet50")
    summary["accuracy"].append(acc_res)
if 'acc_eff' in locals():
    summary["model"].append("effnetv2")
    summary["accuracy"].append(acc_eff)
try:
    pd.DataFrame(summary).to_csv(os.path.join(OUTPUT_DIR, "models_accuracy_summary.csv"), index=False)
    print("Saved models accuracy summary.")
except Exception as e:
    print(f"Error saving models accuracy summary: {e}")
    logging.error(f"Error saving models accuracy summary: {e}")

print("\nAll done. Outputs saved to:", OUTPUT_DIR)