import tensorflow as tf
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
from collections import Counter
import os

# --- Configuration: UPDATE THESE PATHS IF NEEDED ---
TEST_DIR   = r"C:\Users\Adithya R\DL Project\New_dataset\merged\test"
OUTPUT_DIR = r"C:\Users\Adithya R\DL Project\New_dataset\outputs"

# Use the FINAL models saved after training (not the best checkpoints)
# These contain the complete architecture
EFFNET_MODEL_PATH = os.path.join(OUTPUT_DIR, "effnetv2_final.h5")
RESNET_MODEL_PATH = os.path.join(OUTPUT_DIR, "resnet50_final.h5")

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
TOP_K = 20  # Plot the matrix for the top K most frequent classes

# --- Step 1: Load the Test Dataset ---
print("Loading test data...")
test_dataset = tf.keras.preprocessing.image_dataset_from_directory(
    TEST_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode='int',
    shuffle=False  # Important for matching labels to predictions
)

class_names = test_dataset.class_names
NUM_CLASSES = len(class_names)
print(f"Found {NUM_CLASSES} classes in test dataset.")
print(f"First 10 class names: {class_names[:10]}")

# --- Step 2: Rebuild and Load Models ---
# We'll rebuild the architecture exactly as in training, then load weights

def rebuild_resnet50(num_classes):
    """Rebuild ResNet50 architecture from training script."""
    base_model = tf.keras.applications.ResNet50(
        weights="imagenet", 
        include_top=False, 
        input_shape=IMAGE_SIZE + (3,)
    )
    base_model.trainable = False
    
    inputs = tf.keras.Input(shape=IMAGE_SIZE + (3,))
    x = tf.keras.applications.resnet50.preprocess_input(inputs)
    x = base_model(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(256, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)
    
    model = tf.keras.Model(inputs, outputs, name="resnet50_head")
    return model

def rebuild_efficientnetv2(num_classes):
    """Rebuild EfficientNetV2B0 architecture from training script."""
    base = tf.keras.applications.EfficientNetV2B0(
        weights="imagenet", 
        include_top=False, 
        input_shape=IMAGE_SIZE + (3,)
    )
    base.trainable = False
    
    inputs = tf.keras.Input(shape=IMAGE_SIZE + (3,))
    x = tf.keras.applications.efficientnet_v2.preprocess_input(inputs)
    x = base(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(256, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)
    
    model = tf.keras.Model(inputs, outputs, name="effnetv2_head")
    return model

print("\nLoading saved models...")

# Try loading ResNet50
try:
    print("Rebuilding ResNet50 architecture...")
    resnet_model = rebuild_resnet50(NUM_CLASSES)
    print("Loading ResNet50 weights...")
    resnet_model.load_weights(RESNET_MODEL_PATH)
    print("ResNet50 model loaded successfully.")
except Exception as e:
    print(f"Error loading ResNet50 model: {e}")
    print("Trying to load complete model with compile=False...")
    try:
        resnet_model = tf.keras.models.load_model(RESNET_MODEL_PATH, compile=False)
        print("ResNet50 model loaded successfully (without compilation).")
    except Exception as e2:
        print(f"Second attempt failed: {e2}")
        resnet_model = None

# Try loading EfficientNetV2B0
try:
    print("\nRebuilding EfficientNetV2B0 architecture...")
    effnet_model = rebuild_efficientnetv2(NUM_CLASSES)
    print("Loading EfficientNetV2B0 weights...")
    effnet_model.load_weights(EFFNET_MODEL_PATH)
    print("EfficientNetV2B0 model loaded successfully.")
except Exception as e:
    print(f"Error loading EfficientNetV2B0 model: {e}")
    print("Trying to load complete model with compile=False...")
    try:
        effnet_model = tf.keras.models.load_model(EFFNET_MODEL_PATH, compile=False)
        print("EfficientNetV2B0 model loaded successfully (without compilation).")
    except Exception as e2:
        print(f"Second attempt failed: {e2}")
        effnet_model = None

# --- Step 3: Helper Functions ---

def get_predictions_and_labels(model, dataset):
    """Gets predictions and true labels from a dataset."""
    print(f"Generating predictions...")
    predictions = model.predict(dataset, verbose=1)
    predicted_labels = np.argmax(predictions, axis=1)
    true_labels = np.concatenate([y for x, y in dataset], axis=0)
    print(f"Generated {len(predicted_labels)} predictions.")
    return predicted_labels, true_labels

def plot_top_k_confusion_matrix(y_pred, y_true, all_class_names, k, model_name):
    """Calculates, filters, and plots a confusion matrix for the top K classes."""
    print(f"\n{'='*60}")
    print(f"Generating Top-{k} confusion matrix for {model_name}")
    print(f"{'='*60}")

    # Count samples per class in test set
    class_counts = Counter(y_true)
    top_k_indices = [item[0] for item in class_counts.most_common(k)]
    top_k_names = [all_class_names[i] for i in top_k_indices]
    
    print(f"\nTop {k} classes by sample count in test set:")
    for idx, class_idx in enumerate(top_k_indices):
        print(f"  {idx+1}. {all_class_names[class_idx]}: {class_counts[class_idx]} samples")

    # Filter to keep only samples from the top K classes
    top_k_filter = np.isin(y_true, top_k_indices)
    y_true_filtered = y_true[top_k_filter]
    y_pred_filtered = y_pred[top_k_filter]

    print(f"\nFiltered data: {len(y_true_filtered)} samples from top {k} classes")

    # Calculate accuracy for these top K classes
    accuracy = np.mean(y_true_filtered == y_pred_filtered)
    print(f"Accuracy on top {k} classes: {accuracy:.4f} ({accuracy*100:.2f}%)")

    # Generate the confusion matrix using the filtered data
    cm = confusion_matrix(y_true_filtered, y_pred_filtered, labels=top_k_indices)
    
    # Calculate per-class accuracy
    per_class_acc = cm.diagonal() / cm.sum(axis=1)
    print(f"\nPer-class accuracy for top {k} classes:")
    for idx, class_idx in enumerate(top_k_indices):
        print(f"  {all_class_names[class_idx]}: {per_class_acc[idx]:.4f} ({per_class_acc[idx]*100:.2f}%)")

    # Create DataFrame for better visualization
    cm_df = pd.DataFrame(cm, index=top_k_names, columns=top_k_names)

    # Save confusion matrix as CSV
    csv_filename = os.path.join(OUTPUT_DIR, f'{model_name}_top_{k}_confusion_matrix.csv')
    cm_df.to_csv(csv_filename)
    print(f"\nSaved confusion matrix CSV to {csv_filename}")

    # Plotting
    plt.style.use('seaborn-v0_8-darkgrid')
    fig, ax = plt.subplots(figsize=(20, 16))
    
    # Create heatmap
    sns.heatmap(cm_df, annot=True, fmt='d', cmap='Blues', 
                linewidths=0.5, cbar_kws={'label': 'Number of Samples'},
                ax=ax)
    
    ax.set_title(f'Top {k} Classes Confusion Matrix - {model_name}\nOverall Accuracy: {accuracy:.4f}', 
                 fontsize=22, fontweight='bold', pad=20)
    ax.set_ylabel('Actual Class', fontsize=18, fontweight='bold')
    ax.set_xlabel('Predicted Class', fontsize=18, fontweight='bold')
    
    plt.xticks(rotation=45, ha='right', fontsize=10)
    plt.yticks(rotation=0, fontsize=10)
    plt.tight_layout()
    
    # Save plot
    output_filename = os.path.join(OUTPUT_DIR, f'{model_name}_top_{k}_confusion_matrix.png')
    plt.savefig(output_filename, dpi=300, bbox_inches='tight')
    print(f"Saved confusion matrix plot to {output_filename}")
    plt.close()

    return cm, accuracy, per_class_acc

def generate_detailed_report(y_pred, y_true, all_class_names, k, model_name):
    """Generate a detailed classification report for top K classes."""
    print(f"\nGenerating detailed classification report for {model_name}...")
    
    class_counts = Counter(y_true)
    top_k_indices = [item[0] for item in class_counts.most_common(k)]
    top_k_names = [all_class_names[i] for i in top_k_indices]
    
    # Filter data
    top_k_filter = np.isin(y_true, top_k_indices)
    y_true_filtered = y_true[top_k_filter]
    y_pred_filtered = y_pred[top_k_filter]
    
    # Generate classification report
    report = classification_report(
        y_true_filtered, 
        y_pred_filtered, 
        labels=top_k_indices,
        target_names=top_k_names,
        output_dict=True,
        zero_division=0
    )
    
    # Convert to DataFrame and save
    report_df = pd.DataFrame(report).transpose()
    report_filename = os.path.join(OUTPUT_DIR, f'{model_name}_top_{k}_classification_report.csv')
    report_df.to_csv(report_filename)
    print(f"Saved classification report to {report_filename}")
    
    return report_df

# --- Main Execution ---

results_summary = []

# Process ResNet50
if resnet_model is not None:
    print("\n" + "="*70)
    print("PROCESSING RESNET50 MODEL")
    print("="*70)
    
    res_preds, true_labels = get_predictions_and_labels(resnet_model, test_dataset)
    cm_res, acc_res, per_class_acc_res = plot_top_k_confusion_matrix(
        res_preds, true_labels, class_names, k=TOP_K, model_name='ResNet50'
    )
    report_res = generate_detailed_report(
        res_preds, true_labels, class_names, k=TOP_K, model_name='ResNet50'
    )
    
    results_summary.append({
        'Model': 'ResNet50',
        'Top-K': TOP_K,
        'Accuracy': acc_res,
        'Mean Per-Class Accuracy': per_class_acc_res.mean()
    })

# Process EfficientNetV2B0
if effnet_model is not None:
    print("\n" + "="*70)
    print("PROCESSING EFFICIENTNETV2B0 MODEL")
    print("="*70)
    
    eff_preds, true_labels = get_predictions_and_labels(effnet_model, test_dataset)
    cm_eff, acc_eff, per_class_acc_eff = plot_top_k_confusion_matrix(
        eff_preds, true_labels, class_names, k=TOP_K, model_name='EfficientNetV2B0'
    )
    report_eff = generate_detailed_report(
        eff_preds, true_labels, class_names, k=TOP_K, model_name='EfficientNetV2B0'
    )
    
    results_summary.append({
        'Model': 'EfficientNetV2B0',
        'Top-K': TOP_K,
        'Accuracy': acc_eff,
        'Mean Per-Class Accuracy': per_class_acc_eff.mean()
    })

# Save summary
if results_summary:
    summary_df = pd.DataFrame(results_summary)
    summary_filename = os.path.join(OUTPUT_DIR, f'top_{TOP_K}_models_summary.csv')
    summary_df.to_csv(summary_filename, index=False)
    print(f"\n{'='*70}")
    print("SUMMARY")
    print(f"{'='*70}")
    print(summary_df.to_string(index=False))
    print(f"\nSaved summary to {summary_filename}")

print("\n" + "="*70)
print("ALL PROCESSING COMPLETE!")
print(f"All outputs saved to: {OUTPUT_DIR}")
print("="*70)