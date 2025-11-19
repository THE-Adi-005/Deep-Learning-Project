import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from sklearn.metrics import confusion_matrix
from collections import Counter
from tqdm import tqdm

# --- CONFIGURATION ---
MODEL_PATH = "New_dataset\outputs\effnetv2_final.h5"  # <--- Change this to your .h5 file path
TEST_DIR = r"C:\Users\Adithya R\DL Project\New_code\activity_split\test"
OUTPUT_DIR = r"C:\Users\Adithya R\DL Project\eval_outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)
IMG_SIZE = (224, 224)

# --- HELPER FUNCTIONS ---

def load_and_preprocess_image(path):
    """Loads, resizes, and preprocesses an image for a ResNet-like model."""
    img = tf.keras.utils.load_img(path, target_size=IMG_SIZE)
    arr = tf.keras.utils.img_to_array(img)
    arr = np.expand_dims(arr, 0)
    # Use the appropriate preprocessing function for your model
    return keras.applications.resnet50.preprocess_input(arr)

def build_path_label_lists(root_dir, class_names):
    """Scan test directory and return image paths and labels."""
    paths, labels = [], []
    class_to_idx = {c: i for i, c in enumerate(class_names)}
    
    if not os.path.isdir(root_dir):
        print(f"Test directory '{root_dir}' not found.")
        return paths, labels

    # List only the classes that are in our model's class names
    present_classes = sorted([d for d in os.listdir(root_dir) if d in class_names and os.path.isdir(os.path.join(root_dir, d))])
    
    for cls in present_classes:
        folder = os.path.join(root_dir, cls)
        for f in sorted(os.listdir(folder)):
            if f.lower().endswith(('.jpg', '.jpeg', '.png')):
                paths.append(os.path.join(folder, f))
                labels.append(class_to_idx[cls])
    return paths, labels

def plot_and_save_confusion_matrix(cm, labels, title, output_path):
    """Plots and saves a confusion matrix as a PNG file."""
    plt.figure(figsize=(10, 8))
    plt.imshow(cm, interpolation='nearest', cmap='viridis')
    plt.title(title)
    plt.colorbar()
    
    tick_marks = np.arange(len(labels))
    plt.xticks(tick_marks, labels, rotation=90)
    plt.yticks(tick_marks, labels)
    
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches='tight')
    plt.close()

def generate_top_k_matrices(model, test_paths, test_labels, class_names, k_values):
    """
    Generates and saves confusion matrices for the top K most common classes.
    
    Args:
        model: The loaded Keras model.
        test_paths: List of file paths for test images.
        test_labels: List of true integer labels.
        class_names: List of all class names.
        k_values: A list of integers for the top k values (e.g., [5, 10, 15]).
    """
    if not test_paths:
        print("No test data found. Cannot generate confusion matrices.")
        return

    # 1. Get predictions for all test images
    all_preds = []
    print("Making predictions on the test set...")
    for path in tqdm(test_paths):
        img_array = load_and_preprocess_image(path)
        pred_prob = model.predict(img_array, verbose=0)
        all_preds.append(np.argmax(pred_prob))

    # 2. Get the most common classes based on true labels
    true_labels = np.array(test_labels)
    class_counts = Counter(true_labels)
    sorted_classes = [cls for cls, _ in class_counts.most_common()]

    # 3. Generate confusion matrices for each K
    offset = 0
    for k in k_values:
        if offset >= len(sorted_classes):
            print(f"Skipping k={k} as there are not enough classes.")
            break
            
        top_k_indices = sorted_classes[offset:offset + k]
        top_k_names = [class_names[i] for i in top_k_indices]

        # Filter the true and predicted labels to include only the top K classes
        mask = np.isin(true_labels, top_k_indices)
        filtered_true = true_labels[mask]
        filtered_preds = np.array(all_preds)[mask]

        # Re-map the indices to be 0 to k-1 for the confusion matrix
        old_to_new_idx = {old_idx: new_idx for new_idx, old_idx in enumerate(top_k_indices)}
        mapped_true = np.array([old_to_new_idx[idx] for idx in filtered_true])
        mapped_preds = np.array([old_to_new_idx[idx] for idx in filtered_preds])

        cm = confusion_matrix(mapped_true, mapped_preds, labels=np.arange(k))
        
        # Save the plot
        title = f"Confusion Matrix for Top {k} Classes"
        output_path = os.path.join(OUTPUT_DIR, f"confusion_matrix_top_{k}_classes.png")
        plot_and_save_confusion_matrix(cm, top_k_names, title, output_path)
        print(f"Saved {title} to {output_path}")

        # Move to the next set of classes
        offset += k

# --- MAIN EXECUTION ---
if __name__ == "__main__":
    try:
        # Load the .h5 model
        model = keras.models.load_model(MODEL_PATH)
        print("Model loaded successfully.")
        
        # Determine class names from your training data, or hardcode them
        # This is a crucial step to correctly map labels to names
        train_counts = {cls: len(os.listdir(os.path.join(TEST_DIR, cls))) for cls in os.listdir(TEST_DIR) if os.path.isdir(os.path.join(TEST_DIR, cls))}
        class_names = sorted(train_counts.keys())
        
        # Load test data (assuming your test directory has a similar structure)
        test_paths, test_labels = build_path_label_lists(TEST_DIR, class_names)
        
        # Generate and save confusion matrices
        generate_top_k_matrices(model, test_paths, test_labels, class_names, k_values=[5, 10, 15])
        
    except Exception as e:
        print(f"An error occurred: {e}")