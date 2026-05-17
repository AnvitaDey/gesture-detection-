import numpy as np
import cv2
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, f1_score
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import tensorflow as tf
from tensorflow.keras import layers, models

# =============================================================================
# Configuration
# =============================================================================

DATA_DIR = r'/home/anvita/Desktop/face_ml/_data'
IMG_SIZE = (64, 64)

# Map both left and right gestures to the same class name
CLASS_MAP = {
    "peace_right": "peace",
    "peace_left": "peace",
    "stop_right": "stop",
    "stop_left": "stop",
    "thumbs_up_right": "thumbs_up",
    "thumbs_up_left": "thumbs_up",
    "fist_right": "fist",
    "fist_left": "fist",
}

# =============================================================================
# Data Loading and Preprocessing
# =============================================================================

def load_and_preprocess_data(data_dir, img_size=(64, 64)):
    """Load, grayscale, resize, and normalize gesture images"""
    images = []
    labels = []
    class_names = []

    print("📂 Loading dataset...")

    # Iterate through folders and use CLASS_MAP to consolidate
    for class_name in CLASS_MAP.keys():
        class_path = os.path.join(data_dir, class_name)
        if not os.path.isdir(class_path):
            print(f"⚠️ Skipping missing class folder: {class_name}")
            continue

        # Get the consolidated class name from CLASS_MAP
        consolidated_class = CLASS_MAP[class_name]
        if consolidated_class not in class_names:
            class_names.append(consolidated_class)

        print(f"➡️ Loading class: {class_name}")

        image_files = [f for f in os.listdir(class_path) if f.endswith('.jpg')]

        for img_file in tqdm(image_files, desc=f"Loading {class_name}"):
            img_path = os.path.join(class_path, img_file)
            img = cv2.imread(img_path)
            if img is None:
                continue

            img = cv2.resize(img, img_size)
            img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            img_eq = cv2.equalizeHist(img_gray)
            img_norm = img_eq / 255.0

            images.append(img_norm)
            labels.append(consolidated_class)

    print(f"\n✅ Loaded {len(images)} images across {len(class_names)} classes")
    print(f"Classes: {class_names}")
    return np.array(images), np.array(labels), class_names


def augment_data(images, labels):
    """Data augmentation: flips + small rotations"""
    augmented_images = []
    augmented_labels = []

    print("🔁 Augmenting data...")

    for img, label in tqdm(zip(images, labels), total=len(images)):
        augmented_images.append(img)
        augmented_labels.append(label)

        # Horizontal flip
        augmented_images.append(np.fliplr(img))
        augmented_labels.append(label)

        # Rotate +10 and -10 degrees
        h, w = img.shape
        for angle in [10, -10]:
            M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
            rotated = cv2.warpAffine(img, M, (w, h))
            augmented_images.append(rotated)
            augmented_labels.append(label)

    return np.array(augmented_images), np.array(augmented_labels)


# =============================================================================
# CNN Model Definition
# =============================================================================

def build_cnn(input_shape, num_classes):
    """Define CNN architecture"""
    model = models.Sequential([
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
        layers.MaxPooling2D((2, 2)),

        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),

        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),

        layers.Flatten(),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax')
    ])

    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    return model


# =============================================================================
# Visualization
# =============================================================================

def plot_training_history(history):
    """Plot training and validation loss/accuracy"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(history.history['loss'], label='Train Loss')
    axes[0].plot(history.history['val_loss'], label='Val Loss')
    axes[0].set_title('Training & Validation Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].legend()
    axes[0].grid(True)

    axes[1].plot(history.history['accuracy'], label='Train Acc')
    axes[1].plot(history.history['val_accuracy'], label='Val Acc')
    axes[1].set_title('Training & Validation Accuracy')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].legend()
    axes[1].grid(True)

    plt.tight_layout()
    plt.savefig('training_history.png', dpi=300)
    plt.show()


def plot_confusion_matrix(y_true, y_pred, class_names):
    """Plot confusion matrix"""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig('confusion_matrix.png', dpi=300)
    plt.show()


# =============================================================================
# Main Training Pipeline
# =============================================================================

def main():
    # Load and preprocess data
    images, labels, class_names = load_and_preprocess_data(DATA_DIR, IMG_SIZE)

    # Augment the data
    images_aug, labels_aug = augment_data(images, labels)

    # Encode labels
    le = LabelEncoder()
    labels_encoded = le.fit_transform(labels_aug)

    # Reshape for CNN (H, W, 1)
    X = images_aug[..., np.newaxis]
    y = labels_encoded

    print(f"\n🧩 Data shape: {X.shape}, Labels: {y.shape}, Classes: {len(class_names)}")

    # Split data into train, validation, and test sets
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
    )

    print(f"\n📊 Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")

    # Build CNN model
    model = build_cnn(input_shape=(64, 64, 1), num_classes=len(class_names))
    model.summary()

    # Train the model
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=5,
        batch_size=64,
        verbose=1
    )

    # Evaluate the model on the test set
    print("\n🧪 Evaluating on Test Set...")
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"✅ Test Accuracy: {test_acc:.4f}")

    # Make predictions
    y_pred = np.argmax(model.predict(X_test), axis=1)

    # Classification report
    print("\n📋 Classification Report:")
    print(classification_report(y_test, y_pred, target_names=class_names))

    # F1 Score (Macro and Weighted)
    f1_macro = f1_score(y_test, y_pred, average='macro')
    f1_weighted = f1_score(y_test, y_pred, average='weighted')
    print(f"🎯 F1 Macro: {f1_macro:.4f}, Weighted: {f1_weighted:.4f}")


    # Visualizations
    plot_training_history(history)
    plot_confusion_matrix(y_test, y_pred, class_names)

    # Save model
    model.save('gesture_cnn_model_8class.h5')
    print("\n💾 Model saved to 'gesture_cnn_model_8class.h5'")

    return model, history, class_names


# =============================================================================
# Run
# =============================================================================

if __name__ == "__main__":
    model, history, class_names = main()
