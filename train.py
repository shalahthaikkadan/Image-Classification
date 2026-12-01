
import os
import json
import numpy as np
import tensorflow as tf

from tensorflow.keras import layers, models
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input


# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

TRAIN_DIR = os.path.join(BASE_DIR, "dataa", "train")
VAL_DIR = os.path.join(BASE_DIR, "dataa", "val")

MODEL_PATH = os.path.join(BASE_DIR, "model.h5")
CLASS_PATH = os.path.join(BASE_DIR, "class_names.json")

IMAGE_SIZE = 224
BATCH_SIZE = 16

STAGE1_EPOCHS = 5
STAGE2_EPOCHS = 15

PATIENCE = 5

SEED = 42

# ==========================================
# 2. GPU CONFIGURATION
# ==========================================

gpus = tf.config.list_physical_devices("GPU")

print("TensorFlow version:", tf.__version__)
print("Available GPUs:", gpus)

if not gpus:
    raise RuntimeError("TensorFlow GPU not detected!")

for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)

print("Using GPU:", gpus[0].name)

# ==========================================
# 3. CHECK DATASET FOLDERS
# ==========================================

if not os.path.isdir(TRAIN_DIR) or not os.path.isdir(VAL_DIR):
    raise FileNotFoundError(
        "Check dataa/train and dataa/val folders"
    )

# ==========================================
# 4. LOAD DATASET
# ==========================================

train_raw = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=(256, 256),
    batch_size=None,
    label_mode="int",
    shuffle=True,
    seed=SEED
)

val_raw = tf.keras.utils.image_dataset_from_directory(
    VAL_DIR,
    image_size=(256, 256),
    batch_size=None,
    label_mode="int",
    shuffle=False
)

class_names = train_raw.class_names
num_classes = len(class_names)

if val_raw.class_names != class_names:
    raise ValueError("Training and validation classes do not match")

if num_classes < 2:
    raise ValueError("At least two classes are required")

print("\nClasses:", class_names)
print("Number of classes:", num_classes)

# ==========================================
# 5. CLASS DISTRIBUTION
# ==========================================

class_counts = np.zeros(num_classes, dtype=np.int64)

for _, label in train_raw:
    class_counts[int(label.numpy())] += 1

print("\nTraining class distribution:")

for idx, name in enumerate(class_names):
    print(name, ":", class_counts[idx])

if np.any(class_counts == 0):
    raise ValueError("A training class has no images")

# Class weight balancing
total_images = np.sum(class_counts)

class_weights = {
    i: float(total_images / (num_classes * class_counts[i]))
    for i in range(num_classes)
}

print("\nClass weights:", class_weights)

# ==========================================
# 6. IMAGE PREPROCESSING
# ==========================================

def prepare_train(image, label):

    image = tf.image.random_crop(
        image,
        size=[224, 224, 3]
    )

    return image, label


def prepare_val(image, label):

    image = tf.image.central_crop(
        image,
        central_fraction=224 / 256
    )

    image = tf.image.resize(image, [224, 224])

    return image, label


train_dataset = (
    train_raw
    .map(prepare_train, num_parallel_calls=tf.data.AUTOTUNE)
    .batch(BATCH_SIZE)
    .prefetch(tf.data.AUTOTUNE)
)

val_dataset = (
    val_raw
    .map(prepare_val, num_parallel_calls=tf.data.AUTOTUNE)
    .batch(BATCH_SIZE)
    .prefetch(tf.data.AUTOTUNE)
)

# ==========================================
# 7. DATA AUGMENTATION
# ==========================================

augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.05),
    layers.RandomContrast(0.15)
], name="data_augmentation")

# ==========================================
# 8. LOAD PRETRAINED RESNET50
# ==========================================

base_model = ResNet50(
    weights="imagenet",
    include_top=False,
    input_shape=(224, 224, 3)
)

# Freeze pretrained layers initially
base_model.trainable = False

# ==========================================
# 9. BUILD CLASSIFICATION MODEL
# ==========================================

inputs = layers.Input(shape=(224, 224, 3))

x = augmentation(inputs)

x = layers.Lambda(
    preprocess_input,
    name="resnet_preprocessing"
)(x)

x = base_model(x, training=False)

x = layers.GlobalAveragePooling2D()(x)

x = layers.Dropout(0.3)(x)

outputs = layers.Dense(
    num_classes,
    activation="softmax"
)(x)

model = models.Model(inputs, outputs)

# ==========================================
# 10. BEST MODEL TRACKING
# ==========================================

best_accuracy = 0.0
best_loss = float("inf")


class BestModelCallback(tf.keras.callbacks.Callback):

    def __init__(self, patience=5):
        super().__init__()
        self.patience = patience
        self.wait = 0

    def on_epoch_end(self, epoch, logs=None):

        global best_accuracy, best_loss

        logs = logs or {}

        val_accuracy = logs.get("val_accuracy", 0)
        val_loss = logs.get("val_loss", float("inf"))

        improved = (
            val_accuracy > best_accuracy
            or (
                val_accuracy == best_accuracy
                and val_loss < best_loss
            )
        )

        if improved:

            best_accuracy = val_accuracy
            best_loss = val_loss

            self.model.save(MODEL_PATH)

            with open(CLASS_PATH, "w") as f:
                json.dump(class_names, f)

            print("\nBest model saved!")

            self.wait = 0

        else:

            self.wait += 1

        if self.wait >= self.patience:
            print("\nEarly stopping activated.")
            self.model.stop_training = True


# ==========================================
# 11. STAGE 1: TRAIN CLASSIFIER
# ==========================================

print("\n========== STAGE 1 ==========")
print("Training classification layer...")

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

stage1_callbacks = [
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=2,
        min_lr=1e-7,
        verbose=1
    ),
    BestModelCallback(PATIENCE)
]

history1 = model.fit(
    train_dataset,
    validation_data=val_dataset,
    epochs=STAGE1_EPOCHS,
    class_weight=class_weights,
    callbacks=stage1_callbacks
)

# ==========================================
# 12. STAGE 2: FINE-TUNE RESNET50
# ==========================================

print("\n========== STAGE 2 ==========")
print("Fine-tuning deeper ResNet50 layers...")

base_model.trainable = True

# Freeze all layers except the final convolution block.
for layer in base_model.layers:

    if layer.name.startswith("conv5_"):
        layer.trainable = True
    else:
        layer.trainable = False

    # Keep BatchNormalization frozen for stability.
    if isinstance(layer, layers.BatchNormalization):
        layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.0001
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

stage2_callbacks = [
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=2,
        min_lr=1e-7,
        verbose=1
    ),
    BestModelCallback(PATIENCE)
]

history2 = model.fit(
    train_dataset,
    validation_data=val_dataset,
    epochs=STAGE2_EPOCHS,
    class_weight=class_weights,
    callbacks=stage2_callbacks
)

# ==========================================
# 13. RESTORE BEST MODEL
# ==========================================

print("\n========== TRAINING COMPLETE ==========")

if os.path.exists(MODEL_PATH):

    best_model = tf.keras.models.load_model(MODEL_PATH)

    val_loss, val_accuracy = best_model.evaluate(
        val_dataset,
        verbose=1
    )

    print("\nBest validation accuracy:",
          f"{best_accuracy * 100:.2f}%")

    print("Best validation loss:",
          f"{best_loss:.4f}")

    print("Final restored model validation accuracy:",
          f"{val_accuracy * 100:.2f}%")

    print("Model saved at:", MODEL_PATH)
    print("Classes:", class_names)

else:
    print("No model was saved. Check your dataset and training output.")
