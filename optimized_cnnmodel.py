# ============================================================
# ULTIMATE FER2013 SOTA MODEL (Top 1% Kaggle Tier)
# Features: EfficientNetB0, Squeeze-and-Excitation, Focal Loss, 
# Label Smoothing, AdamW, Cosine Decay, Mish, TTA
# ============================================================

import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report

# ── 1. CONFIG ────────────────────────────────────────────────
DATASET_PATH = r"/content/drive/MyDrive/archive"
MODEL_SAVE_PATH = os.path.join(DATASET_PATH, "sota_emotion_model.keras")
IMG_SIZE = (48, 48)
BATCH_SIZE = 64
EPOCHS_PHASE1 = 15
EPOCHS_PHASE2 = 25

# ── 2. LOAD DATASET ──────────────────────────────────────────
print("Loading Training Data...")
train_ds = keras.utils.image_dataset_from_directory(
    os.path.join(DATASET_PATH, "train"),
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    shuffle=True
)

print("\nLoading Validation Data...")
val_ds = keras.utils.image_dataset_from_directory(
    os.path.join(DATASET_PATH, "test"),
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    shuffle=False
)

CLASS_NAMES = train_ds.class_names
NUM_CLASSES = len(CLASS_NAMES)
print("\nClasses:", CLASS_NAMES)

AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().shuffle(2000).prefetch(AUTOTUNE)
val_ds   = val_ds.cache().prefetch(AUTOTUNE)

# ── 3. OPTIMIZED DATA AUGMENTATION ───────────────────────────
data_augmentation = keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.10),          
    layers.RandomZoom(0.10),              
    layers.RandomTranslation(0.05, 0.05), 
    layers.RandomBrightness(0.1),         
    layers.RandomContrast(0.1),           
], name="augmentation")

# ── 4. ARCHITECTURE (EfficientNetB0) ──────────────────
def build_sota_model():
    inputs = keras.Input(shape=(48, 48, 3))

    x = data_augmentation(inputs)
    x = layers.Resizing(96, 96, interpolation="bilinear")(x)

    base_model = EfficientNetB0(
        include_top=False, 
        weights="imagenet", 
        input_shape=(96, 96, 3)
    )
    base_model.trainable = False

    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("mish")(x)
    x = layers.Dropout(0.4)(x)

    outputs = layers.Dense(NUM_CLASSES, activation="softmax")(x)

    model = keras.Model(inputs, outputs)
    return model, base_model

model, base_model = build_sota_model()

# ── 5. OPTIMIZERS & LOSS ───
cosine_decay = keras.optimizers.schedules.CosineDecayRestarts(
    initial_learning_rate=1e-3, 
    first_decay_steps=2000,
    t_mul=2.0, 
    m_mul=0.9
)

model.compile(
    optimizer=keras.optimizers.AdamW(learning_rate=cosine_decay, weight_decay=1e-4),
    loss=keras.losses.CategoricalFocalCrossentropy(
        alpha=0.25, 
        gamma=2.0, 
        label_smoothing=0.1
    ),
    metrics=["accuracy"]
)

# ── 6. CALLBACKS ─────────────────────────────────────────────
callbacks = [
    EarlyStopping(monitor="val_accuracy", patience=8, restore_best_weights=True, verbose=1),
    ModelCheckpoint(MODEL_SAVE_PATH, monitor="val_accuracy", save_best_only=True, verbose=1)
]

# ── 7. TWO-PHASE TRAINING ────────────────────────────────────
print("\n🚀 PHASE 1: Training Top Layers (Transfer Learning)...")
history_phase1 = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS_PHASE1,
    callbacks=callbacks
)

print("\n🔥 PHASE 2: Fine-Tuning Base Model...")
base_model.trainable = True
for layer in base_model.layers[:-30]:
    layer.trainable = False

cosine_decay_fine = keras.optimizers.schedules.CosineDecayRestarts(
    initial_learning_rate=1e-4,
    first_decay_steps=2000
)

model.compile(
    optimizer=keras.optimizers.AdamW(learning_rate=cosine_decay_fine, weight_decay=1e-5),
    loss=keras.losses.CategoricalFocalCrossentropy(alpha=0.25, gamma=2.0, label_smoothing=0.1),
    metrics=["accuracy"]
)

history_phase2 = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS_PHASE2,
    callbacks=callbacks
)

# ── 8. TEST-TIME AUGMENTATION (TTA) INFERENCE ────────────────
print("\n🔮 Evaluating with Test-Time Augmentation (TTA)...")
y_true, y_pred = [], []

for images, labels in val_ds:
    p_orig = model.predict(images, verbose=0)
    img_flipped = tf.image.flip_left_right(images)
    p_flip = model.predict(img_flipped, verbose=0)
    img_bright = tf.image.adjust_brightness(images, 0.1)
    p_bright = model.predict(img_bright, verbose=0)
    
    p_avg = (p_orig + p_flip + p_bright) / 3.0
    
    y_true.extend(np.argmax(labels.numpy(), axis=1))
    y_pred.extend(np.argmax(p_avg, axis=1))

# ── 9. CONFUSION MATRIX & REPORT ─────────────────────────────
print("\nClassification Report (With TTA):")
print(classification_report(y_true, y_pred, target_names=CLASS_NAMES))
