# ============================================================
# FER2013 — MAXIMUM ACCURACY WITH EFFICIENTNET TRANSFER LEARNING
# ============================================================

import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report

# ── 1. CONFIG ────────────────────────────────────────────────
DATASET_PATH = "."   # Using current directory where train/ and test/ exist
MODEL_SAVE_PATH = "best_emotion_model.keras" 
IMG_SIZE = (48, 48)  # Original size, we upscale internally
BATCH_SIZE = 64     
EPOCHS = 50          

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

# ── 3. COMPUTE CLASS WEIGHTS (Crucial for Imbalance) ─────────
print("\nComputing class weights...")
class_counts = np.zeros(NUM_CLASSES)
for _, labels in train_ds.unbatch():
    class_counts += labels.numpy()

total_samples = np.sum(class_counts)
class_weights = {i: total_samples / (NUM_CLASSES * count) for i, count in enumerate(class_counts)}
for i, weight in class_weights.items():
    print(f"  {CLASS_NAMES[i]}: Weight {weight:.2f}")

# ── 4. PERFORMANCE OPTIMIZATION ──────────────────────────────
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().shuffle(2000).prefetch(AUTOTUNE)
val_ds   = val_ds.cache().prefetch(AUTOTUNE)

# ── 5. ADVANCED DATA AUGMENTATION ────────────────────────────
data_augmentation = keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.15),
    layers.RandomZoom(0.15),
    layers.RandomTranslation(0.1, 0.1),
    layers.RandomContrast(0.2), 
], name="augmentation")

# ── 6. TRANSFER LEARNING MODEL (EfficientNetB0) ──────────────
def build_model():
    inputs = keras.Input(shape=(48, 48, 3))

    x = data_augmentation(inputs)
    x = layers.Resizing(96, 96)(x) 
    
    backbone = keras.applications.EfficientNetB0(
        include_top=False, 
        weights="imagenet", 
        input_tensor=x
    )
    
    backbone.trainable = True 

    x = backbone.output
    x = layers.GlobalAveragePooling2D()(x)
    
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.5)(x)  
    x = layers.Dense(256, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)

    outputs = layers.Dense(NUM_CLASSES, activation="softmax")(x)

    model = keras.Model(inputs, outputs)
    return model

model = build_model()

# ── 7. COMPILE (With Label Smoothing) ────────────────────────
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-4), 
    loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
    metrics=["accuracy"]
)

model.summary()

# ── 8. CALLBACKS ─────────────────────────────────────────────
callbacks = [
    EarlyStopping(
        monitor="val_accuracy", 
        patience=10,              
        restore_best_weights=True,
        verbose=1
    ),
    ReduceLROnPlateau(
        monitor="val_loss", 
        factor=0.5,               
        patience=3,               
        min_lr=1e-6, 
        verbose=1
    ),
    ModelCheckpoint(
        MODEL_SAVE_PATH,          
        monitor="val_accuracy",
        save_best_only=True,
        verbose=1
    )
]

# ── 9. TRAIN ─────────────────────────────────────────────────
print("\n🚀 Training Started...\n")

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks,
    class_weight=class_weights 
)

# ── 10. EVALUATE ──────────────────────────────────────────────
loss, acc = model.evaluate(val_ds, verbose=0)
print(f"\n✅ Final Validation Accuracy: {acc*100:.2f}%\n")

# ── 11. CONFUSION MATRIX & REPORT ─────────────────────────────
y_true, y_pred = [], []

for images, labels in val_ds:
    preds = model.predict(images, verbose=0)
    y_true.extend(np.argmax(labels.numpy(), axis=1))
    y_pred.extend(np.argmax(preds, axis=1))

print("Classification Report:")
print(classification_report(y_true, y_pred, target_names=CLASS_NAMES))

cm = confusion_matrix(y_true, y_pred, normalize='true') 

plt.figure(figsize=(9,7))
sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues",
            xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
plt.title("Normalized Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.tight_layout()
plt.savefig("confusion_matrix.png")

print(f"\n🎉 DONE! Best model saved at: {MODEL_SAVE_PATH}")
