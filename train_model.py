import os
import json
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# =========================
# EDIT THESE SETTINGS
# =========================
DATASET_DIR = r"C:\Users\USER\Documents\FYP\dataset1"          # folder that contains train/val OR one folder of classes
IMG_SIZE = (160, 160)
BATCH_SIZE = 8
EPOCHS_STAGE1 = 3               # train classifier head
EPOCHS_STAGE2 = 0              # fine-tune upper layers
LR_STAGE1 = 1e-3
LR_STAGE2 = 1e-4
MODEL_OUT = "plant_disease_efficientnetb0.keras"
LABELS_OUT = "class_names.json"

# If you only have ONE folder like dataset/ClassA, dataset/ClassB ...
# This script will auto-split it.
AUTO_SPLIT_IF_NO_TRAIN_VAL = True
VAL_SPLIT = 0.2                 # 20% validation split if using auto-split
SEED = 123

# =========================
# DETECT DATA FOLDERS
# =========================
train_dir = os.path.join(DATASET_DIR, "train")
val_dir = os.path.join(DATASET_DIR, "val")

has_train_val = os.path.isdir(train_dir) and os.path.isdir(val_dir)

print("TensorFlow:", tf.__version__)
print("Dataset dir:", os.path.abspath(DATASET_DIR))
print("Found train/val folders:", has_train_val)

# =========================
# LOAD DATA
# =========================
if has_train_val:
    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int",
        shuffle=True,
        seed=SEED,
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        val_dir,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int",
        shuffle=False,
        seed=SEED,
    )
else:
    if not AUTO_SPLIT_IF_NO_TRAIN_VAL:
        raise FileNotFoundError(
            "Could not find dataset/train and dataset/val. "
            "Either create those folders OR enable AUTO_SPLIT_IF_NO_TRAIN_VAL."
        )

    # Auto split from a single dataset directory that has class folders
    train_ds = tf.keras.utils.image_dataset_from_directory(
        DATASET_DIR,
        validation_split=VAL_SPLIT,
        subset="training",
        seed=SEED,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int",
        shuffle=True,
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        DATASET_DIR,
        validation_split=VAL_SPLIT,
        subset="validation",
        seed=SEED,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int",
        shuffle=False,
    )

class_names = train_ds.class_names
num_classes = len(class_names)
print("Classes:", class_names)
print("Num classes:", num_classes)

# Performance
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.prefetch(tf.data.AUTOTUNE)
val_ds   = val_ds.prefetch(tf.data.AUTOTUNE)


# =========================
# DATA AUGMENTATION
# =========================
data_augmentation = keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1),
    layers.RandomContrast(0.1),
], name="augmentation")

# =========================
# BUILD MODEL
# =========================
base_model = tf.keras.applications.EfficientNetB0(
    include_top=False,
    weights="imagenet",
    input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
)

base_model.trainable = False  # Stage 1 freeze

inputs = keras.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3))
x = data_augmentation(inputs)
x = tf.keras.applications.efficientnet.preprocess_input(x)
x = base_model(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(num_classes, activation="softmax")(x)

model = keras.Model(inputs, outputs)
model.summary()

print("Starting Stage 1 fit...", flush=True)

# =========================
# TRAIN STAGE 1
# =========================
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=LR_STAGE1),
    loss=keras.losses.SparseCategoricalCrossentropy(),
    metrics=["accuracy"],
)

callbacks = [
    keras.callbacks.EarlyStopping(patience=4, restore_best_weights=True),
    keras.callbacks.ReduceLROnPlateau(patience=2, factor=0.5),
]

print(">>> Stage 1 START", flush=True)
history1 = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS_STAGE1,
    verbose=1
)
print(">>> Stage 1 END", flush=True)


print("Stage 1 finished.", flush=True)

# =========================
# TRAIN STAGE 2 (FINE-TUNE)
# =========================
print("\n=== Stage 2: Fine-tuning top layers ===")
base_model.trainable = True

# Freeze lower layers for stability
fine_tune_at = 200  # EfficientNetB0 has ~237 layers
for layer in base_model.layers[:fine_tune_at]:
    layer.trainable = False

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=LR_STAGE2),
    loss=keras.losses.SparseCategoricalCrossentropy(),
    metrics=["accuracy"],
)

model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS_STAGE2,
    callbacks=callbacks,
)

# =========================
# SAVE MODEL + LABELS
# =========================
model.save(MODEL_OUT)
with open(LABELS_OUT, "w") as f:
    json.dump(class_names, f)

print("\n✅ Saved model:", MODEL_OUT)
print("✅ Saved labels:", LABELS_OUT)
