import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import Callback

# === CONFIGURATION ===
DATASET_PATH = "data"  # Folder containing 'with_mask' and 'without_mask' subfolders
CATEGORIES = ["with_mask", "without_mask"]
IMG_SIZE = 96  # Reduce for speed
EPOCHS = 5     # Can increase later
BATCH_SIZE = 32
MODEL_PATH = "model/mask_detector.model"

# === STEP 1: LOAD & PREPROCESS IMAGES ===
print("🔄 Loading and preprocessing images...")
data = []
labels = []

for category in CATEGORIES:
    path = os.path.join(DATASET_PATH, category)
    label = 0 if category == "with_mask" else 1

    for img_name in os.listdir(path):
        try:
            img_path = os.path.join(path, img_name)
            img = cv2.imread(img_path)
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            img = img / 255.0  # Normalize
            data.append(img)
            labels.append(label)
        except Exception as e:
            print(f"⚠️ Could not read image {img_name}: {e}")

data = np.array(data)
labels = np.array(labels)

# === STEP 2: SPLIT DATA ===
x_train, x_test, y_train, y_test = train_test_split(
    data, labels, test_size=0.2, random_state=42
)

# === STEP 3: DATA AUGMENTATION ===
train_aug = ImageDataGenerator(
    rotation_range=15,
    zoom_range=0.2,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True
)
val_aug = ImageDataGenerator()

train_gen = train_aug.flow(x_train, y_train, batch_size=BATCH_SIZE)
val_gen = val_aug.flow(x_test, y_test, batch_size=BATCH_SIZE)

# === STEP 4: BUILD MODEL ===
print("🏗️ Building the lightweight CNN model...")
model = Sequential([
    Conv2D(16, (3, 3), activation='relu', input_shape=(IMG_SIZE, IMG_SIZE, 3)),
    MaxPooling2D(2, 2),

    Conv2D(32, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),

    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),

    Flatten(),
    Dropout(0.5),
    Dense(64, activation='relu'),
    Dense(1, activation='sigmoid')  # Binary classification
])

model.compile(
    optimizer=Adam(learning_rate=0.0001),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# === STEP 5: TRAINING LOGGER CALLBACK ===
class TrainingLogger(Callback):
    def on_epoch_end(self, epoch, logs=None):
        print(f"\n📢 Epoch {epoch+1}/{EPOCHS} Summary:")
        print(f"   🔹 Train Accuracy  : {logs['accuracy']*100:.2f}%")
        print(f"   🔹 Train Loss      : {logs['loss']:.4f}")
        print(f"   🔹 Val Accuracy    : {logs['val_accuracy']*100:.2f}%")
        print(f"   🔹 Val Loss        : {logs['val_loss']:.4f}\n")

# === STEP 6: TRAIN THE MODEL (WITHOUT MULTIPROCESSING) ===
print("🚂 Training the model on CPU...")
history = model.fit(
    train_gen,
    steps_per_epoch=len(x_train) // BATCH_SIZE,
    validation_data=val_gen,
    validation_steps=len(x_test) // BATCH_SIZE,
    epochs=EPOCHS,
    use_multiprocessing=False,  # ❌ Disabled to avoid Windows crash
    workers=1,                  # ✅ Single-threaded
    callbacks=[TrainingLogger()],
    verbose=1
)

# === STEP 7: SAVE MODEL ===
os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
model.save(MODEL_PATH)
print(f"✅ Model saved to {MODEL_PATH}")
