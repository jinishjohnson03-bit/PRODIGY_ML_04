import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D
from tensorflow.keras.layers import Flatten, Dense, Dropout
from tensorflow.keras.optimizers import Adam

# Dataset path
DATASET_PATH = "leapGestRecog"

# Image size
IMG_SIZE = 64

X = []
y = []

print("Loading dataset...")

# Store unique labels
label_names = []
label_map = {}

for subject in os.listdir(DATASET_PATH):

    subject_path = os.path.join(DATASET_PATH, subject)

    if not os.path.isdir(subject_path):
        continue

    for gesture in os.listdir(subject_path):

        gesture_path = os.path.join(subject_path, gesture)

        if not os.path.isdir(gesture_path):
            continue

        # Create label mapping automatically
        if gesture not in label_map:
            label_map[gesture] = len(label_map)
            label_names.append(gesture)

        label = label_map[gesture]

        for img_name in os.listdir(gesture_path):

            img_path = os.path.join(gesture_path, img_name)

            img = cv2.imread(img_path)

            if img is None:
                continue

            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            img = img.astype("float32") / 255.0

            X.append(img)
            y.append(label)

print("Dataset Loaded Successfully!")

X = np.array(X)
y = np.array(y)

print("Total Images:", len(X))
print("Classes Found:", len(label_names))
print("Labels:", label_names)

# Number of classes
NUM_CLASSES = len(label_names)

# One-hot encoding
y = to_categorical(y, NUM_CLASSES)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# CNN Model
model = Sequential()

model.add(
    Conv2D(
        32,
        (3, 3),
        activation='relu',
        input_shape=(IMG_SIZE, IMG_SIZE, 3)
    )
)
model.add(MaxPooling2D((2, 2)))

model.add(Conv2D(64, (3, 3), activation='relu'))
model.add(MaxPooling2D((2, 2)))

model.add(Conv2D(128, (3, 3), activation='relu'))
model.add(MaxPooling2D((2, 2)))

model.add(Flatten())

model.add(Dense(256, activation='relu'))
model.add(Dropout(0.5))

model.add(Dense(NUM_CLASSES, activation='softmax'))

model.compile(
    optimizer=Adam(),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print("\nTraining Started...\n")

history = model.fit(
    X_train,
    y_train,
    epochs=10,
    batch_size=32,
    validation_data=(X_test, y_test)
)

# Save model
model.save("gesture_model.h5")

# Save labels
with open("labels.txt", "w") as f:
    for label in label_names:
        f.write(label + "\n")

print("\nModel Saved: gesture_model.h5")
print("Labels Saved: labels.txt")

# Evaluate
loss, accuracy = model.evaluate(X_test, y_test)

print(f"\nTest Accuracy: {accuracy * 100:.2f}%")