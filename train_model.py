import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, BatchNormalization
from tensorflow.keras.layers import GlobalAveragePooling2D
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping

# ===================== SETTINGS =====================
DATASET_PATH = "Dataset_BUSI_with_GT"
IMG_SIZE = 224
EPOCHS = 40
BATCH_SIZE = 16

images = []
labels = []
classes = ["benign", "malignant", "normal"]

# ===================== LOAD DATA =====================
for idx, cls in enumerate(classes):
    folder = os.path.join(DATASET_PATH, cls)
    for file in os.listdir(folder):
        if "mask" not in file:
            img_path = os.path.join(folder, file)
            img = cv2.imread(img_path, 0)

            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            img = img.astype("float32") / 255.0

            images.append(img)
            labels.append(idx)

images = np.array(images).reshape(-1, IMG_SIZE, IMG_SIZE, 1)
labels = to_categorical(labels, 3)

X_train, X_test, y_train, y_test = train_test_split(
    images, labels, test_size=0.2, stratify=labels
)

# ===================== DATA AUGMENTATION =====================
datagen = ImageDataGenerator(
    rotation_range=20,
    zoom_range=0.2,
    width_shift_range=0.1,
    height_shift_range=0.1,
    brightness_range=[0.8, 1.2],
    horizontal_flip=True
)

datagen.fit(X_train)

# ===================== IMPROVED MODEL =====================
model = Sequential()

model.add(Conv2D(32, (3,3), activation='relu', padding="same", input_shape=(224,224,1)))
model.add(BatchNormalization())
model.add(MaxPooling2D())

model.add(Conv2D(64, (3,3), activation='relu', padding="same"))
model.add(BatchNormalization())
model.add(MaxPooling2D())

model.add(Conv2D(128, (3,3), activation='relu', padding="same"))
model.add(BatchNormalization())
model.add(MaxPooling2D())

model.add(Conv2D(256, (3,3), activation='relu', padding="same"))
model.add(BatchNormalization())
model.add(MaxPooling2D())

# 🔥 Replace Flatten with GAP (Very Important)
model.add(GlobalAveragePooling2D())

model.add(Dense(256, activation='relu'))
model.add(Dropout(0.5))

model.add(Dense(3, activation='softmax'))

model.compile(
    optimizer=Adam(learning_rate=1e-4),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# ===================== CALLBACKS =====================
reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.3,
    patience=5,
    verbose=1
)

early_stop = EarlyStopping(
    monitor='val_loss',
    patience=10,
    restore_best_weights=True
)

# ===================== TRAIN =====================
model.fit(
    datagen.flow(X_train, y_train, batch_size=BATCH_SIZE),
    validation_data=(X_test, y_test),
    epochs=EPOCHS,
    callbacks=[reduce_lr, early_stop]
)

model.save("model.h5")

print("✅ Model training complete and saved as model.h5")