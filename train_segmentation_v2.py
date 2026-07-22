import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, UpSampling2D, concatenate, Dropout
from tensorflow.keras.optimizers import Adam

dataset_path = "Dataset_BUSI_with_GT"
img_size = 128

images = []
masks = []

# Load images and masks
for folder in ["benign", "malignant"]:
    path = os.path.join(dataset_path, folder)

    for file in os.listdir(path):
        if "_mask" not in file and file.endswith(".png"):
            img_path = os.path.join(path, file)
            mask_path = os.path.join(path, file.replace(".png", "_mask.png"))

            if os.path.exists(mask_path):
                img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

                if img is None or mask is None:
                    continue

                img = cv2.resize(img, (img_size, img_size))
                mask = cv2.resize(mask, (img_size, img_size))

                img = img / 255.0
                mask = mask / 255.0

                images.append(img)
                masks.append(mask)

images = np.array(images).reshape(-1, img_size, img_size, 1)
masks = np.array(masks).reshape(-1, img_size, img_size, 1)

print("Images loaded:", len(images))

# Train/validation split
X_train, X_val, y_train, y_val = train_test_split(
    images, masks, test_size=0.2, random_state=42
)

# Improved U-Net
def build_unet():
    inputs = Input((img_size, img_size, 1))

    c1 = Conv2D(32, 3, activation="relu", padding="same")(inputs)
    c1 = Conv2D(32, 3, activation="relu", padding="same")(c1)
    p1 = MaxPooling2D()(c1)

    c2 = Conv2D(64, 3, activation="relu", padding="same")(p1)
    c2 = Conv2D(64, 3, activation="relu", padding="same")(c2)
    p2 = MaxPooling2D()(c2)

    c3 = Conv2D(128, 3, activation="relu", padding="same")(p2)
    c3 = Conv2D(128, 3, activation="relu", padding="same")(c3)

    u1 = UpSampling2D()(c3)
    u1 = concatenate([u1, c2])
    c4 = Conv2D(64, 3, activation="relu", padding="same")(u1)

    u2 = UpSampling2D()(c4)
    u2 = concatenate([u2, c1])
    c5 = Conv2D(32, 3, activation="relu", padding="same")(u2)

    outputs = Conv2D(1, 1, activation="sigmoid")(c5)

    model = Model(inputs, outputs)
    return model

model = build_unet()
model.compile(optimizer=Adam(1e-4), loss="binary_crossentropy", metrics=["accuracy"])

model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=25,
    batch_size=8
)

model.save("segmentation_model_v2.h5")
print("Improved segmentation model saved.")
