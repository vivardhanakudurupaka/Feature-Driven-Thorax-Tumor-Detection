import os
import cv2
import numpy as np
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, UpSampling2D, concatenate
from tensorflow.keras.optimizers import Adam

# ===================== SETTINGS =====================
dataset_path = "Dataset_BUSI_with_GT"
img_size = 128

images = []
masks = []

# ===================== LOAD IMAGES =====================
for folder in ["benign", "malignant"]:
    path = os.path.join(dataset_path, folder)

    if not os.path.exists(path):
        print(f"Folder not found: {path}")
        continue

    print(f"Loading from: {path}")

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

# Convert to arrays
images = np.array(images).reshape(-1, img_size, img_size, 1)
masks = np.array(masks).reshape(-1, img_size, img_size, 1)

# Check if images loaded
if len(images) == 0:
    print("No images found. Check dataset path.")
    exit()
else:
    print("Images loaded:", len(images))

# ===================== SIMPLE U-NET =====================
def build_unet():
    inputs = Input((img_size, img_size, 1))

    c1 = Conv2D(16, 3, activation="relu", padding="same")(inputs)
    p1 = MaxPooling2D()(c1)

    c2 = Conv2D(32, 3, activation="relu", padding="same")(p1)
    p2 = MaxPooling2D()(c2)

    c3 = Conv2D(64, 3, activation="relu", padding="same")(p2)

    u1 = UpSampling2D()(c3)
    concat1 = concatenate([u1, c2])
    c4 = Conv2D(32, 3, activation="relu", padding="same")(concat1)

    u2 = UpSampling2D()(c4)
    concat2 = concatenate([u2, c1])
    c5 = Conv2D(16, 3, activation="relu", padding="same")(concat2)

    outputs = Conv2D(1, 1, activation="sigmoid")(c5)

    model = Model(inputs, outputs)
    return model

# ===================== TRAIN MODEL =====================
model = build_unet()
model.compile(optimizer=Adam(), loss="binary_crossentropy", metrics=["accuracy"])

model.fit(images, masks, epochs=10, batch_size=8)

# ===================== SAVE MODEL =====================
model.save("segmentation_model.h5")
print("Segmentation model saved as segmentation_model.h5")
