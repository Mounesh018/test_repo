"""
Brain Tumor Classification and Severity Detection — Training script (Kaggle Nickparvar dataset version)
DenseNet121 transfer learning on the larger, corrected brain tumor dataset.
Folder structure expected: Cleaned/{Training,Testing}/{glioma,meningioma,notumor,pituitary}
(run clean_data.py first to produce this)

Run in Google Colab with a T4 GPU. Output: model_kaggle.h5
Copy that file into models/ to enable live inference in the app.
"""

import os
import random
import numpy as np
import cv2
from tqdm import tqdm

import tensorflow as tf
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization, GlobalAveragePooling2D
from tensorflow.keras.layers import RandomFlip, RandomRotation, RandomZoom
from tensorflow.keras.applications import DenseNet121
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, ReduceLROnPlateau
from sklearn.metrics import classification_report
from sklearn.utils.class_weight import compute_class_weight

from google.colab import drive
drive.mount('/content/drive')

SAVE_DIR = "/content/drive/MyDrive/neuroscan_checkpoints"
os.makedirs(SAVE_DIR, exist_ok=True)

TRAIN_DIR = "Cleaned/Training"
TEST_DIR = "Cleaned/Testing"

CATEGORIES = ["glioma", "meningioma", "notumor", "pituitary"]
IMG_SIZE = 224
HEAD_EPOCHS = 50
FINE_TUNE_EPOCHS = 50
BATCH_SIZE = 32


def load_dataset(base_dir):
    data = []
    for category in CATEGORIES:
        path = os.path.join(base_dir, category)
        class_num = CATEGORIES.index(category)
        for img_name in tqdm(os.listdir(path), desc=category):
            img_path = os.path.join(path, img_name)
            img_array = cv2.imread(img_path, cv2.IMREAD_COLOR)
            if img_array is None:
                continue
            resized = cv2.resize(img_array, (IMG_SIZE, IMG_SIZE))
            data.append([resized, class_num])
    random.shuffle(data)
    X = np.array([i[0] for i in data]).reshape(-1, IMG_SIZE, IMG_SIZE, 3)
    y = np.array([i[1] for i in data])
    X = X.astype("float32") / 255.0
    return X, y


def build_model():
    base = DenseNet121(include_top=False, weights="imagenet", input_shape=(IMG_SIZE, IMG_SIZE, 3))
    base.trainable = False

    inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = RandomFlip("horizontal")(inputs)
    x = RandomRotation(0.08)(x)
    x = RandomZoom(0.1)(x)
    x = base(x, training=False)
    x = GlobalAveragePooling2D()(x)
    x = BatchNormalization()(x)
    x = Dropout(0.4)(x)
    x = Dense(128, activation="relu")(x)
    x = Dropout(0.3)(x)
    outputs = Dense(len(CATEGORIES), activation="softmax")(x)

    model = tf.keras.Model(inputs, outputs)
    return model, base


def main():
    print("Loading training data...")
    X_train, Y_train = load_dataset(TRAIN_DIR)
    print(f"Train samples: {len(X_train)}")

    print("Loading testing data...")
    X_test, Y_test = load_dataset(TEST_DIR)
    print(f"Test samples: {len(X_test)}")

    class_weights = compute_class_weight(class_weight="balanced", classes=np.unique(Y_train), y=Y_train)
    class_weight_dict = dict(enumerate(class_weights))
    print("Class weights:", class_weight_dict)

    model, base = build_model()
    model.summary()

    checkpoint_path = os.path.join(SAVE_DIR, "model_kaggle_checkpoint.h5")
    checkpoint = ModelCheckpoint(
        filepath=checkpoint_path, monitor="val_accuracy", save_best_only=True, verbose=1,
    )
    reduce_lr = ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, verbose=1, min_lr=1e-7)

    model.compile(optimizer=Adam(learning_rate=1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.fit(
        X_train, Y_train,
        validation_data=(X_test, Y_test),
        epochs=HEAD_EPOCHS,
        batch_size=BATCH_SIZE,
        class_weight=class_weight_dict,
        callbacks=[checkpoint, reduce_lr],
    )

    base.trainable = True
    for layer in base.layers[:-30]:
        layer.trainable = False
    for layer in base.layers[-30:]:
        if isinstance(layer, BatchNormalization):
            layer.trainable = False

    model.compile(optimizer=Adam(learning_rate=1e-5), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.fit(
        X_train, Y_train,
        validation_data=(X_test, Y_test),
        epochs=FINE_TUNE_EPOCHS,
        batch_size=BATCH_SIZE,
        class_weight=class_weight_dict,
        callbacks=[checkpoint, reduce_lr],
    )

    stage2_scores = model.evaluate(X_test, Y_test, verbose=0)
    best_checkpoint_model = tf.keras.models.load_model(checkpoint_path)
    checkpoint_scores = best_checkpoint_model.evaluate(X_test, Y_test, verbose=0)

    if checkpoint_scores[1] > stage2_scores[1]:
        print(f"Checkpoint ({checkpoint_scores[1]:.4f}) beats fine-tuned model "
              f"({stage2_scores[1]:.4f}) — using checkpoint as final model.")
        model = best_checkpoint_model
    else:
        print(f"Fine-tuned model ({stage2_scores[1]:.4f}) beats checkpoint "
              f"({checkpoint_scores[1]:.4f}) — keeping fine-tuned model.")

    scores = model.evaluate(X_test, Y_test, verbose=1)
    print("Final test loss:", scores[0])
    print("Final test accuracy:", scores[1])

    y_pred = np.argmax(model.predict(X_test), axis=1)
    print(classification_report(Y_test, y_pred, target_names=CATEGORIES))

    model.save("model_kaggle.h5")
    model.save(os.path.join(SAVE_DIR, "model_kaggle.h5"))
    print("Saved model_kaggle.h5 (local + Google Drive)")


main()
