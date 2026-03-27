

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
import matplotlib.pyplot as plt
import os


CSV_PATH = "data/raw/A_Z Handwritten Data.csv"

print("[INFO] Loading Kaggle A–Z dataset...")
data = pd.read_csv(CSV_PATH).astype("float32")

y = data.iloc[:, 0].values     # labels (0–25 → A–Z)
X = data.iloc[:, 1:].values    # pixel data

X = X.reshape(-1, 28, 28, 1) / 255.0
num_classes = 26
y = to_categorical(y, num_classes=num_classes)


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print("Training set:", X_train.shape, "Testing set:", X_test.shape)


model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(28,28,1)),
    MaxPooling2D((2,2)),

    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D((2,2)),

    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(num_classes, activation='softmax')
])

model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])

model.summary()


print("[INFO] Training model...")
history = model.fit(
    X_train, y_train,
    epochs=30,
    batch_size=128,
    validation_data=(X_test, y_test)
)


loss, acc = model.evaluate(X_test, y_test, verbose=0)
print(f"[RESULT] Test Accuracy: {acc*100:.2f}%")

os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

model.save("models/az_alphabet_model.h5")

plt.figure(figsize=(8,4))
plt.plot(history.history['accuracy'], label="train_acc")
plt.plot(history.history['val_accuracy'], label="val_acc")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()
plt.savefig("results/training_curves.png")

print("[INFO] Training complete. Model saved in /models/")
