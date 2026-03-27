import cv2
import numpy as np
from tensorflow.keras.models import load_model
import os

# --------------------------------------------------
# Load trained model and label mapping
# --------------------------------------------------
model = load_model("models/az_alphabet_model.h5")
label_map = {i: chr(65+i) for i in range(26)}  # 0–25 → A–Z

# --------------------------------------------------
# Helper: prepare one letter for CNN
# --------------------------------------------------
def prepare_letter(roi):
    """
    Pads, centers, and resizes extracted letters
    to exactly 28×28 for CNN input.
    """
    h, w = roi.shape
    size = max(h, w)

    # Center the letter inside a square
    square = np.zeros((size, size), dtype=np.uint8)
    y_offset = (size - h) // 2
    x_offset = (size - w) // 2
    square[y_offset:y_offset + h, x_offset:x_offset + w] = roi

    # Resize smoothly
    resized = cv2.resize(square, (28, 28), interpolation=cv2.INTER_AREA)

    # Normalize and reshape
    resized = resized.astype("float32") / 255.0
    resized = resized.reshape(1, 28, 28, 1)

    return resized


# --------------------------------------------------
# Main function: predict all letters in a sentence image
# --------------------------------------------------
def predict_sentence(img_path):
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {img_path}")

    # =====================================================
    # PREPROCESSING (Tuned for your handwriting and lighting)
    # =====================================================

    # Slight blur to remove paper texture
    blur = cv2.GaussianBlur(img, (3, 3), 0)

    # Adaptive threshold for consistent brightness
    thresh = cv2.adaptiveThreshold(
        blur, 255,
        cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY_INV,
        15, 7  # tuned for your photo lighting and ink
    )

    # Clean tiny dots or holes
    kernel = np.ones((2, 2), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)

    # Find contours
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Filter out too small or too large contours (noise vs big blobs)
    filtered_contours = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        area = w * h
        if 150 < area < 5000:  # matches your letter size (~80–100 px tall)
            filtered_contours.append(c)

    # Sort contours left→right (since it's a single horizontal line)
    bounding_boxes = sorted(
        [cv2.boundingRect(c) for c in filtered_contours],
        key=lambda b: b[0]
    )

    # Prepare visualization
    img_color = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    sentence = ""

    # =====================================================
    # PREDICTION LOOP
    # =====================================================
    for (x, y, w, h) in bounding_boxes:
        roi = thresh[y:y+h, x:x+w]

        # Prepare the letter for CNN
        roi_ready = prepare_letter(roi)

        # Predict the letter
        pred = model.predict(roi_ready)
        letter_idx = np.argmax(pred)
        confidence = np.max(pred)
        letter = label_map[letter_idx]

        # Append predicted letter
        sentence += letter

        # Draw bounding box and prediction on debug image
        cv2.rectangle(img_color, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(img_color, f"{letter}", (x, y-5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

    # Save debug visualization
    os.makedirs("results", exist_ok=True)
    cv2.imwrite("results/segmented_debug.jpg", img_color)

    return sentence


# --------------------------------------------------
# Main execution
# --------------------------------------------------
if __name__ == "__main__":
    test_img = "11.jpg"  # your current image
    result = predict_sentence(test_img)
    print(f"[RESULT] Predicted sentence: {result}")
    print("[INFO] Debug image saved at results/segmented_debug.jpg")
