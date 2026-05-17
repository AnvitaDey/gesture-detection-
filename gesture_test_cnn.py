import cv2
import numpy as np
import time
import os
from collections import deque, Counter
from tensorflow.keras.models import load_model

# =============================================================================
# Real-time Gesture Recognition using CNN (8 Classes)
# =============================================================================

class CNNPredictor:
    """Load and use trained CNN model for predictions"""
    def __init__(self, model_path='gesture_cnn_model_8class.h5'):
        print("🧠 Loading trained CNN model...")
        self.model = load_model(model_path)
        print("✅ CNN model loaded successfully!")

        # Define class names in the correct order
        self.class_names = ["peace", "stop", "thumbs_up", "fist"]
        print(f"✅ Using class names: {self.class_names}")


    def preprocess_image(self, img, target_size=(64, 64)):
        """Resize, grayscale, equalize histogram, normalize, reshape"""
        img_resized = cv2.resize(img, target_size)
        img_gray = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)
        img_eq = cv2.equalizeHist(img_gray)
        img_norm = img_eq / 255.0
        return img_norm.reshape(1, target_size[0], target_size[1], 1)

    def predict_class(self, img):
        """Return predicted class name, confidence, and probabilities"""
        preds = self.model.predict(img, verbose=0)
        class_idx = np.argmax(preds, axis=1)[0]
        confidence = preds[0, class_idx]
        return self.class_names[class_idx], confidence, preds[0]


# =============================================================================
# UI Drawing (Dashboard style)
# =============================================================================

def draw_ui(frame, label, confidence, probs, class_names, fps, stability, roi_coords):
    height, width = frame.shape[:2]
    (x, y, w, h) = roi_coords

    # Define colors for each gesture class
    COLORS = {
        "peace": (255, 200, 0),
        "stop": (0, 70, 255),
        "thumbs_up": (50, 230, 50),
        "fist": (255, 0, 100)
    }

    color = COLORS.get(label, (255, 255, 255))
    bg_color = (25, 25, 25)
    accent = (0, 255, 255)

    # --- Title Bar ---
    cv2.rectangle(frame, (0, 0), (width, 45), bg_color, -1)
    cv2.putText(frame, "Gesture Recognition  |  CNN Model (8 Classes)",
                (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, accent, 2)

    # --- ROI Box ---
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 3)
    cv2.putText(frame, f"{label.upper()}",
                (x + 10, y - 15), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 3)

    # --- Bottom Info Bar ---
    cv2.rectangle(frame, (0, height - 45), (width, height), bg_color, -1)
    cv2.putText(frame, f"FPS: {fps:.1f}", (15, height - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    cv2.putText(frame, f"Stability: {stability:.0f}%", (150, height - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
    cv2.putText(frame, f"Confidence: {confidence * 100:.1f}%", (340, height - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    cv2.putText(frame, f"Q: Quit  |  S: Screenshot  |  R: Toggle ROI",
                (width - 430, height - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)

    # --- Side Info Panel ---
    panel_w, panel_h = 270, 220
    px, py = width - panel_w - 15, 60
    overlay = frame.copy()
    cv2.rectangle(overlay, (px, py), (px + panel_w, py + panel_h), bg_color, -1)
    cv2.addWeighted(overlay, 0.8, frame, 0.2, 0, frame)
    cv2.rectangle(frame, (px, py), (px + panel_w, py + panel_h), accent, 1)

    cv2.putText(frame, "Probabilities", (px + 10, py + 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
    for i, (cls, prob) in enumerate(zip(class_names, probs)):
        bar_len = int(200 * prob)
        cv2.rectangle(frame, (px + 10, py + 40 + i * 20),
                      (px + 10 + bar_len, py + 55 + i * 20),
                      COLORS.get(cls, (180, 180, 180)), -1)
        cv2.putText(frame, f"{cls}: {prob * 100:.1f}%",
                    (px + 10, py + 53 + i * 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

    return frame


# =============================================================================
# Main Function
# =============================================================================

def main():
    MODEL_PATH = 'gesture_cnn_model_8class.h5'
    IMG_SIZE = (64, 64)
    RECT_W, RECT_H = 192, 168
    X, Y = 100, 100
    X2, Y2 = X + RECT_W, Y + RECT_H

    if not os.path.exists(MODEL_PATH):
        print(f"❌ Model file '{MODEL_PATH}' not found. Train the CNN first.")
        return

    predictor = CNNPredictor(MODEL_PATH)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Could not open webcam.")
        return

    print("\n🎮 CNN Gesture Recognition Running...\nPress Q to quit, S to save, R to toggle ROI\n")

    prev_time = time.time()
    fps = 0
    screenshot_count = 0
    history = deque(maxlen=10)
    show_roi = True

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)

        # FPS Calculation
        now = time.time()
        fps = 1 / (now - prev_time) if (now - prev_time) > 0 else 0
        prev_time = now

        roi = frame[Y:Y2, X:X2]
        processed = predictor.preprocess_image(roi, IMG_SIZE)
        label, confidence, probs = predictor.predict_class(processed)
        history.append(label)

        # Compute stability
        stability = (Counter(history).most_common(1)[0][1] / len(history)) * 100

        frame = draw_ui(frame, label, confidence, probs,
                        predictor.class_names, fps, stability, (X, Y, RECT_W, RECT_H))

        cv2.imshow("Gesture Recognition (CNN)", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            print("🛑 Quitting...")
            break
        elif key == ord('s'):
            screenshot_count += 1
            cv2.imwrite(f"screenshot_{screenshot_count:03d}.jpg", frame)
            print(f"📸 Screenshot saved (#{screenshot_count})")
        elif key == ord('r'):
            show_roi = not show_roi

    cap.release()
    cv2.destroyAllWindows()
    print("✅ Camera released. Goodbye!")


if __name__ == "__main__":
    main()
