import cv2
import json
import numpy as np
import tensorflow as tf

MODEL_PATH = "plant_disease_efficientnetb0.keras"
LABELS_PATH = "class_names.json"
IMG_SIZE = (160, 160)

# Load model + labels
model = tf.keras.models.load_model(MODEL_PATH)
with open(LABELS_PATH, "r") as f:
    class_names = json.load(f)

def predict_frame(frame_bgr):
    """Takes a BGR OpenCV frame, returns (label, confidence)."""
    # Convert BGR -> RGB
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

    # Resize for model
    img = cv2.resize(frame_rgb, IMG_SIZE)

    # Convert to float and add batch dimension
    x = np.expand_dims(img.astype(np.float32), axis=0)

    # EfficientNet preprocessing
    x = tf.keras.applications.efficientnet.preprocess_input(x)

    probs = model.predict(x, verbose=0)[0]
    idx = int(np.argmax(probs))
    return class_names[idx], float(probs[idx])

def main():
    cam = cv2.VideoCapture(0)  # 0 = default webcam
    if not cam.isOpened():
        print("❌ Could not open camera. Try changing VideoCapture(0) to 1 or 2.")
        return

    CONF_THRESHOLD = 0.70  # adjust if needed

    while True:
        ret, frame = cam.read()
        if not ret:
            print("❌ Failed to read frame.")
            break

        label, conf = predict_frame(frame)

        # Show "Unknown" if confidence too low
        display_label = label if conf >= CONF_THRESHOLD else "Uncertain"

        text = f"{display_label} ({conf:.2f})"
        cv2.putText(frame, text, (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        cv2.imshow("Plant Disease Detection - Live Camera", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break

    cam.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
