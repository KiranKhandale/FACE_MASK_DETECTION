from flask import Flask, render_template, Response
import cv2
import numpy as np
from tensorflow.keras.models import load_model

app = Flask(__name__)

# Load the trained Keras model
model = load_model('model/mask_detector.model')
print("[INFO] Model loaded successfully!")

# Open webcam
camera = cv2.VideoCapture(0)

# Load Haar cascade for face detection
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Function to predict mask
def predict_mask(face_img):
    img = cv2.resize(face_img, (96, 96))  # Match input shape expected by model
    img = img / 255.0
    img = np.reshape(img, (1, 96, 96, 3))
    prediction = model.predict(img, verbose=0)[0][0]

    label = "Mask" if prediction < 0.5 else "No Mask"
    return label, prediction

# Function to stream webcam frames with prediction overlay
def generate_frames():
    while True:
        success, frame = camera.read()
        if not success:
            break

        # Convert to grayscale for face detection
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Detect faces
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

        for (x, y, w, h) in faces:
            # Extract the face region of interest (ROI)
            face_roi = frame[y:y+h, x:x+w]

            # Predict mask status
            label, confidence = predict_mask(face_roi)

            # Set bounding box color
            color = (0, 255, 0) if label == "Mask" else (0, 0, 255)
            label_text = f"{label} ({confidence:.2f})"

            # Draw bounding box around the face
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)

            # Draw label above the bounding box
            cv2.putText(frame, label_text, (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

            # Optional: Draw mask outline over mouth area
            if label == "Mask":
                mask_outline_start = (x + int(w * 0.2), y + int(h * 0.65))
                mask_outline_end = (x + int(w * 0.8), y + int(h * 0.95))
                cv2.rectangle(frame, mask_outline_start, mask_outline_end, (255, 255, 255), 2)

        # Convert frame to byte stream
        _, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

# Routes
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == "__main__":
    print("[INFO] Starting Flask server...")
    app.run(debug=True)
