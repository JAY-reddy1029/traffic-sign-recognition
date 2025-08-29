import os
import numpy as np
import cv2
import pyttsx3
import tensorflow as tf
from flask import Flask, render_template, Response, request, jsonify
from werkzeug.utils import secure_filename
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import threading

# Initialize Flask app
app = Flask(__name__)

# Load trained model
MODEL_PATH = "model.h5"
model = load_model(MODEL_PATH)

# Function to speak in a separate thread
def speak_text(text):
    engine = pyttsx3.init()
    engine.setProperty("rate", 150)
    engine.say(text)
    engine.runAndWait()

# OpenCV Video Capture
cap = cv2.VideoCapture(0)

# Function to preprocess the frame
def grayscale(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

def equalize(img):
    return cv2.equalizeHist(img)

def preprocessing(img):
    img = grayscale(img)
    img = equalize(img)
    img = img / 255.0
    return img

# Function to get class name
def getClassName(classNo):
    classes = [
        "Speed Limit 20 km/h", "Speed Limit 30 km/h", "Speed Limit 50 km/h", 
        "Speed Limit 60 km/h", "Speed Limit 70 km/h", "Speed Limit 80 km/h",
        "End of Speed Limit 80 km/h", "Speed Limit 100 km/h", "Speed Limit 120 km/h",
        "No passing", "No passing for vehicles over 3.5 metric tons", "Right-of-way at the next intersection",
        "Priority road", "Yield", "Stop", "No vehicles", "Vehicles over 3.5 metric tons prohibited",
        "No entry", "General caution", "Dangerous curve to the left", "Dangerous curve to the right",
        "Double curve", "Bumpy road", "Slippery road", "Road narrows on the right",
        "Road work", "Traffic signals", "Pedestrians", "Children crossing",
        "Bicycles crossing", "Beware of ice/snow", "Wild animals crossing",
        "End of all speed and passing limits", "Turn right ahead", "Turn left ahead",
        "Ahead only", "Go straight or right", "Go straight or left", "Keep right",
        "Keep left", "Roundabout mandatory", "End of no passing", "End of no passing for vehicles over 3.5 metric tons",
    ]
    return classes[classNo]

# Global variables for real-time predictions
last_prediction = "Waiting..."
last_probability = 0.0

# Function to predict an image
def model_predict(img_path):
    img = image.load_img(img_path, target_size=(224, 224))
    img = np.asarray(img)
    img = cv2.resize(img, (32, 32))
    img = preprocessing(img)
    img = img.reshape(1, 32, 32, 1)

    # Predict
    predictions = model.predict(img)
    classIndex = np.argmax(predictions)
    probability = np.max(predictions)

    prediction = getClassName(classIndex)
    return prediction, probability

# Function to generate video frames
def generate_frames():
    global last_prediction, last_probability

    while True:
        success, frame = cap.read()
        if not success:
            break
        else:
            # Preprocess frame
            img = cv2.resize(frame, (32, 32))
            img = preprocessing(img)
            img = img.reshape(1, 32, 32, 1)

            # Predict
            predictions = model.predict(img)
            classIndex = np.argmax(predictions)
            probability = np.max(predictions)

            prediction = getClassName(classIndex)

            # Update global variables
            if probability > 0.90:
                last_prediction = prediction
                last_probability = round(probability * 100, 2)

                # Text-to-speech
                threading.Thread(target=speak_text, args=(last_prediction,)).start()

            # Display Prediction on Video Frame
            cv2.putText(frame, f"Prediction: {last_prediction}", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(frame, f"Confidence: {last_probability}%", (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            # Encode frame to stream
            ret, buffer = cv2.imencode(".jpg", frame)
            frame = buffer.tobytes()
            yield (b"--frame\r\n"
                   b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n")

# Route for homepage
@app.route("/")
def index():
    return render_template("index1.html")

# Route for live video feed
@app.route("/video_feed")
def video_feed():
    return Response(generate_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")

# Route to get real-time prediction
@app.route("/get_prediction")
def get_prediction():
    return jsonify({"prediction": last_prediction, "probability": last_probability})

# Route to upload an image and predict
@app.route("/predict", methods=["POST"])
def upload():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"})

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No selected file"})

    basepath = os.path.dirname(__file__)
    file_path = os.path.join(basepath, "uploads", secure_filename(file.filename))
    file.save(file_path)

    prediction, probability = model_predict(file_path)
    return jsonify({"prediction": prediction, "probability": round(probability * 100, 2)})

# Run Flask app
if __name__ == "__main__":
    app.run(port=5001, debug=True)
