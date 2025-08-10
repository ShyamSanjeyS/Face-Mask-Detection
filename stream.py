import streamlit as st
import cv2
import numpy as np
import joblib
from PIL import Image
import pyttsx3
import threading

# Load model and encoder
model = joblib.load("mask_detector_svm.pkl")
le = joblib.load("label_encoder.pkl")

# Text-to-speech engine
engine = pyttsx3.init()
engine.setProperty("rate", 160)

# Constants
IMG_SIZE = 100
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Page config and styling
st.set_page_config(page_title="😷 Face Mask Detection", layout="centered")
st.markdown("""
    <style>
    .stApp { background-color: #0f1117; color: white; font-family: 'Segoe UI'; }
    .css-1cpxqw2 edgvbvh3 { visibility: hidden; }
    .stButton>button {
        background-color: #007bff; color: white;
        border-radius: 8px; padding: 0.5em 1.5em;
        font-weight: 600; font-size: 1rem;
        transition: 0.3s;
    }
    .stButton>button:hover {
        background-color: #0056b3;
        color: white;
        border: 1px solid white;
    }
    </style>
""", unsafe_allow_html=True)

st.title("😷 Face Mask Detection System")
st.caption("Built with SVM, OpenCV & Streamlit")

# Speak safely using threading
def speak(text):
    def _speak():
        engine.say(text)
        engine.runAndWait()
    threading.Thread(target=_speak).start()

# Detection function
def detect_faces(img, announce=True):
    result_img = img.copy()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 5)
    results = []

    for (x, y, w, h) in faces:
        face = result_img[y:y+h, x:x+w]
        resized = cv2.resize(face, (IMG_SIZE, IMG_SIZE)).flatten().reshape(1, -1)
        pred = model.predict(resized)[0]
        prob = model.predict_proba(resized)[0][pred]
        label_str = str(le.inverse_transform([pred])[0])

        color = (0, 255, 0) if label_str == "with_mask" else (255, 0, 0)
        label_clean = label_str.replace("_", " ").title()
        status_text = f"{label_clean} ({prob*100:.2f}%)"

        # Draw rectangle and label
        cv2.rectangle(result_img, (x, y), (x+w, y+h), color, 2)
        cv2.putText(result_img, status_text, (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        if announce:
            speak(label_clean)

        results.append(status_text)

    return result_img, results

# Sidebar option
mode = st.sidebar.radio("Choose Detection Mode", ["Webcam", "Upload Image"])

# Webcam
if mode == "Webcam":
    run = st.checkbox("Start Webcam")

    frame_placeholder = st.image([], use_container_width=True)
    status_box = st.empty()

    cap = cv2.VideoCapture(0)

    while run:
        ret, frame = cap.read()
        if not ret:
            st.error("Unable to access webcam.")
            break

        frame = cv2.flip(frame, 1)
        result_img, results = detect_faces(frame, announce=False)
        result_rgb = cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB)

        frame_placeholder.image(result_rgb, channels="RGB")

        if results:
            status_box.success(" | ".join(results))
        else:
            status_box.info("No face detected.")

    cap.release()

# Upload Image
elif mode == "Upload Image":
    file = st.file_uploader("Upload an image (JPG/PNG)", type=["jpg", "jpeg", "png"])
    if file:
        img = Image.open(file)
        img_np = np.array(img.convert("RGB"))
        result_img, results = detect_faces(img_np, announce=True)

        result_bgr = cv2.cvtColor(result_img, cv2.COLOR_RGB2BGR)
        st.image(result_bgr, caption="Detection Result", channels="BGR", use_container_width=True)

        if results:
            for r in results:
                st.success(f"✅ {r}")
        else:
            st.warning("⚠️ No face detected.")
