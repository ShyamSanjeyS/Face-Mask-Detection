import os
import cv2
import numpy as np
import tkinter as tk
from tkinter import filedialog, ttk
from PIL import Image, ImageTk
import pyttsx3
import joblib
import threading

# Load trained model and label encoder
model = joblib.load("mask_detector_svm.pkl")
le = joblib.load("label_encoder.pkl")
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
IMG_SIZE = 100

# Voice engine
engine = pyttsx3.init()
def speak(text):
    engine.say(text)
    engine.runAndWait()

# Initialize GUI
app = tk.Tk()
app.title("Face Mask Detection App")
app.geometry("900x700")
app.configure(bg="#1e1e1e")

# Style
style = ttk.Style()
style.theme_use("default")
style.configure("TButton", font=("Segoe UI", 12), padding=6, background="#0078D7", foreground="white")
style.configure("TLabel", background="#1e1e1e", foreground="white", font=("Segoe UI", 12))

# Title
title = tk.Label(app, text="Face Mask Detection", font=("Segoe UI", 20, "bold"), bg="#1e1e1e", fg="white")
title.pack(pady=10)

# Display panel
panel = tk.Label(app, bg="black")
panel.pack(padx=10, pady=10, fill="both", expand=True)

# Status
status_label = tk.Label(app, text="Status: Waiting...", font=("Segoe UI", 12), bg="#1e1e1e", fg="lightgreen")
status_label.pack(pady=5)

# Process Frame
def detect_and_display(img):
    faces = face_cascade.detectMultiScale(img, scaleFactor=1.1, minNeighbors=5)
    for (x, y, w, h) in faces:
        face = img[y:y+h, x:x+w]
        if face.size == 0:
            continue
        face_resized = cv2.resize(face, (IMG_SIZE, IMG_SIZE)).flatten().reshape(1, -1)
        pred = model.predict(face_resized)[0]
        prob = model.predict_proba(face_resized)[0].max()
        label = le.inverse_transform([pred])[0]
        color = (0, 255, 0) if label == "with_mask" else (0, 0, 255)
        
        label_text = f"{label}: {prob*100:.2f}%"
        cv2.rectangle(img, (x, y), (x+w, y+h), color, 2)
        cv2.putText(img, label_text, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        speak(label_text)
    return img

# Browse Image
def browse_image():
    path = filedialog.askopenfilename()
    if not path:
        return
    img = cv2.imread(path)
    img = detect_and_display(img)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_pil = Image.fromarray(img_rgb)
    img_tk = ImageTk.PhotoImage(img_pil.resize((700, 500)))
    panel.configure(image=img_tk)
    panel.image = img_tk
    status_label.config(text="Status: Image processed")

# Webcam detection thread
def start_webcam():
    def run():
        cap = cv2.VideoCapture(0)
        status_label.config(text="Status: Webcam running")
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame = detect_and_display(frame)
            img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img_pil = Image.fromarray(img_rgb)
            img_tk = ImageTk.PhotoImage(img_pil.resize((700, 500)))
            panel.configure(image=img_tk)
            panel.image = img_tk
            if not hasattr(app, 'webcam_active') or not app.webcam_active:
                break
        cap.release()
        status_label.config(text="Status: Webcam stopped")
    app.webcam_active = True
    threading.Thread(target=run, daemon=True).start()

def stop_webcam():
    app.webcam_active = False
    status_label.config(text="Status: Webcam stopped")

# Buttons
btn_frame = tk.Frame(app, bg="#1e1e1e")
btn_frame.pack(pady=10)

ttk.Button(btn_frame, text="Browse Image", command=browse_image).grid(row=0, column=0, padx=10)
ttk.Button(btn_frame, text="Start Webcam", command=start_webcam).grid(row=0, column=1, padx=10)
ttk.Button(btn_frame, text="Stop Webcam", command=stop_webcam).grid(row=0, column=2, padx=10)
ttk.Button(btn_frame, text="Exit", command=app.destroy).grid(row=0, column=3, padx=10)

# Run app
app.mainloop()