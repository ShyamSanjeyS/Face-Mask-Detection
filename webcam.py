import cv2
import joblib
import numpy as np

model = joblib.load("mask_detector_svm.pkl")
le = joblib.load("label_encoder.pkl")

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
IMG_SIZE = 100

cap = cv2.VideoCapture(0)
print("[INFO] Starting webcam...")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 5)

    for (x, y, w, h) in faces:
        face = frame[y:y+h, x:x+w]
        face = cv2.resize(face, (IMG_SIZE, IMG_SIZE))
        feature = face.flatten().reshape(1, -1)

        pred = model.predict(feature)[0]
        prob = model.predict_proba(feature)[0].max()
        label = le.inverse_transform([pred])[0]
        color = (0, 255, 0) if label == "with_mask" else (0, 0, 255)

        cv2.putText(frame, f"{label}: {prob*100:.2f}%", (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)

    cv2.imshow("Mask Detection - Webcam", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
