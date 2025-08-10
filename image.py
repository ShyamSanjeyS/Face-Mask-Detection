import cv2
import numpy as np
import joblib
import sys

model = joblib.load("mask_detector_svm.pkl")
le = joblib.load("label_encoder.pkl")

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
IMG_SIZE = 100

image_path = "test.jpg"  # Change this to your image path

img = cv2.imread(image_path)
if img is None:
    print("[ERROR] Cannot read image.")
    sys.exit()

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
faces = face_cascade.detectMultiScale(gray, 1.1, 5)

for (x, y, w, h) in faces:
    face = img[y:y+h, x:x+w]
    face = cv2.resize(face, (IMG_SIZE, IMG_SIZE))
    feature = face.flatten().reshape(1, -1)

    pred = model.predict(feature)[0]
    prob = model.predict_proba(feature)[0].max()
    label = le.inverse_transform([pred])[0]
    color = (0, 255, 0) if label == "with_mask" else (0, 0, 255)

    cv2.putText(img, f"{label}: {prob*100:.2f}%", (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    cv2.rectangle(img, (x, y), (x+w, y+h), color, 2)

cv2.imshow("Mask Detection - Image", img)
cv2.waitKey(0)
cv2.destroyAllWindows()
