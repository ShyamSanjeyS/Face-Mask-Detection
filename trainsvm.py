import os
import cv2
import numpy as np
import joblib
import matplotlib.pyplot as plt
from sklearn.svm import SVC
from sklearn.metrics import classification_report
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

# Paths
DATASET_DIR = "dataset"
CATEGORIES = ["with_mask", "without_mask"]
IMG_SIZE = 100

data, labels = [], []

print("[INFO] Loading images...")
for category in CATEGORIES:
    folder = os.path.join(DATASET_DIR, category)
    for filename in os.listdir(folder):
        path = os.path.join(folder, filename)
        img = cv2.imread(path)
        if img is None:
            continue
        face = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        data.append(face.flatten())
        labels.append(category)

data = np.array(data)
labels = np.array(labels)

le = LabelEncoder()
labels = le.fit_transform(labels)

X_train, X_test, y_train, y_test = train_test_split(
    data, labels, test_size=0.2, stratify=labels, random_state=42)

print(f"[INFO] Training on {len(X_train)} samples, testing on {len(X_test)} samples")

model = SVC(kernel='linear', probability=True)
history = model.fit(X_train, y_train)

print("[INFO] Evaluating model...")
y_pred = model.predict(X_test)
print(classification_report(y_test, y_pred, target_names=le.classes_))

joblib.dump(model, "mask_detector_svm.pkl")
joblib.dump(le, "label_encoder.pkl")
print("[INFO] Model saved.")

# Accuracy (manual tracking)
train_acc = model.score(X_train, y_train)
test_acc = model.score(X_test, y_test)

# Plot dummy learning curve
plt.figure()
plt.plot([0, 1], [train_acc, train_acc], label="train_acc", color="purple")
plt.plot([0, 1], [test_acc, test_acc], label="val_acc", color="black")
plt.title("Training Accuracy (SVM)")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.savefig("plot_svm.png")
print("[INFO] Plot saved as plot_svm.png")
