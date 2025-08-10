
# 😷 Face Mask Detection System - Pro Edition

A robust, classical machine learning-based application for detecting face mask usage in real time or from images. Featuring multiple interfaces: Command-line, GUI (Tkinter), and an interactive browser app (Streamlit). No deep learning required—simple, fast, and production-ready using SVM and OpenCV!

***

##  Features

- **SVM Classifier**: Fast, interpretable face mask detection using Scikit-learn's SVM.
- **Multi-Interface**:
    - **Command-line** tools for training/testing.
    - **Desktop GUI** (Tkinter) with webcam \& image support.
    - **Streamlit Web App** for browser-based real-time/demo use.
- **Speech Announcements**: Audible detection results in GUI/Web.
- **Cross-platform**: Works on Windows, macOS, Linux.
- **Visualization**: Automated accuracy plotting.
- **Easy Setup**: Install and run with a single command!

***

##  Installation

### 1. Clone the Repository

```bash
git clone https://github.com/ShyamSanjeyS/Face-Mask-Detection
cd Face-Mask-Detection
```


### 2. Install Python Dependencies

> **Python 3.6–3.10 recommended**

```bash
pip install imutils==0.5.3 numpy==1.18.2 opencv-python==4.2.0.* \
matplotlib==3.2.1 scipy==1.4.1 joblib Pillow pyttsx3 streamlit scikit-learn
```


***

## 🗂 Dataset Structure

Organize your dataset as follows:

```
dataset/
  with_mask/
    image1.jpg
    ...
  without_mask/
    image1.jpg
    ...
```


***

##  Quick Start

### 1. Train the SVM Model

```bash
python trainsvm.py
```

- Trains the classifier with your dataset and saves:
    - `mask_detector_svm.pkl` (model)
    - `label_encoder.pkl`
    - Accuracy plots in `plot_svm.png`

***

### 2. Test Detection on a Single Image

- Place your test image as `test.jpg` (or edit `image.py` for another filename).
- Run:

```bash
python image.py
```

- A window will display the result with bounding box, label, and probability.

***

### 3. Real-Time Detection using Webcam

```bash
python webcam.py
```

- Opens your webcam and overlays mask/no-mask detection live.

***

### 4. Desktop GUI Application

```bash
python app.py
```

- Easy point-and-click interface for image and webcam detection.
- Audio feedback on results.
- Modern, dark-themed UI.

***

### 5. Web Browser App (Streamlit)

```bash
streamlit run stream.py
```

- Access the app at `http://localhost:8501`
- Use webcam directly in your browser or upload an image.
- Detection and speech included.

***

## 📊 Example Plots (SVM Training Visualization)

**Training Accuracy Plot:**

**Bar Plot of Model Accuracy:**

***

## 🗂 Project Structure

```
your-face-mask-detector/
│
├── trainsvm.py           # Train SVM model
├── image.py              # Test detection on one image
├── webcam.py             # Webcam-based detection
├── app.py                # Tkinter GUI app
├── stream.py             # Streamlit web app
├── mask_detector_svm.pkl # Trained SVM model (after training)
├── label_encoder.pkl     # Label encoder (after training)
├── plot_svm.jpg          # Accuracy plot (after training)
├── training_plot.jpg     # Bar accuracy plot (after training)
└── dataset/              # Prepare this with your mask/nomask images
```


***

## ⚙️ Advanced Notes

- If you move or rename the model files, update the file paths in the scripts.
- For webcam issues, try changing the camera index (see `cv2.VideoCapture(0)`).
- You can further customize the Streamlit UI in `stream.py`.

***

##  Sample Usage

**Training (console):**

```
python trainsvm.py
```

**Image testing (console):**

```
python image.py
```

**Webcam real-time detection (console):**

```
python webcam.py
```

**Desktop GUI:**

```
python app.py
```

**Web app:**

```
streamlit run stream.py
```


***

## 👤 Author \& Contact

**ShyamSanjey**

- 🔗 [LinkedIn](www.linkedin.com/in/shyamsanjey2004)
- 🔗 [GitHub](https://github.com/ShyamSanjeyS)
- ✉️ shyamsanjey.s@gmail.com

For suggestions or feature requests, write to: `shyamsanjey.s@gmail.com`




