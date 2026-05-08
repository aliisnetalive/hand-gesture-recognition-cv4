# Hand Gesture Recognition — Real-Time Open/Closed Palm Detection

A real-time hand gesture classification system that uses **MediaPipe hand tracking** and a **Logistic Regression** classifier to distinguish between open palms and closed fists from a live webcam feed. The project covers the complete pipeline: data collection, model training, and deployment as a desktop application.

---

## Highlights

- **Real-Time Classification** — Live webcam inference at 30+ FPS using MediaPipe for hand landmark detection and a lightweight Logistic Regression classifier, with gesture labels and hand skeleton overlaid on the video feed.
- **End-to-End Pipeline** — From data collection (webcam → CSV) to model training (scikit-learn) to deployment (desktop app) — every step is included and documented in the training notebook.
- **63-Dimension Feature Vector** — Uses all 21 MediaPipe hand landmarks (x, y, z coordinates) as input features, normalized via StandardScaler for consistent classification across different hand sizes and distances.
- **MediaPipe Hand Tracking** — Leverages Google's MediaPipe library for robust, real-time hand detection and landmark estimation, providing 3D hand skeleton data even in challenging lighting conditions.
- **Lightweight & Portable** — No GPU or deep learning framework required. The entire pipeline runs on CPU with scikit-learn and MediaPipe, making it deployable on any machine with a webcam.

---

## Architecture Overview

```
                    ┌─────────────────────────────┐
                    │        Webcam Feed           │
                    └──────────────┬───────────────┘
                                   │
                                   ▼
                    ┌─────────────────────────────┐
                    │   MediaPipe Hand Detection   │
                    │  • Detect hand in frame      │
                    │  • Extract 21 landmarks      │
                    │  • Draw hand skeleton        │
                    └──────────────┬───────────────┘
                                   │
                                   ▼
                    ┌─────────────────────────────┐
                    │   Feature Extraction         │
                    │  21 landmarks × 3 (x,y,z)   │
                    │  = 63 features per hand      │
                    └──────────────┬───────────────┘
                                   │
                                   ▼
                    ┌─────────────────────────────┐
                    │   StandardScaler             │
                    │  (loaded from .pkl file)     │
                    └──────────────┬───────────────┘
                                   │
                                   ▼
                    ┌─────────────────────────────┐
                    │   Logistic Regression        │
                    │  (loaded from .pkl file)     │
                    │  Class: OPEN PALM / FIST     │
                    └──────────────┬───────────────┘
                                   │
                                   ▼
                    ┌─────────────────────────────┐
                    │  Display on Video Frame      │
                    │  • Gesture label + color     │
                    │  • Hand skeleton overlay     │
                    └─────────────────────────────┘
```

---

## Tech Stack

| Category | Technology |
|----------|-----------|
| **Hand Tracking** | Google MediaPipe (0.10+) |
| **ML Classifier** | scikit-learn Logistic Regression |
| **Feature Scaling** | scikit-learn StandardScaler |
| **Computer Vision** | OpenCV |
| **Data Handling** | Pandas, NumPy |
| **Model Serialization** | Joblib |
| **Language** | Python 3.8+ |

---

## Project Structure

```
hand-gesture-recognition-cv4/
├── README.md                        # Project documentation
├── requirements.txt                 # Python dependencies
├── setup.py                         # Dependency installation script
├── test_python.py                   # Environment verification script
├── app.py                           # Live webcam gesture recognition app
├── notebooks/
│   └── hand_open_and_close.ipynb    # Data collection + model training notebook
├── hand_gesture_model.pkl           # Trained Logistic Regression model
├── hand_gesture_scaler.pkl          # Fitted StandardScaler
└── hand_gestures.csv                # Collected training data
```

---

## How It Works

### 1. Data Collection (`notebooks/hand_open_and_close.ipynb`)

The training notebook includes a data collection mode that opens your webcam and records hand landmark data in real-time. When the script is running, you press **'O'** to label the current frame as "Open Palm" (class 0) or **'C'** to label it as "Closed Fist" (class 1). For each labeled frame, all 21 MediaPipe hand landmarks (x, y, z coordinates) are extracted and appended to `hand_gestures.csv` along with the label. This interactive collection process lets you build a custom dataset tailored to your specific hand shapes, lighting conditions, and camera angles. You should collect at least 200-300 samples per class for reliable classification.

### 2. Model Training (`notebooks/hand_open_and_close.ipynb`)

After data collection, the notebook trains a **Logistic Regression** classifier on the 63-dimensional feature vectors. The data is split into 80% training and 20% test sets, and a `StandardScaler` is fitted on the training data to normalize the landmark coordinates. Logistic Regression is chosen for its speed and interpretability — with only 63 features and a binary classification task, it converges quickly and achieves high accuracy without the overhead of a deep learning framework. The trained model and scaler are saved as `.pkl` files using Joblib for instant loading in the deployment app.

### 3. Real-Time Deployment (`app.py`)

The `app.py` script loads the saved model and scaler, initializes MediaPipe hand tracking, and opens the webcam. Each video frame is processed through the following pipeline: the frame is converted to RGB, MediaPipe detects hand landmarks and draws the hand skeleton, the 63 landmark coordinates are extracted and reshaped, the feature vector is scaled using the saved scaler, and the Logistic Regression model predicts the gesture class. The result is displayed on the video frame with color coding — green for "OPEN PALM" and red for "CLOSED FIST". The app runs in a continuous loop until the user presses 'q' to quit.

### 4. Hand Landmark Features

MediaPipe detects **21 hand landmarks** per hand, each with 3D coordinates (x, y, z) relative to the image. The x and y coordinates are normalized to [0, 1] based on image dimensions, while z represents depth relative to the wrist. These 63 features capture the full spatial configuration of the hand, including finger curl patterns, spread distance, and relative joint positions — all the information needed to distinguish an open palm from a closed fist. The StandardScaler ensures that the model generalizes well across different hand sizes and distances from the camera.

---

## Getting Started

### Prerequisites

- Python 3.8+
- A webcam

### Installation

```bash
# Clone the repository
git clone https://github.com/aliisnetalive/hand-gesture-recognition-cv4.git
cd hand-gesture-recognition-cv4

# Install dependencies
pip install -r requirements.txt

# Or use the setup script
python setup.py
```

### Verify Installation

```bash
python test_python.py
```

### Collect Your Own Data (Optional)

Open the notebook and run the data collection cells:

```bash
jupyter notebook notebooks/hand_open_and_close.ipynb
```

- Press **'O'** to record an Open Palm sample
- Press **'C'** to record a Closed Fist sample
- Press **'q'** to stop collecting

### Run the Live App

```bash
python app.py
```

- The webcam window will open with real-time gesture classification
- **Green** = Open Palm, **Red** = Closed Fist
- Press **'q'** to quit

---

## MediaPipe Hand Landmarks

```
        8   12  16  20       (Fingertips: Index, Middle, Ring, Pinky)
        |    |    |    |
        7   11  15  19       (DIP joints)
        |    |    |    |
        6   10  14  18       (PIP joints)
        |    |    |    |
        5    9  13  17       (MCP joints)
         \   |    |   /
          \  |    |  /
           \ |    | /
            1  2  3          (Thumb: CMC, MCP, IP)
            |  |  |
            0--4--+          (Wrist, Thumb tip)
```

Each landmark provides (x, y, z) coordinates → **63 total features** per hand.

---

## Training Configuration

| Parameter | Value |
|-----------|-------|
| Feature Dimensions | 63 (21 landmarks × 3 coordinates) |
| Classifier | Logistic Regression |
| Scaling | StandardScaler (zero mean, unit variance) |
| Train/Test Split | 80% / 20% |
| Classes | 2 (Open Palm, Closed Fist) |
| Hand Detection Confidence | 0.7 |
| Hand Tracking Confidence | 0.7 |

---

## Gesture Classes

| Class ID | Gesture | Display Color |
|----------|---------|---------------|
| 0 | Open Palm | Green |
| 1 | Closed Fist | Red |

---

## Dependencies

```
mediapipe>=0.10.13
opencv-python>=4.8.0
numpy>=1.26.0
pandas
scikit-learn
joblib
```

---

## Extending the Project

This project can be easily extended to support more gestures:

1. **Add more classes** — Record data for additional gestures (thumbs up, peace sign, pointing, etc.) in the data collection notebook
2. **Upgrade the classifier** — Swap Logistic Regression for Random Forest, SVM, or a small neural network for multi-class problems
3. **Add custom actions** — Map recognized gestures to keyboard shortcuts, mouse clicks, or application controls
4. **Improve robustness** — Add data augmentation (simulated rotations, noise) and cross-validation for better generalization

---

## References

- [MediaPipe Hands Documentation](https://google.github.io/mediapipe/solutions/hands.html)
- [scikit-learn Logistic Regression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html)
- [OpenCV VideoCapture](https://docs.opencv.org/4.x/d8/dfe/classcv_1_1VideoCapture.html)

---

## License

This project is open source and available for educational and personal use.
