import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TF_FORCE_GPU_ALLOW_GROWTH'] = 'true'

import cv2
import mediapipe as mp
import numpy as np
import joblib
import warnings

# Suppress scikit-learn feature name warnings for cleaner terminal output
warnings.filterwarnings("ignore", category=UserWarning)

print("Loading saved AI model...")
# 1. Load the trained model and scaler
model = joblib.load('hand_gesture_model.pkl')
scaler = joblib.load('hand_gesture_scaler.pkl')
print("Model loaded successfully! Starting camera...")

# 2. Initialize MediaPipe
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.7)
mp_drawing = mp.solutions.drawing_utils

classes = {0: "OPEN PALM", 1: "CLOSED FIST"}
colors = {0: (0, 255, 0), 1: (0, 0, 255)} # Green for open, Red for closed

# 3. Start the Webcam
cap = cv2.VideoCapture(0)

print("Starting gesture recognition... Press 'q' to quit")

while cap.isOpened():
    success, frame = cap.read()
    if not success: 
        break
        
    image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(image_rgb)
    
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            # Draw the hand skeleton
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            
            # Extract live features
            row = []
            for landmark in hand_landmarks.landmark:
                row.extend([landmark.x, landmark.y, landmark.z])
            
            # Reshape, Scale, and Predict
            X_live = np.array(row).reshape(1, -1)
            X_live_scaled = scaler.transform(X_live)
            prediction = model.predict(X_live_scaled)[0]
            
            # Display the result on the screen
            status = classes[prediction]
            color = colors[prediction]
            cv2.putText(frame, f"Gesture: {status}", (10, 50), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

    cv2.imshow('Live Hand Classifier App', frame)
    
    # Press 'q' to close the app
    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("Closing application...")
        break

cap.release()
cv2.destroyAllWindows()
print("Application closed.")