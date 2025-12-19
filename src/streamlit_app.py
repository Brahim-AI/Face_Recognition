# streamlit_app.py

import streamlit as st
import os
import cv2
import numpy as np
from joblib import load
import mediapipe as mp
from mediapipe.tasks.python import vision
from PIL import Image

# --- Load models ---
# --- Load models ---
current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.dirname(current_dir)
load_dir = os.path.join(root_dir, 'models')

model = load(os.path.join(load_dir, 'model.pkl'))
scaler = load(os.path.join(load_dir, 'scaler.pkl'))
encoder = load(os.path.join(load_dir, 'encoder.pkl'))

# --- Setup MediaPipe ---
BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = vision.FaceLandmarker
FaceLandmarkerOptions = vision.FaceLandmarkerOptions
VisionRunningMode = vision.RunningMode

landmarker_model = os.path.join(load_dir, "face_landmarker_v2_with_blendshapes.task")

options = FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=landmarker_model),
    running_mode=VisionRunningMode.IMAGE,
    num_faces=10  # detect multiple faces
)

# --- Streamlit UI ---
st.set_page_config(page_title="Emotion Detection", layout="centered")
st.title("🧠 Real-Time Emotion Detection with Face Landmarks")
st.markdown("Detect emotions for multiple faces and show facial landmarks in real-time ")

start_button = st.button("Start Camera")

if start_button:
    cap = cv2.VideoCapture(0)
    FRAME_WINDOW = st.image([])

    with FaceLandmarker.create_from_options(options) as landmarker:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                st.warning("Could not access camera.")
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            result = landmarker.detect(mp_image)
            h, w, _ = frame.shape

            if result.face_landmarks:
                for face_landmarks in result.face_landmarks:
                    # ---- Draw facial landmarks ----
                    for lm in face_landmarks:
                        x, y = int(lm.x * w), int(lm.y * h)
                        cv2.circle(frame, (x, y), 1, (0, 255, 255), -1)

                    # ---- Extract features for emotion prediction ----
                    coords = []
                    for lm in face_landmarks:
                        coords.extend([lm.x, lm.y, lm.z])

                    coords_np = np.array(coords).reshape(1, -1)
                    coords_scaled = scaler.transform(coords_np)
                    prediction = model.predict(coords_scaled)
                    label_index = np.argmax(prediction)
                    emotion = encoder.classes_[label_index]

                    # ---- Compute top-center of head ----
                    xs = [lm.x for lm in face_landmarks]
                    ys = [lm.y for lm in face_landmarks]
                    x_center = int(np.mean(xs) * w)
                    y_top = int(min(ys) * h)

                    # ---- Draw emotion label above the head ----
                    y_text = y_top - 20 if y_top > 40 else y_top + 30
                    text_size = cv2.getTextSize(emotion, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)[0]
                    x_text = x_center - text_size[0] // 2

                    cv2.putText(frame, emotion, (x_text, y_text),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 0), 2)
            else:
                cv2.putText(frame, 'No face detected', (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

            FRAME_WINDOW.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    cap.release()
