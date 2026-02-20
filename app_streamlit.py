import streamlit as st
import cv2
import numpy as np
import json
from tensorflow.keras.models import load_model
from collections import Counter
import matplotlib.pyplot as plt

st.title("💪 AI Emotion-Based Fitness Coach")

# Load model
model = load_model("emotion_model.hdf5", compile=False)

emotion_labels = ["Angry", "Disgust", "Fear", "Happy",
                  "Sad", "Surprise", "Neutral"]

persona_map = {
    "Happy": "Push Harder 💪",
    "Sad": "Take Deep Breath 🌿",
    "Angry": "Channel That Energy 🔥",
    "Neutral": "Stay Focused 🧠",
    "Surprise": "Stay Alert ⚡",
    "Fear": "Calm Down 🧘",
    "Disgust": "Reset Mindset 🔄"
}

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

emotion_history = []

run = st.checkbox("Start Camera")

FRAME_WINDOW = st.image([])

cap = cv2.VideoCapture(0)

while run:
    ret, frame = cap.read()
    if not ret:
        st.write("Camera not working")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        face = gray[y:y+h, x:x+w]
        face = cv2.resize(face, (64, 64))
        face = face / 255.0
        face = np.reshape(face, (1, 64, 64, 1))

        prediction = model.predict(face, verbose=0)
        emotion_index = np.argmax(prediction)
        emotion = emotion_labels[emotion_index]
        confidence = float(np.max(prediction)) * 100

        emotion_history.append(emotion)

        persona = persona_map.get(emotion, "Default Mode")

        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

        cv2.putText(frame,
                    f"{emotion} ({confidence:.2f}%)",
                    (x, y-40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 255, 0), 2)

        cv2.putText(frame,
                    f"{persona}",
                    (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 255, 255), 2)

    FRAME_WINDOW.image(frame, channels="BGR")

cap.release()

# Show analytics
if len(emotion_history) > 0:
    st.subheader("📊 Emotion Distribution")

    count = Counter(emotion_history)

    fig, ax = plt.subplots()
    ax.bar(count.keys(), count.values())
    st.pyplot(fig)
