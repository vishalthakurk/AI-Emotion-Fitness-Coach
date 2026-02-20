import cv2
import numpy as np
import json
from tensorflow.keras.models import load_model

# Load face detector
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

# Load emotion model
model = load_model("emotion_model.hdf5", compile=False)

# Emotion labels
emotion_labels = ["Angry", "Disgust", "Fear", "Happy",
                  "Sad", "Surprise", "Neutral"]

# Gym AI Coach Persona Mapping
persona_map = {
    "Happy": "Push Harder 💪",
    "Sad": "Take Deep Breath 🌿",
    "Angry": "Channel That Energy 🔥",
    "Neutral": "Stay Focused 🧠",
    "Surprise": "Stay Alert ⚡",
    "Fear": "Calm Down 🧘",
    "Disgust": "Reset Mindset 🔄"
}

# Store emotion history
emotion_history = []

# Start webcam
cap = cv2.VideoCapture(0)

print("Press 'q' to exit")

while True:
    ret, frame = cap.read()
    if not ret:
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

        # Save emotion history
        emotion_history.append(emotion)
        if len(emotion_history) > 200:
            emotion_history.pop(0)

        persona = persona_map.get(emotion, "Default Mode")

        # Draw face box
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

        # Show emotion + confidence
        cv2.putText(frame,
                    f"Emotion: {emotion} ({confidence:.2f}%)",
                    (x, y-40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2)

        # Show persona
        cv2.putText(frame,
                    f"Coach Mode: {persona}",
                    (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 255),
                    2)

    cv2.imshow("AI Emotion-Based Fitness Coach", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# Save emotion log for analytics
with open("emotion_log.json", "w") as f:
    json.dump(emotion_history, f)

cap.release()
cv2.destroyAllWindows()
