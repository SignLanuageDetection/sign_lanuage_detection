import cv2
import mediapipe as mp
from tensorflow.keras.models import load_model
import numpy as np

model = load_model('../models/cnn_model.h5')
mp_hands = mp.solutions.hands
hands = mp_hands.Hands()
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

def get_label(index):
    # A-Z, skipping J and Z if dataset excludes them (due to movement)
    return chr(index + 65)

while True:
    ret, frame = cap.read()
    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            x_min = min([lm.x for lm in hand_landmarks.landmark])
            y_min = min([lm.y for lm in hand_landmarks.landmark])
            x_max = max([lm.x for lm in hand_landmarks.landmark])
            y_max = max([lm.y for lm in hand_landmarks.landmark])

            x1 = int(x_min * w) - 20
            y1 = int(y_min * h) - 20
            x2 = int(x_max * w) + 20
            y2 = int(y_max * h) + 20

            roi = frame[y1:y2, x1:x2]
            try:
                roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
                roi_resized = cv2.resize(roi_gray, (28, 28)).reshape(1, 28, 28, 1) / 255.0
                pred = model.predict(roi_resized)
                label = get_label(np.argmax(pred))

                cv2.putText(frame, f"{label}", (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
            except:
                pass

    cv2.imshow("Real-time Sign Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
