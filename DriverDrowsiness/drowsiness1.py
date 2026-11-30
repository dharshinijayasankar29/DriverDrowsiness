import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import winsound
import time

# 1. Setup Task Options
base_options = python.BaseOptions(model_asset_path='face_landmarker.task')
options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO)

# 2. EAR Calculation Logic
def calculate_ear(landmarks):
    # Left Eye vertical/horizontal
    # Indices: Upper=159, Lower=145, Left=33, Right=133
    v_l = np.linalg.norm(np.array([landmarks[159].x, landmarks[159].y]) - 
                         np.array([landmarks[145].x, landmarks[145].y]))
    h_l = np.linalg.norm(np.array([landmarks[33].x, landmarks[33].y]) - 
                         np.array([landmarks[133].x, landmarks[133].y]))
    
    # Right Eye vertical/horizontal
    # Indices: Upper=386, Lower=374, Left=362, Right=263
    v_r = np.linalg.norm(np.array([landmarks[386].x, landmarks[386].y]) - 
                         np.array([landmarks[374].x, landmarks[374].y]))
    h_r = np.linalg.norm(np.array([landmarks[362].x, landmarks[362].y]) - 
                         np.array([landmarks[263].x, landmarks[263].y]))
    
    return ((v_l/h_l) + (v_r/h_r)) / 2.0

# 3. Execution Loop
cap = cv2.VideoCapture(0)
counter = 0

with vision.FaceLandmarker.create_from_options(options) as landmarker:
    while cap.isOpened():
        success, frame = cap.read()
        if not success: break

        # Convert for MediaPipe
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
        timestamp = int(time.time() * 1000)
        
        result = landmarker.detect_for_video(mp_image, timestamp)

        if result.face_landmarks:
            ear = calculate_ear(result.face_landmarks[0])
            
            if ear < 0.22:  # Threshold for "closed"
                counter += 1
                if counter > 15:
                    cv2.putText(frame, "DROWSINESS ALERT!", (50, 100), 
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)
                    winsound.Beep(2000, 200)
            else:
                counter = 0

        cv2.imshow('Drowsiness Detection v2', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
