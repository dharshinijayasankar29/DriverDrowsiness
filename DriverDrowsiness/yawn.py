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

# 2. Calculation Functions
def calculate_metrics(landmarks):
    # --- EAR (Eye Aspect Ratio) ---
    v_l = np.linalg.norm(np.array([landmarks[159].x, landmarks[159].y]) - np.array([landmarks[145].x, landmarks[145].y]))
    h_l = np.linalg.norm(np.array([landmarks[33].x, landmarks[33].y]) - np.array([landmarks[133].x, landmarks[133].y]))
    v_r = np.linalg.norm(np.array([landmarks[386].x, landmarks[386].y]) - np.array([landmarks[374].x, landmarks[374].y]))
    h_r = np.linalg.norm(np.array([landmarks[362].x, landmarks[362].y]) - np.array([landmarks[263].x, landmarks[263].y]))
    ear = ((v_l/h_l) + (v_r/h_r)) / 2.0

    # --- MAR (Mouth Aspect Ratio) ---
    # Vertical distance: Top inner lip (13) to Bottom inner lip (14)
    v_m = np.linalg.norm(np.array([landmarks[13].x, landmarks[13].y]) - np.array([landmarks[14].x, landmarks[14].y]))
    # Horizontal distance: Left corner (78) to Right corner (308)
    h_m = np.linalg.norm(np.array([landmarks[78].x, landmarks[78].y]) - np.array([landmarks[308].x, landmarks[308].y]))
    mar = v_m / h_m

    return ear, mar

# 3. Execution Loop
cap = cv2.VideoCapture(0)
drowsy_counter = 0
yawn_counter = 0

with vision.FaceLandmarker.create_from_options(options) as landmarker:
    while cap.isOpened():
        success, frame = cap.read()
        if not success: break

        frame = cv2.flip(frame, 1)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
        timestamp = int(time.time() * 1000)
        
        result = landmarker.detect_for_video(mp_image, timestamp)

        if result.face_landmarks:
            ear, mar = calculate_metrics(result.face_landmarks[0])
            
            # --- Check Drowsiness (Eyes) ---
            if ear < 0.22:
                drowsy_counter += 1
                if drowsy_counter > 20:
                    cv2.putText(frame, "DROWSY ALERT!", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)
                    winsound.Beep(2000, 200)
            else:
                drowsy_counter = 0

            # --- Check Yawning (Mouth) ---
            if mar > 0.6:  # Adjust threshold based on testing
                yawn_counter += 1
                if yawn_counter > 15:
                    cv2.putText(frame, "YAWN DETECTED!", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,255), 2)
                    # Different sound for yawning
                    winsound.Beep(1000, 100)
            else:
                yawn_counter = 0

            # Debugging display
            cv2.putText(frame, f"EAR: {ear:.2f} MAR: {mar:.2f}", (10, 450), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        cv2.imshow('Safety System v2', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
