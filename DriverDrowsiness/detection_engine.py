"""
detection_engine.py
Unified Driver Safety Detection Engine
Uses MediaPipe Face Landmarker for real-time EAR (Eye Aspect Ratio)
and MAR (Mouth Aspect Ratio) based drowsiness + yawn detection.
"""

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import time
import threading
import os

# ─── Constants ──────────────────────────────────────────────────────────────
EAR_THRESHOLD      = 0.22   # Below this → eyes closed
MAR_THRESHOLD      = 0.60   # Above this → yawning
DROWSY_FRAME_LIMIT = 20     # Consecutive closed-eye frames before alert
YAWN_FRAME_LIMIT   = 15     # Consecutive yawn frames before alert

# MediaPipe landmark indices
# Eyes
L_EYE_UPPER = 159; L_EYE_LOWER = 145; L_EYE_LEFT = 33;  L_EYE_RIGHT = 133
R_EYE_UPPER = 386; R_EYE_LOWER = 374; R_EYE_LEFT = 362; R_EYE_RIGHT = 263
# Mouth
M_TOP = 13; M_BOTTOM = 14; M_LEFT = 78; M_RIGHT = 308

# Landmark drawing connections (key face points)
FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
             397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
             172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]

# ─── Engine Class ────────────────────────────────────────────────────────────
class DetectionEngine:
    def __init__(self, model_path='face_landmarker.task'):
        self.model_path   = model_path
        self.cap          = None
        self.landmarker   = None
        self.running      = False
        self._lock        = threading.Lock()
        self._frame_lock  = threading.Lock()
        self._latest_frame = None

        # State
        self.drowsy_counter = 0
        self.yawn_counter   = 0
        self.ear_value      = 0.0
        self.mar_value      = 0.0
        self.is_drowsy      = False
        self.is_yawning     = False
        self.face_detected  = False
        self.session_start  = time.time()
        self.alert_log      = []        # list of {"time", "type", "message"}
        self.frame_count    = 0
        self.fps            = 0
        self._fps_timer     = time.time()
        self._fps_frames    = 0

    # ── Metric Calculations ──────────────────────────────────────────────────
    @staticmethod
    def _pt(lms, idx):
        return np.array([lms[idx].x, lms[idx].y])

    def calculate_ear(self, lms):
        v_l = np.linalg.norm(self._pt(lms, L_EYE_UPPER) - self._pt(lms, L_EYE_LOWER))
        h_l = np.linalg.norm(self._pt(lms, L_EYE_LEFT)  - self._pt(lms, L_EYE_RIGHT))
        v_r = np.linalg.norm(self._pt(lms, R_EYE_UPPER) - self._pt(lms, R_EYE_LOWER))
        h_r = np.linalg.norm(self._pt(lms, R_EYE_LEFT)  - self._pt(lms, R_EYE_RIGHT))
        return ((v_l / (h_l + 1e-6)) + (v_r / (h_r + 1e-6))) / 2.0

    def calculate_mar(self, lms):
        v_m = np.linalg.norm(self._pt(lms, M_TOP)   - self._pt(lms, M_BOTTOM))
        h_m = np.linalg.norm(self._pt(lms, M_LEFT)  - self._pt(lms, M_RIGHT))
        return v_m / (h_m + 1e-6)

    # ── Face Landmark Overlay ────────────────────────────────────────────────
    def draw_landmarks(self, frame, landmarks, h, w):
        # Draw face oval
        pts = np.array([[int(landmarks[i].x * w), int(landmarks[i].y * h)]
                        for i in FACE_OVAL], np.int32)
        cv2.polylines(frame, [pts], True, (0, 180, 255), 1, cv2.LINE_AA)

        # Eye boxes
        def eye_box(upper, lower, left, right, color):
            x1 = int(landmarks[left].x * w)
            y1 = int(landmarks[upper].y * h)
            x2 = int(landmarks[right].x * w)
            y2 = int(landmarks[lower].y * h)
            pad = 8
            cv2.rectangle(frame, (x1-pad, y1-pad), (x2+pad, y2+pad), color, 1, cv2.LINE_AA)

        eye_color = (0, 60, 255) if self.is_drowsy else (0, 255, 120)
        eye_box(L_EYE_UPPER, L_EYE_LOWER, L_EYE_LEFT, L_EYE_RIGHT, eye_color)
        eye_box(R_EYE_UPPER, R_EYE_LOWER, R_EYE_LEFT, R_EYE_RIGHT, eye_color)

        # Mouth box
        mx1 = int(landmarks[M_LEFT].x * w) - 5
        my1 = int(landmarks[M_TOP].y * h) - 5
        mx2 = int(landmarks[M_RIGHT].x * w) + 5
        my2 = int(landmarks[M_BOTTOM].y * h) + 5
        m_color = (0, 220, 255) if self.is_yawning else (255, 160, 0)
        cv2.rectangle(frame, (mx1, my1), (mx2, my2), m_color, 1, cv2.LINE_AA)

    # ── HUD Overlay ──────────────────────────────────────────────────────────
    def draw_hud(self, frame):
        h, w = frame.shape[:2]

        # Semi-transparent top bar
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 70), (10, 10, 20), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

        # Title
        cv2.putText(frame, "DRIVER SAFETY MONITOR", (12, 25),
                    cv2.FONT_HERSHEY_DUPLEX, 0.65, (0, 200, 255), 1, cv2.LINE_AA)
        cv2.putText(frame, f"FPS: {self.fps:.0f}", (12, 52),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160, 160, 160), 1, cv2.LINE_AA)

        # Status pills
        status_x = w - 180
        def pill(text, color, y):
            cv2.rectangle(frame, (status_x, y), (w - 10, y + 24), color, -1, cv2.LINE_AA)
            cv2.putText(frame, text, (status_x + 6, y + 17),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)

        if self.is_drowsy:
            pill("  DROWSINESS ALERT", (0, 0, 200), 10)
        elif self.is_yawning:
            pill("    YAWN DETECTED", (0, 150, 200), 10)
        else:
            pill("    DRIVER ALERT", (0, 160, 60), 10)

        # Metric bar bottom
        bar_y = h - 55
        overlay2 = frame.copy()
        cv2.rectangle(overlay2, (0, bar_y), (w, h), (10, 10, 20), -1)
        cv2.addWeighted(overlay2, 0.75, frame, 0.25, 0, frame)

        ear_pct = min(1.0, self.ear_value / 0.5)
        mar_pct = min(1.0, self.mar_value / 1.0)

        cv2.putText(frame, f"EAR: {self.ear_value:.3f}", (10, bar_y + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (100, 255, 180), 1, cv2.LINE_AA)
        cv2.rectangle(frame, (10, bar_y + 25), (160, bar_y + 38), (40, 40, 40), -1)
        ear_color = (0, 60, 255) if self.ear_value < EAR_THRESHOLD else (0, 220, 100)
        cv2.rectangle(frame, (10, bar_y + 25), (10 + int(150 * ear_pct), bar_y + 38), ear_color, -1)

        cv2.putText(frame, f"MAR: {self.mar_value:.3f}", (w // 2, bar_y + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (100, 200, 255), 1, cv2.LINE_AA)
        cv2.rectangle(frame, (w // 2, bar_y + 25), (w // 2 + 150, bar_y + 38), (40, 40, 40), -1)
        mar_color = (0, 200, 255) if self.mar_value > MAR_THRESHOLD else (255, 140, 0)
        cv2.rectangle(frame, (w // 2, bar_y + 25), (w // 2 + int(150 * mar_pct), bar_y + 38), mar_color, -1)

        # Alert flash overlay
        if self.is_drowsy:
            alert_overlay = frame.copy()
            cv2.rectangle(alert_overlay, (0, 0), (w, h), (0, 0, 180), -1)
            alpha = 0.15 + 0.1 * abs(np.sin(time.time() * 5))
            cv2.addWeighted(alert_overlay, alpha, frame, 1 - alpha, 0, frame)
            cv2.putText(frame, "⚠ DROWSINESS DETECTED - PLEASE STOP!", (w//2 - 230, h//2),
                        cv2.FONT_HERSHEY_DUPLEX, 0.75, (50, 50, 255), 2, cv2.LINE_AA)

    # ── Main Loop ────────────────────────────────────────────────────────────
    def _run(self):
        script_dir = os.path.dirname(os.path.abspath(__file__))
        model_full_path = os.path.join(script_dir, self.model_path)

        base_options = python.BaseOptions(model_asset_path=model_full_path)
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO
        )

        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        with vision.FaceLandmarker.create_from_options(options) as landmarker:
            while self.running:
                success, frame = self.cap.read()
                if not success:
                    time.sleep(0.01)
                    continue

                frame = cv2.flip(frame, 1)
                h, w = frame.shape[:2]

                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
                timestamp = int(time.time() * 1000)
                result = landmarker.detect_for_video(mp_image, timestamp)

                with self._lock:
                    if result.face_landmarks:
                        self.face_detected = True
                        lms = result.face_landmarks[0]
                        self.ear_value = self.calculate_ear(lms)
                        self.mar_value = self.calculate_mar(lms)

                        # Drowsiness logic
                        if self.ear_value < EAR_THRESHOLD:
                            self.drowsy_counter += 1
                        else:
                            self.drowsy_counter = 0

                        prev_drowsy = self.is_drowsy
                        self.is_drowsy = self.drowsy_counter > DROWSY_FRAME_LIMIT
                        if self.is_drowsy and not prev_drowsy:
                            self.alert_log.append({
                                "time": time.strftime("%H:%M:%S"),
                                "type": "drowsy",
                                "message": f"Drowsiness detected! EAR={self.ear_value:.3f}"
                            })

                        # Yawn logic
                        if self.mar_value > MAR_THRESHOLD:
                            self.yawn_counter += 1
                        else:
                            self.yawn_counter = 0

                        prev_yawn = self.is_yawning
                        self.is_yawning = self.yawn_counter > YAWN_FRAME_LIMIT
                        if self.is_yawning and not prev_yawn:
                            self.alert_log.append({
                                "time": time.strftime("%H:%M:%S"),
                                "type": "yawn",
                                "message": f"Yawn detected! MAR={self.mar_value:.3f}"
                            })

                        # Keep only last 50 alerts
                        self.alert_log = self.alert_log[-50:]

                        self.draw_landmarks(frame, lms, h, w)
                    else:
                        self.face_detected = False
                        self.drowsy_counter = 0
                        self.yawn_counter = 0
                        self.is_drowsy = False
                        self.is_yawning = False

                    self.draw_hud(frame)

                # FPS
                self._fps_frames += 1
                if time.time() - self._fps_timer >= 1.0:
                    self.fps = self._fps_frames
                    self._fps_frames = 0
                    self._fps_timer = time.time()

                # Encode frame as JPEG for streaming
                ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                if ret:
                    with self._frame_lock:
                        self._latest_frame = buffer.tobytes()

        self.cap.release()

    def start(self):
        if not self.running:
            self.running = True
            self.session_start = time.time()
            t = threading.Thread(target=self._run, daemon=True)
            t.start()

    def stop(self):
        self.running = False
        time.sleep(0.3)
        if self.cap:
            self.cap.release()

    def get_frame(self):
        with self._frame_lock:
            return self._latest_frame

    def get_status(self):
        with self._lock:
            elapsed = int(time.time() - self.session_start)
            drowsy_alerts = sum(1 for a in self.alert_log if a["type"] == "drowsy")
            yawn_alerts   = sum(1 for a in self.alert_log if a["type"] == "yawn")
            return {
                "face_detected": self.face_detected,
                "ear":           round(self.ear_value, 4),
                "mar":           round(self.mar_value, 4),
                "ear_threshold": EAR_THRESHOLD,
                "mar_threshold": MAR_THRESHOLD,
                "is_drowsy":     self.is_drowsy,
                "is_yawning":    self.is_yawning,
                "drowsy_counter": self.drowsy_counter,
                "yawn_counter":   self.yawn_counter,
                "fps":            self.fps,
                "session_time":   elapsed,
                "drowsy_alerts":  drowsy_alerts,
                "yawn_alerts":    yawn_alerts,
                "alert_log":      list(reversed(self.alert_log[-10:])),
            }
