# DriverDrowsiness
Real-time driver drowsiness detection system using Python, OpenCV and MediaPipe that monitors eye closure and yawning to trigger an alert and help prevent accidents.
# Driver Drowsiness Detection System

A real-time computer vision system that detects driver fatigue and alerts the driver before it leads to an accident.

## Overview
Driver drowsiness is a major cause of road accidents. This project uses a webcam feed to track the driver's face and eyes in real time. When it detects signs of drowsiness, such as prolonged eye closure or frequent yawning, it triggers an alarm to wake the driver.

## Features
- Real-time face and eye tracking using MediaPipe face landmarks
- Drowsiness detection based on Eye Aspect Ratio (EAR)
- Yawn detection using Mouth Aspect Ratio (MAR)
- Audio alert when drowsiness is detected
- Lightweight, runs on a standard laptop webcam
- No special hardware required

## How It Works
1. Capture video frames from the webcam using OpenCV
2. Detect facial landmarks with MediaPipe
3. Calculate EAR and MAR from the eye and mouth landmarks
4. If EAR stays below the threshold for a set number of frames, mark the driver as drowsy
5. Trigger an alarm and show a warning on screen

## Tech Stack
- Python
- OpenCV
- MediaPipe
- NumPy

## Installation
```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>
pip install -r requirements.txt
python main.py
```

## Usage
Run the script and keep your face visible to the webcam. Press `q` to quit.

## Future Improvements
- Head pose and nodding detection
- Night / low-light support
- Mobile or embedded deployment (Raspberry Pi / Arduino buzzer)
- Dashboard for logging drowsiness events

## Author
Dharshini Jayasankar
