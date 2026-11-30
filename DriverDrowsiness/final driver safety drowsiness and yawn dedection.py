import cv2
import serial
import time

# Connect Arduino
arduino = serial.Serial('COM3', 9600)  # Change COM port
time.sleep(2)

cap = cv2.VideoCapture(0)

# Dummy logic (replace with real eye/yawn detection)
drowsy_counter = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # --- Replace this with real detection ---
    # Example: simulate drowsiness
    drowsy_counter += 1

    if drowsy_counter > 100:
        print("DROWSINESS DETECTED")
        arduino.write(b'A')  # Alert signal
        drowsy_counter = 0
    else:
        arduino.write(b'N')  # Normal

    cv2.imshow("Driver Monitoring", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
