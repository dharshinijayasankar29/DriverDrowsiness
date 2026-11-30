"""
app.py — Flask Backend for Driver Drowsiness Detection Dashboard
Run: python app.py
Then open: http://localhost:5000
"""

from flask import Flask, Response, render_template, jsonify
from detection_engine import DetectionEngine
import time

app = Flask(__name__)
engine = DetectionEngine(model_path='face_landmarker.task')


# ── Video Streaming ──────────────────────────────────────────────────────────
def generate_frames():
    while True:
        frame = engine.get_frame()
        if frame is not None:
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
        time.sleep(0.03)   # ~33 fps cap


# ── Routes ───────────────────────────────────────────────────────────────────
@app.route('/')
def index():
    return render_template('index.html')


@app.route('/video_feed')
def video_feed():
    return Response(
        generate_frames(),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )


@app.route('/api/status')
def status():
    return jsonify(engine.get_status())


@app.route('/api/start', methods=['POST'])
def start():
    engine.start()
    return jsonify({"status": "started"})


@app.route('/api/stop', methods=['POST'])
def stop():
    engine.stop()
    return jsonify({"status": "stopped"})


# ── Entry Point ──────────────────────────────────────────────────────────────
if __name__ == '__main__':
    engine.start()
    import sys, io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    print("\n" + "="*55)
    print("  >>  DRIVER DROWSINESS DETECTION DASHBOARD")
    print("="*55)
    print("  Open in browser: http://localhost:5000")
    print("  Press CTRL+C to stop")
    print("="*55 + "\n")
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)
