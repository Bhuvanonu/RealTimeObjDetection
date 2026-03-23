import os
import time
import cv2
import torch
import numpy as np
import pandas as pd
from flask import Flask, render_template, Response, jsonify, request
from pathlib import Path
from werkzeug.utils import secure_filename

app = Flask(__name__)

# Configuration
UPLOAD_FOLDER = 'static/uploads'
RECORDING_FOLDER = 'static/recordings'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'mp4', 'avi', 'mov'}

# Global variables
model = None
cap = None
out = None
is_running = False
is_recording = False
fps = 0
detections = pd.DataFrame()
current_model = 'yolov5s'
current_device = 'cpu'
conf_threshold = 0.5
video_source = 0  # Default to webcam

# Create directories if they don't exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RECORDING_FOLDER, exist_ok=True)

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def load_model(model_name, device='cpu'):
    global model, current_model, current_device

    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    print(f"[INFO] Loading {model_name} on {device}...")
    model = torch.hub.load('ultralytics/yolov5', model_name, pretrained=True)
    model.to(device)

    # Configure model
    model.conf = conf_threshold
    model.iou = 0.45
    model.agnostic = False
    model.multi_label = True
    model.max_det = 1000

    # Warm-up if using CUDA
    if device == 'cuda':
        model(torch.zeros(1, 3, 640, 640).to(device))

    current_model = model_name
    current_device = device
    print(f"[INFO] Model {model_name} loaded successfully on {device}")

def process_frame(frame):
    global model, conf_threshold

    if frame is None:
        print("[WARN] Empty frame received.")
        return pd.DataFrame(), np.zeros((480, 640, 3), dtype=np.uint8)

    try:
        # Convert frame to RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Perform detection
        results = model(frame_rgb)

        # Convert results to pandas DataFrame
        dets = results.pandas().xyxy[0]
        dets = dets[dets['confidence'] >= conf_threshold]

        # Render the results
        try:
            rendered = results.render()[0]
        except Exception as e:
            print(f"[ERROR] Rendering failed: {e}")
            rendered = frame_rgb

        rendered_frame = cv2.cvtColor(rendered, cv2.COLOR_RGB2BGR)
        return dets, rendered_frame

    except Exception as e:
        print(f"[ERROR] Frame processing failed: {e}")
        return pd.DataFrame(), frame

def generate_frames():
    global cap, out, is_running, is_recording, fps, detections

    while is_running:
        ret, frame = cap.read()
        if not ret or frame is None:
            print("[ERROR] Failed to grab frame from source.")
            stop_detection()
            break

        start_time = time.time()
        detections, rendered_frame = process_frame(frame)
        fps = 1 / (time.time() - start_time + 1e-5)

        if is_recording and out:
            out.write(rendered_frame)

        ret, buffer = cv2.imencode('.jpg', rendered_frame)
        if not ret:
            print("[ERROR] Failed to encode frame.")
            continue

        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

def start_detection(source):
    global cap, is_running, video_source

    if source == 'webcam':
        video_source = 0
    else:
        video_source = source

    cap = cv2.VideoCapture(video_source)

    if not cap.isOpened():
        print("[ERROR] Could not open video source.")
        return False

    print("[INFO] Video capture started.")
    is_running = True
    return True

def stop_detection():
    global cap, out, is_running, is_recording

    is_running = False
    if cap:
        cap.release()
        cap = None
        print("[INFO] Video capture stopped.")
    if out:
        out.release()
        out = None

def start_recording(output_path):
    global out, is_recording, cap

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    frame_size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                  int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    out = cv2.VideoWriter(output_path, fourcc, 30, frame_size)
    is_recording = True
    print(f"[INFO] Recording started: {output_path}")

def stop_recording():
    global out, is_recording

    is_recording = False
    if out:
        out.release()
        out = None
    print("[INFO] Recording stopped.")

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), 
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/start', methods=['POST'])
def start():
    source = request.form.get('source', 'webcam')
    if source == 'file':
        file = request.files.get('file')
        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            filepath = os.path.join(UPLOAD_FOLDER, filename)
            file.save(filepath)
            source = filepath
        else:
            return jsonify(success=False, error="Invalid file")

    if start_detection(source):
        return jsonify(success=True)
    return jsonify(success=False, error="Could not open video source")

@app.route('/stop')
def stop():
    stop_detection()
    return jsonify(success=True)

@app.route('/record/start', methods=['POST'])
def record_start():
    output_path = os.path.join(RECORDING_FOLDER, f'recording_{int(time.time())}.mp4')
    start_recording(output_path)
    return jsonify(success=True, output_path=output_path)

@app.route('/record/stop')
def record_stop():
    stop_recording()
    return jsonify(success=True)

@app.route('/update_model', methods=['POST'])
def update_model():
    global current_model, current_device, conf_threshold

    model_name = request.form.get('model', current_model)
    device = request.form.get('device', current_device)
    conf_threshold = float(request.form.get('conf_threshold', conf_threshold))

    load_model(model_name, device)
    return jsonify(success=True)

@app.route('/get_stats')
def get_stats():
    global fps, detections
    return jsonify({
        'fps': round(fps, 1),
        'object_count': len(detections),
        'detections': detections.to_dict(orient='records')
    })

@app.route('/detect_image', methods=['POST'])
def detect_image():
    if 'file' not in request.files:
        return jsonify(success=False, error="No file uploaded")
    
    file = request.files['file']
    if file.filename == '':
        return jsonify(success=False, error="No selected file")
    
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        filepath = os.path.join(UPLOAD_FOLDER, filename)
        file.save(filepath)
        
        # Process the image
        img = cv2.imread(filepath)
        if img is None:
            return jsonify(success=False, error="Invalid image file")
        
        detections, processed_img = process_frame(img)
        
        # Save processed image
        processed_filename = f"processed_{filename}"
        processed_filepath = os.path.join(UPLOAD_FOLDER, processed_filename)
        cv2.imwrite(processed_filepath, processed_img)
        
        return jsonify({
            'success': True,
            'original_image': f"/{UPLOAD_FOLDER}/{filename}",
            'processed_image': f"/{UPLOAD_FOLDER}/{processed_filename}",
            'detections': detections.to_dict(orient='records')
        })
    
    return jsonify(success=False, error="File type not allowed")

if __name__ == '__main__':
    load_model(current_model, current_device)
    app.run(debug=True, threaded=True)