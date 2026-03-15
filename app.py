import os
import cv2
import sqlite3
from flask import Flask, render_template, request, redirect, url_for, session, Response, jsonify, flash, send_from_directory
from werkzeug.security import generate_password_hash, check_password_hash
from ultralytics import YOLO
from pathlib import Path
import time
from datetime import datetime
import numpy as np

# Initialize Flask app
app = Flask(__name__)
app.secret_key = 'ttd_wildlife_monitoring_secret_2024'

# Database setup
def init_db():
    conn = sqlite3.connect('users.db')
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS users
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  username TEXT UNIQUE NOT NULL,
                  email TEXT UNIQUE NOT NULL,
                  password TEXT NOT NULL,
                  created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)''')
    
    c.execute('''CREATE TABLE IF NOT EXISTS detection_logs
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  user_id INTEGER,
                  animal_type TEXT,
                  confidence REAL,
                  location TEXT,
                  timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                  FOREIGN KEY (user_id) REFERENCES users (id))''')
    conn.commit()
    conn.close()

init_db()

# Load YOLO model with optimized settings
try:
    model = YOLO("best.pt")
    print("YOLOv9 model loaded successfully for TTD Wildlife Monitoring")
except Exception as e:
    print(f"Error loading YOLO model: {e}")
    model = None

# Alert messages (must have matching .mp3 files in static/alerts/)
alert_messages = {
    "warning_elephant": "Alert: Elephant detected on pilgrim route. Maintain safe distance.",
    "warning_tiger": "Danger: Tiger spotted. Seek immediate shelter.",
    "warning_lion": "Warning: Lion movement detected. Stay in vehicle.",
    "warning_bear": "Alert: Bear presence. Do not approach.",
    "warning_fox": "Notice: Fox detected. No immediate threat.",
    "redalert_elephant": "RED ALERT! Elephant and pilgrims in proximity! EVACUATE AREA!",
    "redalert_tiger": "EMERGENCY! Tiger near pilgrims! IMMEDIATE EVACUATION REQUIRED!",
    "redalert_lion": "CRITICAL! Lion approaching pilgrims! SEEK SHELTER IMMEDIATELY!",
    "redalert_bear": "URGENT! Bear threat to pilgrims! MOVE TO SAFE ZONE!",
}

# Ensure static/alerts directory exists
ALERT_DIR = Path("static/alerts")
ALERT_DIR.mkdir(exist_ok=True)

# Class names mapping
class_names = {
    0: "bear",
    1: "humans", 
    2: "tiger",
    3: "elephant",
    4: "fox",
    5: "lion",
}

# Global state
current_alerts = []
detection_stats = {
    'total_detections': 0,
    'animals_detected': set(),
    'last_detection_time': None
}
detection_active = True
alert_repeat_interval = 5  # Reduced from 10 to 5 seconds

# Context processor
@app.context_processor
def inject_variables():
    return dict(
        alert_messages=alert_messages,
        current_year=datetime.now().year,
        detection_stats=detection_stats,
        model=model
    )

# Serve static alert audio files
@app.route('/alert_audio/<filename>')
def alert_audio(filename):
    if not filename.endswith('.mp3'):
        return "Invalid file type", 400
    file_path = ALERT_DIR / filename
    if not file_path.exists():
        print(f"Alert audio not found: {file_path}")
        return "Audio file not found", 404
    return send_from_directory('static/alerts', filename)

def generate_frames():
    """Generate video frames with real-time detection"""
    camera = None
    try:
        camera = cv2.VideoCapture(0)
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        camera.set(cv2.CAP_PROP_FPS, 30)  # Increased FPS
        if not camera.isOpened():
            print("Trying camera index 1...")
            camera = cv2.VideoCapture(1)
            camera.set(cv2.CAP_PROP_FPS, 30)
        if not camera.isOpened():
            print("No camera available")
            while True:
                frame = np.ones((480, 640, 3), dtype=np.uint8) * 255
                cv2.putText(frame, "TTD WILDLIFE MONITORING SYSTEM", (50, 100),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (59, 130, 246), 2)
                cv2.putText(frame, "Camera Not Available", (150, 150),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (239, 68, 68), 2)
                cv2.putText(frame, "Check connection", (180, 200),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (128, 128, 128), 1)
                ret, buffer = cv2.imencode('.jpg', frame)
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
                time.sleep(0.1)
            return
    except Exception as e:
        print(f"Camera init error: {e}")

    # Alert state tracking with faster cooldown
    alert_state = {
        'last_alert_time': 0,
        'current_alert': None,
        'alert_cooldown': 3,  # Reduced from 10 to 3 seconds
        'frame_counter': 0,
        'detection_interval': 2  # Process every 3rd frame for speed
    }

    while True:
        try:
            success, frame = camera.read()
            if not success:
                break
            frame = cv2.resize(frame, (640, 480))

            global detection_active, current_alerts
            
            # Clear alerts when detection is stopped
            if not detection_active:
                current_alerts.clear()
                alert_state['current_alert'] = None
            
            alert_state['frame_counter'] += 1
            
            # Only process detection every few frames for performance
            should_process_detection = (detection_active and model is not None and 
                                      alert_state['frame_counter'] % alert_state['detection_interval'] == 0)
            
            if should_process_detection:
                try:
                    # Optimized model inference with lower confidence threshold for faster detection
                    results = model(frame, conf=0.25, iou=0.3, max_det=6, verbose=False)  # Reduced max_det and added verbose=False
                    detected_objects = []
                    humans_detected = False
                    animals_detected = []

                    for result in results:
                        boxes = result.boxes
                        if boxes is not None:
                            for box in boxes:
                                cls = int(box.cls[0])
                                conf = float(box.conf[0])
                                x1, y1, x2, y2 = map(int, box.xyxy[0])
                                class_name = class_names.get(cls, 'Unknown')
                                detected_objects.append({
                                    'class': cls,
                                    'class_name': class_name,
                                    'confidence': conf,
                                    'bbox': [x1, y1, x2, y2]
                                })

                                detection_stats['total_detections'] += 1
                                detection_stats['animals_detected'].add(class_name)
                                detection_stats['last_detection_time'] = datetime.now()

                                # Draw bounding boxes only when detection is active
                                color = (0, 255, 0)  # Green for all detections
                                if class_name == "humans":
                                    color = (255, 0, 0)  # Blue for humans
                                    humans_detected = True
                                elif class_name in ["elephant", "tiger", "lion", "bear"]:
                                    color = (0, 0, 255)  # Red for dangerous animals
                                    animals_detected.append(class_name)
                                elif class_name in ["fox", "deer", "monkey"]:
                                    color = (0, 255, 255)  # Yellow for other animals
                                    animals_detected.append(class_name)

                                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)  # Thinner border for speed
                                cv2.putText(frame, f'{class_name} {conf:.2f}',
                                           (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)  # Smaller font

                    # Alert logic - only when detection is active
                    current_time = time.time()
                    if detection_active and detected_objects:
                        # Clear all existing alerts to allow restart
                        current_alerts.clear()

                        # Priority order for dangerous animals
                        dangerous_animals = ["elephant", "tiger", "lion", "bear"]
                        detected_dangerous = [a for a in animals_detected if a.lower() in dangerous_animals]

                        new_alert = None
                        
                        if humans_detected and detected_dangerous:
                            # Only show the most dangerous animal alert when humans are present
                            for animal in dangerous_animals:
                                if animal in detected_dangerous:
                                    new_alert = f"redalert_{animal.lower()}"
                                    break
                        
                        elif detected_dangerous:
                            # Show warning for most dangerous animal
                            for animal in dangerous_animals:
                                if animal in detected_dangerous:
                                    new_alert = f"warning_{animal.lower()}"
                                    break
                        
                        # Show fox alert only if no dangerous animals
                        elif "fox" in [a.lower() for a in animals_detected]:
                            new_alert = "warning_fox"

                        # Check if we should trigger a new alert
                        if new_alert:
                            # Check cooldown for same alert type - reduced cooldown
                            if (new_alert != alert_state['current_alert'] or 
                                current_time - alert_state['last_alert_time'] >= alert_state['alert_cooldown']):
                                
                                current_alerts.append(new_alert)
                                alert_state['current_alert'] = new_alert
                                alert_state['last_alert_time'] = current_time
                                
                                if 'user_id' in session:
                                    animal_type = new_alert.split('_')[-1]
                                    confidences = [obj['confidence'] for obj in detected_objects 
                                                 if obj['class_name'].lower() == animal_type]
                                    max_conf = max(confidences) if confidences else 0.0
                                    log_detection(session['user_id'], animal_type, max_conf, "Pilgrim Route")
                        else:
                            # No alert needed, clear state
                            alert_state['current_alert'] = None

                except Exception as e:
                    print(f"Detection error: {e}")

            # Display only "TTD WILDLIFE MONITORING" in green
            cv2.putText(frame, "TTD WILDLIFE MONITORING", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)  # Smaller font for speed

            ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])  # Reduced quality for speed
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')

        except Exception as e:
            print(f"Frame error: {e}")
            break

    if camera:
        camera.release()

def log_detection(user_id, animal_type, confidence, location):
    try:
        conn = sqlite3.connect('users.db')
        c = conn.cursor()
        c.execute("INSERT INTO detection_logs (user_id, animal_type, confidence, location) VALUES (?, ?, ?, ?)",
                 (user_id, animal_type, confidence, location))
        conn.commit()
        conn.close()
    except Exception as e:
        print(f"DB log error: {e}")

# === Routes ===
@app.route('/toggle_detection', methods=['POST'])
def toggle_detection():
    global detection_active, current_alerts
    detection_active = not detection_active
    # Clear alerts when stopping detection
    if not detection_active:
        current_alerts.clear()
    return jsonify({'detection_active': detection_active})

@app.route('/get_detection_status')
def get_detection_status():
    return jsonify({'detection_active': detection_active})

@app.route('/update_alert_settings', methods=['POST'])
def update_alert_settings():
    global alert_repeat_interval
    data = request.get_json()
    alert_repeat_interval = data.get('repeat_interval', 5)  # Default to 5 seconds
    return jsonify({'repeat_interval': alert_repeat_interval})

@app.route('/optimize_detection', methods=['POST'])
def optimize_detection():
    """Endpoint to optimize detection settings"""
    data = request.get_json()
    speed_mode = data.get('speed_mode', 'balanced')
    
    # You can adjust model settings here based on speed_mode
    # For now, we'll just return success
    return jsonify({'status': 'optimized', 'speed_mode': speed_mode})

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/dashboard')
def dashboard():
    if 'user_id' not in session:
        flash('Please login!', 'error')
        return redirect(url_for('login'))
    conn = sqlite3.connect('users.db')
    c = conn.cursor()
    c.execute('''SELECT animal_type, COUNT(*) as count, MAX(timestamp)
                 FROM detection_logs WHERE user_id = ? GROUP BY animal_type''',
              (session['user_id'],))
    user_stats = c.fetchall()
    conn.close()
    return render_template('dashboard.html', user_stats=user_stats)

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        email = request.form.get('email', '').strip()
        password = request.form.get('password', '').strip()
        if not all([username, email, password]) or len(password) < 6:
            flash('Invalid input!', 'error')
            return render_template('register.html')
        hashed = generate_password_hash(password)
        try:
            conn = sqlite3.connect('users.db')
            c = conn.cursor()
            c.execute("INSERT INTO users (username, email, password) VALUES (?, ?, ?)",
                     (username, email, hashed))
            conn.commit()
            conn.close()
            flash('Registered successfully!', 'success')
            return redirect(url_for('login'))
        except sqlite3.IntegrityError:
            flash('Username or email already exists!', 'error')
    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '').strip()
        if not username or not password:
            flash('Enter credentials!', 'error')
            return render_template('login.html')
        conn = sqlite3.connect('users.db')
        c = conn.cursor()
        c.execute("SELECT * FROM users WHERE username = ?", (username,))
        user = c.fetchone()
        conn.close()
        if user and check_password_hash(user[3], password):
            session['user_id'] = user[0]
            session['username'] = user[1]
            flash(f'Welcome, {user[1]}!', 'success')
            return redirect(url_for('dashboard'))
        flash('Invalid login!', 'error')
    return render_template('login.html')

@app.route('/detection')
def detection():
    if 'user_id' not in session:
        flash('Login required!', 'error')
        return redirect(url_for('login'))
    return render_template('detection.html')

@app.route('/video_feed')
def video_feed():
    if 'user_id' not in session:
        return "Unauthorized", 401
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/get_alerts')
def get_alerts():
    if 'user_id' not in session:
        return jsonify({'error': 'Unauthorized'}), 401
    
    # Only return alerts if detection is active
    global detection_active, current_alerts
    if not detection_active:
        return jsonify({
            'alerts': [],
            'alert_files': [],
            'repeat_interval': alert_repeat_interval
        })
    
    alerts = [alert_messages.get(alert, "") for alert in current_alerts]
    return jsonify({
        'alerts': alerts,
        'alert_files': current_alerts,
        'repeat_interval': alert_repeat_interval
    })

@app.route('/get_stats')
def get_stats():
    if 'user_id' not in session:
        return jsonify({'error': 'Unauthorized'}), 401
    return jsonify({
        'total_detections': detection_stats['total_detections'],
        'animals_detected': list(detection_stats['animals_detected']),
        'last_detection_time': detection_stats['last_detection_time'].strftime('%Y-%m-%d %H:%M:%S') 
                               if detection_stats['last_detection_time'] else 'None'
    })

@app.route('/about_ttd')
def about_ttd():
    return render_template('about_ttd.html')

@app.route('/safety_guidelines')
def safety_guidelines():
    return render_template('safety_guidelines.html')

@app.route('/analytics')
def analytics():
    if 'user_id' not in session:
        flash('Login required!', 'error')
        return redirect(url_for('login'))
    conn = sqlite3.connect('users.db')
    c = conn.cursor()
    c.execute('''SELECT animal_type, COUNT(*) as count, MAX(timestamp)
                 FROM detection_logs WHERE user_id = ? GROUP BY animal_type''',
              (session['user_id'],))
    user_stats = c.fetchall()
    conn.close()
    return render_template('analytics.html', user_stats=user_stats)

@app.route('/logout')
def logout():
    session.clear()
    flash('Logged out!', 'success')
    return redirect(url_for('index'))

if __name__ == '__main__':
    app.run(debug=False, threaded=True)  # Added threaded for better performance