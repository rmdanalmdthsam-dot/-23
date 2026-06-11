from flask import Flask, request, jsonify, render_template_string, Response
import cv2
import numpy as np
import os
import socket
from datetime import datetime
import base64
import json

app = Flask(__name__)
port = 5000

# ========== DATA STORAGE ==========
unlock_logs = []
stored_faces_dir = "stored_faces"
os.makedirs(stored_faces_dir, exist_ok=True)

# ========== COLORS ==========
GREEN = '\033[92m'
YELLOW = '\033[93m'
BLUE = '\033[94m'
CYAN = '\033[96m'
RED = '\033[91m'
RESET = '\033[0m'

def print_banner():
    banner = f"""
{CYAN}╔════════════════════════════════════════════════════════════════════╗
║           COMPANY BIOMETRIC SYSTEM - COMPLETE v5.0                  ║
║          Face Registration | Access Control | Live Camera           ║
╚════════════════════════════════════════════════════════════════════╝{RESET}
    """
    print(banner)

# ========== FACE RECOGNITION CLASS ==========
class FaceSystem:
    def __init__(self):
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        self.known_faces = {}
        self.load_faces()
    
    def load_faces(self):
        """Load all saved faces from disk"""
        self.known_faces = {}
        for filename in os.listdir(stored_faces_dir):
            if filename.endswith(('.jpg', '.png', '.jpeg')):
                name = os.path.splitext(filename)[0]
                path = os.path.join(stored_faces_dir, filename)
                img = cv2.imread(path)
                if img is not None:
                    self.known_faces[name] = img
                    print(f"{GREEN}[+] Loaded: {name}{RESET}")
        print(f"{YELLOW}[*] Total faces: {len(self.known_faces)}{RESET}")
    
    def get_face_region(self, frame):
        """Detect face in frame"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, 1.3, 5)
        if len(faces) > 0:
            x, y, w, h = max(faces, key=lambda r: r[2] * r[3])
            margin = 30
            x = max(0, x - margin)
            y = max(0, y - margin)
            w = min(frame.shape[1] - x, w + 2*margin)
            h = min(frame.shape[0] - y, h + 2*margin)
            return frame[y:y+h, x:x+w], (x, y, w, h)
        return None, None
    
    def compare_faces(self, face1, face2):
        """Compare two faces using histogram"""
        if face1 is None or face2 is None:
            return False
        f1 = cv2.resize(face1, (100, 100))
        f2 = cv2.resize(face2, (100, 100))
        hist1 = cv2.calcHist([f1], [0, 1, 2], None, [8, 8, 8], [0, 256, 0, 256, 0, 256])
        hist2 = cv2.calcHist([f2], [0, 1, 2], None, [8, 8, 8], [0, 256, 0, 256, 0, 256])
        cv2.normalize(hist1, hist1)
        cv2.normalize(hist2, hist2)
        score = cv2.compareHist(hist1, hist2, cv2.HISTCMP_CORREL)
        return score > 0.5, score
    
    def save_face_from_phone(self, name, image_b64):
        """Save face from phone camera"""
        try:
            if ',' in image_b64:
                image_b64 = image_b64.split(',')[1]
            missing = len(image_b64) % 4
            if missing:
                image_b64 += '=' * (4 - missing)
            img_bytes = base64.b64decode(image_b64)
            nparr = np.frombuffer(img_bytes, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            if img is None:
                return False
            path = os.path.join(stored_faces_dir, f"{name}.jpg")
            cv2.imwrite(path, img)
            self.load_faces()
            return True
        except Exception as e:
            print(f"{RED}[!] Error: {e}{RESET}")
            return False
    
    def register_face_pc(self, name):
        """Register face using PC camera"""
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            return False
        
        faces = []
        print(f"{BLUE}[*] Look at camera. Press SPACE to capture, ESC to cancel{RESET}")
        
        while len(faces) < 5:
            ret, frame = cap.read()
            if not ret:
                break
            
            face, rect = self.get_face_region(frame)
            if rect:
                x, y, w, h = rect
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                cv2.putText(frame, f"Captured: {len(faces)}/5", (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            cv2.putText(frame, f"Registering: {name}", (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.imshow('Face Registration', frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == 27:
                break
            elif key == 32 and face is not None:
                faces.append(face)
                print(f"{GREEN}[+] Captured {len(faces)}/5{RESET}")
        
        cv2.destroyAllWindows()
        cap.release()
        
        if len(faces) >= 3:
            avg = np.mean([cv2.resize(f, (100, 100)) for f in faces], axis=0).astype(np.uint8)
            cv2.imwrite(os.path.join(stored_faces_dir, f"{name}.jpg"), avg)
            self.load_faces()
            return True
        return False
    
    def verify_face(self):
        """Verify face using PC camera"""
        if not self.known_faces:
            return None
        
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            return None
        
        test_faces = []
        print(f"{BLUE}[*] Verifying face... Look at camera{RESET}")
        
        for i in range(30):
            ret, frame = cap.read()
            if not ret:
                continue
            
            face, rect = self.get_face_region(frame)
            if rect:
                x, y, w, h = rect
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            
            cv2.putText(frame, f"Analyzing: {i+1}/30", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.imshow('Face Verification', frame)
            cv2.waitKey(50)
            
            if face is not None:
                test_faces.append(face)
        
        cv2.destroyAllWindows()
        cap.release()
        
        if not test_faces:
            return None
        
        best_match = None
        best_score = 0
        
        for name, stored in self.known_faces.items():
            matches = 0
            for tf in test_faces:
                is_match, score = self.compare_faces(stored, tf)
                if is_match:
                    matches += 1
            score = matches / len(test_faces)
            if score > best_score and score > 0.4:
                best_score = score
                best_match = name
        
        return best_match

face_system = FaceSystem()

# ========== HTML TEMPLATES ==========

# Main Dashboard Page
DASHBOARD_PAGE = '''
<!DOCTYPE html>
<html>
<head>
    <title>Company Biometric System</title>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body { font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); min-height: 100vh; padding: 20px; }
        .container { max-width: 1200px; margin: 0 auto; }
        .header { text-align: center; color: white; margin-bottom: 30px; }
        .header h1 { font-size: 2.5em; margin-bottom: 10px; }
        .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(350px, 1fr)); gap: 20px; margin-bottom: 20px; }
        .card { background: white; border-radius: 15px; padding: 20px; box-shadow: 0 10px 30px rgba(0,0,0,0.2); }
        .card h2 { color: #667eea; margin-bottom: 15px; border-bottom: 2px solid #eee; padding-bottom: 10px; }
        .btn { width: 100%; padding: 15px; border: none; border-radius: 10px; font-size: 16px; font-weight: bold; cursor: pointer; margin: 5px 0; transition: transform 0.2s; }
        .btn:hover { transform: scale(1.02); }
        .btn-primary { background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; }
        .btn-danger { background: #dc3545; color: white; }
        .btn-success { background: #28a745; color: white; }
        .user-list { list-style: none; max-height: 250px; overflow-y: auto; }
        .user-list li { padding: 10px; border-bottom: 1px solid #eee; display: flex; justify-content: space-between; align-items: center; }
        .delete-btn { background: #dc3545; color: white; border: none; padding: 5px 15px; border-radius: 5px; cursor: pointer; }
        .log-list { max-height: 250px; overflow-y: auto; }
        .log-list li { padding: 8px; border-bottom: 1px solid #eee; font-family: monospace; font-size: 12px; }
        .cam-preview { width: 100%; max-height: 300px; background: #000; border-radius: 10px; overflow: hidden; margin-top: 10px; }
        .cam-preview img { width: 100%; height: auto; }
        .stat-number { font-size: 2.5em; font-weight: bold; color: #667eea; text-align: center; }
        @media (max-width: 768px) { .grid { grid-template-columns: 1fr; } }
    </style>
    <script>
        function unlockDoor() {
            fetch('/unlock').then(r=>r.json()).then(d=>{
                alert(d.status=='success' ? '✅ '+d.message : '❌ '+d.message);
                if(d.status=='success') location.reload();
            });
        }
        function deleteUser(name) {
            if(confirm('Delete user ' + name + '?')) {
                fetch('/delete_user', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({name: name})
                }).then(r=>r.json()).then(d=>{
                    alert(d.message);
                    if(d.status=='success') location.reload();
                });
            }
        }
    </script>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🏢 Company Biometric System</h1>
            <p>Face Recognition Access Control</p>
        </div>
        
        <div class="grid">
            <div class="card">
                <h2>📊 System Status</h2>
                <div class="stat-number">{{ faces_count }}</div>
                <div style="text-align:center">Registered Employees</div>
                <div style="margin-top:15px"><strong>Server IP:</strong> {{ ip }}:{{ port }}</div>
                <div style="margin-top:5px"><strong>Status:</strong> <span style="color:#28a745;">● ONLINE</span></div>
            </div>
            
            <div class="card">
                <h2>👥 Registered Employees</h2>
                <ul class="user-list">
                    {% for user in users %}
                    <li>{{ user }} <button class="delete-btn" onclick="deleteUser('{{ user }}')">Delete</button></li>
                    {% endfor %}
                    {% if not users %}<li>No registered employees</li>{% endif %}
                </ul>
                <div style="margin-top:15px">
                    <a href="/enroll_phone" style="display:block; text-align:center; background:#28a745; color:white; padding:12px; border-radius:8px; text-decoration:none; margin-bottom:10px;">📱 Register from Phone</a>
                    <a href="/enroll_pc" style="display:block; text-align:center; background:#667eea; color:white; padding:12px; border-radius:8px; text-decoration:none;">💻 Register from PC</a>
                </div>
            </div>
            
            <div class="card">
                <h2>🚪 Door Access</h2>
                <button class="btn btn-primary" onclick="unlockDoor()" style="height:60px; font-size:18px;">🔓 UNLOCK DOOR</button>
                <div style="margin-top:15px; text-align:center; color:#666;">
                    <small>Face verification required before unlocking</small>
                </div>
            </div>
        </div>
        
        <div class="grid">
            <div class="card">
                <h2>📸 Live Camera Feed</h2>
                <div class="cam-preview"><img src="/video_feed" alt="Camera Feed"></div>
            </div>
            
            <div class="card">
                <h2>📋 Access Log</h2>
                <ul class="log-list">
                    {% for log in logs %}
                    <li>{{ log }}</li>
                    {% endfor %}
                    {% if not logs %}<li>No activity yet</li>{% endif %}
                </ul>
            </div>
        </div>
    </div>
</body>
</html>
'''

# Phone Registration Page
PHONE_REGISTER_PAGE = '''
<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0, user-scalable=yes">
    <title>Employee Registration - Face Enrollment</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body { font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); min-height: 100vh; padding: 15px; }
        .container { max-width: 500px; margin: 0 auto; background: white; border-radius: 25px; padding: 25px; box-shadow: 0 20px 60px rgba(0,0,0,0.3); }
        h2 { text-align: center; color: #667eea; margin-bottom: 20px; }
        input { width: 100%; padding: 15px; margin: 10px 0; border: 2px solid #e0e0e0; border-radius: 12px; font-size: 16px; text-align: center; }
        .camera-box { position: relative; margin: 20px 0; background: #000; border-radius: 15px; overflow: hidden; min-height: 300px; display: flex; align-items: center; justify-content: center; }
        video { width: 100%; display: block; }
        button { width: 100%; padding: 15px; border: none; border-radius: 12px; font-size: 18px; font-weight: bold; cursor: pointer; margin: 8px 0; transition: transform 0.2s; }
        button:hover { transform: scale(1.02); }
        .btn-capture { background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; }
        .btn-capture:disabled { opacity: 0.5; transform: none; }
        .btn-save { background: #28a745; color: white; }
        .preview-area { display: flex; flex-wrap: wrap; justify-content: center; gap: 10px; margin: 15px 0; }
        .preview-img { width: 70px; height: 70px; border-radius: 50%; object-fit: cover; border: 3px solid #667eea; }
        .status { padding: 12px; border-radius: 10px; margin: 10px 0; text-align: center; font-size: 14px; }
        .status-success { background: #d4edda; color: #155724; }
        .status-error { background: #f8d7da; color: #721c24; }
        .status-info { background: #d1ecf1; color: #0c5460; }
        .progress-bar-container { height: 8px; background: #e0e0e0; border-radius: 4px; overflow: hidden; margin: 10px 0; }
        .progress-fill { height: 100%; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); width: 0%; transition: width 0.3s; }
        .counter { text-align: center; font-weight: bold; color: #667eea; margin: 5px 0; }
        canvas { display: none; }
    </style>
</head>
<body>
    <div class="container">
        <h2>📝 Employee Registration</h2>
        
        <input type="text" id="userName" placeholder="Employee Name / ID" autocomplete="off">
        
        <div class="camera-box">
            <video id="video" autoplay playsinline></video>
        </div>
        <canvas id="canvas"></canvas>
        
        <div class="progress-bar-container">
            <div class="progress-fill" id="progressFill"></div>
        </div>
        <div class="counter" id="counter">0 / 3</div>
        
        <div class="preview-area" id="previewArea"></div>
        
        <button class="btn-capture" id="captureBtn" disabled>📸 Capture Face</button>
        <button class="btn-save" id="saveBtn" style="display:none;">💾 Save Employee</button>
        <div id="statusMsg" class="status status-info">⏳ Initializing camera...</div>
    </div>

    <script>
        const video = document.getElementById('video');
        const canvas = document.getElementById('canvas');
        const captureBtn = document.getElementById('captureBtn');
        const saveBtn = document.getElementById('saveBtn');
        const statusDiv = document.getElementById('statusMsg');
        const previewArea = document.getElementById('previewArea');
        const progressFill = document.getElementById('progressFill');
        const counterSpan = document.getElementById('counter');
        const userNameInput = document.getElementById('userName');
        
        let capturedImages = [];
        let mediaStream = null;
        
        async function initCamera() {
            try {
                statusDiv.innerHTML = '📷 Requesting camera access...';
                statusDiv.className = 'status status-info';
                
                const constraints = { video: { width: { ideal: 720 }, height: { ideal: 720 }, facingMode: "user" } };
                mediaStream = await navigator.mediaDevices.getUserMedia(constraints);
                video.srcObject = mediaStream;
                captureBtn.disabled = false;
                statusDiv.innerHTML = '✅ Camera ready! Enter name and capture 3 faces';
                statusDiv.className = 'status status-success';
            } catch(error) {
                console.error('Camera error:', error);
                if(error.name === 'NotAllowedError') {
                    statusDiv.innerHTML = '❌ Camera permission denied. Please allow and refresh.';
                } else if(error.name === 'NotFoundError') {
                    statusDiv.innerHTML = '❌ No camera found on this device.';
                } else {
                    statusDiv.innerHTML = '❌ Camera error: ' + error.message;
                }
                statusDiv.className = 'status status-error';
                captureBtn.disabled = true;
            }
        }
        
        function captureFace() {
            if(capturedImages.length >= 3) return;
            
            const ctx = canvas.getContext('2d');
            canvas.width = video.videoWidth;
            canvas.height = video.videoHeight;
            ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
            
            const imageData = canvas.toDataURL('image/jpeg', 0.8);
            capturedImages.push(imageData);
            
            const img = document.createElement('img');
            img.src = imageData;
            img.className = 'preview-img';
            previewArea.appendChild(img);
            
            const percent = (capturedImages.length / 3) * 100;
            progressFill.style.width = percent + '%';
            counterSpan.innerText = capturedImages.length + ' / 3';
            
            if(capturedImages.length === 3) {
                captureBtn.style.display = 'none';
                saveBtn.style.display = 'block';
                statusDiv.innerHTML = '✅ 3 faces captured! Click Save to complete registration';
                statusDiv.className = 'status status-success';
            } else {
                statusDiv.innerHTML = `✅ Captured ${capturedImages.length}/3 faces`;
                statusDiv.className = 'status status-success';
            }
        }
        
        async function saveToServer() {
            const userName = userNameInput.value.trim();
            if(!userName) {
                statusDiv.innerHTML = '❌ Please enter employee name';
                statusDiv.className = 'status status-error';
                userNameInput.focus();
                return;
            }
            if(capturedImages.length < 3) {
                statusDiv.innerHTML = '❌ Please capture 3 faces first';
                statusDiv.className = 'status status-error';
                return;
            }
            
            statusDiv.innerHTML = '📤 Saving to server...';
            statusDiv.className = 'status status-info';
            saveBtn.disabled = true;
            
            try {
                const response = await fetch('/register_from_phone', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ name: userName, image: capturedImages[0] })
                });
                const result = await response.json();
                
                if(result.status === 'success') {
                    statusDiv.innerHTML = '✅ Employee registered successfully! Redirecting...';
                    statusDiv.className = 'status status-success';
                    setTimeout(() => window.location.href = '/', 1500);
                } else {
                    statusDiv.innerHTML = '❌ Registration failed: ' + (result.message || 'Unknown error');
                    statusDiv.className = 'status status-error';
                    saveBtn.disabled = false;
                }
            } catch(error) {
                statusDiv.innerHTML = '❌ Connection error: ' + error.message;
                statusDiv.className = 'status status-error';
                saveBtn.disabled = false;
            }
        }
        
        captureBtn.onclick = captureFace;
        saveBtn.onclick = saveToServer;
        
        userNameInput.addEventListener('keypress', function(e) {
            if(e.key === 'Enter' && captureBtn.disabled === false && capturedImages.length < 3) {
                captureFace();
            }
        });
        
        if (navigator.mediaDevices && navigator.mediaDevices.getUserMedia) {
            initCamera();
        } else {
            statusDiv.innerHTML = '❌ Browser does not support camera. Please use Chrome.';
            statusDiv.className = 'status status-error';
        }
        
        window.addEventListener('beforeunload', function() {
            if(mediaStream) {
                mediaStream.getTracks().forEach(track => track.stop());
            }
        });
    </script>
</body>
</html>
'''

# PC Registration Page
PC_REGISTER_PAGE = '''
<!DOCTYPE html>
<html>
<head>
    <title>PC Registration</title>
    <meta charset="UTF-8">
    <style>
        body { font-family: Arial; text-align: center; padding: 50px; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); min-height: 100vh; }
        .container { max-width: 500px; margin: 0 auto; background: white; border-radius: 20px; padding: 30px; }
        input, button { width: 100%; padding: 12px; margin: 10px 0; border-radius: 8px; font-size: 16px; }
        input { border: 1px solid #ddd; }
        button { background: #28a745; color: white; border: none; cursor: pointer; }
        a { display: block; margin-top: 20px; color: #667eea; }
    </style>
</head>
<body>
    <div class="container">
        <h2>💻 Register from PC Camera</h2>
        <form action="/register_pc">
            <input type="text" name="name" placeholder="Employee Name" required>
            <button type="submit">Start Camera Registration</button>
        </form>
        <a href="/">← Back to Dashboard</a>
    </div>
</body>
</html>
'''

# ========== ROUTES ==========
@app.route('/')
def index():
    return render_template_string(DASHBOARD_PAGE,
        faces_count=len(face_system.known_faces),
        users=list(face_system.known_faces.keys()),
        logs=unlock_logs[-15:],
        ip=get_ip(),
        port=port)

@app.route('/enroll_phone')
def enroll_phone():
    return render_template_string(PHONE_REGISTER_PAGE)

@app.route('/enroll_pc')
def enroll_pc():
    return render_template_string(PC_REGISTER_PAGE)

@app.route('/register_from_phone', methods=['POST'])
def register_from_phone():
    try:
        data = request.get_json()
        name = data.get('name', '')
        image = data.get('image', '')
        if not name or not image:
            return jsonify({'status': 'failed', 'message': 'Missing data'})
        success = face_system.save_face_from_phone(name, image)
        if success:
            unlock_logs.append(f"📝 {datetime.now().strftime('%H:%M:%S')} - New employee: {name}")
            print(f"{GREEN}[+] New employee registered: {name}{RESET}")
            return jsonify({'status': 'success', 'user': name})
        return jsonify({'status': 'failed', 'message': 'Invalid image format'})
    except Exception as e:
        return jsonify({'status': 'failed', 'message': str(e)})

@app.route('/register_pc')
def register_pc():
    name = request.args.get('name', '')
    if not name:
        return 'No name provided'
    success = face_system.register_face_pc(name)
    if success:
        unlock_logs.append(f"📝 {datetime.now().strftime('%H:%M:%S')} - New employee: {name} (PC)")
        return f'<h1>✅ Employee {name} registered!</h1><a href="/">Back to Dashboard</a>'
    return f'<h1>❌ Registration failed</h1><a href="/enroll_pc">Try again</a>'

@app.route('/unlock')
def unlock():
    user = face_system.verify_face()
    if user:
        unlock_logs.append(f"✅ {datetime.now().strftime('%H:%M:%S')} - {user} unlocked door")
        return jsonify({'status': 'success', 'user': user, 'message': f'Welcome {user}'})
    else:
        unlock_logs.append(f"❌ {datetime.now().strftime('%H:%M:%S')} - Unknown face - Access denied")
        return jsonify({'status': 'failed', 'message': 'Access denied'})

@app.route('/delete_user', methods=['POST'])
def delete_user():
    data = request.get_json()
    name = data.get('name', '')
    path = os.path.join(stored_faces_dir, f"{name}.jpg")
    if os.path.exists(path):
        os.remove(path)
        face_system.load_faces()
        unlock_logs.append(f"🗑️ {datetime.now().strftime('%H:%M:%S')} - Employee deleted: {name}")
        return jsonify({'status': 'success', 'message': f'{name} deleted'})
    return jsonify({'status': 'failed', 'message': 'User not found'})

@app.route('/video_feed')
def video_feed():
    def generate():
        cap = cv2.VideoCapture(0)
        while True:
            success, frame = cap.read()
            if not success:
                break
            _, buffer = cv2.imencode('.jpg', frame)
            yield (b'--frame\r\n' b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
        cap.release()
    return Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame')

def get_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except:
        return "127.0.0.1"

def main():
    print_banner()
    ip = get_ip()
    
    print(f"\n{GREEN}{'='*60}{RESET}")
    print(f"{CYAN}🏢 COMPANY BIOMETRIC SYSTEM - READY{RESET}")
    print(f"{GREEN}{'='*60}{RESET}")
    print(f"{YELLOW}📡 Server IP: {ip}{RESET}")
    print(f"{YELLOW}🔌 Port: {port}{RESET}")
    print(f"{GREEN}{'='*60}{RESET}")
    print(f"\n{BLUE}📱 Employee Registration (Phone):{RESET}")
    print(f"   {YELLOW}http://{ip}:{port}/enroll_phone{RESET}")
    print(f"\n{BLUE}💻 Employee Registration (PC):{RESET}")
    print(f"   {YELLOW}http://{ip}:{port}/enroll_pc{RESET}")
    print(f"\n{BLUE}📊 Dashboard & Unlock:{RESET}")
    print(f"   {YELLOW}http://{ip}:{port}{RESET}")
    print(f"{GREEN}{'='*60}{RESET}")
    print(f"\n{CYAN}💡 Instructions for Phone Registration:{RESET}")
    print(f"   1. Open {YELLOW}Google Chrome{RESET} on your phone")
    print(f"   2. Go to {YELLOW}http://{ip}:{port}/enroll_phone{RESET}")
    print(f"   3. Click {YELLOW}Allow{RESET} when camera permission pops up")
    print(f"   4. Enter employee name and capture 3 faces")
    print(f"   5. Click Save - employee will appear on dashboard")
    print(f"{GREEN}{'='*60}{RESET}")
    
    app.run(host='0.0.0.0', port=port, debug=False, threaded=True)

if __name__ == "__main__":
    main()