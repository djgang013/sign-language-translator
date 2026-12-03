import os
import sys
import base64
from io import BytesIO
from PIL import Image, ImageOps
import cv2
import numpy as np
from flask import Flask, request, jsonify, render_template_string

# Import TensorFlow with error handling
try:
    import tensorflow as tf
    print(f"TensorFlow {tf.__version__} loaded")
except ImportError:
    print('ERROR: TensorFlow not installed')
    sys.exit(1)

# Import MediaPipe with fallback
try:
    import mediapipe as mp
    MP_AVAILABLE = True
    print("MediaPipe available")
except ImportError:
    MP_AVAILABLE = False
    print("MediaPipe not available")

# EXACT SAME CONSTANTS FROM opencv_demo.py
MODEL_PATH = 'cnn_sign_language_model_finetuned.keras'
MIN_CONFIDENCE = 0.5
HAND_PADDING = 0.35
DEFAULT_LABELS_24 = ['A','B','C','D','E','F','G','H','I','K','L','M','N','O','P','Q','R','S','T','U','V','W','X','Y']

# Global variables
app = Flask(__name__)
model = None
hands = None
target_size = None
labels = None

def load_labels(num_classes: int):
    """Exact same function from opencv_demo.py"""
    if num_classes == 24:
        return DEFAULT_LABELS_24
    return [str(i) for i in range(num_classes)]

def preprocess_roi(bgr: np.ndarray, size: int):
    """Exact same function from opencv_demo.py - simplified"""
    # Convert to grayscale
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, (size, size), interpolation=cv2.INTER_AREA)
    arr = g[..., None]  # Add channel dimension
    return (arr.astype('float32') / 255.0)

def detect_hand_bbox(frame_rgb, hands, w, h, padding=HAND_PADDING):
    """Exact same function from opencv_demo.py"""
    result = hands.process(frame_rgb)
    if not result.multi_hand_landmarks:
        return None
    lm = result.multi_hand_landmarks[0]
    xs = [p.x for p in lm.landmark]
    ys = [p.y for p in lm.landmark]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    dx = (max_x - min_x) * padding
    dy = (max_y - min_y) * padding
    min_x = max(0.0, min_x - dx)
    max_x = min(1.0, max_x + dx)
    min_y = max(0.0, min_y - dy)
    max_y = min(1.0, max_y + dy)
    return int(min_x * w), int(min_y * h), int(max_x * w), int(max_y * h)

def initialize_app():
    """Initialize exactly like opencv_demo.py main()"""
    global model, hands, target_size, labels
    
    print("🚀 Initializing Sign Language Recognition...")
    
    # Check model file
    if not os.path.exists(MODEL_PATH):
        print(f'ERROR: Model file not found: {MODEL_PATH}')
        return False
    
    # Load model
    print(f'Loading model: {MODEL_PATH}')
    try:
        model = tf.keras.models.load_model(MODEL_PATH)
        print("✅ Model loaded successfully")
    except Exception as e:
        print(f"❌ Model loading failed: {e}")
        return False
    
    # Get model info (same as opencv_demo.py)
    in_shape = model.inputs[0].shape
    if len(in_shape) != 4:
        print('ERROR: Unexpected input shape:', in_shape)
        return False
    
    _, H, W, C = in_shape
    target_size = int(min(H, W))
    num_classes = int(model.outputs[0].shape[-1])
    labels = load_labels(num_classes)
    print(f'Model info: {num_classes} classes -> {labels}')
    print(f'Target size: {target_size}x{target_size}')
    
    # Setup MediaPipe (same as opencv_demo.py)
    if MP_AVAILABLE:
        mp_hands = mp.solutions.hands
        hands = mp_hands.Hands(
            static_image_mode=False, 
            max_num_hands=1,
            min_detection_confidence=0.5, 
            min_tracking_confidence=0.5
        )
        print('✅ MediaPipe initialized')
        return True
    else:
        print('❌ MediaPipe not available')
        return False

def predict_from_image(image_data, mirror=True):
    """Run hand detection and static-letter prediction on an image."""
    try:
        # Decode base64 image
        if 'data:image' in image_data:
            image_data = image_data.split(',')[1]
        
        image_bytes = base64.b64decode(image_data)
        with Image.open(BytesIO(image_bytes)) as image:
            image = ImageOps.exif_transpose(image).convert('RGB')
            frame = np.array(image)
        
        # Convert RGB to BGR for OpenCV (same as opencv_demo.py)
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        
        if mirror:
            frame = cv2.flip(frame, 1)
        
        h0, w0 = frame.shape[:2]
        
        # Convert to RGB for MediaPipe (same as opencv_demo.py)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        bbox = detect_hand_bbox(rgb, hands, w0, h0, padding=HAND_PADDING)
        
        if bbox:
            x1, y1, x2, y2 = bbox
            x1 = max(0, x1)
            y1 = max(0, y1) 
            x2 = min(w0, x2)
            y2 = min(h0, y2)
            
            if x2 > x1 and y2 > y1:
                # Extract ROI and preprocess (exact same as opencv_demo.py)
                roi = frame[y1:y2, x1:x2]
                proc = preprocess_roi(roi, target_size)
                batch = np.expand_dims(proc, 0)
                
                # Predict (same as opencv_demo.py)
                probs = model.predict(batch, verbose=0)[0]
                pred_idx = int(np.argmax(probs))
                confidence = float(probs[pred_idx])
                
                # Get top 3 predictions for display
                top3_indices = np.argsort(probs)[-3:][::-1]
                top3_predictions = [
                    {
                        "letter": labels[i] if i < len(labels) else str(i),
                        "confidence": float(probs[i])
                    }
                    for i in top3_indices
                ]
                
                return {
                    "success": True,
                    "prediction": labels[pred_idx] if pred_idx < len(labels) else str(pred_idx),
                    "confidence": confidence,
                    "top3": top3_predictions,
                    "bbox": [x1, y1, x2, y2],
                    "meets_confidence": confidence >= MIN_CONFIDENCE
                }
            else:
                return {"error": "Invalid bounding box"}
        else:
            return {"error": "No hand detected"}
            
    except Exception as e:
        return {"error": f"Processing failed: {str(e)}"}

# Simple HTML template
HTML_TEMPLATE = '''
<!DOCTYPE html>
<html>
<head>
    <title>ASL Recognition</title>
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <style>
        :root {
            color-scheme: light;
            font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
            color: #172033;
            background: #f4f6f9;
            font-synthesis: none;
            text-rendering: optimizeLegibility;
            --muted: #647084;
            --border: #e2e7ef;
            --blue: #3156a6;
            --blue-dark: #244483;
        }
        * { box-sizing: border-box; }
        body { margin: 0; min-height: 100vh; background: #f4f6f9; }
        .container { width: min(1120px, calc(100% - 40px)); margin: 0 auto; padding: 32px 0 24px; }
        .topbar { display: flex; align-items: center; justify-content: space-between; padding-bottom: 28px; border-bottom: 1px solid var(--border); }
        .brand { display: flex; align-items: center; gap: 12px; color: #172033; font-size: 14px; font-weight: 700; letter-spacing: .01em; }
        .brand-mark { display: grid; width: 38px; height: 38px; place-items: center; border-radius: 10px; background: #e8eefb; color: var(--blue); font-size: 12px; letter-spacing: .04em; }
        .product-label { color: var(--muted); font-size: 13px; font-weight: 500; }
        .intro { padding: 36px 0 28px; }
        .eyebrow { margin: 0 0 10px; color: var(--blue); font-size: 11px; font-weight: 700; letter-spacing: .12em; text-transform: uppercase; }
        h1 { margin: 0; color: #172033; font-size: clamp(28px, 4vw, 38px); font-weight: 650; letter-spacing: -.04em; line-height: 1.15; }
        .intro-copy { max-width: 630px; margin: 12px 0 0; color: var(--muted); font-size: 15px; line-height: 1.65; }
        .main-grid { display: grid; grid-template-columns: minmax(0, 1.55fr) minmax(290px, .85fr); gap: 20px; align-items: start; }
        .video-section, .results-panel { min-width: 0; padding: 22px; border: 1px solid var(--border); border-radius: 12px; background: #fff; box-shadow: 0 2px 8px rgba(22, 34, 55, .035); }
        .section-heading { margin: 0; color: #172033; font-size: 16px; font-weight: 650; }
        .section-copy { margin: 6px 0 18px; color: var(--muted); font-size: 13px; line-height: 1.5; }
        video, #photoPreview { display: block; width: min(100%, 460px); aspect-ratio: 4 / 3; max-height: 345px; margin: 0 auto; object-fit: contain; border: 1px solid #202b3d; border-radius: 9px; background: #111827; }
        video { transform: scaleX(-1); }
        #photoPreview { display: none; border-color: var(--border); background: #f1f3f6; }
        canvas { display: none; }
        .controls { display: flex; gap: 9px; margin: 14px 0 0; }
        button { min-height: 42px; padding: 0 16px; border: 1px solid transparent; border-radius: 7px; cursor: pointer; font: inherit; font-size: 13px; font-weight: 650; transition: background .15s ease, border-color .15s ease, color .15s ease; }
        button:focus-visible, input:focus-visible { outline: 3px solid rgba(49, 86, 166, .25); outline-offset: 2px; }
        button:disabled { cursor: not-allowed; opacity: .48; }
        .start-btn { background: var(--blue); color: #fff; }
        .start-btn:hover:not(:disabled) { background: var(--blue-dark); }
        .stop-btn { border-color: #d7dce5; background: #fff; color: #344054; }
        .stop-btn:hover { background: #f5f6f8; }
        .upload-controls { display: grid; grid-template-columns: minmax(0, 1fr) auto; gap: 8px 12px; align-items: center; margin-top: 18px; padding-top: 17px; border-top: 1px solid var(--border); }
        .upload-controls label { color: #344054; font-size: 13px; font-weight: 600; }
        .upload-controls input { grid-column: 1; min-width: 0; max-width: 100%; color: var(--muted); font: inherit; font-size: 12px; }
        .upload-controls input::file-selector-button { margin-right: 10px; padding: 8px 10px; border: 1px solid #d7dce5; border-radius: 6px; background: #fff; color: #344054; cursor: pointer; font: inherit; font-size: 12px; font-weight: 600; }
        #analyzePhotoBtn { grid-column: 2; grid-row: 1 / span 2; }
        .results-panel { min-height: 260px; }
        .results-header { display: flex; align-items: center; justify-content: space-between; gap: 12px; padding-bottom: 16px; border-bottom: 1px solid var(--border); }
        .status { color: var(--muted); font-size: 12px; line-height: 1.5; text-align: right; }
        .prediction-display { margin: 20px 0; padding: 22px; border: 1px solid #e4eaf5; border-radius: 9px; background: #f7f9fd; text-align: center; }
        .result-label { color: var(--muted); font-size: 11px; font-weight: 700; letter-spacing: .1em; text-transform: uppercase; }
        .current-letter { margin: 5px 0 0; color: #172033; font-size: 76px; font-weight: 650; letter-spacing: -.06em; line-height: 1.1; }
        .confidence { margin-top: 6px; color: var(--muted); font-size: 14px; font-weight: 600; }
        .confidence.good { color: #18764b; }
        .confidence.poor { color: #a45b18; }
        .top3 { margin-top: 22px; }
        .top3 h4 { margin: 0 0 10px; color: #344054; font-size: 13px; font-weight: 650; }
        .pred-item { display: flex; justify-content: space-between; padding: 11px 12px; margin-top: 6px; border: 1px solid var(--border); border-radius: 7px; background: #fff; color: #344054; font-size: 13px; }
        .pred-item.rank-1 { border-color: #cbd7ef; background: #f7f9fd; }
        .pred-item span:last-child { color: var(--muted); font-variant-numeric: tabular-nums; }
        .error, .no-hand { margin-top: 16px; padding: 12px 13px; border: 1px solid #f1d0cc; border-radius: 7px; background: #fff7f6; color: #9d3328; font-size: 13px; line-height: 1.5; }
        .no-hand { border-color: #f0dfc2; background: #fffaf1; color: #825416; }
        .guidance { display: flex; justify-content: space-between; gap: 16px; margin-top: 16px; padding: 15px 2px 0; border-top: 1px solid var(--border); color: var(--muted); font-size: 12px; line-height: 1.5; }
        .guidance strong { color: #344054; font-weight: 650; }
        @media (max-width: 760px) {
            .container { width: min(100% - 28px, 600px); padding-top: 20px; }
            .topbar { padding-bottom: 20px; }
            .intro { padding: 28px 0 22px; }
            .main-grid { grid-template-columns: 1fr; }
            .video-section, .results-panel { padding: 17px; }
        }
        @media (max-width: 430px) {
            .product-label { max-width: 125px; text-align: right; }
            .upload-controls { grid-template-columns: 1fr; }
            #analyzePhotoBtn { grid-column: 1; grid-row: auto; justify-self: start; }
            .guidance { flex-direction: column; gap: 5px; }
        }
    </style>
</head>
<body>
    <div class="container">

        <section class="intro">
            <p class="eyebrow">Sign language recognition</p>
            <h1>Recognize a hand sign</h1>
            <p class="intro-copy">Use your webcam or upload a clear photo to identify a single American Sign Language letter. Keep one hand centered and well lit for the best result.</p>
        </section>
        
        <div class="main-grid">
            <section class="video-section" aria-labelledby="capture-heading">
                <h2 class="section-heading" id="capture-heading">Capture a sign</h2>
                <p class="section-copy">Start a live camera session or analyze a still image.</p>
                <video id="video" autoplay playsinline muted></video>
                <img id="photoPreview" alt="Selected sign photo">
                <canvas id="canvas"></canvas>
                
                <div class="controls">
                    <button id="startBtn" class="start-btn" onclick="startPrediction()">
                        Start webcam
                    </button>
                    <button id="stopBtn" class="stop-btn" onclick="stopPrediction()" style="display: none;">
                        Stop recognition
                    </button>
                </div>
                <div class="upload-controls">
                    <label for="photoInput">Analyze a photo</label>
                    <input id="photoInput" type="file" accept="image/*" onchange="handlePhotoSelection(event)">
                    <button id="analyzePhotoBtn" class="start-btn" onclick="analyzePhoto()" disabled>Analyze photo</button>
                </div>
            </section>
            
            <section class="results-panel" aria-labelledby="results-heading">
                <div class="results-header">
                    <h2 class="section-heading" id="results-heading">Recognition result</h2>
                    <div id="status" class="status" role="status" aria-live="polite">
                        Ready for input
                    </div>
                </div>
                
                <div id="prediction-display" class="prediction-display" style="display: none;">
                    <div class="result-label">Predicted letter</div>
                    <div id="current-letter" class="current-letter">-</div>
                    <div id="confidence" class="confidence">0%</div>
                </div>
                
                <div id="no-hand" class="no-hand" style="display: none;" role="status">
                    No hand detected. Center one hand in frame and use even lighting.
                </div>
                
                <div id="top3" class="top3" style="display: none;">
                    <h4>Top predictions</h4>
                    <div id="top3-list"></div>
                </div>
                
                <div id="error" class="error" style="display: none;" role="alert"></div>
            </section>
        </div>
        
        <footer class="guidance">
            <span><strong>Supported letters</strong> A–Y, excluding J and Z</span>
            <span><strong>Confidence threshold</strong> 50%</span>
        </footer>
    </div>

    <script>
        const video = document.getElementById('video');
        const canvas = document.getElementById('canvas');
        const ctx = canvas.getContext('2d');
        const photoPreview = document.getElementById('photoPreview');
        const photoInput = document.getElementById('photoInput');
        
        let predictionActive = false;
        let predictionInterval = null;
        let cameraStream = null;
        let selectedPhoto = null;
        
        // Initialize camera
        async function initCamera() {
            try {
                if (!cameraStream) {
                    cameraStream = await navigator.mediaDevices.getUserMedia({
                        video: {
                            width: { ideal: 640 },
                            height: { ideal: 480 },
                            facingMode: 'user'
                        }
                    });
                    video.srcObject = cameraStream;
                }
                
                if (video.readyState < 1) {
                    await new Promise((resolve, reject) => {
                        video.addEventListener('loadedmetadata', resolve, { once: true });
                        video.addEventListener('error', reject, { once: true });
                    });
                }
                canvas.width = video.videoWidth;
                canvas.height = video.videoHeight;
                video.style.display = 'block';
                photoPreview.style.display = 'none';
                return true;
                
            } catch (err) {
                showError('Could not access the camera. You can still analyze a photo.');
                return false;
            }
        }
        
        function showError(message) {
            document.getElementById('error').textContent = message;
            document.getElementById('error').style.display = 'block';
        }
        
        function updateStatus(message) {
            document.getElementById('status').textContent = message;
        }
        
        async function startPrediction() {
            if (!await initCamera()) return;

            predictionActive = true;
            document.getElementById('startBtn').style.display = 'none';
            document.getElementById('stopBtn').style.display = 'inline-block';
            document.getElementById('prediction-display').style.display = 'block';
            document.getElementById('top3').style.display = 'block';
            document.getElementById('error').style.display = 'none';
            updateStatus('Recognition active');
            
            // Predict every 600ms for smooth real-time feel
            predictionInterval = setInterval(predict, 600);
        }
        
        function stopPrediction() {
            predictionActive = false;
            if (predictionInterval) clearInterval(predictionInterval);
            predictionInterval = null;
            document.getElementById('startBtn').style.display = 'inline-block';
            document.getElementById('stopBtn').style.display = 'none';
            document.getElementById('prediction-display').style.display = 'none';
            document.getElementById('top3').style.display = 'none';
            document.getElementById('no-hand').style.display = 'none';
            document.getElementById('error').style.display = 'none';
            updateStatus('Recognition stopped');
        }

        function handlePhotoSelection(event) {
            const file = event.target.files[0];
            selectedPhoto = file || null;
            document.getElementById('analyzePhotoBtn').disabled = !selectedPhoto;
            document.getElementById('error').style.display = 'none';
            photoPreview.style.display = 'none';

            if (selectedPhoto) {
                updateStatus(`Selected photo: ${selectedPhoto.name}`);
            }
        }

        function readPhoto(file) {
            return new Promise((resolve, reject) => {
                const reader = new FileReader();
                reader.onerror = () => reject(new Error('Could not read the selected photo.'));
                reader.onload = () => {
                    const image = new Image();
                    image.onerror = () => reject(new Error('The selected file is not a readable image.'));
                    image.onload = () => {
                        const maxSize = 1280;
                        const scale = Math.min(1, maxSize / Math.max(image.naturalWidth, image.naturalHeight));
                        const width = Math.round(image.naturalWidth * scale);
                        const height = Math.round(image.naturalHeight * scale);
                        const resizedCanvas = document.createElement('canvas');
                        resizedCanvas.width = width;
                        resizedCanvas.height = height;
                        resizedCanvas.getContext('2d').drawImage(image, 0, 0, width, height);
                        photoPreview.src = reader.result;
                        photoPreview.style.display = 'block';
                        resolve(resizedCanvas.toDataURL('image/jpeg', 0.9));
                    };
                    image.src = reader.result;
                };
                reader.readAsDataURL(file);
            });
        }

        async function analyzePhoto() {
            if (!selectedPhoto) return;
            if (!selectedPhoto.type.startsWith('image/')) {
                showError('Choose a valid image file.');
                return;
            }
            if (selectedPhoto.size > 10 * 1024 * 1024) {
                showError('Choose an image smaller than 10 MB.');
                return;
            }

            predictionActive = false;
            if (predictionInterval) clearInterval(predictionInterval);
            predictionInterval = null;
            if (cameraStream) {
                cameraStream.getTracks().forEach(track => track.stop());
                cameraStream = null;
                video.srcObject = null;
            }
            video.style.display = 'none';
            document.getElementById('startBtn').style.display = 'inline-block';
            document.getElementById('stopBtn').style.display = 'none';
            document.getElementById('prediction-display').style.display = 'block';
            document.getElementById('top3').style.display = 'block';
            document.getElementById('no-hand').style.display = 'none';
            document.getElementById('error').style.display = 'none';
            updateStatus('Analyzing photo...');

            try {
                const imageData = await readPhoto(selectedPhoto);
                const response = await fetch('/predict', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ image: imageData, mirror: false }),
                    signal: AbortSignal.timeout(15000)
                });
                const result = await response.json();

                if (!response.ok || result.error) {
                    showNoHand();
                    updateStatus(result.error || 'Could not analyze the photo.');
                } else {
                    showPrediction(result);
                    updateStatus('Photo analyzed (not mirrored)');
                }
            } catch (error) {
                console.error('Photo analysis error:', error);
                showError(error.message || 'Could not analyze the photo.');
                updateStatus('Photo analysis failed');
            }
        }
        
        async function predict() {
            if (!predictionActive) return;
            
            try {
                ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
                const imageData = canvas.toDataURL('image/jpeg', 0.8);
                
                const response = await fetch('/predict', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({image: imageData}),
                    signal: AbortSignal.timeout(3000) // 3 second timeout
                });
                
                const result = await response.json();
                
                if (result.error) {
                    showNoHand();
                } else if (result.success) {
                    showPrediction(result);
                }
                
            } catch (error) {
                console.error('Prediction error:', error);
                if (error.name !== 'AbortError') {
                    showError('Connection error');
                }
            }
        }
        
        function showNoHand() {
            document.getElementById('prediction-display').style.display = 'none';
            document.getElementById('no-hand').style.display = 'block';
            document.getElementById('error').style.display = 'none';
        }
        
        function showPrediction(result) {
            document.getElementById('prediction-display').style.display = 'block';
            document.getElementById('no-hand').style.display = 'none';
            document.getElementById('top3').style.display = 'block';
            document.getElementById('error').style.display = 'none';
            
            // Update main prediction
            document.getElementById('current-letter').textContent = result.prediction;
            const confidenceEl = document.getElementById('confidence');
            confidenceEl.textContent = `${(result.confidence * 100).toFixed(1)}%`;
            confidenceEl.className = `confidence ${result.meets_confidence ? 'good' : 'poor'}`;
            
            // Update top 3
            const top3List = document.getElementById('top3-list');
            top3List.innerHTML = '';
            
            result.top3.forEach((pred, index) => {
                const item = document.createElement('div');
                item.className = `pred-item rank-${index + 1}`;
                item.innerHTML = `
                    <span><strong>${pred.letter}</strong></span>
                    <span>${(pred.confidence * 100).toFixed(1)}%</span>
                `;
                top3List.appendChild(item);
            });
        }
        
    </script>
</body>
</html>
'''

@app.route('/')
def index():
    return HTML_TEMPLATE

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        if not isinstance(data, dict):
            return jsonify({"error": "Expected JSON with an image"}), 400
        image_data = data.get('image', '')
        mirror = data.get('mirror', True)
        
        if not image_data:
            return jsonify({"error": "No image data"}), 400
        if not isinstance(mirror, bool):
            return jsonify({"error": "mirror must be true or false"}), 400
        
        result = predict_from_image(image_data, mirror=mirror)
        return jsonify(result)
        
    except Exception as e:
        return jsonify({"error": f"Server error: {str(e)}"}), 500

@app.route('/health')
def health():
    return jsonify({
        "status": "healthy",
        "model_loaded": model is not None,
        "mediapipe_loaded": hands is not None,
        "using_opencv_demo_logic": True
    })

if __name__ == '__main__':
    print("🚀 Starting Clean ASL Recognition Server...")
    
    if initialize_app():
        print("✅ Server ready!")
        print("🌐 Open: http://localhost:5000")
        print("📱 Mobile: http://YOUR_IP:5000")
        print("🎯 Uses EXACT opencv_demo.py logic!")
        
        # For deployment, use production settings
        debug_mode = os.environ.get('FLASK_ENV') != 'production'
        host = '0.0.0.0' if not debug_mode else '127.0.0.1'
        
        app.run(debug=debug_mode, host=host, port=int(os.environ.get('PORT', 5000)))
    else:
        print("❌ Failed to initialize")
        sys.exit(1)