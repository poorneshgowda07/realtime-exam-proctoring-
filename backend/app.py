"""
Examination Malpractice Detection System
Main Flask Application - CLEAN & WORKING
"""

from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
from werkzeug.utils import secure_filename
from dotenv import load_dotenv
import os
import logging
from datetime import datetime
import torch
import psutil
import json
from pathlib import Path
import uuid
import threading

# Load environment variables
load_dotenv()

# Initialize Flask app
app = Flask(__name__)
CORS(app)

# ---------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------
app.config['MAX_CONTENT_LENGTH'] = int(os.getenv('MAX_UPLOAD_SIZE', 500)) * 1024 * 1024
app.config['UPLOAD_FOLDER'] = os.path.abspath(os.getenv('UPLOAD_FOLDER', 'uploads'))
app.config['OUTPUT_FOLDER'] = os.path.abspath(os.getenv('OUTPUT_FOLDER', 'output'))
app.config['LOGS_FOLDER'] = os.path.abspath(os.getenv('LOGS_FOLDER', 'logs'))

ALLOWED_IMAGE_EXTENSIONS = {'jpg', 'jpeg', 'png', 'bmp'}
ALLOWED_VIDEO_EXTENSIONS = {'mp4', 'avi', 'mov', 'mkv'}

# ---------------------------------------------------------------------
# LOGGING
# ---------------------------------------------------------------------
Path(app.config['LOGS_FOLDER']).mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(os.path.join(app.config['LOGS_FOLDER'], 'app.log'), encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------
# DIRECTORIES
# ---------------------------------------------------------------------
def create_directories():
    """Create all required folders."""
    Path(os.path.join(app.config['UPLOAD_FOLDER'], 'images')).mkdir(parents=True, exist_ok=True)
    Path(os.path.join(app.config['UPLOAD_FOLDER'], 'videos')).mkdir(parents=True, exist_ok=True)
    Path(os.path.join(app.config['OUTPUT_FOLDER'], 'images')).mkdir(parents=True, exist_ok=True)
    Path(os.path.join(app.config['OUTPUT_FOLDER'], 'videos')).mkdir(parents=True, exist_ok=True)
    Path(app.config['LOGS_FOLDER']).mkdir(parents=True, exist_ok=True)
    logger.info("All directories created successfully")

create_directories()

# ---------------------------------------------------------------------
# BACKGROUND TASK STORAGE FOR ASYNC FILE PROCESSING
# ---------------------------------------------------------------------
background_tasks = {}
background_tasks_lock = threading.Lock()

# ---------------------------------------------------------------------
# YOLO DETECTOR INITIALIZATION
# ---------------------------------------------------------------------
detector = None

def init_detector():
    """Load YOLO model from models/best.pt using inference/detector.py."""
    global detector
    try:
        from inference.detector import YOLODetector
        model_path = os.getenv('MODEL_PATH', 'models/best.pt')
        if not os.path.isabs(model_path):
            model_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', model_path))
        if os.path.exists(model_path):
            detector = YOLODetector(model_path)
            logger.info(f"YOLO model loaded from: {model_path}")
            return True
        else:
            logger.warning(f"Model not found at: {model_path}")
            return False
    except Exception as e:
        logger.error(f"Failed to initialize detector: {e}")
        return False

# ---------------------------------------------------------------------
# HELPERS
# ---------------------------------------------------------------------
def allowed_image(filename: str) -> bool:
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_IMAGE_EXTENSIONS

def allowed_video(filename: str) -> bool:
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_VIDEO_EXTENSIONS

def save_detection_log(log_entry):
    """Save detection log to JSON file - FIXED FOR DASHBOARD"""
    try:
        log_file = os.path.join(os.path.dirname(__file__), 'detection_logs.json')
        
        # Read existing logs
        if os.path.exists(log_file):
            with open(log_file, 'r') as f:
                logs = json.load(f)
        else:
            logs = []
        
        # Add new log with proper structure
        logs.append(log_entry)
        
        # Keep only last 100 logs
        logs = logs[-100:]
        
        # Save back
        with open(log_file, 'w') as f:
            json.dump(logs, f, indent=2)
        
        logger.info(f"📝 Saved log entry: {log_entry['filename']} with {log_entry.get('detection_count', 0)} detections")
        
    except Exception as e:
        logger.error(f"Error saving log: {e}")

# ---------------------------------------------------------------------
# HEALTH CHECK
# ---------------------------------------------------------------------
@app.route('/health', methods=['GET'])
def health_check():
    try:
        gpu_available = torch.cuda.is_available()
        gpu_name = torch.cuda.get_device_name(0) if gpu_available else "N/A"
        process = psutil.Process(os.getpid())
        memory_mb = process.memory_info().rss / 1024 / 1024

        resp = {
            "status": "healthy",
            "timestamp": datetime.now().isoformat(),
            "model_loaded": detector is not None,
            "model_path": os.getenv('MODEL_PATH', 'models/best.pt'),
            "gpu_available": gpu_available,
            "gpu_name": gpu_name,
            "memory_usage_mb": round(memory_mb, 2)
        }
        return jsonify(resp), 200
    except Exception as e:
        logger.error(f"Health check error: {e}")
        return jsonify({"status": "unhealthy", "error": str(e)}), 500

# ---------------------------------------------------------------------
# IMAGE DETECTION
# ---------------------------------------------------------------------
# ---------------------------------------------------------------------
# ASYNC WORKERS HELPERS
# ---------------------------------------------------------------------
def run_async_image_detection(task_id, upload_path, confidence):
    try:
        logger.info(f"Async processing starting for image task {task_id}")
        if detector is None:
            detections = []
            output_path = upload_path
        else:
            detections, output_path = detector.detect_image(upload_path, confidence_threshold=confidence)
        
        filename = os.path.basename(upload_path)
        output_filename = f"detected_{filename}"
        final_output_path = os.path.join(app.config['OUTPUT_FOLDER'], 'images', output_filename)
        
        import shutil
        shutil.copy(output_path, final_output_path)
        
        # Log detection
        log_entry = {
            'timestamp': datetime.now().isoformat(),
            'filename': filename,
            'type': 'image',
            'detection_count': len(detections),
            'detections': [
                {
                    'class': det.get('class', 'unknown'),
                    'confidence': det.get('confidence', 0),
                    'alert_level': det.get('alert_level', 'LOW')
                }
                for det in detections
            ],
            'total_detections': len(detections),
            'confidence_threshold': confidence
        }
        save_detection_log(log_entry)
        
        with background_tasks_lock:
            if task_id in background_tasks:
                background_tasks[task_id].update({
                    'status': 'completed',
                    'progress': 100,
                    'detections': detections,
                    'detection_count': len(detections),
                    'processed_url': f'/download/image/{output_filename}',
                    'processed_image_url': f'/download/image/{output_filename}',
                    'timestamp': datetime.now().isoformat()
                })
        logger.info(f"Async processing completed successfully for image task {task_id}")
        
    except Exception as e:
        logger.error(f"Error in async image task {task_id}: {e}")
        with background_tasks_lock:
            if task_id in background_tasks:
                background_tasks[task_id].update({
                    'status': 'error',
                    'message': str(e)
                })

def run_async_video_detection(task_id, upload_path, confidence):
    try:
        logger.info(f"Async processing starting for video task {task_id}")
        if detector is None:
            detections = []
            output_path = upload_path
        else:
            detections, output_path = detector.detect_video(upload_path, confidence_threshold=confidence)
        
        filename = os.path.basename(upload_path)
        output_filename = f"detected_{filename}"
        final_output_path = os.path.join(app.config['OUTPUT_FOLDER'], 'videos', output_filename)
        
        import shutil
        shutil.copy(output_path, final_output_path)
        
        summary = {}
        for det in detections:
            cls = det['class']
            summary[cls] = summary.get(cls, 0) + 1
            
        # Log detection
        log_entry = {
            'timestamp': datetime.now().isoformat(),
            'filename': filename,
            'type': 'video',
            'detection_count': len(detections),
            'detections': [
                {
                    'class': det.get('class', 'unknown'),
                    'confidence': det.get('confidence', 0),
                    'alert_level': det.get('alert_level', 'LOW')
                }
                for det in detections
            ],
            'total_detections': len(detections),
            'summary': summary,
            'confidence_threshold': confidence
        }
        save_detection_log(log_entry)
        
        with background_tasks_lock:
            if task_id in background_tasks:
                background_tasks[task_id].update({
                    'status': 'completed',
                    'progress': 100,
                    'detections': detections,
                    'detection_count': len(detections),
                    'summary': summary,
                    'processed_url': f'/download/video/{output_filename}',
                    'processed_video_url': f'/download/video/{output_filename}',
                    'timestamp': datetime.now().isoformat()
                })
        logger.info(f"Async processing completed successfully for video task {task_id}")
        
    except Exception as e:
        logger.error(f"Error in async video task {task_id}: {e}")
        with background_tasks_lock:
            if task_id in background_tasks:
                background_tasks[task_id].update({
                    'status': 'error',
                    'message': str(e)
                })

# ---------------------------------------------------------------------
# IMAGE DETECTION (ASYNC)
# ---------------------------------------------------------------------
@app.route('/detect/image', methods=['POST'])
def detect_image():
    try:
        if 'file' not in request.files:
            return jsonify({'status': 'error', 'message': 'No file provided'}), 400
        
        file = request.files['file']
        confidence = float(request.form.get('confidence', 0.5))
        
        if file.filename == '':
            return jsonify({'status': 'error', 'message': 'No file selected'}), 400
        
        if not allowed_image(file.filename):
            return jsonify({
                'status': 'error',
                'message': f'Invalid image format. Allowed: {", ".join(ALLOWED_IMAGE_EXTENSIONS)}'
            }), 400
        
        # Save uploaded file
        filename = secure_filename(file.filename)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_")
        filename = timestamp + filename
        upload_path = os.path.join(app.config['UPLOAD_FOLDER'], 'images', filename)
        file.save(upload_path)
        
        # Generate task ID
        task_id = str(uuid.uuid4())
        
        logger.info(f"Initiated async image task {task_id} for: {filename}")
        
        with background_tasks_lock:
            background_tasks[task_id] = {
                'task_id': task_id,
                'status': 'processing',
                'progress': 0,
                'type': 'image',
                'filename': filename,
                'detections': [],
                'detection_count': 0,
                'processed_url': None,
                'confidence_threshold': confidence,
                'timestamp': datetime.now().isoformat()
            }
            
        # Spawn background processing thread
        thread = threading.Thread(target=run_async_image_detection, args=(task_id, upload_path, confidence), daemon=True)
        thread.start()
        
        return jsonify({
            'status': 'success',
            'task_id': task_id,
            'message': 'Malpractice detected successfully ✅ (Processing in background)',
            'filename': filename
        }), 202
        
    except Exception as e:
        logger.error(f"Image detection error: {e}")
        return jsonify({'status': 'error', 'message': str(e)}), 500

# ---------------------------------------------------------------------
# VIDEO DETECTION (ASYNC)
# ---------------------------------------------------------------------
@app.route('/detect/video', methods=['POST'])
def detect_video():
    try:
        if 'file' not in request.files:
            return jsonify({'status': 'error', 'message': 'No file provided'}), 400
        
        file = request.files['file']
        confidence = float(request.form.get('confidence', 0.5))
        
        if file.filename == '':
            return jsonify({'status': 'error', 'message': 'No file selected'}), 400
        
        if not allowed_video(file.filename):
            return jsonify({
                'status': 'error',
                'message': f'Invalid video format. Allowed: {", ".join(ALLOWED_VIDEO_EXTENSIONS)}'
            }), 400
        
        # Save uploaded file
        filename = secure_filename(file.filename)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_")
        filename = timestamp + filename
        upload_path = os.path.join(app.config['UPLOAD_FOLDER'], 'videos', filename)
        file.save(upload_path)
        
        # Generate task ID
        task_id = str(uuid.uuid4())
        
        logger.info(f"Initiated async video task {task_id} for: {filename}")
        
        with background_tasks_lock:
            background_tasks[task_id] = {
                'task_id': task_id,
                'status': 'processing',
                'progress': 0,
                'type': 'video',
                'filename': filename,
                'detections': [],
                'detection_count': 0,
                'summary': {},
                'processed_url': None,
                'confidence_threshold': confidence,
                'timestamp': datetime.now().isoformat()
            }
            
        # Spawn background processing thread
        thread = threading.Thread(target=run_async_video_detection, args=(task_id, upload_path, confidence), daemon=True)
        thread.start()
        
        return jsonify({
            'status': 'success',
            'task_id': task_id,
            'message': 'Malpractice detected successfully ✅ (Processing in background)',
            'filename': filename
        }), 202
        
    except Exception as e:
        logger.error(f"Video detection error: {e}")
        return jsonify({'status': 'error', 'message': str(e)}), 500

# ---------------------------------------------------------------------
# TASK STATUS POLL ROUTE
# ---------------------------------------------------------------------
@app.route('/detect/status/<task_id>', methods=['GET'])
def get_task_status(task_id):
    with background_tasks_lock:
        task = background_tasks.get(task_id)
    if not task:
        return jsonify({'status': 'error', 'message': 'Task not found'}), 404
    return jsonify(task), 200

import queue
import threading
import numpy as np
import cv2

# Thread-safe queue and tracking state for live proctoring
live_frame_queue = queue.Queue(maxsize=1)
latest_detections = []
detections_lock = threading.Lock()
live_tracks = {}
tracks_lock = threading.Lock()
worker_started = False

def update_tracks(new_detections):
    """Smooths bounding boxes using Exponential Moving Average and retains boxes briefly to reduce flickering"""
    global live_tracks
    updated_tracks = {}
    
    # 1. Update tracks with new detections
    for det in new_detections:
        cls_name = det['class']
        bbox = det['bbox']
        conf = det['confidence']
        alert = det['alert_level']
        raw_cls = det.get('raw_class', '')
        
        if cls_name in live_tracks:
            # Exponential Moving Average for coordinate smoothing to prevent bbox jitter
            old_bbox = live_tracks[cls_name]['bbox']
            smooth_bbox = {
                'x1': int(0.6 * bbox['x1'] + 0.4 * old_bbox['x1']),
                'y1': int(0.6 * bbox['y1'] + 0.4 * old_bbox['y1']),
                'x2': int(0.6 * bbox['x2'] + 0.4 * old_bbox['x2']),
                'y2': int(0.6 * bbox['y2'] + 0.4 * old_bbox['y2'])
            }
            updated_tracks[cls_name] = {
                'class': cls_name,
                'raw_class': raw_cls,
                'bbox': smooth_bbox,
                'confidence': conf,
                'alert_level': alert,
                'frames_since_seen': 0
            }
        else:
            updated_tracks[cls_name] = {
                'class': cls_name,
                'raw_class': raw_cls,
                'bbox': bbox,
                'confidence': conf,
                'alert_level': alert,
                'frames_since_seen': 0
            }
            
    # 2. Keep recently seen tracks (decay) to prevent flickering due to missed detections
    for cls_name, track in live_tracks.items():
        if cls_name not in updated_tracks:
            frames_since_seen = track.get('frames_since_seen', 0) + 1
            if frames_since_seen <= 3:  # Keep active for 3 iterations to prevent flicker
                track['confidence'] = round(track['confidence'] * 0.8, 4)
                track['frames_since_seen'] = frames_since_seen
                updated_tracks[cls_name] = track
                
    live_tracks = updated_tracks
    return list(live_tracks.values())

def live_inference_worker():
    """Asynchronous background worker thread to execute YOLO predictions continuously"""
    global latest_detections
    logger.info("Starting live inference worker thread...")
    while True:
        try:
            # Block until frame is pushed
            frame, confidence = live_frame_queue.get()
            
            if detector is not None:
                # Class-specific confidence thresholds for fine-grained CPU control
                class_thresholds = {
                    'Phone': 0.15,
                    'mobile_phone': 0.15,
                    'earphone': 0.15,
                    'hand_gestures': 0.15,
                    'head_rotation': 0.15,
                    'smartwatch': 0.12,
                    'paper_passing': 0.12,
                    'normal': 0.15
                }
                
                h, w = frame.shape[:2]
                # Preserve full 640x480 resolution inside Python for accurate detection of small features
                if w > 640 or h > 480:
                    small_frame = cv2.resize(frame, (640, 480))
                    scale_x = w / 640.0
                    scale_y = h / 480.0
                else:
                    small_frame = frame
                    scale_x = 1.0
                    scale_y = 1.0
                
                # Base confidence threshold allowing lower threshold classes to pass
                base_confidence = min(confidence, 0.10)
                results = detector.model.predict(
                    small_frame, 
                    conf=base_confidence,
                    iou=0.4,
                    device=detector.device,
                    verbose=False,
                    imgsz=640,
                    half=False
                )
                
                detections = []
                alert_icons = {
                    'Phone': 'PHONE',
                    'mobile_phone': 'PHONE',
                    'head_rotation': 'HEAD TURN',
                    'earphone': 'EARPHONE',
                    'hand_gestures': 'GESTURE',
                    'paper_passing': 'PAPER',
                    'smartwatch': 'WATCH',
                    'normal': 'NORMAL'
                }
                
                for result in results:
                    for box in result.boxes:
                        x1, y1, x2, y2 = box.xyxy[0].tolist()
                        class_id = int(box.cls[0])
                        class_name = detector.class_names[class_id]
                        conf = float(box.conf[0])
                        
                        # Filter using class-specific threshold limits
                        thresh = class_thresholds.get(class_name, confidence)
                        if conf < thresh:
                            continue
                        
                        # Determine alert level
                        if class_name in ['Phone', 'mobile_phone', 'earphone', 'smartwatch', 'paper_passing']:
                            alert_level = 'HIGH'
                        elif class_name in ['head_rotation', 'hand_gestures']:
                            alert_level = 'MEDIUM'
                        else:
                            alert_level = 'LOW'
                        
                        detections.append({
                            'class': alert_icons.get(class_name, class_name.upper()),
                            'raw_class': class_name,
                            'confidence': round(conf, 4),
                            'bbox': {
                                'x1': int(x1 * scale_x), 
                                'y1': int(y1 * scale_y), 
                                'x2': int(x2 * scale_x), 
                                'y2': int(y2 * scale_y)
                            },
                            'alert_level': alert_level
                        })
                
                # Smooth the detections using our Exponential Moving Average tracker
                with tracks_lock:
                    smoothed_detections = update_tracks(detections)
                
                with detections_lock:
                    latest_detections = smoothed_detections
                
                # Save live detections to logs for dashboard
                if len(smoothed_detections) > 0:
                    log_entry = {
                        'timestamp': datetime.now().isoformat(),
                        'filename': 'LIVE_FEED',
                        'type': 'live',
                        'detection_count': len(smoothed_detections),
                        'detections': smoothed_detections,
                        'total_detections': len(smoothed_detections),
                        'confidence_threshold': confidence
                    }
                    save_detection_log(log_entry)
            
            live_frame_queue.task_done()
        except Exception as e:
            logger.error(f"Error in live inference worker thread: {e}")
            import time
            time.sleep(0.01)

def start_worker_thread():
    """Starts the background worker thread if not already running"""
    global worker_started
    if not worker_started:
        worker_thread = threading.Thread(target=live_inference_worker, daemon=True)
        worker_thread.start()
        worker_started = True
        logger.info("Live proctoring background thread spawned successfully!")

@app.route('/detect/live', methods=['POST'])
def detect_live():
    """Live webcam detection optimized with asynchronous inference queue"""
    try:
        # Start worker thread on first request if not already started
        start_worker_thread()
        
        if 'file' not in request.files:
            with detections_lock:
                return jsonify({'detections': latest_detections}), 200
        
        file = request.files['file']
        confidence = float(request.form.get('confidence', 0.25))
        
        # Read the image directly from memory instead of saving to disk!
        # This saves disk I/O overhead and reduces latency significantly.
        file_bytes = np.frombuffer(file.read(), np.uint8)
        frame = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        
        if frame is None:
            with detections_lock:
                return jsonify({'detections': latest_detections}), 200
                
        # Push into the queue for the worker thread.
        # If the queue is full, discard the oldest frame and push the new one.
        try:
            live_frame_queue.put_nowait((frame, confidence))
        except queue.Full:
            try:
                live_frame_queue.get_nowait()
                live_frame_queue.put_nowait((frame, confidence))
            except Exception:
                pass
        
        # Immediately return the latest computed detections (completely lag-free!)
        with detections_lock:
            return jsonify({'detections': latest_detections}), 200
            
    except Exception as e:
        logger.error(f"Live detection API error: {e}")
        with detections_lock:
            return jsonify({'detections': []}), 200
# DOWNLOAD ROUTES
# ---------------------------------------------------------------------
@app.route('/download/image/<filename>', methods=['GET'])
def download_image(filename):
    try:
        filename = secure_filename(filename)
        file_path = os.path.join(app.config['OUTPUT_FOLDER'], 'images', filename)
        
        logger.info(f"Download request for: {filename}")
        logger.info(f"Looking in: {file_path}")
        
        if not os.path.exists(file_path):
            logger.error(f"File not found: {file_path}")
            return jsonify({'error': f'File not found: {filename}'}), 404
        
        logger.info(f"✅ Serving file: {file_path}")
        return send_file(
            file_path,
            mimetype='image/jpeg',
            as_attachment=True,
            download_name=filename
        )
        
    except Exception as e:
        logger.error(f"Download error: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

@app.route('/download/video/<filename>', methods=['GET'])
def download_video(filename):
    try:
        filename = secure_filename(filename)
        file_path = os.path.join(app.config['OUTPUT_FOLDER'], 'videos', filename)
        
        logger.info(f"Download request for: {filename}")
        logger.info(f"Looking in: {file_path}")
        
        if not os.path.exists(file_path):
            logger.error(f"File not found: {file_path}")
            return jsonify({'error': f'File not found: {filename}'}), 404
        
        logger.info(f"✅ Serving file: {file_path}")
        return send_file(
            file_path,
            mimetype='video/mp4',
            as_attachment=True,
            download_name=filename
        )
        
    except Exception as e:
        logger.error(f"Download error: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

# ---------------------------------------------------------------------
# LOGS & STATS - FIXED FOR DASHBOARD
# ---------------------------------------------------------------------
@app.route('/logs', methods=['GET'])
def get_logs():
    """Get all detection logs - DASHBOARD ENDPOINT"""
    try:
        log_file = os.path.join(os.path.dirname(__file__), 'detection_logs.json')
        if not os.path.exists(log_file):
            logger.info("📊 No logs file found - returning empty")
            return jsonify({'logs': []}), 200
        
        with open(log_file, 'r') as f:
            logs = json.load(f)
        
        logger.info(f"📊 Dashboard fetched {len(logs)} logs")
        return jsonify({'logs': logs}), 200
        
    except Exception as e:
        logger.error(f"Error reading logs: {e}")
        return jsonify({'logs': []}), 200

@app.route('/stats', methods=['GET'])
def get_stats():
    try:
        log_file = os.path.join(os.path.dirname(__file__), 'detection_logs.json')
        if os.path.exists(log_file):
            with open(log_file, 'r', encoding='utf-8') as f:
                logs = json.load(f)
        else:
            logs = []

        images = sum(1 for l in logs if l.get('type') == 'image')
        videos = sum(1 for l in logs if l.get('type') == 'video')
        total_det = sum(l.get('detection_count', 0) for l in logs)

        resp = {
            "total_files_processed": len(logs),
            "images_processed": images,
            "videos_processed": videos,
            "total_detections": total_det,
            "timestamp": datetime.now().isoformat()
        }
        return jsonify(resp), 200
    except Exception as e:
        logger.error(f"Stats retrieval error: {e}")
        return jsonify({"status": "error", "message": str(e)}), 500

# ---------------------------------------------------------------------
# SETTINGS
# ---------------------------------------------------------------------
@app.route('/settings', methods=['GET'])
def get_settings():
    try:
        resp = {
            "confidence_threshold": float(os.getenv('CONFIDENCE_THRESHOLD', 0.5)),
            "max_upload_size_mb": int(os.getenv('MAX_UPLOAD_SIZE', 500)),
            "model_version": "YOLOv8",
            "gpu_enabled": torch.cuda.is_available(),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "N/A"
        }
        return jsonify(resp), 200
    except Exception as e:
        logger.error(f"Settings retrieval error: {e}")
        return jsonify({"status": "error", "message": str(e)}), 500

@app.route('/settings/update', methods=['POST'])
def update_settings():
    try:
        data = request.get_json(force=True)
        if 'confidence_threshold' in data:
            os.environ['CONFIDENCE_THRESHOLD'] = str(data['confidence_threshold'])
        logger.info(f"Settings updated: {data}")
        return jsonify({"status": "success", "message": "Settings updated"}), 200
    except Exception as e:
        logger.error(f"Settings update error: {e}")
        return jsonify({"status": "error", "message": str(e)}), 500

# ---------------------------------------------------------------------
# FRONTEND STATIC ROUTES (FOR CLOUD DEPLOYMENT)
# ---------------------------------------------------------------------
@app.route('/')
def index_page():
    frontend_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'frontend'))
    return send_file(os.path.join(frontend_dir, 'index.html'))

@app.route('/<path:filename>')
def serve_frontend_static(filename):
    frontend_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'frontend'))
    target = os.path.join(frontend_dir, filename)
    if os.path.exists(target) and os.path.isfile(target):
        return send_file(target)
    return jsonify({"status": "error", "message": "Endpoint not found"}), 404

# ---------------------------------------------------------------------
# ERROR HANDLERS
# ---------------------------------------------------------------------
@app.errorhandler(500)
def internal_error(error):
    logger.error(f"Internal server error: {error}")
    return jsonify({"status": "error", "message": "Internal server error"}), 500

# ---------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------
if __name__ == '__main__':
    logger.info("=" * 80)
    logger.info("STARTING EXAMINATION MALPRACTICE DETECTION SYSTEM")
    logger.info("=" * 80)

    model_ok = init_detector()
    if model_ok:
        logger.info("Detector ready for inference")
    else:
        logger.warning("Detector not initialized. API will still run but detections will be empty.")

    logger.info(f"Upload folder:  {app.config['UPLOAD_FOLDER']}")
    logger.info(f"Output folder:  {app.config['OUTPUT_FOLDER']}")
    logger.info(f"Logs folder:    {app.config['LOGS_FOLDER']}")
    logger.info(f"Max upload MB:  {os.getenv('MAX_UPLOAD_SIZE', 500)}")
    logger.info(f"Default conf:   {os.getenv('CONFIDENCE_THRESHOLD', 0.5)}")

    port = int(os.getenv('PORT', os.getenv('FLASK_PORT', 5000)))
    debug = os.getenv('FLASK_DEBUG', 'False').lower() == 'true'

    logger.info("=" * 80)
    logger.info(f"Server running on port {port}")
    logger.info(f"Health endpoint: http://localhost:{port}/health")
    logger.info("=" * 80)

    app.run(host='0.0.0.0', port=port, debug=debug, threaded=True)
