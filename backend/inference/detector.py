from ultralytics import YOLO
import cv2
import os
import logging
import torch

logger = logging.getLogger(__name__)

class YOLODetector:
    def __init__(self, model_path):
        """Initialize YOLO model with GPU support"""
        logger.info(f"Loading model from {model_path}")
        
        # Check for GPU
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        logger.info(f"Using device: {self.device}")
        
        self.model = YOLO(model_path)
        self.model.to(self.device)  # Move model to GPU
        
        self.class_names = self.model.names
        logger.info(f"Model loaded successfully. Classes: {self.class_names}")
    
    def detect_image(self, image_path, confidence_threshold=0.2):
        """Detect malpractice in image with optimized class-specific thresholds and high-quality imgsz=640"""
        image = cv2.imread(image_path)
        if image is None:
            logger.error(f"Could not read image: {image_path}")
            return [], image_path
        
        # Class-specific confidence thresholds optimized for high-quality detection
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

        # Run with high resolution imgsz=640 for excellent smartwatch, earphone, and phone detection accuracy
        base_threshold = min(confidence_threshold, 0.10)
        results = self.model(
            image_path, 
            conf=base_threshold,
            device=self.device,
            verbose=False,
            imgsz=640
        )
        
        detections = []
        
        alert_icons = {
            'Phone': 'PHONE DETECTED',
            'mobile_phone': 'PHONE DETECTED',
            'head_rotation': 'LOOKING AWAY',
            'earphone': 'EARPHONE DETECTED',
            'hand_gestures': 'SUSPICIOUS GESTURE',
            'paper_passing': 'PASSING PAPER',
            'smartwatch': 'SMARTWATCH DETECTED',
            'normal': 'NORMAL'
        }
        
        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                
                confidence = float(box.conf[0])
                class_id = int(box.cls[0])
                class_name = self.class_names[class_id]
                
                # Apply class-specific thresholds
                thresh = class_thresholds.get(class_name, confidence_threshold)
                if confidence < thresh:
                    continue
                
                # Color coding (RED for high alerts, ORANGE for medium, GREEN for normal)
                if class_name in ['Phone', 'mobile_phone', 'earphone', 'smartwatch', 'paper_passing']:
                    color = (0, 0, 255)  # RED
                    thickness = 3
                elif class_name in ['head_rotation', 'hand_gestures']:
                    color = (0, 165, 255)  # ORANGE
                    thickness = 3
                else:
                    color = (0, 255, 0)  # GREEN
                    thickness = 2
                
                # Draw box
                cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)
                
                # Label
                alert_text = alert_icons.get(class_name, class_name.upper())
                label = f"{alert_text} {int(confidence * 100)}%"
                
                # Background for text
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                cv2.rectangle(image, (x1, y1 - th - 10), (x1 + tw, y1), color, -1)
                cv2.putText(image, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                
                # Store detection
                detections.append({
                    'class': class_name,
                    'class_id': class_id,
                    'confidence': round(confidence, 4),
                    'alert_level': 'HIGH' if class_name in ['Phone', 'mobile_phone', 'earphone', 'smartwatch', 'paper_passing'] else 'MEDIUM' if class_name in ['head_rotation', 'hand_gestures'] else 'LOW',
                    'bbox': {'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2}
                })
        
        # Save output
        dirname = os.path.dirname(image_path)
        basename = os.path.basename(image_path)
        name, ext = os.path.splitext(basename)
        output_path = os.path.join(dirname, f"{name}_detected{ext}")
        
        cv2.imwrite(output_path, image)
        logger.info(f"Saved: {output_path} ({len(detections)} detections)")
        
        return detections, output_path
    
    def detect_video(self, video_path, confidence_threshold=0.2):
        """Detect malpractice in video with GPU/CPU acceleration, 2x frame skipping, and high-quality 640x480 resolution"""
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            logger.error(f"Could not open video: {video_path}")
            return [], video_path
        
        # Target high resolution for excellent smartwatch and phone detection
        out_w, out_h = 640, 480
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        dirname = os.path.dirname(video_path)
        basename = os.path.basename(video_path)
        name, ext = os.path.splitext(basename)
        output_path = os.path.join(dirname, f"{name}_detected.mp4")
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (out_w, out_h))
        
        all_detections = []
        frame_num = 0
        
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
        
        alert_icons = {
            'Phone': 'PHONE',
            'mobile_phone': 'PHONE',
            'head_rotation': 'LOOKING',
            'earphone': 'EARPHONE',
            'hand_gestures': 'GESTURE',
            'paper_passing': 'PAPER',
            'smartwatch': 'WATCH',
            'normal': 'OK'
        }
        
        logger.info(f"Processing {total_frames} frames at {fps} FPS using {self.device} (640x480, 2x Skip)")
        
        last_boxes = [] # Cache detections for frame skipping
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Downscale frame immediately to 640x480 to save CPU memory while preserving clarity
            frame = cv2.resize(frame, (out_w, out_h))
            
            # CPU Optimization: Perform inference on every 2nd frame (skip 1 frame)
            # This balances CPU speed and high accuracy
            should_infer = (frame_num % 2 == 0)
            
            if should_infer:
                # Run at imgsz=640 for native YOLOv8 resolution and high accuracy
                base_threshold = min(confidence_threshold, 0.10)
                results = self.model(
                    frame, 
                    conf=base_threshold,
                    device=self.device,
                    verbose=False,
                    imgsz=640
                )
                
                last_boxes = []
                for result in results:
                    for box in result.boxes:
                        x1, y1, x2, y2 = box.xyxy[0].tolist()
                        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                        confidence = float(box.conf[0])
                        class_id = int(box.cls[0])
                        class_name = self.class_names[class_id]
                        
                        # Apply class-specific threshold
                        thresh = class_thresholds.get(class_name, confidence_threshold)
                        if confidence >= thresh:
                            last_boxes.append({
                                'bbox': [x1, y1, x2, y2],
                                'class_name': class_name,
                                'class_id': class_id,
                                'confidence': confidence
                            })
            
            # Draw current cached boxes onto frame (whether inferred or skipped)
            for box_data in last_boxes:
                x1, y1, x2, y2 = box_data['bbox']
                class_name = box_data['class_name']
                class_id = box_data['class_id']
                confidence = box_data['confidence']
                
                if class_name in ['Phone', 'mobile_phone', 'earphone', 'smartwatch', 'paper_passing']:
                    color = (0, 0, 255)
                    thickness = 2
                elif class_name in ['head_rotation', 'hand_gestures']:
                    color = (0, 165, 255)
                    thickness = 2
                else:
                    color = (0, 255, 0)
                    thickness = 1
                
                # Draw box
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
                alert_text = alert_icons.get(class_name, class_name.upper())
                label = f"{alert_text} {int(confidence * 100)}%"
                
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
                cv2.rectangle(frame, (x1, y1 - th - 6), (x1 + tw, y1), color, -1)
                cv2.putText(frame, label, (x1, y1 - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
                
                # Store detections to list if it was a real inference frame
                if should_infer:
                    all_detections.append({
                        'frame': frame_num,
                        'timestamp': f"{frame_num / fps:.2f}s",
                        'class': class_name,
                        'class_id': class_id,
                        'confidence': round(confidence, 4),
                        'alert_level': 'HIGH' if class_name in ['Phone', 'mobile_phone', 'earphone', 'smartwatch', 'paper_passing'] else 'MEDIUM',
                        'bbox': {'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2}
                    })
            
            # Frame counter
            cv2.putText(frame, f"Frame: {frame_num}/{total_frames} (2x Speed)", (10, 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            out.write(frame)
            frame_num += 1
            
            if frame_num % 100 == 0:
                logger.info(f"Processed {frame_num}/{total_frames} frames (2x skipped)")
        
        cap.release()
        out.release()
        
        logger.info(f"Video complete: {len(all_detections)} detections")
        return all_detections, output_path
