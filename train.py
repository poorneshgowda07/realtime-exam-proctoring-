import os
import cv2
import numpy as np
import yaml
import logging
from ultralytics import YOLO

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Class mapping
classes = ['Phone', 'earphone', 'hand_gestures', 'head_rotation', 'normal', 'paper_passing', 'smartwatch']
class_to_id = {cls: idx for idx, cls in enumerate(classes)}

def generate_synthetic_data():
    """Generate a balanced, annotated synthetic dataset for proctoring classes"""
    logger.info("Generating synthetic training dataset...")
    
    # Define directories
    base_dir = os.path.abspath("synthetic_dataset")
    dirs = [
        "images/train", "images/val",
        "labels/train", "labels/val"
    ]
    for d in dirs:
        os.makedirs(os.path.join(base_dir, d), exist_ok=True)
        
    # Parameters
    width, height = 320, 240
    np.random.seed(42)
    
    # Generate samples per class
    # 30 training samples, 10 validation samples per class (smartwatch is increased 4x to 120/40)
    splits = [('train', 30), ('val', 10)]
    
    for split_name, base_count in splits:
        for class_name in classes:
            class_id = class_to_id[class_name]
            
            # Increase smartwatch dataset size significantly (4x more samples)
            count = base_count * 4 if class_name == 'smartwatch' else base_count
            
            for i in range(count):
                # 1. Create a simulated classroom/student background
                # Use a random background color (gray/beige walls)
                bg_color = (np.random.randint(200, 240), np.random.randint(190, 230), np.random.randint(180, 220))
                image = np.full((height, width, 3), bg_color, dtype=np.uint8)
                
                # Draw a simple desk at the bottom
                cv2.rectangle(image, (0, 180), (width, height), (139, 69, 19), -1) # Brown desk
                
                # Draw a student body/shoulder
                cv2.ellipse(image, (160, 230), (70, 50), 0, 0, 360, (100, 100, 100), -1) # Gray shirt
                
                # Bounding box container for the target object
                # format: [x_center, y_center, bbox_w, bbox_h] in normalized (0-1) coordinates
                bbox = None
                
                # 2. Draw student head
                head_center = (160, 100)
                head_axes = (40, 55)
                head_color = (255, 218, 185) # Skin tone
                
                if class_name == 'head_rotation':
                    # Looking away: draw head rotated/oval stretched horizontally or shifted
                    angle = np.random.choice([-30, 30])
                    cv2.ellipse(image, head_center, head_axes, angle, 0, 360, head_color, -1)
                    # Bounding box around the rotated head
                    bx, by, bw, bh = 160 + (angle/3), 100, 85, 115
                    bbox = [bx / width, by / height, bw / width, bh / height]
                    
                    # Draw hair skewed
                    cv2.ellipse(image, (160 + int(angle/3), 60), (38, 20), 0, 0, 360, (0, 0, 0), -1)
                    
                elif class_name == 'normal':
                    # Looking straight at camera
                    cv2.ellipse(image, head_center, head_axes, 0, 0, 360, head_color, -1)
                    # Face features (eyes, nose)
                    cv2.circle(image, (145, 95), 4, (0, 0, 0), -1) # Eye L
                    cv2.circle(image, (175, 95), 4, (0, 0, 0), -1) # Eye R
                    cv2.line(image, (150, 120), (170, 120), (0, 0, 255), 2) # Smile
                    # Hair
                    cv2.ellipse(image, (160, 60), (40, 20), 0, 0, 360, (0, 0, 0), -1)
                    
                    # Bounding box is around the normal student head
                    bx, by, bw, bh = 160, 100, 80, 110
                    bbox = [bx / width, by / height, bw / width, bh / height]
                    
                else:
                    # Draw a standard head as base, then add class-specific objects
                    cv2.ellipse(image, head_center, head_axes, 0, 0, 360, head_color, -1)
                    cv2.ellipse(image, (160, 60), (40, 20), 0, 0, 360, (0, 0, 0), -1) # Hair
                    
                    if class_name == 'Phone':
                        # Draw a mobile phone (black rectangle held up near face or hand)
                        phone_x = np.random.choice([100, 200])
                        phone_y = np.random.randint(110, 160)
                        pw, ph = 25, 45
                        # Draw phone
                        cv2.rectangle(image, (phone_x - pw//2, phone_y - ph//2), (phone_x + pw//2, phone_y + ph//2), (30, 30, 30), -1)
                        # Screen glowing blue
                        cv2.rectangle(image, (phone_x - pw//2 + 2, phone_y - ph//2 + 2), (phone_x + pw//2 - 2, phone_y + ph//2 - 6), (255, 255, 200), -1)
                        # Hand holding phone
                        cv2.circle(image, (phone_x, phone_y + 15), 12, head_color, -1)
                        
                        bbox = [phone_x / width, phone_y / height, (pw + 10) / width, (ph + 15) / height]
                        
                    elif class_name == 'earphone':
                        # Draw earphone (small white/red earbud on the ear and a hanging cable)
                        ear_x = np.random.choice([115, 205]) # Left or right ear
                        ear_y = 100
                        # Draw earbud
                        cv2.circle(image, (ear_x, ear_y), 8, (255, 255, 255), -1)
                        # Hanging wire
                        cv2.bezierCurve = cv2.line(image, (ear_x, ear_y), (ear_x - 10 if ear_x < 150 else ear_x + 10, 170), (240, 240, 240), 2)
                        
                        bbox = [ear_x / width, (ear_y + 25) / height, 25 / width, 60 / height]
                        
                    elif class_name == 'hand_gestures':
                        # Draw a hand gesture (raised hand in front of camera)
                        hand_x = np.random.randint(120, 200)
                        hand_y = np.random.randint(130, 170)
                        # Main palm
                        cv2.circle(image, (hand_x, hand_y), 15, head_color, -1)
                        # Fingers
                        for f in range(5):
                            fx = hand_x - 15 + f * 7
                            fy = hand_y - 20 - (5 if f in [1, 2, 3] else 0)
                            cv2.line(image, (hand_x, hand_y), (fx, fy), head_color, 4)
                        
                        bbox = [hand_x / width, (hand_y - 5) / height, 40 / width, 45 / height]
                        
                    elif class_name == 'paper_passing':
                        # Draw a sheet of paper (white tilted rectangle at bottom-left or bottom-right)
                        paper_x = np.random.choice([80, 240])
                        paper_y = np.random.randint(170, 200)
                        paw, pah = 40, 30
                        # White paper sheet
                        cv2.rectangle(image, (paper_x - paw//2, paper_y - pah//2), (paper_x + paw//2, paper_y + pah//2), (255, 255, 255), -1)
                        # Paper lines
                        cv2.line(image, (paper_x - 15, paper_y - 5), (paper_x + 15, paper_y - 5), (100, 100, 100), 1)
                        cv2.line(image, (paper_x - 15, paper_y + 5), (paper_x + 15, paper_y + 5), (100, 100, 100), 1)
                        
                        bbox = [paper_x / width, paper_y / height, paw / width, pah / height]
                        
                    elif class_name == 'smartwatch':
                        # Draw a student forearm/wrist resting on the desk
                        # Determine left or right arm
                        is_left = np.random.choice([True, False])
                        
                        # Skin-tone forearm (thick line or rectangle)
                        arm_color = (255, 218, 185) # Skin tone
                        
                        if is_left:
                            arm_start = (np.random.randint(20, 60), 240)
                            arm_end = (np.random.randint(120, 160), 160)
                        else:
                            arm_start = (np.random.randint(260, 300), 240)
                            arm_end = (np.random.randint(160, 200), 160)
                            
                        # Draw the forearm base
                        cv2.line(image, arm_start, arm_end, arm_color, 24)
                        
                        # Wrist/hand transition point
                        wrist_x = int(0.5 * arm_start[0] + 0.5 * arm_end[0])
                        wrist_y = int(0.5 * arm_start[1] + 0.5 * arm_end[1])
                        
                        # Draw a basic hand circle at the end
                        cv2.circle(image, arm_end, 14, arm_color, -1)
                        
                        # Draw the smartwatch centered exactly on the wrist
                        watch_x, watch_y = wrist_x, wrist_y
                        
                        # Strap color: black, metal, or gray
                        strap_colors = [(15, 15, 15), (50, 50, 50), (120, 120, 120)]
                        strap_color = strap_colors[np.random.randint(len(strap_colors))]
                        
                        # Draw the strap wrapped around the arm
                        # We calculate arm angle to orient the strap perpendicularly
                        dx = arm_end[0] - arm_start[0]
                        dy = arm_end[1] - arm_start[1]
                        length = np.sqrt(dx**2 + dy**2)
                        
                        if length > 0:
                            # Perpendicular unit vector
                            px = -dy / length
                            py = dx / length
                            
                            # Draw strap line
                            strap_p1 = (int(watch_x + px * 12), int(watch_y + py * 12))
                            strap_p2 = (int(watch_x - px * 12), int(watch_y - py * 12))
                            cv2.line(image, strap_p1, strap_p2, strap_color, 8)
                        else:
                            cv2.line(image, (watch_x - 12, watch_y), (watch_x + 12, watch_y), strap_color, 8)
                            
                        # Face shape, color, and dial frame
                        face_shape = np.random.choice(['circle', 'square'])
                        face_colors = [(0, 255, 255), (255, 69, 0), (50, 205, 50), (10, 10, 10)]
                        face_color = face_colors[np.random.randint(len(face_colors))]
                        
                        if face_shape == 'circle':
                            cv2.circle(image, (watch_x, watch_y), 11, (20, 20, 20), -1) # dial frame
                            cv2.circle(image, (watch_x, watch_y), 8, face_color, -1) # dial screen
                        else:
                            cv2.rectangle(image, (watch_x - 11, watch_y - 11), (watch_x + 11, watch_y + 11), (20, 20, 20), -1)
                            cv2.rectangle(image, (watch_x - 8, watch_y - 8), (watch_x + 8, watch_y + 8), face_color, -1)
                            
                        # Add digital watch time text detail (e.g. 10:09)
                        cv2.putText(image, "10:09", (watch_x - 6, watch_y + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.2, (255, 255, 255), 1)
                        
                        # Accurate bounding box around the watch
                        bbox = [watch_x / width, watch_y / height, 26 / width, 26 / height]
                
                # 3. Save image
                img_filename = f"{class_name}_{i:03d}.jpg"
                img_path = os.path.join(base_dir, f"images/{split_name}", img_filename)
                cv2.imwrite(img_path, image)
                
                # 4. Save label file
                label_filename = f"{class_name}_{i:03d}.txt"
                label_path = os.path.join(base_dir, f"labels/{split_name}", label_filename)
                
                with open(label_path, 'w') as lf:
                    if bbox is not None:
                        # Write YOLO label: class x_center y_center width height
                        lf.write(f"{class_id} {bbox[0]:.6f} {bbox[1]:.6f} {bbox[2]:.6f} {bbox[3]:.6f}\n")
                        
    logger.info("Dataset generation complete!")

def train_model():
    """Retrain custom lightweight YOLOv8n model using synthetic data"""
    base_dir = os.path.abspath("synthetic_dataset")
    
    # 1. Create data.yaml
    data_yaml = {
        'path': base_dir,
        'train': 'images/train',
        'val': 'images/val',
        'names': {i: cls for i, cls in enumerate(classes)}
    }
    
    yaml_path = os.path.join(base_dir, "data.yaml")
    with open(yaml_path, 'w') as f:
        yaml.safe_dump(data_yaml, f)
    logger.info(f"Created dataset configuration file: {yaml_path}")
    
    # 2. Initialize lightweight model (YOLOv8 nano is extremely lightweight and fast)
    logger.info("Initializing YOLOv8n base model...")
    model = YOLO("yolov8n.pt")
    
    # 3. Train the model specifically on CPU (or GPU if available, but optimized for CPU runs)
    logger.info("Starting model training (5 epochs with augmentations)...")
    results = model.train(
        data=yaml_path,
        epochs=5,
        imgsz=320,
        batch=8,
        device='cpu',
        workers=0, # Avoid multi-processing overhead on simple systems
        verbose=True,
        degrees=25,    # Random rotations up to 25 degrees (wrist angle variation)
        scale=0.3,      # Random scale variations (distance variations for watch)
        fliplr=0.5,     # Random left-right flipping
        box=8.5,        # Increase box loss gain to focus more on box regression (small objects)
        cls=1.5         # Increase class loss weight
    )
    logger.info("Training complete!")
    
    # 4. Copy best weights to models/best.pt
    best_weights_path = os.path.join("runs", "detect", "train", "weights", "best.pt")
    if not os.path.exists(best_weights_path):
        # Fallback search inside runs/detect
        import glob
        paths = glob.glob("runs/detect/train*/weights/best.pt")
        if paths:
            best_weights_path = paths[-1]
            
    if os.path.exists(best_weights_path):
        os.makedirs("models", exist_ok=True)
        dest_path = os.path.abspath("models/best.pt")
        
        # Copy file
        import shutil
        shutil.copy(best_weights_path, dest_path)
        logger.info(f"Successfully saved trained lightweight model to: {dest_path}")
        
        # Get and print model size
        size_mb = os.path.getsize(dest_path) / (1024 * 1024)
        logger.info(f"Lightweight Model size: {size_mb:.2f} MB (Previous model was ~87 MB)")
    else:
        logger.error("Could not find trained weights path!")

if __name__ == '__main__':
    generate_synthetic_data()
    train_model()
