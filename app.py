from flask import Flask, render_template, jsonify, request
import cv2
import numpy as np
import time
import io
from PIL import Image
import threading
from collections import deque, defaultdict

app = Flask(__name__)

# Global variables to store detection state
human_detected = False
human_count = 0
current_people_count = 0
energy_saved = 0.0
last_detection_time = time.time()
detection_running = False

# Improved tracking variables
tracked_objects = {}
object_id_counter = 0
next_object_id = 1
disappearance_threshold = 15  # frames before considering object gone
min_detection_confidence = 3  # min consecutive detections to count as human

# Constants for energy calculation
POWER_CONSUMPTION = 10  # Watts (typical LED bulb)
ENERGY_RATE_PER_SECOND = POWER_CONSUMPTION / 3600  # Watt-hours per second

# Load Haar Cascade classifiers once at startup
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
upper_body_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_upperbody.xml')
full_body_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_fullbody.xml')

# Improved detection parameters
DETECTION_PARAMS = {
    'face': {
        'scaleFactor': 1.05,
        'minNeighbors': 6,
        'minSize': (30, 30),
        'maxSize': (250, 250)
    },
    'upper_body': {
        'scaleFactor': 1.05,
        'minNeighbors': 4,
        'minSize': (50, 50),
        'maxSize': (300, 300)
    },
    'full_body': {
        'scaleFactor': 1.05,
        'minNeighbors': 4,
        'minSize': (50, 100),
        'maxSize': (300, 600)
    }
}

class TrackedObject:
    def __init__(self, object_id, x, y, w, h, detection_type="unknown"):
        self.object_id = object_id
        self.x = x
        self.y = y
        self.w = w
        self.h = h
        self.center = (x + w//2, y + h//2)
        self.last_seen = time.time()
        self.consecutive_detections = 1
        self.consecutive_misses = 0
        self.detection_type = detection_type
        self.confidence = 1.0
        self.is_counted = False
        self.tracking_history = deque(maxlen=10)  # Track movement history
        self.tracking_history.append(self.center)
        
    def update(self, x, y, w, h, detection_type="unknown"):
        self.x = x
        self.y = y
        self.w = w
        self.h = h
        new_center = (x + w//2, y + h//2)
        self.center = new_center
        self.tracking_history.append(new_center)
        self.last_seen = time.time()
        self.consecutive_detections += 1
        self.consecutive_misses = 0
        self.detection_type = detection_type
        self.confidence = min(1.0, self.confidence + 0.1)
        
    def mark_missed(self):
        self.consecutive_misses += 1
        self.consecutive_detections = max(0, self.consecutive_detections - 0.5)
        self.confidence = max(0.1, self.confidence - 0.05)
        
    def should_remove(self):
        return self.consecutive_misses > disappearance_threshold
        
    def is_confident_human(self):
        return (self.consecutive_detections >= min_detection_confidence and 
                self.confidence > 0.3)

def calculate_distance(point1, point2):
    """Calculate Euclidean distance between two points"""
    return np.sqrt((point1[0] - point2[0])**2 + (point1[1] - point2[1])**2)

def calculate_iou(box1, box2):
    """Calculate Intersection over Union between two bounding boxes"""
    x1, y1, w1, h1 = box1
    x2, y2, w2, h2 = box2
    
    # Calculate coordinates of intersection rectangle
    xi1 = max(x1, x2)
    yi1 = max(y1, y2)
    xi2 = min(x1 + w1, x2 + w2)
    yi2 = min(y1 + h1, y2 + h2)
    
    # Calculate area of intersection
    inter_area = max(0, xi2 - xi1) * max(0, yi2 - yi1)
    
    # Calculate area of both boxes
    box1_area = w1 * h1
    box2_area = w2 * h2
    
    # Calculate union area
    union_area = box1_area + box2_area - inter_area
    
    # Avoid division by zero
    if union_area == 0:
        return 0
    
    return inter_area / union_area

def merge_overlapping_detections(detections, iou_threshold=0.4):
    """Merge overlapping detections to avoid counting the same person multiple times"""
    if not detections:
        return detections
    
    merged = []
    used_indices = set()
    
    for i, (x1, y1, w1, h1, confidence1, det_type1) in enumerate(detections):
        if i in used_indices:
            continue
            
        current_box = (x1, y1, w1, h1)
        merged_box = list(current_box)
        merged_confidence = confidence1
        merged_type = det_type1
        
        merge_count = 1
        
        for j, (x2, y2, w2, h2, confidence2, det_type2) in enumerate(detections):
            if j <= i or j in used_indices:
                continue
                
            other_box = (x2, y2, w2, h2)
            iou = calculate_iou(current_box, other_box)
            
            if iou > iou_threshold:
                # Merge boxes (weighted average)
                merged_box[0] = int((x1 + x2) / 2)
                merged_box[1] = int((y1 + y2) / 2)
                merged_box[2] = int((w1 + w2) / 2)
                merged_box[3] = int((h1 + h2) / 2)
                merged_confidence = (confidence1 + confidence2) / 2
                merged_type = det_type1 if confidence1 > confidence2 else det_type2
                used_indices.add(j)
                merge_count += 1
        
        # Boost confidence for merged detections
        if merge_count > 1:
            merged_confidence = min(1.0, merged_confidence * 1.2)
            
        merged.append((merged_box[0], merged_box[1], merged_box[2], merged_box[3], 
                      merged_confidence, merged_type))
        used_indices.add(i)
    
    return merged

def update_object_tracking(current_detections, frame_width, frame_height):
    """Update tracked objects with new detections and manage object lifecycle"""
    global tracked_objects, next_object_id, current_people_count
    
    current_time = time.time()
    
    # Mark all existing objects as not updated
    for obj_id in list(tracked_objects.keys()):
        tracked_objects[obj_id].mark_missed()
    
    # Process current detections
    for detection in current_detections:
        x, y, w, h, confidence, det_type = detection
        center = (x + w//2, y + h//2)
        
        # Find best matching existing object
        best_match_id = None
        best_distance = float('inf')
        max_distance = min(frame_width, frame_height) * 0.2  # 20% of frame dimension
        
        for obj_id, obj in tracked_objects.items():
            distance = calculate_distance(center, obj.center)
            
            # Predict object position based on movement history
            predicted_center = obj.center
            if len(obj.tracking_history) >= 2:
                # Simple linear prediction
                last_center = obj.tracking_history[-1]
                second_last_center = obj.tracking_history[-2] if len(obj.tracking_history) >= 2 else last_center
                dx = last_center[0] - second_last_center[0]
                dy = last_center[1] - second_last_center[1]
                predicted_center = (last_center[0] + dx, last_center[1] + dy)
                predicted_distance = calculate_distance(center, predicted_center)
                distance = min(distance, predicted_distance * 0.7)  # Prefer predicted position
            
            if distance < best_distance and distance < max_distance:
                best_distance = distance
                best_match_id = obj_id
        
        # Update existing object or create new one
        if best_match_id is not None:
            tracked_objects[best_match_id].update(x, y, w, h, det_type)
        else:
            # Create new object
            new_obj = TrackedObject(next_object_id, x, y, w, h, det_type)
            tracked_objects[next_object_id] = new_obj
            next_object_id += 1
    
    # Remove old objects and update current people count
    objects_to_remove = []
    current_confident_objects = 0
    
    for obj_id, obj in tracked_objects.items():
        if obj.should_remove():
            objects_to_remove.append(obj_id)
        elif obj.is_confident_human() and not obj.is_counted:
            obj.is_counted = True
            current_confident_objects += 1
    
    # Remove old objects
    for obj_id in objects_to_remove:
        del tracked_objects[obj_id]
    
    # Update current people count based on confident human detections
    current_people_count = current_confident_objects

def detect_humans_in_frame(frame):
    """Detect humans in a single frame using multiple classifiers"""
    # Convert to grayscale for detection
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # Apply histogram equalization to improve contrast
    gray = cv2.equalizeHist(gray)
    
    all_detections = []
    
    # Face detection (highest confidence)
    faces = face_cascade.detectMultiScale(gray, **DETECTION_PARAMS['face'])
    for (x, y, w, h) in faces:
        all_detections.append((x, y, w, h, 0.9, "face"))  # High confidence for faces
    
    # Upper body detection
    upper_bodies = upper_body_cascade.detectMultiScale(gray, **DETECTION_PARAMS['upper_body'])
    for (x, y, w, h) in upper_bodies:
        all_detections.append((x, y, w, h, 0.7, "upper_body"))
    
    # Full body detection
    full_bodies = full_body_cascade.detectMultiScale(gray, **DETECTION_PARAMS['full_body'])
    for (x, y, w, h) in full_bodies:
        all_detections.append((x, y, w, h, 0.6, "full_body"))
    
    # Merge overlapping detections
    merged_detections = merge_overlapping_detections(all_detections)
    
    return merged_detections, len(faces), len(upper_bodies), len(full_bodies)

@app.route('/')
def index():
    """Render the main page"""
    return render_template('index.html')

@app.route('/status')
def status():
    """Get current detection status"""
    return jsonify({
        'human_detected': human_detected,
        'human_count': human_count,
        'current_people_count': current_people_count,
        'energy_saved': round(energy_saved, 3),
        'detection_running': detection_running,
        'tracked_objects': len(tracked_objects),
        'camera_available': True
    })

@app.route('/detect', methods=['POST'])
def detect():
    """Detect humans in uploaded image from frontend camera"""
    global human_detected, human_count, energy_saved, last_detection_time, current_people_count
    
    try:
        # Get image from request
        if 'image' not in request.files:
            return jsonify({'error': 'No image provided'}), 400
        
        file = request.files['image']
        
        # Read image
        image_bytes = file.read()
        nparr = np.frombuffer(image_bytes, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if frame is None:
            return jsonify({'error': 'Could not decode image'}), 400
        
        frame_height, frame_width = frame.shape[:2]
        
        # Detect humans in the frame
        merged_detections, face_count, upper_body_count, full_body_count = detect_humans_in_frame(frame)
        
        # Update object tracking
        update_object_tracking(merged_detections, frame_width, frame_height)
        
        current_time = time.time()
        
        # Update human detection state
        previous_human_detected = human_detected
        human_detected = current_people_count > 0
        
        # Update total human count (only when new people are confidently detected)
        if human_detected and not previous_human_detected:
            human_count = max(human_count, current_people_count)
            print(f"🚶 {current_people_count} person(s) detected. Total count: {human_count}")
        elif not human_detected and previous_human_detected:
            print(f"✅ Area cleared. No people detected.")
        
        # Calculate energy saved when no human is detected
        if not human_detected:
            time_elapsed = current_time - last_detection_time
            energy_saved += time_elapsed * ENERGY_RATE_PER_SECOND
            last_detection_time = current_time
        else:
            last_detection_time = current_time
        
        return jsonify({
            'human_detected': human_detected,
            'faces': face_count,
            'upper_bodies': upper_body_count,
            'full_bodies': full_body_count,
            'merged_detections': len(merged_detections),
            'tracked_objects': len(tracked_objects),
            'current_people_count': current_people_count,
            'human_count': human_count,
            'energy_saved': round(energy_saved, 3)
        })
        
    except Exception as e:
        print(f"Error in detection: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/toggle', methods=['POST'])
def toggle_detection():
    """Start or stop detection"""
    global detection_running, human_detected, last_detection_time, tracked_objects, next_object_id, current_people_count
    
    data = request.get_json()
    should_start = data.get('start', False)
    
    if should_start and not detection_running:
        detection_running = True
        last_detection_time = time.time()
        # Reset tracking when starting fresh
        tracked_objects = {}
        next_object_id = 1
        current_people_count = 0
        return jsonify({'status': 'started', 'message': 'Detection started'})
    elif not should_start and detection_running:
        detection_running = False
        human_detected = False
        return jsonify({'status': 'stopped', 'message': 'Detection stopped'})
    
    return jsonify({'status': 'unchanged', 'message': 'No change in detection state'})

@app.route('/reset', methods=['POST'])
def reset_counters():
    """Reset all counters"""
    global human_count, energy_saved, tracked_objects, next_object_id, current_people_count
    human_count = 0
    energy_saved = 0.0
    tracked_objects = {}
    next_object_id = 1
    current_people_count = 0
    return jsonify({'status': 'reset', 'message': 'Counters reset successfully'})

if __name__ == '__main__':
    print("=" * 60)
    print("🎯 Accurate Human Detection System Starting...")
    print("=" * 60)
    print("Key Features:")
    print("• Real-time object tracking with motion prediction")
    print("• Multiple detection classifiers (face, upper body, full body)")
    print("• Smart merging of overlapping detections")
    print("• Confidence-based human counting")
    print("• Accurate current people count (not just cumulative)")
    print("=" * 60)
    app.run(debug=True, host='0.0.0.0', port=5000)