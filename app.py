from flask import Flask, render_template, request, jsonify, send_file, send_from_directory
from flask_cors import CORS
import os
import cv2
import numpy as np
from werkzeug.utils import secure_filename
import threading
import base64
from ultralytics import YOLO
import sys
import csv
import io
from datetime import datetime
import traceback
from PIL import Image, ImageEnhance
import re
import time

app = Flask(__name__)
CORS(app)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['PLATE_FOLDER'] = 'plate_images'
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024
app.config['LAST_FRAME'] = None
app.config['LAST_DETECTIONS'] = []
app.config['CURRENT_VIDEO_PATH'] = None

# Create directories
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['PLATE_FOLDER'], exist_ok=True)

# Global variables
processing_thread = None
detection_logs = []
detection_counter = 0
video_processing_active = False

# Initialize EasyOCR
print("Loading EasyOCR engine...")
try:
    import easyocr
    reader = easyocr.Reader(['en'])  # English only for license plates
    print("✅ EasyOCR loaded successfully")
except Exception as e:
    print(f"❌ EasyOCR error: {e}")
    reader = None

def enhance_plate_for_ocr(plate_image):
    """Enhance plate image for better OCR accuracy"""
    try:
        # Convert to grayscale if needed
        if len(plate_image.shape) == 3:
            gray = cv2.cvtColor(plate_image, cv2.COLOR_BGR2GRAY)
        else:
            gray = plate_image
        
        # Resize to improve OCR (make it larger)
        height, width = gray.shape
        if width < 300:
            scale = 400 / width
            new_width = 400
            new_height = int(height * scale)
            gray = cv2.resize(gray, (new_width, new_height))
        
        # Apply Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(gray, (3, 3), 0)
        
        # Apply adaptive threshold to get binary image
        binary = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                      cv2.THRESH_BINARY, 11, 2)
        
        # Apply morphological operations to clean up
        kernel = np.ones((2, 2), np.uint8)
        cleaned = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel)
        
        # Invert if needed (white text on black background is better for OCR)
        if np.mean(cleaned) < 128:
            cleaned = cv2.bitwise_not(cleaned)
        
        return cleaned
        
    except Exception as e:
        print(f"Enhancement error: {e}")
        return plate_image

def extract_plate_text_accurate(plate_image):
    """Extract text from plate image with high accuracy"""
    if reader is None:
        print("⚠️ EasyOCR not available")
        return "OCR_NOT_AVAILABLE"
    
    try:
        # Multiple enhancement attempts for better results
        enhanced_images = []
        
        # Original
        enhanced_images.append(plate_image)
        
        # Enhanced version 1
        enhanced1 = enhance_plate_for_ocr(plate_image)
        enhanced_images.append(enhanced1)
        
        # Enhanced version 2 (color)
        if len(plate_image.shape) == 3:
            hsv = cv2.cvtColor(plate_image, cv2.COLOR_BGR2HSV)
            enhanced2 = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
            enhanced_images.append(enhanced2)
        
        best_text = ""
        best_confidence = 0
        
        for idx, img in enumerate(enhanced_images):
            try:
                # Convert to RGB for EasyOCR
                if len(img.shape) == 2:
                    img_rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
                else:
                    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                
                # Perform OCR with EasyOCR
                results = reader.readtext(img_rgb, detail=1, paragraph=False)
                
                for (bbox, text, confidence) in results:
                    # Clean the text
                    cleaned_text = re.sub(r'[^A-Z0-9]', '', text.upper())
                    
                    # Only accept text with reasonable length (license plates typically 4-8 chars)
                    if 3 <= len(cleaned_text) <= 10 and confidence > best_confidence:
                        best_text = cleaned_text
                        best_confidence = confidence
                        print(f"OCR attempt {idx+1}: '{cleaned_text}' (conf: {confidence:.2f})")
                        
            except Exception as e:
                print(f"OCR attempt {idx+1} error: {e}")
                continue
        
        if best_text:
            print(f"✅ Best result: '{best_text}' (conf: {best_confidence:.2f})")
            return best_text
        else:
            print("⚠️ No text detected")
            return "UNKNOWN"
            
    except Exception as e:
        print(f"OCR extraction error: {e}")
        return "ERROR"

class AccuratePlateDetector:
    def __init__(self):
        print("Loading YOLO models...")
        try:
            self.car_model = YOLO('yolov8n.pt')
            print("✅ Car detection model loaded")
        except Exception as e:
            print(f"Error loading car model: {e}")
            self.car_model = None
        
        # Try to load custom plate detection model
        plate_model_path = 'models/best.pt'
        if os.path.exists(plate_model_path):
            try:
                self.plate_model = YOLO(plate_model_path)
                print("✅ Custom plate detection model loaded")
            except:
                self.plate_model = None
                print("⚠️ Using car region for plate detection")
        else:
            self.plate_model = None
            print("⚠️ Using car region for plate detection")
        
        self.car_class = 2  # Class 2 is 'car' in COCO
        print("✅ Detector ready")
    
    def detect_plate_region_accurate(self, car_roi):
        """Detect license plate region using multiple methods"""
        height, width = car_roi.shape[:2]
        
        if height < 50 or width < 50:
            return None
        
        # Method 1: Use custom plate model if available
        if self.plate_model:
            try:
                results = self.plate_model(car_roi, conf=0.3, verbose=False)
                for result in results:
                    if result.boxes is not None:
                        for box in result.boxes:
                            x1, y1, x2, y2 = map(int, box.xyxy[0])
                            conf = float(box.conf[0])
                            if conf > 0.3:
                                plate_roi = car_roi[y1:y2, x1:x2]
                                if plate_roi.size > 0:
                                    return plate_roi
            except Exception as e:
                print(f"Plate model error: {e}")
        
        # Method 2: Edge detection for license plates
        try:
            gray = cv2.cvtColor(car_roi, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray, 50, 150)
            
            # Find contours
            contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            best_plate = None
            best_score = 0
            
            for contour in contours:
                x, y, w, h = cv2.boundingRect(contour)
                aspect_ratio = w / h
                area = w * h
                
                # License plates typically have aspect ratio between 2:1 and 5:1
                if 2 < aspect_ratio < 5 and area > 500:
                    # Check if region is in lower part of car (where plates usually are)
                    if y > height * 0.5:
                        score = area * aspect_ratio
                        if score > best_score:
                            best_score = score
                            best_plate = car_roi[y:y+h, x:x+w]
            
            if best_plate is not None:
                return best_plate
                
        except Exception as e:
            print(f"Edge detection error: {e}")
        
        # Method 3: Use lower part of car as plate region
        plate_y1 = int(height * 0.65)
        plate_y2 = height - int(height * 0.05)
        plate_x1 = int(width * 0.2)
        plate_x2 = int(width * 0.8)
        
        if plate_y2 > plate_y1 and plate_x2 > plate_x1:
            return car_roi[plate_y1:plate_y2, plate_x1:plate_x2]
        
        return None
    
    def process_frame(self, frame):
        """Process a single frame for license plate detection"""
        if frame is None or self.car_model is None:
            return None, []
        
        # Resize for better performance
        height, width = frame.shape[:2]
        scale = 640 / width
        new_width = 640
        new_height = int(height * scale)
        frame_resized = cv2.resize(frame, (new_width, new_height))
        
        # Detect cars
        try:
            results = self.car_model(frame_resized, conf=0.5, verbose=False)
        except Exception as e:
            print(f"Car detection error: {e}")
            _, buffer = cv2.imencode('.jpg', frame_resized, [cv2.IMWRITE_JPEG_QUALITY, 80])
            return base64.b64encode(buffer).decode('utf-8'), []
        
        detections = []
        
        for result in results:
            if result.boxes is None:
                continue
                
            for box in result.boxes:
                cls = int(box.cls[0])
                if cls == self.car_class:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    conf = float(box.conf[0])
                    
                    # Extract car region
                    car_roi = frame_resized[y1:y2, x1:x2]
                    
                    if car_roi.size == 0:
                        continue
                    
                    # Detect plate region
                    plate_roi = self.detect_plate_region_accurate(car_roi)
                    
                    plate_text = "NOT_FOUND"
                    plate_img_path = ""
                    
                    if plate_roi is not None and plate_roi.size > 0:
                        global detection_counter
                        detection_counter += 1
                        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
                        plate_filename = f"plate_{detection_counter}_{timestamp}.png"
                        plate_img_path = os.path.join(app.config['PLATE_FOLDER'], plate_filename)
                        
                        # Save the plate image
                        cv2.imwrite(plate_img_path, plate_roi)
                        
                        # Extract text using OCR
                        plate_text = extract_plate_text_accurate(plate_roi)
                        
                        print(f"📸 Car {detection_counter}: Plate = '{plate_text}'")
                        
                        # Draw plate bounding box on car
                        # Find plate position in original car ROI
                        plate_h, plate_w = plate_roi.shape[:2]
                        car_h, car_w = car_roi.shape[:2]
                        
                        # Draw on resized frame
                        cv2.rectangle(frame_resized, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        cv2.putText(frame_resized, f"Car", (x1, y1-5), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                        
                        # Draw plate text
                        if plate_text and plate_text != "NOT_FOUND":
                            cv2.putText(frame_resized, plate_text, (x1, y2+20), 
                                      cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                    
                    detections.append({
                        'car_id': detection_counter,
                        'x': (x1 + x2) // 2,
                        'y': (y1 + y2) // 2,
                        'license_plate': plate_text,
                        'image_path': plate_img_path.replace('\\', '/'),
                        'confidence': conf
                    })
        
        # Convert frame to base64
        _, buffer = cv2.imencode('.jpg', frame_resized, [cv2.IMWRITE_JPEG_QUALITY, 85])
        frame_base64 = base64.b64encode(buffer).decode('utf-8')
        
        return frame_base64, detections

detector = AccuratePlateDetector()

# Routes
@app.route('/plate_images/<path:filename>')
def serve_plate_image(filename):
    """Serve plate images"""
    return send_from_directory(app.config['PLATE_FOLDER'], filename)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/dashboard')
def dashboard():
    return render_template('dashboard.html')

@app.route('/upload_video', methods=['POST'])
def upload_video():
    global processing_thread, detection_logs, detection_counter, video_processing_active
    
    try:
        if 'video' not in request.files:
            return jsonify({'error': 'No video file'}), 400
        
        video_file = request.files['video']
        if video_file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        # Save video
        filename = secure_filename(video_file.filename)
        video_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        video_file.save(video_path)
        abs_path = os.path.abspath(video_path)
        
        # Verify video
        cap = cv2.VideoCapture(abs_path)
        if not cap.isOpened():
            return jsonify({'error': 'Cannot open video'}), 400
        
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        
        app.config['CURRENT_VIDEO_PATH'] = abs_path
        
        # Reset logs
        detection_logs = []
        detection_counter = 0
        video_processing_active = True
        
        def process_video():
            global detection_counter, detection_logs, video_processing_active
            
            cap = cv2.VideoCapture(abs_path)
            if not cap.isOpened():
                video_processing_active = False
                return
            
            frame_count = 0
            processed_frames = 0
            
            while video_processing_active:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Process every 3rd frame for better detection
                if frame_count % 3 == 0:
                    try:
                        frame_base64, plates = detector.process_frame(frame)
                        
                        if plates:
                            for plate in plates:
                                if plate['license_plate'] and plate['license_plate'] not in ["NOT_FOUND", "UNKNOWN", "ERROR"]:
                                    current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                                    
                                    # Check if this plate is already logged recently (avoid duplicates)
                                    is_duplicate = False
                                    for existing in detection_logs[:10]:  # Check last 10 logs
                                        if (existing['license_plate'] == plate['license_plate'] and 
                                            abs((datetime.now() - datetime.strptime(existing['datetime'], "%Y-%m-%d %H:%M:%S")).total_seconds()) < 5):
                                            is_duplicate = True
                                            break
                                    
                                    if not is_duplicate:
                                        log_entry = {
                                            'serial_no': detection_counter,
                                            'car_id': plate['car_id'],
                                            'license_plate': plate['license_plate'],
                                            'datetime': current_time,
                                            'position_x': plate['x'],
                                            'position_y': plate['y'],
                                            'image_path': plate['image_path']
                                        }
                                        detection_logs.append(log_entry)
                                        print(f"✅ Plate #{detection_counter}: {plate['license_plate']}")
                        
                        app.config['LAST_FRAME'] = frame_base64
                        app.config['LAST_DETECTIONS'] = plates
                        processed_frames += 1
                        
                    except Exception as e:
                        print(f"Frame error: {e}")
                
                frame_count += 1
            
            cap.release()
            video_processing_active = False
            print(f"✅ Processing complete! Found {len(detection_logs)} unique plates")
        
        processing_thread = threading.Thread(target=process_video)
        processing_thread.daemon = True
        processing_thread.start()
        
        return jsonify({
            'success': True,
            'message': 'Video uploaded - processing started',
            'video_path': abs_path,
            'video_info': {
                'fps': fps,
                'total_frames': total_frames
            }
        })
        
    except Exception as e:
        print(f"Upload error: {e}")
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

@app.route('/get_frame', methods=['GET'])
def get_frame():
    return jsonify({
        'success': True,
        'frame': app.config.get('LAST_FRAME'),
        'plates': app.config.get('LAST_DETECTIONS', []),
        'processing_active': video_processing_active
    })

@app.route('/get_logs', methods=['GET'])
def get_logs():
    return jsonify({
        'success': True,
        'logs': detection_logs[::-1]
    })

@app.route('/get_plate_statistics', methods=['GET'])
def get_plate_statistics():
    stats = {}
    for log in detection_logs:
        plate = log['license_plate']
        if plate not in stats:
            stats[plate] = {
                'plate_number': plate,
                'detection_count': 0,
                'first_seen': log['datetime'],
                'last_seen': log['datetime'],
                'image_path': log['image_path']
            }
        stats[plate]['detection_count'] += 1
        stats[plate]['last_seen'] = log['datetime']
    
    formatted = []
    for idx, (plate, data) in enumerate(stats.items(), 1):
        formatted.append({
            'serial_no': idx,
            'plate_number': plate,
            'detection_count': data['detection_count'],
            'first_seen': data['first_seen'],
            'last_seen': data['last_seen'],
            'image_path': data['image_path']
        })
    
    return jsonify({
        'success': True,
        'statistics': formatted
    })

@app.route('/get_detection_summary', methods=['GET'])
def get_detection_summary():
    return jsonify({
        'success': True,
        'summary': {
            'total_detections': len(detection_logs),
            'unique_plates': len(set([log['license_plate'] for log in detection_logs]))
        }
    })

@app.route('/download_logs', methods=['GET'])
def download_logs():
    if not detection_logs:
        return jsonify({'error': 'No logs'}), 404
    
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(['Serial No', 'Car ID', 'License Plate', 'Date & Time', 'Position X', 'Position Y', 'Image Path'])
    
    for log in detection_logs:
        writer.writerow([
            log['serial_no'],
            log['car_id'],
            log['license_plate'],
            log['datetime'],
            log['position_x'],
            log['position_y'],
            log['image_path']
        ])
    
    output.seek(0)
    return send_file(
        io.BytesIO(output.getvalue().encode('utf-8')),
        mimetype='text/csv',
        as_attachment=True,
        download_name=f'plates_{datetime.now().strftime("%Y%m%d_%H%M%S")}.csv'
    )

@app.route('/clear_logs', methods=['POST'])
def clear_logs():
    global detection_logs, detection_counter
    detection_logs = []
    detection_counter = 0
    return jsonify({'success': True})

if __name__ == '__main__':
    print("=" * 60)
    print("🚀 Accurate License Plate Detection System")
    print("=" * 60)
    print("🌐 http://localhost:5000")
    print("📊 Dashboard: http://localhost:5000/dashboard")
    print("=" * 60)
    app.run(debug=True, host='0.0.0.0', port=5000, threaded=True)