# app.py
from flask import Flask, render_template, request, redirect, url_for, jsonify
import os
import cv2
import numpy as np
import time
from ultralytics import YOLO
import base64
from io import BytesIO

# Flask App Setup
app = Flask(__name__)
# Set maximum allowed content size
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024 

# Define paths
UPLOAD_FOLDER = 'uploads'
PROCESSED_FOLDER = 'processed'
WEIGHTS_PATH = os.path.join("model", "best.pt") 

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['PROCESSED_FOLDER'] = PROCESSED_FOLDER

# Create necessary directories
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(PROCESSED_FOLDER, exist_ok=True)
os.makedirs("model", exist_ok=True)

# Allowed file extensions
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'webp'}

# AI/Model Configuration
DEVICE = 'cpu'
CONF_THRESHOLD = 0.50
MIN_IMGSZ = 640
BASE_PADDING_FACTOR = 1.3  
TIGHT_PADDING_FACTOR = 1.05
AR_THRESHOLD = 1.5 

# Global model instance
model = None

def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


# Image Utility Functions
def img_to_base64(img_array, format='jpeg'):
    """Converts a BGR OpenCV image array to a base64 string for HTML display."""
    img_rgb = cv2.cvtColor(img_array, cv2.COLOR_BGR2RGB)
    is_success, buffer = cv2.imencode(f".{format}", img_rgb)
    if is_success:
        return base64.b64encode(buffer).decode('utf-8')
    return None

def create_mask_overlay_image(original_img, mask):
    """Creates a blended image of the original image and the mask."""
    img_rgb = cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB)
    mask_overlay_visual = np.zeros_like(img_rgb, dtype=np.uint8)
    mask_overlay_visual[mask == 1] = [255, 0, 0] 
    blended_img = cv2.addWeighted(img_rgb, 0.7, mask_overlay_visual, 0.3, 0)
    return cv2.cvtColor(blended_img, cv2.COLOR_RGB2BGR)

# Core Processing Logic
def process_and_crop(model, input_path):
    start_time = time.time()
    img = cv2.imread(input_path)
    
    if img is None: return {"status": "error", "message": "Could not read image file."}
    if len(img.shape) != 3 or min(img.shape[:2]) < 10: 
        return {"status": "error", "message": "I/O Integrity Failure. Image corrupted or too small."}
        
    orig_h, orig_w = img.shape[:2]

    # CLAHE Adaptive Contrast Enhancemen
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    cl = clahe.apply(l_channel)
    limg = cv2.merge((cl, a_channel, b_channel))
    img_enhanced = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)
    
    # Adaptive imgsz Selection
    adaptive_imgsz = MIN_IMGSZ if max(orig_h, orig_w) <= 1280 else 800 
    
    # Run Inference
    try:
        results = model.predict(
            source=img_enhanced, 
            conf=CONF_THRESHOLD, 
            imgsz=adaptive_imgsz, 
            device=DEVICE,
            verbose=False
        )
    except Exception as e:
        return {"status": "error", "message": f"HARDWARE/INFERENCE FAILURE: {e}"}
    
    if not results or not results[0].masks:
        return {"status": "error", "message": "Model Generalization Failure. No object detected."}

    r = results[0]
    mask = np.zeros((orig_h, orig_w), dtype=np.uint8)
    polygon = r.masks.xy[0]          
    cv2.fillPoly(mask, [polygon.astype(np.int32)], 1)
    
    initial_mask_area = np.sum(mask) 

    # Mask Topology Refinement
    k_size = max(5, int(min(orig_h, orig_w) * 0.02)) 
    kernel = np.ones((k_size, k_size), np.uint8)

    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel) 
    mask = cv2.dilate(mask, kernel, iterations=1)
    
    healed_mask_area = np.sum(mask) 

    healing_percent = ((healed_mask_area - initial_mask_area) / initial_mask_area) * 100 if initial_mask_area > 0 else 0
    
    # High-Fidelity ROI Extraction
    ys, xs = np.where(mask == 1)
    if len(xs) == 0: return {"status": "error", "message": "Healing failed: no pixels left."}

    x1, x2 = xs.min(), xs.max()
    y1, y2 = ys.min(), ys.max()

    bw, bh = x2 - x1, y2 - y1
    
    # DYNAMIC PADDING LOGIC 
    if bh == 0 or bw == 0: 
        padh_factor = BASE_PADDING_FACTOR
        padw_factor = BASE_PADDING_FACTOR
        aspect_ratio = 1.0 
    else:
        aspect_ratio = bw / bh
    
    if aspect_ratio >= AR_THRESHOLD:
        padh_factor = BASE_PADDING_FACTOR 
        padw_factor = TIGHT_PADDING_FACTOR
    elif aspect_ratio <= (1 / AR_THRESHOLD):
        padh_factor = TIGHT_PADDING_FACTOR
        padw_factor = BASE_PADDING_FACTOR
    else:
        padh_factor = BASE_PADDING_FACTOR
        padw_factor = BASE_PADDING_FACTOR

    padw = int(bw * (padw_factor - 1) / 2) 
    padh = int(bh * (padh_factor - 1) / 2)
    
    px1 = max(0, x1 - padw)
    py1 = max(0, y1 - padh)
    px2 = min(orig_w, x2 + padw)
    py2 = min(orig_h, y2 + padh)

    if px1 >= px2 or py1 >= py2:
        return {"status": "error", "message": "Final ROI has zero or negative dimensions."}

    cropped_roi = img[py1:py2, px1:px2] 
    
    # --- Final Output & Benchmarking ---
    end_time = time.time()
    total_time = end_time - start_time
    pipeline_fps = 1.0 / total_time
    masked_img = create_mask_overlay_image(img, mask)

    results = {
        "status": "success",
        "original_img_base64": img_to_base64(img),
        "masked_img_base64": img_to_base64(masked_img),
        "cropped_img_base64": img_to_base64(cropped_roi),
        "info": {
            "adaptive_imgsz": f"{adaptive_imgsz}x{adaptive_imgsz}",
            "healing_info": f"Fragmentation fixed, area increased by {healing_percent:.2f}%.",
            "aspect_ratio": f"{aspect_ratio:.2f}",
            "padding_info": f"W={padw_factor:.2f}x, H={padh_factor:.2f}x",
            "execution_time": f"{total_time:.4f} seconds ({pipeline_fps:.2f} FPS).",
        }
    }
    return results

# Model Loading Function
def load_model():
    """Load the model only once when the application starts."""
    global model
    try:
        print(f"Loading model from: {WEIGHTS_PATH}")
        model = YOLO(WEIGHTS_PATH)
        print("YOLO Model loaded successfully.")
    except FileNotFoundError:
        print(f"FATAL ERROR: Model weights not found at {WEIGHTS_PATH}")
        model = None
    except Exception as e:
        print(f"An unexpected error occurred during model loading: {e}")
        model = None

# Flask Routes
@app.route('/', methods=['GET', 'POST'])
def upload_file():
    if request.method == 'POST':
        if 'file' not in request.files:
            return render_template('index.html', error="No file part in the request.")
        
        file = request.files['file']
        
        if file.filename == '':
            return render_template('index.html', error="No selected file.")
        
        if file and allowed_file(file.filename):
            filename = file.filename
            input_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            
            try:
                file.save(input_path)
                
                if model is None:
                    return render_template('index.html', error="AI Model is not loaded. Check server logs for file path errors and ensure 'model/best.pt' exists.")
                    
                results = process_and_crop(model, input_path)
                
                os.remove(input_path) 
                
                if results['status'] == 'success':
                    return render_template('index.html', 
                                           info=results['info'],
                                           orig_img=results['original_img_base64'],
                                           masked_img=results['masked_img_base64'],
                                           cropped_img=results['cropped_img_base64'])
                else:
                    return render_template('index.html', error=results['message'])
            
            except Exception as e:
                return render_template('index.html', error=f"Server error during processing: {e}")

        else:
            return render_template('index.html', error="Invalid file type. Only PNG, JPG, JPEG, WEBP are allowed.")

    return render_template('index.html')

if __name__ == '__main__':
    load_model()
    app.run(debug=True, host='0.0.0.0', port=5000, threaded=True)