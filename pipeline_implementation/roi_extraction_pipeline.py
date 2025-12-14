from ultralytics import YOLO
import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
import time

# 1. Configuration & Parameters
WEIGHTS_PATH = r"training_runs\seg_model_e200_s640_tuned\weights\best.pt"
TEST_IMAGE_PATH = r"C:\Users\Lucifer\Downloads\snake.jpg"
DEVICE = 0
CONF_THRESHOLD = 0.50

# DEBUG SETTINGS
DEBUG_PLOT_RAW_MASK = True
MIN_IMGSZ = 640

# CONFIGS
BASE_PADDING_FACTOR = 1.3  
TIGHT_PADDING_FACTOR = 1.05
AR_THRESHOLD = 1.5 

# 2. Main Processing Logic
def process_and_crop(model, input_path, output_dir="inferred_crops_clahe"):
    start_time = time.time()

    print(f"\nStarting CLAHE-Enhanced Inference on {os.path.basename(input_path)}...")
    
    img = cv2.imread(input_path)
    
    if img is None:
        return "Error: Could not read image file. Check path and format."

    if len(img.shape) != 3 or min(img.shape[:2]) < 10:
        return "ERROR: I/O Integrity Failure. Image is corrupted, grayscale, or too small."

    orig_h, orig_w = img.shape[:2]

    # CLAHE Adaptive Contrast Enhancement
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    cl = clahe.apply(l_channel)

    limg = cv2.merge((cl, a_channel, b_channel))
    img_enhanced = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)
    print("Pre-processing: Applied CLAHE Contrast Enhancement.")

    # Adaptive imgsz Selection
    ADAPTIVE_IMGSZ = MIN_IMGSZ if max(orig_h, orig_w) <= 1280 else 800 
    print(f"Using Adaptive imgsz: {ADAPTIVE_IMGSZ}x{ADAPTIVE_IMGSZ}")
    
    try:
        results = model.predict(
            source=img_enhanced,
            conf=CONF_THRESHOLD, 
            imgsz=ADAPTIVE_IMGSZ, 
            device=DEVICE,
            verbose=False
        )
    except Exception as e:
        return f"HARDWARE/INFERENCE FAILURE: Prediction crashed before returning a result. Error: {e}"
    
    if not results or not results[0].masks:
        return "ERROR: Model Generalization Failure. No snake detected."

    r = results[0]
    
    mask = np.zeros((orig_h, orig_w), dtype=np.uint8)
    polygon = r.masks.xy[0]
    cv2.fillPoly(mask, [polygon.astype(np.int32)], 1)
    
    # --- DEBUG CLAUSE: Plot Raw Mask Output ---
    if DEBUG_PLOT_RAW_MASK:
        plt.figure(figsize=(10, 8))
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mask_overlay_visual = np.zeros_like(img_rgb, dtype=np.uint8)
        mask_overlay_visual[mask == 1] = [255, 0, 0] 
        blended_img = cv2.addWeighted(img_rgb, 0.7, mask_overlay_visual, 0.3, 0)
        plt.imshow(blended_img)
        plt.title(f"DEBUG (CLAHE): Raw Mask (Prediction on Enhanced Image)")
        plt.axis("off")
        plt.show(block=True)
    
    # Mask Topology Refinement
    initial_mask_area = np.sum(mask) 

    k_size = max(5, int(min(orig_h, orig_w) * 0.02)) 
    kernel = np.ones((k_size, k_size), np.uint8)

    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel) 
    mask = cv2.dilate(mask, kernel, iterations=1)
    
    healed_mask_area = np.sum(mask) 

    healing_percent = ((healed_mask_area - initial_mask_area) / initial_mask_area) * 100 if initial_mask_area > 0 else 0
    if healing_percent > 0.05: 
        print(f"Mask Healing Applied: Fragmentation fixed, area increased by {healing_percent:.2f}%.")
    
    # High-Fidelity ROI Extraction
    ys, xs = np.where(mask == 1)
    if len(xs) == 0: return "ERROR: Healing failed: no pixels left."

    x1, x2 = xs.min(), xs.max()
    y1, y2 = ys.min(), ys.max()

    bw, bh = x2 - x1, y2 - y1
    
    if bh == 0 or bw == 0: 
        padh_factor = BASE_PADDING_FACTOR
        padw_factor = BASE_PADDING_FACTOR
        aspect_ratio = 1.0 
    else:
        aspect_ratio = bw / bh
    
    # Decide padding factors based on shape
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
    
    print(f"Aspect Ratio: {aspect_ratio:.2f}. Applied Padding: W={padw_factor:.2f}x, H={padh_factor:.2f}x")

    px1 = max(0, x1 - padw)
    py1 = max(0, y1 - padh)
    px2 = min(orig_w, x2 + padw)
    py2 = min(orig_h, y2 + padh)

    if px1 >= px2 or py1 >= py2:
        return "ERROR: Final ROI has zero or negative dimensions (px1 >= px2 or py1 >= py2). Check model mask output."

    crop = img[py1:py2, px1:px2] 
    
    end_time = time.time()
    total_time = end_time - start_time
    pipeline_fps = 1.0 / total_time
    print(f"Pipeline Execution Time: {total_time:.4f} seconds ({pipeline_fps:.2f} FPS).")

    os.makedirs(output_dir, exist_ok=True)
    output_filename = os.path.join(output_dir, f"snake_roi_cropped_{os.path.basename(input_path)}")
    cv2.imwrite(output_filename, crop)
    
    print(f"ROI extracted and saved: {output_filename}")
    return crop

if __name__ == "__main__":
    
    try:
        # Load the trained model
        print(f"Loading model from: {WEIGHTS_PATH}")
        model = YOLO(WEIGHTS_PATH)
        
        # Process and crop the image
        cropped_roi = process_and_crop(model, TEST_IMAGE_PATH)
        
        if isinstance(cropped_roi, np.ndarray):
            img_rgb = cv2.cvtColor(cropped_roi, cv2.COLOR_BGR2RGB)
            plt.figure(figsize=(10, 8))
            plt.imshow(img_rgb)
            plt.title(f"Stage 3 Output: High-Fidelity Crop ({cropped_roi.shape[1]}x{cropped_roi.shape[0]})")
            plt.axis("off")
            plt.show(block=True) 
        elif isinstance(cropped_roi, str):
            print(f"\n--- Pipeline STOPPED ---\nResult: {cropped_roi}")

    except FileNotFoundError:
        print("\nERROR: File Not Found.")
        print("Please check the WEIGHTS_PATH and TEST_IMAGE_PATH.")
    except Exception as e:
        print(f"\nAn unexpected error occurred: {e}")