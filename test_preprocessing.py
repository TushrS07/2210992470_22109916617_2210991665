# Quick test to verify enhanced OCR text extraction works

import cv2
import numpy as np
from pathlib import Path
import sys

# Add path
sys.path.insert(0, str(Path(__file__).parent))

print("Testing Enhanced OCR Preprocessing...")
print("=" * 80)

# Test with sample image
test_image_path = Path("external_images") / "stock_gs200.jpg"

if not test_image_path.exists():
    print(f"[INFO] No test image found at {test_image_path}")
    print("[INFO] Copy your test image to external_images folder")
    sys.exit(1)

# Load image
img = cv2.imread(str(test_image_path))
print(f"[OK] Loaded image: {test_image_path}")
print(f"    Size: {img.shape}")

# Create output directory
OUTPUT_DIR = Path("ocr_results")
OUTPUT_DIR.mkdir(exist_ok=True)

# Deskew function
def deskew_image(image):
    try:
        h, w = image.shape
        _, binary = cv2.threshold(image, 150, 255, cv2.THRESH_BINARY_INV)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return image
        
        largest_contour = max(contours, key=cv2.contourArea)
        angle = 0
        rect = cv2.minAreaRect(largest_contour)
        if rect[2] != 0:
            angle = rect[2]
            if angle > 45:
                angle = 90 - angle
        
        if abs(angle) > 1.0:
            center = (w // 2, h // 2)
            rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
            rotated = cv2.warpAffine(
                image, rotation_matrix, (w, h),
                borderMode=cv2.BORDER_REFLECT,
                flags=cv2.INTER_CUBIC
            )
            print(f"[OK] Deskewed by {angle:.1f}°")
            return rotated
        
        return image
    except Exception as e:
        print(f"[WARNING] Deskew failed: {e}")
        return image

# Preprocess function
def preprocess_for_ocr(image):
    # Convert to grayscale
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()
    
    print(f"[STEP 1] Grayscale conversion done")
    
    # Deskew
    gray = deskew_image(gray)
    
    # Upscale
    h, w = gray.shape
    if h < 200 or w < 200:
        scale = max(300 / h, 300 / w)
        new_h, new_w = int(h * scale), int(w * scale)
        gray = cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
        print(f"[STEP 2] Upscaled {scale:.1f}x to {gray.shape}")
    else:
        print(f"[STEP 2] Image size OK, no upscaling needed")
    
    # Bilateral filter
    filtered = cv2.bilateralFilter(gray, 9, 75, 75)
    print(f"[STEP 3] Bilateral filtering done")
    
    # CLAHE
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(filtered)
    print(f"[STEP 4] CLAHE contrast enhancement done")
    
    # Adaptive threshold
    thresh = cv2.adaptiveThreshold(
        enhanced, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        15, 10
    )
    print(f"[STEP 5] Adaptive thresholding done")
    
    # Morphological
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=1)
    cleaned = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel, iterations=1)
    print(f"[STEP 6] Morphological operations done")
    
    # Denoise
    denoised = cv2.fastNlMeansDenoising(cleaned, None, h=10, templateWindowSize=7, searchWindowSize=21)
    print(f"[STEP 7] Denoising done")
    
    return denoised

print("\n[PREPROCESSING] Starting enhanced pipeline...")
print("-" * 80)

# Apply preprocessing
preprocessed = preprocess_for_ocr(img)

print(f"\n[RESULT] Preprocessing complete!")
print(f"  Original size: {img.shape}")
print(f"  Final size: {preprocessed.shape}")

# Save result
output_path = OUTPUT_DIR / "TEST_preprocessed_image.jpg"
cv2.imwrite(str(output_path), preprocessed)
print(f"\n[OK] Saved preprocessed image: {output_path}")

print("\nNext: Check the preprocessed image and run: python run_all.py")
print("=" * 80)
