#!/usr/bin/env python3
"""
Test OCR text extraction on the user's provided image
Enhanced preprocessing for tilted, degraded text
"""

import cv2
import numpy as np
import pytesseract
from pathlib import Path
import glob

print("\n" + "=" * 80)
print("OCR TEXT EXTRACTION TEST - Enhanced Preprocessing")
print("=" * 80)

# Find images
external_dir = Path("external_images")
external_dir.mkdir(exist_ok=True)

# Find image files
supported_formats = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff', '*.JPG', '*.PNG']
image_files = []
for fmt in supported_formats:
    image_files.extend(glob.glob(str(external_dir / fmt)))

if not image_files:
    print("[ERROR] No images found in external_images folder!")
    exit(1)

print(f"\n[OK] Found {len(image_files)} image(s)\n")

# Deskew function
def deskew_image(image):
    """Fix rotated/tilted text"""
    try:
        h, w = image.shape
        _, binary = cv2.threshold(image, 150, 255, cv2.THRESH_BINARY_INV)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return image, 0.0
        
        largest_contour = max(contours, key=cv2.contourArea)
        rect = cv2.minAreaRect(largest_contour)
        
        angle = 0.0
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
            return rotated, angle
        
        return image, angle
    except Exception as e:
        return image, 0.0

# Preprocessing function
def preprocess_for_ocr(image_path):
    """Enhanced preprocessing for difficult OCR images"""
    
    print(f"\n[PROCESSING] {Path(image_path).name}")
    print("-" * 80)
    
    # Load
    img = cv2.imread(str(image_path))
    print(f"  [1] Loaded: {img.shape}")
    
    # Grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    print(f"  [2] Grayscale: {gray.shape}")
    
    # Deskew
    gray, angle = deskew_image(gray)
    print(f"  [3] Deskewed: {angle:.1f}°")
    
    # Upscale
    h, w = gray.shape
    original_h, original_w = h, w
    if h < 300 or w < 300:
        scale = max(300 / h, 300 / w)
        new_h, new_w = int(h * scale), int(w * scale)
        gray = cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
        print(f"  [4] Upscaled: {scale:.1f}x → {gray.shape}")
    else:
        print(f"  [4] No upscale needed ({gray.shape})")
    
    # Bilateral filter
    filtered = cv2.bilateralFilter(gray, 9, 75, 75)
    print(f"  [5] Bilateral filter: noise reduced")
    
    # CLAHE
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(filtered)
    print(f"  [6] CLAHE: contrast enhanced")
    
    # Adaptive threshold
    thresh = cv2.adaptiveThreshold(
        enhanced, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        15, 10
    )
    print(f"  [7] Adaptive threshold: binarized")
    
    # Morphological
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=1)
    cleaned = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel, iterations=1)
    print(f"  [8] Morphological ops: cleaned")
    
    # Denoise
    denoised = cv2.fastNlMeansDenoising(cleaned, None, h=10, templateWindowSize=7, searchWindowSize=21)
    print(f"  [9] Denoise: final cleanup")
    
    return img, denoised

# Output directory
output_dir = Path("ocr_results")
output_dir.mkdir(exist_ok=True)

# Results file
results_file = output_dir / "text_extraction_test_results.txt"

with open(results_file, 'w', encoding='utf-8') as f:
    f.write("OCR TEXT EXTRACTION TEST RESULTS\n")
    f.write("Enhanced Preprocessing for Tilted, Low-Quality Images\n")
    f.write("=" * 80 + "\n\n")
    
    for image_path in image_files[:3]:  # Test first 3 images
        try:
            original, preprocessed = preprocess_for_ocr(image_path)
            
            # Save preprocessed
            prep_path = output_dir / f"test_preprocessed_{Path(image_path).name}"
            cv2.imwrite(str(prep_path), preprocessed)
            print(f"  [SAVE] {prep_path.name}")
            
            # Extract text
            print(f"  [OCR] Extracting text with Tesseract...")
            text = pytesseract.image_to_string(preprocessed)
            
            # Write results
            f.write(f"Image: {Path(image_path).name}\n")
            f.write(f"  Size: {original.shape}\n")
            f.write(f"  Preprocessed size: {preprocessed.shape}\n")
            f.write(f"  Text length: {len(text)} characters\n")
            f.write(f"\n  EXTRACTED TEXT:\n")
            f.write(f"  " + "-" * 76 + "\n")
            
            if text.strip():
                # Write text with proper formatting
                for line in text.split('\n'):
                    if line.strip():
                        f.write(f"  {line}\n")
            else:
                f.write(f"  [NO TEXT FOUND]\n")
            
            f.write(f"  " + "-" * 76 + "\n\n")
            
            print(f"  [RESULT] {len(text)} characters extracted")
            
        except Exception as e:
            print(f"  [ERROR] {str(e)}")
            f.write(f"Image: {Path(image_path).name}\n")
            f.write(f"  ERROR: {str(e)}\n\n")

print(f"\n[OK] Results saved to: {results_file}\n")
print("=" * 80)
print("\nYou can now view:")
print(f"  1. Extracted text: {results_file}")
print(f"  2. Preprocessed images: ocr_results/test_preprocessed_*.png")
print("\nTo process all images with full OCR suite, run: python run_all.py")
print("=" * 80 + "\n")
