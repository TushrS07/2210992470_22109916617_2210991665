#!/usr/bin/env python3
"""
OCR Text Extraction using EasyOCR - Better for degraded/tilted images
EasyOCR is a deep learning model that handles poor quality better than Tesseract
"""

import cv2
import easyocr
from pathlib import Path
import glob

print("\n" + "=" * 80)
print("OCR TEXT EXTRACTION - EasyOCR (Deep Learning Based)")
print("Better for: Tilted text, degraded images, multiple languages")
print("=" * 80)

# Find images
external_dir = Path("external_images")
external_dir.mkdir(exist_ok=True)

supported_formats = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff', '*.JPG', '*.PNG']
image_files = []
for fmt in supported_formats:
    image_files.extend(glob.glob(str(external_dir / fmt)))

if not image_files:
    print("[ERROR] No images found in external_images folder!")
    exit(1)

print(f"[OK] Found {len(image_files)} image(s)")
print("[INIT] Loading EasyOCR model (this may take a moment)...\n")

# Initialize EasyOCR reader
try:
    reader = easyocr.Reader(['en'], gpu=False)
    print("[OK] EasyOCR model loaded\n")
except Exception as e:
    print(f"[ERROR] Failed to load EasyOCR: {e}")
    exit(1)

# Output directory
output_dir = Path("ocr_results")
output_dir.mkdir(exist_ok=True)

# Results file
results_file = output_dir / "easyocr_extraction_results.txt"

with open(results_file, 'w', encoding='utf-8') as f:
    f.write("OCR TEXT EXTRACTION RESULTS - EasyOCR\n")
    f.write("Deep Learning Based OCR (Better for degraded images)\n")
    f.write("=" * 80 + "\n\n")
    
    total_chars = 0
    
    for image_path in image_files:
        print(f"[PROCESSING] {Path(image_path).name}")
        
        try:
            # Read image
            img = cv2.imread(str(image_path))
            print(f"  Size: {img.shape}")
            
            # OCR with EasyOCR
            print(f"  Running EasyOCR...")
            results = reader.readtext(str(image_path), detail=1)
            
            # Extract text
            extracted_text = ""
            for detection in results:
                text = detection[1]
                confidence = detection[2]
                extracted_text += text + " "
            
            extracted_text = extracted_text.strip()
            
            print(f"  Extracted: {len(extracted_text)} characters")
            print(f"  Preview: {extracted_text[:80]}...\n")
            
            total_chars += len(extracted_text)
            
            # Write results
            f.write(f"File: {Path(image_path).name}\n")
            f.write(f"  Image size: {img.shape}\n")
            f.write(f"  Characters extracted: {len(extracted_text)}\n")
            f.write(f"  Detections: {len(results)}\n")
            f.write(f"\n")
            f.write(f"  EXTRACTED TEXT:\n")
            f.write(f"  " + "-" * 76 + "\n")
            
            if extracted_text:
                f.write(f"  {extracted_text}\n")
            else:
                f.write(f"  [NO TEXT FOUND]\n")
            
            f.write(f"  " + "-" * 76 + "\n\n")
            
            # Detailed results with confidence
            f.write(f"  DETAILED RESULTS (with confidence scores):\n")
            f.write(f"  " + "-" * 76 + "\n")
            for idx, detection in enumerate(results, 1):
                text = detection[1]
                confidence = detection[2]
                f.write(f"  [{idx}] \"{text}\" (confidence: {confidence:.2%})\n")
            f.write(f"  " + "-" * 76 + "\n\n")
            f.write(f"{'='*80}\n\n")
            
        except Exception as e:
            print(f"  [ERROR] {str(e)}\n")
            f.write(f"File: {Path(image_path).name}\n")
            f.write(f"  ERROR: {str(e)}\n\n")

print(f"\n[OK] Results saved to: {results_file}")
print(f"[SUMMARY] Total characters extracted: {total_chars}")
print("\n" + "=" * 80)
print("View the results:")
print(f"  cat ocr_results\\easyocr_extraction_results.txt")
print("=" * 80 + "\n")
