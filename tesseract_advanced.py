#!/usr/bin/env python3
"""
Tesseract OCR with Advanced Configuration
Uses custom configuration for better extraction on difficult images
"""

import cv2
import pytesseract
from pathlib import Path
import glob

print("\n" + "=" * 80)
print("ADVANCED TESSERACT OCR - Custom Configuration for Difficult Images")
print("=" * 80)

# Find images
external_dir = Path("external_images")
external_dir.mkdir(exist_ok=True)

supported_formats = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff', '*.JPG', '*.PNG']
image_files = []
for fmt in supported_formats:
    image_files.extend(glob.glob(str(external_dir / fmt)))

if not image_files:
    print("[ERROR] No images found!")
    exit(1)

print(f"[OK] Found {len(image_files)} image(s)\n")

# Output directory
output_dir = Path("ocr_results")
output_dir.mkdir(exist_ok=True)

def preprocess_aggressive(image):
    """Aggressive preprocessing"""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Invert if needed
    _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
    
    # Count black vs white pixels
    black_count = cv2.countNonZero(255 - binary)
    white_count = cv2.countNonZero(binary)
    
    if black_count > white_count:
        # More black, keep as is
        gray = 255 - gray
    
    # Upscale
    h, w = gray.shape
    if h < 400 or w < 400:
        scale = max(400 / h, 400 / w)
        gray = cv2.resize(gray, (int(w*scale), int(h*scale)), interpolation=cv2.INTER_CUBIC)
    
    # Denoise
    gray = cv2.fastNlMeansDenoising(gray, None, h=10, templateWindowSize=7, searchWindowSize=21)
    
    # Enhance contrast
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    
    return gray

results_file = output_dir / "tesseract_advanced_results.txt"

with open(results_file, 'w', encoding='utf-8') as f:
    f.write("ADVANCED TESSERACT OCR RESULTS\n")
    f.write("Using custom PSM and OEM configurations for difficult images\n")
    f.write("=" * 80 + "\n\n")
    
    total_chars = 0
    
    for image_path in image_files:
        print(f"[PROCESSING] {Path(image_path).name}")
        
        try:
            img = cv2.imread(str(image_path))
            print(f"  Original size: {img.shape}")
            
            # Preprocess
            processed = preprocess_aggressive(img)
            print(f"  Preprocessed size: {processed.shape}")
            
            # Save preprocessed
            prep_path = output_dir / f"prep_advanced_{Path(image_path).name}"
            cv2.imwrite(str(prep_path), processed)
            
            # Try different PSM (Page Segmentation Mode) modes
            psm_modes = [
                (3, "Fully automatic page segmentation"),
                (6, "Assume single block of text"),
                (7, "Treat as single line of text"),
                (8, "Treat as single word"),
                (11, "Sparse text, find text in image"),
                (13, "Raw line. Treat as a line")
            ]
            
            f.write(f"File: {Path(image_path).name}\n")
            f.write(f"  Original size: {img.shape}\n")
            f.write(f"  Preprocessed size: {processed.shape}\n\n")
            
            best_text = ""
            best_mode = 0
            
            for psm, description in psm_modes:
                try:
                    # Tesseract configuration
                    config = f'--psm {psm} --oem 3'
                    text = pytesseract.image_to_string(processed, config=config)
                    text = text.strip()
                    
                    print(f"  PSM {psm}: {len(text)} chars")
                    f.write(f"  [PSM {psm}] {description}\n")
                    f.write(f"    Extracted: {len(text)} characters\n")
                    
                    if text:
                        f.write(f"    Text: {text[:150]}...\n" if len(text) > 150 else f"    Text: {text}\n")
                    
                    f.write(f"\n")
                    
                    if len(text) > len(best_text):
                        best_text = text
                        best_mode = psm
                        
                except Exception as e:
                    f.write(f"  [PSM {psm}] Error: {e}\n\n")
            
            if best_text:
                total_chars += len(best_text)
                print(f"  [BEST] PSM {best_mode}: {len(best_text)} chars\n")
                
                f.write(f"  [BEST RESULT] PSM Mode {best_mode}\n")
                f.write(f"  " + "=" * 76 + "\n")
                f.write(f"  {best_text}\n")
                f.write(f"  " + "=" * 76 + "\n\n")
            else:
                print(f"  [WARNING] No text extracted\n")
                f.write(f"  [NO TEXT FOUND]\n\n")
            
            f.write(f"{'='*80}\n\n")
            
        except Exception as e:
            print(f"  [ERROR] {e}\n")
            f.write(f"File: {Path(image_path).name}\n  ERROR: {e}\n\n")

print(f"\n[OK] Results saved: {results_file}")
print(f"[TOTAL] {total_chars} characters extracted\n")
print("=" * 80)
