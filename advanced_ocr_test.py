#!/usr/bin/env python3
"""
Advanced OCR Text Extraction - Better handling of degraded images
Uses multiple strategies to maximize text extraction accuracy
"""

import cv2
import numpy as np
import pytesseract
from pathlib import Path
import glob

print("\n" + "=" * 80)
print("ADVANCED OCR TEXT EXTRACTION - Multiple Enhancement Strategies")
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

print(f"\n[OK] Found {len(image_files)} image(s)\n")

def strategy_1_standard(image_path):
    """Strategy 1: Standard preprocessing"""
    img = cv2.imread(str(image_path))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Simple threshold
    _, thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
    return thresh, "Standard Threshold"

def strategy_2_adaptive(image_path):
    """Strategy 2: Adaptive thresholding"""
    img = cv2.imread(str(image_path))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Adaptive threshold
    thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
    return thresh, "Adaptive Threshold"

def strategy_3_clahe(image_path):
    """Strategy 3: CLAHE (Contrast Limited Adaptive Histogram Equalization)"""
    img = cv2.imread(str(image_path))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # CLAHE
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    
    # Threshold
    _, thresh = cv2.threshold(enhanced, 127, 255, cv2.THRESH_BINARY)
    return thresh, "CLAHE + Threshold"

def strategy_4_aggressive(image_path):
    """Strategy 4: Aggressive enhancement for degraded images"""
    img = cv2.imread(str(image_path))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Equalize histogram
    equalized = cv2.equalizeHist(gray)
    
    # CLAHE on top
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(equalized)
    
    # Bilateral filter
    filtered = cv2.bilateralFilter(enhanced, 9, 75, 75)
    
    # Adaptive threshold with larger block
    thresh = cv2.adaptiveThreshold(filtered, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 21, 10)
    
    # Morphological cleanup
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    
    return thresh, "Aggressive Enhancement"

def strategy_5_invert(image_path):
    """Strategy 5: Invert and process (sometimes helps with certain images)"""
    img = cv2.imread(str(image_path))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Invert
    inverted = cv2.bitwise_not(gray)
    
    # Adaptive threshold
    thresh = cv2.adaptiveThreshold(inverted, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
    
    return thresh, "Inverted + Adaptive"

# Output directory
output_dir = Path("ocr_results")
output_dir.mkdir(exist_ok=True)

# Results file
results_file = output_dir / "advanced_ocr_results.txt"

with open(results_file, 'w', encoding='utf-8') as f:
    f.write("ADVANCED OCR TEXT EXTRACTION - MULTIPLE STRATEGIES\n")
    f.write("=" * 80 + "\n\n")
    
    for image_path in image_files[:3]:
        print(f"\n[TESTING] {Path(image_path).name}")
        print("-" * 80)
        
        img = cv2.imread(str(image_path))
        f.write(f"Image: {Path(image_path).name}\n")
        f.write(f"  Original size: {img.shape}\n")
        f.write(f"\n")
        
        strategies = [
            strategy_1_standard,
            strategy_2_adaptive,
            strategy_3_clahe,
            strategy_4_aggressive,
            strategy_5_invert
        ]
        
        results_dict = {}
        
        for idx, strategy_func in enumerate(strategies, 1):
            try:
                processed, strategy_name = strategy_func(image_path)
                
                # Save intermediate image
                prep_path = output_dir / f"strategy_{idx}_{Path(image_path).stem}.png"
                cv2.imwrite(str(prep_path), processed)
                
                # Extract text
                text = pytesseract.image_to_string(processed)
                text_clean = text.strip()
                
                results_dict[strategy_name] = text_clean
                
                print(f"  [{idx}] {strategy_name}")
                print(f"      Extracted: {len(text_clean)} characters")
                print(f"      Preview: {text_clean[:60]}...")
                
                # Write to file
                f.write(f"  [STRATEGY {idx}] {strategy_name}\n")
                f.write(f"    Characters: {len(text_clean)}\n")
                f.write(f"    Text:\n")
                if text_clean:
                    for line in text_clean.split('\n'):
                        if line.strip():
                            f.write(f"      {line}\n")
                else:
                    f.write(f"      [NO TEXT FOUND]\n")
                f.write(f"\n")
                
            except Exception as e:
                print(f"  [{idx}] Error: {e}")
                f.write(f"  [STRATEGY {idx}] ERROR: {e}\n\n")
        
        # Find best result
        best_strategy = max(results_dict.items(), key=lambda x: len(x[1]))
        print(f"\n  [BEST] {best_strategy[0]} ({len(best_strategy[1])} chars)")
        
        f.write(f"  [RECOMMENDATION] Best result: {best_strategy[0]}\n")
        f.write(f"    Use this preprocessing strategy for similar images\n")
        f.write(f"\n{'='*80}\n\n")

print(f"\n[OK] Advanced results saved to: {results_file}\n")
print("="*80)
print("\nRecommendations:")
print("  1. Check advanced_ocr_results.txt to see all 5 strategies")
print("  2. Note which strategy works best for your image type")
print("  3. Strategy images saved: strategy_1_*.png through strategy_5_*.png")
print("  4. Compare extracted text quality from each strategy")
print("="*80 + "\n")
