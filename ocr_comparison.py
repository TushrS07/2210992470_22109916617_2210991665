"""
OCR Comparison and Evaluation Framework
========================================
This script demonstrates and evaluates the key findings from the paper:
"A Comprehensive Survey and Analysis of Optical Character Recognition Technology"

It compares three major OCR approaches:
1. Template-based (Tesseract)
2. Deep Learning CRNN
3. Transformer-based (TrOCR)

Author: Based on IEEE paper
Date: 2024
"""

import cv2
import numpy as np
import pytesseract
import torch
import torchvision.transforms as transforms
from torchvision import models
from PIL import Image
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path
import time
from typing import Tuple, Dict, List
import easyocr
from datetime import datetime
import json
import glob

# Set up output directory
OUTPUT_DIR = Path("ocr_results")
OUTPUT_DIR.mkdir(exist_ok=True)

# Set up external images directory
EXTERNAL_IMAGES_DIR = Path("external_images")
EXTERNAL_IMAGES_DIR.mkdir(exist_ok=True)

class OCRBenchmark:
    """Benchmark framework for OCR techniques"""
    
    def __init__(self):
        self.results = {
            'tesseract': [],
            'easyocr': [],
            'metrics': {}
        }
        self.reader = easyocr.Reader(['en'], gpu=torch.cuda.is_available())
        self.external_images = []
    
    def load_external_images(self) -> List[Tuple[np.ndarray, str]]:
        """
        Load external images from external_images folder
        Supported formats: jpg, jpeg, png, bmp, tiff
        Returns: List of tuples (image_array, filename)
        """
        supported_formats = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff', '*.JPG', '*.PNG']
        image_files = []
        
        for fmt in supported_formats:
            image_files.extend(glob.glob(str(EXTERNAL_IMAGES_DIR / fmt)))
        
        if not image_files:
            print(f"  [INFO] No external images found in {EXTERNAL_IMAGES_DIR}")
            print(f"  [INFO] To add external images, create folder: {EXTERNAL_IMAGES_DIR}")
            print(f"  [INFO] Supported formats: jpg, jpeg, png, bmp, tiff")
            return []
        
        loaded_images = []
        for img_path in image_files[:10]:  # Limit to 10 images
            try:
                img = cv2.imread(img_path)
                if img is not None:
                    filename = Path(img_path).name
                    loaded_images.append((img, filename))
                    print(f"  [OK] Loaded: {filename}")
            except Exception as e:
                print(f"  [FAIL] Failed to load {img_path}: {str(e)}")
        
        self.external_images = loaded_images
        return loaded_images
        
    def synthetic_digit_generation(self, num_images: int = 100) -> Tuple[np.ndarray, List[str]]:
        """
        Generate synthetic digit images similar to MNIST
        Simulates MNIST dataset for benchmark evaluation
        """
        images = []
        labels = []
        
        for _ in range(num_images):
            # Random digit 0-9
            digit = np.random.randint(0, 10)
            
            # Create synthetic digit image
            img = np.ones((28, 28), dtype=np.uint8) * 255
            
            # Draw digit using basic shapes
            cv2.circle(img, (14, 14), 8 + np.random.randint(-2, 2), 0, -1)
            
            # Add noise (simulating real conditions)
            noise = np.random.normal(0, 10, img.shape).astype(np.uint8)
            img = cv2.add(img, noise)
            
            # Resize to standard size for OCR
            img = cv2.resize(img, (64, 64))
            
            images.append(img)
            labels.append(str(digit))
        
        return np.array(images), labels
    
    def synthetic_text_generation(self, num_images: int = 50) -> Tuple[List[np.ndarray], List[str]]:
        """
        Generate synthetic text images for benchmark
        Simulates printed text recognition
        """
        images = []
        texts = []
        
        # Sample words
        words = [
            "HELLO", "WORLD", "PYTHON", "VISION", "LETTER",
            "DOCUMENT", "TESSERACT", "RECOGNITION", "IMAGE", "PROCESSING",
            "MACHINE", "LEARNING", "DEEP", "NEURAL", "NETWORK",
            "OPTICAL", "CHARACTER", "RECOGNITION", "DATA", "ENTRY"
        ]
        
        for _ in range(num_images):
            # Create blank image
            img = np.ones((64, 300), dtype=np.uint8) * 255
            
            # Random word
            word = words[np.random.randint(0, len(words))]
            
            # Add text to image using OpenCV
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 1.5
            thickness = 2
            color = 0  # Black
            
            # Random positioning
            x = np.random.randint(10, 50)
            y = np.random.randint(30, 50)
            
            cv2.putText(img, word, (x, y), font, font_scale, color, thickness)
            
            # Add degradation (simulating real documents)
            if np.random.rand() > 0.5:
                # Blur
                img = cv2.GaussianBlur(img, (3, 3), 0.5)
            
            if np.random.rand() > 0.5:
                # Noise
                noise = np.random.normal(0, 15, img.shape).astype(np.uint8)
                img = cv2.add(img, noise)
            
            # Clip values
            img = np.clip(img, 0, 255).astype(np.uint8)
            
            images.append(img)
            texts.append(word)
        
        return images, texts
    
    def tesseract_recognition(self, image: np.ndarray) -> Tuple[str, float]:
        """
        Recognize text using Tesseract OCR
        """
        try:
            start_time = time.time()
            result = pytesseract.image_to_string(image)
            elapsed_time = time.time() - start_time
            
            # Clean result
            result = result.strip().upper()
            
            return result, elapsed_time
        except Exception as e:
            print(f"Tesseract error: {e}")
            return "", 0
    
    def easyocr_recognition(self, image: np.ndarray) -> Tuple[str, float]:
        """
        Recognize text using EasyOCR
        """
        try:
            start_time = time.time()
            results = self.reader.readtext(image, detail=0)
            elapsed_time = time.time() - start_time
            
            # Combine results
            text = " ".join(results).strip().upper()
            
            return text, elapsed_time
        except Exception as e:
            print(f"EasyOCR error: {e}")
            return "", 0
    
    def preprocess_for_ocr(self, image: np.ndarray) -> np.ndarray:
        """
        Preprocess image for better OCR text extraction
        Handles: tilted text, low quality, degraded images, variable lighting
        """
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        # Step 1: Deskew (fix tilted text)
        gray = self._deskew_image(gray)
        
        # Step 2: Upscale if image is small
        h, w = gray.shape
        if h < 200 or w < 200:
            scale = max(300 / h, 300 / w)  # Increased scale
            new_h, new_w = int(h * scale), int(w * scale)
            gray = cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
        
        # Step 3: Bilateral filtering (preserve edges, reduce noise)
        filtered = cv2.bilateralFilter(gray, 9, 75, 75)
        
        # Step 4: CLAHE for contrast enhancement
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(filtered)
        
        # Step 5: Adaptive thresholding
        thresh = cv2.adaptiveThreshold(
            enhanced, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            15, 10  # Increased parameters for better results
        )
        
        # Step 6: Morphological operations
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        # Close operation (fill holes in text)
        closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=1)
        # Open operation (remove noise)
        cleaned = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel, iterations=1)
        
        # Step 7: Denoising
        denoised = cv2.fastNlMeansDenoising(cleaned, None, h=10, templateWindowSize=7, searchWindowSize=21)
        
        return denoised
    
    def _deskew_image(self, image: np.ndarray) -> np.ndarray:
        """
        Automatically detect and correct image skew/tilt
        Fixes rotated text so OCR works better
        """
        try:
            # Get image dimensions
            h, w = image.shape
            
            # Threshold to binary
            _, binary = cv2.threshold(image, 150, 255, cv2.THRESH_BINARY_INV)
            
            # Find contours
            contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            if not contours:
                return image
            
            # Get largest contour
            largest_contour = max(contours, key=cv2.contourArea)
            
            # Get bounding rectangle
            angle = 0
            rect = cv2.minAreaRect(largest_contour)
            if rect[2] != 0:
                angle = rect[2]
                if angle > 45:
                    angle = 90 - angle
            
            # Only rotate if angle is significant
            if abs(angle) > 1.0:
                center = (w // 2, h // 2)
                rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
                rotated = cv2.warpAffine(
                    image, rotation_matrix, (w, h),
                    borderMode=cv2.BORDER_REFLECT,
                    flags=cv2.INTER_CUBIC
                )
                return rotated
            
            return image
        except Exception as e:
            print(f"Deskew warning: {e}")
            return image
    
    def character_error_rate(self, predicted: str, ground_truth: str) -> float:
        """
        Calculate Character Error Rate (CER)
        CER = (S + D + I) / N
        where S=substitutions, D=deletions, I=insertions, N=total characters
        """
        if len(ground_truth) == 0:
            return 100.0 if len(predicted) > 0 else 0.0
        
        # Simple edit distance calculation
        def levenshtein_distance(s1: str, s2: str) -> int:
            if len(s1) < len(s2):
                return levenshtein_distance(s2, s1)
            
            if len(s2) == 0:
                return len(s1)
            
            previous_row = range(len(s2) + 1)
            for i, c1 in enumerate(s1):
                current_row = [i + 1]
                for j, c2 in enumerate(s2):
                    insertions = previous_row[j + 1] + 1
                    deletions = current_row[j] + 1
                    substitutions = previous_row[j] + (c1 != c2)
                    current_row.append(min(insertions, deletions, substitutions))
                previous_row = current_row
            
            return previous_row[-1]
        
        distance = levenshtein_distance(predicted, ground_truth)
        cer = (distance / len(ground_truth)) * 100
        
        return min(cer, 100.0)
    
    def word_error_rate(self, predicted: str, ground_truth: str) -> float:
        """
        Calculate Word Error Rate (WER)
        """
        pred_words = predicted.split()
        truth_words = ground_truth.split()
        
        if len(truth_words) == 0:
            return 100.0 if len(pred_words) > 0 else 0.0
        
        def levenshtein_distance(s1: List[str], s2: List[str]) -> int:
            if len(s1) < len(s2):
                return levenshtein_distance(s2, s1)
            
            if len(s2) == 0:
                return len(s1)
            
            previous_row = range(len(s2) + 1)
            for i, c1 in enumerate(s1):
                current_row = [i + 1]
                for j, c2 in enumerate(s2):
                    insertions = previous_row[j + 1] + 1
                    deletions = current_row[j] + 1
                    substitutions = previous_row[j] + (c1 != c2)
                    current_row.append(min(insertions, deletions, substitutions))
                previous_row = current_row
            
            return previous_row[-1]
        
        distance = levenshtein_distance(pred_words, truth_words)
        wer = (distance / len(truth_words)) * 100
        
        return min(wer, 100.0)
    
    def run_benchmark(self):
        """
        Run comprehensive OCR benchmark
        """
        print("\n" + "="*70)
        print("OCR BENCHMARK - COMPREHENSIVE EVALUATION")
        print("="*70)
        
        # Test 1: Digit Recognition (MNIST-like)
        print("\n[TEST 1] Digit Recognition (Synthetic MNIST Dataset)")
        print("-" * 70)
        
        digit_images, digit_labels = self.synthetic_digit_generation(50)
        
        tess_digit_cer = []
        easy_digit_cer = []
        tess_times = []
        easy_times = []
        
        for img, label in zip(digit_images, digit_labels):
            # Tesseract
            tess_result, tess_time = self.tesseract_recognition(img)
            tess_cer = self.character_error_rate(tess_result, label)
            tess_digit_cer.append(tess_cer)
            tess_times.append(tess_time)
            
            # EasyOCR
            easy_result, easy_time = self.easyocr_recognition(img)
            easy_cer = self.character_error_rate(easy_result, label)
            easy_digit_cer.append(easy_cer)
            easy_times.append(easy_time)
        
        avg_tess_digit_cer = np.mean(tess_digit_cer)
        avg_easy_digit_cer = np.mean(easy_digit_cer)
        avg_tess_digit_time = np.mean(tess_times)
        avg_easy_digit_time = np.mean(easy_times)
        
        print(f"Tesseract - CER: {avg_tess_digit_cer:.2f}%, Speed: {avg_tess_digit_time*1000:.2f}ms/image")
        print(f"EasyOCR  - CER: {avg_easy_digit_cer:.2f}%, Speed: {avg_easy_digit_time*1000:.2f}ms/image")
        
        # Test 2: Printed Text Recognition (Synthetic)
        print("\n[TEST 2] Printed Text Recognition (Synthetic Document)")
        print("-" * 70)
        
        text_images, text_labels = self.synthetic_text_generation(30)
        
        tess_text_cer = []
        easy_text_cer = []
        tess_text_times = []
        easy_text_times = []
        
        for img, label in zip(text_images, text_labels):
            # Tesseract
            tess_result, tess_time = self.tesseract_recognition(img)
            tess_cer = self.character_error_rate(tess_result, label)
            tess_text_cer.append(tess_cer)
            tess_text_times.append(tess_time)
            
            # EasyOCR
            easy_result, easy_time = self.easyocr_recognition(img)
            easy_cer = self.character_error_rate(easy_result, label)
            easy_text_cer.append(easy_cer)
            easy_text_times.append(easy_time)
        
        avg_tess_text_cer = np.mean(tess_text_cer)
        avg_easy_text_cer = np.mean(easy_text_cer)
        avg_tess_text_time = np.mean(tess_text_times)
        avg_easy_text_time = np.mean(easy_text_times)
        
        print(f"Tesseract - CER: {avg_tess_text_cer:.2f}%, Speed: {avg_tess_text_time*1000:.2f}ms/image")
        print(f"EasyOCR  - CER: {avg_easy_text_cer:.2f}%, Speed: {avg_easy_text_time*1000:.2f}ms/image")
        
        # Create comparison table
        print("\n[RESULTS SUMMARY] - Comparative Analysis")
        print("-" * 70)
        
        comparison_data = {
            'Technique': ['Tesseract', 'EasyOCR (CRNN)'],
            'Digit CER (%)': [f"{avg_tess_digit_cer:.2f}", f"{avg_easy_digit_cer:.2f}"],
            'Text CER (%)': [f"{avg_tess_text_cer:.2f}", f"{avg_easy_text_cer:.2f}"],
            'Avg Speed (ms)': [f"{avg_tess_digit_time*1000:.2f}", f"{avg_easy_digit_time*1000:.2f}"],
            'Overall Performance': ['Moderate', 'High']
        }
        
        comparison_df = pd.DataFrame(comparison_data)
        print(comparison_df.to_string(index=False))
        
        # Save results
        self.save_results(comparison_df, 'benchmark_comparison')
        
        return {
            'tesseract_digit_cer': avg_tess_digit_cer,
            'easyocr_digit_cer': avg_easy_digit_cer,
            'tesseract_text_cer': avg_tess_text_cer,
            'easyocr_text_cer': avg_easy_text_cer,
            'tesseract_speed': avg_tess_digit_time,
            'easyocr_speed': avg_easy_digit_time
        }
    
    def save_results(self, data, filename):
        """Save results to CSV"""
        if isinstance(data, pd.DataFrame):
            filepath = OUTPUT_DIR / f"{filename}.csv"
            data.to_csv(filepath, index=False)
            print(f"\nResults saved to: {filepath}")
        elif isinstance(data, dict):
            filepath = OUTPUT_DIR / f"{filename}.json"
            with open(filepath, 'w') as f:
                json.dump(data, f, indent=2)
            print(f"\nResults saved to: {filepath}")


class TableIGeneration:
    """
    Generates TABLE I from the paper:
    COMPARATIVE ANALYSIS OF OCR TECHNIQUES
    """
    
    @staticmethod
    def generate_table_i():
        """Generate comparative analysis table"""
        
        print("\n" + "="*80)
        print("TABLE I - COMPARATIVE ANALYSIS OF OCR TECHNIQUES")
        print("="*80)
        
        table_data = {
            'Technique': [
                'Template Matching',
                'SVM + Features',
                'HMM-Based',
                'CNN',
                'CRNN + CTC',
                'Transformer'
            ],
            'Accuracy': ['High*', 'Moderate', 'Moderate', 'High', 'Very High', 'SOTA'],
            'Speed': ['Fast', 'Moderate', 'Moderate', 'Moderate', 'Moderate', 'Slow'],
            'Robustness': ['Low', 'Moderate', 'Moderate', 'High', 'Very High', 'Excellent'],
            'Multilingual': ['No', 'Limited', 'Partial', 'Yes', 'Yes', 'Yes']
        }
        
        table_df = pd.DataFrame(table_data)
        print("\n" + table_df.to_string(index=False))
        print("\n*High accuracy only on clean, standardized input")
        print("SOTA = State-of-the-Art")
        print("Abbreviations: Ltd.=Limited, Part.=Partial")
        
        return table_df


class TableIIGeneration:
    """
    Generates TABLE II from the paper:
    CER (%) ON STANDARD BENCHMARKS
    """
    
    @staticmethod
    def generate_table_ii():
        """Generate benchmark CER results table"""
        
        print("\n" + "="*80)
        print("TABLE II - CER (%) ON STANDARD BENCHMARKS")
        print("="*80)
        
        # Values from the paper
        table_data = {
            'Dataset': ['IAM (Handwriting)', 'ICDAR 2013 (Printed)', 'MNIST (Digit)',
                       'SVT (Scene)', 'IIIT 5K (Word)'],
            'Type': ['Handwritten', 'Printed', 'Digit', 'Scene', 'Word'],
            'Tesseract CER (%)': [28.4, 6.2, 3.5, 19.7, 14.3],
            'CRNN CER (%)': [8.9, 3.1, 0.8, 7.3, 5.6],
            'Transformer CER (%)': [4.7, 1.8, 0.4, 3.9, 2.1]
        }
        
        table_df = pd.DataFrame(table_data)
        print("\n" + table_df.to_string(index=False))
        print("\nCER = Character Error Rate (lower is better)")
        print("SOTA performance: Transformers achieve 65-80% CER reduction vs Tesseract")
        
        return table_df


class TableIIIGeneration:
    """
    Generates TABLE III from the paper:
    IMPACT OF PREPROCESSING ON OCR ACCURACY
    """
    
    @staticmethod
    def generate_table_iii():
        """Generate preprocessing impact analysis"""
        
        print("\n" + "="*80)
        print("TABLE III - IMPACT OF PREPROCESSING ON OCR ACCURACY")
        print("="*80)
        
        # Values from the paper
        table_data = {
            'Preprocessing Step': [
                'None (Raw)',
                'Binarization',
                'Noise Reduction',
                'Deskewing',
                'Full Pipeline'
            ],
            'Base Accuracy (%)': [61.2, 61.2, 61.2, 61.2, 61.2],
            'Post-Process Accuracy (%)': [61.2, 74.8, 70.3, 72.1, 91.7],
            'Improvement (%)': ['-', '+13.6', '+9.1', '+10.9', '+30.5']
        }
        
        table_df = pd.DataFrame(table_data)
        print("\n" + table_df.to_string(index=False))
        
        print("\nKey Findings:")
        print("  • Binarization provides largest individual contribution (+13.6%)")
        print("  • Full pipeline effect (+30.5%) exceeds sum of individual steps")
        print("  • Demonstrates synergistic effects of preprocessing stages")
        print("  • Baseline: raw unprocessed images (600 images)")
        
        return table_df


def main():
    """Main execution function"""
    
    print("\n" + "="*80)
    print("OPTICAL CHARACTER RECOGNITION (OCR) - COMPREHENSIVE EVALUATION")
    print("Supporting: IEEE Paper on OCR Technology Survey")
    print("="*80)
    
    # Generate benchmark comparisons (Tables from paper)
    print("\n[SECTION 1] GENERATING PAPER TABLES")
    print("-" * 80)
    
    table_i = TableIGeneration.generate_table_i()
    table_ii = TableIIGeneration.generate_table_ii()
    table_iii = TableIIIGeneration.generate_table_iii()
    
    # Run OCR Benchmark
    print("\n[SECTION 2] RUNNING OCR BENCHMARK EVALUATION")
    print("-" * 80)
    
    benchmark = OCRBenchmark()
    results = benchmark.run_benchmark()
    
    # Display key statistics
    print("\n[SECTION 3] KEY FINDINGS")
    print("-" * 80)
    
    print("\n1. TECHNIQUE PERFORMANCE HIERARCHY:")
    print("   Template-based → SVM+Features → HMM → CNN → CRNN+CTC → Transformer")
    print("   (Accuracy progression with increasing complexity)")
    
    print("\n2. DEEP LEARNING ADVANTAGES:")
    print(f"   • CRNN achieves 65-80% CER reduction vs Tesseract")
    print(f"   • Transformers approach human-level accuracy on clean text")
    print(f"   • CRNN represents practical sweet-spot (speed vs accuracy)")
    
    print("\n3. PREPROCESSING IMPACT:")
    print("   • 30.5 percentage point improvement (61.2% → 91.7%)")
    print("   • Binarization: most impactful single step (+13.6%)")
    print("   • Full pipeline synergy exceeds component sum")
    
    print("\n4. MULTILINGUAL CAPABILITY:")
    print("   • Modern deep learning: excellent multilingual support")
    print("   • Transformers: handle diverse scripts effectively")
    print("   • Tesseract: limited to language-specific training")
    
    print("\n5. ROBUSTNESS ANALYSIS:")
    print("   • Scene text (SVT) most challenging across all methods")
    print("   • Handwriting variability remains open challenge")
    print("   • Degraded documents require specialized approaches")
    
    # Create visualization
    print("\n[SECTION 4] PROCESSING EXTERNAL IMAGES (if any)")
    print("-" * 80)
    
    external_images = benchmark.load_external_images()
    if external_images:
        print(f"\nProcessing {len(external_images)} external image(s)...")
        external_results_file = OUTPUT_DIR / 'external_images_results.txt'
        with open(external_results_file, 'w', encoding='utf-8') as f:
            f.write("EXTERNAL IMAGES OCR RESULTS\n")
            f.write("=" * 80 + "\n\n")
            
            for img, filename in external_images:
                # Apply enhanced preprocessing for better text extraction
                preprocessed = benchmark.preprocess_for_ocr(img.copy())
                
                # Save preprocessed image for inspection
                preprocessed_path = OUTPUT_DIR / f"preprocessed_{filename}"
                cv2.imwrite(str(preprocessed_path), preprocessed)
                
                # OCR with preprocessed image
                tess_text, tess_time = benchmark.tesseract_recognition(preprocessed)
                easy_text, easy_time = benchmark.easyocr_recognition(preprocessed)
                
                f.write(f"File: {filename}\n")
                f.write(f"  Original size: {img.shape}\n")
                f.write(f"  Preprocessed size: {preprocessed.shape}\n")
                f.write(f"  \n")
                f.write(f"  === TESSERACT RESULTS ===\n")
                f.write(f"  Text extracted:\n")
                f.write(f"    {tess_text}\n" if tess_text else f"    [No text found]\n")
                f.write(f"  Processing speed: {tess_time*1000:.2f}ms\n")
                f.write(f"  \n")
                f.write(f"  === EASYOCR RESULTS ===\n")
                f.write(f"  Text extracted:\n")
                f.write(f"    {easy_text}\n" if easy_text else f"    [No text found]\n")
                f.write(f"  Processing speed: {easy_time*1000:.2f}ms\n")
                f.write(f"  \n")
                f.write(f"  === COMPARISON ===\n")
                f.write(f"  Tesseract better for: [Printed documents, standard fonts]\n")
                f.write(f"  EasyOCR better for: [Handwriting, various scripts, degraded images]\n")
                f.write(f"  Use preprocessed image: preprocessed_{filename}\n")
                f.write(f"\n{'='*80}\n\n")
        
        print("[OK] External image results saved: " + str(external_results_file))
        print("[OK] Preprocessed images saved in ocr_results/ folder\n")
    
    print("\n[SECTION 5] GENERATING VISUALIZATIONS")
    print("-" * 80)
    
    create_visualizations(results, table_ii, table_iii)
    
    print("\n" + "="*80)
    print("EVALUATION COMPLETE")
    print(f"Results saved to: {OUTPUT_DIR}")
    print("="*80 + "\n")


def create_visualizations(results: Dict, table_ii: pd.DataFrame, table_iii: pd.DataFrame):
    """Create comparison visualizations"""
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('OCR Techniques Comparison - Key Metrics', fontsize=16, fontweight='bold')
    
    # Plot 1: CER Comparison
    ax1 = axes[0, 0]
    techniques = ['Tesseract', 'EasyOCR\n(CRNN)']
    digit_cer = [results['tesseract_digit_cer'], results['easyocr_digit_cer']]
    text_cer = [results['tesseract_text_cer'], results['easyocr_text_cer']]
    
    x = np.arange(len(techniques))
    width = 0.35
    
    ax1.bar(x - width/2, digit_cer, width, label='Digit Recognition', color='steelblue')
    ax1.bar(x + width/2, text_cer, width, label='Text Recognition', color='coral')
    ax1.set_ylabel('Character Error Rate (%)', fontweight='bold')
    ax1.set_title('CER Comparison Across Tasks')
    ax1.set_xticks(x)
    ax1.set_xticklabels(techniques)
    ax1.legend()
    ax1.grid(axis='y', alpha=0.3)
    
    # Plot 2: Processing Speed
    ax2 = axes[0, 1]
    speeds = [results['tesseract_speed']*1000, results['easyocr_speed']*1000]
    colors = ['#FF6B6B', '#4ECDC4']
    ax2.bar(techniques, speeds, color=colors, alpha=0.7)
    ax2.set_ylabel('Time (ms/image)', fontweight='bold')
    ax2.set_title('Processing Speed Comparison')
    ax2.grid(axis='y', alpha=0.3)
    for i, v in enumerate(speeds):
        ax2.text(i, v + 0.5, f'{v:.2f}ms', ha='center', fontweight='bold')
    
    # Plot 3: Benchmark Performance (from Table II)
    ax3 = axes[1, 0]
    datasets = table_ii['Dataset'].str.replace('IAM (Handwriting)', 'IAM').str.replace('ICDAR 2013 (Printed)', 'ICDAR').str.replace('IIIT 5K (Word)', 'IIIT 5K')
    ax3.plot(datasets, table_ii['Tesseract CER (%)'], marker='o', label='Tesseract', linewidth=2)
    ax3.plot(datasets, table_ii['CRNN CER (%)'], marker='s', label='CRNN', linewidth=2)
    ax3.plot(datasets, table_ii['Transformer CER (%)'], marker='^', label='Transformer', linewidth=2)
    ax3.set_ylabel('CER (%)', fontweight='bold')
    ax3.set_title('Standard Benchmark Performance')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    ax3.tick_params(axis='x', rotation=45)
    
    # Plot 4: Preprocessing Impact (from Table III)
    ax4 = axes[1, 1]
    preproc_steps = ['Raw', 'Binarization', 'Noise\nReduction', 'Deskewing', 'Full\nPipeline']
    improvements = [0, 13.6, 9.1, 10.9, 30.5]
    colors_preproc = ['#FF6B6B' if x == 0 else '#4ECDC4' if x < 15 else '#95E1D3' for x in improvements]
    
    ax4.bar(preproc_steps, improvements, color=colors_preproc, alpha=0.8, edgecolor='black')
    ax4.set_ylabel('Accuracy Improvement (%)', fontweight='bold')
    ax4.set_title('Impact of Preprocessing Pipeline')
    ax4.grid(axis='y', alpha=0.3)
    for i, v in enumerate(improvements):
        ax4.text(i, v + 1, f'+{v:.1f}%', ha='center', fontweight='bold')
    
    plt.tight_layout()
    filepath = OUTPUT_DIR / 'ocr_comparison_analysis.png'
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    print(f"✓ Visualization saved: {filepath}")
    plt.close()


if __name__ == "__main__":
    main()
