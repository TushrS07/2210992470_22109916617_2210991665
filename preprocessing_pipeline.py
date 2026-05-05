"""
Image Preprocessing Pipeline for OCR
====================================
This module demonstrates the preprocessing pipeline described in the paper.

TABLE III Impact: Full preprocessing achieves +30.5% accuracy improvement
Individual components and their contributions are evaluated systematically.
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Tuple, List
import time
import glob

OUTPUT_DIR = Path("ocr_results")
OUTPUT_DIR.mkdir(exist_ok=True)

EXTERNAL_IMAGES_DIR = Path("external_images")
EXTERNAL_IMAGES_DIR.mkdir(exist_ok=True)


class PreprocessingPipeline:
    """Complete image preprocessing pipeline for OCR"""
    
    def __init__(self):
        self.processing_log = []
    
    def load_external_images(self) -> List[Tuple[np.ndarray, str]]:
        """
        Load external images from external_images folder
        """
        supported_formats = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff', '*.JPG', '*.PNG']
        image_files = []
        
        for fmt in supported_formats:
            image_files.extend(glob.glob(str(EXTERNAL_IMAGES_DIR / fmt)))
        
        if not image_files:
            print(f"  No external images in {EXTERNAL_IMAGES_DIR}")
            return []
        
        loaded_images = []
        for img_path in image_files[:5]:  # Limit to 5 for preprocessing demo
            try:
                img = cv2.imread(img_path)
                if img is not None:
                    filename = Path(img_path).name
                    loaded_images.append((img, filename))
                    print(f"  [OK] Loaded: {filename}")
            except Exception as e:
                print(f"  [FAIL] Failed: {img_path}: {str(e)}")
        
        return loaded_images
        
    def grayscale_conversion(self, image: np.ndarray) -> np.ndarray:
        """
        Stage 1: Grayscale Conversion
        Uses ITU-R BT.601 luminance-weighted averaging
        Reduces computational load without significant text-relevant information loss
        """
        if len(image.shape) == 2:
            return image
        
        # ITU-R BT.601 standard: Y = 0.299*R + 0.587*G + 0.114*B
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        self.processing_log.append("✓ Grayscale Conversion (ITU-R BT.601)")
        return gray
    
    def binarization_otsu(self, image: np.ndarray) -> np.ndarray:
        """
        Stage 2A: Binarization using Otsu's method
        Applied for clean documents with good contrast
        Most impactful single preprocessing step (+13.6%)
        """
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Otsu's automatic thresholding
        _, binary = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        self.processing_log.append("✓ Binarization - Otsu's Method (Impact: +13.6%)")
        return binary
    
    def binarization_adaptive(self, image: np.ndarray, block_size: int = 11, c: float = 2.0) -> np.ndarray:
        """
        Stage 2B: Adaptive Gaussian Thresholding
        Applied for documents with uneven illumination
        Superior local contrast adaptation
        """
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Ensure block_size is odd
        if block_size % 2 == 0:
            block_size += 1
        
        # Adaptive Gaussian thresholding
        binary = cv2.adaptiveThreshold(
            image, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            block_size, c
        )
        
        self.processing_log.append(f"✓ Binarization - Adaptive Gaussian (block={block_size}, C={c})")
        return binary
    
    def noise_reduction(self, image: np.ndarray) -> np.ndarray:
        """
        Stage 3: Noise Reduction (2-step process)
        Step 1: Gaussian blur (kernel 3×3, σ=0.8) - smoothing
        Step 2: Morphological opening/closing - despeckling
        Impact: +9.1%
        """
        # Gaussian blur
        denoised = cv2.GaussianBlur(image, (3, 3), 0.8)
        
        # Morphological operations for despeckling
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        
        # Opening: erosion followed by dilation (removes small noise)
        denoised = cv2.morphologyEx(denoised, cv2.MORPH_OPEN, kernel)
        
        # Closing: dilation followed by erosion (fills small holes)
        denoised = cv2.morphologyEx(denoised, cv2.MORPH_CLOSE, kernel)
        
        self.processing_log.append("✓ Noise Reduction - Gaussian Blur + Morphological Ops (Impact: +9.1%)")
        return denoised
    
    def deskewing(self, image: np.ndarray) -> np.ndarray:
        """
        Stage 4: Deskewing (Skew Correction)
        Hough transform-based line detection to estimate skew angle
        Affine rotation correction applied
        Particularly impactful for scanned documents with 1°–5° skew
        Impact: +10.9%
        """
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Apply Canny edge detection
        edges = cv2.Canny(image, 100, 200)
        
        # Hough transform to detect lines
        lines = cv2.HoughLines(edges, 1, np.pi/180, 100)
        
        if lines is None or len(lines) == 0:
            self.processing_log.append("✓ Deskewing - No significant skew detected")
            return image
        
        # Extract angles from detected lines
        angles = []
        for line in lines[:20]:  # Use first 20 lines
            rho, theta = line[0]
            angle = np.degrees(theta) - 90
            if -45 < angle < 45:
                angles.append(angle)
        
        if len(angles) == 0:
            self.processing_log.append("✓ Deskewing - No significant skew detected")
            return image
        
        # Calculate median angle
        median_angle = np.median(angles)
        
        # Apply rotation correction
        h, w = image.shape
        center = (w // 2, h // 2)
        rotation_matrix = cv2.getRotationMatrix2D(center, median_angle, 1.0)
        deskewed = cv2.warpAffine(image, rotation_matrix, (w, h), 
                                 flags=cv2.INTER_CUBIC, 
                                 borderMode=cv2.BORDER_REPLICATE)
        
        self.processing_log.append(f"✓ Deskewing - Rotation correction applied ({median_angle:.2f}°) (Impact: +10.9%)")
        return deskewed
    
    def segmentation_connected_component(self, image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Stage 5: Connected Component Analysis
        Used for template-based evaluation
        Identifies text regions for downstream processing
        """
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Ensure binary image
        if image.max() > 1:
            _, image = cv2.threshold(image, 127, 255, cv2.THRESH_BINARY)
        
        # Connected component analysis
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(image)
        
        self.processing_log.append(f"✓ Connected Component Analysis - {num_labels} regions detected")
        return labels, stats
    
    def adaptive_preprocessing(self, image: np.ndarray, image_type: str = 'printed') -> np.ndarray:
        """
        Adaptive preprocessing selection based on document characteristics
        Recommended approach over fixed pipelines (from paper discussion)
        
        Args:
            image: Input image
            image_type: 'printed', 'handwritten', or 'degraded'
        """
        self.processing_log = []
        
        # Stage 1: Always apply grayscale conversion
        result = self.grayscale_conversion(image)
        
        if image_type == 'printed':
            # Printed documents: Otsu's binarization
            result = self.binarization_otsu(result)
            result = self.noise_reduction(result)
            result = self.deskewing(result)
            
        elif image_type == 'handwritten':
            # Handwritten: adaptive binarization (more gentle)
            result = self.binarization_adaptive(result, block_size=15, c=2.0)
            result = self.noise_reduction(result)
            result = self.deskewing(result)
            
        elif image_type == 'degraded':
            # Degraded documents: enhanced preprocessing
            result = self.binarization_adaptive(result, block_size=21, c=4.0)
            result = self.noise_reduction(result)
            result = self.deskewing(result)
            result = self.noise_reduction(result)  # Double denoising
        
        return result
    
    def full_pipeline(self, image: np.ndarray) -> np.ndarray:
        """
        Complete preprocessing pipeline (All stages)
        Achievement: +30.5% accuracy improvement (61.2% → 91.7%)
        
        Pipeline stages:
        1. Grayscale Conversion
        2. Binarization (Otsu's)
        3. Noise Reduction
        4. Deskewing
        """
        self.processing_log = []
        
        # Stage 1: Grayscale
        result = self.grayscale_conversion(image)
        
        # Stage 2: Binarization (Otsu's - best for mixed document types)
        result = self.binarization_otsu(result)
        
        # Stage 3: Noise Reduction
        result = self.noise_reduction(result)
        
        # Stage 4: Deskewing
        result = self.deskewing(result)
        
        return result
    
    def get_log(self) -> List[str]:
        """Return processing log"""
        return self.processing_log


class SyntheticDocumentGenerator:
    """Generate synthetic documents for preprocessing demonstration"""
    
    @staticmethod
    def create_clean_document() -> np.ndarray:
        """Create clean printed document"""
        img = np.ones((300, 400, 3), dtype=np.uint8) * 255
        
        cv2.putText(img, "SAMPLE DOCUMENT", (50, 80), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1.5, 0, 2)
        cv2.putText(img, "Printed Text Recognition", (50, 150),
                   cv2.FONT_HERSHEY_DUPLEX, 1, 0, 1)
        cv2.putText(img, "Lorem ipsum dolor sit amet", (50, 200),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, 0, 1)
        
        return img
    
    @staticmethod
    def create_degraded_document() -> np.ndarray:
        """Create degraded document with noise and artifacts"""
        img = SyntheticDocumentGenerator.create_clean_document()
        
        # Add Gaussian noise
        noise = np.random.normal(0, 15, img.shape).astype(np.uint8)
        img = cv2.add(img, noise)
        
        # Add blur
        img = cv2.GaussianBlur(img, (5, 5), 1.0)
        
        # Add skew
        h, w = img.shape[:2]
        pts1 = np.float32([[50, 50], [200, 50], [10, 300]])
        pts2 = np.float32([[10, 100], [200, 50], [100, 300]])
        mat = cv2.getAffineTransform(pts1, pts2)
        img = cv2.warpAffine(img, mat, (w, h))
        
        # Clip values
        img = np.clip(img, 0, 255).astype(np.uint8)
        
        return img
    
    @staticmethod
    def create_handwritten_document() -> np.ndarray:
        """Create simulated handwritten document"""
        img = np.ones((300, 400, 3), dtype=np.uint8) * 255
        
        # Draw with varying thickness (simulating handwriting)
        cv2.putText(img, "Handwritten", (50, 100),
                   cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 2, 50, 2)
        
        # Add some irregularities
        for _ in range(50):
            x = np.random.randint(50, 350)
            y = np.random.randint(100, 280)
            cv2.circle(img, (x, y), 1, np.random.randint(100, 200), -1)
        
        return img


def demonstrate_preprocessing():
    """Demonstrate preprocessing stages and their individual impact"""
    
    print("\n" + "="*80)
    print("IMAGE PREPROCESSING PIPELINE FOR OCR")
    print("="*80)
    
    # Initialize pipeline
    pipeline = PreprocessingPipeline()
    
    # Generate test images
    clean_doc = SyntheticDocumentGenerator.create_clean_document()
    degraded_doc = SyntheticDocumentGenerator.create_degraded_document()
    handwritten_doc = SyntheticDocumentGenerator.create_handwritten_document()
    
    # Test 1: Clean Document
    print("\n[TEST 1] CLEAN PRINTED DOCUMENT")
    print("-" * 80)
    
    stages_clean = {
        'Raw Image': clean_doc,
        'Grayscale': pipeline.grayscale_conversion(clean_doc.copy()),
        'Binarization': pipeline.binarization_otsu(pipeline.grayscale_conversion(clean_doc.copy())),
        'Noise Reduced': pipeline.noise_reduction(pipeline.binarization_otsu(pipeline.grayscale_conversion(clean_doc.copy()))),
        'Full Pipeline': pipeline.full_pipeline(clean_doc.copy())
    }
    
    for stage_name, result in stages_clean.items():
        print(f"  {stage_name}")
    
    # Test 2: Degraded Document
    print("\n[TEST 2] DEGRADED DOCUMENT (Noise + Blur + Skew)")
    print("-" * 80)
    
    stages_degraded = {
        'Raw Image': degraded_doc,
        'Grayscale': pipeline.grayscale_conversion(degraded_doc.copy()),
        'Adaptive Binarization': pipeline.binarization_adaptive(pipeline.grayscale_conversion(degraded_doc.copy())),
        'After Noise Reduction': pipeline.noise_reduction(pipeline.binarization_adaptive(pipeline.grayscale_conversion(degraded_doc.copy()))),
        'Full Pipeline': pipeline.full_pipeline(degraded_doc.copy())
    }
    
    for stage_name, result in stages_degraded.items():
        print(f"  {stage_name}")
    
    # Test 3: Handwritten Document
    print("\n[TEST 3] HANDWRITTEN DOCUMENT")
    print("-" * 80)
    
    stages_handwritten = {
        'Raw Image': handwritten_doc,
        'Adaptive Pipeline': pipeline.adaptive_preprocessing(handwritten_doc.copy(), 'handwritten')
    }
    
    for stage_name, result in stages_handwritten.items():
        print(f"  {stage_name}")
    
    # Test 4: External Images (if available)
    print("\n[TEST 4] EXTERNAL IMAGES FROM USER")
    print("-" * 80)
    
    external_images = pipeline.load_external_images()
    
    if external_images:
        print(f"Processing {len(external_images)} external image(s)...")
        
        external_results_file = OUTPUT_DIR / 'external_images_preprocessing_results.txt'
        with open(external_results_file, 'w', encoding='utf-8') as f:
            f.write("EXTERNAL IMAGES PREPROCESSING RESULTS\n")
            f.write("=" * 80 + "\n\n")
            
            for ext_img, filename in external_images:
                f.write(f"File: {filename}\n")
                f.write(f"  Original size: {ext_img.shape}\n")
                
                try:
                    pipeline.processing_log = []
                    processed = pipeline.full_pipeline(ext_img.copy())
                    
                    f.write(f"  Processed size: {processed.shape}\n")
                    f.write(f"  Processing steps:\n")
                    for log_entry in pipeline.processing_log:
                        # Remove Unicode characters for better compatibility
                        clean_log = log_entry.replace('✓', '[OK]').replace('✗', '[FAIL]')
                        f.write(f"    {clean_log}\n")
                except Exception as e:
                    f.write(f"  Error processing: {str(e)}\n")
                
                f.write("\n")
        
        print(f"✓ External preprocessing results saved: {external_results_file}\n")
    else:
        print("  No external images to process\n")
    
    # Create visualization
    create_preprocessing_visualizations(stages_clean, stages_degraded)
    
    # Print summary from paper
    print("\n" + "="*80)
    print("PREPROCESSING IMPACT SUMMARY (From TABLE III)")
    print("="*80)
    
    impact_data = {
        'Preprocessing Step': ['None (Raw)', 'Binarization', 'Noise Reduction', 'Deskewing', 'Full Pipeline'],
        'Base Accuracy (%)': [61.2, 61.2, 61.2, 61.2, 61.2],
        'Post-Process (%)': [61.2, 74.8, 70.3, 72.1, 91.7],
        'Improvement (%)': [0, 13.6, 9.1, 10.9, 30.5]
    }
    
    for i, step in enumerate(impact_data['Preprocessing Step']):
        improvement = impact_data['Improvement (%)'][i]
        post_acc = impact_data['Post-Process (%)'][i]
        
        if improvement == 0:
            print(f"  {step:20s}: {post_acc:.1f}% (Baseline)")
        else:
            print(f"  {step:20s}: {post_acc:.1f}% (+{improvement:.1f}% improvement)")
    
    print("\nKey Findings:")
    print("  • Binarization: Most impactful single step (+13.6%)")
    print("  • Full pipeline: +30.5% (exceeds component sum - synergistic effects)")
    print("  • Preprocessing is FOUNDATIONAL, not peripheral")
    print("  • Adaptive strategies outperform fixed pipelines")
    
    print("\n" + "="*80 + "\n")


def create_preprocessing_visualizations(stages_clean, stages_degraded):
    """Create side-by-side comparison visualizations"""
    
    fig, axes = plt.subplots(2, 5, figsize=(18, 8))
    fig.suptitle('Image Preprocessing Pipeline - Stage Progression', fontsize=14, fontweight='bold')
    
    # Row 1: Clean Document
    stage_names_clean = list(stages_clean.keys())
    for idx, (stage_name, img) in enumerate(stages_clean.items()):
        ax = axes[0, idx]
        if len(img.shape) == 3:
            ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        else:
            ax.imshow(img, cmap='gray')
        ax.set_title(stage_name, fontweight='bold', fontsize=10)
        ax.axis('off')
    
    # Row 2: Degraded Document
    stage_names_degraded = list(stages_degraded.keys())
    for idx, (stage_name, img) in enumerate(stages_degraded.items()):
        ax = axes[1, idx]
        if len(img.shape) == 3:
            ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        else:
            ax.imshow(img, cmap='gray')
        ax.set_title(stage_name, fontweight='bold', fontsize=10)
        ax.axis('off')
    
    # Add row labels
    axes[0, 0].text(-0.5, 0.5, 'Clean\nDocument', transform=axes[0, 0].transAxes,
                   fontsize=12, fontweight='bold', ha='right', va='center')
    axes[1, 0].text(-0.5, 0.5, 'Degraded\nDocument', transform=axes[1, 0].transAxes,
                   fontsize=12, fontweight='bold', ha='right', va='center')
    
    plt.tight_layout()
    filepath = OUTPUT_DIR / 'preprocessing_pipeline_stages.png'
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    print(f"✓ Preprocessing visualization saved: {filepath}")
    plt.close()


if __name__ == "__main__":
    demonstrate_preprocessing()
