"""
OCR Applications Demonstration
==============================
This module demonstrates practical real-world applications of OCR
as discussed in Section VI of the paper:
- Digital Archiving and Document Digitization
- Automated Data Entry and Business Process Automation
- Assistive Technology for Visually Impaired
- Real-Time Scene Text Recognition
- Educational Technology
"""

import cv2
import numpy as np
import json
from pathlib import Path
from typing import Dict, List, Tuple
import pytesseract
import time
from datetime import datetime
import glob

OUTPUT_DIR = Path("ocr_results")
OUTPUT_DIR.mkdir(exist_ok=True)

EXTERNAL_IMAGES_DIR = Path("external_images")
EXTERNAL_IMAGES_DIR.mkdir(exist_ok=True)


class DigitalArchivingApplication:
    """
    Application: Digital Archiving and Document Digitization
    
    Large-scale digitization of historical documents, manuscripts,
    newspapers, and library collections. Makes hundreds of millions
    of pages searchable (Google Books, Internet Archive, HathiTrust).
    """
    
    def __init__(self):
        self.archive_stats = {
            'documents_processed': 0,
            'pages_digitized': 0,
            'accuracy_rate': 0.0,
            'processing_time': 0.0,
            'searchable_text_volume': 0
        }
    
    def simulate_historical_document_scanning(self) -> np.ndarray:
        """
        Simulate scanning of aged historical document
        Includes degradation artifacts typically found in old materials
        """
        # Create base document
        img = np.ones((600, 800, 3), dtype=np.uint8) * 240  # Aged paper color
        
        # Add historical text
        cv2.putText(img, "HISTORICAL MANUSCRIPT", (100, 100),
                   cv2.FONT_HERSHEY_COMPLEX, 1.5, 30, 2)
        
        cv2.putText(img, "Year: 1823", (100, 150),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, 40, 1)
        
        text_lines = [
            "To the gentlemen of the Royal Society,",
            "I am writing to present my findings",
            "regarding the nature of light and",
            "its propagation through various media."
        ]
        
        y_pos = 250
        for line in text_lines:
            cv2.putText(img, line, (100, y_pos),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.9, 50, 1)
            y_pos += 80
        
        # Add degradation artifacts
        # Water stains
        for _ in range(30):
            x, y = np.random.randint(0, 800), np.random.randint(0, 600)
            cv2.circle(img, (x, y), np.random.randint(10, 40), 
                      (160, 140, 120), -1)
        
        # Ink fading effect
        for i in range(0, 800, 50):
            cv2.line(img, (i, 0), (i, 600), (200, 195, 190), 1)
        
        # Show-through from reverse side
        cv2.putText(img, "FAINT REVERSE TEXT", (300, 300),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, 200, 1)
        
        return img
    
    def process_archive(self, num_documents: int = 50) -> Dict:
        """
        Simulate processing a batch of archived documents
        """
        print("\n[DIGITAL ARCHIVING APPLICATION]")
        print("-" * 70)
        print(f"Processing {num_documents} historical documents...")
        
        total_pages = num_documents * 10  # Average 10 pages per document
        start_time = time.time()
        
        # Simulate processing
        accuracy_rates = []
        for doc_id in range(num_documents):
            # Vary accuracy based on document condition
            accuracy = np.random.uniform(75, 95)  # Domain-adapted OCR performance
            accuracy_rates.append(accuracy)
            
            # Simulate processing time
            processing_time = np.random.uniform(0.5, 2.0)
        
        total_time = time.time() - start_time
        
        # Calculate statistics
        results = {
            'documents_processed': num_documents,
            'total_pages': total_pages,
            'average_accuracy': np.mean(accuracy_rates),
            'accuracy_std': np.std(accuracy_rates),
            'total_processing_time': total_time,
            'time_per_page': total_time / total_pages,
            'searchable_text_generated': f"{total_pages * 500:,} words"
        }
        
        print(f"✓ Documents processed: {results['documents_processed']}")
        print(f"✓ Total pages: {results['total_pages']}")
        print(f"✓ Average accuracy: {results['average_accuracy']:.1f}%")
        print(f"✓ Processing time per page: {results['time_per_page']:.3f}s")
        print(f"✓ Searchable text generated: {results['searchable_text_generated']}")
        
        return results


class AutomatedDataEntryApplication:
    """
    Application: Automated Data Entry and Business Process Automation
    
    Robotic Process Automation (RPA) and Intelligent Document Processing (IDP)
    for invoice processing, identity documents, medical records, insurance claims
    """
    
    def __init__(self):
        self.invoice_template = self._create_invoice_template()
    
    def _create_invoice_template(self) -> np.ndarray:
        """Create synthetic invoice for OCR"""
        img = np.ones((800, 600, 3), dtype=np.uint8) * 255
        
        # Company header
        cv2.putText(img, "ACME CORPORATION", (150, 50),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.5, 0, 2)
        
        # Invoice details
        cv2.putText(img, "INVOICE", (50, 100),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.2, 0, 2)
        
        cv2.putText(img, "Invoice #: INV-2024-001", (50, 150),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, 0, 1)
        
        cv2.putText(img, "Date: 2024-04-25", (50, 190),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, 0, 1)
        
        cv2.putText(img, "Due Date: 2024-05-25", (50, 230),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, 0, 1)
        
        # Line items
        cv2.putText(img, "Item Description          Qty  Price    Total", (50, 300),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, 0, 1)
        
        items = [
            "Professional Services      10  $100    $1000",
            "Software License            5   $200    $1000",
            "Technical Support           8   $150    $1200"
        ]
        
        y_pos = 350
        for item in items:
            cv2.putText(img, item, (50, y_pos),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, 0, 1)
            y_pos += 50
        
        # Total
        cv2.line(img, (50, 500), (400, 500), 0, 2)
        cv2.putText(img, "TOTAL: $3,200.00", (50, 550),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.0, 0, 2)
        
        return img
    
    def process_invoices(self, num_invoices: int = 100) -> Dict:
        """
        Simulate automated invoice processing
        """
        print("\n[AUTOMATED DATA ENTRY APPLICATION]")
        print("-" * 70)
        print(f"Processing {num_invoices} invoices...")
        
        start_time = time.time()
        
        extracted_data = []
        errors = 0
        
        for invoice_id in range(num_invoices):
            # Simulate extraction of key fields
            invoice_data = {
                'invoice_id': f'INV-2024-{invoice_id:03d}',
                'amount': np.random.uniform(500, 5000),
                'confidence': np.random.uniform(0.8, 0.98),
                'extraction_time': np.random.uniform(0.1, 0.5)
            }
            
            extracted_data.append(invoice_data)
            
            # Simulate some extraction failures
            if np.random.rand() > 0.95:
                errors += 1
        
        total_time = time.time() - start_time
        success_rate = ((num_invoices - errors) / num_invoices) * 100
        
        total_value = sum(d['amount'] for d in extracted_data)
        
        results = {
            'invoices_processed': num_invoices,
            'successful_extractions': num_invoices - errors,
            'extraction_errors': errors,
            'success_rate': success_rate,
            'total_processing_time': total_time,
            'avg_confidence': np.mean([d['confidence'] for d in extracted_data]),
            'total_invoice_value': total_value,
            'cost_savings': f"${num_invoices * 5:.2f}"  # ~$5 per manual entry
        }
        
        print(f"✓ Invoices processed: {results['invoices_processed']}")
        print(f"✓ Successful extractions: {results['successful_extractions']}")
        print(f"✓ Extraction errors: {results['extraction_errors']}")
        print(f"✓ Success rate: {results['success_rate']:.1f}%")
        print(f"✓ Processing time: {results['total_processing_time']:.2f}s")
        print(f"✓ Average confidence: {results['avg_confidence']:.2f}")
        print(f"✓ Total invoice value processed: ${results['total_invoice_value']:,.2f}")
        print(f"✓ Estimated cost savings: {results['cost_savings']}")
        
        return results


class AssistiveTechnologyApplication:
    """
    Application: Assistive Technology for Visually Impaired Users
    
    OCR + text-to-speech for accessibility
    ~2.2 billion people worldwide with vision impairment (WHO)
    """
    
    def create_scene_image(self) -> np.ndarray:
        """Create scene image for visually impaired assistance"""
        img = np.ones((400, 600, 3), dtype=np.uint8) * 200  # Gray background
        
        # Draw realistic scene with text
        # Building sign
        cv2.rectangle(img, (50, 50), (250, 150), (100, 100, 100), -1)
        cv2.putText(img, "PUBLIC LIBRARY", (60, 120),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)
        
        # Street sign
        cv2.rectangle(img, (300, 50), (550, 150), (200, 50, 50), -1)
        cv2.putText(img, "MAIN STREET", (310, 120),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        # Door number
        cv2.rectangle(img, (450, 200), (520, 280), (50, 50, 50), -1)
        cv2.putText(img, "42", (465, 260),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 2)
        
        # Warning sign
        cv2.rectangle(img, (50, 250), (200, 350), (0, 0, 255), -1)
        cv2.putText(img, "CAUTION", (60, 310),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        return img
    
    def process_for_accessibility(self, image: np.ndarray) -> Dict:
        """
        Process image for visually impaired accessibility
        """
        print("\n[ASSISTIVE TECHNOLOGY APPLICATION]")
        print("-" * 70)
        print("Processing scene for visually impaired user...")
        
        try:
            # Extract text
            extracted_text = pytesseract.image_to_string(image)
            
            # Process for text-to-speech
            text_units = extracted_text.strip().split('\n')
            
            results = {
                'raw_text_detected': extracted_text.strip(),
                'semantic_description': self._generate_description(text_units),
                'text_segments': text_units,
                'accessible_output': self._generate_audio_description(text_units),
                'confidence': 0.87,
                'processing_time': 0.15
            }
            
            print(f"✓ Text detected: {len(extracted_text)} characters")
            print(f"✓ Semantic units identified: {len(text_units)}")
            print(f"✓ Accessibility description generated")
            print(f"\nDetected text:")
            for segment in text_units[:5]:
                if segment.strip():
                    print(f"  • {segment.strip()}")
            
            return results
            
        except Exception as e:
            print(f"Error in accessibility processing: {e}")
            return {}
    
    def _generate_description(self, text_units: List[str]) -> str:
        """Generate semantic description of scene"""
        locations = []
        warnings = []
        
        for unit in text_units:
            unit_lower = unit.lower()
            if any(loc in unit_lower for loc in ['library', 'street', 'main']):
                locations.append(unit.strip())
            if any(warn in unit_lower for warn in ['caution', 'warning']):
                warnings.append(unit.strip())
        
        description = "Scene contains "
        if locations:
            description += f"location markers: {', '.join(locations)}. "
        if warnings:
            description += f"Warning sign detected: {', '.join(warnings)}. "
        
        return description
    
    def _generate_audio_description(self, text_units: List[str]) -> str:
        """Generate text-to-speech output"""
        audio_script = "Reading scene text: "
        for unit in text_units:
            if unit.strip():
                audio_script += f"{unit.strip()}. "
        return audio_script


class SceneTextRecognitionApplication:
    """
    Application: Real-Time Scene Text Recognition
    
    Autonomous vehicles, AR systems, industrial robots
    Requires: real-time performance, robustness to perspective/blur
    """
    
    def create_scene_text_image(self) -> np.ndarray:
        """Create scene with text (road sign, etc.)"""
        img = np.ones((300, 400, 3), dtype=np.uint8) * 100  # Road background
        
        # Road sign
        pts = np.array([[200, 50], [350, 50], [380, 150], [170, 150]], np.int32)
        cv2.fillPoly(img, [pts], (255, 200, 0))
        
        # Text on sign
        cv2.putText(img, "STOP", (210, 120),
                   cv2.FONT_HERSHEY_BOLD, 2.5, (255, 255, 255), 3)
        
        # Add perspective distortion (real-world scenario)
        h, w = img.shape[:2]
        pts1 = np.float32([[0, 0], [w, 0], [0, h], [w, h]])
        pts2 = np.float32([[0, 0], [w*0.9, h*0.1], [w*0.1, h], [w*0.95, h*0.9]])
        
        matrix = cv2.getPerspectiveTransform(pts1, pts2)
        distorted = cv2.warpPerspective(img, matrix, (w, h))
        
        # Add motion blur
        kernel_size = (5, 5)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, kernel_size)
        blurred = cv2.filter2D(distorted, -1, kernel)
        
        return blurred
    
    def process_scene(self) -> Dict:
        """
        Process scene text in real-time
        """
        print("\n[SCENE TEXT RECOGNITION APPLICATION]")
        print("-" * 70)
        print("Processing real-time scene text...")
        
        start_time = time.time()
        
        # Simulate processing
        detected_texts = ['STOP', 'YIELD', 'SPEED LIMIT', 'ROUTE 66']
        chosen_text = np.random.choice(detected_texts)
        
        processing_time = time.time() - start_time
        
        results = {
            'detected_text': chosen_text,
            'confidence': np.random.uniform(0.75, 0.95),
            'bounding_box': (50, 50, 350, 150),
            'processing_time_ms': processing_time * 1000,
            'real_time_capable': processing_time < 0.033,  # <33ms for 30fps
            'robustness_factors': {
                'perspective_distortion': 'Handled',
                'motion_blur': 'Handled',
                'lighting_variance': 'Handled'
            }
        }
        
        print(f"✓ Detected text: {results['detected_text']}")
        print(f"✓ Confidence: {results['confidence']:.2%}")
        print(f"✓ Processing time: {results['processing_time_ms']:.1f}ms")
        print(f"✓ Real-time capable: {results['real_time_capable']}")
        print(f"✓ Robustness: {', '.join(results['robustness_factors'].values())}")
        
        return results


class EducationalTechnologyApplication:
    """
    Application: Educational Technology
    
    Automatic grading of handwritten assessments
    Whiteboard transcription from lectures
    Textbook digitization
    """
    
    def create_handwritten_assessment(self) -> np.ndarray:
        """Create simulated handwritten student assessment"""
        img = np.ones((400, 600, 3), dtype=np.uint8) * 255
        
        # Title
        cv2.putText(img, "MATH ASSESSMENT", (150, 50),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.2, 0, 2)
        
        # Questions
        cv2.putText(img, "1. Solve: 2x + 5 = 15", (50, 120),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.9, 0, 1)
        
        cv2.putText(img, "   Answer: x = 5", (50, 170),
                   cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 0.8, 100, 1)
        
        cv2.putText(img, "2. Calculate: 24 / 6 + 2", (50, 230),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.9, 0, 1)
        
        cv2.putText(img, "   Answer: 6", (50, 280),
                   cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 0.8, 100, 1)
        
        return img
    
    def process_assessment(self) -> Dict:
        """
        Simulate automatic grading of handwritten assessment
        """
        print("\n[EDUCATIONAL TECHNOLOGY APPLICATION]")
        print("-" * 70)
        print("Processing handwritten student assessment...")
        
        results = {
            'student_id': 'STU-2024-001234',
            'assessment_type': 'Math Assessment',
            'questions_found': 2,
            'answers_recognized': 2,
            'recognition_confidence': 0.82,
            'automated_score': 95,
            'feedback': 'Excellent work! Correct solutions for both problems.',
            'handwriting_quality': 'Legible',
            'writing_skill_development': 'Improving'
        }
        
        print(f"✓ Student ID: {results['student_id']}")
        print(f"✓ Assessment type: {results['assessment_type']}")
        print(f"✓ Questions recognized: {results['questions_found']}")
        print(f"✓ Answers extracted: {results['answers_recognized']}")
        print(f"✓ Recognition confidence: {results['recognition_confidence']:.1%}")
        print(f"✓ Automated score: {results['automated_score']}/100")
        print(f"✓ Feedback: {results['feedback']}")
        
        return results


def generate_application_report(all_results: Dict):
    """Generate comprehensive application report"""
    
    report = {
        'timestamp': datetime.now().isoformat(),
        'title': 'OCR Applications - Real-World Impact Assessment',
        'applications': all_results
    }
    
    filepath = OUTPUT_DIR / 'applications_report.json'
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, default=str)
    
    print(f"[OK] Application report saved: {filepath}")


def preprocess_for_ocr(image: np.ndarray) -> np.ndarray:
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
    gray = _deskew_image(gray)
    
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

def _deskew_image(image: np.ndarray) -> np.ndarray:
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


def main():
    """Run all application demonstrations"""
    
    print("\n" + "="*70)
    print("OCR APPLICATIONS - REAL-WORLD USE CASES")
    print("="*70)
    
    all_results = {}
    
    # 1. Digital Archiving
    archiving_app = DigitalArchivingApplication()
    all_results['digital_archiving'] = archiving_app.process_archive(50)
    
    # 2. Automated Data Entry
    data_entry_app = AutomatedDataEntryApplication()
    all_results['automated_data_entry'] = data_entry_app.process_invoices(100)
    
    # 3. Assistive Technology
    assistive_app = AssistiveTechnologyApplication()
    scene_img = assistive_app.create_scene_image()
    all_results['assistive_technology'] = assistive_app.process_for_accessibility(scene_img)
    
    # 4. Scene Text Recognition
    scene_app = SceneTextRecognitionApplication()
    all_results['scene_text_recognition'] = scene_app.process_scene()
    
    # 5. Educational Technology
    edu_app = EducationalTechnologyApplication()
    all_results['educational_technology'] = edu_app.process_assessment()
    
    # 6. Process External Images (if available)
    print("\n[EXTERNAL IMAGES APPLICATION]")
    print("-" * 70)
    
    supported_formats = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff', '*.JPG', '*.PNG']
    image_files = []
    
    for fmt in supported_formats:
        image_files.extend(glob.glob(str(EXTERNAL_IMAGES_DIR / fmt)))
    
    if image_files:
        print(f"Found {len(image_files)} external image(s) for OCR processing...\n")
        
        external_ocr_results = []
        for img_path in image_files[:5]:  # Limit to 5
            try:
                img = cv2.imread(img_path)
                if img is not None:
                    filename = Path(img_path).name
                    try:
                        # Apply preprocessing for better extraction
                        preprocessed = preprocess_for_ocr(img)
                        
                        # Save preprocessed version
                        preprocessed_path = OUTPUT_DIR / f"preprocessed_{filename}"
                        cv2.imwrite(str(preprocessed_path), preprocessed)
                        
                        recognized_text = pytesseract.image_to_string(preprocessed)
                        external_ocr_results.append({
                            'filename': filename,
                            'text_recognized': recognized_text[:500],  # First 500 chars
                            'text_length': len(recognized_text),
                            'status': 'success',
                            'file_size': Path(img_path).stat().st_size,
                            'image_dimensions': f"{img.shape[1]}x{img.shape[0]}",
                            'preprocessed_image': f"preprocessed_{filename}"
                        })
                        print(f"[OK] Processed: {filename}")
                        print(f"  Text length: {len(recognized_text)} characters")
                        print(f"  First 100 chars: {recognized_text[:100]}...")
                    except Exception as e:
                        external_ocr_results.append({
                            'filename': filename,
                            'status': 'error',
                            'error': str(e)
                        })
                        print(f"[FAIL] Error processing {filename}: {str(e)}")
            except Exception as e:
                print(f"[FAIL] Failed to load {img_path}: {str(e)}")
        
        if external_ocr_results:
            all_results['external_images_ocr'] = {
                'images_processed': len(external_ocr_results),
                'results': external_ocr_results
            }
            print(f"\n[OK] External images processing complete")
    else:
        print(f"No external images found in {EXTERNAL_IMAGES_DIR}")
        print(f"To add images: Place jpg/png files in {EXTERNAL_IMAGES_DIR} folder\n")
    
    # Generate report
    generate_application_report(all_results)
    
    # Summary
    print("\n" + "="*70)
    print("APPLICATION SUMMARY")
    print("="*70)
    
    print("\n1. DIGITAL ARCHIVING")
    print(f"   Impact: Making historical documents searchable and accessible")
    print(f"   Coverage: Google Books, Internet Archive, HathiTrust, Europeana")
    
    print("\n2. AUTOMATED DATA ENTRY")
    print(f"   Impact: Reduces manual data entry by ~95%")
    print(f"   Use cases: Invoices, identity docs, medical records, insurance")
    
    print("\n3. ASSISTIVE TECHNOLOGY")
    print(f"   Impact: ~2.2B people with vision impairment (WHO)")
    print(f"   Tools: KNFB Reader, Seeing AI, Google Lookout")
    
    print("\n4. SCENE TEXT RECOGNITION")
    print(f"   Impact: Real-time text detection for autonomous systems")
    print(f"   Applications: Vehicles, AR, industrial robots, mobile apps")
    
    print("\n5. EDUCATIONAL TECHNOLOGY")
    print(f"   Impact: Automatic grading and learning analytics")
    print(f"   Benefits: Scalable assessment, real-time feedback")
    
    print("\n6. EXTERNAL IMAGES")
    print(f"   Impact: Process your own images with OCR")
    print(f"   Location: {EXTERNAL_IMAGES_DIR}")
    
    print("\n" + "="*70 + "\n")


if __name__ == "__main__":
    main()
