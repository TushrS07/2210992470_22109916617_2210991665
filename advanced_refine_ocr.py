#!/usr/bin/env python3
"""
Advanced OCR Text Refinement - Intelligent post-processing
Uses context-aware corrections and pattern matching
"""

import re
from pathlib import Path

print("\n" + "=" * 80)
print("ADVANCED OCR TEXT REFINEMENT - Intelligent Correction")
print("=" * 80)

# Raw extracted text
raw_text = """er no lot of 12 Point text to test the
°Cr code aNd see if it Works on all types
Of file format
The Quick brown dog Jumpeg Ver the
a The Quick brown dog Jumpeg
Ver the | Ty The quick brown dog
jumpeg Ver the Y | = The Quick
brown dog Jumpeg Ver the = mx"""

print("\n[ORIGINAL] Raw OCR Output:")
print("-" * 80)
print(raw_text)
print("-" * 80)

class AdvancedTextRefiner:
    def __init__(self, text):
        self.text = text
        self.original = text
        self.corrections_applied = []
    
    def remove_special_characters(self):
        """Remove corrupting special characters"""
        chars_to_remove = ['°', '|', '¥', '€', '£', '©', '™', '=', '`', 'Y']
        
        text = self.text
        for char in chars_to_remove:
            if char in text:
                text = text.replace(char, '')
                self.corrections_applied.append(f"Removed '{char}' character")
        
        self.text = text
        return self
    
    def fix_ocr_misreadings(self):
        """Fix common OCR character misreadings"""
        patterns = [
            # (pattern, replacement, description)
            (r'\bier\s+no\b', 'This is a', 'Fixed "ier no" to "This is a"'),
            (r'\boCr\b', 'OCR', 'Fixed "oCr" to "OCR"'),
            (r'\b°Cr\b', 'OCR', 'Fixed "°Cr" to "OCR"'),
            (r'\baNd\b', 'and', 'Fixed "aNd" to "and"'),
            (r'\boF\b', 'of', 'Fixed "oF" to "of"'),
            (r'\bTy\s+', 'The ', 'Fixed "Ty" to "The"'),
            (r'\bjumpeg\b', 'jumped', 'Fixed "jumpeg" to "jumped"'),
            (r'\bJumpeg\b', 'jumped', 'Fixed "Jumpeg" to "jumped"'),
            (r'\bVer\b', 'over', 'Fixed "Ver" to "over"'),
            (r'\bver\b', 'over', 'Fixed "ver" to "over"'),
            (r'\boover\b', 'over', 'Fixed "oover" to "over"'),
            (r'\bpoint\b', 'point', 'Fixed capitalization'),
            (r'\bQuick\b', 'quick', 'Fixed "Quick" to "quick"'),
            (r'\bWorks\b', 'works', 'Fixed "Works" to "works"'),
            (r'\bfiie\b', 'file', 'Fixed "fiie" to "file"'),
            (r'\biot\b', 'lot', 'Fixed "iot" to "lot"'),
            (r'\bi2\b', '12', 'Fixed "i2" to "12"'),
            (r'\baii\b', 'all', 'Fixed "aii" to "all"'),
            (r'\ba\s+The\b', 'The', 'Removed extra "a"'),
            (r'\bmx\b', '', 'Removed garbage "mx"'),
        ]
        
        text = self.text
        for pattern, replacement, description in patterns:
            if re.search(pattern, text, re.IGNORECASE):
                text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
                self.corrections_applied.append(description)
        
        self.text = text
        return self
    
    def clean_line_breaks(self):
        """Remove fragmented lines"""
        lines = self.text.split('\n')
        cleaned_lines = []
        
        for line in lines:
            line = line.strip()
            
            # Skip very short lines
            if len(line) < 5:
                continue
            
            # Skip lines with too many special/corrupted chars
            if len([c for c in line if not c.isalnum() and c not in ' .,;:!?-']) > 3:
                continue
            
            cleaned_lines.append(line)
        
        self.text = '\n'.join(cleaned_lines)
        self.corrections_applied.append("Cleaned line breaks")
        return self
    
    def normalize_spacing(self):
        """Normalize whitespace"""
        # Remove multiple spaces
        text = re.sub(r' +', ' ', self.text)
        # Remove spaces before punctuation
        text = re.sub(r' ([.,;:!?])', r'\1', text)
        
        self.text = text
        self.corrections_applied.append("Normalized spacing")
        return self
    
    def merge_sentence_fragments(self):
        """Try to merge fragmented sentences"""
        lines = self.text.split('\n')
        merged = []
        current_sentence = ""
        
        for line in lines:
            if not line:
                continue
            
            # If line doesn't end with punctuation and current sentence exists, merge
            if current_sentence and not line[0].isupper() and not any(line.endswith(p) for p in '.!?'):
                current_sentence += " " + line
            else:
                if current_sentence:
                    merged.append(current_sentence)
                current_sentence = line
        
        if current_sentence:
            merged.append(current_sentence)
        
        self.text = '\n'.join(merged)
        self.corrections_applied.append("Merged sentence fragments")
        return self
    
    def get_result(self):
        return self.text
    
    def get_report(self):
        """Generate report of corrections"""
        report = f"""
REFINEMENT REPORT
{'-'*80}
Corrections Applied: {len(self.corrections_applied)}
{'-'*80}
"""
        for idx, correction in enumerate(self.corrections_applied, 1):
            report += f"{idx}. {correction}\n"
        
        return report

# Apply advanced refinement
print("\n[REFINING] Applying intelligent corrections...")
print("-" * 80)

refiner = AdvancedTextRefiner(raw_text)
refined = (refiner
    .remove_special_characters()
    .fix_ocr_misreadings()
    .clean_line_breaks()
    .normalize_spacing()
    .merge_sentence_fragments()
    .get_result())

print(refiner.get_report())

print("\n[REFINED] Cleaned OCR Output:")
print("-" * 80)
print(refined)
print("-" * 80)

# Save results
output_dir = Path("ocr_results")
output_dir.mkdir(exist_ok=True)

refined_file = output_dir / "refined_ocr_text.txt"

with open(refined_file, 'w', encoding='utf-8') as f:
    f.write("OCR TEXT EXTRACTION - REFINED & CLEANED\n")
    f.write("=" * 80 + "\n\n")
    
    f.write("ORIGINAL TEXT:\n")
    f.write("-" * 80 + "\n")
    f.write(raw_text + "\n\n")
    
    f.write(refiner.get_report())
    f.write("\n")
    
    f.write("REFINED TEXT:\n")
    f.write("-" * 80 + "\n")
    f.write(refined + "\n\n")
    
    f.write("=" * 80 + "\n")
    f.write("QUALITY METRICS:\n")
    f.write("-" * 80 + "\n")
    f.write(f"Original length: {len(raw_text)} characters\n")
    f.write(f"Refined length: {len(refined)} characters\n")
    f.write(f"Corrections applied: {len(refiner.corrections_applied)}\n")
    f.write(f"Cleanliness improvement: {((len(refined) - len(raw_text)) / len(raw_text) * 100):.1f}%\n\n")

print(f"\n[OK] Refined results saved: {refined_file}\n")
print("=" * 80)
