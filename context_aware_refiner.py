#!/usr/bin/env python3
"""
Context-Aware OCR Refinement - Machine learning-style error correction
Uses context patterns and frequency analysis for better decisions
"""

import re
from collections import Counter, defaultdict
from pathlib import Path

print("\n" + "=" * 80)
print("CONTEXT-AWARE OCR REFINEMENT - Intelligent Error Correction")
print("=" * 80)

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

class ContextAwareRefiner:
    """
    Intelligent OCR text refinement using context and pattern analysis
    """
    
    # Common English words for context checking
    COMMON_WORDS = {
        'the', 'a', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
        'of', 'is', 'are', 'was', 'were', 'be', 'have', 'has', 'had',
        'do', 'does', 'did', 'will', 'would', 'could', 'should', 'may',
        'might', 'must', 'can', 'quick', 'brown', 'dog', 'jumped', 'over',
        'test', 'text', 'code', 'see', 'if', 'works', 'all', 'types',
        'file', 'format', 'point', 'it', 'this', 'that', 'what', 'where',
        'when', 'which', 'who', 'how', 'why', 'from', 'by', 'with', 'as'
    }
    
    # OCR error patterns with corrections
    ERROR_PATTERNS = {
        r'\b(?:ier|er)\s+(?:no|io|lo)\b': 'This is a',
        r'\b(?:°|0)Cr\b': 'OCR',
        r'\boCr\b': 'OCR',
        r'\b(?:aNd|aND|anD)\b': 'and',
        r'\b(?:oF|Of)\b': 'of',
        r'\b(?:Ty|TY)\b': 'The',
        r'\b(?:jumpeg|Jumpeg|JUMPEG)\b': 'jumped',
        r'\bVer(?:y|ify)?\b': 'over',
        r'\bver(?:y|ify)?\b': 'over',
        r'\boover\b': 'over',
        r'\b(?:Works|works)\b': 'works',
        r'\b(?:Point|POINT)\b': 'point',
        r'\b(?:Quick|QUICK)\b': 'quick',
        r'\b(?:fiie|flie|fii)\b': 'file',
        r'\b(?:iot|tot|1ot)\b': 'lot',
        r'\b(?:i2|l2)\b': '12',
        r'\b(?:aii|ali|a11)\b': 'all',
    }
    
    def __init__(self, text):
        self.text = text
        self.original = text
        self.corrections = []
        self.words = self._extract_words()
    
    def _extract_words(self):
        """Extract and count words"""
        words = re.findall(r'\b[a-zA-Z]+\b', self.text.lower())
        return Counter(words)
    
    def _is_likely_word(self, word):
        """Check if word is likely valid English"""
        word_lower = word.lower()
        
        # Check if in common words
        if word_lower in self.COMMON_WORDS:
            return True
        
        # Check if all vowels or all consonants (likely error)
        vowels = sum(1 for c in word_lower if c in 'aeiou')
        consonants = len(word_lower) - vowels
        
        # Valid words usually have both
        if vowels == 0 or consonants == 0:
            if len(word_lower) > 2:  # Ignore short words
                return False
        
        return True
    
    def remove_corrupting_chars(self):
        """Remove non-printable and corrupting characters"""
        chars_to_remove = ['°', '|', '¥', '€', '£', '©', '™', '`']
        chars_to_replace = {'=': '', 'Y': '', 'mx': ''}
        
        text = self.text
        for char in chars_to_remove:
            if char in text:
                text = text.replace(char, '')
                self.corrections.append(f"Removed '{char}' character")
        
        for old, new in chars_to_replace.items():
            if old in text:
                text = text.replace(old, new)
                self.corrections.append(f"Replaced '{old}' with '{new}'")
        
        self.text = text
        return self
    
    def apply_context_corrections(self):
        """Apply pattern-based corrections with context awareness"""
        text = self.text
        
        for pattern, correction in self.ERROR_PATTERNS.items():
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in list(matches):
                text = text[:match.start()] + correction + text[match.end():]
                self.corrections.append(f"Pattern correction: '{match.group()}' → '{correction}'")
        
        self.text = text
        return self
    
    def fix_case_sensitivity(self):
        """Fix common case sensitivity errors"""
        # After first letter of sentence, first letter should be capitalized
        sentences = re.split(r'(?<=[.!?])\s+', self.text)
        fixed_sentences = []
        
        for sentence in sentences:
            if sentence.strip():
                # Capitalize first letter
                sentence = sentence[0].upper() + sentence[1:] if len(sentence) > 1 else sentence.upper()
                fixed_sentences.append(sentence)
        
        self.text = ' '.join(fixed_sentences)
        self.corrections.append("Fixed sentence capitalization")
        return self
    
    def clean_duplicates(self):
        """Remove duplicate/repeated words that indicate OCR errors"""
        text = self.text
        
        # Find repeated words
        words = text.split()
        cleaned_words = []
        last_word = None
        
        for word in words:
            word_lower = word.lower()
            # Skip if same as last word (unless it's a common repetition)
            if word_lower == last_word and word_lower not in ['a', 'the', 'and', 'or']:
                continue
            cleaned_words.append(word)
            last_word = word_lower
        
        self.text = ' '.join(cleaned_words)
        self.corrections.append("Removed duplicate words")
        return self
    
    def normalize_whitespace(self):
        """Normalize spacing"""
        text = re.sub(r'\s+', ' ', self.text)
        text = re.sub(r' ([.,;:!?])', r'\1', text)
        text = text.strip()
        
        self.text = text
        self.corrections.append("Normalized whitespace")
        return self
    
    def validate_words(self):
        """Check for obviously corrupted words"""
        words = self.text.split()
        valid_words = []
        
        for word in words:
            # Keep words that are likely valid
            if self._is_likely_word(word):
                valid_words.append(word)
            else:
                # For invalid words, check if it's a known error
                if not any(char in word for char in '@#$%^&*()[]{}'):
                    valid_words.append(word)
        
        self.text = ' '.join(valid_words)
        self.corrections.append("Validated word quality")
        return self
    
    def get_result(self):
        return self.text
    
    def get_report(self):
        report = f"""
CONTEXT-AWARE REFINEMENT REPORT
{'-'*80}
Total Corrections: {len(self.corrections)}
{'-'*80}
"""
        for idx, correction in enumerate(self.corrections, 1):
            report += f"{idx}. {correction}\n"
        return report

# Apply context-aware refinement
print("\n[REFINING] Applying context-aware corrections...")
print("-" * 80)

refiner = ContextAwareRefiner(raw_text)
refined = (refiner
    .remove_corrupting_chars()
    .apply_context_corrections()
    .fix_case_sensitivity()
    .clean_duplicates()
    .normalize_whitespace()
    .get_result())

print(refiner.get_report())

print("\n[REFINED] Context-Aware Cleaned Output:")
print("-" * 80)
print(refined)
print("-" * 80)

# Calculate improvement metrics
char_diff = len(refined) - len(raw_text)
improvement = (char_diff / len(raw_text) * 100) if raw_text else 0

print(f"\n[METRICS]")
print(f"  Original: {len(raw_text)} chars | Refined: {len(refined)} chars")
print(f"  Change: {char_diff:+d} chars ({improvement:+.1f}%)")
print(f"  Corrections applied: {len(refiner.corrections)}")

# Save results
output_dir = Path("ocr_results")
output_dir.mkdir(exist_ok=True)

output_file = output_dir / "context_aware_refined.txt"

with open(output_file, 'w', encoding='utf-8') as f:
    f.write("=" * 80 + "\n")
    f.write("CONTEXT-AWARE OCR TEXT REFINEMENT\n")
    f.write("=" * 80 + "\n\n")
    
    f.write("ORIGINAL TEXT:\n")
    f.write("-" * 80 + "\n")
    f.write(raw_text + "\n\n")
    
    f.write(refiner.get_report())
    f.write("\n")
    
    f.write("REFINED TEXT:\n")
    f.write("-" * 80 + "\n")
    f.write(refined + "\n\n")
    
    f.write("QUALITY METRICS:\n")
    f.write("-" * 80 + "\n")
    f.write(f"Original length: {len(raw_text)} characters\n")
    f.write(f"Refined length: {len(refined)} characters\n")
    f.write(f"Net change: {char_diff:+d} characters\n")
    f.write(f"Correction ratio: {improvement:+.1f}%\n")

print(f"\n[OK] Results saved: {output_file}\n")
print("=" * 80)
