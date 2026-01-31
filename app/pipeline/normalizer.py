"""
Text Normalization Module (Japanese-Specific)
==============================================

Raw OCR output is messy. This module cleans and normalizes
Japanese text to improve translation quality.

Handles:
- Remove broken punctuation
- Fix line breaks
- Join vertical text properly
- Normalize kana/kanji
- Remove OCR artifacts
- Fix common OCR mistakes

This step DIRECTLY affects translation quality.

Author: Manga Translator
"""

import re
import unicodedata
from typing import List, Optional, Tuple
from dataclasses import dataclass
import logging

from .ocr import OCRResult

logger = logging.getLogger(__name__)

# Try to import jaconv for Japanese text conversion
try:
    import jaconv
    JACONV_AVAILABLE = True
except ImportError:
    JACONV_AVAILABLE = False
    logger.warning("jaconv not installed. Some normalization features will be limited.")


@dataclass
class NormalizedText:
    """Represents normalized text with metadata."""
    
    # Original text from OCR
    original: str
    
    # Normalized/cleaned text
    normalized: str
    
    # Detected language (ja, en, mixed)
    language: str = "ja"
    
    # Whether the text is primarily Japanese
    is_japanese: bool = True
    
    # Reading order (preserved from OCR)
    order_index: int = -1
    
    # Source OCR result
    source_ocr: Optional[OCRResult] = None


class TextNormalizer:
    """
    Japanese text normalizer for OCR output.
    
    Cleans and standardizes OCR text for better translation.
    """
    
    # Japanese character ranges
    HIRAGANA_RANGE = (0x3040, 0x309F)
    KATAKANA_RANGE = (0x30A0, 0x30FF)
    KANJI_RANGE = (0x4E00, 0x9FFF)
    FULLWIDTH_RANGE = (0xFF00, 0xFFEF)
    
    # Common OCR mistakes in Japanese
    OCR_CORRECTIONS = {
        # Commonly confused characters
        "口": {"likely": "ロ", "context": "katakana"},  # Kanji mouth vs Katakana ro
        "力": {"likely": "カ", "context": "katakana"},  # Kanji power vs Katakana ka
        "工": {"likely": "エ", "context": "katakana"},  # Kanji craft vs Katakana e
        "二": {"likely": "ニ", "context": "katakana"},  # Kanji two vs Katakana ni
        "夕": {"likely": "タ", "context": "katakana"},  # Kanji evening vs Katakana ta
        
        # Punctuation fixes
        "。": {"alternatives": [".", "o", "O"]},
        "、": {"alternatives": [",", "'"]},
        "ー": {"alternatives": ["一", "-", "−", "—", "|", "l", "I"]},
        "「": {"alternatives": ["[", "「", "『"]},
        "」": {"alternatives": ["]", "」", "』"]},
        
        # Common symbols
        "…": {"alternatives": ["...", "。。。", "・・・"]},
        "？": {"alternatives": ["?", "7"]},
        "！": {"alternatives": ["!", "i", "l"]},
    }
    
    # OCR artifact patterns to remove
    ARTIFACT_PATTERNS = [
        r'[\x00-\x1F]',           # Control characters
        r'[■□●○◆◇▲△▼▽]',         # Shape characters (often artifacts)
        r'\s{3,}',                 # Excessive whitespace
        r'[・]{3,}',               # Excessive dots
    ]
    
    # Patterns for line break normalization
    LINE_BREAK_PATTERNS = [
        (r'\n{3,}', '\n\n'),       # Multiple newlines to double
        (r'([^。！？\n])\n([^\n])', r'\1\2'),  # Join mid-sentence breaks
    ]
    
    def __init__(self):
        """Initialize the normalizer."""
        self.jaconv_available = JACONV_AVAILABLE
    
    def normalize(self, text: str, source_ocr: Optional[OCRResult] = None) -> NormalizedText:
        """
        Normalize OCR text for translation.
        
        Args:
            text: Raw OCR text
            source_ocr: Optional source OCR result for context
            
        Returns:
            NormalizedText object with cleaned text
        """
        original = text
        
        if not text or not text.strip():
            return NormalizedText(
                original=original,
                normalized="",
                is_japanese=False,
                source_ocr=source_ocr
            )
        
        # Step 1: Remove artifacts
        text = self._remove_artifacts(text)
        
        # Step 2: Normalize Unicode
        text = self._normalize_unicode(text)
        
        # Step 3: Fix punctuation
        text = self._normalize_punctuation(text)
        
        # Step 4: Fix character width (fullwidth/halfwidth)
        text = self._normalize_width(text)
        
        # Step 5: Fix common OCR mistakes
        text = self._fix_ocr_mistakes(text)
        
        # Step 6: Normalize line breaks
        text = self._normalize_line_breaks(text)
        
        # Step 7: Final cleanup
        text = self._final_cleanup(text)
        
        # Detect if Japanese
        is_japanese = self._is_japanese(text)
        language = "ja" if is_japanese else self._detect_language(text)
        
        logger.debug(f"Normalized: '{original[:30]}...' -> '{text[:30]}...'")
        
        return NormalizedText(
            original=original,
            normalized=text,
            language=language,
            is_japanese=is_japanese,
            source_ocr=source_ocr
        )
    
    def normalize_batch(self, ocr_results: List[OCRResult]) -> List[NormalizedText]:
        """
        Normalize a batch of OCR results.
        
        Args:
            ocr_results: List of OCR results
            
        Returns:
            List of NormalizedText objects
        """
        normalized = []
        
        for i, result in enumerate(ocr_results):
            norm = self.normalize(result.text, source_ocr=result)
            norm.order_index = i
            normalized.append(norm)
        
        return normalized
    
    def _remove_artifacts(self, text: str) -> str:
        """Remove common OCR artifacts."""
        for pattern in self.ARTIFACT_PATTERNS:
            text = re.sub(pattern, '', text)
        return text
    
    def _normalize_unicode(self, text: str) -> str:
        """Normalize Unicode characters to standard forms."""
        # NFC normalization (compose characters)
        text = unicodedata.normalize('NFC', text)
        return text
    
    def _normalize_punctuation(self, text: str) -> str:
        """Normalize Japanese punctuation marks."""
        # Convert various dash-like characters to proper long vowel mark
        dashes = ['−', '—', '–', '―', 'ー']
        for dash in dashes:
            if self._is_in_japanese_context(text, dash):
                text = text.replace(dash, 'ー')
        
        # Normalize quotation marks
        text = text.replace('『', '「')
        text = text.replace('』', '」')
        text = text.replace('"', '「')
        text = text.replace('"', '」')
        
        # Normalize ellipsis
        text = re.sub(r'\.{3,}', '…', text)
        text = re.sub(r'。{2,}', '…', text)
        
        return text
    
    def _normalize_width(self, text: str) -> str:
        """Normalize character width (fullwidth/halfwidth)."""
        if not self.jaconv_available:
            return text
        
        # Convert halfwidth katakana to fullwidth
        text = jaconv.h2z(text, kana=True, digit=False, ascii=False)
        
        # Keep numbers and ASCII as halfwidth for better readability
        text = jaconv.z2h(text, kana=False, digit=True, ascii=True)
        
        return text
    
    def _fix_ocr_mistakes(self, text: str) -> str:
        """Fix common OCR character confusion."""
        # Context-aware fixes
        result = []
        chars = list(text)
        
        for i, char in enumerate(chars):
            # Get surrounding context
            before = chars[i-1] if i > 0 else ''
            after = chars[i+1] if i < len(chars)-1 else ''
            
            # Check if this character should be corrected
            corrected = self._correct_char(char, before, after)
            result.append(corrected)
        
        return ''.join(result)
    
    def _correct_char(self, char: str, before: str, after: str) -> str:
        """Correct a single character based on context."""
        # If character is in katakana context, convert lookalikes
        if self._is_katakana(before) or self._is_katakana(after):
            # Kanji that look like katakana
            katakana_lookalikes = {
                '口': 'ロ',
                '力': 'カ',
                '工': 'エ',
                '二': 'ニ',
                '夕': 'タ',
                '十': 'ト',
            }
            if char in katakana_lookalikes:
                return katakana_lookalikes[char]
        
        # If in hiragana context, keep as-is (kanji is normal)
        
        return char
    
    def _normalize_line_breaks(self, text: str) -> str:
        """Normalize line breaks and join fragmented text."""
        for pattern, replacement in self.LINE_BREAK_PATTERNS:
            text = re.sub(pattern, replacement, text)
        
        # For vertical text that was split, join without spaces
        # Japanese doesn't use spaces between words
        if self._is_primarily_japanese(text):
            text = re.sub(r'([ぁ-んァ-ン一-龯])\s+([ぁ-んァ-ン一-龯])', r'\1\2', text)
        
        return text
    
    def _final_cleanup(self, text: str) -> str:
        """Final cleanup pass."""
        # Trim whitespace
        text = text.strip()
        
        # Remove duplicate spaces
        text = re.sub(r' +', ' ', text)
        
        # Remove spaces before Japanese punctuation
        text = re.sub(r' ([。、！？])', r'\1', text)
        
        # Remove spaces around Japanese brackets
        text = re.sub(r' ?([「『（]) ?', r'\1', text)
        text = re.sub(r' ?([」』）]) ?', r'\1', text)
        
        return text
    
    def _is_japanese(self, text: str) -> bool:
        """Check if text contains Japanese characters."""
        for char in text:
            if self._is_hiragana(char) or self._is_katakana(char) or self._is_kanji(char):
                return True
        return False
    
    def _is_primarily_japanese(self, text: str) -> bool:
        """Check if text is primarily Japanese (>50% Japanese characters)."""
        if not text:
            return False
        
        jp_count = sum(1 for c in text if self._is_hiragana(c) or 
                       self._is_katakana(c) or self._is_kanji(c))
        return jp_count / len(text) > 0.5
    
    def _is_hiragana(self, char: str) -> bool:
        """Check if character is hiragana."""
        if not char or len(char) != 1:
            return False
        return self.HIRAGANA_RANGE[0] <= ord(char) <= self.HIRAGANA_RANGE[1]
    
    def _is_katakana(self, char: str) -> bool:
        """Check if character is katakana."""
        if not char or len(char) != 1:
            return False
        return self.KATAKANA_RANGE[0] <= ord(char) <= self.KATAKANA_RANGE[1]
    
    def _is_kanji(self, char: str) -> bool:
        """Check if character is kanji."""
        if not char or len(char) != 1:
            return False
        return self.KANJI_RANGE[0] <= ord(char) <= self.KANJI_RANGE[1]
    
    def _is_in_japanese_context(self, text: str, char: str) -> bool:
        """Check if a character appears in Japanese context."""
        idx = text.find(char)
        if idx == -1:
            return False
        
        # Check surrounding characters
        before = text[idx-1] if idx > 0 else ''
        after = text[idx+1] if idx < len(text)-1 else ''
        
        return (self._is_hiragana(before) or self._is_katakana(before) or 
                self._is_kanji(before) or self._is_hiragana(after) or 
                self._is_katakana(after) or self._is_kanji(after))
    
    def _detect_language(self, text: str) -> str:
        """Detect text language (simplified detection)."""
        if self._is_japanese(text):
            return "ja"
        
        # Check for Chinese (no hiragana/katakana, but has kanji)
        has_kanji = any(self._is_kanji(c) for c in text)
        has_kana = any(self._is_hiragana(c) or self._is_katakana(c) for c in text)
        
        if has_kanji and not has_kana:
            return "zh"  # Likely Chinese
        
        # Check for Korean
        korean_range = (0xAC00, 0xD7AF)
        if any(korean_range[0] <= ord(c) <= korean_range[1] for c in text):
            return "ko"
        
        return "en"  # Default to English


class TextJoiner:
    """
    Utility class to join fragmented text from multiple OCR regions.
    
    Manga text is often split across multiple speech bubbles or
    detection regions. This class helps join them in reading order.
    """
    
    @staticmethod
    def join_manga_text(normalized_texts: List[NormalizedText],
                        reading_order: str = "rtl") -> str:
        """
        Join normalized text in manga reading order.
        
        Args:
            normalized_texts: List of normalized text objects
            reading_order: "rtl" for Japanese (right-to-left, top-to-bottom)
                          "ltr" for Western (left-to-right)
                          
        Returns:
            Combined text string
        """
        if not normalized_texts:
            return ""
        
        # Sort by order index if available
        sorted_texts = sorted(
            normalized_texts,
            key=lambda t: t.order_index if t.order_index >= 0 else 0
        )
        
        # Join with appropriate separator
        # Japanese doesn't need spaces between sentences
        texts = [t.normalized for t in sorted_texts if t.normalized]
        
        if all(t.is_japanese for t in sorted_texts):
            # Japanese: Join without spaces, but keep sentence breaks
            return "".join(texts)
        else:
            # Mixed or English: Use spaces
            return " ".join(texts)
    
    @staticmethod
    def split_for_translation(text: str, max_length: int = 500) -> List[str]:
        """
        Split long text into chunks for translation.
        
        Translation APIs often have length limits, and splitting
        at natural boundaries improves quality.
        
        Args:
            text: Text to split
            max_length: Maximum chunk length
            
        Returns:
            List of text chunks
        """
        if len(text) <= max_length:
            return [text]
        
        chunks = []
        current_chunk = ""
        
        # Split on sentence boundaries
        sentence_endings = ['。', '！', '？', '.', '!', '?', '\n']
        
        for char in text:
            current_chunk += char
            
            if char in sentence_endings and len(current_chunk) >= max_length // 2:
                chunks.append(current_chunk.strip())
                current_chunk = ""
        
        if current_chunk.strip():
            chunks.append(current_chunk.strip())
        
        return chunks


def normalize_text(text: str) -> str:
    """Quick function to normalize Japanese text."""
    normalizer = TextNormalizer()
    result = normalizer.normalize(text)
    return result.normalized
