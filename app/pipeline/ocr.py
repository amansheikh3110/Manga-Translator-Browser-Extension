"""
OCR (Optical Character Recognition) Module
============================================

This module handles Japanese text extraction from images using OCR.

OCR engines DO NOT do the same thing - selection matters:

1. EasyOCR (RECOMMENDED for manga)
   - Deep learning based
   - Handles stylized fonts
   - Supports vertical text
   - Better for manga/comics

2. Tesseract (fallback)
   - Open source
   - Works offline
   - Better for clean printed text

IMPORTANT: OCR is NEVER perfect. Always expect post-processing corrections.

Author: Manga Translator
"""

import cv2
import numpy as np
from PIL import Image
from pathlib import Path
from typing import Union, List, Optional, Tuple, Dict, Any
from dataclasses import dataclass
import logging

from .text_detector import TextRegion

logger = logging.getLogger(__name__)


@dataclass
class OCRResult:
    """Represents OCR result for a text region."""
    
    # Extracted text
    text: str
    
    # Confidence score (0.0 to 1.0)
    confidence: float
    
    # Bounding box
    bbox: Tuple[int, int, int, int]
    
    # Source text region (if available)
    region: Optional[TextRegion] = None
    
    # Detected language
    language: str = "ja"
    
    # Is the text vertical
    is_vertical: bool = False
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "text": self.text,
            "confidence": self.confidence,
            "bbox": self.bbox,
            "language": self.language,
            "is_vertical": self.is_vertical
        }


class OCREngine:
    """
    OCR engine for Japanese text recognition in manga.
    
    Supports multiple backends:
    - EasyOCR (recommended): Best for manga with stylized fonts
    - Tesseract (fallback): Works offline, good for clean text
    """
    
    def __init__(self, config=None):
        """
        Initialize the OCR engine.
        
        Args:
            config: OCRConfig object with settings
        """
        if config is None:
            from ..config import get_config
            config = get_config().ocr
        
        self.engine = config.engine
        self.languages = config.languages
        self.use_gpu = config.gpu
        self.confidence_threshold = config.confidence_threshold
        
        # Lazy-loaded OCR engines
        self._easyocr_reader = None
        self._tesseract_available = None
    
    def _init_easyocr(self):
        """Initialize EasyOCR reader (lazy loading)."""
        if self._easyocr_reader is not None:
            return True
        
        try:
            import easyocr
            
            logger.info(f"Initializing EasyOCR with languages: {self.languages}")
            logger.info(f"GPU enabled: {self.use_gpu}")
            
            self._easyocr_reader = easyocr.Reader(
                self.languages,
                gpu=self.use_gpu,
                verbose=False
            )
            
            logger.info("EasyOCR initialized successfully")
            return True
            
        except ImportError:
            logger.error("EasyOCR not installed. Install with: pip install easyocr")
            return False
        except Exception as e:
            logger.error(f"Failed to initialize EasyOCR: {e}")
            return False
    
    def _check_tesseract(self) -> bool:
        """Check if Tesseract is available."""
        if self._tesseract_available is not None:
            return self._tesseract_available
        
        try:
            import pytesseract
            pytesseract.get_tesseract_version()
            self._tesseract_available = True
            logger.info("Tesseract is available")
            return True
        except Exception:
            self._tesseract_available = False
            logger.warning("Tesseract is not available")
            return False
    
    def recognize(self, image: Union[str, Path, np.ndarray, Image.Image],
                  regions: Optional[List[TextRegion]] = None) -> List[OCRResult]:
        """
        Perform OCR on an image.
        
        Args:
            image: Input image
            regions: Optional pre-detected text regions. If provided, OCR is
                     performed only on these regions for better accuracy.
                     
        Returns:
            List of OCRResult objects
        """
        # Load image
        if isinstance(image, (str, Path)):
            image = cv2.imread(str(image))
            if image is None:
                raise ValueError("Could not load image")
        elif isinstance(image, Image.Image):
            image = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        
        # Select OCR method
        if self.engine == "easyocr":
            results = self._recognize_easyocr(image, regions)
        elif self.engine == "tesseract":
            results = self._recognize_tesseract(image, regions)
        else:
            logger.warning(f"Unknown engine: {self.engine}, using easyocr")
            results = self._recognize_easyocr(image, regions)
        
        # Filter by confidence
        results = [r for r in results if r.confidence >= self.confidence_threshold]
        
        logger.info(f"OCR extracted {len(results)} text regions")
        return results
    
    def _recognize_easyocr(self, image: np.ndarray,
                           regions: Optional[List[TextRegion]] = None) -> List[OCRResult]:
        """
        Perform OCR using EasyOCR.
        
        EasyOCR advantages for manga:
        - Handles vertical Japanese text
        - Better with stylized/artistic fonts
        - Character-level detection
        """
        if not self._init_easyocr():
            logger.warning("EasyOCR not available, trying Tesseract")
            return self._recognize_tesseract(image, regions)
        
        results = []
        
        if regions:
            # OCR on specific regions (more accurate)
            for region in regions:
                x, y, w, h = region.bbox
                
                # Add padding
                pad = 5
                x1 = max(0, x - pad)
                y1 = max(0, y - pad)
                x2 = min(image.shape[1], x + w + pad)
                y2 = min(image.shape[0], y + h + pad)
                
                roi = image[y1:y2, x1:x2]
                
                # Perform OCR on region
                ocr_results = self._easyocr_reader.readtext(
                    roi,
                    paragraph=False,  # Keep individual text blocks
                    detail=1
                )
                
                for detection in ocr_results:
                    bbox, text, conf = detection
                    
                    if not text.strip():
                        continue
                    
                    # Adjust bbox coordinates to full image
                    result = OCRResult(
                        text=text.strip(),
                        confidence=conf,
                        bbox=(x, y, w, h),
                        region=region,
                        is_vertical=region.orientation == "vertical"
                    )
                    results.append(result)
        else:
            # Full image OCR
            ocr_results = self._easyocr_reader.readtext(
                image,
                paragraph=False,
                detail=1
            )
            
            for detection in ocr_results:
                bbox, text, conf = detection
                
                if not text.strip():
                    continue
                
                # Convert bbox format
                pts = np.array(bbox).astype(int)
                x = int(np.min(pts[:, 0]))
                y = int(np.min(pts[:, 1]))
                w = int(np.max(pts[:, 0]) - x)
                h = int(np.max(pts[:, 1]) - y)
                
                # Determine if vertical based on aspect ratio
                is_vertical = h > w * 1.5
                
                result = OCRResult(
                    text=text.strip(),
                    confidence=conf,
                    bbox=(x, y, w, h),
                    is_vertical=is_vertical
                )
                results.append(result)
        
        return results
    
    def _recognize_tesseract(self, image: np.ndarray,
                             regions: Optional[List[TextRegion]] = None) -> List[OCRResult]:
        """
        Perform OCR using Tesseract.
        
        Tesseract is a fallback option:
        - Open source and free
        - Works fully offline
        - Best for clean, printed text
        - Struggles with stylized manga fonts
        """
        if not self._check_tesseract():
            raise RuntimeError("No OCR engine available. Please install easyocr or tesseract.")
        
        import pytesseract
        
        results = []
        
        # Tesseract language configuration
        lang = "+".join(["jpn" if l == "ja" else l for l in self.languages])
        
        # Configure Tesseract for Japanese
        custom_config = r'--oem 3 --psm 6'
        
        if regions:
            for region in regions:
                x, y, w, h = region.bbox
                
                # Extract region
                roi = image[y:y+h, x:x+w]
                
                # Convert to RGB for Tesseract
                if len(roi.shape) == 3:
                    roi_rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
                else:
                    roi_rgb = roi
                
                # Tesseract PSM modes:
                # 5 = Vertical text
                # 6 = Uniform block of text
                psm = 5 if region.orientation == "vertical" else 6
                config = f'--oem 3 --psm {psm}'
                
                # Get text and confidence
                data = pytesseract.image_to_data(
                    roi_rgb,
                    lang=lang,
                    config=config,
                    output_type=pytesseract.Output.DICT
                )
                
                # Combine text from all detected words
                text_parts = []
                confidences = []
                
                for i, word in enumerate(data['text']):
                    if word.strip():
                        text_parts.append(word)
                        conf = data['conf'][i]
                        if conf != -1:
                            confidences.append(conf / 100.0)
                
                if text_parts:
                    full_text = " ".join(text_parts)
                    avg_conf = sum(confidences) / len(confidences) if confidences else 0.5
                    
                    result = OCRResult(
                        text=full_text,
                        confidence=avg_conf,
                        bbox=(x, y, w, h),
                        region=region,
                        is_vertical=region.orientation == "vertical"
                    )
                    results.append(result)
        else:
            # Full image OCR
            if len(image.shape) == 3:
                image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            else:
                image_rgb = image
            
            data = pytesseract.image_to_data(
                image_rgb,
                lang=lang,
                config=custom_config,
                output_type=pytesseract.Output.DICT
            )
            
            # Group by block
            blocks: Dict[int, List] = {}
            
            for i in range(len(data['text'])):
                if data['text'][i].strip():
                    block_num = data['block_num'][i]
                    if block_num not in blocks:
                        blocks[block_num] = []
                    blocks[block_num].append({
                        'text': data['text'][i],
                        'conf': data['conf'][i],
                        'left': data['left'][i],
                        'top': data['top'][i],
                        'width': data['width'][i],
                        'height': data['height'][i]
                    })
            
            for block_num, items in blocks.items():
                if not items:
                    continue
                
                # Combine text
                text = " ".join(item['text'] for item in items)
                
                # Calculate bounding box
                x = min(item['left'] for item in items)
                y = min(item['top'] for item in items)
                x2 = max(item['left'] + item['width'] for item in items)
                y2 = max(item['top'] + item['height'] for item in items)
                
                # Average confidence
                confs = [item['conf'] for item in items if item['conf'] != -1]
                avg_conf = sum(confs) / len(confs) / 100.0 if confs else 0.5
                
                result = OCRResult(
                    text=text,
                    confidence=avg_conf,
                    bbox=(x, y, x2 - x, y2 - y),
                    is_vertical=False
                )
                results.append(result)
        
        return results
    
    def recognize_region(self, image: np.ndarray, 
                         region: TextRegion) -> Optional[OCRResult]:
        """
        Perform OCR on a single region.
        
        Args:
            image: Full image
            region: Region to recognize
            
        Returns:
            OCRResult or None if recognition failed
        """
        results = self.recognize(image, regions=[region])
        return results[0] if results else None


class OCRPostProcessor:
    """
    Post-processor for OCR results.
    
    Handles common OCR errors and improves text quality.
    """
    
    # Common OCR error patterns for Japanese
    ERROR_PATTERNS = {
        # Commonly confused characters
        "ー": ["一", "I", "l", "|"],  # Long vowel mark
        "ロ": ["口", "□", "0", "O"],  # Katakana ro vs kanji mouth
        "カ": ["力", "刀"],           # Katakana ka vs kanji power
        "二": ["ニ", "="],            # Kanji two vs katakana ni
    }
    
    @staticmethod
    def clean_text(text: str) -> str:
        """
        Clean up OCR output text.
        
        Removes common artifacts and normalizes whitespace.
        """
        if not text:
            return ""
        
        # Remove excessive whitespace
        text = " ".join(text.split())
        
        # Remove common OCR artifacts
        artifacts = ["■", "□", "●", "○", "◆", "◇"]
        for artifact in artifacts:
            text = text.replace(artifact, "")
        
        return text.strip()
    
    @staticmethod
    def merge_vertical_text(results: List[OCRResult]) -> List[OCRResult]:
        """
        Merge vertically aligned text results.
        
        Japanese vertical text is often split into separate results.
        This merges them based on horizontal position.
        """
        if not results:
            return results
        
        # Separate vertical and horizontal
        vertical = [r for r in results if r.is_vertical]
        horizontal = [r for r in results if not r.is_vertical]
        
        if not vertical:
            return results
        
        # Sort vertical by x position (right to left for Japanese)
        vertical.sort(key=lambda r: -r.bbox[0])
        
        # Group by similar x positions
        merged_vertical = []
        x_threshold = 30
        
        current_group = [vertical[0]]
        
        for result in vertical[1:]:
            if abs(result.bbox[0] - current_group[-1].bbox[0]) < x_threshold:
                current_group.append(result)
            else:
                # Merge current group
                merged_vertical.append(OCRPostProcessor._merge_group(current_group))
                current_group = [result]
        
        if current_group:
            merged_vertical.append(OCRPostProcessor._merge_group(current_group))
        
        return horizontal + merged_vertical
    
    @staticmethod
    def _merge_group(group: List[OCRResult]) -> OCRResult:
        """Merge a group of OCR results."""
        if len(group) == 1:
            return group[0]
        
        # Sort by y position (top to bottom)
        group.sort(key=lambda r: r.bbox[1])
        
        # Combine text
        text = "".join(r.text for r in group)
        
        # Calculate combined bbox
        x = min(r.bbox[0] for r in group)
        y = min(r.bbox[1] for r in group)
        x2 = max(r.bbox[0] + r.bbox[2] for r in group)
        y2 = max(r.bbox[1] + r.bbox[3] for r in group)
        
        # Average confidence
        avg_conf = sum(r.confidence for r in group) / len(group)
        
        return OCRResult(
            text=text,
            confidence=avg_conf,
            bbox=(x, y, x2 - x, y2 - y),
            is_vertical=True
        )


def perform_ocr(image_path: Union[str, Path]) -> List[OCRResult]:
    """Quick function to perform OCR on an image."""
    engine = OCREngine()
    return engine.recognize(image_path)
