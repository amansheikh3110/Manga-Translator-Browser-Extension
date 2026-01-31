"""
Pipeline Modules
=================

This package contains all the pipeline components for manga translation:

1. preprocessor - Image preprocessing for better OCR
2. text_detector - Detect text regions in images
3. ocr - Optical Character Recognition
4. normalizer - Japanese text normalization
5. translator - Translation engines
6. layout - Layout reconstruction
7. renderer - Overlay rendering
"""

from .preprocessor import ImagePreprocessor
from .text_detector import TextDetector
from .ocr import OCREngine
from .normalizer import TextNormalizer
from .translator import TranslationEngine
from .layout import LayoutManager
from .renderer import OverlayRenderer

__all__ = [
    'ImagePreprocessor',
    'TextDetector',
    'OCREngine',
    'TextNormalizer',
    'TranslationEngine',
    'LayoutManager',
    'OverlayRenderer',
]
