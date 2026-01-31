"""
Text Region Detection Module
=============================

This module detects text regions in manga/images BEFORE OCR.
This step is critical because Japanese manga text is:
- Often vertical
- Inside speech bubbles
- Overlapping artwork
- Has varying orientations

Supported methods:
1. CRAFT (Character Region Awareness For Text) - BEST for manga
2. OpenCV-based detection - Fallback, offline

Author: Manga Translator
"""

import cv2
import numpy as np
from PIL import Image
from pathlib import Path
from typing import Union, List, Tuple, Optional, Dict, Any
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)


@dataclass
class TextRegion:
    """Represents a detected text region in an image."""
    
    # Bounding box coordinates
    x: int
    y: int
    width: int
    height: int
    
    # Confidence score (0.0 to 1.0)
    confidence: float
    
    # Polygon points for non-rectangular regions
    polygon: Optional[List[Tuple[int, int]]] = None
    
    # Detected orientation
    orientation: str = "horizontal"  # "horizontal" or "vertical"
    
    # Reading order index (assigned during layout analysis)
    order_index: int = -1
    
    # Extracted text (if available from detection)
    text: Optional[str] = None
    
    @property
    def bbox(self) -> Tuple[int, int, int, int]:
        """Return bounding box as (x, y, w, h) tuple."""
        return (self.x, self.y, self.width, self.height)
    
    @property
    def center(self) -> Tuple[int, int]:
        """Return center point of the region."""
        return (self.x + self.width // 2, self.y + self.height // 2)
    
    @property
    def area(self) -> int:
        """Return area of the bounding box."""
        return self.width * self.height
    
    @property
    def aspect_ratio(self) -> float:
        """Return aspect ratio (width / height)."""
        if self.height == 0:
            return 0
        return self.width / self.height
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "x": self.x,
            "y": self.y,
            "width": self.width,
            "height": self.height,
            "confidence": self.confidence,
            "polygon": self.polygon,
            "orientation": self.orientation,
            "order_index": self.order_index,
            "text": self.text
        }


class TextDetector:
    """
    Text region detector for manga images.
    
    Supports multiple detection backends:
    - EasyOCR: Best for manga, includes built-in text detection
    - CRAFT: Character-level detection
    - OpenCV: Fallback method, fully offline
    """
    
    def __init__(self, config=None):
        """
        Initialize the text detector.
        
        Args:
            config: TextDetectionConfig object
        """
        if config is None:
            from ..config import get_config
            config = get_config().text_detection
        
        self.engine = config.engine
        self.craft_config = config.craft
        
        # Lazy load detection models
        self._craft_detector = None
        self._easyocr_reader = None
        self._initialized = False
    
    def _init_easyocr(self):
        """Initialize EasyOCR for text detection (lazy loading)."""
        if self._easyocr_reader is not None:
            return True
        
        try:
            import easyocr
            # Japanese only works with English in EasyOCR
            self._easyocr_reader = easyocr.Reader(
                ['ja', 'en'], 
                gpu=False,
                verbose=False
            )
            logger.info("EasyOCR detector initialized with ja, en")
            return True
        except Exception as e:
            logger.warning(f"EasyOCR initialization failed: {e}")
            return False
    
    def _init_craft(self):
        """Initialize CRAFT text detector (lazy loading)."""
        if self._craft_detector is not None:
            return
        
        try:
            from craft_text_detector import Craft
            
            self._craft_detector = Craft(
                output_dir=None,  # Don't save intermediate files
                crop_type="poly",
                cuda=True,  # Use GPU if available
                text_threshold=self.craft_config.text_threshold,
                link_threshold=self.craft_config.link_threshold,
                low_text=self.craft_config.low_text,
            )
            logger.info("CRAFT detector initialized successfully")
            
        except ImportError:
            logger.warning("CRAFT not available, falling back to OpenCV")
            self.engine = "opencv"
        except Exception as e:
            logger.warning(f"CRAFT initialization failed: {e}, falling back to OpenCV")
            self.engine = "opencv"
    
    def detect(self, image: Union[str, Path, np.ndarray, Image.Image],
               min_confidence: float = 0.3) -> List[TextRegion]:
        """
        Detect text regions in an image.
        
        Args:
            image: Input image (path, numpy array, or PIL Image)
            min_confidence: Minimum confidence threshold
            
        Returns:
            List of TextRegion objects
        """
        # Load image if path
        if isinstance(image, (str, Path)):
            image = cv2.imread(str(image))
            if image is None:
                raise ValueError(f"Could not load image")
        elif isinstance(image, Image.Image):
            image = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        
        # Try EasyOCR first (most reliable for manga)
        regions = self._detect_easyocr(image, min_confidence)
        
        # Fall back to CRAFT if EasyOCR found nothing
        if not regions and self.engine == "craft":
            regions = self._detect_craft(image, min_confidence)
        
        # Final fallback to OpenCV
        if not regions:
            regions = self._detect_opencv(image, min_confidence)
        
        # Detect orientation for each region
        regions = self._detect_orientations(image, regions)
        
        logger.info(f"Detected {len(regions)} text regions")
        return regions
    
    def _detect_easyocr(self, image: np.ndarray, min_confidence: float) -> List[TextRegion]:
        """
        Detect text using EasyOCR's built-in detection.
        
        EasyOCR is excellent for manga because it:
        - Handles vertical Japanese text
        - Works with stylized fonts
        - Has good accuracy on manga/comics
        
        Also extracts text in the same pass for efficiency.
        """
        if not self._init_easyocr():
            logger.warning("EasyOCR not available")
            return []
        
        try:
            # Convert BGR to RGB for EasyOCR
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Run EasyOCR detection with optimized settings for manga
            results = self._easyocr_reader.readtext(
                image_rgb, 
                detail=1,
                paragraph=False,    # Keep individual text blocks
                min_size=5,         # Detect smaller text
                text_threshold=0.3, # Lower threshold to catch more text
                low_text=0.2,       # Lower threshold for weak text
                link_threshold=0.2, # Lower link threshold
                width_ths=0.7,      # Width threshold for merging
                decoder='greedy',   # Faster decoder
            )
            
            regions = []
            for detection in results:
                bbox, text, conf = detection
                
                # Use lower threshold to catch more text
                if conf < min_confidence * 0.5:  # Allow lower confidence
                    continue
                
                # Skip empty text
                if not text or not text.strip():
                    continue
                
                # Convert bbox format (list of 4 points) to x, y, w, h
                pts = np.array(bbox).astype(int)
                x = int(np.min(pts[:, 0]))
                y = int(np.min(pts[:, 1]))
                w = int(np.max(pts[:, 0]) - x)
                h = int(np.max(pts[:, 1]) - y)
                
                # Skip very small regions
                if w < 5 or h < 5:
                    continue
                
                # Convert polygon to list of tuples
                polygon = [(int(p[0]), int(p[1])) for p in bbox]
                
                # Determine orientation based on aspect ratio
                orientation = "vertical" if h > w * 1.5 else "horizontal"
                
                region = TextRegion(
                    x=x,
                    y=y,
                    width=w,
                    height=h,
                    confidence=conf,
                    polygon=polygon,
                    orientation=orientation,
                    text=text.strip()  # Store the extracted text!
                )
                regions.append(region)
            
            logger.info(f"EasyOCR detected {len(regions)} regions with text")
            return regions
            
        except Exception as e:
            logger.error(f"EasyOCR detection failed: {e}")
            return []
    
    def _detect_craft(self, image: np.ndarray, min_confidence: float) -> List[TextRegion]:
        """
        Detect text using CRAFT.
        
        CRAFT excels at:
        - Character-level detection
        - Handling curved text
        - Detecting vertical text
        - Works well with manga stylized fonts
        """
        self._init_craft()
        
        if self._craft_detector is None:
            logger.warning("CRAFT not available, using OpenCV")
            return self._detect_opencv(image, min_confidence)
        
        try:
            # Convert to RGB for CRAFT
            if len(image.shape) == 3:
                image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            else:
                image_rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
            
            # Run CRAFT detection
            prediction_result = self._craft_detector.detect_text(image_rgb)
            
            regions = []
            boxes = prediction_result.get("boxes", [])
            
            for box in boxes:
                # CRAFT returns polygon points
                box = np.array(box).astype(int)
                
                # Get bounding rectangle
                x_coords = box[:, 0]
                y_coords = box[:, 1]
                x = int(np.min(x_coords))
                y = int(np.min(y_coords))
                width = int(np.max(x_coords) - x)
                height = int(np.max(y_coords) - y)
                
                # Skip very small regions
                if width < 10 or height < 10:
                    continue
                
                # Convert polygon to list of tuples
                polygon = [(int(p[0]), int(p[1])) for p in box]
                
                region = TextRegion(
                    x=x,
                    y=y,
                    width=width,
                    height=height,
                    confidence=0.9,  # CRAFT doesn't provide confidence, assume high
                    polygon=polygon
                )
                regions.append(region)
            
            return regions
            
        except Exception as e:
            logger.error(f"CRAFT detection failed: {e}")
            return self._detect_opencv(image, min_confidence)
    
    def _detect_opencv(self, image: np.ndarray, min_confidence: float) -> List[TextRegion]:
        """
        Detect text using classical OpenCV methods.
        
        This is a fallback method that works offline without ML models.
        Uses morphological operations to find text-like regions.
        """
        # Convert to grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        # Apply adaptive thresholding
        binary = cv2.adaptiveThreshold(
            gray, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            11, 2
        )
        
        # Morphological operations to connect text characters
        # Horizontal kernel for horizontal text
        kernel_h = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 3))
        # Vertical kernel for vertical text
        kernel_v = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 15))
        
        # Dilate to connect characters
        dilated_h = cv2.dilate(binary, kernel_h, iterations=2)
        dilated_v = cv2.dilate(binary, kernel_v, iterations=2)
        
        # Combine horizontal and vertical
        combined = cv2.bitwise_or(dilated_h, dilated_v)
        
        # Find contours
        contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        regions = []
        image_area = image.shape[0] * image.shape[1]
        
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            area = w * h
            
            # Filter by size
            if area < 100 or area > image_area * 0.5:
                continue
            
            # Filter by aspect ratio (text regions shouldn't be too square or too extreme)
            aspect = w / h if h > 0 else 0
            if aspect < 0.1 or aspect > 10:
                continue
            
            # Calculate confidence based on fill ratio
            roi = binary[y:y+h, x:x+w]
            fill_ratio = np.sum(roi > 0) / (w * h) if (w * h) > 0 else 0
            
            # Text regions typically have 10-70% fill
            if fill_ratio < 0.05 or fill_ratio > 0.8:
                continue
            
            confidence = min(1.0, fill_ratio * 2)
            
            if confidence >= min_confidence:
                region = TextRegion(
                    x=x,
                    y=y,
                    width=w,
                    height=h,
                    confidence=confidence
                )
                regions.append(region)
        
        # Merge overlapping regions
        regions = self._merge_overlapping_regions(regions)
        
        return regions
    
    def _merge_overlapping_regions(self, regions: List[TextRegion], 
                                    overlap_threshold: float = 0.3) -> List[TextRegion]:
        """
        Merge overlapping text regions.
        
        Args:
            regions: List of detected regions
            overlap_threshold: IoU threshold for merging
            
        Returns:
            Merged list of regions
        """
        if not regions:
            return regions
        
        # Sort by area (largest first)
        regions = sorted(regions, key=lambda r: r.area, reverse=True)
        
        merged = []
        used = set()
        
        for i, region_a in enumerate(regions):
            if i in used:
                continue
            
            # Find overlapping regions
            to_merge = [region_a]
            
            for j, region_b in enumerate(regions[i+1:], start=i+1):
                if j in used:
                    continue
                
                if self._compute_iou(region_a, region_b) > overlap_threshold:
                    to_merge.append(region_b)
                    used.add(j)
            
            # Merge the regions
            if len(to_merge) > 1:
                merged_region = self._merge_regions(to_merge)
                merged.append(merged_region)
            else:
                merged.append(region_a)
        
        return merged
    
    def _compute_iou(self, region_a: TextRegion, region_b: TextRegion) -> float:
        """Compute Intersection over Union of two regions."""
        # Compute intersection
        x1 = max(region_a.x, region_b.x)
        y1 = max(region_a.y, region_b.y)
        x2 = min(region_a.x + region_a.width, region_b.x + region_b.width)
        y2 = min(region_a.y + region_a.height, region_b.y + region_b.height)
        
        if x2 <= x1 or y2 <= y1:
            return 0.0
        
        intersection = (x2 - x1) * (y2 - y1)
        union = region_a.area + region_b.area - intersection
        
        return intersection / union if union > 0 else 0.0
    
    def _merge_regions(self, regions: List[TextRegion]) -> TextRegion:
        """Merge multiple regions into one."""
        min_x = min(r.x for r in regions)
        min_y = min(r.y for r in regions)
        max_x = max(r.x + r.width for r in regions)
        max_y = max(r.y + r.height for r in regions)
        
        avg_confidence = sum(r.confidence for r in regions) / len(regions)
        
        return TextRegion(
            x=min_x,
            y=min_y,
            width=max_x - min_x,
            height=max_y - min_y,
            confidence=avg_confidence
        )
    
    def _detect_orientations(self, image: np.ndarray, 
                             regions: List[TextRegion]) -> List[TextRegion]:
        """
        Detect text orientation (horizontal/vertical) for each region.
        
        This is critical for Japanese manga where text can be vertical.
        
        Args:
            image: Source image
            regions: Detected text regions
            
        Returns:
            Regions with orientation field set
        """
        for region in regions:
            # Use aspect ratio as primary indicator
            # Vertical text regions are typically taller than wide
            aspect = region.aspect_ratio
            
            if aspect < 0.7:
                # Much taller than wide = likely vertical text
                region.orientation = "vertical"
            elif aspect > 1.5:
                # Much wider than tall = likely horizontal text
                region.orientation = "horizontal"
            else:
                # Analyze the region content for more accuracy
                region.orientation = self._analyze_text_direction(image, region)
        
        return regions
    
    def _analyze_text_direction(self, image: np.ndarray, 
                                region: TextRegion) -> str:
        """
        Analyze text direction by examining stroke patterns.
        
        Uses projection profiles to determine if text flows
        horizontally or vertically.
        """
        x, y, w, h = region.bbox
        
        # Extract region
        if len(image.shape) == 3:
            roi = cv2.cvtColor(image[y:y+h, x:x+w], cv2.COLOR_BGR2GRAY)
        else:
            roi = image[y:y+h, x:x+w]
        
        # Binarize
        _, binary = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        # Compute projection profiles
        horizontal_proj = np.sum(binary, axis=1)  # Sum along rows
        vertical_proj = np.sum(binary, axis=0)    # Sum along columns
        
        # Count peaks (transitions indicate character boundaries)
        h_peaks = self._count_peaks(horizontal_proj)
        v_peaks = self._count_peaks(vertical_proj)
        
        # Vertical text has more horizontal peaks (character stacked vertically)
        # Horizontal text has more vertical peaks (characters side by side)
        if h_peaks > v_peaks * 1.2:
            return "vertical"
        else:
            return "horizontal"
    
    def _count_peaks(self, profile: np.ndarray, threshold: float = 0.3) -> int:
        """Count the number of peaks in a projection profile."""
        if len(profile) == 0:
            return 0
        
        # Normalize
        max_val = np.max(profile)
        if max_val == 0:
            return 0
        
        normalized = profile / max_val
        
        # Count transitions above threshold
        above_threshold = normalized > threshold
        transitions = np.diff(above_threshold.astype(int))
        
        # Count positive transitions (entering a peak)
        return np.sum(transitions == 1)
    
    def visualize(self, image: np.ndarray, regions: List[TextRegion],
                  output_path: Optional[Union[str, Path]] = None) -> np.ndarray:
        """
        Visualize detected text regions on the image.
        
        Args:
            image: Input image
            regions: Detected regions
            output_path: Optional path to save visualization
            
        Returns:
            Image with visualized regions
        """
        vis = image.copy()
        
        for i, region in enumerate(regions):
            # Color based on orientation
            color = (0, 255, 0) if region.orientation == "horizontal" else (255, 0, 0)
            
            # Draw bounding box
            cv2.rectangle(
                vis,
                (region.x, region.y),
                (region.x + region.width, region.y + region.height),
                color, 2
            )
            
            # Draw polygon if available
            if region.polygon:
                pts = np.array(region.polygon, np.int32)
                cv2.polylines(vis, [pts], True, color, 2)
            
            # Add label
            label = f"{i+1}: {region.orientation[:1].upper()} {region.confidence:.2f}"
            cv2.putText(
                vis, label,
                (region.x, region.y - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5, color, 1
            )
        
        if output_path:
            cv2.imwrite(str(output_path), vis)
            logger.info(f"Saved visualization to: {output_path}")
        
        return vis


def detect_text_regions(image_path: Union[str, Path]) -> List[TextRegion]:
    """Quick function to detect text regions in an image."""
    detector = TextDetector()
    return detector.detect(image_path)
