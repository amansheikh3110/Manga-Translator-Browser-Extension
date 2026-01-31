"""
Image Pre-Processing Module
============================

This module handles all image preprocessing steps that are CRITICAL for OCR quality.
OCR accuracy depends MORE on preprocessing than OCR engine choice.

Pipeline:
1. Load and validate image
2. Convert to grayscale
3. Increase contrast
4. Denoise
5. Sharpen edges
6. Upscale low-resolution images
7. Binarize (adaptive thresholding)
8. Deskew if needed

Author: Manga Translator
"""

import cv2
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
from pathlib import Path
from typing import Union, Optional, Tuple
import logging

logger = logging.getLogger(__name__)


class ImagePreprocessor:
    """
    Image preprocessing class for manga/scan OCR optimization.
    
    This class implements a comprehensive preprocessing pipeline that
    significantly improves OCR accuracy on manga and scanned images.
    """
    
    def __init__(self, config=None):
        """
        Initialize the preprocessor with configuration.
        
        Args:
            config: PreprocessingConfig object with settings
        """
        if config is None:
            from ..config import get_config
            config = get_config().preprocessing
        
        self.enabled = config.enabled
        self.grayscale = config.grayscale
        self.contrast_enhancement = config.contrast_enhancement
        self.contrast_factor = config.contrast_factor
        self.denoise = config.denoise
        self.denoise_strength = config.denoise_strength
        self.sharpen = config.sharpen
        self.upscale = config.upscale
        self.upscale_factor = config.upscale_factor
        self.min_dimension = config.min_dimension
    
    def load_image(self, image_input: Union[str, Path, np.ndarray, Image.Image]) -> np.ndarray:
        """
        Load image from various sources and convert to numpy array.
        
        Args:
            image_input: File path, numpy array, or PIL Image
            
        Returns:
            numpy array in BGR format (OpenCV standard)
        """
        if isinstance(image_input, (str, Path)):
            # Load from file path
            path = str(image_input)
            image = cv2.imread(path)
            if image is None:
                raise ValueError(f"Could not load image from: {path}")
            logger.info(f"Loaded image from: {path}")
            return image
        
        elif isinstance(image_input, np.ndarray):
            # Already a numpy array
            return image_input.copy()
        
        elif isinstance(image_input, Image.Image):
            # Convert PIL Image to OpenCV format
            if image_input.mode == 'RGBA':
                image_input = image_input.convert('RGB')
            return cv2.cvtColor(np.array(image_input), cv2.COLOR_RGB2BGR)
        
        else:
            raise TypeError(f"Unsupported image type: {type(image_input)}")
    
    def to_grayscale(self, image: np.ndarray) -> np.ndarray:
        """
        Convert image to grayscale.
        
        Args:
            image: Input image (BGR or already grayscale)
            
        Returns:
            Grayscale image
        """
        if len(image.shape) == 2:
            # Already grayscale
            return image
        
        if len(image.shape) == 3 and image.shape[2] == 3:
            return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        if len(image.shape) == 3 and image.shape[2] == 4:
            return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
        
        return image
    
    def enhance_contrast(self, image: np.ndarray, factor: Optional[float] = None) -> np.ndarray:
        """
        Enhance image contrast using CLAHE (Contrast Limited Adaptive Histogram Equalization).
        
        CLAHE is superior to simple contrast adjustment for manga because:
        - It adapts to local regions (important for varied bubble backgrounds)
        - It prevents over-amplification of noise
        - It preserves text edges while enhancing readability
        
        Args:
            image: Input grayscale image
            factor: Contrast clip limit (higher = more contrast)
            
        Returns:
            Contrast-enhanced image
        """
        factor = factor or self.contrast_factor
        
        # Ensure grayscale
        if len(image.shape) == 3:
            gray = self.to_grayscale(image)
        else:
            gray = image
        
        # Apply CLAHE
        clahe = cv2.createCLAHE(clipLimit=factor, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        
        logger.debug(f"Applied CLAHE with clipLimit={factor}")
        return enhanced
    
    def denoise_image(self, image: np.ndarray, strength: Optional[int] = None) -> np.ndarray:
        """
        Remove noise from image using Non-Local Means Denoising.
        
        This is particularly important for:
        - Scanned manga with scanning artifacts
        - Low-quality image sources
        - JPEG compression artifacts
        
        Args:
            image: Input image
            strength: Denoising strength (h parameter)
            
        Returns:
            Denoised image
        """
        strength = strength or self.denoise_strength
        
        if len(image.shape) == 2:
            # Grayscale denoising
            denoised = cv2.fastNlMeansDenoising(image, None, strength, 7, 21)
        else:
            # Color denoising
            denoised = cv2.fastNlMeansDenoisingColored(image, None, strength, strength, 7, 21)
        
        logger.debug(f"Applied denoising with strength={strength}")
        return denoised
    
    def sharpen_image(self, image: np.ndarray) -> np.ndarray:
        """
        Sharpen image edges to improve text clarity.
        
        Uses unsharp masking technique which:
        - Enhances edge definition
        - Makes text strokes clearer
        - Improves OCR character recognition
        
        Args:
            image: Input image
            
        Returns:
            Sharpened image
        """
        # Unsharp masking kernel
        kernel = np.array([
            [-1, -1, -1],
            [-1,  9, -1],
            [-1, -1, -1]
        ])
        
        sharpened = cv2.filter2D(image, -1, kernel)
        logger.debug("Applied sharpening filter")
        return sharpened
    
    def upscale_image(self, image: np.ndarray, factor: Optional[int] = None) -> np.ndarray:
        """
        Upscale low-resolution images for better OCR.
        
        Small images with small text are OCR's worst enemy.
        Upscaling (even simple bicubic) significantly helps.
        
        Args:
            image: Input image
            factor: Upscale factor (2 = double size)
            
        Returns:
            Upscaled image if needed, or original if already large enough
        """
        factor = factor or self.upscale_factor
        
        h, w = image.shape[:2]
        min_dim = min(h, w)
        
        # Only upscale if image is small
        if min_dim < self.min_dimension:
            new_w = w * factor
            new_h = h * factor
            upscaled = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
            logger.info(f"Upscaled image from {w}x{h} to {new_w}x{new_h}")
            return upscaled
        
        logger.debug(f"Image already large enough ({w}x{h}), skipping upscale")
        return image
    
    def binarize(self, image: np.ndarray, method: str = "adaptive") -> np.ndarray:
        """
        Convert image to binary (black and white) for cleaner OCR.
        
        Adaptive thresholding is preferred for manga because:
        - Handles varying background colors (different bubbles)
        - Adapts to different lighting across the page
        - Works well with both black and white manga
        
        Args:
            image: Input grayscale image
            method: "adaptive" or "otsu"
            
        Returns:
            Binary image
        """
        # Ensure grayscale
        if len(image.shape) == 3:
            gray = self.to_grayscale(image)
        else:
            gray = image
        
        if method == "adaptive":
            # Adaptive thresholding - best for varying backgrounds
            binary = cv2.adaptiveThreshold(
                gray,
                255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY,
                11,  # Block size
                2    # C constant
            )
        else:
            # Otsu's method - good for bimodal histograms
            _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        logger.debug(f"Applied {method} binarization")
        return binary
    
    def deskew(self, image: np.ndarray, max_angle: float = 10.0) -> np.ndarray:
        """
        Correct image skew (rotation) for better OCR.
        
        Skewed text significantly reduces OCR accuracy.
        This detects and corrects small rotation angles.
        
        Args:
            image: Input image
            max_angle: Maximum angle to correct (degrees)
            
        Returns:
            Deskewed image
        """
        # Ensure grayscale for angle detection
        if len(image.shape) == 3:
            gray = self.to_grayscale(image)
        else:
            gray = image.copy()
        
        # Detect edges
        edges = cv2.Canny(gray, 50, 150, apertureSize=3)
        
        # Detect lines using Hough transform
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, 100, minLineLength=100, maxLineGap=10)
        
        if lines is None:
            logger.debug("No lines detected for deskew")
            return image
        
        # Calculate average angle
        angles = []
        for line in lines:
            x1, y1, x2, y2 = line[0]
            angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
            # Only consider near-horizontal or near-vertical lines
            if abs(angle) < max_angle or abs(abs(angle) - 90) < max_angle:
                if abs(angle) < max_angle:
                    angles.append(angle)
                else:
                    # Normalize vertical lines
                    angles.append(angle - 90 if angle > 0 else angle + 90)
        
        if not angles:
            logger.debug("No suitable lines for deskew angle calculation")
            return image
        
        # Median angle is more robust to outliers
        median_angle = np.median(angles)
        
        if abs(median_angle) < 0.5:
            logger.debug(f"Skew angle {median_angle:.2f}° is negligible")
            return image
        
        # Rotate image
        h, w = image.shape[:2]
        center = (w // 2, h // 2)
        rotation_matrix = cv2.getRotationMatrix2D(center, median_angle, 1.0)
        
        # Calculate new image dimensions
        cos = np.abs(rotation_matrix[0, 0])
        sin = np.abs(rotation_matrix[0, 1])
        new_w = int(h * sin + w * cos)
        new_h = int(h * cos + w * sin)
        
        # Adjust rotation matrix
        rotation_matrix[0, 2] += (new_w - w) / 2
        rotation_matrix[1, 2] += (new_h - h) / 2
        
        # Apply rotation
        deskewed = cv2.warpAffine(
            image, 
            rotation_matrix, 
            (new_w, new_h),
            borderMode=cv2.BORDER_REPLICATE
        )
        
        logger.info(f"Corrected skew by {median_angle:.2f}°")
        return deskewed
    
    def process(self, image_input: Union[str, Path, np.ndarray, Image.Image],
                return_intermediate: bool = False) -> Union[np.ndarray, dict]:
        """
        Run the full preprocessing pipeline on an image.
        
        This is the main entry point that applies all preprocessing steps
        in the optimal order for manga OCR.
        
        Args:
            image_input: Input image (path, numpy array, or PIL Image)
            return_intermediate: If True, return dict with all intermediate steps
            
        Returns:
            Preprocessed image ready for OCR, or dict of intermediate results
        """
        if not self.enabled:
            image = self.load_image(image_input)
            logger.info("Preprocessing disabled, returning original image")
            if return_intermediate:
                return {"final": image, "original": image}
            return image
        
        results = {}
        
        # Step 1: Load image
        image = self.load_image(image_input)
        original = image.copy()
        results["original"] = original
        logger.info(f"Processing image: {image.shape[1]}x{image.shape[0]}")
        
        # Step 2: Upscale if needed (do this first to preserve detail)
        if self.upscale:
            image = self.upscale_image(image)
            results["upscaled"] = image.copy()
        
        # Step 3: Convert to grayscale
        if self.grayscale:
            image = self.to_grayscale(image)
            results["grayscale"] = image.copy()
        
        # Step 4: Enhance contrast
        if self.contrast_enhancement:
            image = self.enhance_contrast(image)
            results["contrast"] = image.copy()
        
        # Step 5: Denoise
        if self.denoise:
            image = self.denoise_image(image)
            results["denoised"] = image.copy()
        
        # Step 6: Sharpen
        if self.sharpen:
            image = self.sharpen_image(image)
            results["sharpened"] = image.copy()
        
        results["final"] = image
        logger.info("Preprocessing complete")
        
        if return_intermediate:
            return results
        
        return image
    
    def process_for_detection(self, image_input: Union[str, Path, np.ndarray, Image.Image]) -> np.ndarray:
        """
        Preprocess image specifically for text detection.
        
        Text detection may need different preprocessing than OCR.
        This returns a color image optimized for detection.
        
        Args:
            image_input: Input image
            
        Returns:
            Preprocessed color image for text detection
        """
        image = self.load_image(image_input)
        
        # Upscale if needed
        if self.upscale:
            image = self.upscale_image(image)
        
        # Denoise but keep color
        if self.denoise:
            image = self.denoise_image(image)
        
        return image
    
    def process_region(self, image: np.ndarray, bbox: Tuple[int, int, int, int]) -> np.ndarray:
        """
        Process a specific region of the image for OCR.
        
        This is used to process individual text bubbles/regions
        after detection.
        
        Args:
            image: Full image
            bbox: Bounding box (x, y, width, height)
            
        Returns:
            Preprocessed region
        """
        x, y, w, h = bbox
        
        # Add padding to capture full characters at edges
        padding = 5
        x = max(0, x - padding)
        y = max(0, y - padding)
        w = min(image.shape[1] - x, w + 2 * padding)
        h = min(image.shape[0] - y, h + 2 * padding)
        
        # Extract region
        region = image[y:y+h, x:x+w].copy()
        
        # Process the region
        processed = self.process(region)
        
        return processed


# Utility functions for standalone use

def quick_preprocess(image_path: Union[str, Path]) -> np.ndarray:
    """Quick preprocessing with default settings."""
    preprocessor = ImagePreprocessor()
    return preprocessor.process(image_path)


def save_preprocessed(image: np.ndarray, output_path: Union[str, Path]) -> None:
    """Save preprocessed image to file."""
    cv2.imwrite(str(output_path), image)
    logger.info(f"Saved preprocessed image to: {output_path}")
