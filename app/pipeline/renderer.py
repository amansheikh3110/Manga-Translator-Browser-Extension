"""
Overlay Rendering Module
=========================

This is where results feel "magical".

This module renders translated English text back onto the image:
- Draws background patch to cover original Japanese text
- Renders English text with proper styling
- Matches font style to manga feel
- Handles bubble shape constraints

Professional tools:
- Mimic manga font styles
- Handle bubble shape constraints
- Create seamless overlays

Author: Manga Translator
"""

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pathlib import Path
from typing import List, Tuple, Optional, Union
import logging

from .layout import TextBox

logger = logging.getLogger(__name__)


class OverlayRenderer:
    """
    Renders translated text overlays on manga images.
    
    Creates visually appealing text overlays that:
    - Cover the original Japanese text
    - Display English translation
    - Maintain readability
    - Look natural in the manga context
    """
    
    # Default fonts to try (in order of preference)
    DEFAULT_FONTS = [
        "arial.ttf",
        "Arial.ttf",
        "DejaVuSans.ttf",
        "FreeSans.ttf",
        "NotoSans-Regular.ttf",
        "Roboto-Regular.ttf",
    ]
    
    # Manga-style fonts (if available)
    MANGA_FONTS = [
        "CC Wild Words Roman.ttf",
        "Anime Ace.ttf",
        "Komika Text.ttf",
        "Bangers-Regular.ttf",
    ]
    
    def __init__(self, config=None):
        """
        Initialize the renderer.
        
        Args:
            config: RenderingConfig object
        """
        if config is None:
            from ..config import get_config
            config = get_config().rendering
        
        self.background_color = tuple(config.background_color)
        self.background_opacity = config.background_opacity
        self.font_family = config.font_family
        self.font_color = tuple(config.font_color)
        self.text_alignment = config.text_alignment
        self.padding = config.padding
        self.outline_enabled = config.outline_enabled
        self.outline_color = tuple(config.outline_color)
        self.outline_width = config.outline_width
        
        # Font cache
        self._font_cache = {}
        self._default_font_path = None
    
    def _get_font(self, size: int, font_family: Optional[str] = None) -> ImageFont.FreeTypeFont:
        """
        Get a PIL font object.
        
        Args:
            size: Font size in pixels
            font_family: Optional font family name
            
        Returns:
            PIL ImageFont object
        """
        cache_key = f"{font_family or self.font_family}_{size}"
        
        if cache_key in self._font_cache:
            return self._font_cache[cache_key]
        
        font = None
        
        # Try to load specified font
        font_name = font_family or self.font_family
        
        try:
            # Try direct font name
            font = ImageFont.truetype(font_name, size)
        except OSError:
            pass
        
        # Try default fonts
        if font is None:
            for default_font in self.DEFAULT_FONTS + self.MANGA_FONTS:
                try:
                    font = ImageFont.truetype(default_font, size)
                    logger.debug(f"Using font: {default_font}")
                    break
                except OSError:
                    continue
        
        # Fallback to PIL default
        if font is None:
            try:
                font = ImageFont.load_default()
                logger.warning("Using PIL default font (limited quality)")
            except Exception:
                # Last resort - create a basic font
                font = ImageFont.load_default()
        
        self._font_cache[cache_key] = font
        return font
    
    def render(self, image: np.ndarray, text_boxes: List[TextBox]) -> np.ndarray:
        """
        Render all text boxes onto the image.
        
        Args:
            image: Source image (BGR format from OpenCV)
            text_boxes: List of TextBox objects to render
            
        Returns:
            Image with rendered text overlays
        """
        if not text_boxes:
            logger.warning("No text boxes to render")
            return image
        
        # Convert to PIL for text rendering
        if len(image.shape) == 2:
            # Grayscale
            pil_image = Image.fromarray(image).convert('RGB')
        else:
            # BGR to RGB
            pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        
        # Create a drawing context
        draw = ImageDraw.Draw(pil_image)
        
        # Create overlay layer for transparency
        overlay = Image.new('RGBA', pil_image.size, (0, 0, 0, 0))
        overlay_draw = ImageDraw.Draw(overlay)
        
        # Render each text box
        for text_box in text_boxes:
            self._render_text_box(overlay_draw, text_box)
        
        # Composite overlay onto image
        pil_image = pil_image.convert('RGBA')
        pil_image = Image.alpha_composite(pil_image, overlay)
        pil_image = pil_image.convert('RGB')
        
        # Convert back to OpenCV format
        result = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
        
        logger.info(f"Rendered {len(text_boxes)} text overlays")
        return result
    
    def _render_text_box(self, draw: ImageDraw.ImageDraw, text_box: TextBox):
        """
        Render a single text box.
        
        Args:
            draw: PIL ImageDraw object
            text_box: TextBox to render
        """
        x, y, w, h = text_box.x, text_box.y, text_box.width, text_box.height
        
        # Draw background
        bg_color = (*text_box.background_color, int(text_box.background_opacity * 255))
        draw.rectangle(
            [x, y, x + w, y + h],
            fill=bg_color
        )
        
        # Get font
        font = self._get_font(text_box.font_size, text_box.font_family)
        
        # Get text lines
        lines = text_box.wrapped_lines if text_box.wrapped_lines else [text_box.translated_text]
        
        if not lines or not any(lines):
            return
        
        # Calculate text position
        line_height = text_box.font_size * 1.3
        total_text_height = len(lines) * line_height
        
        # Vertical centering
        start_y = y + (h - total_text_height) / 2
        
        # Render each line
        for i, line in enumerate(lines):
            if not line:
                continue
            
            # Get text width for horizontal alignment
            try:
                text_bbox = draw.textbbox((0, 0), line, font=font)
                text_width = text_bbox[2] - text_bbox[0]
            except AttributeError:
                # Older PIL version
                text_width = draw.textlength(line, font=font) if hasattr(draw, 'textlength') else len(line) * text_box.font_size * 0.6
            
            # Horizontal alignment
            if text_box.text_alignment == "center":
                text_x = x + (w - text_width) / 2
            elif text_box.text_alignment == "right":
                text_x = x + w - text_width - text_box.padding
            else:  # left
                text_x = x + text_box.padding
            
            text_y = start_y + i * line_height
            
            # Draw outline if enabled
            if text_box.outline_enabled:
                outline_color = (*text_box.outline_color, 255)
                for dx in range(-text_box.outline_width, text_box.outline_width + 1):
                    for dy in range(-text_box.outline_width, text_box.outline_width + 1):
                        if dx != 0 or dy != 0:
                            draw.text(
                                (text_x + dx, text_y + dy),
                                line,
                                font=font,
                                fill=outline_color
                            )
            
            # Draw main text
            text_color = (*text_box.text_color, 255)
            draw.text(
                (text_x, text_y),
                line,
                font=font,
                fill=text_color
            )
    
    def render_with_original(self, image: np.ndarray, 
                             text_boxes: List[TextBox],
                             show_original: bool = True) -> np.ndarray:
        """
        Render text boxes with option to show original text.
        
        Args:
            image: Source image
            text_boxes: Text boxes to render
            show_original: If True, show original Japanese below translation
            
        Returns:
            Rendered image
        """
        # First render translations
        result = self.render(image, text_boxes)
        
        if not show_original:
            return result
        
        # Add original text as smaller subtitle
        pil_image = Image.fromarray(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil_image)
        
        for text_box in text_boxes:
            if not text_box.original_text:
                continue
            
            # Draw original text at bottom of box (smaller, gray)
            small_font = self._get_font(max(10, text_box.font_size - 4))
            
            x = text_box.x + text_box.padding
            y = text_box.y + text_box.height - text_box.font_size
            
            # Truncate if too long
            original = text_box.original_text[:30] + "..." if len(text_box.original_text) > 30 else text_box.original_text
            
            draw.text(
                (x, y),
                f"({original})",
                font=small_font,
                fill=(128, 128, 128)  # Gray
            )
        
        return cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
    
    def create_side_by_side(self, original: np.ndarray,
                            translated: np.ndarray) -> np.ndarray:
        """
        Create a side-by-side comparison image.
        
        Args:
            original: Original image
            translated: Translated image
            
        Returns:
            Combined image with original on left, translated on right
        """
        # Ensure same height
        h1, w1 = original.shape[:2]
        h2, w2 = translated.shape[:2]
        
        max_h = max(h1, h2)
        
        # Resize to same height if needed
        if h1 != max_h:
            scale = max_h / h1
            original = cv2.resize(original, (int(w1 * scale), max_h))
        
        if h2 != max_h:
            scale = max_h / h2
            translated = cv2.resize(translated, (int(w2 * scale), max_h))
        
        # Add labels
        labeled_original = self._add_label(original, "Original")
        labeled_translated = self._add_label(translated, "Translated")
        
        # Concatenate horizontally
        combined = np.hstack([labeled_original, labeled_translated])
        
        return combined
    
    def _add_label(self, image: np.ndarray, label: str) -> np.ndarray:
        """Add a label to the top of an image."""
        h, w = image.shape[:2]
        
        # Create label bar
        label_height = 30
        label_bar = np.ones((label_height, w, 3), dtype=np.uint8) * 50  # Dark gray
        
        # Add text
        cv2.putText(
            label_bar,
            label,
            (10, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )
        
        # Combine
        return np.vstack([label_bar, image])
    
    def save_result(self, image: np.ndarray, output_path: Union[str, Path],
                    quality: int = 95):
        """
        Save rendered image to file.
        
        Args:
            image: Rendered image
            output_path: Output file path
            quality: JPEG quality (if saving as JPEG)
        """
        output_path = Path(output_path)
        
        # Ensure directory exists
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Save based on extension
        if output_path.suffix.lower() in ['.jpg', '.jpeg']:
            cv2.imwrite(str(output_path), image, [cv2.IMWRITE_JPEG_QUALITY, quality])
        elif output_path.suffix.lower() == '.png':
            cv2.imwrite(str(output_path), image, [cv2.IMWRITE_PNG_COMPRESSION, 6])
        else:
            cv2.imwrite(str(output_path), image)
        
        logger.info(f"Saved rendered image to: {output_path}")


class DebugRenderer:
    """
    Renderer for debugging and visualization.
    
    Helpful for understanding pipeline stages.
    """
    
    @staticmethod
    def visualize_regions(image: np.ndarray, regions: List,
                          output_path: Optional[Path] = None) -> np.ndarray:
        """
        Visualize detected text regions.
        
        Args:
            image: Source image
            regions: List of TextRegion objects
            output_path: Optional save path
            
        Returns:
            Visualization image
        """
        vis = image.copy()
        
        for i, region in enumerate(regions):
            # Different colors for different orientations
            color = (0, 255, 0) if getattr(region, 'orientation', 'horizontal') == "horizontal" else (255, 0, 0)
            
            # Draw bounding box
            x, y, w, h = region.x, region.y, region.width, region.height
            cv2.rectangle(vis, (x, y), (x + w, y + h), color, 2)
            
            # Draw order number
            cv2.putText(
                vis,
                str(i + 1),
                (x + 5, y + 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2
            )
        
        if output_path:
            cv2.imwrite(str(output_path), vis)
        
        return vis
    
    @staticmethod
    def visualize_pipeline(stages: dict, output_dir: Path):
        """
        Visualize all pipeline stages.
        
        Args:
            stages: Dictionary of stage_name -> image
            output_dir: Directory to save visualizations
        """
        output_dir.mkdir(parents=True, exist_ok=True)
        
        for stage_name, image in stages.items():
            if image is not None:
                output_path = output_dir / f"{stage_name}.png"
                cv2.imwrite(str(output_path), image)
                logger.info(f"Saved {stage_name} visualization to {output_path}")


def render_translation(image: np.ndarray, text_boxes: List[TextBox]) -> np.ndarray:
    """Quick function to render translated text on image."""
    renderer = OverlayRenderer()
    return renderer.render(image, text_boxes)
