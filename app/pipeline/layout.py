"""
Layout Reconstruction Module
=============================

Translation is useless if layout breaks.

This module handles:
- Reading order detection (RTL for Japanese manga)
- Bubble size constraints
- Dynamic font sizing
- Text overflow handling
- Text reflow

Key challenges:
- Japanese text is often vertical → English is horizontal
- Japanese is short → English is longer
- Must resize/reflow text to fit

This is what separates a toy from a real product.

Author: Manga Translator
"""

import numpy as np
from typing import List, Tuple, Optional, Dict, Any
from dataclasses import dataclass, field
import logging

from .text_detector import TextRegion
from .translator import TranslationResult

logger = logging.getLogger(__name__)


@dataclass
class TextBox:
    """
    Represents a text box for rendering.
    
    Contains all information needed to render translated
    text in the correct position with proper formatting.
    """
    
    # Position and size
    x: int
    y: int
    width: int
    height: int
    
    # Text content
    original_text: str
    translated_text: str
    
    # Formatting
    font_size: int = 16
    font_family: str = "Arial"
    text_alignment: str = "center"
    
    # Color (RGB)
    text_color: Tuple[int, int, int] = (0, 0, 0)
    background_color: Tuple[int, int, int] = (255, 255, 255)
    background_opacity: float = 0.95
    
    # Text outline for readability
    outline_enabled: bool = True
    outline_color: Tuple[int, int, int] = (255, 255, 255)
    outline_width: int = 2
    
    # Layout info
    reading_order: int = 0
    is_vertical_source: bool = False
    
    # Lines of text after wrapping
    wrapped_lines: List[str] = field(default_factory=list)
    
    # Padding inside the box
    padding: int = 5
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "x": self.x,
            "y": self.y,
            "width": self.width,
            "height": self.height,
            "original_text": self.original_text,
            "translated_text": self.translated_text,
            "font_size": self.font_size,
            "text_alignment": self.text_alignment,
            "reading_order": self.reading_order,
            "wrapped_lines": self.wrapped_lines
        }


class LayoutManager:
    """
    Manages text layout for translated manga.
    
    Handles reading order detection, text fitting, and
    creates TextBox objects for rendering.
    """
    
    def __init__(self, config=None):
        """
        Initialize the layout manager.
        
        Args:
            config: LayoutConfig object
        """
        if config is None:
            from ..config import get_config
            config = get_config().layout
        
        self.reading_order = config.reading_order
        self.auto_font_size = config.auto_font_size
        self.min_font_size = config.min_font_size
        self.max_font_size = config.max_font_size
        self.overflow_mode = config.overflow_mode
        
        # Get rendering config for styling
        from ..config import get_config
        render_config = get_config().rendering
        
        self.default_font_family = render_config.font_family
        self.default_text_color = tuple(render_config.font_color)
        self.default_bg_color = tuple(render_config.background_color)
        self.default_bg_opacity = render_config.background_opacity
        self.default_padding = render_config.padding
        self.outline_enabled = render_config.outline_enabled
        self.outline_color = tuple(render_config.outline_color)
        self.outline_width = render_config.outline_width
    
    def create_layout(self, regions: List[TextRegion],
                      translations: List[TranslationResult],
                      image_shape: Tuple[int, int]) -> List[TextBox]:
        """
        Create text boxes for rendering translated text.
        
        Args:
            regions: Detected text regions
            translations: Translation results (matched to regions)
            image_shape: (height, width) of the image
            
        Returns:
            List of TextBox objects ready for rendering
        """
        if len(regions) != len(translations):
            logger.warning(f"Region/translation count mismatch: {len(regions)} vs {len(translations)}")
        
        # Sort regions by reading order
        ordered_regions = self._sort_by_reading_order(regions, image_shape)
        
        # Create text boxes
        text_boxes = []
        
        for i, (region, translation) in enumerate(zip(ordered_regions, translations)):
            # Calculate optimal font size
            font_size = self._calculate_font_size(
                translation.translated_text,
                region.width,
                region.height
            )
            
            # Wrap text to fit
            wrapped_lines = self._wrap_text(
                translation.translated_text,
                region.width - 2 * self.default_padding,
                font_size
            )
            
            # Create text box
            text_box = TextBox(
                x=region.x,
                y=region.y,
                width=region.width,
                height=region.height,
                original_text=translation.source_text,
                translated_text=translation.translated_text,
                font_size=font_size,
                font_family=self.default_font_family,
                text_color=self.default_text_color,
                background_color=self.default_bg_color,
                background_opacity=self.default_bg_opacity,
                outline_enabled=self.outline_enabled,
                outline_color=self.outline_color,
                outline_width=self.outline_width,
                reading_order=i,
                is_vertical_source=region.orientation == "vertical",
                wrapped_lines=wrapped_lines,
                padding=self.default_padding
            )
            
            text_boxes.append(text_box)
        
        logger.info(f"Created {len(text_boxes)} text boxes for rendering")
        return text_boxes
    
    def _sort_by_reading_order(self, regions: List[TextRegion],
                                image_shape: Tuple[int, int]) -> List[TextRegion]:
        """
        Sort text regions by manga reading order.
        
        Japanese manga: Right-to-left, top-to-bottom
        Western comics: Left-to-right, top-to-bottom
        
        Args:
            regions: Text regions to sort
            image_shape: Image (height, width)
            
        Returns:
            Sorted list of regions
        """
        if not regions:
            return regions
        
        height, width = image_shape
        
        # Group regions by vertical panels (rows)
        # Regions in the same row are sorted horizontally
        row_threshold = height * 0.15  # 15% of height for row grouping
        
        # Assign rows
        sorted_by_y = sorted(regions, key=lambda r: r.y)
        rows = []
        current_row = [sorted_by_y[0]]
        current_y = sorted_by_y[0].y
        
        for region in sorted_by_y[1:]:
            if region.y - current_y < row_threshold:
                # Same row
                current_row.append(region)
            else:
                # New row
                rows.append(current_row)
                current_row = [region]
                current_y = region.y
        
        if current_row:
            rows.append(current_row)
        
        # Sort within each row
        ordered = []
        for row in rows:
            if self.reading_order == "rtl":
                # Right-to-left for Japanese manga
                row_sorted = sorted(row, key=lambda r: -r.x)
            else:
                # Left-to-right for Western
                row_sorted = sorted(row, key=lambda r: r.x)
            ordered.extend(row_sorted)
        
        # Update order indices
        for i, region in enumerate(ordered):
            region.order_index = i
        
        return ordered
    
    def _calculate_font_size(self, text: str, box_width: int, 
                             box_height: int) -> int:
        """
        Calculate optimal font size to fit text in box.
        
        Uses binary search to find the largest font that fits.
        
        Args:
            text: Text to fit
            box_width: Available width
            box_height: Available height
            
        Returns:
            Optimal font size in pixels
        """
        if not self.auto_font_size:
            return (self.min_font_size + self.max_font_size) // 2
        
        if not text:
            return self.min_font_size
        
        # Available space after padding
        available_width = box_width - 2 * self.default_padding
        available_height = box_height - 2 * self.default_padding
        
        # Estimate characters per line at different font sizes
        # Average character width is approximately 0.6 * font_size
        CHAR_WIDTH_RATIO = 0.6
        LINE_HEIGHT_RATIO = 1.3
        
        best_size = self.min_font_size
        
        for font_size in range(self.max_font_size, self.min_font_size - 1, -1):
            char_width = font_size * CHAR_WIDTH_RATIO
            line_height = font_size * LINE_HEIGHT_RATIO
            
            # Characters per line
            chars_per_line = max(1, int(available_width / char_width))
            
            # Number of lines needed
            lines_needed = (len(text) + chars_per_line - 1) // chars_per_line
            
            # Total height needed
            total_height = lines_needed * line_height
            
            if total_height <= available_height:
                best_size = font_size
                break
        
        return best_size
    
    def _wrap_text(self, text: str, max_width: int, 
                   font_size: int) -> List[str]:
        """
        Wrap text to fit within a given width.
        
        Args:
            text: Text to wrap
            max_width: Maximum line width in pixels
            font_size: Font size in pixels
            
        Returns:
            List of text lines
        """
        if not text:
            return []
        
        # Estimate character width
        char_width = font_size * 0.6
        chars_per_line = max(1, int(max_width / char_width))
        
        # Split by words for English
        words = text.split()
        
        if not words:
            return [text]
        
        lines = []
        current_line = []
        current_length = 0
        
        for word in words:
            word_length = len(word)
            
            # Check if word fits on current line
            if current_length + word_length + 1 <= chars_per_line:
                current_line.append(word)
                current_length += word_length + 1
            else:
                # Start new line
                if current_line:
                    lines.append(" ".join(current_line))
                
                # Handle very long words
                if word_length > chars_per_line:
                    # Split the word
                    while word:
                        lines.append(word[:chars_per_line])
                        word = word[chars_per_line:]
                    current_line = []
                    current_length = 0
                else:
                    current_line = [word]
                    current_length = word_length + 1
        
        # Add remaining line
        if current_line:
            lines.append(" ".join(current_line))
        
        return lines
    
    def handle_overflow(self, text_box: TextBox) -> TextBox:
        """
        Handle text that doesn't fit in the box.
        
        Modes:
        - shrink: Reduce font size (already handled in calculate_font_size)
        - truncate: Cut text and add ellipsis
        - wrap: Split into multiple lines (already handled)
        
        Args:
            text_box: TextBox that might have overflow
            
        Returns:
            Modified TextBox
        """
        if self.overflow_mode == "truncate":
            # Calculate max characters that fit
            char_width = text_box.font_size * 0.6
            line_height = text_box.font_size * 1.3
            
            available_width = text_box.width - 2 * text_box.padding
            available_height = text_box.height - 2 * text_box.padding
            
            chars_per_line = max(1, int(available_width / char_width))
            max_lines = max(1, int(available_height / line_height))
            
            max_chars = chars_per_line * max_lines - 3  # -3 for ellipsis
            
            if len(text_box.translated_text) > max_chars:
                text_box.translated_text = text_box.translated_text[:max_chars] + "..."
                text_box.wrapped_lines = self._wrap_text(
                    text_box.translated_text,
                    available_width,
                    text_box.font_size
                )
        
        return text_box


class ReadingOrderAnalyzer:
    """
    Analyzes manga page structure to determine reading order.
    
    Manga panels follow specific patterns:
    - Japanese: RTL, top-to-bottom
    - Western: LTR, top-to-bottom
    
    This class can detect panel boundaries and order.
    """
    
    def __init__(self):
        """Initialize the analyzer."""
        pass
    
    def analyze_page(self, image: np.ndarray,
                     regions: List[TextRegion]) -> List[TextRegion]:
        """
        Analyze page and assign reading order to regions.
        
        Args:
            image: Page image
            regions: Detected text regions
            
        Returns:
            Regions with order_index assigned
        """
        # Detect if this is manga (RTL) or western (LTR)
        is_manga = self._detect_manga_style(image, regions)
        
        # Detect panels
        panels = self._detect_panels(image)
        
        # Assign regions to panels
        if panels:
            regions = self._assign_to_panels(regions, panels, rtl=is_manga)
        else:
            # No clear panels, use simple ordering
            regions = self._simple_order(regions, rtl=is_manga)
        
        return regions
    
    def _detect_manga_style(self, image: np.ndarray,
                            regions: List[TextRegion]) -> bool:
        """
        Detect if the page is manga-style (Japanese) or western-style.
        
        Indicators of manga:
        - More vertical text regions
        - Black and white artwork
        - Specific aspect ratios
        """
        if not regions:
            return True  # Default to manga
        
        # Count vertical vs horizontal regions
        vertical_count = sum(1 for r in regions if r.orientation == "vertical")
        total = len(regions)
        
        # If more than 30% vertical, likely manga
        if vertical_count / total > 0.3:
            return True
        
        # Default to manga for this project
        return True
    
    def _detect_panels(self, image: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """
        Detect panel boundaries in the image.
        
        Uses edge detection and contour analysis.
        
        Returns:
            List of panel bounding boxes (x, y, w, h)
        """
        # This is a simplified implementation
        # A full implementation would use more sophisticated panel detection
        
        import cv2
        
        # Convert to grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # Detect edges
        edges = cv2.Canny(gray, 50, 150)
        
        # Dilate to connect panel borders
        kernel = np.ones((5, 5), np.uint8)
        dilated = cv2.dilate(edges, kernel, iterations=2)
        
        # Find contours
        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        panels = []
        image_area = image.shape[0] * image.shape[1]
        
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            area = w * h
            
            # Filter by size (panels should be significant portion of page)
            if area > image_area * 0.05 and area < image_area * 0.9:
                panels.append((x, y, w, h))
        
        return panels
    
    def _assign_to_panels(self, regions: List[TextRegion],
                          panels: List[Tuple[int, int, int, int]],
                          rtl: bool = True) -> List[TextRegion]:
        """
        Assign text regions to panels and order them.
        """
        # Sort panels by reading order
        if rtl:
            # Right-to-left, top-to-bottom
            panels = sorted(panels, key=lambda p: (p[1], -p[0]))
        else:
            # Left-to-right, top-to-bottom
            panels = sorted(panels, key=lambda p: (p[1], p[0]))
        
        # Assign regions to panels
        panel_regions: Dict[int, List[TextRegion]] = {i: [] for i in range(len(panels))}
        unassigned = []
        
        for region in regions:
            assigned = False
            for i, (px, py, pw, ph) in enumerate(panels):
                # Check if region center is inside panel
                cx, cy = region.center
                if px <= cx <= px + pw and py <= cy <= py + ph:
                    panel_regions[i].append(region)
                    assigned = True
                    break
            
            if not assigned:
                unassigned.append(region)
        
        # Order regions within each panel
        ordered = []
        order_idx = 0
        
        for i in range(len(panels)):
            panel_regs = panel_regions[i]
            
            # Sort within panel
            if rtl:
                panel_regs = sorted(panel_regs, key=lambda r: (-r.x, r.y))
            else:
                panel_regs = sorted(panel_regs, key=lambda r: (r.x, r.y))
            
            for reg in panel_regs:
                reg.order_index = order_idx
                order_idx += 1
                ordered.append(reg)
        
        # Add unassigned regions at the end
        for reg in unassigned:
            reg.order_index = order_idx
            order_idx += 1
            ordered.append(reg)
        
        return ordered
    
    def _simple_order(self, regions: List[TextRegion],
                      rtl: bool = True) -> List[TextRegion]:
        """
        Simple ordering without panel detection.
        """
        if rtl:
            # Right-to-left, top-to-bottom
            ordered = sorted(regions, key=lambda r: (r.y // 50, -r.x))
        else:
            ordered = sorted(regions, key=lambda r: (r.y // 50, r.x))
        
        for i, reg in enumerate(ordered):
            reg.order_index = i
        
        return ordered
