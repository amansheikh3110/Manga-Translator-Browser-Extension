"""
Helper Functions
=================

Utility functions used across the manga translator application.
"""

import os
import uuid
import time
from pathlib import Path
from typing import Optional, List
import logging

logger = logging.getLogger(__name__)


def generate_task_id(length: int = 8) -> str:
    """
    Generate a unique task ID.
    
    Args:
        length: Length of the ID string
        
    Returns:
        Unique task ID string
    """
    return str(uuid.uuid4())[:length]


def get_file_extension(filename: str) -> str:
    """
    Get file extension from filename.
    
    Args:
        filename: Original filename
        
    Returns:
        File extension (e.g., '.png')
    """
    ext = Path(filename).suffix
    return ext if ext else '.png'


def ensure_directory(path: Path) -> Path:
    """
    Ensure a directory exists, create if it doesn't.
    
    Args:
        path: Directory path
        
    Returns:
        The path that was ensured
    """
    path.mkdir(parents=True, exist_ok=True)
    return path


def cleanup_old_files(directory: Path, max_age_hours: int = 24,
                      extensions: Optional[List[str]] = None) -> int:
    """
    Clean up old files from a directory.
    
    Args:
        directory: Directory to clean
        max_age_hours: Maximum file age in hours
        extensions: Optional list of extensions to clean (e.g., ['.png', '.jpg'])
        
    Returns:
        Number of files deleted
    """
    if not directory.exists():
        return 0
    
    max_age_seconds = max_age_hours * 3600
    current_time = time.time()
    deleted_count = 0
    
    for file_path in directory.iterdir():
        if not file_path.is_file():
            continue
        
        # Check extension
        if extensions and file_path.suffix.lower() not in extensions:
            continue
        
        # Check age
        file_age = current_time - file_path.stat().st_mtime
        
        if file_age > max_age_seconds:
            try:
                file_path.unlink()
                deleted_count += 1
                logger.debug(f"Deleted old file: {file_path}")
            except Exception as e:
                logger.warning(f"Failed to delete {file_path}: {e}")
    
    if deleted_count > 0:
        logger.info(f"Cleaned up {deleted_count} old files from {directory}")
    
    return deleted_count


def is_valid_image(file_path: Path) -> bool:
    """
    Check if a file is a valid image.
    
    Args:
        file_path: Path to the file
        
    Returns:
        True if valid image, False otherwise
    """
    valid_extensions = {'.png', '.jpg', '.jpeg', '.webp', '.gif', '.bmp'}
    return file_path.suffix.lower() in valid_extensions


def get_image_dimensions(file_path: Path) -> tuple:
    """
    Get image dimensions without loading the full image.
    
    Args:
        file_path: Path to the image file
        
    Returns:
        Tuple of (width, height) or (0, 0) on error
    """
    try:
        import cv2
        img = cv2.imread(str(file_path))
        if img is not None:
            return img.shape[1], img.shape[0]  # width, height
    except Exception as e:
        logger.warning(f"Failed to get dimensions for {file_path}: {e}")
    
    return (0, 0)


def format_processing_time(seconds: float) -> str:
    """
    Format processing time for display.
    
    Args:
        seconds: Time in seconds
        
    Returns:
        Formatted string (e.g., "1.5s" or "2m 30s")
    """
    if seconds < 60:
        return f"{seconds:.1f}s"
    
    minutes = int(seconds // 60)
    remaining_seconds = seconds % 60
    return f"{minutes}m {remaining_seconds:.0f}s"


def truncate_text(text: str, max_length: int = 50, suffix: str = "...") -> str:
    """
    Truncate text to a maximum length.
    
    Args:
        text: Text to truncate
        max_length: Maximum length
        suffix: Suffix to add when truncated
        
    Returns:
        Truncated text
    """
    if len(text) <= max_length:
        return text
    return text[:max_length - len(suffix)] + suffix
