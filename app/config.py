"""
Configuration Management Module
================================

Handles loading and validation of configuration settings from config.yaml
"""

import os
import yaml
from pathlib import Path
from typing import Any, Dict, Optional
from dataclasses import dataclass, field
import logging

# Get project root directory
PROJECT_ROOT = Path(__file__).parent.parent
CONFIG_PATH = PROJECT_ROOT / "config.yaml"


@dataclass
class ServerConfig:
    host: str = "127.0.0.1"
    port: int = 8000
    debug: bool = True


@dataclass
class OCRConfig:
    engine: str = "easyocr"
    languages: list = field(default_factory=lambda: ["ja", "en"])
    gpu: bool = True
    confidence_threshold: float = 0.3


@dataclass
class CRAFTConfig:
    text_threshold: float = 0.7
    link_threshold: float = 0.4
    low_text: float = 0.4
    canvas_size: int = 1280
    mag_ratio: float = 1.5


@dataclass
class TextDetectionConfig:
    engine: str = "craft"
    craft: CRAFTConfig = field(default_factory=CRAFTConfig)


@dataclass
class PreprocessingConfig:
    enabled: bool = True
    grayscale: bool = True
    contrast_enhancement: bool = True
    contrast_factor: float = 1.5
    denoise: bool = True
    denoise_strength: int = 10
    sharpen: bool = True
    upscale: bool = True
    upscale_factor: int = 2
    min_dimension: int = 800


@dataclass
class TranslationConfig:
    engine: str = "google"
    source_language: str = "ja"
    target_language: str = "en"
    deepl_api_key: str = ""
    cache_enabled: bool = True


@dataclass
class LayoutConfig:
    reading_order: str = "rtl"
    auto_font_size: bool = True
    min_font_size: int = 10
    max_font_size: int = 36
    overflow_mode: str = "shrink"


@dataclass
class RenderingConfig:
    background_color: list = field(default_factory=lambda: [255, 255, 255])
    background_opacity: float = 0.95
    font_family: str = "Arial"
    font_color: list = field(default_factory=lambda: [0, 0, 0])
    text_alignment: str = "center"
    padding: int = 5
    outline_enabled: bool = True
    outline_color: list = field(default_factory=lambda: [255, 255, 255])
    outline_width: int = 2


@dataclass
class PathsConfig:
    uploads: str = "uploads"
    outputs: str = "outputs"
    fonts: str = "fonts"
    cache: str = "cache"


@dataclass
class LoggingConfig:
    level: str = "INFO"
    file: str = "translator.log"


class Config:
    """Main configuration class that loads and manages all settings."""
    
    _instance: Optional['Config'] = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance
    
    def __init__(self):
        if self._initialized:
            return
        
        self._initialized = True
        self._raw_config: Dict[str, Any] = {}
        self.load_config()
    
    def load_config(self, config_path: Optional[Path] = None) -> None:
        """Load configuration from YAML file."""
        path = config_path or CONFIG_PATH
        
        if path.exists():
            with open(path, 'r', encoding='utf-8') as f:
                self._raw_config = yaml.safe_load(f) or {}
        else:
            logging.warning(f"Config file not found at {path}, using defaults")
            self._raw_config = {}
        
        # Initialize all config sections
        self._init_configs()
        
        # Create necessary directories
        self._create_directories()
    
    def _init_configs(self) -> None:
        """Initialize all configuration dataclasses."""
        self.server = self._load_section(ServerConfig, 'server')
        self.ocr = self._load_section(OCRConfig, 'ocr')
        self.preprocessing = self._load_section(PreprocessingConfig, 'preprocessing')
        self.translation = self._load_section(TranslationConfig, 'translation')
        self.layout = self._load_section(LayoutConfig, 'layout')
        self.rendering = self._load_section(RenderingConfig, 'rendering')
        self.paths = self._load_section(PathsConfig, 'paths')
        self.logging_config = self._load_section(LoggingConfig, 'logging')
        
        # Text detection with nested CRAFT config
        td_config = self._raw_config.get('text_detection', {})
        craft_config = CRAFTConfig(**td_config.get('craft', {}))
        self.text_detection = TextDetectionConfig(
            engine=td_config.get('engine', 'craft'),
            craft=craft_config
        )
    
    def _load_section(self, cls, section_name: str):
        """Load a configuration section into a dataclass."""
        section_data = self._raw_config.get(section_name, {})
        # Filter only valid fields for the dataclass
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
        filtered_data = {k: v for k, v in section_data.items() if k in valid_fields}
        return cls(**filtered_data)
    
    def _create_directories(self) -> None:
        """Create necessary directories if they don't exist."""
        dirs = [
            PROJECT_ROOT / self.paths.uploads,
            PROJECT_ROOT / self.paths.outputs,
            PROJECT_ROOT / self.paths.fonts,
            PROJECT_ROOT / self.paths.cache,
        ]
        for dir_path in dirs:
            dir_path.mkdir(parents=True, exist_ok=True)
    
    def get_upload_path(self) -> Path:
        """Get the full path to the uploads directory."""
        return PROJECT_ROOT / self.paths.uploads
    
    def get_output_path(self) -> Path:
        """Get the full path to the outputs directory."""
        return PROJECT_ROOT / self.paths.outputs
    
    def get_fonts_path(self) -> Path:
        """Get the full path to the fonts directory."""
        return PROJECT_ROOT / self.paths.fonts
    
    def get_cache_path(self) -> Path:
        """Get the full path to the cache directory."""
        return PROJECT_ROOT / self.paths.cache


def get_config() -> Config:
    """Get the singleton configuration instance."""
    return Config()
