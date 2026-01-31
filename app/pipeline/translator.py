"""
Translation Engine Module
==========================

This module handles Japanese to English translation.

Translation engines ranked by accuracy for Japanese:

1. DeepL (BEST for Japanese → English)
   - Understands context
   - Handles idioms well
   - Manga dialogue sounds natural
   - Limited free usage

2. Google Translate
   - Fast and free
   - Decent grammar
   - Sometimes too literal

3. LibreTranslate
   - Fully free and open source
   - Lowest quality for Japanese

Advanced: Use LLMs for context-aware translation (future)

Author: Manga Translator
"""

import hashlib
import json
import time
from pathlib import Path
from typing import List, Optional, Dict, Any, Union
from dataclasses import dataclass
import logging

from .normalizer import NormalizedText

logger = logging.getLogger(__name__)


@dataclass
class TranslationResult:
    """Represents a translation result."""
    
    # Source text (Japanese)
    source_text: str
    
    # Translated text (English)
    translated_text: str
    
    # Source language
    source_lang: str = "ja"
    
    # Target language
    target_lang: str = "en"
    
    # Engine used
    engine: str = "google"
    
    # Confidence/quality indicator (0.0 to 1.0)
    confidence: float = 1.0
    
    # Was this from cache?
    from_cache: bool = False
    
    # Source normalized text reference
    source_normalized: Optional[NormalizedText] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "source_text": self.source_text,
            "translated_text": self.translated_text,
            "source_lang": self.source_lang,
            "target_lang": self.target_lang,
            "engine": self.engine,
            "confidence": self.confidence,
            "from_cache": self.from_cache
        }


class TranslationCache:
    """
    Cache for translations to avoid repeated API calls.
    
    This significantly speeds up processing and saves API costs.
    """
    
    def __init__(self, cache_dir: Optional[Path] = None):
        """Initialize the cache."""
        if cache_dir is None:
            from ..config import get_config
            cache_dir = get_config().get_cache_path()
        
        self.cache_dir = cache_dir
        self.cache_file = cache_dir / "translations.json"
        self._cache: Dict[str, Dict] = {}
        self._load_cache()
    
    def _load_cache(self):
        """Load cache from disk."""
        if self.cache_file.exists():
            try:
                with open(self.cache_file, 'r', encoding='utf-8') as f:
                    self._cache = json.load(f)
                logger.info(f"Loaded {len(self._cache)} cached translations")
            except Exception as e:
                logger.warning(f"Failed to load cache: {e}")
                self._cache = {}
    
    def _save_cache(self):
        """Save cache to disk."""
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            with open(self.cache_file, 'w', encoding='utf-8') as f:
                json.dump(self._cache, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.warning(f"Failed to save cache: {e}")
    
    def _make_key(self, text: str, source_lang: str, target_lang: str, engine: str) -> str:
        """Create a cache key."""
        key_str = f"{text}:{source_lang}:{target_lang}:{engine}"
        return hashlib.md5(key_str.encode()).hexdigest()
    
    def get(self, text: str, source_lang: str = "ja", 
            target_lang: str = "en", engine: str = "google") -> Optional[str]:
        """Get cached translation."""
        key = self._make_key(text, source_lang, target_lang, engine)
        entry = self._cache.get(key)
        
        if entry:
            logger.debug(f"Cache hit for: {text[:30]}...")
            return entry.get("translation")
        
        return None
    
    def set(self, text: str, translation: str, source_lang: str = "ja",
            target_lang: str = "en", engine: str = "google"):
        """Cache a translation."""
        key = self._make_key(text, source_lang, target_lang, engine)
        self._cache[key] = {
            "text": text,
            "translation": translation,
            "source_lang": source_lang,
            "target_lang": target_lang,
            "engine": engine,
            "timestamp": time.time()
        }
        self._save_cache()
        logger.debug(f"Cached translation for: {text[:30]}...")
    
    def clear(self):
        """Clear the cache."""
        self._cache = {}
        if self.cache_file.exists():
            self.cache_file.unlink()
        logger.info("Translation cache cleared")


class TranslationEngine:
    """
    Translation engine for Japanese to English.
    
    Supports multiple backends:
    - DeepL: Best quality for Japanese
    - Google: Fast and free
    - LibreTranslate: Fully open source
    """
    
    def __init__(self, config=None):
        """
        Initialize the translation engine.
        
        Args:
            config: TranslationConfig object
        """
        if config is None:
            from ..config import get_config
            config = get_config().translation
        
        self.engine = config.engine
        self.source_lang = config.source_language
        self.target_lang = config.target_language
        self.deepl_api_key = config.deepl_api_key
        self.cache_enabled = config.cache_enabled
        
        # Initialize cache
        self._cache = TranslationCache() if self.cache_enabled else None
        
        # Lazy-loaded translators
        self._translator = None
    
    def _init_translator(self):
        """Initialize the translation library."""
        if self._translator is not None:
            return
        
        try:
            from deep_translator import GoogleTranslator, DeeplTranslator
            
            if self.engine == "deepl" and self.deepl_api_key:
                self._translator = DeeplTranslator(
                    api_key=self.deepl_api_key,
                    source=self.source_lang,
                    target=self.target_lang
                )
                logger.info("Initialized DeepL translator")
            else:
                # Default to Google
                self._translator = GoogleTranslator(
                    source=self.source_lang,
                    target=self.target_lang
                )
                logger.info("Initialized Google translator")
                
        except ImportError:
            logger.error("deep-translator not installed. Install with: pip install deep-translator")
            raise
    
    def translate(self, text: str) -> TranslationResult:
        """
        Translate a single text string.
        
        Args:
            text: Japanese text to translate
            
        Returns:
            TranslationResult object
        """
        if not text or not text.strip():
            return TranslationResult(
                source_text=text,
                translated_text="",
                engine=self.engine
            )
        
        text = text.strip()
        
        # Check cache first
        if self._cache:
            cached = self._cache.get(text, self.source_lang, self.target_lang, self.engine)
            if cached:
                return TranslationResult(
                    source_text=text,
                    translated_text=cached,
                    engine=self.engine,
                    from_cache=True
                )
        
        # Initialize translator if needed
        self._init_translator()
        
        try:
            # Perform translation
            translated = self._translator.translate(text)
            
            # Cache the result
            if self._cache and translated:
                self._cache.set(text, translated, self.source_lang, 
                               self.target_lang, self.engine)
            
            logger.info(f"Translated: '{text[:30]}...' -> '{translated[:30]}...'")
            
            return TranslationResult(
                source_text=text,
                translated_text=translated or "",
                engine=self.engine
            )
            
        except Exception as e:
            logger.error(f"Translation failed: {e}")
            # Return original text on error
            return TranslationResult(
                source_text=text,
                translated_text=text,  # Fallback to original
                engine=self.engine,
                confidence=0.0
            )
    
    def translate_batch(self, texts: List[str]) -> List[TranslationResult]:
        """
        Translate multiple texts.
        
        Args:
            texts: List of Japanese texts
            
        Returns:
            List of TranslationResult objects
        """
        results = []
        
        for text in texts:
            result = self.translate(text)
            results.append(result)
        
        return results
    
    def translate_normalized(self, normalized_texts: List[NormalizedText]) -> List[TranslationResult]:
        """
        Translate normalized text objects.
        
        Args:
            normalized_texts: List of NormalizedText from normalizer
            
        Returns:
            List of TranslationResult with source references
        """
        results = []
        
        for norm_text in normalized_texts:
            if not norm_text.normalized:
                result = TranslationResult(
                    source_text=norm_text.original,
                    translated_text="",
                    engine=self.engine,
                    source_normalized=norm_text
                )
            else:
                result = self.translate(norm_text.normalized)
                result.source_normalized = norm_text
            
            results.append(result)
        
        return results
    
    def set_engine(self, engine: str, api_key: Optional[str] = None):
        """
        Switch translation engine at runtime.
        
        Args:
            engine: "google", "deepl", or "libretranslate"
            api_key: API key for DeepL
        """
        self.engine = engine
        if api_key:
            self.deepl_api_key = api_key
        
        # Reset translator to reinitialize
        self._translator = None
        logger.info(f"Switched to {engine} translator")


class ContextAwareTranslator:
    """
    Advanced translator that considers context for better translations.
    
    Manga dialogue often has:
    - Implied subjects (Japanese drops subjects)
    - Informal speech patterns
    - Sound effects that shouldn't be translated
    
    This class handles these cases better.
    """
    
    # Sound effects that should be kept in Japanese
    SOUND_EFFECTS = {
        'ドキドキ', 'バタバタ', 'ガタガタ', 'ザワザワ', 'ヒソヒソ',
        'ゴゴゴ', 'ドドド', 'メラメラ', 'キラキラ', 'ニコニコ',
        'ワクワク', 'ソワソワ', 'イライラ', 'ハラハラ', 'ドキッ',
        'ガーン', 'シーン', 'ザッ', 'バッ', 'ドン', 'バン',
    }
    
    # Particles that indicate informal speech
    INFORMAL_MARKERS = ['よ', 'ね', 'わ', 'さ', 'かな', 'だろう', 'じゃん']
    
    def __init__(self, base_translator: TranslationEngine):
        """Initialize with a base translator."""
        self.translator = base_translator
    
    def translate_dialogue(self, texts: List[NormalizedText]) -> List[TranslationResult]:
        """
        Translate manga dialogue with context awareness.
        
        Args:
            texts: List of normalized texts in reading order
            
        Returns:
            List of translation results
        """
        results = []
        
        # Process in order to maintain context
        previous_context = []
        
        for norm_text in texts:
            text = norm_text.normalized
            
            # Check if it's a sound effect
            if self._is_sound_effect(text):
                result = TranslationResult(
                    source_text=text,
                    translated_text=f"*{text}*",  # Keep with emphasis
                    engine="context",
                    source_normalized=norm_text
                )
            else:
                # Add context hint for better translation
                enhanced_text = self._add_context(text, previous_context)
                result = self.translator.translate(enhanced_text)
                result.source_normalized = norm_text
                
                # Clean up context markers from result
                result.translated_text = self._clean_translation(result.translated_text)
            
            results.append(result)
            
            # Update context
            previous_context.append(text)
            if len(previous_context) > 3:
                previous_context.pop(0)
        
        return results
    
    def _is_sound_effect(self, text: str) -> bool:
        """Check if text is a sound effect."""
        # Check against known sound effects
        if text in self.SOUND_EFFECTS:
            return True
        
        # Check if it's all katakana (common for sound effects)
        if all(0x30A0 <= ord(c) <= 0x30FF or c in 'ー・' for c in text):
            if len(text) <= 6:  # Short katakana is likely a sound effect
                return True
        
        # Check for repetitive patterns (like ドドド)
        if len(text) >= 3 and len(set(text)) <= 2:
            return True
        
        return False
    
    def _add_context(self, text: str, previous: List[str]) -> str:
        """Add context hints for translation."""
        # For now, just return the text
        # In a more advanced version, we could prepend context
        return text
    
    def _clean_translation(self, text: str) -> str:
        """Clean up translation result."""
        # Remove any context markers we might have added
        return text.strip()
    
    def _detect_speech_style(self, text: str) -> str:
        """Detect if the speech is formal or informal."""
        # Check for informal markers
        for marker in self.INFORMAL_MARKERS:
            if marker in text:
                return "informal"
        
        # Check for formal endings
        if text.endswith('ます') or text.endswith('です'):
            return "formal"
        
        return "neutral"


def translate_text(text: str, engine: str = "google") -> str:
    """Quick function to translate Japanese text."""
    translator = TranslationEngine()
    translator.engine = engine
    result = translator.translate(text)
    return result.translated_text
