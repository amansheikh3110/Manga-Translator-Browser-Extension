"""
Manga Translator - FastAPI Backend
====================================

Main entry point for the manga translation API.

Architecture:
    Browser/Client
        ↓
    FastAPI Backend (this file)
        ↓
    Translation Pipeline
        ↓
    Rendered Output

Author: Manga Translator
"""

import os
import sys
import uuid
import time
import logging
from pathlib import Path
from typing import Optional, List, Dict, Any
from contextlib import asynccontextmanager

import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile, HTTPException, BackgroundTasks, Request
from fastapi.responses import FileResponse, JSONResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Import configuration
from .config import get_config, PROJECT_ROOT

# Import pipeline components
from .pipeline.preprocessor import ImagePreprocessor
from .pipeline.text_detector import TextDetector, TextRegion
from .pipeline.ocr import OCREngine, OCRResult
from .pipeline.normalizer import TextNormalizer, NormalizedText
from .pipeline.translator import TranslationEngine, TranslationResult
from .pipeline.layout import LayoutManager, TextBox
from .pipeline.renderer import OverlayRenderer


# Pydantic models for API
class TranslationRequest(BaseModel):
    """Request model for translation settings."""
    translation_engine: str = "google"
    show_original: bool = False
    debug_mode: bool = False


class TranslationResponse(BaseModel):
    """Response model for translation results."""
    success: bool
    message: str
    task_id: str
    original_filename: str
    output_filename: Optional[str] = None
    output_url: Optional[str] = None
    processing_time: float
    regions_detected: int = 0
    texts_translated: int = 0
    details: Optional[Dict[str, Any]] = None


class TextRegionResponse(BaseModel):
    """Response model for detected text regions."""
    x: int
    y: int
    width: int
    height: int
    original_text: str
    translated_text: str
    confidence: float


# Pipeline manager class
class TranslationPipeline:
    """
    Manages the complete translation pipeline.
    
    Pipeline stages:
    1. Image Pre-Processing
    2. Text Region Detection
    3. Japanese OCR
    4. Text Normalization
    5. Translation
    6. Layout Reconstruction
    7. Overlay Rendering
    """
    
    def __init__(self):
        """Initialize all pipeline components."""
        self.config = get_config()
        
        # Initialize components (lazy loading will happen on first use)
        self.preprocessor = ImagePreprocessor()
        self.text_detector = TextDetector()
        self.ocr_engine = OCREngine()
        self.normalizer = TextNormalizer()
        self.translator = TranslationEngine()
        self.layout_manager = LayoutManager()
        self.renderer = OverlayRenderer()
        
        logger.info("Translation pipeline initialized")
    
    def process(self, image_path: Path, output_path: Path,
                translation_engine: str = "google",
                show_original: bool = False,
                debug_mode: bool = False) -> Dict[str, Any]:
        """
        Run the complete translation pipeline.
        
        Args:
            image_path: Path to input image
            output_path: Path for output image
            translation_engine: "google" or "deepl"
            show_original: Show original Japanese text
            debug_mode: Save intermediate results
            
        Returns:
            Dictionary with processing results
        """
        start_time = time.time()
        
        results = {
            "success": False,
            "stages": {},
            "regions": [],
            "translations": [],
        }
        
        try:
            # Stage 1: Load and preprocess image
            logger.info("Stage 1: Preprocessing image...")
            original_image = cv2.imread(str(image_path))
            if original_image is None:
                raise ValueError(f"Could not load image: {image_path}")
            
            preprocessed = self.preprocessor.process(original_image)
            results["stages"]["preprocessing"] = "complete"
            
            if debug_mode:
                debug_dir = output_path.parent / "debug"
                debug_dir.mkdir(exist_ok=True)
                cv2.imwrite(str(debug_dir / "1_preprocessed.png"), preprocessed)
            
            # Stage 2: Detect text regions
            logger.info("Stage 2: Detecting text regions...")
            regions = self.text_detector.detect(original_image)
            results["stages"]["text_detection"] = f"{len(regions)} regions"
            
            if debug_mode:
                vis = self.text_detector.visualize(original_image, regions)
                cv2.imwrite(str(debug_dir / "2_regions.png"), vis)
            
            if not regions:
                logger.warning("No text regions detected")
                # Save original as output
                cv2.imwrite(str(output_path), original_image)
                results["success"] = True
                results["message"] = "No text regions detected in image"
                results["processing_time"] = time.time() - start_time
                results["regions_count"] = 0
                results["translations_count"] = 0
                return results
            
            # Stage 3: Perform OCR (or use text from detection if available)
            logger.info("Stage 3: Performing OCR...")
            
            # Check if regions already have text from EasyOCR detection
            regions_with_text = [r for r in regions if r.text]
            
            if regions_with_text:
                # Use text from detection - much more efficient!
                logger.info(f"Using {len(regions_with_text)} texts from detection")
                from .pipeline.ocr import OCRResult
                ocr_results = []
                for region in regions_with_text:
                    ocr_result = OCRResult(
                        text=region.text,
                        confidence=region.confidence,
                        bbox=region.bbox,
                        region=region,
                        is_vertical=region.orientation == "vertical"
                    )
                    ocr_results.append(ocr_result)
                # Update regions to only those with text
                regions = regions_with_text
            else:
                # Fall back to separate OCR pass
                ocr_results = self.ocr_engine.recognize(original_image, regions)
            
            results["stages"]["ocr"] = f"{len(ocr_results)} texts extracted"
            
            # Stage 4: Normalize text
            logger.info("Stage 4: Normalizing text...")
            normalized = self.normalizer.normalize_batch(ocr_results)
            results["stages"]["normalization"] = "complete"
            
            # Stage 5: Translate
            logger.info("Stage 5: Translating...")
            self.translator.set_engine(translation_engine)
            translations = self.translator.translate_normalized(normalized)
            results["stages"]["translation"] = f"{len(translations)} translated"
            
            # Collect translation details
            for i, (region, translation) in enumerate(zip(regions, translations)):
                results["translations"].append({
                    "index": i,
                    "original": translation.source_text,
                    "translated": translation.translated_text,
                    "confidence": region.confidence,
                    "bbox": [region.x, region.y, region.width, region.height]
                })
            
            # Stage 6: Create layout
            logger.info("Stage 6: Creating layout...")
            text_boxes = self.layout_manager.create_layout(
                regions,
                translations,
                original_image.shape[:2]
            )
            results["stages"]["layout"] = f"{len(text_boxes)} text boxes"
            
            # Stage 7: Render output
            logger.info("Stage 7: Rendering output...")
            if show_original:
                output_image = self.renderer.render_with_original(original_image, text_boxes)
            else:
                output_image = self.renderer.render(original_image, text_boxes)
            
            # Save output
            self.renderer.save_result(output_image, output_path)
            results["stages"]["rendering"] = "complete"
            
            # Create side-by-side comparison if debug mode
            if debug_mode:
                comparison = self.renderer.create_side_by_side(original_image, output_image)
                cv2.imwrite(str(debug_dir / "comparison.png"), comparison)
            
            results["success"] = True
            results["regions_count"] = len(regions)
            results["translations_count"] = len(translations)
            
            logger.info(f"Pipeline completed successfully in {time.time() - start_time:.2f}s")
            
        except Exception as e:
            logger.error(f"Pipeline error: {e}", exc_info=True)
            results["error"] = str(e)
            results["message"] = f"Pipeline failed: {e}"
        
        results["processing_time"] = time.time() - start_time
        return results


# Global pipeline instance
pipeline: Optional[TranslationPipeline] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager."""
    global pipeline
    
    # Startup
    logger.info("Starting Manga Translator API...")
    config = get_config()
    
    # Create necessary directories
    config.get_upload_path().mkdir(parents=True, exist_ok=True)
    config.get_output_path().mkdir(parents=True, exist_ok=True)
    
    # Initialize pipeline
    pipeline = TranslationPipeline()
    
    logger.info("Manga Translator API ready!")
    
    yield
    
    # Shutdown
    logger.info("Shutting down Manga Translator API...")


# Create FastAPI app
app = FastAPI(
    title="Manga Translator API",
    description="Japanese to English manga image translation",
    version="1.0.0",
    lifespan=lifespan
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files and templates
config = get_config()
app.mount("/outputs", StaticFiles(directory=str(PROJECT_ROOT / "outputs")), name="outputs")

# Setup templates
templates = Jinja2Templates(directory=str(Path(__file__).parent / "templates"))


@app.get("/", response_class=HTMLResponse)
async def root(request: Request):
    """Serve the main web interface."""
    return templates.TemplateResponse("index.html", {"request": request})


@app.get("/api")
async def api_info():
    """API information endpoint."""
    return {
        "name": "Manga Translator API",
        "version": "1.0.0",
        "status": "running",
        "endpoints": {
            "translate": "/api/translate",
            "health": "/api/health",
            "config": "/api/config"
        }
    }


@app.get("/api/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "pipeline_ready": pipeline is not None
    }


@app.get("/api/config")
async def get_configuration():
    """Get current configuration."""
    config = get_config()
    return {
        "ocr_engine": config.ocr.engine,
        "translation_engine": config.translation.engine,
        "text_detection_engine": config.text_detection.engine,
        "preprocessing_enabled": config.preprocessing.enabled
    }


@app.post("/api/translate", response_model=TranslationResponse)
async def translate_image(
    file: UploadFile = File(...),
    translation_engine: str = "google",
    show_original: bool = False,
    debug_mode: bool = False
):
    """
    Translate Japanese text in an uploaded image.
    
    Args:
        file: Image file (PNG, JPG, WEBP)
        translation_engine: "google" or "deepl"
        show_original: Include original Japanese text in output
        debug_mode: Save intermediate processing results
        
    Returns:
        Translation result with output image URL
    """
    global pipeline
    
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")
    
    # Validate file type
    allowed_types = ["image/png", "image/jpeg", "image/jpg", "image/webp"]
    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type. Allowed: {allowed_types}"
        )
    
    # Generate task ID
    task_id = str(uuid.uuid4())[:8]
    
    # Save uploaded file
    config = get_config()
    upload_dir = config.get_upload_path()
    
    # Get file extension
    original_filename = file.filename or "image.png"
    ext = Path(original_filename).suffix or ".png"
    
    input_path = upload_dir / f"{task_id}_input{ext}"
    output_path = config.get_output_path() / f"{task_id}_translated{ext}"
    
    try:
        # Save uploaded file
        content = await file.read()
        with open(input_path, "wb") as f:
            f.write(content)
        
        logger.info(f"Processing image: {original_filename} (task: {task_id})")
        
        # Run pipeline
        result = pipeline.process(
            image_path=input_path,
            output_path=output_path,
            translation_engine=translation_engine,
            show_original=show_original,
            debug_mode=debug_mode
        )
        
        if result["success"]:
            output_url = f"/outputs/{task_id}_translated{ext}"
            
            return TranslationResponse(
                success=True,
                message="Translation completed successfully",
                task_id=task_id,
                original_filename=original_filename,
                output_filename=f"{task_id}_translated{ext}",
                output_url=output_url,
                processing_time=result["processing_time"],
                regions_detected=result.get("regions_count", 0),
                texts_translated=result.get("translations_count", 0),
                details={
                    "stages": result.get("stages", {}),
                    "translations": result.get("translations", [])
                }
            )
        else:
            raise HTTPException(
                status_code=500,
                detail=result.get("message", "Translation failed")
            )
            
    except Exception as e:
        logger.error(f"Translation error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/detect-text")
async def detect_text_regions(file: UploadFile = File(...)):
    """
    Detect text regions in an image without translation.
    
    Useful for debugging and previewing detection.
    """
    global pipeline
    
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")
    
    # Save file temporarily
    task_id = str(uuid.uuid4())[:8]
    config = get_config()
    
    original_filename = file.filename or "image.png"
    ext = Path(original_filename).suffix or ".png"
    input_path = config.get_upload_path() / f"{task_id}_detect{ext}"
    
    try:
        content = await file.read()
        with open(input_path, "wb") as f:
            f.write(content)
        
        # Load image and detect
        image = cv2.imread(str(input_path))
        if image is None:
            raise HTTPException(status_code=400, detail="Could not read image")
        
        regions = pipeline.text_detector.detect(image)
        
        # Visualize
        vis_path = config.get_output_path() / f"{task_id}_detection{ext}"
        vis = pipeline.text_detector.visualize(image, regions, vis_path)
        
        return {
            "success": True,
            "regions_count": len(regions),
            "regions": [
                {
                    "x": r.x,
                    "y": r.y,
                    "width": r.width,
                    "height": r.height,
                    "orientation": r.orientation,
                    "confidence": r.confidence
                }
                for r in regions
            ],
            "visualization_url": f"/outputs/{task_id}_detection{ext}"
        }
        
    except Exception as e:
        logger.error(f"Detection error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/ocr")
async def perform_ocr(file: UploadFile = File(...)):
    """
    Perform OCR on an image without translation.
    
    Returns extracted Japanese text.
    """
    global pipeline
    
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")
    
    task_id = str(uuid.uuid4())[:8]
    config = get_config()
    
    original_filename = file.filename or "image.png"
    ext = Path(original_filename).suffix or ".png"
    input_path = config.get_upload_path() / f"{task_id}_ocr{ext}"
    
    try:
        content = await file.read()
        with open(input_path, "wb") as f:
            f.write(content)
        
        image = cv2.imread(str(input_path))
        if image is None:
            raise HTTPException(status_code=400, detail="Could not read image")
        
        # Detect and OCR
        regions = pipeline.text_detector.detect(image)
        ocr_results = pipeline.ocr_engine.recognize(image, regions)
        
        return {
            "success": True,
            "texts_count": len(ocr_results),
            "texts": [
                {
                    "text": r.text,
                    "confidence": r.confidence,
                    "bbox": r.bbox,
                    "is_vertical": r.is_vertical
                }
                for r in ocr_results
            ]
        }
        
    except Exception as e:
        logger.error(f"OCR error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/translate-screen")
async def translate_screen(
    file: UploadFile = File(...),
    translation_engine: str = "google"
):
    """
    Translate text in a screenshot - returns text regions with translations.
    
    Used by the browser extension for screen-based translation.
    Returns positions so overlays can be created on the page.
    """
    global pipeline
    
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")
    
    task_id = str(uuid.uuid4())[:8]
    config = get_config()
    
    try:
        # Save uploaded screenshot
        content = await file.read()
        input_path = config.get_upload_path() / f"{task_id}_screen.png"
        
        with open(input_path, "wb") as f:
            f.write(content)
        
        logger.info(f"Processing screenshot (task: {task_id})")
        
        # Load image
        image = cv2.imread(str(input_path))
        if image is None:
            raise HTTPException(status_code=400, detail="Could not read image")
        
        img_height, img_width = image.shape[:2]
        logger.info(f"Screenshot size: {img_width}x{img_height}")
        
        # Detect text regions (EasyOCR does both detection and recognition)
        regions = pipeline.text_detector.detect(image)
        
        if not regions:
            return {
                "success": True,
                "message": "No text detected",
                "translations": [],
                "image_width": img_width,
                "image_height": img_height
            }
        
        logger.info(f"Detected {len(regions)} text regions")
        
        # Set translation engine
        pipeline.translator.set_engine(translation_engine)
        
        # Process each region
        translations = []
        for region in regions:
            if not region.text:
                continue
            
            # Normalize text
            normalized = pipeline.normalizer.normalize(region.text)
            
            # Translate
            if normalized.normalized:
                trans_result = pipeline.translator.translate(normalized.normalized)
                translated_text = trans_result.translated_text
            else:
                translated_text = region.text
            
            translations.append({
                "bbox": [region.x, region.y, region.width, region.height],
                "original": region.text,
                "translated": translated_text,
                "confidence": region.confidence
            })
        
        logger.info(f"Translated {len(translations)} text regions")
        
        return {
            "success": True,
            "message": f"Translated {len(translations)} text regions",
            "translations": translations,
            "image_width": img_width,
            "image_height": img_height,
            "task_id": task_id
        }
        
    except Exception as e:
        logger.error(f"Screen translation error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/fetch-image")
async def fetch_image(request: dict):
    """
    Fetch an image from a URL (proxy for CORS).
    Used by the browser extension when it can't access images directly.
    """
    import httpx
    
    url = request.get("url")
    if not url:
        raise HTTPException(status_code=400, detail="URL is required")
    
    try:
        async with httpx.AsyncClient(timeout=30.0, follow_redirects=True) as client:
            response = await client.get(url, headers={
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
                "Accept": "image/*,*/*",
                "Referer": url
            })
            
            if response.status_code != 200:
                raise HTTPException(status_code=response.status_code, detail="Failed to fetch image")
            
            # Return image as response
            from fastapi.responses import Response
            return Response(
                content=response.content,
                media_type=response.headers.get("content-type", "image/png")
            )
            
    except httpx.RequestError as e:
        logger.error(f"Image fetch error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


class URLTranslateRequest(BaseModel):
    """Request model for URL-based translation."""
    url: str
    translation_engine: str = "google"
    show_original: bool = False


@app.post("/api/translate-url", response_model=TranslationResponse)
async def translate_image_url(request: URLTranslateRequest):
    """
    Translate an image from a URL.
    Used by the browser extension when it can't send image data directly.
    """
    global pipeline
    import httpx
    
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")
    
    url = request.url
    if not url:
        raise HTTPException(status_code=400, detail="URL is required")
    
    task_id = str(uuid.uuid4())[:8]
    config = get_config()
    
    try:
        # Fetch the image from URL
        logger.info(f"Fetching image from URL: {url[:50]}...")
        
        async with httpx.AsyncClient(timeout=30.0, follow_redirects=True) as client:
            response = await client.get(url, headers={
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
                "Accept": "image/*,*/*",
                "Referer": url
            })
            
            if response.status_code != 200:
                raise HTTPException(status_code=400, detail=f"Failed to fetch image: {response.status_code}")
            
            content = response.content
        
        # Determine extension from content type
        content_type = response.headers.get("content-type", "image/png")
        if "jpeg" in content_type or "jpg" in content_type:
            ext = ".jpg"
        elif "gif" in content_type:
            ext = ".gif"
        elif "webp" in content_type:
            ext = ".webp"
        else:
            ext = ".png"
        
        # Save to file
        input_path = config.get_upload_path() / f"{task_id}_input{ext}"
        output_path = config.get_output_path() / f"{task_id}_translated{ext}"
        
        with open(input_path, "wb") as f:
            f.write(content)
        
        logger.info(f"Processing URL image (task: {task_id})")
        
        # Run pipeline
        result = pipeline.process(
            image_path=input_path,
            output_path=output_path,
            translation_engine=request.translation_engine,
            show_original=request.show_original,
            debug_mode=False
        )
        
        if result["success"]:
            output_url = f"/outputs/{task_id}_translated{ext}"
            
            return TranslationResponse(
                success=True,
                message="Translation completed successfully",
                task_id=task_id,
                original_filename=f"url_image{ext}",
                output_filename=f"{task_id}_translated{ext}",
                output_url=output_url,
                processing_time=result["processing_time"],
                regions_detected=result.get("regions_count", 0),
                texts_translated=result.get("translations_count", 0),
                details={
                    "stages": result.get("stages", {}),
                    "translations": result.get("translations", [])
                }
            )
        else:
            raise HTTPException(
                status_code=500,
                detail=result.get("message", "Translation failed")
            )
            
    except httpx.RequestError as e:
        logger.error(f"URL fetch error: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to fetch image: {e}")
    except Exception as e:
        logger.error(f"URL translation error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


# Run with uvicorn
if __name__ == "__main__":
    import uvicorn
    
    config = get_config()
    uvicorn.run(
        "app.main:app",
        host=config.server.host,
        port=config.server.port,
        reload=config.server.debug
    )
