# Manga Translator - Japanese to English Image Translation

A comprehensive system for translating Japanese text in manga images to English using AI-powered OCR and translation.

## Features

- **Real-time Translation**: Upload manga images and get instant English translations
- **Advanced OCR**: Uses EasyOCR for accurate Japanese text recognition, including vertical text
- **Smart Text Detection**: CRAFT-based text detection for precise bubble identification
- **Multiple Translation Engines**: Support for Google Translate and DeepL
- **Layout Preservation**: Maintains manga reading order (right-to-left)
- **Beautiful Overlays**: Renders translated text with proper styling
- **Web Interface**: Modern, responsive UI for easy use
- **REST API**: Full API for integration with other applications

## Pipeline Architecture

```
Image Input
    ↓
Image Pre-Processing (contrast, denoise, sharpen)
    ↓
Text Region Detection (CRAFT)
    ↓
Japanese OCR (EasyOCR)
    ↓
Text Normalization (Japanese-specific cleaning)
    ↓
Translation (Google/DeepL)
    ↓
Layout Reconstruction (reading order, font sizing)
    ↓
Overlay Rendering (text overlay on image)
```

## Installation

### Prerequisites

- Python 3.8+
- pip (Python package manager)
- GPU recommended (for faster OCR)

### Steps

1. **Clone or download the project**
   ```bash
   cd Translator
   ```

2. **Create a virtual environment** (recommended)
   ```bash
   python -m venv venv
   
   # Windows
   venv\Scripts\activate
   
   # Linux/Mac
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the server**
   ```bash
   python run.py
   ```

5. **Open in browser**
   Navigate to `http://127.0.0.1:8000`

## Usage

### Web Interface

1. Open the web interface at `http://127.0.0.1:8000`
2. Drag and drop a manga image (or click to browse)
3. Select translation engine (Google or DeepL)
4. Click "Translate Image"
5. View the translated result with side-by-side comparison

### API Endpoints

#### Translate Image
```bash
POST /api/translate
Content-Type: multipart/form-data

Parameters:
- file: Image file (PNG, JPG, WEBP)
- translation_engine: "google" or "deepl"
- show_original: true/false
- debug_mode: true/false
```

#### Detect Text Regions
```bash
POST /api/detect-text
Content-Type: multipart/form-data

Parameters:
- file: Image file
```

#### Perform OCR Only
```bash
POST /api/ocr
Content-Type: multipart/form-data

Parameters:
- file: Image file
```

#### Health Check
```bash
GET /api/health
```

## Configuration

Edit `config.yaml` to customize:

```yaml
# OCR Settings
ocr:
  engine: "easyocr"  # or "tesseract"
  languages: ["ja", "en"]
  gpu: true

# Translation Settings
translation:
  engine: "google"  # or "deepl"
  deepl_api_key: ""  # Your DeepL API key

# Preprocessing Settings
preprocessing:
  enabled: true
  contrast_enhancement: true
  denoise: true
  sharpen: true

# Layout Settings
layout:
  reading_order: "rtl"  # Right-to-left for manga
  auto_font_size: true
```

## Project Structure

```
Translator/
├── app/
│   ├── __init__.py
│   ├── main.py              # FastAPI application
│   ├── config.py            # Configuration management
│   ├── pipeline/            # Translation pipeline modules
│   │   ├── preprocessor.py  # Image preprocessing
│   │   ├── text_detector.py # Text region detection
│   │   ├── ocr.py           # OCR engine
│   │   ├── normalizer.py    # Japanese text normalization
│   │   ├── translator.py    # Translation engines
│   │   ├── layout.py        # Layout reconstruction
│   │   └── renderer.py      # Overlay rendering
│   ├── templates/           # HTML templates
│   │   └── index.html       # Web interface
│   └── utils/               # Utility functions
├── uploads/                 # Uploaded images
├── outputs/                 # Translated images
├── cache/                   # Translation cache
├── config.yaml              # Configuration file
├── requirements.txt         # Python dependencies
├── run.py                   # Server entry point
└── README.md               # This file
```

## Technology Stack

- **Backend**: FastAPI (Python web framework)
- **OCR**: EasyOCR (Deep learning OCR)
- **Text Detection**: CRAFT (Character Region Awareness for Text)
- **Translation**: deep-translator (Google, DeepL)
- **Image Processing**: OpenCV, Pillow
- **Frontend**: Vanilla HTML/CSS/JavaScript

## Tips for Best Results

1. **Image Quality**: Use high-resolution scans for better OCR accuracy
2. **Clear Text**: Works best with clean, non-stylized fonts
3. **Preprocessing**: The system automatically enhances images, but clear originals help
4. **Context**: Translation quality improves with complete sentences

## Limitations

- OCR is not perfect, especially with stylized manga fonts
- Very small text may not be detected
- Sound effects may be transliterated rather than translated
- Complex layouts may require manual adjustment

## Troubleshooting

### OCR not working
- Ensure GPU drivers are installed for CUDA support
- Try disabling GPU in config: `ocr.gpu: false`

### Slow processing
- Enable GPU acceleration
- Use smaller images
- Consider using Google Translate instead of DeepL

### No text detected
- Image might be too low quality
- Try enabling more preprocessing options
- Ensure the image contains actual text

## License

MIT License - Feel free to use and modify for your projects.

## Acknowledgments

- [EasyOCR](https://github.com/JaidedAI/EasyOCR) for Japanese OCR
- [CRAFT](https://github.com/clovaai/CRAFT-pytorch) for text detection
- [deep-translator](https://github.com/nidhaloff/deep-translator) for translation
- [FastAPI](https://fastapi.tiangolo.com/) for the web framework
