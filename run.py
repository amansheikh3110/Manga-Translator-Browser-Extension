#!/usr/bin/env python
"""
Manga Translator - Run Script
==============================

Start the manga translation server.

Usage:
    python run.py              # Run with default settings
    python run.py --port 8080  # Run on a specific port
    python run.py --reload     # Run with auto-reload for development
"""

import argparse
import uvicorn
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))


def main():
    """Main entry point for running the server."""
    parser = argparse.ArgumentParser(
        description="Manga Translator - Japanese to English Image Translation"
    )
    parser.add_argument(
        "--host",
        type=str,
        default="127.0.0.1",
        help="Host to bind to (default: 127.0.0.1)"
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port to bind to (default: 8000)"
    )
    parser.add_argument(
        "--reload",
        action="store_true",
        help="Enable auto-reload for development"
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of worker processes (default: 1)"
    )
    
    args = parser.parse_args()
    
    print("""
    ================================================================
    |                                                              |
    |   Manga Translator - Japanese to English                     |
    |                                                              |
    |   Real-time translation of Japanese text in manga images     |
    |                                                              |
    ================================================================
    """)
    
    print(f"Starting server at http://{args.host}:{args.port}")
    print(f"Open your browser and navigate to http://{args.host}:{args.port}")
    print("Press Ctrl+C to stop the server\n")
    
    uvicorn.run(
        "app.main:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        workers=args.workers if not args.reload else 1,
        log_level="info"
    )


if __name__ == "__main__":
    main()
