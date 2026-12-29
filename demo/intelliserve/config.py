import os
from pathlib import Path

PROJECT = Path(os.getenv("INTELLISERVE_HOME", "/content/drive/MyDrive/intelliserve-ai"))
MODELS_DIR = PROJECT / "models"
CATEGORIES_FILE = PROJECT / "docs/categories.json"
CHROMA_POLICIES = PROJECT / "data/chroma_policies"

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "models/gemini-3.5-flash-lite")
GEMINI_FALLBACK = os.getenv("GEMINI_FALLBACK", "models/gemini-3.1-flash-lite")
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.6"))
MAX_TEXT_CHARS = int(os.getenv("MAX_TEXT_CHARS", "2000"))
API_KEY = os.getenv("INTELLISERVE_API_KEY", "")
