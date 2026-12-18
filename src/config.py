"""All settings in one place. Override any of them in a .env file."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent

# --- LLMs (Ollama, local and free) ---
CHAT_MODEL = os.getenv("CHAT_MODEL", "llama3.2")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
VISION_MODEL = os.getenv("VISION_MODEL", "gemma3")     # used by auto_check
USE_VISION_CHECK = os.getenv("USE_VISION_CHECK", "false").lower() == "true"

# --- YouTube (read-only, API key is enough for public playlists) ---
YOUTUBE_API_KEY = os.getenv("YOUTUBE_API_KEY", "")
MAX_TRACKS = 100

# --- Image generation: "mock" (free, offline) or "openai" ---
IMAGE_PROVIDER = os.getenv("IMAGE_PROVIDER", "mock")
OPENAI_IMAGE_MODEL = os.getenv("OPENAI_IMAGE_MODEL", "gpt-image-1")
COVER_SIZE = 1024
MAX_FILE_BYTES = 2 * 1024 * 1024      # keep covers under 2 MB (YouTube's upload limit)

# --- RAG over the style library ---
STYLES_FILE = ROOT / "data" / "styles.jsonl"
CHROMA_DIR = str(ROOT / "chroma_db")
STYLES_COLLECTION = "cover_styles"
STYLES_TOP_K = 3

# --- Loop control ---
MAX_ATTEMPTS = 3

OUTPUT_DIR = ROOT / "outputs"

# IMAGE_PROVIDER = "local"        # "mock" = the old gradient (used by the tests), "local" = the GPU model
# IMAGE_MODEL = "black-forest-labs/FLUX.1-schnell"  # local GPU model, downloaded automatically by diffusers

IMAGE_PROVIDER = "mock"
TITLE_MODE = "overlay"
IMAGE_MODEL = "stabilityai/sdxl-turbo"

TITLE_MODE = "model"      # "model" = FLUX draws it, "overlay" = Pillow draws it

ART_MODE = "auto"
MAX_LOOKUPS = 10 

YOUTUBE_API_KEY = os.getenv("AIzaSyBf8UvYgsCOtwRgyPJZPBvoukC4EquZYGY", "")
MAX_TRACKS = 100