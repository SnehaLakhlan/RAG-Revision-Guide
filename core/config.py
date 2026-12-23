import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).parent.parent

os.environ["CUDA_VISIBLE_DEVICES"] = os.getenv("GPU_ID", "0")
os.environ["HF_HOME"] = str(ROOT/ "models")

DATA_DIR = ROOT / "data"
AUDIO_DIR = ROOT / "audio"
TRANSCRIPTS_DIR = ROOT / "transcripts"
DB_DIR = ROOT / "vector_db"
PDF_DIR = ROOT / "pdfs"

EMBED_MODEL = "BAAI/bge-base-en-v1.5"
LLM_MODEL = "openai/gpt-oss-120b"
ASR_DIR = ROOT / "models" / "parakeet" 
ASR_MODEL = "nemo-parakeet-tdt-0.6b-v2"
DEVICE = os.getenv("DEVICE", "auto")

for folder in (DATA_DIR, AUDIO_DIR, TRANSCRIPTS_DIR, DB_DIR, PDF_DIR):
    folder.mkdir(parents= True, exist_ok= True)
