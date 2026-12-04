import os
from dotenv import load_dotenv

load_dotenv()

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_DIR, "data")
OUTPUT_DIR = os.path.join(PROJECT_DIR, "outputs")
CHROMA_DIR = os.path.join(DATA_DIR, "chroma")
CONFIG_DIR = os.path.join(PROJECT_DIR, "configs")

DATASET_NAME = "flaviagiammarino/path-vqa"

EMBED_MODEL = "vinid/plip"
MAX_TOKENS = 77

TOP_K = 5
K_GT = 10
FUSION_DEPTH = 50
RRF_K = 60


LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "https://openrouter.ai/api/v1")
LLM_MODEL = os.environ.get("LLM_MODEL", "openai/gpt-4o-mini")
LLM_API_KEY = os.environ.get("OPENROUTER_API_KEY", "EMPTY")
TEMPERATURE = 0
PARALLEL_CALLS = int(os.environ.get("PARALLEL_CALLS", 8))


_size = os.environ.get("EVAL_SAMPLE_SIZE", "300")
EVAL_SAMPLE_SIZE = None if _size == "all" else int(_size)
RANDOM_SEED = 42

LARGE_DATASET = "1aurent/NCT-CRC-HE"
LARGE_SPLIT = "NCT_CRC_HE_100K"
LARGE_DIR = os.path.join(DATA_DIR, "large")
SCALING_SIZES = [10_000, 30_000, None]  
SCALING_N_QUERIES = 1000


RUN_TAG = os.environ.get("RUN_TAG", "")


def gen_path(name):
    tag = f"_{RUN_TAG}" if RUN_TAG else ""
    return os.path.join(OUTPUT_DIR, f"gen{tag}_{name}")