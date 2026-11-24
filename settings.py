"""全项目共享的路径与环境变量。"""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")
CACHE = Path(os.getenv("C12_CACHE", str(ROOT / ".cache")))
os.environ.setdefault("HF_HOME", str(CACHE / "hf"))
MCP_URL = os.getenv("C12_MCP_URL", "http://127.0.0.1:8514/mcp")
EMBEDDING = os.getenv("C12_EMBEDDING_MODEL", "BAAI/bge-m3")
RERANKER = os.getenv("C12_RERANK_MODEL", "BAAI/bge-reranker-base")
M3_REVISION = "5617a9f61b028005a4858fdac845db406aefb181"
LOCAL_M3 = Path(os.getenv("C12_LOCAL_M3_DIR", str(CACHE / "bge-m3")))
