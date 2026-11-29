"""全项目共享的路径与环境变量。"""
import os
from pathlib import Path

from dotenv import load_dotenv

# Path.resolve 把本文件的位置解析为绝对路径，用父目录定位 C12，避免配置依赖当前工作目录。
ROOT = Path(__file__).resolve().parent
# load_dotenv 从 C12 的 .env 加载本地配置，并保留已经由系统或容器注入的环境变量。
load_dotenv(ROOT / ".env")
# getenv 读取部署时指定的索引缓存路径，默认用 C12 下的 .cache。Path 便于后续拼接文件名。
CACHE = Path(os.getenv("C12_CACHE", str(ROOT / ".cache")))
# setdefault 只在 HF_HOME 缺失时设置 Hugging Face 模型缓存，str 转换成环境变量要求的字符串。
os.environ.setdefault("HF_HOME", str(CACHE / "hf"))
# getenv 让服务地址可随部署改变。例如 Compose 会传入容器网络中的 retrieval 地址。
MCP_URL = os.getenv("C12_MCP_URL", "http://127.0.0.1:8514/mcp")
# getenv 决定稠密向量使用哪个模型，默认用官方 BGE-M3。
EMBEDDING = os.getenv("C12_EMBEDDING_MODEL", "BAAI/bge-m3")
# 用独立的环境变量选择 Cross-Encoder 重排模型，便于仅替换精排部分。
RERANKER = os.getenv("C12_RERANK_MODEL", "BAAI/bge-reranker-base")
# 固定默认 BGE-M3 的上游修订，使相同模型配置的检索实验可复用原向量缓存。
M3_REVISION = "5617a9f61b028005a4858fdac845db406aefb181"
# getenv 允许通过容器挂载或本地目录复用下载的 BGE-M3 权重，Path 便于检查权重文件。
LOCAL_M3 = Path(os.getenv("C12_LOCAL_M3_DIR", str(CACHE / "bge-m3")))
