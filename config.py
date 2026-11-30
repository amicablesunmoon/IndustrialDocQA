# 全局配置入口：集中管理路径、切块、检索、模型和界面可调参数。
# 负责加载程序目录下的 .env，并区分源码运行与 PyInstaller onedir 运行。
# 只做配置和目录初始化，不含文档解析或问答业务逻辑。

from __future__ import annotations

import os
import sys
from pathlib import Path

from dotenv import load_dotenv


APP_NAME = "工业设备技术文档智能问答系统"
APP_BUILD_NAME = "IndustrialDocQA"
APP_VERSION = "1.0.0"

# 源码运行时项目目录就是程序目录；打包后则是 EXE 所在目录。
BASE_DIR = Path(__file__).resolve().parent
if getattr(sys, "frozen", False):
    PROGRAM_DIR = Path(sys.executable).resolve().parent
else:
    PROGRAM_DIR = BASE_DIR

# API 密钥只从环境变量或程序目录的 .env 读取，源码和打包产物都不写死密钥。
ENV_FILE = PROGRAM_DIR / ".env"
load_dotenv(dotenv_path=ENV_FILE, override=False)

# 数据目录使用“相对程序目录”的位置，便于整个 onedir 文件夹复制和迁移。
DATA_DIR = PROGRAM_DIR / "data"
APP_DATA_DIR = DATA_DIR

# 本地 ChromaDB 持久化目录；删除它等于清空所有已导入文档，请谨慎操作。
CHROMA_DIR = DATA_DIR / "chroma_db"

# 启动异常的日志文件；windowed EXE 没有控制台时，可从这里排查启动失败。
ERROR_LOG_FILE = DATA_DIR / "error.log"

# Chroma 集合名用于隔离不同项目的向量数据，一般不需要修改。
COLLECTION_NAME = "industrial_docs"

# PDF/TXT 分块长度，单位是字符：越大上下文越完整，但检索噪声和调用成本更高。
# 作用：决定单个 chunk 的字数。推荐范围 500~1200，工业手册建议从 800 开始。
CHUNK_SIZE = 800

# 相邻 chunk 的重叠字符数：作用是避免一句话或参数说明正好被切断。
# 推荐为 CHUNK_SIZE 的 10%~20%，即 80~200；从 120 开始。
CHUNK_OVERLAP = 120

# 每次提问从 Chroma 召回的 chunk 数：越大资料越全，但无关内容和 token 成本也更高。
# 小手册推荐 3~4，中大型手册推荐 4~6；从 4 开始。
TOP_K = 4

# Chroma 距离上限：高于该值的 chunk 视为“不相关”，用于阻止无依据回答。
# BGE + Chroma 默认 L2 距离下建议 1.1~1.5；从 1.25 开始，按资料质量调整。
MAX_RETRIEVAL_DISTANCE = 1.25

# 切分时优先使用的分隔符，顺序越靠前越优先；中文标点有利于保持语义完整。
CHUNK_SEPARATORS = ["\n\n", "\n", "。", "；", "，", " ", ""]

# 首次导入某文件时每批写入的 chunk 数；作用是控制内存峰值。
# 内存紧张时可用 16~32，普通电脑可用 64~128；从 64 开始。
INGEST_BATCH_SIZE = 64

# TXT 没有真实页码时，每多少字符视为一个“逻辑页”；作用是让引用仍能定位。
# 推荐 1000~5000 字，从 3000 开始。
TXT_LOGICAL_PAGE_CHARS = 3000

# 支持导入的文件格式；新增格式时必须同时补充对应的解析函数。
SUPPORTED_SUFFIXES = {".pdf", ".txt"}

# 本地向量模型：DeepSeek Chat 负责回答，向量化则在本地完成。
# BGE 小模型对中文技术文档较友好，首次运行会下载约 100 MB 模型文件。
EMBEDDING_MODEL_NAME = "BAAI/bge-small-zh-v1.5"

# 向量模型运行设备：CPU 兼容性最好，cuda 需要正确安装 GPU 版 PyTorch。
# 桌面 demo 推荐 "cpu"；不要在普通安装环境直接改成 "cuda"。
EMBEDDING_DEVICE = "cpu"

# 是否把向量归一化；作用是让相似度计算更稳定。推荐保持 True。
EMBEDDING_NORMALIZE = True

# HuggingFace 缓存根目录；模型只放用户目录，不随 PyInstaller 打进 EXE。
# 可用环境变量或 .env 覆盖；Windows 默认位置为 %USERPROFILE%\.cache\huggingface。
HF_HOME = Path(
    os.getenv("HF_HOME", str(Path.home() / ".cache" / "huggingface"))
).expanduser()
os.environ["HF_HOME"] = str(HF_HOME)
EMBEDDING_CACHE_DIR = HF_HOME / "hub"

# HuggingFace 下载端点；中国大陆网络建议使用镜像，官方网络可改为官方地址。
# 必须在导入 transformers / sentence-transformers 之前设置才有效。
HF_ENDPOINT = os.getenv("HF_ENDPOINT", "https://hf-mirror.com").strip().rstrip("/")
os.environ["HF_ENDPOINT"] = HF_ENDPOINT

# DeepSeek API Key 来自环境变量或 .env，禁止把真实密钥写进源码。
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "").strip()

# DeepSeek OpenAI 兼容接口地址；官方默认地址，通常不需要修改。
DEEPSEEK_API_BASE = os.getenv(
    "DEEPSEEK_API_BASE", "https://api.deepseek.com"
).rstrip("/")

# 对话模型名；deepseek-chat 适合通用问答，需要更强的推理能力时可按服务商配置切换。
DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")

# 回答随机性；技术问答应尽量稳定，推荐 0.1~0.3，从 0.2 开始。
TEMPERATURE = 0.2

# 单次回答最大 token 数；太小可能答不完，太大可能增加费用。
# 桌面问答推荐 800~2000，从 1200 开始。
MAX_TOKENS = 1200

# API 请求超时秒数；网络慢时可调大，推荐 30~120 秒，从 60 开始。
REQUEST_TIMEOUT = 60

# 工具调用最多轮数：防止模型反复调用不返回最终答案。推荐 2~5，从 3 开始。
MAX_TOOL_ROUNDS = 3


def ensure_app_dirs() -> None:
    """创建数据库和模型缓存目录，确保程序有明确的可写位置。

    数据库跟随程序目录，模型缓存固定在用户目录，
    这样 onedir 产物可以整体复制，也不会把约 100 MB 模型打进 EXE。
    """

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    EMBEDDING_CACHE_DIR.mkdir(parents=True, exist_ok=True)
