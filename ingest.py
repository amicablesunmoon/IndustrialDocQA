# 数据流底座：读取 PDF/TXT，按章节和页面切块，写入本地 ChromaDB。
# 同时提供检索、文件列表、删除和清空能力，供命令行与桌面界面调用。
# 本文件不生成答案；检索与调用模型在 rag.py 中完成。

from __future__ import annotations

import argparse
import re
import uuid
from functools import lru_cache
from pathlib import Path
from typing import Any

from config import (
    CHROMA_DIR,
    CHUNK_OVERLAP,
    CHUNK_SEPARATORS,
    CHUNK_SIZE,
    COLLECTION_NAME,
    EMBEDDING_CACHE_DIR,
    EMBEDDING_DEVICE,
    EMBEDDING_MODEL_NAME,
    EMBEDDING_NORMALIZE,
    INGEST_BATCH_SIZE,
    SUPPORTED_SUFFIXES,
    TOP_K,
    TXT_LOGICAL_PAGE_CHARS,
    ensure_app_dirs,
)

# config 必须先导入：它会在 HuggingFace 相关库初始化前设置 HF_HOME。
import chromadb
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader


# 常见中文章节标题；只在短行上匹配，降低把正文句子误判成标题的概率。
_CHAPTER_PATTERNS = (
    re.compile(r"^\s*第[一二三四五六七八九十百零〇\d]+[章节篇部分]\s*.*$"),
    re.compile(r"^\s*附录\s*[A-Za-z一二三四五六七八九十\d]*\s*.*$"),
    re.compile(r"^\s*(?:chapter|section)\s+\d+(?:\.\d+)*\b.*$", re.IGNORECASE),
    # 编号章节要求标题以中文开头，避免把“3.5 MPa 是……”误判成分节标题。
    re.compile(r"^\s*\d+(?:\.\d+){1,2}\s+[\u4e00-\u9fff].{0,50}$"),
    re.compile(r"^\s*#{1,6}\s+\S.{0,60}$"),
)


def _read_pdf_pages(file_path: Path) -> list[tuple[int, str]]:
    """读取 PDF 的每一页并保留从 1 开始的页码。

    逐页读取而不是合并全文，是为了让每个 chunk 都能准确追溯原页码；
    扫描版 PDF 没有文字层，这里会给出明确提示，而不是悄悄写入空数据。
    """

    reader = PdfReader(str(file_path))
    pages: list[tuple[int, str]] = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        pages.append((page_number, text))

    if not any(text.strip() for _, text in pages):
        raise ValueError(
            f"PDF 没有提取到文字：{file_path.name}。"
            "它可能是扫描件，请先用 OCR 工具生成可搜索 PDF。"
        )
    return pages


def _paginate_txt(text: str) -> list[tuple[int, str]]:
    """把纯文本变成带逻辑页码的页面列表。

    TXT 本身没有页码；优先识别换页符 ``\\f``，没有换页符时按字符数切逻辑页。
    先按整行累加再换页，是为了尽量不把设备参数或章节标题切成两半。
    """

    form_feed_pages = text.split("\f")
    if len(form_feed_pages) > 1:
        return [
            (page_number, page_text)
            for page_number, page_text in enumerate(form_feed_pages, start=1)
            if page_text.strip()
        ]

    pages: list[tuple[int, str]] = []
    current_lines: list[str] = []
    current_length = 0

    for line in text.splitlines(keepends=True):
        # 每行加入前先判断是否会超过逻辑页大小，避免从字符中间硬切。
        if current_lines and current_length + len(line) > TXT_LOGICAL_PAGE_CHARS:
            pages.append((len(pages) + 1, "".join(current_lines)))
            current_lines = []
            current_length = 0
        current_lines.append(line)
        current_length += len(line)

    if "".join(current_lines).strip():
        pages.append((len(pages) + 1, "".join(current_lines)))
    return pages


def _read_txt_pages(file_path: Path) -> list[tuple[int, str]]:
    """读取 TXT 并返回带逻辑页码的内容。

    先尝试 UTF-8，失败后再尝试国内旧文档常见的 GB18030，
    这样学生无需手工转换编码，也能导入大多数中文 TXT。
    """

    try:
        text = file_path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        text = file_path.read_text(encoding="gb18030")

    pages = _paginate_txt(text)
    if not pages:
        raise ValueError(f"TXT 文件内容为空：{file_path.name}")
    return pages


def _detect_chapter(line: str) -> str | None:
    """识别单行是否是章节标题，识别成功时返回标题文本。

    只识别短标题且覆盖常见“第X章”“附录”“Chapter”“1.2 标题”格式，
    这是规则简单、学生容易理解和自行扩展的方案，不引入复杂版式分析。
    """

    stripped = line.strip()
    if not stripped or len(stripped) > 80:
        return None
    if any(pattern.match(stripped) for pattern in _CHAPTER_PATTERNS):
        return stripped
    return None


def _split_page_by_chapter(
    page_text: str,
    inherited_chapter: str,
) -> tuple[list[tuple[str, str]], str]:
    """把一页按章节边界拆成若干文本段，并返回本页结束时的章节名。

    页码由 PDF/TXT 页面决定，章节则可能跨页延续；
    因此页面内容和当前章节一起往下传递，确保后续页面仍带正确章节元数据。
    """

    sections: list[tuple[str, str]] = []
    current_chapter = inherited_chapter
    buffer: list[str] = []

    for line in page_text.splitlines():
        chapter = _detect_chapter(line)
        if chapter is not None and "".join(buffer).strip():
            sections.append((current_chapter, "\n".join(buffer).strip()))
            buffer = []
        if chapter is not None:
            current_chapter = chapter
        buffer.append(line)

    remaining = "\n".join(buffer).strip()
    if remaining:
        sections.append((current_chapter, remaining))
    return sections, current_chapter


def _extract_pages(file_path: Path) -> list[tuple[int, str]]:
    """根据扩展名选择 PDF 或 TXT 解析器。

    集中处理格式判断，是为了让上层分块逻辑不关心文件类型，
    以后增加 Word 等格式时只需在这里补一个分支。
    """

    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        return _read_pdf_pages(file_path)
    if suffix == ".txt":
        return _read_txt_pages(file_path)
    raise ValueError(f"不支持的文件格式：{suffix}，目前仅支持 PDF 和 TXT。")


def _build_chunks_from_pages(
    path: Path,
    pages: list[tuple[int, str]],
) -> list[Document]:
    """把已经按页提取的文本切成 Document 列表。

    单独拆出这一步，让离线检查可以复用同一套切块逻辑，
    不必再次读取大 PDF，也不会出现“检查结果与实际入库规则不一致”。
    """

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=CHUNK_SEPARATORS,
    )
    current_chapter = "未识别章节"
    chunks: list[Document] = []

    for page_number, page_text in pages:
        if not page_text.strip():
            continue

        sections, current_chapter = _split_page_by_chapter(
            page_text=page_text,
            inherited_chapter=current_chapter,
        )
        for chapter, section_text in sections:
            for piece in splitter.split_text(section_text):
                content = piece.strip()
                if not content:
                    continue

                # 元数据是引用溯源的依据，必须和正文一起写入向量库。
                metadata = {
                    "file_name": path.name,
                    "page": page_number,
                    "chapter": chapter,
                    "source_path": str(path),
                    "chunk_index": len(chunks),
                }
                chunks.append(Document(page_content=content, metadata=metadata))

    return chunks


def build_chunks(file_path: Path | str) -> list[Document]:
    """把文档切成带文件名、页码、章节的 LangChain Document 列表。

    先按页和章节确定来源边界，再在边界内部做重叠切分，
    这样既控制 chunk 大小，也不会让引用页码因为跨页而失真。
    """

    path = Path(file_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"找不到文件：{path}")
    if path.suffix.lower() not in SUPPORTED_SUFFIXES:
        raise ValueError(f"不支持的文件格式：{path.suffix}，目前仅支持 PDF 和 TXT。")

    chunks = _build_chunks_from_pages(path, _extract_pages(path))
    if not chunks:
        raise ValueError(f"没有从文件中生成有效文本块：{path.name}")
    return chunks


def inspect_document(file_path: Path | str) -> dict[str, str | int]:
    """离线检查 PDF/TXT 的页数、文字覆盖率与预计 chunk 数。

    该函数不写入 Chroma，也不加载 embedding 模型，
    用于判断“chunk 很少”是原文件大部分页面不可提取，还是入库过程中断。
    """

    path = Path(file_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"找不到文件：{path}")
    if path.suffix.lower() not in SUPPORTED_SUFFIXES:
        raise ValueError(f"不支持的文件格式：{path.suffix}，目前仅支持 PDF 和 TXT。")

    pages = _extract_pages(path)
    text_pages = sum(1 for _, text in pages if text.strip())
    chunks = _build_chunks_from_pages(path, pages)
    return {
        "file_name": path.name,
        "total_pages": len(pages),
        "pages_with_text": text_pages,
        "pages_without_text": len(pages) - text_pages,
        "total_characters": sum(len(text.strip()) for _, text in pages),
        "chunk_count": len(chunks),
    }


@lru_cache(maxsize=1)
def get_embeddings() -> HuggingFaceEmbeddings:
    """加载本地向量模型，并保证一次进程只加载一份。

    模型加载耗内存且耗时，所以用缓存避免处理每个 chunk 时重复初始化；
    使用本地模型是因为 DeepSeek 的聊天接口不能代替 embedding 接口。
    """

    ensure_app_dirs()
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_NAME,
        # cache_folder 必须作为顶层参数；放进 model_kwargs 会与封装内部参数重复。
        cache_folder=str(EMBEDDING_CACHE_DIR),
        model_kwargs={"device": EMBEDDING_DEVICE},
        encode_kwargs={"normalize_embeddings": EMBEDDING_NORMALIZE},
    )


@lru_cache(maxsize=1)
def get_vector_store() -> Chroma:
    """打开本地持久化 Chroma 集合。

    LangChain Chroma 在新增、删除文档时会自动持久化，
    因此不需要再调用旧版本中的 ``persist()``；缓存实例可减少重复打开数据库。
    """

    ensure_app_dirs()
    return Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=str(CHROMA_DIR),
        embedding_function=get_embeddings(),
    )


def _get_existing_raw_collection() -> Any | None:
    """直接打开已有 Chroma 集合，不加载 embedding 模型。

    文件列表、删除和清空只需要元数据或 ID，不需要把文本转成向量；
    这样桌面窗口启动时不必等待模型下载，模型只在真正导入或提问时加载。
    """

    ensure_app_dirs()
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    existing_names = {
        item.name if hasattr(item, "name") else str(item)
        for item in client.list_collections()
    }
    if COLLECTION_NAME not in existing_names:
        return None
    return client.get_collection(name=COLLECTION_NAME)


def _delete_existing_file(store: Chroma, source_path: str) -> int:
    """删除数据库中同一路径的旧 chunk，返回删除数量。

    重新导入同一文件时先删除旧数据，可以避免重复 chunk 干扰检索；
    删除依据使用完整路径而不是文件名，防止两个目录中的同名文件互相覆盖。
    """

    existing = store.get(where={"source_path": source_path})
    old_ids = existing.get("ids", [])
    for start in range(0, len(old_ids), 500):
        store.delete(ids=old_ids[start : start + 500])
    return len(old_ids)


def delete_imported_file(source_path: str) -> int:
    """删除一个来源文件的全部 chunk，并返回删除数量。

    界面按完整来源路径删除，避免两个同名文件被一起清除；
    该函数只操作资料库，不删除用户磁盘上的原始 PDF/TXT。
    """

    normalized_path = str(Path(source_path).expanduser().resolve())
    collection = _get_existing_raw_collection()
    if collection is None:
        return 0

    existing = collection.get(where={"source_path": normalized_path}, include=[])
    old_ids = existing.get("ids", [])
    for start in range(0, len(old_ids), 500):
        collection.delete(ids=old_ids[start : start + 500])
    get_vector_store.cache_clear()
    return len(old_ids)


def clear_vector_store() -> None:
    """删除当前 Chroma 集合中的全部文档，供“清空资料库”按钮调用。

    同时清除缓存的 Chroma 实例，下一次访问会创建空集合；
    只删除数据库内容，不会删除原始文件，也不会删除用户目录中的向量模型。
    """

    ensure_app_dirs()
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    existing_names = {
        item.name if hasattr(item, "name") else str(item)
        for item in client.list_collections()
    }
    if COLLECTION_NAME in existing_names:
        client.delete_collection(COLLECTION_NAME)
    get_vector_store.cache_clear()


def ingest_file(file_path: Path | str) -> int:
    """解析、向量化并持久化一个 PDF/TXT 文件，返回写入的 chunk 数。

    分块完成后才删除该文件的旧数据，避免解析失败时先破坏已有索引；
    这样设计让重复导入具有“覆盖更新”的效果，符合文档管理界面的预期。
    """

    path = Path(file_path).expanduser().resolve()
    chunks = build_chunks(path)
    store = get_vector_store()
    _delete_existing_file(store, str(path))

    # 分批写入可限制一次性向量化的数据量，避免较大 PDF 造成明显内存峰值。
    for start in range(0, len(chunks), INGEST_BATCH_SIZE):
        batch = chunks[start : start + INGEST_BATCH_SIZE]
        written = min(start + len(batch), len(chunks))
        print(
            f"[导入] {path.name}: {written}/{len(chunks)} 个 chunk",
            flush=True,
        )
        # UUID 只保证本次写入 ID 唯一；重导入时旧 ID 已按 source_path 删除。
        ids = [uuid.uuid4().hex for _ in batch]
        store.add_documents(documents=batch, ids=ids)

    return len(chunks)


def list_imported_files() -> list[dict[str, str | int]]:
    """汇总当前库中已导入的文件及 chunk 数。

    界面左侧需要展示“有哪些资料已入库”，因此直接汇总元数据；
    桌面 demo 数据量不大，这里一次性读取元数据足够简单可靠。
    """

    collection = _get_existing_raw_collection()
    if collection is None:
        return []
    result = collection.get(include=["metadatas"])
    counts: dict[str, int] = {}
    names: dict[str, str] = {}

    for metadata in result.get("metadatas") or []:
        if not metadata:
            continue
        source_path = str(metadata.get("source_path", ""))
        if not source_path:
            continue
        counts[source_path] = counts.get(source_path, 0) + 1
        names[source_path] = str(metadata.get("file_name", Path(source_path).name))

    return [
        {
            "file_name": names[source_path],
            "source_path": source_path,
            "chunk_count": counts[source_path],
        }
        for source_path in sorted(counts, key=lambda item: names[item].lower())
    ]


def has_imported_documents() -> bool:
    """判断资料库是否已有 chunk，不加载向量模型。

    空库提问时可以直接拒答或交给计算工具，
    避免为了检索一个空集合而先下载并加载 BGE 模型。
    """

    collection = _get_existing_raw_collection()
    return collection is not None and collection.count() > 0


def search_documents(
    query: str,
    top_k: int | None = None,
) -> list[tuple[Document, float]]:
    """按问题检索最相关的文档块，返回 Document 和 Chroma 距离。

    这里只做检索、不调用大模型，方便单独验证入库质量；
    Chroma 返回的距离通常越小越相关，但不同距离算法不能直接横向比较。
    """

    question = query.strip()
    if not question:
        raise ValueError("检索问题不能为空。")

    k = TOP_K if top_k is None else max(1, top_k)
    return get_vector_store().similarity_search_with_score(question, k=k)


def _print_search_results(query: str, top_k: int) -> None:
    """在命令行打印检索结果，重点显示文件名和页码。

    这是最容易观察的入库验收输出，不依赖 DeepSeek Key；
    同时截断正文，避免长文档把终端刷满。
    """

    results = search_documents(query, top_k)
    print(f"\n检索问题：{query}")
    print(f"返回数量：{len(results)}")

    for rank, (document, distance) in enumerate(results, start=1):
        metadata = document.metadata
        preview = document.page_content.replace("\n", " ")[:180]
        print(
            f"\n[{rank}] 文件：{metadata.get('file_name', '未知')} | "
            f"页码：{metadata.get('page', '未知')} | "
            f"章节：{metadata.get('chapter', '未识别章节')}"
        )
        print(f"距离：{distance:.4f}（通常越小越相关）")
        print(f"内容：{preview}")


def main() -> None:
    """提供无需界面的导入、列表和检索命令。

    把这些能力放进 ingest.py 而不是额外增加脚本文件，
    既方便脱离界面排查，也保持 Python 源文件结构精简。
    """

    parser = argparse.ArgumentParser(description="工业文档导入与检索验证工具")
    parser.add_argument("--file", type=Path, help="要导入的 PDF 或 TXT 路径")
    parser.add_argument(
        "--inspect",
        type=Path,
        help="离线检查页数、有文字页数和预计 chunk 数，不写数据库",
    )
    parser.add_argument("--query", type=str, help="用于验证向量检索的问题")
    parser.add_argument("--top-k", type=int, default=TOP_K, help="返回的文档块数量")
    parser.add_argument(
        "--list-files",
        action="store_true",
        help="列出当前 Chroma 库中已导入的文件",
    )
    args = parser.parse_args()

    if not any((args.file, args.inspect, args.query, args.list_files)):
        parser.print_help()
        return

    if args.inspect:
        stats = inspect_document(args.inspect)
        print(f"\n文件：{stats['file_name']}")
        print(f"总页数：{stats['total_pages']}")
        print(f"有文字页数：{stats['pages_with_text']}")
        print(f"空白/图片页数：{stats['pages_without_text']}")
        print(f"提取字符数：{stats['total_characters']}")
        print(f"预计 chunk 数：{stats['chunk_count']}")

    if args.file:
        count = ingest_file(args.file)
        print(f"导入成功：{args.file.resolve()}")
        print(f"写入 chunk：{count}")

    if args.list_files:
        files = list_imported_files()
        print(f"\n已导入文件数：{len(files)}")
        for item in files:
            print(
                f"- {item['file_name']} | "
                f"chunk 数：{item['chunk_count']} | "
                f"路径：{item['source_path']}"
            )

    if args.query:
        _print_search_results(args.query, max(1, args.top_k))


if __name__ == "__main__":
    main()
