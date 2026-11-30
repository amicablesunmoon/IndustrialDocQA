# IndustrialDocQA

## 工业设备技术文档智能问答系统

作者：孙新博

一个面向工业设备技术文档的本地 RAG 知识库与桌面问答应用。系统支持 PDF/TXT 导入、页码级来源追溯、DeepSeek 流式问答、单位换算与安全计算器工具调用，并通过 PyQt5 提供完整桌面交互。

## 项目亮点

- 针对 809 页设备手册完成文本提取与结构化分块，保留文件名、页码和章节元数据。
- 使用 BGE 中文向量模型在本地生成 embedding，文档正文无需上传到向量化服务。
- 使用 ChromaDB 持久化向量，支持重复导入覆盖、单文件删除和清空资料库。
- 检索结果经过相关性阈值过滤；资料不足时明确拒答，降低工业参数被编造的风险。
- 接入 DeepSeek OpenAI 兼容接口，实现流式回答和 [S1]/[S2] 式资料引用。
- 通过 Function Calling 实现单位换算和安全数学计算，计算器不使用 `eval`。
- PyQt5 界面中的数据库操作、向量化和 API 请求全部放入 QThread，避免阻塞主线程。
- 使用 PyInstaller onedir 打包为 Windows EXE，并处理 PyQt5 VC++ 运行库兼容问题。

## 技术栈

- Python 3.11
- LangChain / langchain-chroma / langchain-huggingface
- ChromaDB
- BAAI/bge-small-zh-v1.5
- DeepSeek API（OpenAI 兼容接口）
- PyQt5
- PyInstaller

## 系统数据流

### 文档入库

```text
PDF/TXT
→ 逐页提取文字
→ 按章节与页面边界切分
→ 生成带文件名/页码/章节元数据的 chunk
→ BGE 本地 embedding
→ ChromaDB 持久化
```

### 用户问答

```text
用户问题
→ 问题 embedding
→ ChromaDB Top-K 检索
→ 相关性阈值过滤
→ 中文 RAG Prompt
→ DeepSeek 流式回答
→ Function Calling（按需）
→ 逐 token 回传 PyQt5
→ 展示答案与文件名/页码/章节
```

## 核心模块

| 文件 | 职责 |
|---|---|
| `config.py` | 路径、切块、检索、模型、API 和界面参数 |
| `ingest.py` | PDF/TXT 解析、章节切分、向量入库与删除 |
| `rag.py` | 检索问答、流式输出、拒答、来源和工具调用 |
| `ui.py` | PyQt5 界面、线程管理、聊天气泡和引用展示 |
| `main.py` | 程序入口和异常日志 |
| `build.py` | 短路径处理、PyInstaller 参数、数据库备份 |

## 项目验证记录

- MD500 系列通用变频器手册：总页数 809，能够提取文字的页面 808。
- 当前切块参数预计生成 1321 个 chunk。
- 构建并完成 15 道文档测试题，问答命中率 86.7%。
- 5 道超出文档范围的拒答测试，5/5 按预期拒答。
- 测试发现错误主要集中于语义模糊召回，后续可通过混合检索和重排序继续优化。
- Windows onedir 构建实际体积约 961.3 MB，版本 1.0.0。

## 本地运行

### 1. 安装 Python

建议安装 64 位 Python 3.10 或 3.11，并勾选 `Add Python to PATH`。

### 2. 创建环境

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 3. 配置环境变量

复制 `.env.example` 为 `.env`，填写自己的 API Key：

```dotenv
DEEPSEEK_API_KEY=<your-api-key>
DEEPSEEK_API_BASE=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-chat
HF_ENDPOINT=https://hf-mirror.com
```

源码中不包含任何真实 API Key。`.env` 已被 `.gitignore` 排除，不应提交或分享。

### 4. 启动

```powershell
.\.venv\Scripts\python.exe main.py
```

也可以在完成依赖安装后双击 `run.bat`。

## 构建 Windows EXE

```powershell
cmd /k build.bat
```

构建产物：

```text
dist\IndustrialDocQA\IndustrialDocQA.exe
```

构建参数：

- `--onedir`
- `--noconsole`
- 图标 `app.ico`
- 版本信息 `1.0.0`
- HuggingFace 模型不进入安装包
- ChromaDB 位于 EXE 同级 `data/chroma_db`

运行 EXE 时必须保留整个 `dist\IndustrialDocQA` 目录，不能只复制 EXE。

## 已知限制

- 扫描图片型 PDF 需要先做 OCR。
- 当前上下文直接依据单次检索结果，未实现多轮对话记忆。
- 检索阈值需要结合具体手册继续调优。
- 第三方 OpenAI 兼容接口不一定支持流式 Function Calling。
- 完整 EXE 约 961 MB，因此招聘附件仅提供源码和说明，不含可执行程序与模型。
