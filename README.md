# RAG 知识库问答系统

基于检索增强生成（RAG）的**本地文档问答系统**。全流程本地运行，不依赖云端 API，不需要联网。

[![Tests](https://github.com/zfh-cn/rag-demo/actions/workflows/tests.yml/badge.svg)](https://github.com/zfh-cn/rag-demo/actions/workflows/tests.yml)


## 功能

- 读取本地文本文件（.txt / .md）
- 按句切块并保留重叠上下文
- 使用 bge-m3 生成向量，Chroma 存储与检索
- 使用 qwen2.5:7b 基于检索结果生成回答
- 命令行支持流式输出；API 返回完整回答


## 架构

- 文档 -> 切块 -> bge-m3 向量化 -> Chroma 索引
- 用户提问 -> 向量化 -> 检索 Top-K -> 拼接上下文 -> qwen2.5 生成
- 命令行和 FastAPI 共用 `rag_core.py`；各自使用独立的持久化索引，避免互相覆盖

## 技术选型

| 组件 | 选择 | 理由 |
|---|---|---|
| 大模型 | qwen2.5:7b（Ollama） | 本地运行、免费、8GB 显存可跑 |
| Embedding | bge-m3（Ollama） | 中文语义效果好，无需额外依赖 |
| 向量库 | Chroma | 轻量、纯 Python、上手快 |
| 运行时 | Python 3.13 + venv | |


## 快速开始

### 1. 安装 Ollama 并拉取模型

ollama pull bge-m3
ollama pull qwen2.5:7b

### 2. 安装依赖

python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

### 3. 运行

python rag_file.py data/sample.txt "Chroma 适合什么场景？"

### 在 VS Code 中运行 API（Windows）

在 VS Code 打开项目文件夹，选择“终端 -> 新建终端”。确认 Ollama 正在运行，并且 `ollama list` 中有 `bge-m3` 和 `qwen2.5:7b`。然后在项目根目录启动 API：

命令提示符（CMD）：

```bat
.venv\Scripts\activate.bat
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

PowerShell：

```powershell
.\.venv\Scripts\Activate.ps1
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

打开 `http://127.0.0.1:8000/docs`，先用 `GET /health` 检查索引，再用 `POST /ask` 提问。API 默认读取 `data/sample.txt`，也可以设置 `DOC_PATH` 指向其他文本文件。

### 运行自动化测试

```powershell
python -m unittest discover -s tests -v
```

测试使用模拟的向量、回答和 Chroma 集合，不需要启动 Ollama，也不会生成持久索引。

推送到 `main` 或向 `main` 创建 Pull Request 时，GitHub Actions 会在 Ubuntu 和 Windows 上自动运行这组测试；运行状态见页面顶部徽章。

## 运行示例

运行命令行入口时，首次运行会构建索引，后续运行会检查是否可以复用：

```text
正在加载文档: data/sample.txt
文档有变化，重建索引（N 块）...
索引已保存到磁盘
[1/3] 向量化问题...
[2/3] 检索相关片段...
=== 检索到的片段 ===
[3/3] 生成回答...
=== 模型回答 ===
Chroma 适合中小规模的 RAG 应用。
```

索引没有变化时会跳过向量化。API 默认使用 `chroma_db`，命令行使用 `chroma_db_cli`，两者不会覆盖对方的索引。


## 已知限制

- 仅支持纯文本，暂不支持 PDF / Word
- 向量库持久化到 `chroma_db`；文档或索引配置变化时重新索引
- 单一向量召回，未做重排序（rerank）
- 当前评测使用关键词覆盖率，适合快速回归检查，不等同于标准召回率或人工答案质量评估


## API 接口

uvicorn api:app --host 127.0.0.1 --port 8000

启动后访问 http://127.0.0.1:8000/docs 查看自动生成的交互式文档。

### POST /ask

curl -X POST http://127.0.0.1:8000/ask -H "Content-Type: application/json" -d "{\"question\": \"Chroma 适合什么场景？\", \"top_k\": 2}"

响应：

{
  "answer": "Chroma 适合中小规模的 RAG 应用。",
  "sources": [
    {"chunk_id": 0, "text": "...", "source": "data/sample.txt", "distance": 0.42}
  ],
  "elapsed_seconds": 2.6
}

### GET /health

返回服务状态和已索引的文档块数。

### 设计说明

- 请求参数用 Pydantic 模型校验，问题长度限制为 1-4000 字符，top_k 限制在 1-10
- 响应同时返回 answer 与 sources，便于前端展示引用来源
- `distance` 是 Chroma 的距离值，数值越小表示向量越接近，不是概率或百分制分数
- 索引在服务启动时构建一次，避免每次请求重复计算

可通过环境变量配置 `DOC_PATH`、`OLLAMA_HOST`、`EMBED_MODEL`、`CHAT_MODEL`、`CHROMA_DIR`、`CHUNK_SIZE` 和 `CHUNK_OVERLAP`。
## Roadmap

- [x] 文件加载与切块
- [x] 向量检索 + 命令行流式生成
- [x] 向量库持久化
- [x] FastAPI 接口
- [x] 评测集与关键词覆盖率
- [ ] 支持 PDF / Word
- [ ] Docker 一键部署



## 实验记录

### 实验 1：切块大小对检索的影响

| 配置 | 块数 | 检索关键词覆盖率@3 | 回答关键词覆盖率 |
|---|---|---|---|
| chunk_size=300, overlap=60 | 5 | 93.8% | 87.5% |
| chunk_size=200, overlap=40 | 7 | 93.8% | 79.2% |

评测日期：2026-12-15；共 8 个问题，使用当前代码和 `data/vectordb.md` 重跑。检索关键词覆盖率两组都是 93.8%；回答关键词覆盖率会受到切块和模型生成措辞影响，不能单独代表回答质量。

### 失败案例分析

- 「小团队应该选哪个向量数据库」：检索只命中了 Chroma 的块，漏掉 Qdrant
- 原因：纯向量检索对专有名词不敏感，选型建议段落语义被稀释，排在第 4 名之后
- 「Chroma 适合什么规模」「核心作用是什么」为指标误判：回答正确，但用词与关键词不同（如"找到" vs "检索"）

### 后续优化方向

- 混合检索：向量检索 + BM25 关键词检索融合
- Rerank：先召回 Top-10，再用交叉编码器精排


## 界面

![API 文档](docs/api.png)



