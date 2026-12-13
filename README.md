# RAG 知识库问答系统

基于检索增强生成（RAG）的**本地文档问答系统**。全流程本地运行，不依赖云端 API，不需要联网。


## 功能

- 读取本地文本文件（.txt / .md）
- 按句切块并保留重叠上下文
- 使用 bge-m3 生成向量，Chroma 存储与检索
- 使用 qwen2.5:7b 基于检索结果生成回答
- 流式输出，回答逐字显示


## 架构

- 文档 -> 切块 -> bge-m3 向量化 -> Chroma 索引
- 用户提问 -> 向量化 -> 检索 Top-K -> 拼接上下文 -> qwen2.5 生成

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

## 运行示例

文件 data/sample.txt -> 切成 2 块
[1/3] 向量化问题 ...
[2/3] 检索相关片段 ...
=== 模型回答 ===
Chroma 适合中小规模的 RAG 应用。
[耗时 2.7 秒]


## 已知限制

- 仅支持纯文本，暂不支持 PDF / Word
- 向量库在内存中，每次启动需重新索引
- 单一向量召回，未做重排序（rerank）
- 尚无自动化评测


## API 接口

uvicorn api:app --host 127.0.0.1 --port 8000

启动后访问 http://127.0.0.1:8000/docs 查看自动生成的交互式文档。

### POST /ask

curl -X POST http://127.0.0.1:8000/ask -H "Content-Type: application/json" -d "{\"question\": \"Chroma 适合什么场景？\", \"top_k\": 2}"

响应：

{
  "answer": "Chroma 适合中小规模的 RAG 应用。",
  "sources": [
    {"chunk_id": 0, "text": "..."}
  ],
  "elapsed_seconds": 2.6
}

### GET /health

返回服务状态和已索引的文档块数。

### 设计说明

- 请求参数用 Pydantic 模型校验，top_k 限制在 1-10
- 响应同时返回 answer 与 sources，便于前端展示引用来源
- 索引在服务启动时构建一次，避免每次请求重复计算
## Roadmap

- [x] 文件加载与切块
- [x] 向量检索 + 流式生成
- [x] 向量库持久化
- [x] FastAPI 接口
- [x] 评测集与检索命中率
- [ ] 支持 PDF / Word
- [ ] Docker 一键部署



## 实验记录

### 实验 1：切块大小对检索的影响

| 配置 | 块数 | Recall@3 | Answer |
|---|---|---|---|
| chunk_size=300, overlap=60 | 5 | 93.8% | 79.2% |
| chunk_size=200, overlap=40 | 7 | 93.8% | 79.2% |

结论：切块大小不是当前瓶颈，分数无变化。

### 失败案例分析

- 「小团队应该选哪个向量数据库」：检索只命中了 Chroma 的块，漏掉 Qdrant
- 原因：纯向量检索对专有名词不敏感，选型建议段落语义被稀释，排在第 4 名之后
- 「Chroma 适合什么规模」「核心作用是什么」为指标误判：回答正确，但用词与关键词不同（如"找到" vs "检索"）

### 后续优化方向

- 混合检索：向量检索 + BM25 关键词检索融合
- Rerank：先召回 Top-10，再用交叉编码器精排


## 界面

![API 文档](docs/api.png)

![评测结果](docs/eval.png)
