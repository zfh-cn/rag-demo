"""FastAPI 接口层：把 RAG 核心逻辑暴露为 HTTP 服务"""
import logging
import os
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

import rag_core

DOC_PATH = os.getenv("DOC_PATH", "data/sample.txt")
state = {}
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app):
    print(f"[启动] 正在加载文档: {DOC_PATH}", flush=True)
    collection, chunks = rag_core.build_index(DOC_PATH)
    state["collection"] = collection
    state["chunks"] = chunks
    print(f"[启动] 索引完成，共 {len(chunks)} 块", flush=True)
    yield
    state.clear()


app = FastAPI(
    title="RAG 知识库问答 API",
    description="基于 Ollama + Chroma 的本地 RAG 服务",
    version="0.1.0",
    lifespan=lifespan,
)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=4000, description="用户问题")
    top_k: int = Field(3, ge=1, le=10, description="检索片段数量")


class Source(BaseModel):
    chunk_id: int
    text: str
    source: str | None = None
    distance: float | None = None


class AskResponse(BaseModel):
    answer: str
    sources: list[Source]
    elapsed_seconds: float


@app.get("/health")
def health():
    ready = state.get("collection") is not None
    return {"status": "ok" if ready else "starting", "chunks": len(state.get("chunks", []))}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    if not req.question.strip():
        raise HTTPException(status_code=422, detail="question 不能为空")
    collection = state.get("collection")
    chunks = state.get("chunks")
    if collection is None:
        raise HTTPException(status_code=503, detail="索引尚未就绪，请稍后重试")

    t = time.time()
    try:
        answer, sources = rag_core.ask(collection, chunks, req.question, req.top_k)
    except Exception as e:
        logger.exception("RAG 检索或生成失败")
        raise HTTPException(
            status_code=502,
            detail="检索或生成失败，请检查 Ollama 服务和模型状态",
        ) from e

    return AskResponse(
        answer=answer,
        sources=sources,
        elapsed_seconds=round(time.time() - t, 2),
    )
