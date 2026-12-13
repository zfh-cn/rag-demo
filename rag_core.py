"""RAG 核心逻辑：切块、向量化、检索、生成（不依赖任何交互界面）"""
import os
from pathlib import Path

import chromadb
import requests

OLLAMA = os.getenv("OLLAMA_HOST", "http://localhost:11434")
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")
CHAT_MODEL = os.getenv("CHAT_MODEL", "qwen2.5:7b")


def embed(texts, batch=32):
    vectors = []
    for i in range(0, len(texts), batch):
        part = texts[i:i + batch]
        r = requests.post(f"{OLLAMA}/api/embed",
                          json={"model": EMBED_MODEL, "input": part}, timeout=180)
        r.raise_for_status()
        vectors.extend(r.json()["embeddings"])
    return vectors


def chat(prompt):
    r = requests.post(f"{OLLAMA}/api/generate",
                      json={"model": CHAT_MODEL, "prompt": prompt, "stream": False},
                      timeout=600)
    r.raise_for_status()
    return r.json()["response"]


def chunk_text(text, chunk_size=300, overlap=60):
    parts = text.replace("\n", " ").split("。")
    sentences = [p.strip() + "。" for p in parts if p.strip()]
    chunks, current = [], ""
    for sent in sentences:
        if len(current) + len(sent) > chunk_size and current:
            chunks.append(current)
            current = current[-overlap:] if overlap else ""
        current += sent
    if current.strip():
        chunks.append(current)
    return [c for c in chunks if len(c.strip()) >= 20]


def build_index(path):
    text = Path(path).read_text(encoding="utf-8", errors="ignore")
    chunks = chunk_text(text)
    client = chromadb.EphemeralClient()
    collection = client.get_or_create_collection("docs")
    collection.add(
        ids=[str(i) for i in range(len(chunks))],
        documents=chunks,
        embeddings=embed(chunks),
    )
    return collection, chunks


def build_prompt(context, question):
    return f"""你是一个严谨的助手。请只根据下面提供的资料回答问题。
如果资料中没有相关信息，直接回答"资料中没有相关信息"，不要编造。

资料：
{context}

问题：{question}
"""


def ask(collection, chunks, question, n=3):
    n = min(n, len(chunks))
    q_vec = embed([question])[0]
    result = collection.query(query_embeddings=[q_vec], n_results=n)
    hit_ids = [int(i) for i in result["ids"][0]]
    context = "\n\n".join(result["documents"][0])
    answer = chat(build_prompt(context, question))
    sources = [{"chunk_id": i, "text": chunks[i]} for i in hit_ids]
    return answer, sources
