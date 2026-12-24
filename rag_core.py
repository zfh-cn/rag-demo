"""RAG 核心逻辑：切块、向量化、检索、生成（不依赖任何交互界面）"""

import hashlib
import json
import os
import re
from pathlib import Path

import chromadb
import requests

OLLAMA = os.getenv("OLLAMA_HOST", "http://localhost:11434")
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")
CHAT_MODEL = os.getenv("CHAT_MODEL", "qwen2.5:7b")
PERSIST_DIR = os.getenv("CHROMA_DIR", "chroma_db")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "300"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "60"))
INDEX_VERSION = 2


def embed(texts, batch=32):
    vectors = []
    for i in range(0, len(texts), batch):
        part = texts[i : i + batch]
        r = requests.post(
            f"{OLLAMA}/api/embed", json={"model": EMBED_MODEL, "input": part}, timeout=180
        )
        r.raise_for_status()
        vectors.extend(r.json()["embeddings"])
    return vectors


def chat(prompt, stream=False):
    r = requests.post(
        f"{OLLAMA}/api/generate",
        json={"model": CHAT_MODEL, "prompt": prompt, "stream": stream},
        stream=stream,
        timeout=600,
    )
    r.raise_for_status()
    if not stream:
        return r.json()["response"]

    pieces = []
    for line in r.iter_lines():
        if not line:
            continue
        data = json.loads(line)
        piece = data.get("response", "")
        if piece:
            print(piece, end="", flush=True)
            pieces.append(piece)
        if data.get("done"):
            break
    print()
    return "".join(pieces)


def _split_long_segment(segment, chunk_size, overlap):
    """Split a long sentence while preferring a nearby word boundary."""
    pieces = []
    start = 0
    while start < len(segment):
        end = min(start + chunk_size, len(segment))
        if end < len(segment):
            boundary = max(
                segment.rfind(mark, start + chunk_size // 2, end)
                for mark in (" ", ",", "，", "、", "；", ";")
            )
            if boundary > start:
                end = boundary + 1
        piece = segment[start:end].strip()
        if piece:
            pieces.append(piece)
        if end >= len(segment):
            break
        start = max(start + 1, end - overlap)
    return pieces


def chunk_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Split paragraphs and sentences into bounded chunks with character overlap."""
    if chunk_size <= 0:
        raise ValueError("chunk_size 必须大于 0")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap 必须大于等于 0 且小于 chunk_size")

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n+", text) if p.strip()]
    segments = []
    for paragraph in paragraphs:
        paragraph = re.sub(r"[ \t]*\n[ \t]*", " ", paragraph).strip()
        sentences = re.split(r"(?<=[。！？!?；;])|(?<=\.)\s+", paragraph)
        segments.extend(s.strip() for s in sentences if s.strip())

    chunks = []
    current = ""
    for segment in segments:
        if len(segment) > chunk_size:
            if current:
                chunks.append(current)
                current = ""
            pieces = _split_long_segment(segment, chunk_size, overlap)
            chunks.extend(pieces[:-1])
            current = pieces[-1] if pieces else ""
            continue

        candidate = f"{current} {segment}".strip() if current else segment
        if len(candidate) <= chunk_size:
            current = candidate
            continue

        chunks.append(current)
        carry = current[-overlap:].strip() if overlap else ""
        available = chunk_size - len(segment) - (1 if carry else 0)
        if len(carry) > available:
            carry = carry[-max(available, 0):] if available else ""
        current = f"{carry} {segment}".strip() if carry else segment

    if current:
        chunks.append(current)
    return chunks


def _index_fingerprint(text, source, chunk_size, overlap):
    settings = {
        "content_hash": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "source": str(Path(source).resolve()),
        "embedding_model": EMBED_MODEL,
        "chunk_size": chunk_size,
        "chunk_overlap": overlap,
        "index_version": INDEX_VERSION,
    }
    payload = json.dumps(settings, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_index(path, persist_dir=None, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """构建并持久化索引；文档未变化时直接复用磁盘上的索引"""
    persist_dir = persist_dir or PERSIST_DIR
    text = Path(path).read_text(encoding="utf-8", errors="ignore")
    chunks = chunk_text(text, chunk_size=chunk_size, overlap=overlap)
    if not chunks:
        raise ValueError(f"文档没有可索引的内容: {path}")
    fingerprint = _index_fingerprint(text, path, chunk_size, overlap)

    client = chromadb.PersistentClient(path=persist_dir)
    collection = client.get_or_create_collection("docs")
    meta = collection.metadata or {}

    if (
        meta.get("index_fingerprint") == fingerprint
        and meta.get("index_version") == INDEX_VERSION
        and collection.count() == len(chunks)
    ):
        print(f"索引已是最新（{len(chunks)} 块），跳过向量化", flush=True)
        return collection, chunks

    print(f"文档有变化，重建索引（{len(chunks)} 块）...", flush=True)
    old_ids = collection.get()["ids"]
    if old_ids:
        collection.delete(ids=old_ids)

    collection.add(
        ids=[str(i) for i in range(len(chunks))],
        documents=chunks,
        embeddings=embed(chunks),
        metadatas=[
            {
                "source": str(Path(path)),
                "chunk_index": i,
                "index_fingerprint": fingerprint,
            }
            for i in range(len(chunks))
        ],
    )
    collection.modify(
        metadata={
            "index_fingerprint": fingerprint,
            "embedding_model": EMBED_MODEL,
            "chunk_size": chunk_size,
            "chunk_overlap": overlap,
            "index_version": INDEX_VERSION,
        }
    )
    print("索引已保存到磁盘", flush=True)
    return collection, chunks


def build_prompt(context, question):
    return f"""你是一个严谨的助手。请只根据下面提供的资料回答问题。
如果资料中没有相关信息，直接回答"资料中没有相关信息"，不要编造。

资料：
{context}

问题：{question}
"""


def ask(collection, chunks, question, n=3, stream=False, on_progress=None):
    if not question or not question.strip():
        raise ValueError("问题不能为空")
    if not chunks:
        raise ValueError("知识库中没有可检索的内容")
    n = min(n, len(chunks))
    if on_progress:
        on_progress("embedding")
    q_vec = embed([question])[0]
    if on_progress:
        on_progress("retrieval")
    result = collection.query(
        query_embeddings=[q_vec],
        n_results=n,
        include=["documents", "metadatas", "distances"],
    )
    ids = result.get("ids", [[]])[0]
    documents = result.get("documents", [[]])[0]
    metadatas = result.get("metadatas", [[]])[0]
    distances = result.get("distances", [[]])[0]
    sources = []
    for i, doc_id in enumerate(ids):
        metadata = metadatas[i] if i < len(metadatas) and metadatas[i] else {}
        text = documents[i] if i < len(documents) else ""
        try:
            chunk_id = int(doc_id)
        except (TypeError, ValueError):
            chunk_id = i
        source = {"chunk_id": chunk_id, "text": text}
        if metadata.get("source"):
            source["source"] = metadata["source"]
        if i < len(distances) and distances[i] is not None:
            source["distance"] = float(distances[i])
        sources.append(source)

    if on_progress:
        on_progress("sources", sources)
        on_progress("generation")
    context = "\n\n".join(source["text"] for source in sources)
    answer = chat(build_prompt(context, question), stream=stream)
    return answer, sources
