"""RAG v2: 从真实文件加载 -> 切块 -> 向量化 -> 检索 -> 回答"""
import json
import sys
import time
from pathlib import Path

import chromadb
import requests

OLLAMA = "http://localhost:11434"
EMBED_MODEL = "bge-m3"
CHAT_MODEL = "qwen2.5:7b"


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
    """流式生成，边生成边打印"""
    r = requests.post(f"{OLLAMA}/api/generate",
                      json={"model": CHAT_MODEL, "prompt": prompt, "stream": True},
                      stream=True, timeout=600)
    r.raise_for_status()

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
    print(f"文件 {path} -> 切成 {len(chunks)} 块", flush=True)

    print("正在向量化文档...", flush=True)
    client = chromadb.EphemeralClient()
    collection = client.get_or_create_collection("docs")
    collection.add(
        ids=[str(i) for i in range(len(chunks))],
        documents=chunks,
        embeddings=embed(chunks),
    )
    print("索引完成", flush=True)
    return collection, chunks


def ask(collection, chunks, question, n=3):
    n = min(n, len(chunks))

    print("[1/3] 向量化问题...", flush=True)
    q_vec = embed([question])[0]

    print("[2/3] 检索相关片段...", flush=True)
    result = collection.query(query_embeddings=[q_vec], n_results=n)
    hit_ids = [int(i) for i in result["ids"][0]]
    context = "\n\n".join(result["documents"][0])

    print("\n=== 检索到的片段 ===", flush=True)
    for idx in hit_ids:
        print(f"[块 {idx}] {chunks[idx][:80]}...", flush=True)

    prompt = f"""你是一个严谨的助手。请只根据下面提供的资料回答问题。
如果资料中没有相关信息，直接回答"资料中没有相关信息"，不要编造。

资料：
{context}

问题：{question}
"""

    print("\n[3/3] 生成回答...\n", flush=True)
    print("=== 模型回答 ===", flush=True)
    t = time.time()
    answer = chat(prompt)
    print(f"\n[耗时 {time.time() - t:.1f} 秒]", flush=True)

    if not answer.strip():
        print("[警告] 模型返回了空回答，可能触发了内容过滤或模型异常", flush=True)
    return answer


def main():
    args = sys.argv[1:]
    path = args[0] if args else "data/sample.txt"
    one_shot = args[1] if len(args) > 1 else None

    collection, chunks = build_index(path)

    if one_shot:
        ask(collection, chunks, one_shot)
        return

    while True:
        question = input("\n请输入问题（直接回车退出）: ").strip()
        if not question:
            break
        ask(collection, chunks, question)


if __name__ == "__main__":
    main()
