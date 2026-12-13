"""最小可运行的 RAG 演示：检索 + 生成"""
import requests
import chromadb

OLLAMA = "http://localhost:11434"
EMBED_MODEL = "bge-m3"
CHAT_MODEL = "qwen2.5:7b"


def embed(texts: list[str]) -> list[list[float]]:
    """调用本地 embedding 模型，把文本转成向量"""
    r = requests.post(f"{OLLAMA}/api/embed",
                      json={"model": EMBED_MODEL, "input": texts}, timeout=120)
    r.raise_for_status()
    return r.json()["embeddings"]


def chat(prompt: str) -> str:
    """调用本地对话模型"""
    r = requests.post(f"{OLLAMA}/api/generate",
                      json={"model": CHAT_MODEL, "prompt": prompt, "stream": False},
                      timeout=300)
    r.raise_for_status()
    return r.json()["response"]


DOCS = [
    "RAG 是检索增强生成的缩写。它先从知识库中检索与问题相关的片段，再把这些片段作为上下文交给大模型回答。",
    "向量数据库用于存储文本的嵌入向量，支持按相似度检索。",
    "Chroma 是一个轻量级的开源向量数据库，支持本地持久化和元数据过滤。",
    "Ollama 可以在本地运行大语言模型，并提供 HTTP API 接口。",
    "嵌入向量是把文本映射到高维空间后的数值表示，语义相近的文本向量距离更近。",
]

print("正在向量化知识库...")
client = chromadb.EphemeralClient()
collection = client.get_or_create_collection("demo")
collection.add(
    ids=[str(i) for i in range(len(DOCS))],
    documents=DOCS,
    embeddings=embed(DOCS),
)
print(f"已索引 {len(DOCS)} 条文档\n")

question = "Chroma 是什么？支持什么功能？"
print(f"问题：{question}\n")

q_vec = embed([question])[0]
result = collection.query(query_embeddings=[q_vec], n_results=2)
context = "\n".join(result["documents"][0])

print("=== 检索到的片段 ===")
print(context)
print()

prompt = f"""你是一个严谨的助手。请只根据下面提供的资料回答问题。
如果资料中没有相关信息，直接回答"资料中没有相关信息"，不要编造。

资料：
{context}

问题：{question}
"""

print("=== 模型回答 ===")
print(chat(prompt))
