import rag_core

c, ch = rag_core.build_index("data/vectordb.md", persist_dir="chroma_db_eval")

questions = [
    "Chroma 适合什么规模的应用？",
    "小团队应该选哪个向量数据库？",
    "向量数据库的核心作用是什么？",
]

for q in questions:
    a, src = rag_core.ask(c, ch, q, 3)
    print("问题:", q)
    print("回答:", a)
    print("引用块:", [s["chunk_id"] for s in src])
    print("-" * 60)
