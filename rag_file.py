"""命令行入口：交互与输出由本文件处理，RAG 逻辑复用 rag_core。"""

import sys
import time

import rag_core

CLI_PERSIST_DIR = f"{rag_core.PERSIST_DIR}_cli"


def _print_progress(stage, sources=None):
    if stage == "embedding":
        print("[1/3] 向量化问题...", flush=True)
    elif stage == "retrieval":
        print("[2/3] 检索相关片段...", flush=True)
    elif stage == "sources":
        print("\n=== 检索到的片段 ===", flush=True)
        for source in sources or []:
            print(
                f"[块 {source['chunk_id']}] {source['text'][:80]}...",
                flush=True,
            )
    elif stage == "generation":
        print("\n[3/3] 生成回答...\n", flush=True)
        print("=== 模型回答 ===", flush=True)


def ask(collection, chunks, question, n=3):
    started_at = time.perf_counter()
    answer, _sources = rag_core.ask(
        collection,
        chunks,
        question,
        n=n,
        stream=True,
        on_progress=_print_progress,
    )
    elapsed = time.perf_counter() - started_at
    print(f"\n[耗时 {elapsed:.1f} 秒]", flush=True)

    if not answer.strip():
        print("[警告] 模型返回了空回答，可能触发了内容过滤或模型异常", flush=True)
    return answer


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    path = args[0] if args else "data/sample.txt"
    one_shot = args[1] if len(args) > 1 else None

    print(f"正在加载文档: {path}", flush=True)
    collection, chunks = rag_core.build_index(path, persist_dir=CLI_PERSIST_DIR)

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
