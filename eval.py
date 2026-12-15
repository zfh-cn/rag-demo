"""快速评测 Top-K 检索与回答的关键词覆盖率。"""

import json
import sys
from pathlib import Path

import rag_core

DOC_PATH = sys.argv[1] if len(sys.argv) > 1 else "data/vectordb.md"
EVAL_PATH = "eval_set.json"
TOP_K = 3


def coverage(text, keywords):
    if not keywords:
        return 1.0
    return sum(1 for k in keywords if k in text) / len(keywords)


def main():
    print(f"加载文档: {DOC_PATH}", flush=True)
    collection, chunks = rag_core.build_index(DOC_PATH, persist_dir="chroma_db_eval")
    print(f"索引块数: {len(chunks)}\n", flush=True)

    cases = json.loads(Path(EVAL_PATH).read_text(encoding="utf-8-sig"))
    if not cases:
        raise ValueError(f"评测集为空: {EVAL_PATH}")
    rows = []

    for i, case in enumerate(cases, 1):
        q = case["question"]
        kws = case["keywords"]

        answer, sources = rag_core.ask(collection, chunks, q, TOP_K)
        context = "\n".join(source["text"] for source in sources)

        r = coverage(context, kws)
        a = coverage(answer, kws)
        rows.append(
            {
                "question": q,
                "retrieval_keyword_coverage": r,
                "answer_keyword_coverage": a,
            }
        )
        print(
            f"[{i}/{len(cases)}] 检索关键词覆盖率 {r:.0%} | "
            f"回答关键词覆盖率 {a:.0%}  {q}",
            flush=True,
        )

    avg_r = sum(x["retrieval_keyword_coverage"] for x in rows) / len(rows)
    avg_a = sum(x["answer_keyword_coverage"] for x in rows) / len(rows)

    print(f"\n{'=' * 50}")
    print(f"检索关键词覆盖率 (Top-{TOP_K}): {avg_r:.1%}")
    print(f"回答关键词覆盖率:                 {avg_a:.1%}")
    print(f"{'=' * 50}")

    report = {
        "top_k": TOP_K,
        "retrieval_keyword_coverage": round(avg_r, 4),
        "answer_keyword_coverage": round(avg_a, 4),
        "details": rows,
    }
    Path("eval_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("报告已保存: eval_report.json", flush=True)


if __name__ == "__main__":
    main()
