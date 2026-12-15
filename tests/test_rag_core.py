import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

import rag_core


class MemoryCollection:
    def __init__(self):
        self.metadata = None
        self.records = {}

    def count(self):
        return len(self.records)

    def get(self):
        return {"ids": list(self.records)}

    def delete(self, ids):
        for item_id in ids:
            self.records.pop(item_id, None)

    def add(self, ids, documents, embeddings, metadatas):
        for item_id, document, metadata in zip(ids, documents, metadatas):
            self.records[item_id] = {"document": document, "metadata": metadata}

    def modify(self, metadata):
        self.metadata = metadata

    def query(self, n_results, **kwargs):
        selected = list(self.records.items())[:n_results]
        return {
            "ids": [[item_id for item_id, _ in selected]],
            "documents": [[record["document"] for _, record in selected]],
            "metadatas": [[record["metadata"] for _, record in selected]],
            "distances": [[float(i) / 10 for i, _ in enumerate(selected)]],
        }


class ChunkingTests(unittest.TestCase):
    def test_splits_common_chinese_and_english_sentence_boundaries(self):
        text = "标题\n\n第一句。第二句！English sentence. Next sentence?\n\n新段落"

        chunks = rag_core.chunk_text(text, chunk_size=200, overlap=30)

        combined = " ".join(chunks)
        for expected in ("第一句。", "第二句！", "English sentence.", "Next sentence?", "新段落"):
            with self.subTest(expected=expected):
                self.assertIn(expected, combined)

    def test_long_unbroken_segment_respects_chunk_size(self):
        chunks = rag_core.chunk_text("词" * 250, chunk_size=80, overlap=15)

        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(0 < len(chunk) <= 80 for chunk in chunks))

    def test_rejects_invalid_chunk_settings(self):
        with self.assertRaises(ValueError):
            rag_core.chunk_text("文本", chunk_size=0, overlap=0)
        with self.assertRaises(ValueError):
            rag_core.chunk_text("文本", chunk_size=10, overlap=10)


class IndexTests(unittest.TestCase):
    def test_fingerprint_changes_with_index_settings(self):
        source = Path(tempfile.gettempdir()) / "rag-fingerprint-source.txt"
        base = rag_core._index_fingerprint("content", source, 100, 20)

        self.assertNotEqual(base, rag_core._index_fingerprint("content", source, 101, 20))
        with patch.object(rag_core, "EMBED_MODEL", rag_core.EMBED_MODEL + "-test"):
            self.assertNotEqual(base, rag_core._index_fingerprint("content", source, 100, 20))

    def test_persistent_index_reuse_rebuild_and_sources(self):
        with tempfile.TemporaryDirectory(prefix="rag-demo-test-") as temp_dir:
            root = Path(temp_dir)
            source = root / "notes.txt"
            source.write_text(
                "Chroma 适合中小规模应用，并支持本地持久化。\n\n"
                "Qdrant 支持过滤和混合检索。",
                encoding="utf-8",
            )
            persist_dir = str(root / "chroma")
            embed_calls = []
            memory_collection = MemoryCollection()
            fake_client = Mock()
            fake_client.get_or_create_collection.return_value = memory_collection

            def fake_embed(texts, batch=32):
                embed_calls.append(list(texts))
                return [[0.1, 0.2, 0.3] for _ in texts]

            with (
                redirect_stdout(io.StringIO()),
                patch.object(rag_core.chromadb, "PersistentClient", return_value=fake_client),
                patch.object(rag_core, "embed", side_effect=fake_embed) as embed_mock,
            ):
                collection, chunks = rag_core.build_index(source, persist_dir=persist_dir)
                self.assertGreater(len(chunks), 0)
                self.assertEqual(embed_mock.call_count, 1)

                same_collection, same_chunks = rag_core.build_index(
                    source, persist_dir=persist_dir
                )
                self.assertIs(same_collection, memory_collection)
                self.assertEqual(embed_mock.call_count, 1)
                self.assertEqual(same_chunks, chunks)

                with patch.object(rag_core, "EMBED_MODEL", rag_core.EMBED_MODEL + "-test"):
                    collection, chunks = rag_core.build_index(source, persist_dir=persist_dir)
                    self.assertEqual(embed_mock.call_count, 2)

                    with patch.object(rag_core, "chat", return_value="模拟回答"):
                        answer, sources = rag_core.ask(
                            collection, chunks, "Chroma 适合什么规模？", n=2
                        )

            self.assertEqual(answer, "模拟回答")
            self.assertTrue(sources)
            self.assertTrue(all(item["text"] in chunks for item in sources))
            self.assertTrue(all(item["source"] == str(source) for item in sources))
            self.assertTrue(all(isinstance(item["distance"], float) for item in sources))
            self.assertEqual(len(embed_calls), 3)

    def test_rejects_empty_document_before_embedding(self):
        with tempfile.TemporaryDirectory(prefix="rag-demo-empty-") as temp_dir:
            source = Path(temp_dir) / "empty.txt"
            source.write_text("\n  \n", encoding="utf-8")
            with patch.object(rag_core, "embed") as embed_mock:
                with self.assertRaises(ValueError):
                    rag_core.build_index(source, persist_dir=str(Path(temp_dir) / "chroma"))
                embed_mock.assert_not_called()


if __name__ == "__main__":
    unittest.main()
