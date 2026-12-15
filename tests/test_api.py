import unittest
from unittest.mock import patch

from fastapi import HTTPException
from pydantic import ValidationError

import api


class ApiTests(unittest.TestCase):
    def test_question_validation(self):
        with self.assertRaises(ValidationError):
            api.AskRequest(question="x" * 4001)

        with self.assertRaises(HTTPException) as raised:
            api.ask(api.AskRequest(question="   "))
        self.assertEqual(raised.exception.status_code, 422)

    def test_response_includes_source_metadata(self):
        previous_state = api.state.copy()
        api.state.update({"collection": object(), "chunks": ["indexed text"]})
        sources = [
            {
                "chunk_id": 0,
                "text": "source text",
                "source": "data/sample.txt",
                "distance": 0.25,
            }
        ]
        try:
            with patch.object(api.rag_core, "ask", return_value=("answer", sources)):
                response = api.ask(api.AskRequest(question="question", top_k=1))
        finally:
            api.state.clear()
            api.state.update(previous_state)

        self.assertEqual(response.answer, "answer")
        self.assertEqual(response.sources[0].source, "data/sample.txt")
        self.assertEqual(response.sources[0].distance, 0.25)

    def test_api_hides_internal_error_details(self):
        previous_state = api.state.copy()
        api.state.update({"collection": object(), "chunks": ["indexed text"]})
        try:
            with patch.object(api.rag_core, "ask", side_effect=RuntimeError("private detail")):
                with patch.object(api.logger, "exception"):
                    with self.assertRaises(HTTPException) as raised:
                        api.ask(api.AskRequest(question="question"))
        finally:
            api.state.clear()
            api.state.update(previous_state)

        self.assertEqual(raised.exception.status_code, 502)
        self.assertNotIn("private detail", raised.exception.detail)


if __name__ == "__main__":
    unittest.main()
