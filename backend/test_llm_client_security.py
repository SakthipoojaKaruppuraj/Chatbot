import unittest
from unittest.mock import patch, MagicMock

from backend.llm.llm_client import generate_response


class TestLLMClientSecurity(unittest.TestCase):

    @patch("backend.llm.llm_client.client.models.generate_content")
    def test_none_response_text_is_rejected(self, mock_generate):
        mock_generate.return_value = MagicMock(text=None)

        self.assertIsNone(generate_response("Test prompt"))

    @patch("backend.llm.llm_client.client.models.generate_content")
    def test_non_string_response_text_is_rejected(self, mock_generate):
        mock_generate.return_value = MagicMock(text=12345)

        self.assertIsNone(generate_response("Test prompt"))

    @patch("backend.llm.llm_client.client.models.generate_content")
    def test_valid_string_response_is_preserved(self, mock_generate):
        expected = '{"answer": "A valid response"}'
        mock_generate.return_value = MagicMock(text=expected)

        self.assertEqual(generate_response("Test prompt"), expected)


if __name__ == "__main__":
    unittest.main()
