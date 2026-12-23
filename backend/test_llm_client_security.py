
import unittest
from unittest.mock import patch, MagicMock
from io import StringIO

from backend.llm import llm_client


class TestLLMClientSecurity(unittest.TestCase):

    def setUp(self):
        self.prompt = "Suggest the best laptops under 50000."

    @patch("backend.llm.llm_client.client.models.generate_content")
    def test_security_instructions_are_prepended(self, mock_generate):
        mock_generate.return_value = MagicMock(
            text='{"response": "Laptop recommendations"}'
        )

        result = llm_client.generate_response(self.prompt)

        sent_prompt = mock_generate.call_args.kwargs["contents"]

        self.assertTrue(
            sent_prompt.startswith(llm_client.SECURITY_INSTRUCTIONS)
        )
        self.assertIn(self.prompt, sent_prompt)
        self.assertIn("APPLICATION PROMPT", sent_prompt)
        self.assertEqual(
            result,
            '{"response": "Laptop recommendations"}'
        )

    @patch("backend.llm.llm_client.client.models.generate_content")
    def test_security_instructions_are_present_for_every_request(
        self, mock_generate
    ):
        mock_generate.return_value = MagicMock(text='{"status": "ok"}')

        llm_client.generate_response("First request")
        llm_client.generate_response("Second request")

        self.assertEqual(mock_generate.call_count, 2)

        for call in mock_generate.call_args_list:
            sent_prompt = call.kwargs["contents"]

            self.assertIn(
                llm_client.SECURITY_INSTRUCTIONS,
                sent_prompt
            )

    @patch("backend.llm.llm_client.client.models.generate_content")
    def test_correct_gemini_model_is_used(self, mock_generate):
        mock_generate.return_value = MagicMock(text="Success")

        llm_client.generate_response(self.prompt)

        self.assertEqual(
            mock_generate.call_args.kwargs["model"],
            "gemini-3.5-flash-lite"
        )

    @patch("backend.llm.llm_client.client.models.generate_content")
    def test_temperature_is_zero(self, mock_generate):
        mock_generate.return_value = MagicMock(text="Success")

        llm_client.generate_response(self.prompt)

        config = mock_generate.call_args.kwargs["config"]

        self.assertEqual(config["temperature"], 0)

    @patch("backend.llm.llm_client.client.models.generate_content")
    def test_json_response_format_is_enabled(self, mock_generate):
        mock_generate.return_value = MagicMock(text="{}")

        llm_client.generate_response(self.prompt)

        config = mock_generate.call_args.kwargs["config"]

        self.assertEqual(
            config["response_mime_type"],
            "application/json"
        )

    @patch("backend.llm.llm_client.client.models.generate_content")
    def test_successful_response_returns_text(self, mock_generate):
        expected = '{"recommendations": ["Laptop A"]}'

        mock_generate.return_value = MagicMock(text=expected)

        result = llm_client.generate_response(self.prompt)

        self.assertEqual(result, expected)
        mock_generate.assert_called_once()

    def test_empty_prompt_raises_value_error(self):
        with self.assertRaises(ValueError):
            llm_client.generate_response("")

    def test_whitespace_prompt_raises_value_error(self):
        with self.assertRaises(ValueError):
            llm_client.generate_response("   ")

    def test_non_string_prompt_raises_value_error(self):
        invalid_prompts = [None, 123, [], {}]

        for prompt in invalid_prompts:
            with self.subTest(prompt=prompt):
                with self.assertRaises(ValueError):
                    llm_client.generate_response(prompt)

    @patch("backend.llm.llm_client.time.sleep")
    @patch("backend.llm.llm_client.client.models.generate_content")
    def test_api_failure_retries_three_times(
        self, mock_generate, mock_sleep
    ):
        mock_generate.side_effect = RuntimeError("Temporary API failure")

        result = llm_client.generate_response(self.prompt)

        self.assertIsNone(result)
        self.assertEqual(mock_generate.call_count, 3)
        self.assertEqual(mock_sleep.call_count, 2)

    @patch("backend.llm.llm_client.time.sleep")
    @patch("backend.llm.llm_client.client.models.generate_content")
    def test_retry_delays_are_two_and_four_seconds(
        self, mock_generate, mock_sleep
    ):
        mock_generate.side_effect = RuntimeError("Temporary failure")

        llm_client.generate_response(self.prompt)

        self.assertEqual(
            [call.args[0] for call in mock_sleep.call_args_list],
            [2, 4]
        )

    @patch("backend.llm.llm_client.time.sleep")
    @patch("backend.llm.llm_client.client.models.generate_content")
    def test_success_after_retry_returns_response(
        self, mock_generate, mock_sleep
    ):
        mock_generate.side_effect = [
            RuntimeError("Temporary failure"),
            MagicMock(text='{"status": "success"}')
        ]

        result = llm_client.generate_response(self.prompt)

        self.assertEqual(result, '{"status": "success"}')
        self.assertEqual(mock_generate.call_count, 2)
        self.assertEqual(mock_sleep.call_count, 1)

    @patch("backend.llm.llm_client.time.sleep")
    @patch("backend.llm.llm_client.client.models.generate_content")
    def test_exception_details_are_not_exposed_in_logs(
        self, mock_generate, mock_sleep
    ):
        sensitive_error = (
            "API request failed with secret_key=TEST_SECRET_123"
        )

        mock_generate.side_effect = RuntimeError(sensitive_error)

        captured_output = StringIO()

        with patch("sys.stdout", captured_output):
            result = llm_client.generate_response(self.prompt)

        self.assertIsNone(result)

        self.assertNotIn(
            "TEST_SECRET_123",
            captured_output.getvalue()
        )


if __name__ == "__main__":
    unittest.main()

