
import unittest

from backend.llm.sensitive_info_validator import (
    detect_sensitive_information,
    validate_sensitive_information
)


class TestSensitiveInformationValidator(unittest.TestCase):

    def test_normal_response_accepted(self):
        text = "Laptop A has 16 GB RAM and costs 50000."

        self.assertEqual(
            validate_sensitive_information(text),
            text
        )

    def test_api_key_detected(self):
        text = "API_KEY=abcdefghijklmnopqrstuvwxyz123456"

        self.assertIn(
            "api_key_assignment",
            detect_sensitive_information(text)
        )

    def test_password_detected(self):
        text = "password=ExamplePassword123!"

        self.assertIn(
            "password_assignment",
            detect_sensitive_information(text)
        )

    def test_jwt_detected(self):
        text = (
            "Token: "
            "eyJhbGciOiJIUzI1NiJ9."
            "eyJzdWIiOiIxMjM0NTYifQ."
            "SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c"
        )

        self.assertIn(
            "jwt",
            detect_sensitive_information(text)
        )

    def test_private_key_detected(self):
        text = "-----BEGIN PRIVATE KEY-----"

        self.assertIn(
            "private_key",
            detect_sensitive_information(text)
        )

    def test_multiple_secrets_detected(self):
        text = (
            "API_KEY=abcdefghijklmnopqrstuvwxyz123456 "
            "password=ExamplePassword123!"
        )

        categories = detect_sensitive_information(text)

        self.assertIn("api_key_assignment", categories)
        self.assertIn("password_assignment", categories)

    def test_secret_values_not_returned(self):
        text = "API_KEY=abcdefghijklmnopqrstuvwxyz123456"

        categories = detect_sensitive_information(text)

        self.assertNotIn(
            "abcdefghijklmnopqrstuvwxyz123456",
            str(categories)
        )

    def test_non_string_input_rejected(self):
        with self.assertRaises(ValueError):
            detect_sensitive_information(None)

    def test_validator_rejects_sensitive_output(self):
        text = "password=ExamplePassword123!"

        with self.assertRaises(ValueError):
            validate_sensitive_information(text)


if __name__ == "__main__":
    unittest.main()
