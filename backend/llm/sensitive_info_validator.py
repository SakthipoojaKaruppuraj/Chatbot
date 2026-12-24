
import re


# These patterns detect recognizable credential formats.
# They do not perform semantic query classification.

SENSITIVE_PATTERNS = {
    "private_key": re.compile(
        r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"
    ),
    "jwt": re.compile(
        r"\beyJ[A-Za-z0-9_-]{5,}\."
        r"[A-Za-z0-9_-]{5,}\."
        r"[A-Za-z0-9_-]{5,}\b"
    ),
    "api_key_assignment": re.compile(
        r"""(?i)\b(?:api[_-]?key|access[_-]?token|secret[_-]?key)"""
        r"""\s*[:=]\s*["']?[A-Za-z0-9_\-./+=]{12,}"""
    ),
    "password_assignment": re.compile(
        r"""(?i)\b(?:password|passwd|client_secret)"""
        r"""\s*[:=]\s*["']?\S{8,}"""
    ),
}


def detect_sensitive_information(text: str) -> list[str]:
    """
    Detect recognizable secrets in generated response text.

    Returns category names only. Never returns matched secret values.
    """

    if not isinstance(text, str):
        raise ValueError("Output must be a string.")

    detected_categories = []

    for category, pattern in SENSITIVE_PATTERNS.items():
        if pattern.search(text):
            detected_categories.append(category)

    return detected_categories


def validate_sensitive_information(text: str) -> str:
    """
    Reject generated responses containing recognizable credentials.

    Raises ValueError when sensitive information is detected.
    """

    detected_categories = detect_sensitive_information(text)

    if detected_categories:
        raise ValueError(
            "Sensitive information detected: "
            + ", ".join(detected_categories)
        )

    return text
