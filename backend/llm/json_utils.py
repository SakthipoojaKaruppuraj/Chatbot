def strip_json_code_fences(raw_response: str) -> str:
    """
    Strip surrounding Markdown JSON code fences when present while preserving
    raw content semantics for strict JSON/Pydantic validation.
    """
    if not isinstance(raw_response, str):
        raise ValueError("Response must be a string.")

    cleaned = raw_response.strip()

    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if len(lines) >= 2 and lines[-1].strip() == "```":
            cleaned = "\n".join(lines[1:-1]).strip()

    return cleaned
