
from .prompt_template import build_prompt, SYSTEM_PROMPT


def __getattr__(name):

    if name == "generate_response":
        from .llm_client import generate_response
        return generate_response

    if name == "generate_chatbot_response":
        from .response_generator import generate_chatbot_response
        return generate_chatbot_response

    raise AttributeError(
        f"module 'backend.llm' has no attribute '{name}'"
    )


__all__ = [
    "build_prompt",
    "SYSTEM_PROMPT",
    "generate_response",
    "generate_chatbot_response"
]
