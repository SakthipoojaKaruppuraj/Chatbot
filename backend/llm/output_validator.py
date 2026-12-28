from pydantic import BaseModel, ConfigDict, StrictStr, field_validator

from backend.llm.json_utils import strip_json_code_fences


class LLMOutput(BaseModel):
    """Strict schema for Gemini's internal response."""

    model_config = ConfigDict(
        strict=True,
        extra="forbid"
    )

    response: StrictStr

    @field_validator("response")
    @classmethod
    def validate_response(cls, value):
        if not value.strip():
            raise ValueError("Response cannot be empty.")

        return value


def validate_llm_output(raw_response: str) -> str:
    """
    Validate Gemini's JSON response and return its user-facing text.

    Raises a Pydantic validation error for invalid output.
    """

    validated_output = LLMOutput.model_validate_json(
        strip_json_code_fences(raw_response)
    )

    return validated_output.response