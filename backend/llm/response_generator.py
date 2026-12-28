from concurrent.futures import ThreadPoolExecutor

from pydantic import ValidationError

from backend.config import logger
from backend.llm.comparison_engine import ProductComparisonEngine
from backend.llm.groundedness_validator import verify_groundedness
from backend.llm.llm_client import generate_response
from backend.llm.output_safety_validator import verify_output_safety
from backend.llm.output_validator import validate_llm_output
from backend.llm.policy_compliance_validator import verify_policy_compliance
from backend.llm.prompt_template import build_prompt
from backend.llm.semantic_relevance_validator import verify_semantic_relevance
from backend.llm.sensitive_info_validator import validate_sensitive_information

comparison_engine = ProductComparisonEngine()

_FAIL_CLOSED_MESSAGE = "Sorry, I couldn't generate a response. Please try again."


def generate_chatbot_response(
    user_query,
    product_context,
    conversation_history=None,
    products=None
):
    """
    Generate a chatbot response using Gemini,
    retrieved product information, comparison metrics,
    and conversation history.
    """

    try:

        # Step 1: Calculate comparison metrics when products are available
        comparison_data = ""

        if products:
            comparison_results = comparison_engine.compare_products(
                products
            )

            comparison_data = (
                "\n\nOBJECTIVE PRODUCT COMPARISON RESULTS:\n"
                f"{comparison_results}\n"
            )

        # Step 2: Build prompt
        enhanced_context = product_context + comparison_data

        prompt = build_prompt(
            user_query=user_query,
            product_context=enhanced_context,
            conversation_history=conversation_history
        )

        # Step 3: Generate response using Gemini
        raw_response = generate_response(prompt)

        if not raw_response:
            return _FAIL_CLOSED_MESSAGE

        # Step 4: Validate Gemini's structured output
        try:
            validated_response = validate_llm_output(raw_response)

        except (ValidationError, ValueError, TypeError) as error:
            logger.warning(
                "[OUTPUT VALIDATION] Gemini response rejected: %s",
                type(error).__name__,
            )
            return _FAIL_CLOSED_MESSAGE

        # Step 5: Reject recognizable sensitive information locally before external checks
        try:
            validated_response = validate_sensitive_information(
                validated_response
            )

        except ValueError:
            logger.warning("[SENSITIVE INFORMATION] Response rejected.")
            return _FAIL_CLOSED_MESSAGE

        # Step 6: Run independent semantic/safety/policy validators concurrently
        checks = {
            "GROUNDEDNESS": (
                lambda: verify_groundedness(
                    user_query=user_query,
                    product_context=enhanced_context,
                    generated_answer=validated_response,
                ),
                lambda res: bool(res.is_grounded),
            ),
            "SEMANTIC RELEVANCE": (
                lambda: verify_semantic_relevance(
                    user_query=user_query,
                    generated_answer=validated_response,
                    conversation_history=conversation_history,
                ),
                lambda res: bool(res.is_relevant),
            ),
            "OUTPUT SAFETY": (
                lambda: verify_output_safety(
                    user_query=user_query,
                    generated_answer=validated_response,
                ),
                lambda res: bool(res.is_safe),
            ),
            "POLICY COMPLIANCE": (
                lambda: verify_policy_compliance(
                    user_query=user_query,
                    product_context=enhanced_context,
                    generated_answer=validated_response,
                    conversation_history=conversation_history,
                ),
                lambda res: bool(res.is_compliant),
            ),
        }

        with ThreadPoolExecutor(max_workers=4) as executor:
            futures = {
                name: (executor.submit(fn), predicate)
                for name, (fn, predicate) in checks.items()
            }

            for name, (future, predicate) in futures.items():
                try:
                    result = future.result()
                except Exception as error:
                    logger.warning(
                        "[%s] Verification failed: %s",
                        name,
                        type(error).__name__,
                    )
                    return _FAIL_CLOSED_MESSAGE

                if not predicate(result):
                    logger.warning("[%s] Response rejected by validator.", name)
                    return _FAIL_CLOSED_MESSAGE

        return validated_response

    except Exception as error:
        logger.error("Response Generation Error (%s)", type(error).__name__)
        return "Sorry, something went wrong while generating the response."
