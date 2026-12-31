import time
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


def _run_timed_validator(name: str, fn, predicate):
    start_time = time.perf_counter()
    try:
        result = fn()
    except Exception as error:
        duration_ms = (time.perf_counter() - start_time) * 1000
        logger.warning(
            "Performance | stage=response_validator | validator=%s | duration_ms=%.2f | status=FAILURE | error=%s",
            name,
            duration_ms,
            type(error).__name__,
        )
        raise

    duration_ms = (time.perf_counter() - start_time) * 1000
    passed = bool(predicate(result))
    log_fn = logger.info if passed else logger.warning
    log_fn(
        "Performance | stage=response_validator | validator=%s | duration_ms=%.2f | status=%s",
        name,
        duration_ms,
        "SUCCESS" if passed else "FAILURE",
    )
    return result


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

    total_start = time.perf_counter()

    try:

        # Step 1: Calculate comparison metrics when products are available
        comparison_data = ""
        comparison_start = time.perf_counter()

        if products:
            comparison_results = comparison_engine.compare_products(
                products
            )

            comparison_data = (
                "\n\nOBJECTIVE PRODUCT COMPARISON RESULTS:\n"
                f"{comparison_results}\n"
            )
            logger.info(
                "Performance | stage=response_comparison_calculation | duration_ms=%.2f | status=SUCCESS | products=%d",
                (time.perf_counter() - comparison_start) * 1000,
                len(products),
            )
        else:
            logger.info(
                "Performance | stage=response_comparison_calculation | duration_ms=0.00 | status=SKIPPED | products=0"
            )

        # Step 2: Build prompt
        prompt_start = time.perf_counter()
        enhanced_context = product_context + comparison_data

        prompt = build_prompt(
            user_query=user_query,
            product_context=enhanced_context,
            conversation_history=conversation_history
        )
        logger.info(
            "Performance | stage=response_prompt_construction | duration_ms=%.2f | status=SUCCESS | prompt_chars=%d",
            (time.perf_counter() - prompt_start) * 1000,
            len(prompt),
        )

        # Step 3: Generate response using Gemini
        gemini_start = time.perf_counter()
        raw_response = generate_response(prompt)
        gemini_ms = (time.perf_counter() - gemini_start) * 1000

        if not raw_response:
            logger.warning(
                "Performance | stage=response_gemini_generation | duration_ms=%.2f | status=FAILURE",
                gemini_ms,
            )
            logger.warning(
                "Performance | stage=response_generation_total | duration_ms=%.2f | status=FAILURE | failed_stage=response_gemini_generation",
                (time.perf_counter() - total_start) * 1000,
            )
            return _FAIL_CLOSED_MESSAGE

        logger.info(
            "Performance | stage=response_gemini_generation | duration_ms=%.2f | status=SUCCESS | response_chars=%d",
            gemini_ms,
            len(raw_response),
        )

        # Step 4: Validate Gemini's structured output
        output_val_start = time.perf_counter()
        try:
            validated_response = validate_llm_output(raw_response)

        except (ValidationError, ValueError, TypeError) as error:
            output_val_ms = (time.perf_counter() - output_val_start) * 1000
            logger.warning(
                "[OUTPUT VALIDATION] Gemini response rejected: %s",
                type(error).__name__,
            )
            logger.warning(
                "Performance | stage=response_output_validation | duration_ms=%.2f | status=FAILURE | error=%s",
                output_val_ms,
                type(error).__name__,
            )
            logger.warning(
                "Performance | stage=response_generation_total | duration_ms=%.2f | status=FAILURE | failed_stage=response_output_validation",
                (time.perf_counter() - total_start) * 1000,
            )
            return _FAIL_CLOSED_MESSAGE

        logger.info(
            "Performance | stage=response_output_validation | duration_ms=%.2f | status=SUCCESS",
            (time.perf_counter() - output_val_start) * 1000,
        )

        # Step 5: Reject recognizable sensitive information locally before external checks
        sensitive_start = time.perf_counter()
        try:
            validated_response = validate_sensitive_information(
                validated_response
            )

        except ValueError:
            sensitive_ms = (time.perf_counter() - sensitive_start) * 1000
            logger.warning("[SENSITIVE INFORMATION] Response rejected.")
            logger.warning(
                "Performance | stage=response_sensitive_info_validation | duration_ms=%.2f | status=FAILURE",
                sensitive_ms,
            )
            logger.warning(
                "Performance | stage=response_generation_total | duration_ms=%.2f | status=FAILURE | failed_stage=response_sensitive_info_validation",
                (time.perf_counter() - total_start) * 1000,
            )
            return _FAIL_CLOSED_MESSAGE

        logger.info(
            "Performance | stage=response_sensitive_info_validation | duration_ms=%.2f | status=SUCCESS",
            (time.perf_counter() - sensitive_start) * 1000,
        )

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

        parallel_start = time.perf_counter()
        with ThreadPoolExecutor(max_workers=4) as executor:
            futures = {
                name: (
                    executor.submit(_run_timed_validator, name, fn, predicate),
                    predicate,
                )
                for name, (fn, predicate) in checks.items()
            }

            all_passed = True
            failed_name = None
            for name, (future, predicate) in futures.items():
                try:
                    result = future.result()
                except Exception as error:
                    logger.warning(
                        "[%s] Verification failed: %s",
                        name,
                        type(error).__name__,
                    )
                    all_passed = False
                    failed_name = failed_name or name
                    continue

                if not predicate(result):
                    logger.warning("[%s] Response rejected by validator.", name)
                    all_passed = False
                    failed_name = failed_name or name

        parallel_ms = (time.perf_counter() - parallel_start) * 1000
        if not all_passed:
            logger.warning(
                "Performance | stage=response_parallel_validators | duration_ms=%.2f | status=FAILURE | failed_validator=%s",
                parallel_ms,
                failed_name,
            )
            logger.warning(
                "Performance | stage=response_generation_total | duration_ms=%.2f | status=FAILURE | failed_stage=response_parallel_validators",
                (time.perf_counter() - total_start) * 1000,
            )
            return _FAIL_CLOSED_MESSAGE

        logger.info(
            "Performance | stage=response_parallel_validators | duration_ms=%.2f | status=SUCCESS | validators=4",
            parallel_ms,
        )
        logger.info(
            "Performance | stage=response_generation_total | duration_ms=%.2f | status=SUCCESS | answer_chars=%d",
            (time.perf_counter() - total_start) * 1000,
            len(validated_response),
        )
        return validated_response

    except Exception as error:
        logger.error("Response Generation Error (%s)", type(error).__name__)
        logger.error(
            "Performance | stage=response_generation_total | duration_ms=%.2f | status=ERROR | error=%s",
            (time.perf_counter() - total_start) * 1000,
            type(error).__name__,
        )
        return "Sorry, something went wrong while generating the response."
