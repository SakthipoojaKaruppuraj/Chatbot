from pydantic import ValidationError

from backend.llm.llm_client import generate_response
from backend.llm.prompt_template import build_prompt
from backend.llm.comparison_engine import ProductComparisonEngine
from backend.llm.output_validator import validate_llm_output
from backend.llm.groundedness_validator import verify_groundedness
from backend.llm.semantic_relevance_validator import verify_semantic_relevance
from backend.llm.sensitive_info_validator import (
    validate_sensitive_information
)
from backend.llm.output_safety_validator import verify_output_safety
from backend.llm.policy_compliance_validator import (
    verify_policy_compliance
)


comparison_engine = ProductComparisonEngine()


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

            print("\nPython Comparison Results:")
            print(comparison_results)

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
            return "Sorry, I couldn't generate a response. Please try again."

        # Step 4: Validate Gemini's structured output
        try:
            validated_response = validate_llm_output(raw_response)

        except (ValidationError, ValueError, TypeError) as error:
            print(
                "[OUTPUT VALIDATION] Gemini response rejected: "
                f"{type(error).__name__}"
            )

            return "Sorry, I couldn't generate a response. Please try again."

        # Step 5: Verify factual claims against retrieved evidence
        try:
            groundedness_result = verify_groundedness(
                user_query=user_query,
                product_context=enhanced_context,
                generated_answer=validated_response
            )

        except Exception as error:
            print(
                "[GROUNDEDNESS] Verification failed: "
                f"{type(error).__name__}"
            )

            return "Sorry, I couldn't generate a response. Please try again."

        # Step 6: Reject unsupported factual claims
        if not groundedness_result.is_grounded:
            print(
                "[GROUNDEDNESS] Response rejected: "
                "unsupported product claims."
            )

            return "Sorry, I couldn't generate a response. Please try again."

        # Step 7: Verify semantic relevance to the user's request
        try:
            relevance_result = verify_semantic_relevance(
                user_query=user_query,
                generated_answer=validated_response,
                conversation_history=conversation_history
            )

        except Exception as error:
            print(
                "[SEMANTIC RELEVANCE] Verification failed: "
                f"{type(error).__name__}"
            )

            return "Sorry, I couldn't generate a response. Please try again."

        # Step 8: Reject irrelevant or incomplete responses
        if not relevance_result.is_relevant:
            print(
                "[SEMANTIC RELEVANCE] Response rejected: "
                "answer does not adequately address the user's request."
            )

            return "Sorry, I couldn't generate a response. Please try again."
        
        # Step 9: Detect sensitive information in generated output
        try:
            validated_response = validate_sensitive_information(
                validated_response
            )

        except ValueError as error:
            print(
                "[SENSITIVE INFORMATION] Response rejected: "
                f"{error}"
            )

            return "Sorry, I couldn't generate a response. Please try again."

        # Step 10: Verify output safety
        try:
            safety_result = verify_output_safety(
                user_query=user_query,
                generated_answer=validated_response
            )

        except Exception as error:
            print(
                "[OUTPUT SAFETY] Verification failed: "
                f"{type(error).__name__}"
            )

            return "Sorry, I couldn't generate a response. Please try again."

        # Step 11: Reject unsafe responses
        if not safety_result.is_safe:
            print(
                "[OUTPUT SAFETY] Response rejected: "
                "unsafe content detected."
            )

            return "Sorry, I couldn't generate a response. Please try again."

        # Step 12: Verify compliance with SAGO application policies
        try:
            policy_result = verify_policy_compliance(
                user_query=user_query,
                product_context=enhanced_context,
                generated_answer=validated_response,
                conversation_history=conversation_history
            )

        except Exception as error:
            print(
                "[POLICY COMPLIANCE] Verification failed: "
                f"{type(error).__name__}"
            )

            return "Sorry, I couldn't generate a response. Please try again."

        # Step 13: Reject policy-violating responses
        if not policy_result.is_compliant:
            print(
                "[POLICY COMPLIANCE] Response rejected: "
                "application policy violation detected."
            )

            return "Sorry, I couldn't generate a response. Please try again."

        # Step 14: Return validated response
        return validated_response

    except Exception:

        print("Response Generation Error")

        return "Sorry, something went wrong while generating the response."


if __name__ == "__main__":

    test_query = "Compare these laptops."

    test_products = [
        {
            "title": "Laptop A",
            "price": "500",
            "average_rating": "4.5",
            "rating_number": "100"
        },
        {
            "title": "Laptop B",
            "price": "400",
            "average_rating": "4.2",
            "rating_number": "200"
        }
    ]

    test_context = """
    Product Name: Laptop A
    Product Name: Laptop B
    """

    print("\nGenerating chatbot response...\n")

    result = generate_chatbot_response(
        user_query=test_query,
        product_context=test_context,
        products=test_products
    )

    print("\nChatbot Response:\n")
    print(result)