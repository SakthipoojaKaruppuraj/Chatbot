
from backend.llm.llm_client import generate_response
from backend.llm.prompt_template import build_prompt
from backend.llm.comparison_engine import ProductComparisonEngine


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

        # Step 2: Build prompt with product comparison results
        enhanced_context = (
            product_context + comparison_data
        )

        prompt = build_prompt(
            user_query=user_query,
            product_context=enhanced_context,
            conversation_history=conversation_history
        )

        # Step 3: Generate response using Gemini
        response = generate_response(prompt)

        # Step 4: Validate response
        if not response:
            return "Sorry, I couldn't generate a response. Please try again."

        return response

    except Exception as error:

        print(f"Response Generation Error: {error}")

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
