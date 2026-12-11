
from backend.llm.llm_client import generate_response
from backend.llm.prompt_template import build_prompt


def generate_chatbot_response(user_query, product_context):
    """
    Generate a conversational product recommendation
    response using Gemini and retrieved product context.

    Args:
        user_query (str): User's question.
        product_context (str): Retrieved product information.

    Returns:
        str: Gemini-generated chatbot response.
    """

    try:
        # Step 1: Build the complete prompt
        prompt = build_prompt(
            user_query=user_query,
            product_context=product_context
        )

        # Step 2: Send prompt to Gemini
        response = generate_response(prompt)

        # Step 3: Validate generated response
        if not response:
            return "Sorry, I couldn't generate a response. Please try again."

        return response

    except Exception as error:
        print(f"Response Generation Error: {error}")
        return "Sorry, something went wrong while generating the response."


if __name__ == "__main__":

    test_query = "Which Bluetooth speakers have the highest ratings?"

    test_context = """
    Product 1:
    Product Name: OontZ Angle 3 Plus
    Average Rating: 4.5
    Number of Ratings: 8319
    Brand: Cambridge Soundworks
    """

    print("\nGenerating chatbot response...\n")

    result = generate_chatbot_response(
        user_query=test_query,
        product_context=test_context
    )

    print("Chatbot Response:\n")
    print(result)
