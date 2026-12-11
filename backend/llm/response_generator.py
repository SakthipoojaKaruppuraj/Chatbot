
from backend.llm.llm_client import generate_response
from backend.llm.prompt_template import build_prompt


def generate_chatbot_response(
    user_query,
    product_context,
    conversation_history=None
):
    """
    Generate a chatbot response using Gemini,
    retrieved product information, and conversation history.
    """

    try:

        # Step 1: Build prompt with conversation history
        prompt = build_prompt(
            user_query=user_query,
            product_context=product_context,
            conversation_history=conversation_history
        )

        # Step 2: Send complete prompt to Gemini
        response = generate_response(prompt)

        # Step 3: Validate generated response
        if not response:
            return "Sorry, I couldn't generate a response. Please try again."

        return response

    except Exception as error:

        print(f"Response Generation Error: {error}")

        return "Sorry, something went wrong while generating the response."


if __name__ == "__main__":

    test_query = "Which one is cheaper?"

    test_context = """
    Product Name: OontZ Angle 3 Plus
    Average Rating: 4.5
    Number of Ratings: 8319
    Price: 29.99
    """

    test_history = """
    User: Suggest some Bluetooth speakers.
    Assistant: I found OontZ Angle 3 Plus.
    """

    print("\nGenerating chatbot response...\n")

    result = generate_chatbot_response(
        user_query=test_query,
        product_context=test_context,
        conversation_history=test_history
    )

    print("\nChatbot Response:\n")
    print(result)
