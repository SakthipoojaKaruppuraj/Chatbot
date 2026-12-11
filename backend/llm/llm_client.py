
import os
from dotenv import load_dotenv
from google import genai
from pathlib import Path

ENV_PATH = Path(__file__).resolve().parents[1] / ".env"
load_dotenv(ENV_PATH)
# Retrieve Gemini API key
API_KEY = os.getenv("API")

if not API_KEY:
    raise ValueError("Gemini API key not found in .env file")

# Initialize Gemini client
client = genai.Client(api_key=API_KEY)


def generate_response(prompt):
    """
    Send a prompt to Gemini and return its response.
    """

    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt
        )

        return response.text

    except Exception as error:
        print(f"Gemini API Error: {error}")
        return None


if __name__ == "__main__":

    test_prompt = "Explain what a product recommendation chatbot does."

    print("\nConnecting to Gemini API...\n")

    result = generate_response(test_prompt)

    if result:
        print("Gemini Response:")
        print(result)
    else:
        print("Failed to generate response.")
