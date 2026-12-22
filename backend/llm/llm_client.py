
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from google import genai

ENV_PATH = Path(__file__).resolve().parents[1] / ".env"
load_dotenv(ENV_PATH)

API_KEY = os.getenv("API")

if not API_KEY:
    raise ValueError("Gemini API key not found in .env file")

client = genai.Client(api_key=API_KEY)


def generate_response(prompt):
    """
    Send a prompt to Gemini with limited retries
    for temporary API failures.
    """

    max_attempts = 3

    for attempt in range(1, max_attempts + 1):

        try:
            response = client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=prompt,
                config={
                    "temperature": 0,
                    "response_mime_type": "application/json"
                }
            )

            return response.text

        except Exception as error:

            print(f"Gemini API Error (Attempt {attempt}/{max_attempts}): {error}")

            if attempt < max_attempts:
                wait_time = attempt * 2

                print(f"Retrying in {wait_time} seconds...")
                time.sleep(wait_time)

            else:
                print("Gemini unavailable after all retry attempts.")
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
