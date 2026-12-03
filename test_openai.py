
import os
from dotenv import load_dotenv
from openai import OpenAI

# Load variables from .env
load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")

if not api_key:
    raise ValueError("OPENAI_API_KEY not found in .env")

try:
    client = OpenAI(api_key=api_key)
    print("Client initialized. Testing API...")

    response = client.responses.create(
        model="gpt-5.5",
        input="Reply with exactly: OpenAI API is working!"
    )

    print("\nAPI test successful!")
    print("Response:", response.output_text)

except Exception as e:
    print("\nAPI test failed.")
    print(type(e).__name__ + ":", e)
