
import os
import sys
from dotenv import load_dotenv
from groq import Groq

load_dotenv()
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")



api_key = os.environ.get("GROQ_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY environment variable is not set.")

client = Groq(api_key=api_key)

response = client.chat.completions.create(
    model="openai/gpt-oss-20b",
    messages=[
        {
            "role": "system",
            "content": (
                "You are AgroVision, an agricultural assistant. "
                "Give clear, practical agricultural guidance."
            ),
        },
        {
            "role": "user",
            "content": "Explain the importance of crop rotation.",
        },
    ],
)

print(response.choices[0].message.content)
