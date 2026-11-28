import os
from dotenv import load_dotenv

load_dotenv()

api_key = os.environ.get("GROQ_API_KEY")

if not api_key or api_key == "your_api_key_here":
    print("ERROR: GROQ_API_KEY not found or not set in .env")
    print("Make sure ContextMail/.env exists and contains your real key.")
    raise SystemExit(1)

from groq import Groq

client = Groq(api_key=api_key)

try:
    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[
            {
                "role": "user",
                "content": "Reply with exactly one sentence confirming you received this test message."
            }
        ],
    )

    print("SUCCESS. Groq responded:")
    print(response.choices[0].message.content)

except Exception as e:
    print("ERROR: Groq API call failed.")
    print(f"Details: {e}")
    raise SystemExit(1)