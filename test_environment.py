import sys

print(f"1. Python OK — version {sys.version.split()[0]}")

try:
    import pandas
    import sentence_transformers
    import chromadb
    import rank_bm25
    import groq
    import pydantic
    import streamlit
    from dotenv import load_dotenv

    print("2. Packages OK — all core imports succeeded")

except ImportError as e:
    print(f"2. Packages FAILED — {e}")
    raise SystemExit(1)

load_dotenv()

import os

key = os.environ.get("GROQ_API_KEY")

if key and key != "your_api_key_here":
    print("3. .env OK — GROQ_API_KEY loaded (value hidden)")
else:
    print("3. .env FAILED — GROQ_API_KEY missing or placeholder")
    raise SystemExit(1)

print("4. Run test_groq.py separately to verify the live Groq API call.")