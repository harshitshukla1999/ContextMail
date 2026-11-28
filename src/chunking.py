from pathlib import Path
import pandas as pd


# Project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = BASE_DIR / "data" / "processed" / "structured_emails_cleaned.csv"
OUTPUT_FILE = BASE_DIR / "data" / "processed" / "email_chunks.csv"


# Chunk settings
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50


def create_chunks(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Split text into overlapping word-based chunks."""

    if not isinstance(text, str) or not text.strip():
        return []

    words = text.split()

    if len(words) <= chunk_size:
        return [text.strip()]

    chunks = []
    start = 0

    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])

        if chunk.strip():
            chunks.append(chunk.strip())

        if end >= len(words):
            break

        start = end - overlap

    return chunks


def main():
    print(f"Reading: {INPUT_FILE}")

    df = pd.read_csv(INPUT_FILE)

    print(f"Emails loaded: {len(df)}")

    chunk_rows = []

    for _, email in df.iterrows():

        email_id = email["email_id"]
        body = str(email["body"])

        chunks = create_chunks(body)

        for chunk_number, chunk in enumerate(chunks):

            chunk_rows.append({
                "email_id": email_id,
                "chunk_id": f"{email_id}_{chunk_number}",
                "chunk_number": chunk_number,
                "text": chunk
            })

    chunks_df = pd.DataFrame(chunk_rows)

    chunks_df.to_csv(OUTPUT_FILE, index=False)

    print(f"\nChunks created: {len(chunks_df)}")
    print(f"Saved to: {OUTPUT_FILE}")

    print("\nSample chunks:")
    print(chunks_df.head(3).to_string(index=False))


if __name__ == "__main__":
    main()