from pathlib import Path
import pandas as pd
from sentence_transformers import SentenceTransformer


# Project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = BASE_DIR / "data" / "processed" / "email_chunks.csv"
OUTPUT_FILE = BASE_DIR / "data" / "processed" / "email_embeddings.csv"


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def main():
    print(f"Reading: {INPUT_FILE}")

    df = pd.read_csv(INPUT_FILE)

    print(f"Chunks loaded: {len(df)}")

    print(f"\nLoading embedding model: {MODEL_NAME}")

    model = SentenceTransformer(MODEL_NAME)

    print("Model loaded.")

    print("\nGenerating embeddings...")

    embeddings = model.encode(
        df["text"].tolist(),
        show_progress_bar=True,
        batch_size=32
    )

    print(f"\nEmbedding shape: {embeddings.shape}")

    embedding_columns = [
        f"dim_{i}" for i in range(embeddings.shape[1])
    ]

    embeddings_df = pd.DataFrame(
        embeddings,
        columns=embedding_columns
    )

    result = pd.concat(
        [
            df[["email_id", "chunk_id", "chunk_number", "text"]].reset_index(drop=True),
            embeddings_df
        ],
        axis=1
    )

    result.to_csv(OUTPUT_FILE, index=False)

    print(f"\nEmbeddings saved to:")
    print(OUTPUT_FILE)

    print("\nFinal shape:")
    print(result.shape)


if __name__ == "__main__":
    main()