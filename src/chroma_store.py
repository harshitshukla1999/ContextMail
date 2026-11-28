from pathlib import Path

import chromadb
import pandas as pd


# Project root
BASE_DIR = Path(__file__).resolve().parent.parent

EMAILS_FILE = BASE_DIR / "data" / "processed" / "structured_emails_cleaned.csv"
CHUNKS_FILE = BASE_DIR / "data" / "processed" / "email_chunks.csv"
EMBEDDINGS_FILE = BASE_DIR / "data" / "processed" / "email_embeddings.csv"

VECTOR_STORE_DIR = BASE_DIR / "vectorstore"

COLLECTION_NAME = "contextmail_emails"


def main():

    print("Reading email data...")
    emails_df = pd.read_csv(EMAILS_FILE)

    print("Reading chunks...")
    chunks_df = pd.read_csv(CHUNKS_FILE)

    print("Reading embeddings...")
    embeddings_df = pd.read_csv(EMBEDDINGS_FILE)

    print(f"\nEmails: {len(emails_df)}")
    print(f"Chunks: {len(chunks_df)}")
    print(f"Embeddings: {len(embeddings_df)}")

    # Select embedding dimensions
    embedding_columns = [
        column for column in embeddings_df.columns
        if column.startswith("dim_")
    ]

    embeddings = embeddings_df[embedding_columns].values.tolist()

    # Merge chunk information with original email metadata
    metadata_columns = [
        "email_id",
        "message_id",
        "date",
        "sender",
        "receiver",
        "subject",
        "source_file"
    ]

    metadata_df = emails_df[metadata_columns].copy()

    merged_df = chunks_df.merge(
        metadata_df,
        on="email_id",
        how="left"
    )

    print(f"\nMerged records: {len(merged_df)}")

    # Connect to ChromaDB
    client = chromadb.PersistentClient(
        path=str(VECTOR_STORE_DIR)
    )

    # Delete old collection if it exists
    try:
        client.delete_collection(name=COLLECTION_NAME)
        print("\nOld collection deleted.")
    except Exception:
        print("\nNo existing collection found.")

    # Create fresh collection
    collection = client.create_collection(
        name=COLLECTION_NAME
    )

    # Build metadata
    metadatas = []

    for _, row in merged_df.iterrows():

        metadata = {
            "email_id": str(row["email_id"]),
            "message_id": str(row["message_id"]),
            "date": str(row["date"]),
            "sender": str(row["sender"]),
            "receiver": str(row["receiver"]),
            "subject": str(row["subject"]),
            "source_file": str(row["source_file"]),
            "chunk_number": int(row["chunk_number"])
        }

        metadatas.append(metadata)

    # Add everything to ChromaDB
    collection.add(
        ids=merged_df["chunk_id"].astype(str).tolist(),
        embeddings=embeddings,
        documents=merged_df["text"].astype(str).tolist(),
        metadatas=metadatas
    )

    print("\nEmbeddings successfully stored in ChromaDB.")

    print(f"Collection: {COLLECTION_NAME}")
    print(f"Total documents: {collection.count()}")
    print(f"Vector store: {VECTOR_STORE_DIR}")


if __name__ == "__main__":
    main()