import pandas as pd
from pathlib import Path

RAW_PATH = Path(__file__).resolve().parent.parent / "data" / "raw" / "emails.csv"


def main():
    if not RAW_PATH.exists():
        print(f"ERROR: file not found at {RAW_PATH}")
        print("Make sure emails.csv is placed in data/raw/")
        return

    print(f"Reading a small sample from:\n{RAW_PATH}\n")

    # Read only 10 rows for initial inspection
    df = pd.read_csv(RAW_PATH, nrows=10)

    print(f"Columns: {list(df.columns)}")

    print("\n--- First 10 rows ---")
    print(df.to_string(index=False))

    print("\n--- Dataset structure confirmed ---")
    print(f"Columns: {df.columns.tolist()}")
    print(f"Sample rows loaded: {len(df)}")


if __name__ == "__main__":
    main()