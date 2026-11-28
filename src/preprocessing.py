import re
import pandas as pd
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = BASE_DIR / "data" / "processed" / "structured_emails.csv"
OUTPUT_FILE = BASE_DIR / "data" / "processed" / "structured_emails_cleaned.csv"


def clean_email_body(text):

    if pd.isna(text):
        return ""

    original = str(text).strip()

    if not original:
        return ""

    cleaned = original

    match = re.search(
        r"-{5,}\s*Forwarded by.*?-{5,}",
        cleaned,
        flags=re.IGNORECASE | re.DOTALL
    )

    if match:
        before = cleaned[:match.start()].strip()
        if len(before) >= 30:
            cleaned = before

    match = re.search(
        r"-{3,}\s*Original Message\s*-{3,}",
        cleaned,
        flags=re.IGNORECASE
    )

    if match:
        before = cleaned[:match.start()].strip()
        if len(before) >= 30:
            cleaned = before

    match = re.search(
        r"^\S+@\S+\s+on\s+"
        r"\d{1,2}/\d{1,2}/\d{2,4}"
        r".*$",
        cleaned,
        flags=re.IGNORECASE | re.MULTILINE
    )

    if match:
        before = cleaned[:match.start()].strip()
        if len(before) >= 30:
            cleaned = before

    match = re.search(
        r"^.{0,120}\bwrote:\s*$",
        cleaned,
        flags=re.IGNORECASE | re.MULTILINE
    )

    if match:
        before = cleaned[:match.start()].strip()
        if len(before) >= 30:
            cleaned = before

        if re.match(r"^\s*>", cleaned):
         return original
    cleaned = re.sub(
        r"^\s*(thanks|thank you|regards|best|best regards|"
        r"sincerely|cheers)[,.]?\s*$",
        "",
        cleaned,
        flags=re.IGNORECASE | re.MULTILINE
    )

    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)

    cleaned = cleaned.strip()

    if len(cleaned) < 30 and len(original) >= 30:
        return original

    return cleaned


def main():

    if not INPUT_FILE.exists():
        print(f"ERROR: File not found:")
        print(INPUT_FILE)
        print("\nRun ingestion.py first.")
        return

    print(f"Reading: {INPUT_FILE}")

    df = pd.read_csv(INPUT_FILE)

    print(f"Emails loaded: {len(df)}")
    print("Cleaning email bodies...")

    df["clean_body"] = (
        df["body"]
        .fillna("")
        .apply(clean_email_body)
    )

    df.to_csv(OUTPUT_FILE, index=False)

    print("\nPreprocessing complete.")
    print(f"Saved to: {OUTPUT_FILE}")

    empty_count = (
        df["clean_body"].str.strip() == ""
    ).sum()

    avg_before = (
        df["body"]
        .fillna("")
        .str.len()
        .mean()
    )

    avg_after = (
        df["clean_body"]
        .str.len()
        .mean()
    )

    print("\n--- Sanity Checks ---")
    print(f"Total emails: {len(df)}")
    print(f"Empty clean bodies: {empty_count}")
    print(f"Average body length: {avg_before:.0f} characters")
    print(f"Average clean length: {avg_after:.0f} characters")

    print("\n--- Problematic Email Checks ---")

    check_ids = [1957, 2087, 1394]

    for email_id in check_ids:

        row = df[df["email_id"] == email_id]

        if row.empty:
            continue

        row = row.iloc[0]

        print(f"\nEmail ID: {email_id}")

        print("\nBEFORE:")
        print(row["body"][:400])

        print("\nAFTER:")

        if row["clean_body"]:
            print(row["clean_body"][:400])
        else:
            print("(empty)")

        print("-" * 60)

    print("\n--- Random Examples ---")

    samples = df.sample(
        min(3, len(df)),
        random_state=7
    )

    for _, row in samples.iterrows():

        print(f"\nEmail ID: {row['email_id']}")

        print("\nBEFORE:")
        print(row["body"][:300])

        print("\nAFTER:")
        print(row["clean_body"][:300])

        print("-" * 60)


if __name__ == "__main__":
    main()