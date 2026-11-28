import pandas as pd
from pathlib import Path
from email import policy
from email.parser import Parser


BASE_DIR = Path(__file__).resolve().parent.parent
RAW_PATH = BASE_DIR / "data" / "raw" / "emails.csv"
OUTPUT_DIR = BASE_DIR / "data" / "processed"
OUTPUT_PATH = OUTPUT_DIR / "structured_emails.csv"

SAMPLE_SIZE = 3000
CHUNK_SIZE = 10000


def parse_email(raw_message):
    try:
        msg = Parser(policy=policy.default).parsestr(str(raw_message))

        if msg.is_multipart():
            body_parts = []

            for part in msg.walk():
                if part.get_content_type() == "text/plain":
                    try:
                        body_parts.append(part.get_content())
                    except Exception:
                        pass

            body = "\n".join(body_parts).strip()

        else:
            try:
                body = msg.get_content().strip()
            except Exception:
                body = str(msg.get_payload()).strip()

        return {
            "message_id": msg.get("Message-ID", "").strip(),
            "date": msg.get("Date", "").strip(),
            "sender": msg.get("From", "").strip(),
            "receiver": msg.get("To", "").strip(),
            "subject": msg.get("Subject", "").strip(),
            "body": body,
        }

    except Exception:
        return None


def main():

    if not RAW_PATH.exists():
        print(f"ERROR: Dataset not found:\n{RAW_PATH}")
        return

    print(f"Reading dataset from:\n{RAW_PATH}")
    print(f"Selecting {SAMPLE_SIZE} emails...\n")

    # Reservoir-style collection of a manageable number of rows
    samples = []

    for chunk in pd.read_csv(
        RAW_PATH,
        chunksize=CHUNK_SIZE,
        usecols=["file", "message"]
    ):

        samples.append(chunk)

        current_size = sum(len(x) for x in samples)

        if current_size >= SAMPLE_SIZE * 3:
            break

    df = pd.concat(samples, ignore_index=True)

    df = df.sample(
        n=min(SAMPLE_SIZE, len(df)),
        random_state=42
    ).reset_index(drop=True)

    print(f"Emails selected: {len(df)}")
    print("Parsing emails...\n")

    records = []
    failures = 0

    for index, row in df.iterrows():

        parsed = parse_email(row["message"])

        if parsed is None:
            failures += 1
            continue

        records.append({
            "email_id": index,
            "message_id": parsed["message_id"],
            "date": parsed["date"],
            "sender": parsed["sender"],
            "receiver": parsed["receiver"],
            "subject": parsed["subject"],
            "body": parsed["body"],
            "source_file": row["file"],
        })

    result = pd.DataFrame(records)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUTPUT_PATH, index=False)

    print("Done.")
    print(f"Parsed emails: {len(result)}")
    print(f"Parse failures: {failures}")
    print(f"Saved to:\n{OUTPUT_PATH}")

    print("\n--- Sanity checks ---")

    print(f"Empty sender: {result['sender'].eq('').sum()}")
    print(f"Empty receiver: {result['receiver'].eq('').sum()}")
    print(f"Empty subject: {result['subject'].eq('').sum()}")
    print(f"Empty body: {result['body'].eq('').sum()}")

    if not result.empty:
        print("\n--- Sample structured record ---")
        print(result.iloc[0].to_dict())


if __name__ == "__main__":
    main()