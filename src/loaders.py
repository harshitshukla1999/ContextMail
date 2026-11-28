"""
ContextMail - email loaders.

Every part of ContextMail (indexing, task extraction, the web app) reads
emails through this one interface, in one standard format:

    email_id     unique id (string)
    message_id   original Message-ID header, if any
    date         RFC 2822 date string, e.g. "Mon, 31 Dec 2001 09:00:00 -0600"
    sender       sender email address
    receiver     recipient email address(es), comma separated
    subject      subject line ("" if missing)
    body         raw body text
    clean_body   cleaned body text used for search and extraction
    source_file  where the email came from (mailbox/folder for Enron)

To add a new source (e.g. Gmail), write a class with a load() method that
returns this format and register it in LOADERS. Nothing downstream changes.

Choose the source with the CONTEXTMAIL_SOURCE setting in .env
(default: "enron").
"""

import os
from abc import ABC, abstractmethod
from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent
ENRON_FILE = BASE_DIR / "data" / "processed" / "structured_emails_cleaned.csv"

STANDARD_COLUMNS = [
    "email_id", "message_id", "date", "sender", "receiver",
    "subject", "body", "clean_body", "source_file",
]


class EmailLoader(ABC):
    """Base class: every source returns emails in the standard format."""

    name = "base"

    @abstractmethod
    def load(self) -> pd.DataFrame:
        ...


class EnronCsvLoader(EmailLoader):
    """Emails from the preprocessed Enron dataset (current source)."""

    name = "enron"

    def __init__(self, path=ENRON_FILE):
        self.path = Path(path)

    def load(self):
        if not self.path.exists():
            raise FileNotFoundError(
                f"{self.path} not found. Run the preprocessing pipeline first."
            )
        emails = pd.read_csv(self.path, dtype=str).fillna("")
        return standardize(emails)


class GmailLoader(EmailLoader):
    """
    Planned: emails from the user's Gmail (future work, not connected yet).

    Plan:
      - OAuth 2.0 with the read-only scope
        https://www.googleapis.com/auth/gmail.readonly
      - users.messages.list + users.messages.get (format="full")
      - map headers: From -> sender, To -> receiver, Subject, Date;
        Gmail message id -> email_id; decoded text/plain part -> body;
        label (e.g. INBOX) -> source_file
      - clean_body produced by the same cleaning step used for Enron
      - the owner becomes the authenticated user, so the Action Center
        shows the user's own tasks
    """

    name = "gmail"

    def load(self):
        raise NotImplementedError(
            "Gmail is not connected yet. Set CONTEXTMAIL_SOURCE=enron in .env."
        )


LOADERS = {
    EnronCsvLoader.name: EnronCsvLoader,
    GmailLoader.name: GmailLoader,
}


def standardize(emails):
    """Ensure all standard columns exist, as strings, and ids are unique."""
    emails = emails.copy()
    for column in STANDARD_COLUMNS:
        if column not in emails.columns:
            emails[column] = ""
    emails = emails[STANDARD_COLUMNS + [
        c for c in emails.columns if c not in STANDARD_COLUMNS
    ]]
    emails = emails.astype(str).replace({"nan": ""})

    if emails["email_id"].eq("").any():
        raise ValueError("Some emails have no email_id")
    if emails["email_id"].duplicated().any():
        raise ValueError("email_id values must be unique")

    # Fall back to the raw body when no cleaned body exists
    missing_clean = emails["clean_body"].str.strip().eq("")
    emails.loc[missing_clean, "clean_body"] = emails.loc[missing_clean, "body"]
    return emails.reset_index(drop=True)


def get_loader(name=None):
    name = (name or os.getenv("CONTEXTMAIL_SOURCE", "enron")).strip().lower()
    if name not in LOADERS:
        raise ValueError(f"Unknown email source '{name}'. Options: {', '.join(LOADERS)}")
    return LOADERS[name]()


def load_emails(source=None):
    """Load all emails from the configured source in the standard format."""
    return get_loader(source).load()


if __name__ == "__main__":
    emails = load_emails()
    print(f"Source: {get_loader().name}")
    print(f"Emails: {len(emails)}")
    print(f"Columns: {', '.join(emails.columns)}")
    print(emails[["email_id", "date", "sender", "subject"]].head(3).to_string())