"""
ContextMail - task extraction (offline, run once).

Reads one mailbox's emails, asks the Groq LLM to extract structured
information from each one, validates the result against the email text,
and saves it. The Action Center ranks these saved tasks later, so no LLM
call is needed at query time.

Grounding rules enforced in code (not just in the prompt):
  - every task needs an evidence quote that really appears in the email,
    otherwise the task is dropped
  - a deadline is kept only if its exact wording appears in the email;
    dates are never invented
  - urgency phrases are kept only if they appear in the email

Resumable: results are appended to a JSONL file one email at a time.
Re-running the command skips emails that are already done, so it can be
stopped (Ctrl+C) and continued later, e.g. after a Groq rate limit.

Usage (from the project root):
    python src/task_extraction.py --limit 15     # small test run first
    python src/task_extraction.py                # full mailbox
    python src/task_extraction.py --export-only  # rebuild tasks.csv only
"""

import argparse
import hashlib
import json
import os
import re
import sys
import time
from collections import deque
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import List, Literal, Optional

import pandas as pd
from dotenv import load_dotenv
from groq import Groq
from pydantic import BaseModel, Field, ValidationError

from loaders import load_emails


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_FILE = BASE_DIR / "data" / "processed" / "extractions.jsonl"
TASKS_CSV = BASE_DIR / "data" / "processed" / "tasks.csv"

DEFAULT_MAILBOX = "arnold-j"
DEFAULT_OWNER_EMAIL = "john.arnold@enron.com"
DEFAULT_OWNER_NAME = "John Arnold"

load_dotenv(BASE_DIR / ".env")
DEFAULT_MODEL = os.getenv("CONTEXTMAIL_EXTRACT_MODEL", "openai/gpt-oss-120b")

MAX_BODY_CHARS = 3500        # email text sent to the LLM
MIN_BODY_CHARS = 20          # shorter bodies are skipped without an LLM call
MAX_CONSECUTIVE_FAILURES = 5 # stop the run after this many failures in a row
MAX_OUTPUT_TOKENS = 2000     # cap on model output (includes reasoning tokens)
DEFAULT_TPM_BUDGET = 7000    # stay under Groq free tier's 8,000 tokens/minute


# ============================================================
# OUTPUT SCHEMA (validated with Pydantic)
# ============================================================

EmailType = Literal[
    "request", "fyi", "discussion", "meeting", "personal",
    "newsletter", "marketing", "automated", "misdirected", "other",
]


class Task(BaseModel):
    description: str = Field(..., min_length=3, max_length=300)
    action_by: Literal["owner", "someone_else", "unclear"]
    requested_by: str = ""
    evidence_quote: str = Field(..., min_length=3)
    deadline_text: Optional[str] = None
    deadline_type: Literal["explicit", "relative", "vague", "none"] = "none"
    deadline_date: Optional[str] = None
    urgency_evidence: List[str] = []


class EmailExtraction(BaseModel):
    summary: str = Field(..., min_length=3, max_length=600)
    email_type: EmailType
    tasks: List[Task] = []


# ============================================================
# PROMPT
# ============================================================

SYSTEM_PROMPT = """You extract action items from emails for an email assistant.

The mailbox owner is {owner_name} <{owner_email}>.

Return ONLY a JSON object with this structure:
{{
  "summary": "one or two sentences describing the email",
  "email_type": "request | fyi | discussion | meeting | personal | newsletter | marketing | automated | misdirected | other",
  "tasks": [
    {{
      "description": "short imperative description of the action, e.g. 'Send revised FERC strategy to Jeff'",
      "action_by": "owner | someone_else | unclear",
      "requested_by": "name or email of the person asking, or empty string",
      "evidence_quote": "the exact sentence from the email that shows this task, copied word for word",
      "deadline_text": "the exact words stating the deadline, copied word for word, or null",
      "deadline_type": "explicit | relative | vague | none",
      "deadline_date": "YYYY-MM-DD or null",
      "urgency_evidence": ["exact urgency phrases copied from the email, e.g. 'very quickly', 'ASAP'"]
    }}
  ]
}}

Rules:
1. A task is a concrete action someone is asked or commits to do
   (send, review, reply, call, attend, approve, prepare...).
   General information, news and opinions are NOT tasks.
2. Extract tasks ONLY from the newest message at the top of the email.
   Text after markers such as "-----Original Message-----", "Forwarded by",
   "From: ... Sent: ...", or lines starting with ">" is older quoted
   conversation: use it only as context, never as a source of tasks.
3. action_by:
   - If the owner's relation is "sender", the owner WROTE the newest
     message. Requests in it are for other people -> "someone_else".
     Use "owner" only when the owner commits to doing something himself
     ("I will send...", "I'll call you tomorrow").
   - If the owner's relation is "recipient", requests in the newest
     message addressed to the reader -> "owner".
   - Otherwise, or if it is not clear who must act -> "unclear".
4. evidence_quote MUST be copied exactly from the email text.
5. Never invent a deadline. deadline_type:
   - explicit: a specific date or time is written ("by May 11", "10/30/01")
   - relative: relative wording ("by Friday", "tomorrow", "next week")
   - vague: urgency without a date ("asap", "very quickly", "soon")
   - none: no deadline
6. deadline_date: give a date only for explicit or relative deadlines,
   using the email's sent date to resolve relative wording. Otherwise null.
7. Newsletters, marketing, automated notices and misdirected emails
   usually have no tasks: return an empty task list unless a real
   request to a person is present.
8. Return at most 5 tasks. If there are none, return "tasks": [].
"""

USER_TEMPLATE = """Email sent date: {date}
From: {sender}
To: {receiver}
Subject: {subject}
Owner's relation to this email: {owner_role}

Body:
{body}
"""


# ============================================================
# TEXT HELPERS
# ============================================================

def normalize(text):
    """Lowercase, keep words only, single spaces. Used for grounding checks."""
    return " ".join(re.findall(r"\w+", str(text or "").lower()))


def appears_in(phrase, normalized_text):
    phrase_norm = normalize(phrase)
    return bool(phrase_norm) and phrase_norm in normalized_text


def owner_role(row, owner_email):
    owner = owner_email.lower()
    if owner in str(row["sender"]).lower():
        return "sender"
    if owner in str(row["receiver"]).lower():
        return "recipient"
    return "other"   # cc, forwarded thread, or filed in the owner's folder


def parse_email_date(value):
    try:
        parsed = parsedate_to_datetime(str(value))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed
    except (TypeError, ValueError, IndexError):
        return None


def parse_json_object(text):
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("no JSON object in model response")
    return json.loads(text[start:end + 1])


# ============================================================
# GROUNDING VALIDATION
# ============================================================

def ground_extraction(extraction, email_text, email_date):
    """
    Keep only what the email actually supports.
    Returns (clean_dict, dropped_task_count, notes).
    """
    text_norm = normalize(email_text)
    kept, dropped, notes = [], 0, []

    for task in extraction.tasks:
        if not appears_in(task.evidence_quote, text_norm):
            dropped += 1
            notes.append(f"dropped task (quote not found): {task.description[:60]}")
            continue

        data = task.model_dump()

        # Deadline wording must be in the email
        if data["deadline_text"] and not appears_in(data["deadline_text"], text_norm):
            notes.append(f"removed unsupported deadline: {data['deadline_text'][:40]}")
            data["deadline_text"] = None
            data["deadline_type"] = "none"
            data["deadline_date"] = None

        if data["deadline_type"] in ("vague", "none"):
            data["deadline_date"] = None
        if data["deadline_type"] == "none":
            data["deadline_text"] = None

        # Date must be a real date within a plausible window
        if data["deadline_date"]:
            try:
                due = datetime.strptime(data["deadline_date"], "%Y-%m-%d")
                due = due.replace(tzinfo=timezone.utc)
                if email_date and not (
                    email_date - timedelta(days=2) <= due <= email_date + timedelta(days=366)
                ):
                    raise ValueError("outside plausible window")
            except ValueError:
                notes.append(f"removed invalid deadline date: {data['deadline_date']}")
                data["deadline_date"] = None

        data["urgency_evidence"] = [
            phrase for phrase in data["urgency_evidence"]
            if appears_in(phrase, text_norm)
        ]

        kept.append(data)

    clean = extraction.model_dump()
    clean["tasks"] = kept
    return clean, dropped, notes


# ============================================================
# LLM CALL
# ============================================================

class DailyLimitReached(Exception):
    pass


class Extractor:
    """
    Calls Groq with:
      - a cap on output tokens (Groq counts prompt + max output tokens
        against the per-minute limit, so leaving it unset made single
        requests larger than the 8,000 TPM free-tier limit)
      - low reasoning effort, to save tokens
      - a pacer that keeps usage under the per-minute token budget
    """

    def __init__(self, model, owner_name, owner_email, tpm_budget):
        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY not found in .env")
        self.client = Groq(api_key=api_key)
        self.model = model
        self.system_prompt = SYSTEM_PROMPT.format(
            owner_name=owner_name, owner_email=owner_email
        )
        self.tpm_budget = tpm_budget
        self.use_json_mode = True
        self.extra = {
            "max_completion_tokens": MAX_OUTPUT_TOKENS,
            "reasoning_effort": "low",
        }
        self.usage_log = deque()  # (timestamp, tokens) for the last minute

    # ---------- per-minute pacing ----------

    def _tokens_last_minute(self):
        now = time.time()
        while self.usage_log and now - self.usage_log[0][0] > 60:
            self.usage_log.popleft()
        return sum(tokens for _, tokens in self.usage_log)

    def _wait_for_budget(self, estimated):
        while self.usage_log and self._tokens_last_minute() + estimated > self.tpm_budget:
            oldest = self.usage_log[0][0]
            time.sleep(max(1.0, 61 - (time.time() - oldest)))

    # ---------- request ----------

    def _request(self, user_prompt):
        kwargs = dict(
            model=self.model,
            messages=[
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0,
            **self.extra,
        )
        if self.use_json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        estimated = (len(self.system_prompt) + len(user_prompt)) // 3 + 700
        self._wait_for_budget(estimated)

        response = self.client.chat.completions.create(**kwargs)

        usage = getattr(response, "usage", None)
        used = getattr(usage, "total_tokens", None) or estimated
        self.usage_log.append((time.time(), used))

        return response.choices[0].message.content or ""

    def extract(self, user_prompt):
        last_error = None

        for attempt in range(5):
            try:
                raw = self._request(user_prompt)
                return EmailExtraction(**parse_json_object(raw))

            except (ValidationError, ValueError, json.JSONDecodeError) as error:
                # Bad, cut-off or invalid JSON from the model: ask again
                last_error = error
                time.sleep(2)

            except Exception as error:
                last_error = error
                message = str(error).lower()
                status = getattr(error, "status_code", None)

                if "per day" in message or "(tpd)" in message or "(rpd)" in message:
                    raise DailyLimitReached(str(error))

                # Model does not accept one of our optional settings
                if status == 400:
                    dropped_setting = False
                    for name in list(self.extra):
                        if name in message:
                            self.extra.pop(name)
                            dropped_setting = True
                    if self.use_json_mode and "response_format" in message:
                        self.use_json_mode = False
                        dropped_setting = True
                    if dropped_setting:
                        continue

                # Single request bigger than the per-minute limit: shorten it
                if status == 413 or "request too large" in message:
                    user_prompt = user_prompt[: int(len(user_prompt) * 0.6)]
                    print("    request too large, shortening the email text")
                    continue

                # Per-minute limit hit: wait for the window to reset
                if status == 429 or "rate_limit" in message or "rate limit" in message:
                    print("    per-minute limit reached, waiting 60s")
                    self.usage_log.clear()
                    time.sleep(60)
                    continue

                time.sleep(5 * (attempt + 1))

        raise RuntimeError(f"extraction failed after retries: {last_error}")


# ============================================================
# STORAGE
# ============================================================

def load_done(path):
    done = {}
    if path.exists():
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    record = json.loads(line)
                    done[str(record["email_id"])] = record
    return done


def append_record(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def export_tasks_csv(records, emails_by_id):
    rows = []
    for record in records.values():
        # Duplicate emails share the original's tasks; list them only once
        if record.get("status") == "duplicate":
            continue
        extraction = record.get("extraction") or {}
        email = emails_by_id.get(str(record["email_id"]), {})
        for index, task in enumerate(extraction.get("tasks", [])):
            rows.append({
                "task_id": f"{record['email_id']}_{index}",
                "email_id": record["email_id"],
                "date": email.get("date", ""),
                "sender": email.get("sender", ""),
                "subject": email.get("subject", ""),
                "owner_role": record.get("owner_role", ""),
                "email_type": extraction.get("email_type", ""),
                "description": task["description"],
                "action_by": task["action_by"],
                "requested_by": task["requested_by"],
                "evidence_quote": task["evidence_quote"],
                "deadline_text": task["deadline_text"] or "",
                "deadline_type": task["deadline_type"],
                "deadline_date": task["deadline_date"] or "",
                "urgency_evidence": " | ".join(task["urgency_evidence"]),
            })

    columns = [
        "task_id", "email_id", "date", "sender", "subject", "owner_role",
        "email_type", "description", "action_by", "requested_by",
        "evidence_quote", "deadline_text", "deadline_type", "deadline_date",
        "urgency_evidence",
    ]
    pd.DataFrame(rows, columns=columns).to_csv(
        TASKS_CSV, index=False, encoding="utf-8-sig"
    )
    return len(rows)


def print_summary(records):
    types, tasks, owner_tasks, deadlines, dropped = {}, 0, 0, 0, 0
    for record in records.values():
        extraction = record.get("extraction") or {}
        email_type = extraction.get("email_type", record.get("status", "?"))
        types[email_type] = types.get(email_type, 0) + 1
        for task in extraction.get("tasks", []):
            tasks += 1
            owner_tasks += task["action_by"] == "owner"
            deadlines += task["deadline_type"] in ("explicit", "relative")
        dropped += record.get("dropped_tasks", 0)

    print("\n" + "=" * 70)
    print(f"Emails processed: {len(records)}")
    print("Email types: " + ", ".join(
        f"{name}={count}" for name, count in sorted(types.items(), key=lambda x: -x[1])
    ))
    print(f"Tasks kept: {tasks}  (for owner: {owner_tasks}, with dated deadline: {deadlines})")
    print(f"Tasks dropped by grounding check: {dropped}")
    print("=" * 70)


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="ContextMail task extraction")
    parser.add_argument("--limit", type=int, default=None,
                        help="process at most N new emails (use for a test run)")
    parser.add_argument("--mailbox", default=DEFAULT_MAILBOX)
    parser.add_argument("--owner-email", default=DEFAULT_OWNER_EMAIL)
    parser.add_argument("--owner-name", default=DEFAULT_OWNER_NAME)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--sleep", type=float, default=1.0,
                        help="seconds to wait between LLM calls")
    parser.add_argument("--roles", default="recipient,sender",
                        help="which emails to process, by the owner's relation: "
                             "recipient, sender, other (comma separated, or 'all')")
    parser.add_argument("--tpm", type=int, default=DEFAULT_TPM_BUDGET,
                        help="tokens-per-minute budget for pacing Groq calls")
    parser.add_argument("--export-only", action="store_true",
                        help="only rebuild tasks.csv from saved results")
    args = parser.parse_args()

    emails = load_emails()
    mailbox = emails[emails["source_file"].str.startswith(args.mailbox + "/")]
    mailbox = mailbox.sort_values(
        "email_id", key=lambda s: s.astype(int)
    ).reset_index(drop=True)
    mailbox["owner_role"] = mailbox.apply(
        lambda row: owner_role(row, args.owner_email), axis=1
    )
    emails_by_id = {row["email_id"]: row for row in mailbox.to_dict("records")}

    done = load_done(OUTPUT_FILE)

    if args.export_only:
        count = export_tasks_csv(done, emails_by_id)
        print(f"Saved {TASKS_CSV.name} with {count} tasks")
        print_summary(done)
        return

    role_counts = mailbox["owner_role"].value_counts().to_dict()
    print("Owner's relation to emails in this mailbox: " + ", ".join(
        f"{role}={count}" for role, count in role_counts.items()
    ))

    if args.roles.strip().lower() == "all":
        selected = mailbox
    else:
        roles = {r.strip() for r in args.roles.split(",") if r.strip()}
        selected = mailbox[mailbox["owner_role"].isin(roles)]

    todo = selected[~selected["email_id"].isin(done.keys())]
    if args.limit is not None:
        todo = todo.head(args.limit)

    print(f"Mailbox {args.mailbox}: {len(mailbox)} emails, {len(selected)} selected "
          f"(roles: {args.roles}), {len(done)} already done, "
          f"{len(todo)} to process now")
    print(f"Model: {args.model}\n")

    # Reuse results for identical emails (Enron stores many duplicates)
    hash_to_id = {}
    for record in done.values():
        if record.get("content_hash"):
            hash_to_id.setdefault(record["content_hash"], record["email_id"])

    extractor = None
    failures = 0
    processed = 0

    try:
        for _, row in todo.iterrows():
            email_id = row["email_id"]
            body = str(row["clean_body"] or row["body"])
            full_text = f"{row['subject']}\n{body}"
            content_hash = hashlib.sha256(normalize(full_text).encode()).hexdigest()
            role = owner_role(row, args.owner_email)

            record = {
                "email_id": email_id,
                "mailbox": args.mailbox,
                "owner_role": role,
                "content_hash": content_hash,
                "model": args.model,
                "extracted_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }

            # 1. Empty email: no LLM call
            if len(body.strip()) < MIN_BODY_CHARS:
                record.update(status="skipped_empty", dropped_tasks=0, extraction={
                    "summary": "(empty email)", "email_type": "other", "tasks": [],
                })
                append_record(OUTPUT_FILE, record)
                done[email_id] = record
                print(f"  {email_id:>5}  skipped (empty body)")
                continue

            # 2. Duplicate of an email already processed: copy its result
            if content_hash in hash_to_id and hash_to_id[content_hash] in done:
                source = done[hash_to_id[content_hash]]
                record.update(
                    status="duplicate",
                    duplicate_of=source["email_id"],
                    dropped_tasks=0,
                    extraction=source["extraction"],
                )
                append_record(OUTPUT_FILE, record)
                done[email_id] = record
                print(f"  {email_id:>5}  duplicate of {source['email_id']}")
                continue

            # 3. LLM extraction + grounding check
            if extractor is None:
                extractor = Extractor(args.model, args.owner_name, args.owner_email, args.tpm)

            user_prompt = USER_TEMPLATE.format(
                date=row["date"], sender=row["sender"], receiver=row["receiver"],
                subject=row["subject"], owner_role=role,
                body=body[:MAX_BODY_CHARS],
            )

            try:
                extraction = extractor.extract(user_prompt)
            except DailyLimitReached as error:
                print(f"\nGroq daily limit reached: {error}")
                print("Progress is saved. Run the same command again later "
                      "(or set CONTEXTMAIL_EXTRACT_MODEL in .env to another model).")
                break
            except Exception as error:
                failures += 1
                print(f"  {email_id:>5}  FAILED ({error}); will retry on next run")
                if failures >= MAX_CONSECUTIVE_FAILURES:
                    print("\nToo many failures in a row. Stopping; progress is saved.")
                    break
                continue

            failures = 0
            clean, dropped, notes = ground_extraction(
                extraction, full_text, parse_email_date(row["date"])
            )
            record.update(status="ok", dropped_tasks=dropped, notes=notes, extraction=clean)
            append_record(OUTPUT_FILE, record)
            done[email_id] = record
            hash_to_id.setdefault(content_hash, email_id)
            processed += 1

            owner_count = sum(t["action_by"] == "owner" for t in clean["tasks"])
            print(f"  {email_id:>5}  {clean['email_type']:<11} "
                  f"tasks={len(clean['tasks'])} (owner {owner_count})"
                  f"{f'  dropped={dropped}' if dropped else ''}  "
                  f"{str(row['subject'])[:40]}")

            time.sleep(args.sleep)

    except KeyboardInterrupt:
        print("\nStopped by user. Progress is saved.")

    count = export_tasks_csv(done, emails_by_id)
    print(f"\nLLM calls this run: {processed}. Saved {OUTPUT_FILE.name} "
          f"and {TASKS_CSV.name} ({count} tasks).")
    remaining = int((~selected["email_id"].isin(done.keys())).sum())
    if remaining > 0:
        print(f"{remaining} emails left. Run the same command again to continue.")
    print_summary(done)


if __name__ == "__main__":
    main()