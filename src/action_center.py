"""
ContextMail - Action Center ranking.

Ranks the tasks extracted by task_extraction.py so the inbox owner sees
what to handle first. Every task gets a score from 0 to 1 built from
explainable signals, and a list of human-readable reasons. There are no
High/Medium/Low labels: the order and the reasons are the output.

Signals (all from the saved extraction, no LLM call here):
  deadline   how close the deadline is (explicit/relative dates), or
             "vague" urgency wording such as "asap"
  urgency    urgency phrases quoted from the email ("very quickly")
  recency    how recently the email arrived
  type       what kind of email it is (request > meeting > fyi > ...
             automated, marketing and misdirected mail are pushed down)
  actor      only tasks for the owner are ranked; tasks where it is
             unclear who must act get a lower weight

The Enron emails are from 2000-2001, so "now" defaults to the date of
the newest email in the mailbox. Pass --now to simulate another date.

Usage (from the project root):
    python src/action_center.py               # print the top 15
    python src/action_center.py --top 30
    python src/action_center.py --now 2001-11-01
"""

import argparse
import math
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent
TASKS_CSV = BASE_DIR / "data" / "processed" / "tasks.csv"
RANKED_CSV = BASE_DIR / "data" / "processed" / "action_center.csv"

# Weights of the four signals (sum to 1.0)
WEIGHTS = {
    "deadline": 0.30,
    "urgency": 0.20,
    "recency": 0.25,
    "type": 0.25,
}

TYPE_SCORE = {
    "request": 1.0,
    "meeting": 0.85,
    "discussion": 0.65,
    "fyi": 0.5,
    "personal": 0.45,
    "other": 0.45,
    "broadcast": 0.35,
    "newsletter": 0.15,
    "marketing": 0.1,
    "automated": 0.1,
    "misdirected": 0.05,
}

ACTOR_FACTOR = {"owner": 1.0, "unclear": 0.6}

RECENCY_HALF_LIFE_DAYS = 14   # an email loses half its recency score every 2 weeks
URGENCY_HALF_LIFE_DAYS = 30   # "asap" in an old email matters less and less
STALE_OVERDUE_DAYS = 30       # deadlines missed by more than this are likely handled

# Subjects that reveal automatic or misdirected mail even when the
# LLM classified the email differently
NOISE_SUBJECT_MARKERS = {
    "out of office": "automated",
    "autoreply": "automated",
    "auto reply": "automated",
    "undeliverable": "automated",
    "delivery status notification": "automated",
    "wrong address": "misdirected",
    "sent in error": "misdirected",
}

# Senders that send mass announcements rather than personal requests
BROADCAST_SENDER_MARKERS = [
    "team@", "announce", "notice", "newsletter", "noreply", "no-reply",
    "mailer", "communications@", "admin@",
]


# ============================================================
# HELPERS
# ============================================================

def parse_email_date(value):
    try:
        parsed = parsedate_to_datetime(str(value))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)
    except (TypeError, ValueError, IndexError):
        return None


def parse_day(value):
    try:
        return datetime.strptime(str(value), "%Y-%m-%d").replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def describe_age(days):
    if days < 1:
        return "today"
    if days < 2:
        return "1 day ago"
    if days < 60:
        return f"{int(days)} days ago"
    return f"{int(days // 30)} months ago"


def effective_type(email_type, subject, sender):
    subject_lower = str(subject).lower()
    for marker, forced_type in NOISE_SUBJECT_MARKERS.items():
        if marker in subject_lower:
            return forced_type
    sender_lower = str(sender).lower()
    if email_type in ("request", "meeting", "fyi", "other") and any(
        marker in sender_lower for marker in BROADCAST_SENDER_MARKERS
    ):
        return "broadcast"
    return email_type if email_type in TYPE_SCORE else "other"


def freshness(age_days):
    """1.0 for a new email, 0.5 after a month, 0.25 after two months..."""
    if age_days is None:
        return 0.5
    return math.pow(0.5, age_days / URGENCY_HALF_LIFE_DAYS)


# ============================================================
# SIGNALS
# ============================================================

def deadline_signal(row, now, fresh):
    """Returns (score 0-1, reason or None, status)."""
    deadline_type = row["deadline_type"]
    deadline_text = row["deadline_text"]

    if deadline_type in ("explicit", "relative"):
        due = parse_day(row["deadline_date"])
        if due is None:
            return 0.5, f'Deadline mentioned: "{deadline_text}" (date unclear)', "dated"

        days_left = (due - now).total_seconds() / 86400
        when = due.strftime("%d %b %Y")

        if days_left < -STALE_OVERDUE_DAYS:
            return 0.0, f'Deadline "{deadline_text}" ({when}) passed long ago; probably handled', "stale"
        if days_left < 0:
            return 1.0, f'OVERDUE: "{deadline_text}" ({when}), {int(-days_left) or 1} day(s) late', "overdue"
        if days_left <= 1:
            return 1.0, f'Due within a day: "{deadline_text}" ({when})', "due_soon"
        if days_left <= 3:
            return 0.85, f'Due in {int(days_left)} days: "{deadline_text}" ({when})', "due_soon"
        if days_left <= 7:
            return 0.6, f'Due this week: "{deadline_text}" ({when})', "upcoming"
        return 0.35, f'Due {when}: "{deadline_text}"', "upcoming"

    if deadline_type == "vague":
        note = "" if fresh > 0.5 else " (old email, counts less)"
        return 0.55 * fresh, f'Time pressure without a date: "{deadline_text}"{note}', "vague"

    return 0.0, None, "none"


def urgency_signal(row, fresh):
    phrases = [p.strip() for p in str(row["urgency_evidence"]).split("|") if p.strip()]
    if not phrases:
        return 0.0, None
    score = min(1.0, 0.6 + 0.2 * (len(phrases) - 1)) * fresh
    quoted = ", ".join(f'"{p}"' for p in phrases[:3])
    note = "" if fresh > 0.5 else " (old email, counts less)"
    return score, f"Urgency in the email: {quoted}{note}"


def recency_signal(email_date, now):
    if email_date is None:
        return 0.3, None, None
    age_days = max(0.0, (now - email_date).total_seconds() / 86400)
    score = math.pow(0.5, age_days / RECENCY_HALF_LIFE_DAYS)
    return score, f"Received {describe_age(age_days)}", age_days


# ============================================================
# RANKING
# ============================================================

def load_tasks(path=None):
    tasks = pd.read_csv(path or TASKS_CSV, encoding="utf-8-sig", dtype=str).fillna("")
    return tasks


def rank_tasks(tasks, now=None, include_unclear=True):
    """
    Returns a DataFrame of tasks for the owner, best first, with
    score, signal values and a list of reasons for each task.
    """
    tasks = tasks.copy()
    tasks["email_dt"] = tasks["date"].map(parse_email_date)

    if now is None:
        known = [d for d in tasks["email_dt"] if d is not None]
        now = max(known) if known else datetime.now(timezone.utc)

    allowed = {"owner", "unclear"} if include_unclear else {"owner"}
    tasks = tasks[tasks["action_by"].isin(allowed)]

    rows = []
    for _, row in tasks.iterrows():
        kind = effective_type(row["email_type"], row["subject"], row["sender"])

        r_score, r_reason, age_days = recency_signal(row["email_dt"], now)
        fresh = freshness(age_days)
        d_score, d_reason, d_status = deadline_signal(row, now, fresh)
        u_score, u_reason = urgency_signal(row, fresh)
        t_score = TYPE_SCORE[kind]

        base = (
            WEIGHTS["deadline"] * d_score
            + WEIGHTS["urgency"] * u_score
            + WEIGHTS["recency"] * r_score
            + WEIGHTS["type"] * t_score
        )
        score = base * ACTOR_FACTOR.get(row["action_by"], 0.6)

        reasons = [r for r in (d_reason, u_reason) if r]
        if row["requested_by"]:
            reasons.append(f"Asked by {row['requested_by']}")
        if r_reason:
            reasons.append(r_reason)
        if kind == "broadcast":
            reasons.append("Mass announcement (sender), ranked lower")
        elif kind != row["email_type"]:
            reasons.append(f"Looks {kind} (subject), ranked lower")
        elif kind in ("newsletter", "marketing", "automated", "misdirected"):
            reasons.append(f"{kind.capitalize()} email, ranked lower")
        if row["action_by"] == "unclear":
            reasons.append("Not clear the task is yours")

        rows.append({
            **{k: row[k] for k in [
                "task_id", "email_id", "date", "sender", "subject",
                "description", "action_by", "requested_by", "evidence_quote",
                "deadline_text", "deadline_type", "deadline_date",
                "urgency_evidence",
            ]},
            "email_type": kind,
            "score": round(score, 4),
            "deadline_score": round(d_score, 3),
            "urgency_score": round(u_score, 3),
            "recency_score": round(r_score, 3),
            "type_score": round(t_score, 3),
            "deadline_status": d_status,
            "age_days": None if age_days is None else round(age_days, 1),
            "reasons": reasons,
        })

    ranked = pd.DataFrame(rows)
    if ranked.empty:
        return ranked, now

    ranked = ranked.sort_values(
        ["score", "deadline_score", "recency_score"], ascending=False
    ).reset_index(drop=True)
    ranked.insert(0, "rank", range(1, len(ranked) + 1))
    return ranked, now


def get_action_center(top=20, now=None):
    """Entry point for the web API: ranked tasks as a list of dicts."""
    ranked, now = rank_tasks(load_tasks(), now=now)
    return {
        "now": now.strftime("%Y-%m-%d"),
        "total": len(ranked),
        "tasks": ranked.head(top).to_dict("records"),
    }


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="ContextMail Action Center")
    parser.add_argument("--top", type=int, default=15)
    parser.add_argument("--now", default=None,
                        help="simulated current date YYYY-MM-DD "
                             "(default: date of the newest email)")
    parser.add_argument("--owner-only", action="store_true",
                        help="exclude tasks where it is unclear who must act")
    args = parser.parse_args()

    now = parse_day(args.now) if args.now else None
    ranked, now = rank_tasks(
        load_tasks(), now=now, include_unclear=not args.owner_only
    )

    if ranked.empty:
        print("No tasks for the owner. Run task_extraction.py first.")
        return

    export = ranked.copy()
    export["reasons"] = export["reasons"].map(" | ".join)
    export.to_csv(RANKED_CSV, index=False, encoding="utf-8-sig")

    print(f"ACTION CENTER  |  simulated today: {now.strftime('%d %b %Y')}  |  "
          f"{len(ranked)} tasks for the owner\n")

    for _, task in ranked.head(args.top).iterrows():
        print(f"#{task['rank']:<3} score {task['score']:.2f}   {task['description']}")
        print(f"      email {task['email_id']} from {task['sender']}  "
              f"| {str(task['subject'])[:50]}")
        for reason in task["reasons"]:
            print(f"      - {reason}")
        print()

    print(f"Saved {RANKED_CSV.name} with all {len(ranked)} ranked tasks.")


if __name__ == "__main__":
    main()
