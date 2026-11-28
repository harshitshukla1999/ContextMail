"""
ContextMail - web API (FastAPI) + HTML frontend.

Run from the project root:
    uvicorn api:app --port 8000

Then open http://localhost:8000 in a browser.

Endpoints (all return JSON):
    GET /api/health
    GET /api/tasks?top=50&owner_only=false&now=YYYY-MM-DD   Action Center
    GET /api/search?q=...&answer=true                       Search & Ask
    GET /api/emails?q=...&email_type=...                    processed emails
    GET /api/email/{email_id}                               one email + extraction
    GET /api/evaluation                                     retrieval metrics
"""

import json
import math
import re
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.staticfiles import StaticFiles

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR / "src"))

import action_center  # noqa: E402
import loaders  # noqa: E402
import rag  # noqa: E402

EXTRACTIONS_FILE = BASE_DIR / "data" / "processed" / "extractions.jsonl"
RESULTS_FILE = BASE_DIR / "evaluation" / "results.md"
WEB_DIR = BASE_DIR / "web"

STATE = {}


# ============================================================
# STARTUP: load models and data once
# ============================================================

@asynccontextmanager
async def lifespan(app):
    print("Loading ContextMail (models, indexes, emails)...")
    model, collection, chunks_df, bm25 = rag.initialize_rag()
    STATE.update(model=model, collection=collection, chunks_df=chunks_df, bm25=bm25)

    emails = loaders.load_emails()
    STATE["emails"] = emails.set_index("email_id", drop=False)
    print("ContextMail ready: open http://localhost:8000")
    yield
    STATE.clear()


app = FastAPI(title="ContextMail", lifespan=lifespan)


# ============================================================
# HELPERS
# ============================================================

def clean(value):
    """Make values JSON-safe (NaN -> None, numpy -> Python)."""
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if hasattr(value, "item") and not isinstance(value, (str, bytes)):
        try:
            value = value.item()
        except (ValueError, AttributeError):
            pass
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return value


def load_extractions():
    records = {}
    if EXTRACTIONS_FILE.exists():
        with EXTRACTIONS_FILE.open(encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    record = json.loads(line)
                    records[str(record["email_id"])] = record
    return records


def email_header(email_id):
    emails = STATE["emails"]
    if email_id not in emails.index:
        return None
    row = emails.loc[email_id]
    return {
        "email_id": email_id,
        "date": row["date"],
        "sender": row["sender"],
        "receiver": row["receiver"],
        "subject": row["subject"],
        "source_file": row["source_file"],
    }


def parse_markdown_tables(text):
    """Turn results.md into sections of {title, note, header, rows}."""
    sections, current = [], None
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("## "):
            current = {"title": stripped[3:], "notes": [], "header": [], "rows": []}
            sections.append(current)
        elif current is None:
            continue
        elif stripped.startswith("|"):
            cells = [c.strip() for c in stripped.strip("|").split("|")]
            if all(set(c) <= {"-", ":"} for c in cells):
                continue
            if not current["header"]:
                current["header"] = cells
            else:
                current["rows"].append(cells)
        elif stripped:
            current["notes"].append(stripped)
    return sections


# ============================================================
# API
# ============================================================

@app.get("/api/health")
def health():
    analysed = len(load_extractions())
    open_tasks = 0
    if action_center.TASKS_CSV.exists():
        ranked, _ = action_center.rank_tasks(action_center.load_tasks())
        open_tasks = len(ranked)
    return {
        "status": "ok",
        "emails": len(STATE.get("emails", [])),
        "chunks": len(STATE.get("chunks_df", [])),
        "analysed": analysed,
        "tasks": open_tasks,
    }


@app.get("/api/tasks")
def tasks(
    top: int = Query(50, ge=1, le=500),
    owner_only: bool = False,
    now: str | None = None,
):
    if not action_center.TASKS_CSV.exists():
        raise HTTPException(404, "tasks.csv not found. Run src/task_extraction.py first.")

    simulated_now = action_center.parse_day(now) if now else None
    ranked, used_now = action_center.rank_tasks(
        action_center.load_tasks(), now=simulated_now, include_unclear=not owner_only
    )
    return clean({
        "now": used_now.strftime("%Y-%m-%d"),
        "total": len(ranked),
        "tasks": ranked.head(top).to_dict("records") if len(ranked) else [],
    })


# Questions about priorities ("what should I do today?") are answered from
# the Action Center ranking, not from topic search: topic search finds emails
# that MENTION work, not the tasks that are actually waiting for the owner.
PRIORITY_QUESTION = re.compile(
    r"\b(most important|most imp|important (work|tasks?|things?)|priorit|"
    r"what should i (do|work on|handle|focus)|handle first|focus on|"
    r"to-?do|my tasks|pending|what'?s due|due (today|soon|this week)|"
    r"urgent (work|tasks?|things?)|work for today|tasks? for today|today'?s (work|tasks?))",
    re.IGNORECASE,
)

# Cross-encoder scores below this mean even the best email is a weak match
LOW_CONFIDENCE_CE = -5.0


def is_priority_question(question):
    return bool(PRIORITY_QUESTION.search(question))


def priority_answer(question, top=5):
    ranked, now = action_center.rank_tasks(action_center.load_tasks())
    if ranked.empty:
        return {"query": question, "mode": "action_center", "answer":
                "There are no extracted tasks yet. Run task_extraction.py first.",
                "answer_error": None, "low_confidence": False, "sources": []}

    tasks = ranked.head(top).to_dict("records")
    sources, source_of_email, lines = [], {}, []

    for task in tasks:
        email_id = str(task["email_id"])
        if email_id not in source_of_email:
            source_of_email[email_id] = len(sources) + 1
            header = email_header(email_id) or {}
            sources.append({
                "source_number": source_of_email[email_id],
                "email_id": email_id,
                "date": task["date"],
                "sender": task["sender"],
                "receiver": header.get("receiver", ""),
                "subject": task["subject"],
                "priority_score": task["score"],
                "deadline_status": task["deadline_status"],
            })
        reason = task["reasons"][0] if task["reasons"] else ""
        lines.append(
            f"* **{task['description']}**: {reason} "
            f"[SOURCE {source_of_email[email_id]}]"
        )

    answer = (
        f"Based on your Action Center (today: {now.strftime('%d %b %Y')}), "
        f"these are the most important things to handle, in order:\n"
        + "\n".join(lines)
        + f"\nThere are {len(ranked)} open tasks in total; "
        "the Action Center shows all of them with the reasons for each rank."
    )
    return {"query": question, "mode": "action_center", "answer": answer,
            "answer_error": None, "low_confidence": False, "sources": sources}


@app.get("/api/search")
def search(q: str = Query(..., min_length=2, max_length=500), answer: bool = True):
    if is_priority_question(q):
        return clean(priority_answer(q))

    context, sources = rag.get_context(
        q, STATE["model"], STATE["collection"], STATE["chunks_df"], STATE["bm25"]
    )

    for source in sources:  # missing subjects are stored as "nan" in the index
        for field in ("subject", "sender", "receiver"):
            if str(source.get(field, "")).strip().lower() in ("nan", "none", "unknown"):
                source[field] = ""

    best_ce = max(
        (s["ce_score"] for s in sources if s.get("ce_score") is not None),
        default=None,
    )
    result = {
        "query": q,
        "mode": "search",
        "answer": None,
        "answer_error": None,
        "low_confidence": best_ce is not None and best_ce < LOW_CONFIDENCE_CE,
        "sources": sources,
    }

    if not sources:
        result["answer"] = "No relevant emails were found for this question."
    elif answer:
        try:
            result["answer"] = rag.generate_answer(q, context)
        except Exception as error:  # Groq unavailable or rate limited
            result["answer_error"] = f"Could not generate an answer: {error}"

    return clean(result)


@app.get("/api/emails")
def emails(q: str = "", email_type: str = "", with_tasks: bool = False):
    extractions = load_extractions()
    query = q.strip().lower()
    items = []

    for email_id, record in extractions.items():
        header = email_header(email_id)
        if header is None:
            continue
        extraction = record.get("extraction") or {}
        kind = extraction.get("email_type", "")
        task_count = len(extraction.get("tasks", []))

        if email_type and kind != email_type:
            continue
        if with_tasks and task_count == 0:
            continue
        if query and query not in (
            f"{header['subject']} {header['sender']} {extraction.get('summary', '')}"
        ).lower():
            continue

        items.append({
            **header,
            "email_type": kind,
            "summary": extraction.get("summary", ""),
            "task_count": task_count,
            "status": record.get("status", ""),
        })

    items.sort(key=lambda item: int(item["email_id"]))
    return clean({"total": len(items), "emails": items})


@app.get("/api/email/{email_id}")
def email_detail(email_id: str):
    header = email_header(email_id)
    if header is None:
        raise HTTPException(404, f"Email {email_id} not found")

    row = STATE["emails"].loc[email_id]
    record = load_extractions().get(email_id)

    return clean({
        **header,
        "body": row["clean_body"] or row["body"],
        "extraction": record.get("extraction") if record else None,
        "extraction_status": record.get("status") if record else "not_processed",
        "owner_role": record.get("owner_role") if record else None,
        "duplicate_of": record.get("duplicate_of") if record else None,
        "dropped_tasks": record.get("dropped_tasks", 0) if record else 0,
    })


@app.get("/api/evaluation")
def evaluation():
    if not RESULTS_FILE.exists():
        raise HTTPException(404, "evaluation/results.md not found. Run evaluation/evaluate.py.")
    text = RESULTS_FILE.read_text(encoding="utf-8")
    intro = [
        line.strip() for line in text.split("\n## ")[0].splitlines()
        if line.strip() and not line.startswith("#")
    ]
    return {"intro": intro, "sections": parse_markdown_tables(text)}


# ============================================================
# FRONTEND (static HTML/CSS/JS from web/)
# ============================================================

app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")