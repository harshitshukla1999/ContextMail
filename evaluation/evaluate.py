"""
ContextMail - retrieval evaluation.

Compares four versions of the retrieval pipeline on a fixed set of
test questions and reports nDCG@5, MRR and Precision.

Usage (from the project root):
    python evaluation/evaluate.py          # run + label new emails + score
    python evaluation/evaluate.py run      # only run the four versions
    python evaluation/evaluate.py label    # only label unlabeled emails (Groq)
    python evaluation/evaluate.py score    # only compute metrics

Files in evaluation/:
    test_queries.json   questions (edit to add more)
    runs.json           what each version returned (generated)
    labels.json         relevance grades 0/1/2 (generated; EDIT to correct)
    labels_review.csv   readable copy of the labels (open in Excel)
    results.md          metrics table for the report (generated)
"""

import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402
from rank_bm25 import BM25Okapi  # noqa: E402

import rag  # noqa: E402

rag.DEBUG_RERANK = False  # keep output short

EVAL_DIR = Path(__file__).resolve().parent
QUERIES_FILE = EVAL_DIR / "test_queries.json"
RUNS_FILE = EVAL_DIR / "runs.json"
LABELS_FILE = EVAL_DIR / "labels.json"
REVIEW_FILE = EVAL_DIR / "labels_review.csv"
RESULTS_FILE = EVAL_DIR / "results.md"

K = 5
JUDGE_BATCH = 8        # emails per Groq judging call
BODY_CHARS = 900       # email body characters shown to the judge
PAUSE_SECONDS = 2      # pause between Groq calls (rate limits)

VARIANTS = ["baseline", "fixed_rrf", "fixed_rrf_rules", "cross_encoder"]
VARIANT_NAMES = {
    "baseline": "Baseline (original hybrid RRF)",
    "fixed_rrf": "Fixed BM25 + RRF",
    "fixed_rrf_rules": "Fixed BM25 + RRF + urgency/penalty",
    "cross_encoder": "Fixed BM25 + RRF + cross-encoder (current)",
}


# ============================================================
# FILE HELPERS
# ============================================================

def load_json(path, default):
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return default


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


# ============================================================
# BASELINE: the pipeline as it was before today's fixes
#   - BM25 tokenised with .split() (punctuation attached)
#   - no sender/subject in BM25
#   - zero-score BM25 results still ranked
#   - top 30 per retriever, RRF, first 5 distinct emails
# ============================================================

class Baseline:
    def __init__(self, df):
        self.df = df
        self.bm25 = BM25Okapi([str(t).lower().split() for t in df["text"]])

    def rank(self, query, model, collection):
        semantic = rag.semantic_search(query, model, collection, top_k=30)

        scores = self.bm25.get_scores(query.lower().split())
        top = scores.argsort()[::-1][:30]
        bm25_results = [
            {"chunk_id": str(self.df.iloc[i]["chunk_id"]), "rank": r}
            for r, i in enumerate(top, start=1)
        ]

        fused = rag.reciprocal_rank_fusion(semantic, bm25_results)
        ids = [cid for cid, _ in fused]
        got = collection.get(ids=ids, include=["metadatas"])
        meta = dict(zip(got["ids"], got["metadatas"]))

        ranked, seen = [], set()
        for cid, _ in fused:
            email_id = str((meta.get(cid) or {}).get("email_id", cid))
            if email_id in seen:
                continue
            seen.add(email_id)
            ranked.append(email_id)
            if len(ranked) >= K:
                break
        return ranked


# ============================================================
# RUN ONE VERSION
# ============================================================

def run_variant(variant, query, model, collection, df, bm25, baseline):
    if variant == "baseline":
        return baseline.rank(query, model, collection)

    saved = (rag.USE_CROSS_ENCODER, rag.URGENCY_WEIGHT, rag.noise_penalty)
    try:
        if variant in ("fixed_rrf", "fixed_rrf_rules"):
            rag.USE_CROSS_ENCODER = False
        if variant == "fixed_rrf":
            rag.URGENCY_WEIGHT = 0.0
            rag.noise_penalty = lambda *args, **kwargs: 0.0

        _, sources = rag.get_context(query, model, collection, df, bm25)
    finally:
        rag.USE_CROSS_ENCODER, rag.URGENCY_WEIGHT, rag.noise_penalty = saved

    return [str(s["email_id"]) for s in sources][:K]


def step_run(queries):
    model, collection, df, bm25 = rag.initialize_rag()
    baseline = Baseline(df)
    runs = {}

    for q in queries:
        print(f"\n{q['id']}: {q['query']}")
        runs[q["id"]] = {}
        for variant in VARIANTS:
            ranked = run_variant(
                variant, q["query"], model, collection, df, bm25, baseline
            )
            runs[q["id"]][variant] = ranked
            print(f"  {variant:<16} {ranked}")

    save_json(RUNS_FILE, runs)
    print(f"\nSaved {RUNS_FILE.name}")


# ============================================================
# LABEL WITH LLM-AS-JUDGE (Groq)
# ============================================================

JUDGE_SYSTEM = """You are a strict relevance assessor for an email search system.

For each email, grade how useful it is for answering the user's question:
2 = highly relevant: directly answers the question or is a primary source for it
1 = partially relevant: same specific topic and useful background, but does not answer it
0 = not relevant: different topic, or only a passing mention of a keyword

Rules:
- Judge only from the email shown.
- If the question asks for a specific property (urgent action, sent by a
  specific person, action items, a deadline), the email must have that
  property to receive 2.
- News digests that merely mention a keyword get 0 or 1, not 2.

Respond with ONLY a JSON object mapping each email id (as a string) to its
grade (0, 1 or 2). Example: {"123": 2, "456": 0}"""


def parse_json_object(text):
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("No JSON object in judge response")
    return json.loads(text[start:end + 1])


def judge_batch(query, email_ids, email_lookup):
    blocks = []
    for email_id in email_ids:
        row = email_lookup.get(email_id)
        if row is None:
            blocks.append(f"EMAIL ID: {email_id}\n(Email text not available)")
            continue
        body = str(row["clean_body"])[:BODY_CHARS]
        blocks.append(
            f"EMAIL ID: {email_id}\n"
            f"From: {row['sender']}\n"
            f"Date: {row['date']}\n"
            f"Subject: {row['subject']}\n"
            f"Body:\n{body}"
        )

    user_prompt = (
        f"Question: {query}\n\nEmails:\n\n"
        + "\n\n---\n\n".join(blocks)
        + "\n\nReturn the JSON object now."
    )

    for attempt in range(4):
        try:
            response = rag.client.chat.completions.create(
                model=rag.LLM_MODEL,
                messages=[
                    {"role": "system", "content": JUDGE_SYSTEM},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0,
            )
            data = parse_json_object(response.choices[0].message.content)
            grades = {}
            for key, value in data.items():
                key = str(key)
                if key in email_ids and int(value) in (0, 1, 2):
                    grades[key] = int(value)
            return grades
        except Exception as error:
            wait = 15 * (attempt + 1)
            print(f"    judge call failed ({error}); retrying in {wait}s")
            time.sleep(wait)

    return {}


def step_label(queries):
    runs = load_json(RUNS_FILE, None)
    if runs is None:
        print("No runs.json yet. Run:  python evaluation/evaluate.py run")
        return

    labels = load_json(LABELS_FILE, {})

    emails = pd.read_csv(rag.EMAILS_FILE).fillna("")
    email_lookup = {
        str(row["email_id"]): row for _, row in emails.iterrows()
    }

    for q in queries:
        qid = q["id"]
        pool = []
        for variant in VARIANTS:
            for email_id in runs.get(qid, {}).get(variant, []):
                if email_id not in pool:
                    pool.append(email_id)

        query_labels = labels.setdefault(qid, {})
        todo = [e for e in pool if e not in query_labels]

        if not todo:
            continue

        print(f"{qid}: judging {len(todo)} emails")
        for i in range(0, len(todo), JUDGE_BATCH):
            batch = todo[i:i + JUDGE_BATCH]
            grades = judge_batch(q["query"], batch, email_lookup)
            query_labels.update(grades)
            missing = [e for e in batch if e not in grades]
            if missing:
                print(f"    not labeled (will count as 0): {missing}")
            save_json(LABELS_FILE, labels)
            time.sleep(PAUSE_SECONDS)

    # Readable copy for checking in Excel
    rows = []
    for q in queries:
        for email_id, grade in labels.get(q["id"], {}).items():
            row = email_lookup.get(email_id)
            rows.append({
                "query_id": q["id"],
                "query": q["query"],
                "email_id": email_id,
                "grade": grade,
                "sender": row["sender"] if row is not None else "",
                "subject": row["subject"] if row is not None else "",
            })
    pd.DataFrame(rows).to_csv(REVIEW_FILE, index=False, encoding="utf-8-sig")
    print(f"\nSaved {LABELS_FILE.name} and {REVIEW_FILE.name}")


# ============================================================
# METRICS
# ============================================================

def dcg(grades):
    return sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(grades))


def ndcg_at_k(ranked, labels):
    gains = [labels.get(e, 0) for e in ranked[:K]]
    ideal = sorted(labels.values(), reverse=True)[:K]
    ideal_dcg = dcg(ideal)
    return dcg(gains) / ideal_dcg if ideal_dcg > 0 else None


def reciprocal_rank(ranked, labels):
    for position, email_id in enumerate(ranked[:K], start=1):
        if labels.get(email_id, 0) >= 1:
            return 1 / position
    return 0.0


def precision(ranked, labels):
    shown = ranked[:K]
    if not shown:
        return 0.0
    return sum(labels.get(e, 0) >= 1 for e in shown) / len(shown)


def mean(values):
    return sum(values) / len(values) if values else float("nan")


def step_score(queries):
    runs = load_json(RUNS_FILE, None)
    labels = load_json(LABELS_FILE, None)
    if runs is None or labels is None:
        print("Need runs.json and labels.json. Run the full evaluation first.")
        return

    groups = {"all": [], "tuning": [], "held_out": []}
    no_answer = []

    for q in queries:
        qlabels = labels.get(q["id"], {})
        has_relevant = any(g >= 1 for g in qlabels.values())
        if q.get("expect_no_answer") or not has_relevant:
            no_answer.append(q)
            continue
        groups["all"].append(q)
        groups[q["set"]].append(q)

    lines = []
    lines.append("# ContextMail retrieval evaluation\n")
    lines.append(
        f"Answerable questions: {len(groups['all'])} "
        f"(tuning {len(groups['tuning'])}, held-out {len(groups['held_out'])}). "
        f"Metrics at k={K}. Relevance labels: LLM-as-judge (0/1/2), "
        f"pooled from all versions.\n"
    )

    for group_name in ("all", "held_out", "tuning"):
        qs = groups[group_name]
        if not qs:
            continue
        lines.append(f"\n## {group_name.replace('_', '-')} questions ({len(qs)})\n")
        lines.append("| Version | nDCG@5 | MRR | Precision |")
        lines.append("|---|---|---|---|")
        for variant in VARIANTS:
            ndcgs, rrs, precs = [], [], []
            for q in qs:
                ranked = runs[q["id"]][variant]
                qlabels = labels.get(q["id"], {})
                value = ndcg_at_k(ranked, qlabels)
                if value is not None:
                    ndcgs.append(value)
                rrs.append(reciprocal_rank(ranked, qlabels))
                precs.append(precision(ranked, qlabels))
            lines.append(
                f"| {VARIANT_NAMES[variant]} | {mean(ndcgs):.3f} | "
                f"{mean(rrs):.3f} | {mean(precs):.3f} |"
            )

    if no_answer:
        lines.append("\n## Questions with no relevant email\n")
        lines.append("Number of sources each version returned (fewer is better):\n")
        lines.append("| Question | " + " | ".join(VARIANTS) + " |")
        lines.append("|---|" + "---|" * len(VARIANTS))
        for q in no_answer:
            counts = [str(len(runs[q["id"]][v])) for v in VARIANTS]
            lines.append(f"| {q['id']} | " + " | ".join(counts) + " |")

    lines.append("\n## Per-question nDCG@5\n")
    lines.append("| Question | " + " | ".join(VARIANTS) + " |")
    lines.append("|---|" + "---|" * len(VARIANTS))
    for q in groups["all"]:
        qlabels = labels.get(q["id"], {})
        cells = []
        for variant in VARIANTS:
            value = ndcg_at_k(runs[q["id"]][variant], qlabels)
            cells.append(f"{value:.2f}" if value is not None else "-")
        lines.append(f"| {q['id']} ({q['set']}) | " + " | ".join(cells) + " |")

    report = "\n".join(lines)
    RESULTS_FILE.write_text(report, encoding="utf-8")
    print("\n" + report)
    print(f"\nSaved {RESULTS_FILE.name}")


# ============================================================
# MAIN
# ============================================================

def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    queries = load_json(QUERIES_FILE, None)
    if queries is None:
        print(f"Missing {QUERIES_FILE}")
        return

    if mode in ("all", "run"):
        step_run(queries)
    if mode in ("all", "label"):
        step_label(queries)
    if mode in ("all", "score"):
        step_score(queries)


if __name__ == "__main__":
    main()