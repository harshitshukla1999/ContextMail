"""
Apply manual corrections to the LLM-judge labels after spot-checking.

Usage (from the project root):
    python evaluation/fix_labels.py
    python evaluation/evaluate.py score
"""

import json
from pathlib import Path

LABELS_FILE = Path(__file__).resolve().parent / "labels.json"

# (query_id, email_id): (correct_grade, reason)
FIXES = {
    ("q01", "2492"): (2, "the urgent FERC strategy request itself"),
    ("q01", "797"):  (2, "duplicate of 2492"),
    ("q03", "2715"): (0, "sent by Stephanie Miller, not Jeff Dasovich"),
    ("q12", "49"):   (1, "same sign-off review thread, related objectives"),
    ("q13", "987"):  (1, "BRM simulation deal with Accenture, related"),
    ("q14", "386"):  (2, "the Reliant letter to Gov. Davis itself"),
    ("q15", "822"):  (2, "ISO super peak market announcement"),
    ("q15", "2449"): (2, "ISO super peak market announcement"),
    ("q15", "2801"): (2, "ISO super peak market announcement"),
    ("q17", "2265"): (2, "the CMR stakeholder meeting agenda itself"),
}


def main():
    labels = json.loads(LABELS_FILE.read_text(encoding="utf-8"))

    changed = 0
    for (qid, email_id), (grade, reason) in FIXES.items():
        old = labels.get(qid, {}).get(email_id)
        if old is None:
            print(f"SKIP  {qid} {email_id}: not in labels.json")
            continue
        if old == grade:
            print(f"OK    {qid} {email_id}: already {grade}")
            continue
        labels[qid][email_id] = grade
        changed += 1
        print(f"FIX   {qid} {email_id}: {old} -> {grade}  ({reason})")

    LABELS_FILE.write_text(
        json.dumps(labels, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    total = sum(len(v) for v in labels.values())
    print(f"\nCorrected {changed} of {total} labels. Saved {LABELS_FILE.name}.")


if __name__ == "__main__":
    main()