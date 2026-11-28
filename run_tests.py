"""
ContextMail - quick retrieval test runner.

Runs a fixed set of test questions through get_context() and
checks whether the expected emails appear in the final sources.

Usage (from the project root):
    python run_tests.py              # retrieval only (fast, no Groq calls)
    python run_tests.py --answers    # also generate LLM answers
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import rag  # noqa: E402


# ------------------------------------------------------------
# Test questions and expected emails.
# Each entry in "expect" is a group of email IDs; the group
# passes if ANY of its IDs is in the final sources.
# (2492 and 797 are the same email stored twice in Enron.)
# ------------------------------------------------------------

TESTS = [
    {
        "query": "Which emails require urgent action regarding the FERC strategy?",
        "expect": [{"2492", "797"}, {"1016"}, {"1226"}],
        "top1": {"2492", "797"},
    },
    {
        "query": "What was discussed about the California power market?",
        "expect": [],
        "top1": None,
    },
    {
        "query": "What did Jeff Dasovich send about California?",
        "expect": [{"2492", "797"}, {"2480"}],
        "top1": None,
    },
    {
        "query": "What notices did Transwestern Pipeline post?",
        "expect": [{"1596"}, {"1927"}, {"2318"}, {"2"}],
        "top1": None,
    },
    {
        "query": "What were the action items from the Accenture meeting?",
        "expect": [{"2793"}],
        "top1": {"2793"},
    },
    {
        "query": "What did the emails say about the company's cricket tournament?",
        "expect": [],
        "top1": None,
    },
]


def main():
    with_answers = "--answers" in sys.argv

    model, collection, df, bm25 = rag.initialize_rag()

    total_checks = 0
    passed_checks = 0

    for number, test in enumerate(TESTS, start=1):
        query = test["query"]
        context, sources = rag.get_context(query, model, collection, df, bm25)
        found_ids = [str(s["email_id"]) for s in sources]

        print("\n" + "=" * 90)
        print(f"TEST {number}: {query}")
        print("=" * 90)

        for s in sources:
            ce = s.get("ce_score")
            ce_text = f"{ce:6.2f}" if ce is not None else "     -"
            print(
                f"  [{s['source_number']}] {str(s['email_id']):>5}  "
                f"ce={ce_text}  final={s['adjusted_score']:.3f}  "
                f"{str(s['sender'])[:28]:<28}  {str(s['subject'])[:35]}"
            )

        for group in test["expect"]:
            total_checks += 1
            hit = any(email_id in found_ids for email_id in group)
            passed_checks += hit
            label = "/".join(sorted(group))
            print(f"  {'PASS' if hit else 'FAIL'}  expected {label} in sources")

        if test["top1"]:
            total_checks += 1
            hit = bool(found_ids) and found_ids[0] in test["top1"]
            passed_checks += hit
            label = "/".join(sorted(test["top1"]))
            print(f"  {'PASS' if hit else 'FAIL'}  expected {label} ranked #1")

        if with_answers and sources:
            print("\n  ANSWER:")
            answer = rag.generate_answer(query, context)
            for line in answer.splitlines():
                print(f"    {line}")

    print("\n" + "=" * 90)
    print(f"CHECKS PASSED: {passed_checks} / {total_checks}")
    print("=" * 90)


if __name__ == "__main__":
    main()