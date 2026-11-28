from pathlib import Path
import hashlib
import os
import re

import chromadb
import pandas as pd
from dotenv import load_dotenv
from groq import Groq
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder


# ============================================================
# PATHS & CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

CHUNKS_FILE = BASE_DIR / "data" / "processed" / "email_chunks.csv"
EMAILS_FILE = BASE_DIR / "data" / "processed" / "structured_emails_cleaned.csv"
VECTOR_STORE_DIR = BASE_DIR / "vectorstore"

COLLECTION_NAME = "contextmail_emails"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "openai/gpt-oss-120b"

# Candidate generation: results taken from EACH retriever.
# Wider than before (30) so good emails just outside the
# top 30 of one retriever (e.g. 2793 at BM25 rank 31) reach
# the cross-encoder.
RETRIEVAL_K = 40
FINAL_K = 5

# ------------------------------------------------------------
# Cross-encoder reranker
# Reads the query and each candidate email TOGETHER and scores
# how well they match. Much more accurate than RRF alone,
# especially when semantic search and BM25 disagree.
# ------------------------------------------------------------

USE_CROSS_ENCODER = True
CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
CROSS_ENCODER_MAX_LENGTH = 256   # tokens per (query, email) pair

# ------------------------------------------------------------
# Reranking settings (tune these using the debug table)
# ------------------------------------------------------------

RERANK_POOL = 60                # max distinct emails sent to the reranker
URGENCY_WEIGHT = 0.25           # share of final score given to urgency
MAX_URGENCY_RAW = 3.0           # raw urgency score treated as "fully urgent"
MIN_RELATIVE_RELEVANCE = 0.55   # drop emails far weaker than the best match
CE_MIN_LOGIT = -8.0             # drop emails the cross-encoder clearly rejects
DEBUG_ROWS = 15                 # rows shown in the debug table

# Turn on with:  $env:CONTEXTMAIL_DEBUG = "1"
DEBUG_RERANK = os.getenv("CONTEXTMAIL_DEBUG") == "1"


# ============================================================
# GROQ SETUP
# ============================================================

load_dotenv(BASE_DIR / ".env")

api_key = os.environ.get("GROQ_API_KEY")

if not api_key:
    raise ValueError(
        "GROQ_API_KEY not found. "
        "Make sure your .env file contains GROQ_API_KEY."
    )

client = Groq(api_key=api_key)


# ============================================================
# TOKENIZER (shared by BM25 index and BM25 queries)
# ============================================================

def tokenize(text):
    """
    Lowercase and keep only word characters, so "FERC," or
    "(FERC)" match the query word "ferc".
    """
    return re.findall(r"\w+", str(text).lower())


# ============================================================
# LOAD BM25 INDEX
# ============================================================

def load_bm25():
    df = pd.read_csv(CHUNKS_FILE)

    # Sender and subject are not in the chunk text, so names
    # like "Dasovich" or domains like "accenture" were not
    # searchable. Add them to the BM25 text (in memory only).
    emails = pd.read_csv(
        EMAILS_FILE,
        usecols=["email_id", "sender", "subject"]
    ).fillna("")
    header_lookup = {
        int(row.email_id): f"{row.sender} {row.subject}"
        for row in emails.itertuples()
    }

    def header_for(chunk_id):
        try:
            email_id = int(str(chunk_id).split("_")[0])
        except ValueError:
            return ""
        return header_lookup.get(email_id, "")

    tokenized_documents = [
        tokenize(f"{header_for(chunk_id)} {text}")
        for chunk_id, text in zip(df["chunk_id"], df["text"])
    ]

    bm25 = BM25Okapi(tokenized_documents)

    return df, bm25


# ============================================================
# BM25 SEARCH
# ============================================================

def bm25_search(query, df, bm25, top_k=RETRIEVAL_K):

    query_tokens = tokenize(query)

    if not query_tokens:
        return []

    scores = bm25.get_scores(query_tokens)

    top_indexes = scores.argsort()[::-1][:top_k]

    results = []
    rank = 0

    for index in top_indexes:

        # Chunks with score 0 share no words with the query.
        if scores[index] <= 0:
            break

        rank += 1

        results.append({
            "chunk_id": str(df.iloc[index]["chunk_id"]),
            "rank": rank,
            "score": float(scores[index])
        })

    return results


# ============================================================
# SEMANTIC SEARCH
# ============================================================

def semantic_search(
    query,
    model,
    collection,
    top_k=RETRIEVAL_K
):

    query_embedding = model.encode(query).tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k
    )

    chunk_ids = results["ids"][0]

    semantic_results = []

    for rank, chunk_id in enumerate(chunk_ids, start=1):

        semantic_results.append({
            "chunk_id": str(chunk_id),
            "rank": rank
        })

    return semantic_results


# ============================================================
# RECIPROCAL RANK FUSION
# ============================================================

def reciprocal_rank_fusion(
    semantic_results,
    bm25_results,
    k=60
):

    scores = {}

    for result in semantic_results:

        chunk_id = result["chunk_id"]

        if chunk_id not in scores:
            scores[chunk_id] = {
                "semantic_rank": None,
                "bm25_rank": None,
                "rrf_score": 0.0
            }

        scores[chunk_id]["semantic_rank"] = result["rank"]
        scores[chunk_id]["rrf_score"] += 1 / (k + result["rank"])

    for result in bm25_results:

        chunk_id = result["chunk_id"]

        if chunk_id not in scores:
            scores[chunk_id] = {
                "semantic_rank": None,
                "bm25_rank": None,
                "rrf_score": 0.0
            }

        scores[chunk_id]["bm25_rank"] = result["rank"]
        scores[chunk_id]["rrf_score"] += 1 / (k + result["rank"])

    ranked_results = sorted(
        scores.items(),
        key=lambda x: x[1]["rrf_score"],
        reverse=True
    )

    return ranked_results


# ============================================================
# CROSS-ENCODER (loaded once, on first use)
# ============================================================

_reranker = None
_reranker_failed = False


def get_reranker():
    """
    Load the cross-encoder once. If it cannot be loaded
    (e.g. no internet on first download), fall back to RRF.
    """
    global _reranker, _reranker_failed

    if not USE_CROSS_ENCODER or _reranker_failed:
        return None

    if _reranker is None:
        try:
            print("Loading cross-encoder reranker...")
            _reranker = CrossEncoder(
                CROSS_ENCODER_MODEL,
                max_length=CROSS_ENCODER_MAX_LENGTH
            )
        except Exception as error:
            print(
                f"WARNING: cross-encoder unavailable ({error}). "
                "Falling back to RRF ranking."
            )
            _reranker_failed = True
            return None

    return _reranker


def cross_encoder_text(document, metadata):
    """Text the cross-encoder reads for one candidate email."""
    sender = metadata.get("sender", "") or ""
    subject = metadata.get("subject", "") or ""
    return f"From: {sender}\nSubject: {subject}\n\n{document}"


# ============================================================
# RERANKING SIGNALS
# ============================================================

ACTION_QUERY_TERMS = [
    "urgent", "urgently", "asap", "immediate", "immediately",
    "time-sensitive", "action", "respond", "reply", "follow up",
    "follow-up", "pending", "deadline", "priority", "prioritize",
    "need to", "needs attention", "handle first",
]

# Words describing email properties (urgency, "which emails")
# rather than the topic. Removed only for the cross-encoder.
CE_META_PATTERNS = [
    r"\b(which|what) emails?\b",
    r"\bemails?\b",
    r"\brequires?\b",
    r"\burgent(ly)?\b",
    r"\basap\b",
    r"\bimmediate(ly)?\b",
    r"\btime-sensitive\b",
    r"\baction\b(?!\s+items?)",   # keep "action items"
    r"\bneeds? attention\b",
]


def topic_query(query):
    """Topic-only version of the query for the cross-encoder."""
    q = query
    for pattern in CE_META_PATTERNS:
        q = re.sub(pattern, " ", q, flags=re.IGNORECASE)
    q = re.sub(r"\s+", " ", q).strip(" ?.,")
    # If almost nothing is left, use the original query
    return q if len(tokenize(q)) >= 2 else query
def is_action_query(query):
    """True when the user is asking what needs action or attention."""
    q = query.lower()
    return any(term in q for term in ACTION_QUERY_TERMS)


def urgency_rerank_score(query, document, subject=""):
    """
    Raw urgency score for queries that ask about urgent actions.
    Returns 0.0 when the query is not about urgency.
    It is normalised to 0-1 inside get_context.
    """
    query_lower = query.lower()
    text = f"{subject} {document}".lower()

    urgency_query = any(term in query_lower for term in [
        "urgent", "urgently", "asap", "immediate",
        "immediately", "require urgent action",
        "requires urgent action", "time-sensitive"
    ])

    if not urgency_query:
        return 0.0

    score = 0.0

    urgency_patterns = [
        r"\bvery quickly\b",
        r"\bas soon as possible\b",
        r"\bimmediately\b",
        r"\burgent(?:ly)?\b",
        r"\basap\b",
        r"\bby (today|tomorrow|monday|tuesday|wednesday|thursday|friday)\b"
    ]
    for pattern in urgency_patterns:
        if re.search(pattern, text):
            score += 1.0

    action_patterns = [
        r"\bplease (send|review|complete|confirm|provide|prepare|submit)\b",
        r"\bneed to (send|review|complete|confirm|provide|prepare|submit)\b",
        r"\bwe need to\b",
        r"\baction required\b",
        r"\bdeadline\b"
    ]
    for pattern in action_patterns:
        if re.search(pattern, text):
            score += 0.5

    return score


def noise_penalty(document, subject="", sender=""):
    """
    Penalty (0.0 - 0.6) for emails that are rarely actionable:
    automated notices, marketing, misdirected-email notices,
    and link-only messages. Only applied to action queries.
    """
    text = f"{subject} {document}".lower()
    sender = (sender or "").lower()
    penalty = 0.0

    if re.search(
        r"(no-?reply|notice|announce|newsletter|mailer|alerts?)@",
        sender
    ):
        penalty += 0.3

    if re.search(
        r"\bunsubscribe\b|\bspecial offer\b|\blimited time offer\b"
        r"|\bto opt out\b|\bno longer wish to receive\b",
        text
    ):
        penalty += 0.3

    if re.search(
        r"(sent|received)( to you)? in error|misdirected"
        r"|wrong (address|recipient)",
        text
    ):
        penalty += 0.4

    has_link = re.search(r"https?://", document or "")
    words = re.sub(r"https?://\S+", "", document or "").split()
    if has_link and len(words) < 15:
        penalty += 0.2

    return min(penalty, 0.6)


def _print_rerank_table(query, candidates, used_cross_encoder):
    width = 112
    print("\n" + "=" * width)
    mode = "cross-encoder" if used_cross_encoder else "RRF only"
    print(f"RERANK DEBUG ({mode})  |  query: {query}")
    print("=" * width)
    print(
        f"{'email_id':>8}  {'sem':>4}  {'bm25':>4}  {'rrf':>8}  "
        f"{'ce':>7}  {'relev':>6}  {'urg_raw':>7}  {'urg':>5}  "
        f"{'penalty':>7}  {'final':>6}  subject"
    )
    print("-" * width)
    for c in candidates[:DEBUG_ROWS]:
        r = c["result"]
        subject = str(c["metadata"].get("subject", ""))[:30]
        sem = r.get("semantic_rank")
        bm = r.get("bm25_rank")
        ce = r.get("ce_score")
        print(
            f"{str(c['metadata'].get('email_id', '?')):>8}  "
            f"{str(sem if sem is not None else '-'):>4}  "
            f"{str(bm if bm is not None else '-'):>4}  "
            f"{r['rrf_score']:>8.5f}  "
            f"{(f'{ce:.2f}' if ce is not None else '-'):>7}  "
            f"{r['relevance']:>6.3f}  "
            f"{r['urgency_bonus']:>7.2f}  {r['urgency_norm']:>5.2f}  "
            f"{r['penalty']:>7.2f}  {r['adjusted_score']:>6.3f}  {subject}"
        )
    if len(candidates) > DEBUG_ROWS:
        print(f"... {len(candidates) - DEBUG_ROWS} more candidates not shown")
    print("=" * width + "\n")


# ============================================================
# RETRIEVE CONTEXT + SOURCE INFORMATION
# ============================================================

def get_context(
    query,
    model,
    collection,
    df,
    bm25
):
    # --------------------------------------------------------
    # 1-3. Semantic search + BM25 + RRF fusion
    #      (candidate generation)
    # --------------------------------------------------------

    semantic_results = semantic_search(query, model, collection)
    bm25_results = bm25_search(query, df, bm25)
    hybrid_results = reciprocal_rank_fusion(semantic_results, bm25_results)

    if not hybrid_results:
        return "", []

    # --------------------------------------------------------
    # 4. Fetch all candidate chunks from ChromaDB in ONE call
    # --------------------------------------------------------

    chunk_ids = [chunk_id for chunk_id, _ in hybrid_results]
    fetched = collection.get(
        ids=chunk_ids,
        include=["documents", "metadatas"]
    )
    chunk_lookup = {
        cid: (doc or "", meta or {})
        for cid, doc, meta in zip(
            fetched["ids"],
            fetched["documents"],
            fetched["metadatas"]
        )
    }

    # --------------------------------------------------------
    # 5. Group by email: keep each email's best chunk only,
    #    and skip identical content under different IDs.
    # --------------------------------------------------------

    candidates = []
    seen_email_ids = set()
    seen_content = set()

    for chunk_id, result in hybrid_results:
        if chunk_id not in chunk_lookup:
            continue

        document, metadata = chunk_lookup[chunk_id]

        email_id = metadata.get("email_id")
        email_key = str(email_id) if email_id is not None else chunk_id

        normalized_text = re.sub(r"\s+", " ", document).strip().lower()
        content_hash = hashlib.sha256(
            normalized_text.encode("utf-8")
        ).hexdigest()

        if email_key in seen_email_ids or content_hash in seen_content:
            continue

        seen_email_ids.add(email_key)
        seen_content.add(content_hash)

        candidates.append({
            "chunk_id": chunk_id,
            "result": dict(result),
            "document": document,
            "metadata": metadata,
        })

        if len(candidates) >= RERANK_POOL:
            break

    if not candidates:
        return "", []

    # --------------------------------------------------------
    # 6. Relevance score (0-1)
    #    With cross-encoder: min-max normalised CE scores
    #    Fallback:           RRF relative to the best candidate
    # --------------------------------------------------------

    reranker = get_reranker()
    used_cross_encoder = reranker is not None

    if used_cross_encoder:
        ce_query = query
        if DEBUG_RERANK:
            print(f"Cross-encoder query: {ce_query}")
        pairs = [
            (ce_query, cross_encoder_text(c["document"], c["metadata"]))
            for c in candidates
        ]
        ce_scores = [float(s) for s in reranker.predict(pairs)]

        ce_max = max(ce_scores)
        ce_min = min(ce_scores)
        ce_range = ce_max - ce_min

        for c, ce in zip(candidates, ce_scores):
            c["result"]["ce_score"] = ce
            c["result"]["relevance"] = (
                (ce - ce_min) / ce_range if ce_range > 0 else 1.0
            )
    else:
        best_rrf = max(c["result"]["rrf_score"] for c in candidates)
        for c in candidates:
            c["result"]["ce_score"] = None
            c["result"]["relevance"] = (
                c["result"]["rrf_score"] / best_rrf if best_rrf > 0 else 0.0
            )

    # --------------------------------------------------------
    # 7. Combine with urgency and noise penalty
    #    final = (1 - w) * relevance + w * urgency - penalty
    # --------------------------------------------------------

    action_query = is_action_query(query)

    for c in candidates:
        r = c["result"]
        subject = c["metadata"].get("subject", "")
        sender = c["metadata"].get("sender", "")

        urgency_raw = urgency_rerank_score(query, c["document"], subject)
        urgency_norm = min(urgency_raw / MAX_URGENCY_RAW, 1.0)
        penalty = (
            noise_penalty(c["document"], subject, sender)
            if action_query else 0.0
        )

        r["urgency_bonus"] = urgency_raw
        r["urgency_norm"] = urgency_norm
        r["penalty"] = penalty
        r["adjusted_score"] = (
            (1 - URGENCY_WEIGHT) * r["relevance"]
            + URGENCY_WEIGHT * urgency_norm
            - penalty
        )

    candidates.sort(
        key=lambda c: c["result"]["adjusted_score"],
        reverse=True
    )

    if DEBUG_RERANK:
        _print_rerank_table(query, candidates, used_cross_encoder)

    # --------------------------------------------------------
    # 8. Keep only reasonably relevant emails.
    #    The single best match is always kept.
    # --------------------------------------------------------

    def is_relevant_enough(c):
        r = c["result"]
        if r["relevance"] < MIN_RELATIVE_RELEVANCE:
            return False
        if r["ce_score"] is not None and r["ce_score"] < CE_MIN_LOGIT:
            return False
        return True

    final_candidates = [
        c for c in candidates if is_relevant_enough(c)
    ][:FINAL_K]

    if not final_candidates:
        final_candidates = candidates[:1]

    # --------------------------------------------------------
    # 9. Build LLM context and source list
    # --------------------------------------------------------

    context_parts = []
    sources = []

    for source_number, c in enumerate(final_candidates, start=1):
        chunk_id = c["chunk_id"]
        document = c["document"]
        metadata = c["metadata"]
        result = c["result"]

        context_parts.append(
            f"""
SOURCE {source_number}

Email ID: {metadata.get('email_id', 'Unknown')}
Date: {metadata.get('date', 'Unknown')}
From: {metadata.get('sender', 'Unknown')}
To: {metadata.get('receiver', 'Unknown')}
Subject: {metadata.get('subject', 'Unknown')}
Chunk ID: {chunk_id}

Content:

{document}

END SOURCE {source_number}
"""
        )

        sources.append({
            "source_number": source_number,
            "email_id": metadata.get("email_id", "Unknown"),
            "date": metadata.get("date", "Unknown"),
            "sender": metadata.get("sender", "Unknown"),
            "receiver": metadata.get("receiver", "Unknown"),
            "subject": metadata.get("subject", "Unknown"),
            "chunk_id": chunk_id,
            "rrf_score": result["rrf_score"],
            "semantic_rank": result.get("semantic_rank"),
            "bm25_rank": result.get("bm25_rank"),
            "ce_score": result.get("ce_score"),
            "relevance": result["relevance"],
            "urgency_bonus": result["urgency_bonus"],
            "penalty": result["penalty"],
            "adjusted_score": result["adjusted_score"],
        })

    context = "\n".join(context_parts)

    return context, sources


# ============================================================
# GENERATE ANSWER USING GROQ
# ============================================================

def generate_answer(query, context):

    system_prompt = """
You are ContextMail, an email intelligence assistant.

Your job is to answer the user's question using ONLY the
email context provided to you.

Rules:

1. Do not invent information.

2. If the answer cannot be found in the provided emails,
   clearly say that the information was not found.

3. Use the email metadata when it helps answer the question.

4. Give a concise but informative answer.

5. The retrieved emails are labeled SOURCE 1, SOURCE 2,
   SOURCE 3, etc.

6. When referring to evidence from the emails, use the
   SOURCE number exactly as provided.

7. Never invent email IDs, dates, subjects, senders,
   recipients, or source numbers.

8. Do not create a source that does not exist in the context.

9. You may summarize information from multiple sources
   when necessary.

10. Do not mention information that is not supported by
    the provided email context.
"""

    user_prompt = f"""
Retrieved email context:

============================================================

{context}

============================================================

User question:

{query}

Answer the user's question using only the retrieved
email context.

When useful, refer to the supporting evidence using
labels such as [SOURCE 1] or [SOURCE 2].
"""

    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        temperature=0.2
    )

    return response.choices[0].message.content


# ============================================================
# INITIALIZE RAG COMPONENTS
# ============================================================

def initialize_rag():

    print("Loading embedding model...")
    embedding_model = SentenceTransformer(EMBEDDING_MODEL)

    print("Loading ChromaDB...")
    chroma_client = chromadb.PersistentClient(path=str(VECTOR_STORE_DIR))
    collection = chroma_client.get_collection(name=COLLECTION_NAME)
    print(f"ChromaDB documents: {collection.count()}")

    print("Loading BM25 index...")
    df, bm25 = load_bm25()
    print(f"BM25 documents: {len(df)}")

    # Load the reranker now so the first question is not slow
    get_reranker()

    return embedding_model, collection, df, bm25


# ============================================================
# MAIN RAG FUNCTION
# ============================================================

def answer_question(
    query,
    embedding_model,
    collection,
    df,
    bm25
):
    context, sources = get_context(
        query,
        embedding_model,
        collection,
        df,
        bm25
    )

    if not sources:
        return "No relevant emails were found for this question.", []

    answer = generate_answer(query, context)

    return answer, sources


# ============================================================
# TERMINAL TEST MODE
# ============================================================

def main():

    print("=" * 80)
    print("CONTEXTMAIL - RAG EMAIL ASSISTANT")
    print("=" * 80)

    embedding_model, collection, df, bm25 = initialize_rag()

    query = input("\nEnter your question: ").strip()

    if not query:
        print("Please enter a question.")
        return

    print("\nRetrieving relevant emails and generating answer...")

    answer, sources = answer_question(
        query,
        embedding_model,
        collection,
        df,
        bm25
    )

    print("\n" + "=" * 80)
    print("CONTEXTMAIL ANSWER")
    print("=" * 80)
    print(answer)

    print("\n" + "=" * 80)
    print("SOURCES")
    print("=" * 80)

    for source in sources:
        ce = source.get("ce_score")
        print(f"\n[{source['source_number']}] Email ID: {source['email_id']}")
        print(f"Date: {source['date']}")
        print(f"From: {source['sender']}")
        print(f"To: {source['receiver']}")
        print(f"Subject: {source['subject']}")
        print(f"Chunk ID: {source['chunk_id']}")
        print(f"Semantic Rank: {source['semantic_rank']}")
        print(f"BM25 Rank: {source['bm25_rank']}")
        print(f"RRF Score: {source['rrf_score']:.6f}")
        print(
            f"Cross-encoder: {ce:.2f} | " if ce is not None else
            "Cross-encoder: - | ",
            end=""
        )
        print(
            f"Relevance: {source['relevance']:.3f} | "
            f"Urgency: {source['urgency_bonus']:.2f} | "
            f"Penalty: {source['penalty']:.2f} | "
            f"Final: {source['adjusted_score']:.3f}"
        )


# ============================================================
# PROGRAM ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()