<h1 align="center">ContextMail</h1>

<h3 align="center">Hybrid RAG-Powered Email Intelligence &amp; Action Prioritization System</h3>

<p align="center">
  Ask your inbox a question in plain English, or ask it what to do first.<br>
  ContextMail finds the real requests hidden in emails, ranks them with <b>reasons you can see</b>,<br>
  and answers questions with <b>citations to the exact emails</b> they came from.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white" alt="Python 3.11+">
  <img src="https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white" alt="FastAPI">
  <img src="https://img.shields.io/badge/LLM-Groq-F55036" alt="LLM: Groq">
  <img src="https://img.shields.io/badge/Vector%20DB-ChromaDB-6E40C9" alt="Vector DB: ChromaDB">
  <img src="https://img.shields.io/badge/Retrieval-BM25%20%2B%20Semantic-1E5B45" alt="Retrieval: BM25 + Semantic">
  <img src="https://img.shields.io/badge/Reranker-Cross--encoder-2F5F8A" alt="Reranker: Cross-encoder">
  <img src="https://img.shields.io/badge/nDCG%405-0.835-D9542B" alt="nDCG@5: 0.835">
  <img src="https://img.shields.io/badge/Dataset-Enron-555555" alt="Dataset: Enron">
</p>

<p align="center">
  <img src="docs/screenshots/action-center.png" alt="ContextMail Action Center" width="100%">
</p>

---

## Highlights

- **Tasks, not just emails.** An LLM extracts the actual requests from each email; the code then verifies every task against the email text and drops anything it cannot find.
- **Explainable priorities.** No High/Medium/Low labels. Each task is ranked by deadline, urgency, recency and email type, and shows the reasons and the evidence quote.
- **Grounded answers.** Hybrid retrieval (semantic + BM25) with cross-encoder reranking; every answer cites its source emails, and weak matches are flagged.
- **Measured, not assumed.** Evaluated on held-out questions: nDCG@5 **0.704 → 0.835**, MRR **1.0**, precision **0.48 → 0.81**.
- **Built on public data.** The Enron email dataset, viewed from one employee's mailbox. A Gmail loader is designed to plug into the same pipeline.

## Features

| | |
|---|---|
| **Action Center** | Tasks extracted from emails, ranked by an explainable score (deadline, urgency, recency, email type). Each task shows its evidence quote and the reasons for its rank. |
| **Search & Ask** | Hybrid retrieval (semantic + BM25) with cross-encoder reranking. Answers are generated only from retrieved emails and cite them as clickable sources. |
| **Email Intelligence** | Per-email AI summary, email type and extracted tasks, with the evidence highlighted in the original text. |
| **Evaluation** | Retrieval quality measured with nDCG@5, MRR and Precision on held-out questions. |

<table>
  <tr>
    <td><img src="docs/screenshots/search.png" alt="Search & Ask"></td>
    <td><img src="docs/screenshots/email-intelligence.png" alt="Email Intelligence"></td>
  </tr>
  <tr>
    <td align="center"><b>Search &amp; Ask</b>: grounded answer with sources</td>
    <td align="center"><b>Email Intelligence</b>: tasks with highlighted evidence</td>
  </tr>
</table>

---

## Architecture

```mermaid
flowchart LR
    subgraph Offline["Offline (run once)"]
        A[Raw emails] --> B[Clean & normalise]
        B --> C[Chunk]
        C --> D[MiniLM embeddings<br/>ChromaDB]
        C --> E[BM25 index<br/>body + sender + subject]
        B --> F[LLM task extraction<br/>Pydantic + grounding check]
    end

    subgraph Online["Online (every request)"]
        Q[Question] --> S[Semantic search] & K[BM25 search]
        S & K --> R[RRF fusion<br/>group by email]
        R --> X[Cross-encoder rerank]
        X --> G[Groq LLM answer<br/>with citations]
        F --> P[Action Center ranking<br/>explainable score]
    end

    D --> S
    E --> K
    G & P --> UI[FastAPI + HTML frontend]
```

**Two-stage retrieval.** Semantic search and BM25 each return their top 40 chunks; Reciprocal Rank Fusion merges them and chunks are grouped per email. A cross-encoder (`ms-marco-MiniLM-L-6-v2`) then reads the question and each candidate email together and scores relevance. RRF finds candidates; the cross-encoder decides the order.

**Grounded task extraction.** For each email, an LLM returns a validated structure (summary, email type, tasks with deadlines and urgency). The code then checks every task against the email text:

- a task whose evidence quote does not appear in the email is **dropped**
- a deadline whose wording does not appear in the email is **removed**, so dates are never invented
- only the newest message is used; quoted older replies are context, not new tasks

**Explainable ranking.** Each task gets a 0–1 score:

| Signal | Weight | Notes |
|---|---|---|
| Deadline | 30% | closer is higher; deadlines missed by over 30 days count as handled |
| Urgency | 20% | quoted phrases like "ASAP"; fades with the email's age |
| Recency | 25% | halves every two weeks |
| Email type | 25% | requests and meetings above FYI; automated, marketing and mass announcements pushed down |

---

## Results

Retrieval was evaluated on 20 questions: 6 used while tuning and 14 **held out** (never used for tuning), of which 13 have relevant emails. Relevance labels were generated by an LLM judge and manually reviewed (10 of 157 labels corrected).

**Held-out questions (13)**

| Version | nDCG@5 | MRR | Precision |
|---|---|---|---|
| Baseline (original hybrid RRF) | 0.704 | 0.846 | 0.477 |
| Fixed BM25 + RRF | 0.641 | 0.846 | 0.456 |
| **Fixed BM25 + RRF + cross-encoder** | **0.835** | **1.000** | **0.806** |

- nDCG@5 improved by **19%**, and the first result was relevant for every answerable question (MRR 1.0).
- For unanswerable questions, the final system returns 1 source instead of 5, so the LLM sees less noise and correctly reports that the information was not found.
- The BM25 fixes alone did not raise the average; their value is putting the right emails into the candidate pool so the cross-encoder can rank them (e.g. the Accenture meeting summary moved from rank 31 in BM25 to #1).

**Task extraction** on the 157 emails John Arnold received: 145 LLM calls (empty and duplicate emails skipped), 71 tasks kept, 2 dropped by the grounding check. The Action Center ranks 64 open tasks from 28 people; its top 15 contain no automated, marketing or misdirected email.

Full tables: [`evaluation/results.md`](evaluation/results.md)

---

## Tech stack

Python · FastAPI · ChromaDB · sentence-transformers (MiniLM, cross-encoder) · rank-bm25 · Groq (`openai/gpt-oss-120b`) · Pydantic · pandas · plain HTML/CSS/JavaScript

---

## Project structure

```
context_mail/
├── api.py                  FastAPI server: JSON API + serves the web app
├── web/                    Frontend (HTML, CSS, JavaScript, logo)
├── src/
│   ├── loaders.py          Email sources in one standard format (Enron now, Gmail planned)
│   ├── ingestion.py        Read the raw dataset
│   ├── preprocessing.py    Clean and normalise emails
│   ├── chunking.py         Split emails into chunks
│   ├── embedding.py        MiniLM embeddings
│   ├── chroma_store.py     Build the ChromaDB vector store
│   ├── rag.py              Hybrid retrieval, cross-encoder reranking, grounded answers
│   ├── task_extraction.py  LLM task extraction with grounding checks (resumable)
│   └── action_center.py    Explainable task ranking
├── evaluation/
│   ├── evaluate.py         Compares retrieval versions (nDCG@5, MRR, Precision)
│   ├── fix_labels.py       Manual corrections to LLM-judge labels
│   ├── test_queries.json   Tuning and held-out questions
│   └── results.md          Results tables
├── run_tests.py            Quick retrieval regression checks
└── docs/screenshots/
```

---

## Setup

**Requirements:** Python 3.11+ and a free [Groq API key](https://console.groq.com).

```bash
git clone https://github.com/harshitshukla1999/contextmail.git
cd contextmail
python -m venv venv
venv\Scripts\activate            # Windows  (macOS/Linux: source venv/bin/activate)
pip install -r requirements.txt
```

Create a `.env` file (see `.env.example`):

```
GROQ_API_KEY=your_key_here
```

**Data.** Download `emails.csv` from the [Enron email dataset on Kaggle](https://www.kaggle.com/datasets/wcukierski/enron-email-dataset) into `data/raw/`. The dataset and the generated indexes are not stored in this repository because of their size.

**Build the indexes and extract tasks** (one time):

```bash
python src/ingestion.py
python src/preprocessing.py
python src/chunking.py
python src/embedding.py
python src/chroma_store.py
python src/task_extraction.py --roles recipient
```

Task extraction calls Groq once per email and is resumable: if a rate limit stops it, run the same command again to continue.

**Run the app:**

```bash
uvicorn api:app --port 8000 --timeout-graceful-shutdown 2
```

Open http://localhost:8000.

**Re-run the evaluation:**

```bash
python evaluation/evaluate.py
```

---

## Limitations

- Evaluation uses a small question set (18 answerable questions) with LLM-generated, manually reviewed labels.
- Long news digests can still rank high for broad topic questions.
- The cross-encoder does not distinguish "sent by" from "sent to" a person.
- Task extraction covers the 157 emails John Arnold received, not his 1,040 sent emails.
- The Enron emails are from 2000–2001, so "today" in the Action Center is simulated as the date of the newest email.

## Future work

- **Gmail integration:** `src/loaders.py` defines a `GmailLoader` (read-only OAuth) that plugs into the same pipeline, making the signed-in user the inbox owner.
- Merging duplicate tasks across a thread, and detecting completed tasks.
- A sender-name boost for "sent by" questions.

---

## Author

**Harshit Shukla**, M.Sc. Mathematics and Data Science, HBTU Kanpur

[GitHub](https://github.com/harshitshukla1999) · [LinkedIn](https://www.linkedin.com/in/harshit-shukla-b01a61365)