# ContextMail retrieval evaluation

Answerable questions: 18 (tuning 5, held-out 13). Metrics at k=5. Relevance labels: LLM-as-judge (0/1/2), pooled from all versions.


## all questions (18)

| Version | nDCG@5 | MRR | Precision |
|---|---|---|---|
| Baseline (original hybrid RRF) | 0.665 | 0.819 | 0.489 |
| Fixed BM25 + RRF | 0.618 | 0.824 | 0.485 |
| Fixed BM25 + RRF + urgency/penalty | 0.618 | 0.824 | 0.485 |
| Fixed BM25 + RRF + cross-encoder (current) | 0.806 | 1.000 | 0.760 |

## held-out questions (13)

| Version | nDCG@5 | MRR | Precision |
|---|---|---|---|
| Baseline (original hybrid RRF) | 0.704 | 0.846 | 0.477 |
| Fixed BM25 + RRF | 0.641 | 0.846 | 0.456 |
| Fixed BM25 + RRF + urgency/penalty | 0.641 | 0.846 | 0.456 |
| Fixed BM25 + RRF + cross-encoder (current) | 0.835 | 1.000 | 0.806 |

## tuning questions (5)

| Version | nDCG@5 | MRR | Precision |
|---|---|---|---|
| Baseline (original hybrid RRF) | 0.566 | 0.750 | 0.520 |
| Fixed BM25 + RRF | 0.558 | 0.767 | 0.560 |
| Fixed BM25 + RRF + urgency/penalty | 0.558 | 0.767 | 0.560 |
| Fixed BM25 + RRF + cross-encoder (current) | 0.733 | 1.000 | 0.640 |

## Questions with no relevant email

Number of sources each version returned (fewer is better):

| Question | baseline | fixed_rrf | fixed_rrf_rules | cross_encoder |
|---|---|---|---|---|
| q06 | 5 | 2 | 2 | 1 |
| q20 | 5 | 5 | 5 | 1 |

## Per-question nDCG@5

| Question | baseline | fixed_rrf | fixed_rrf_rules | cross_encoder |
|---|---|---|---|---|
| q01 (tuning) | 0.93 | 0.70 | 0.70 | 0.60 |
| q02 (tuning) | 0.59 | 0.64 | 0.64 | 0.69 |
| q03 (tuning) | 0.20 | 0.50 | 0.50 | 0.70 |
| q04 (tuning) | 1.00 | 0.87 | 0.87 | 0.87 |
| q05 (tuning) | 0.11 | 0.09 | 0.09 | 0.80 |
| q07 (held_out) | 0.96 | 0.68 | 0.68 | 0.80 |
| q08 (held_out) | 0.36 | 0.19 | 0.19 | 0.95 |
| q09 (held_out) | 1.00 | 1.00 | 1.00 | 0.87 |
| q10 (held_out) | 1.00 | 0.61 | 0.61 | 0.61 |
| q11 (held_out) | 0.47 | 0.51 | 0.51 | 0.75 |
| q12 (held_out) | 0.63 | 0.52 | 0.52 | 1.00 |
| q13 (held_out) | 0.94 | 0.96 | 0.96 | 1.00 |
| q14 (held_out) | 1.00 | 1.00 | 1.00 | 1.00 |
| q15 (held_out) | 1.00 | 0.70 | 0.70 | 0.70 |
| q16 (held_out) | 1.00 | 0.77 | 0.77 | 0.77 |
| q17 (held_out) | 0.52 | 0.80 | 0.80 | 0.57 |
| q18 (held_out) | 0.28 | 0.59 | 0.59 | 0.83 |
| q19 (held_out) | 0.00 | 0.00 | 0.00 | 1.00 |