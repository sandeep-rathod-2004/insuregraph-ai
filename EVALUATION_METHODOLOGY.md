# Evaluation Methodology

InsureGraph reports matching, extraction, retrieval, semantic, judge, and human
review measurements separately. A metric is null or marked unavailable when its
required labels, model, or provider are absent; unavailable is not a passing
score.

## Reproducible golden data

`backend/data/samples/golden_dataset.json` is a versioned JSON envelope with
`dataset_id`, `version`, `schema_version`, `chunks`, and labeled `examples`.
Examples may include exact expected entities and relationship triples, relevant
document/chunk IDs, and a separate extraction source text. The included sample
is a synthetic regression fixture with hand-authored labels, not evidence of
production human review.

The CLI loader and versioned `POST /api/evaluation/run` use the same Pydantic
schema and validation. Empty `chunks` is valid for examples without relevance
references; otherwise each relevant document/chunk ID must be present in the
dataset corpus. The legacy flat API request remains supported and is normalized
through this schema. Inline fixture chunks can be evaluated without inserting
them as user documents. Client-supplied chunk `owner_id` values are ignored.
Saved examples retain their labels and dataset version.

Run the deterministic local evaluation from `backend`:

```powershell
.\.venv\Scripts\python.exe -m app.evaluation --dataset data\samples\golden_dataset.json
```

Provider extraction, answer generation, and judging are disabled unless
`--allow-provider` is explicitly supplied. Live calls use the selected
`AI_PROVIDER` (`gemini` by default); configure the matching `GEMINI_API_KEY` or
`OPENAI_API_KEY` securely in the backend environment.

## Exact matching and extraction

- `keyword_precision`, `keyword_recall`, and `keyword_f1` use token-set
  intersection between expected keywords and the answer. Legacy `precision`,
  `recall`, and `f1` fields alias these lexical metrics. They are not semantic
  correctness scores.
- Answer entity metrics compare expected strings with entities emitted by the
  project's regular-expression extractor.
- Extraction entity precision/recall/F1 compare normalized `(name, type)` sets
  with `expected_extracted_entities`.
- Relationship precision/recall/F1 compare normalized
  `(source, relation, target)` triples with `expected_relationships`.
- Empty expected answers are excluded from exact match. Otherwise, `exact_match`
  is equality after lowercasing and removing punctuation/spacing differences;
  paraphrases do not count as matches.
- Precision/recall/F1 use set overlap: `TP / predicted`, `TP / expected`, and
  their harmonic mean. For two empty sets the scores are 1; for a missing
  prediction against non-empty expected labels precision is 0.

These are deterministic label-matching measures. Regex outputs are heuristic
extraction and do not establish that the facts are semantically correct.

## Retrieval metrics

Retrieval ranking uses chunk IDs when `relevant_chunk_ids` are labeled;
otherwise it uses de-duplicated document IDs and `relevant_document_ids`.
Precision@K divides by K (even if fewer than K items were retrieved),
Recall@K divides by the number of labeled relevant IDs, and MRR is the
reciprocal rank of the first relevant retrieved item, or zero when none is
retrieved. Duplicate retrieved IDs count once for precision and recall; MRR
uses the first matching rank. The generic fields include `retrieval_precision_at_k`,
`retrieval_recall_at_k`, and `mrr`; `retrieval_precision_at_5` is populated for
examples configured with K=5. Retrieval score is ranking performance against
the supplied labels, not answer quality.

The evaluator includes retrieved chunk IDs, document IDs, ranking scores, and
bounded evidence previews per result so that rankings can be inspected.

## Semantic similarity and heuristic diagnostics

`semantic_similarity` is cosine similarity between SentenceTransformer
`all-MiniLM-L6-v2` embeddings of the labeled and generated answers. It is
calculated only if the optional retrieval model is loaded and an expected
answer is labeled. Otherwise, the score is null and its status explains why.
Embedding similarity is not a faithfulness guarantee.

`faithfulness_token_overlap_heuristic` and
`answer_relevance_token_overlap_heuristic` are token-overlap ratios. They are
lexical diagnostics only and must not be presented as semantic faithfulness,
relevance, or correctness.

## LLM-as-a-Judge and human review

When enabled and a configured provider is available, the LLM judge returns
separate 1–5 faithfulness and relevance ratings plus a reason. The judge rubric
uses only supplied evidence; output remains advisory and is excluded from
automatic ground truth aggregates. Missing credentials, provider failures, and
offline runs are represented as not configured, unavailable, or not run.

HumanEvaluation records are stored and queried separately from automatic
metrics. The application does not currently enforce reviewer qualification or
an adjudication protocol; do not treat synthetic fixture labels or unreviewed
records as verified ground truth.

## Calibration and limitations

No confidence calibration, Brier score, or expected calibration error is
reported: the system does not produce calibrated probabilities paired with
reviewed outcomes. Dataset quality and representativeness limit every metric.
