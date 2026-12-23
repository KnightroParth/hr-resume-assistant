# HR Resume Assistant

A prototype for extracting text from resume PDFs, retrieving relevant sections with
FAISS, and asking a Groq-hosted language model questions about that evidence.

## Run locally

1. Use Python 3.12 and create/activate a virtual environment.
2. Install dependencies with `python -m pip install -r requirements.txt`.
3. Copy `.env.example` to `.env` and set `GROQ_API_KEY`.
4. Start the app with `python main.py`.
5. Open the local URL printed by Gradio.

The app binds to `127.0.0.1` and does not enable Gradio's public share link.
Dependency versions are pinned in `requirements.txt`; Python/platform-level
reproducibility still depends on the deployment environment.

## Data and safety boundaries

- PDF parsing, chunking, and embedding run in the app process. The embedding model
  may be downloaded from Hugging Face the first time it is needed.
- The question and retrieved resume excerpts are sent to Groq for answer generation.
  Do not upload resumes without authorization and appropriate data-processing terms.
- Gradio may temporarily keep uploaded files on the host. The application does not
  create a durable resume database, and each in-memory search index expires after
  30 minutes or when the process exits.
- Input file size, page count, extracted-text size, chunk count, question length,
  queue size, and model request duration are bounded.
- Responses are untrusted AI summaries, not verified facts, candidate rankings,
  eligibility assessments, or hiring recommendations. Check claims against the
  source PDF. The prompt's safeguards do not guarantee fair or accurate outcomes.
- The app has no user authentication, tenant isolation, audit trail, persistent
  storage policy, or deployment monitoring. Do not expose it to a network or use
  it for real hiring data until those controls and a privacy/security review are
  implemented for the intended environment.

## Tests

Run the offline unit tests with:

```text
python -m unittest discover -s tests -v
```

The tests use mocked model/index boundaries; they verify input validation,
application behavior, and the retrieval metric calculations.

## Retrieval evaluation

Run the offline BGE/FAISS benchmark with:

```text
python evaluate_retrieval.py
```

The current benchmark uses 10 fictional resume snippets and 15 manually labeled
queries from [evaluation/synthetic_benchmark.json](./evaluation/synthetic_benchmark.json).
The checked-in run produced:

| Metric | @1 | @3 | @5 |
| --- | ---: | ---: | ---: |
| Precision | 100.0% | 35.6% | 21.3% |
| Recall | 96.7% | 100.0% | 100.0% |
| MRR | 100.0% | 100.0% | 100.0% |
| nDCG | 100.0% | 100.0% | 100.0% |

This is a small, synthetic smoke benchmark—not an estimate of performance on
real resumes. The labels and examples are hand-authored, and the benchmark does
not evaluate generated-answer correctness, fairness, or latency. In particular,
the low precision@5 shows that retrieving five snippets also returns irrelevant
material on this benchmark. Do not present these results as real-world accuracy.
Meaningful product-quality metrics require a held-out, representative,
authorized dataset with independently reviewed relevance labels; answer-quality
evaluation also needs human-checked expected answers and a defined scoring
protocol.
