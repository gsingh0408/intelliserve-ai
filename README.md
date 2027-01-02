# IntelliServe AI — Customer Complaint Intelligence for Home Services

End-to-end AI system that turns **28,000 public app reviews** of Indian home-services apps into
complaint categories, structured insights, policy-grounded reply drafts and a support dashboard.
Built in Google Colab with classic ML, deep learning, LLMs, RAG, an agent, a REST API and a Streamlit frontend.

> Built on public Google Play reviews only. No company or customer data is used.

**▶ Live demo:** https://intelliserve-ai.streamlit.app


## What it does
| Capability | How |
|---|---|
| Classify complaints into 7 categories | TF-IDF + Logistic Regression (production), compared with keyword rules, embeddings, fine-tuned DistilBERT and MuRIL |
| Extract structured insights | Gemini + Pydantic-validated JSON (summary, urgency, what the customer wants, next action) with hallucination checks |
| Answer policy questions with citations | RAG: chunking → bge-small embeddings → ChromaDB → cross-encoder rerank → cited answer or refusal |
| Draft support replies | RAG-grounded drafts with guardrails; **a human agent approves every reply** |
| Answer analytics questions | **Multi-agent RAG team** (LangGraph): a planner splits the question, SQL / policy / complaint-search agents run in parallel or in sequence, a writer cites every fact and a critic fact-checks it; conversation memory and call tracing |
| Let anyone try it | Live demo with an **"Ask the analyst"** chat tab that shows the plan, evidence and fact-check behind every answer |
| Serve it | Flask REST API (validation, API-key auth, error handling, latency header, pytest tests) |
| Use it | Streamlit dashboard: KPIs, trends, complaint explorer, agent console with approve/reject feedback log |

## Architecture
```mermaid
flowchart LR
    A[Google Play reviews<br/>public] --> B[Clean + mask PII]
    B --> DB[(SQLite)]
    B --> L[Gold 300 + silver 2,964 labels]
    L --> M[Classifier<br/>TF-IDF / DistilBERT / MuRIL]
    B --> V[(ChromaDB<br/>complaint embeddings)]
    P[Policy documents] --> R[RAG<br/>chunk, embed, rerank]
    G[Gemini LLM] --> X[Extraction + reply drafts]
    DB --> AG[Multi-agent team<br/>planner, agents, critic]
    V --> AG
    R --> AG
    M --> API[Flask REST API]
    X --> API
    R --> API
    API --> UI[Streamlit dashboard]
    UI --> H[Support agent<br/>approve / edit / reject]
```

## Results
**Complaint classifier** (test = 297 human-adjudicated gold complaints):
| model | test rows | coverage % | accuracy % | macro_f1 |
|---|---|---|---|---|
| finetuned_distilbert-base-uncased | 297 | 100.000 | 73.700 | 0.694 |
| tfidf_logreg_v2_word_char | 297 | 100.000 | 71.400 | 0.678 |
| embeddings_logreg | 297 | 100.000 | 68.400 | 0.640 |
| tfidf_logreg_v1 | 297 | 100.000 | 68.000 | 0.639 |
| finetuned_muril-base-cased | 297 | 100.000 | 69.400 | 0.639 |
| keyword_rules | 297 | 83.500 | 41.100 | 0.367 |

Production model: TF-IDF v2, 71.4% accuracy / 0.678 macro F1, ~6 ms per request on CPU,
compared with fine-tuned DistilBERT at 73.7% / 0.694 (a gap within test-set noise, for a model that is far smaller and needs no GPU). Full details: [docs/EVALUATION.md](docs/EVALUATION.md).

| LLM & RAG | Result |
|---|---|
| Valid JSON from the LLM | 100.0% |
| Hallucination flags | 6.7% |
| RAG metrics | retrieval hit (answerable) 100.0%, refusal accuracy 100.0%, citation rate (answerable) 100.0%, key fact in answer (answerable) 100.0% (10 questions) |
| Agent routing accuracy | 100% (10 labelled questions) |
| Multi-agent team vs single router (completeness, 1-5) | 3.4 → 4.8 at 2.2 → 4.8 LLM calls |
| API tests | 5/5 passed |

**Business findings from the data**
| app | reviews | window | avg_rating | complaint_rate | reply_rate | median_reply_h |
|---|---|---|---|---|---|---|
| HomeTriangle | 3000 | Aug 2026 – Dec 2026 | 4.39 | 14.6% | 25% | 19.4 |
| Snabbit | 5000 | Sep 2026 – Dec 2026 | 4.10 | 20.7% | 95% | 5.7 |
| Urban Company | 20000 | Feb 2026 – Dec 2026 | 3.38 | 38.2% | 93% | 0.3 |

_Screenshots: add PNGs to docs/images/ (Cell 8)._

## Repository structure
```
src/intelliserve/   config, llm (retries + fallback), classifier, extraction, rag
api/                Flask app + server with model warm-up
dashboard/          Streamlit app (internal dashboard)
demo/               public Streamlit demo incl. the multi-agent "Ask the analyst" tab
tests/              pytest API tests (no LLM calls)
notebooks/          01 data collection → 18 multi-agent demo, one step per notebook
docs/               EVALUATION.md (model card), categories.json, model_results.csv
models/             complaint_classifier.joblib (production model)
```

## How to run (Google Colab)
1. Copy this repo into Google Drive as `MyDrive/intelliserve-ai`.
2. Add a free Gemini API key to Colab Secrets as `GEMINI_API_KEY`.
3. Run `notebooks/01_data_collection.ipynb` to collect fresh public reviews, then the notebooks in order (or jump to 12 and 13 to run the API and dashboard).

```bash
curl -X POST http://127.0.0.1:5000/v1/classify -H "X-API-Key: $INTELLISERVE_API_KEY" \
     -H "Content-Type: application/json" -d '{"text": "technician never came and still charged me"}'
```
| Endpoint | Purpose |
|---|---|
| `GET /health` | Service check |
| `POST /v1/classify` | Category, confidence, needs_review flag |
| `POST /v1/analyze` | Classifier + LLM insight extraction |
| `POST /v1/reply` | Policy-grounded reply draft (needs agent approval) |
| `POST /v1/policy/ask` | Cited policy answer |

## Responsible AI
- Public data only; reviewer names/images dropped, names, phones and emails masked.
- Text-to-SQL opens the database **read-only** and allows a single `SELECT` only.
- Prompt-injection resistant prompts (tested); complaint text is treated as data.
- Uncited RAG answers are withheld; reply guardrails flag promised refunds, compensation, timelines and rules quoted against the customer.
- No auto-sending: every reply is a draft that a human approves, edits or rejects, and the decision is logged.

## Limitations
Small evaluation sets (indicative results), one policy document, weak semantic search on romanized Hinglish,
approximate reply-time metrics (Play Store gives last-edit time), different date windows per app. See [docs/EVALUATION.md](docs/EVALUATION.md).

## Tech stack
Python · pandas · SQLite/SQL · scikit-learn · PyTorch · Hugging Face Transformers (DistilBERT, MuRIL) · sentence-transformers ·
FAISS · ChromaDB · Google Gemini API · Pydantic · LangChain · LangGraph · Flask · pytest · Streamlit · Streamlit Community Cloud · Plotly · Langfuse (optional) · Google Colab

## Data note
Reviews are not redistributed in this repo; notebook 01 re-collects them with `google-play-scraper`.
Policy documents belong to their owners and are not included.
