# IntelliServe AI — Evaluation report & model card

## Intended use
Classify customer complaints about Indian home-services apps into 7 categories
(pricing, no_show, service_quality, booking, support, app, vague), extract structured insights with an LLM,
and draft **policy-grounded reply suggestions that a human support agent approves**.
**Not intended for:** automatic replies to customers, refund decisions, or judging individual service professionals.

## Data
- Public Google Play reviews of Urban Company, Snabbit and HomeTriangle (28,000 reviews). Reviewer names and images dropped; names, phones and emails masked in text.
- **Gold test set:** 300 complaints (297 in scope), labelled by an LLM and a second labeller, disagreements adjudicated by me (87.7% agreement before adjudication). Never used for training.
- **Training set:** 2,964 silver labels from Gemini (gold reviews and identical texts removed to prevent leakage).

## Complaint classifier — leaderboard (gold set, n = 297)
| model | test rows | coverage % | accuracy % | macro_f1 |
|---|---|---|---|---|
| finetuned_distilbert-base-uncased | 297 | 100.000 | 73.700 | 0.694 |
| tfidf_logreg_v2_word_char | 297 | 100.000 | 71.400 | 0.678 |
| embeddings_logreg | 297 | 100.000 | 68.400 | 0.640 |
| tfidf_logreg_v1 | 297 | 100.000 | 68.000 | 0.639 |
| finetuned_muril-base-cased | 297 | 100.000 | 69.400 | 0.639 |
| keyword_rules | 297 | 83.500 | 41.100 | 0.367 |

**Production choice: TF-IDF + Logistic Regression (word + char n-grams).** It is statistically tied with DistilBERT
(differences of ±4–5 points are within noise at n ≈ 300), runs on CPU in ~6 ms and is a few MB.
Predictions below 60% confidence are flagged for LLM / human review (hybrid routing).

### Per-category scores of the production model (accuracy 71.4%, macro F1 0.678)
| category | precision | recall | f1 | support |
|---|---|---|---|---|
| app | 0.250 | 0.500 | 0.333 | 8 |
| pricing | 0.804 | 0.616 | 0.698 | 73 |
| no_show | 0.783 | 0.643 | 0.706 | 28 |
| support | 0.636 | 0.795 | 0.707 | 44 |
| booking | 0.702 | 0.769 | 0.734 | 52 |
| service_quality | 0.810 | 0.691 | 0.746 | 68 |
| vague | 0.719 | 0.958 | 0.821 | 24 |

Weakest categories: **app** and **pricing**; these need more training examples or clearer label rules.

## LLM extraction (Gemini, 30 complaints)
| Metric | Value |
|---|---|
| Valid JSON (Pydantic schema) | 100.0% |
| Hallucination flags (amount/location not in text) | 6.7% |
| Reply drafts breaking guardrails | 0.0% |
| Median latency / tokens | 0.79 s / 1001 |

## RAG over policy documents (10 questions)
| Metric | Value |
|---|---|
| retrieval hit (answerable) | 100.0% |
| refusal accuracy | 100.0% |
| citation rate (answerable) | 100.0% |
| key fact in answer (answerable) | 100.0% |

## Multi-agent RAG team (notebooks 16-18)
Supervisor with dependency-aware planning, parallel and sequential SQL / policy / complaint-search agents, a writer and a critic loop (LangGraph).
On 5 two-part questions, scored by an LLM judge (1-5): completeness 3.4 (single router) vs **4.8** (team),
groundedness 5.0 vs 5.0, at 2.2 vs 4.8 LLM calls per question.
The critic caught 6 of 6 planted errors; shared metric definitions made SQL answers identical across 3 runs (they varied before).

## Agent and API
- LangGraph router accuracy: 100% (10 labelled questions).
- Flask API: 5/5 passed; median latency classify 6 ms, analyze 5892 ms, policy answer 7856 ms (almost all of it is the Gemini call).

## Known limitations
- Small test sets: 297 gold complaints, ~10 RAG and routing questions. Treat results as indicative, not final.
- Silver labels come from the same LLM family that helped build the gold set, so LLM accuracy is **not** reported on gold (it would be inflated).
- Semantic search is weak on romanized Hinglish ("paisa wapas nahi mila"); keyword + LLM query rewriting partly compensate.
- The policy knowledge base is one document (Urban Company T&C); answers about other apps are refused.
- Play Store `at` is the **last edit** time of a review, so reply-time metrics are approximate (negative gaps removed).
- Review volume per app covers different date windows; compare apps on the same window before drawing conclusions.

## Responsible AI
Public data only (no employer or customer data) · PII masking · read-only, SELECT-only text-to-SQL ·
prompt-injection test passed · citation guardrail withholds uncited answers · reply guardrails block promised refunds,
compensation, timelines and quoting rules against the customer · **every reply needs agent approval**.
