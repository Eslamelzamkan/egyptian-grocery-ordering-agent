# 🛒 Egyptian Grocery Smart Search & WhatsApp Ordering Agent

![CI](https://github.com/Eslamelzamkan/egyptian-grocery-ordering-agent/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/License-MIT-green)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-18.1-316192?logo=postgresql&logoColor=white)](https://www.postgresql.org/)
[![pgvector](https://img.shields.io/badge/pgvector-HNSW-blue)](https://github.com/pgvector/pgvector)
[![FastAPI](https://img.shields.io/badge/FastAPI-Webhook-009688?logo=fastapi&logoColor=white)](api.py)

A bilingual (**Egyptian Arabic, Franco-Arab, and English**) grocery search engine and WhatsApp-style ordering agent built natively on **PostgreSQL 18.1** (`pgvector` + `pg_trgm`).

It solves two real e-commerce problems:
1. **Retrieval on messy local queries:** Understands Egyptian slang (*"قوطة"*, *"كولا"*), Franco-Arab (*"gehina laban"*, *"2 3esh balady"*), and meal intent (*"سحور رمضان"*) inside a single PostgreSQL query (`134.02 ms` p95 on CPU) without Elasticsearch.
2. **Reliable, zero-hallucination ordering:** Connects the search engine to a tool-calling LLM agent with deterministic PostgreSQL cart math, a `can_auto_add` disambiguation gate, strict catalog-only option grounding, a thin FastAPI `/webhook` service, and 2-step checkout confirmation buttons.

---

## System Architecture

```mermaid
flowchart TD
    User["Customer Message - Arabic, Franco-Arab, or English"] --> Entry["Streamlit UI or FastAPI POST /webhook"]
    Entry --> Agent["WhatsAppGroceryAgent in src/agent.py"]
    Agent -->|"search_catalog"| Norm["Normalizer and Franco/Slang Expander"]
    Norm --> Check{"Unexpanded query ≤ 3 words AND pg_trgm title_sim ≥ 0.62?"}

    Check -->|"Yes"| FastPath["Fast Lexical Bypass under 5 ms via PostgreSQL GIN Trigram Index"]
    Check -->|"No"| HybridPath["Hybrid Search Fallback: pgvector HNSW 768d + pg_trgm GIN + Popularity"]

    FastPath --> Gate{"Deterministic Disambiguation Gate: can_auto_add == True?"}
    HybridPath --> Gate

    Gate -->|"True - single match or margin ≥ 0.08"| AddCart["add_to_cart: INSERT ON CONFLICT DO UPDATE"]
    Gate -->|"False - ambiguous or unavailable"| AskUser["List Only Returned Catalog Options and Ask Customer"]

    Agent -->|"checkout intent"| ReqCheckout["request_checkout: Show 3 Inline Confirmation Buttons"]
    ReqCheckout -->|"Confirm - 0 LLM Calls"| CommitOrder["checkout_order: PostgreSQL FOR UPDATE Transaction → demo_orders"]
```

### Key Components
1. **Text Cleanup & Query Expansion (`src/arabic_english_text_normalizer.py`):**
   - Standardizes Arabic characters (`أ/إ/آ` → `ا`, `ة` → `ه`, `ى` → `ي`, strips diacritics/tatweel).
   - Translates Franco-Arab (`3esh` → `عيش`, `shepsy` → `شيبسي`, `gehina` → `جهينة`) and Egyptian slang (`قوطة` → `طماطم`, `كولا` → soft drink synonyms).
2. **PostgreSQL Hybrid Search (`src/hybrid_product_search_engine.py`):**
   - **Fast Lexical Bypass (`< 5 ms`):** Short unexpanded queries with strong GIN trigram title similarity (`>= 0.62`) or exact SKU matches skip neural inference.
   - **Vector + Lexical Hybrid Fallback:** Combines `intfloat/multilingual-e5-base` (`768-dim` HNSW cosine index), GIN trigram `word_similarity`, and logarithmic popularity (`WHERE is_active = true`).
3. **Deterministic Cart & Disambiguation Layer (`src/order_tools.py`):**
   - `search_catalog` computes `can_auto_add` deterministically—preventing the agent from guessing on ambiguous 1-word queries (`بيض`, `شيبسي`, `لبن جهينة`, `كولا`).
   - `add_to_cart`, `update_cart_item`, `remove_from_cart`, `get_cart`, `request_checkout`, `checkout_order` (`FOR UPDATE` atomic transaction), and `expire_stale_sessions` run strictly in PostgreSQL.
4. **Provider-Agnostic Agent, FastAPI Webhook & UI (`src/agent.py`, `api.py`, `demo_whatsapp_ui.py`):**
   - Supports Google Gemini (`google-genai` SDK) and Groq/OpenRouter (`openai` SDK) with automatic cross-provider failover, stripped intermediate tool history (`< 8k` tokens target), and interactive 2-step WhatsApp checkout buttons (`0` LLM calls on confirm/cancel).

---

## Benchmark Results

### 1. Retrieval Benchmark (100 Golden Queries)
Evaluated via `benchmarks/run_recall_mrr_latency_evaluation.py`:

| Metric | Naive SQL `ILIKE` | Hybrid Smart Search | Net Gain |
| :--- | :---: | :---: | :--- |
| **Recall@5 (Hit Rate)** | 58.00% | **87.00%** | **+29.00%** |
| **MRR@5** | 0.4113 | **0.8192** | **+0.4079 (+99.2%)** |
| **Zero-Results Rate** | 18.00% | **0.00%** | **-18.00% (Eliminated)** |
| **p50 / p95 Latency (CPU)** | 60.72 ms / 180.52 ms | **66.35 ms / 134.02 ms** | Meets `< 150ms` floor |

### 2. Multi-Turn Agent LLM Comparison (10-Turn Ordering Script)
Evaluated via `benchmarks/run_model_comparison.py` (see `benchmarks/model_comparison_results.md` for full breakdown):

| Model | Provider | Task Pass Rate | Tool Error Rate | Avg Total Latency | Est. Cost / 1,000 Orders |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`gemini-3.5-flash-lite`** | `gemini_sdk` | **90.0%** | **0.0%** | **2,289 ms** | **89.25 ج.م ($1.79)** |
| **`qwen/qwen3.8-27b`** | `groq` | 70.0% | 0.0% | 13,142 ms | 262.10 ج.م ($5.24) |
| **`openai/gpt-oss-120b`** | `groq` | 60.0% | 0.0% | 4,374 ms | 507.85 ج.م ($10.16) |

---

## Quick Start

### Option A: One-Command Docker Stack (Anonymized 150-Product Seed)
Includes PostgreSQL 18 (`pgvector` + `pg_trgm`), an anonymized 150-product seed catalog (`sql/00_schema_and_seed.sql` — zero customer, driver, or order PII), automatic embedding indexing, the FastAPI webhook (`:8000`), and the Streamlit UI (`:8501`):

```bash
cp .env.example .env
# Add GEMINI_API_KEY and/or GROQ_API_KEY to .env
docker compose up --build
```

- **WhatsApp Demo UI:** http://localhost:8501
- **FastAPI Webhook Docs:** http://localhost:8000/docs

### Option B: Local Python Setup
```bash
git clone https://github.com/Eslamelzamkan/egyptian-grocery-ordering-agent.git
cd egyptian-grocery-ordering-agent

python -m venv venv
# Windows: .\venv\Scripts\activate
source venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# Edit .env with your DATABASE_URL, GEMINI_API_KEY, and GROQ_API_KEY

psql -d product_ai_training -f sql/00_schema_and_seed.sql
psql -d product_ai_training -f sql/01_enable_pgvector_and_trgm_extensions.sql
psql -d product_ai_training -f sql/03_demo_cart_and_orders.sql
python src/arabic_english_text_normalizer.py
python src/build_product_embeddings_index.py
```

### Run the Services, Benchmarks, & Tests
```bash
# FastAPI Webhook Backend
uvicorn api:app --reload --port 8000

# Interactive WhatsApp Ordering + Live DB Cart + Tool Inspector UI
streamlit run demo_whatsapp_ui.py

# Search Side-by-Side Comparison UI
streamlit run demo_web_ui.py

# Fast Unit Tests (mocked LLM & DB — runs in ~1s, no API keys needed)
pytest -v

# Live Integration Tests (requires PostgreSQL + API keys)
pytest -m integration -v

# 100-Query Search Benchmark
python benchmarks/run_recall_mrr_latency_evaluation.py
```

---

## Repo Layout

```text
├── .github/workflows/ci.yml  # GitHub Actions CI running compile checks & fast unit tests
├── sql/                      # Anonymized seed catalog (00), extensions (01), popularity (02), cart/orders (03)
├── src/                      # Normalizer, embeddings indexer, hybrid search engine, DB tools, LLM agent
├── benchmarks/               # 100-query search evaluation & multi-LLM 10-turn ordering benchmark
├── tests/                    # Fast mocked unit tests (test_unit_core.py) & live integration suite
├── docs/                     # Search benchmark breakdown
├── api.py                    # Thin FastAPI webhook service (/health, /webhook, /webhook/checkout)
├── demo_whatsapp_ui.py       # WhatsApp ordering agent & live cart inspector UI
├── demo_web_ui.py            # Baseline vs Hybrid search comparison UI
├── Dockerfile                # Container image for API, indexer, and Streamlit UI
└── docker-compose.yml        # PostgreSQL 18 (pgvector) + indexer + API + UI stack
```

---

## Limitations & Next Steps

- **Intent & Concept Recall (60.0% Recall@5):** Abstract meal queries (e.g., `"سحور رمضان"`) trail direct bilingual (96%), Egyptian slang (92%), and Franco/typo (100%) queries; planned improvements include lightweight cross-encoder reranking or cached query expansion within the `< 150 ms` CPU p95 budget.
- **Scale & Deployment:** The current HNSW index and seed cover 150–1,068 SKUs on a single PostgreSQL node; scaling to 50k+ SKUs would pair partitioned branch inventory filters with pgBouncer connection pooling.

---

## License

[MIT](LICENSE)
