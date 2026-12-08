# Egyptian Grocery Smart Product Search: Benchmark Comparison Report

**Database:** `product_ai_training` (PostgreSQL 18.1 at `localhost:5432`)  
**Catalog Size:** 1,093 Products (1,068 active items across 14 categories)  
**Golden Dataset:** 100 Verified Ground-Truth Queries across 4 Archetypes  
**Model:** `intfloat/multilingual-e5-base` (768-dim, HNSW cosine index + GIN trigram index)  
**Enhancements:** Subcategory Intent / Meal Occasion Tags + Phonetic Franco-Arabic Transliteration + Calibrated Fast Lexical Bypass (`min_title_similarity = 0.62`)

---

## 1. Executive Summary

A comprehensive benchmark was conducted comparing the **Naive SQL `ILIKE` Baseline** against our **PostgreSQL Hybrid Smart Search Engine** across 100 realistic Egyptian grocery queries.

With **Subcategory Intent & Usage Occasion Tags**, the **Phonetic Franco-Arabic Transliteration Map**, and a calibrated **`0.62` word-similarity threshold** on the fast lexical bypass, the search engine achieved:

### Key Benchmark Highlights:
- **Recall@5 (Hit Rate):** Jumped from **58.00%** to **87.00%** (**+29.00%** absolute lift, +50.0% relative gain).
- **MRR@5 (Mean Reciprocal Rank):** Surged from **0.4113** to **0.8192** (**+0.4079** absolute lift, **+99.2%** relative rank improvement).
- **Egyptian Slang Recall@5:** Reached **92.0%** with **0.8500** MRR@5 (up from 76.0% / 0.4827 baseline).
- **Franco & Typos Hit Rate:** Reached **100.0%** Recall@5 with an MRR of **0.9733** (up from 44.0% / 0.3600 baseline).
- **Zero-Results Rate Eliminated:** Dropped from **18.00%** to **0.00%** across the entire golden test suite.
- **Latency Floor Satisfied:** Warm p50 latency clocked in at **66.35 ms** and warm p95 latency at **134.02 ms**, staying strictly below the `< 150ms` production floor.

---

## 2. Overall Performance Comparison

| Metric | Baseline SQL `ILIKE` | Hybrid Smart Search (Enriched & Calibrated) | Net Gain vs Baseline |
|---|---|---|---|
| **Recall@5 (Hit Rate)** | 58.00% | **87.00%** | **+29.00%** |
| **MRR@5 (Mean Reciprocal Rank)** | 0.4113 | **0.8192** | **+0.4079 (+99.2%)** |
| **Zero-Results Rate** | 18.00% | **0.00%** | **-18.00% (Eliminated)** |
| **p50 Latency (Warm)** | 60.72 ms | **66.35 ms** | Near-SQL speed via trigram bypass |
| **p95 Latency (Warm)** | 180.52 ms | **134.02 ms** | **Meets `< 150ms` floor** |

---

## 3. Bucket-by-Bucket Breakdown (25 Queries per Bucket)

```mermaid
graph LR
    A["User Query"] --> B{"Query Archetype"}
    B -->|Direct Names| C["Direct Bilingual<br/>Recall: 96% | MRR: 0.9600"]
    B -->|Egyptian Vernacular| D["Egyptian Slang<br/>Recall: 92% | MRR: 0.8500"]
    B -->|Franco & Typos| E["Franco & Typos<br/>Recall: 100% | MRR: 0.9733"]
    B -->|High-Level Intent| F["Intent / Concept<br/>Recall: 60% | MRR: 0.4933"]
```

### Detailed Bucket Metrics Table

| Query Archetype Bucket | Metric | Baseline `ILIKE` | Hybrid Smart Search | Net Gain vs Baseline |
|---|---|---|---|---|
| **Direct Bilingual** *(25 queries)* | Recall@5<br/>MRR@5 | 76.0%<br/>0.5047 | **96.0%**<br/>**0.9600** | **+20.0%**<br/>**+0.4553** |
| **Egyptian Slang** *(25 queries)* | Recall@5<br/>MRR@5 | 76.0%<br/>0.4827 | **92.0%**<br/>**0.8500** | **+16.0%**<br/>**+0.3673** |
| **Franco & Typos** *(25 queries)* | Recall@5<br/>MRR@5 | 44.0%<br/>0.3600 | **100.0%**<br/>**0.9733** | **+56.0%**<br/>**+0.6133** |
| **Intent & Concept** *(25 queries)* | Recall@5<br/>MRR@5 | 36.0%<br/>0.2980 | **60.0%**<br/>**0.4933** | **+24.0%**<br/>**+0.1953** |

---

## 4. Analysis of the Key Enhancements

### 1. Subcategory Intent / Meal Occasion Tags
- **Implementation:** In [src/arabic_english_text_normalizer.py](../src/arabic_english_text_normalizer.py), each product's `search_text` is dynamically enriched with contextual Egyptian meal occasions, recipes, and usage patterns (`Cheese`, `Yogurt`, `Sugar & Flour`, `Household Cleaners`, `Soft Drinks`, etc.).
- **Impact:** Intent & Concept Recall jumped from **36.0% (Baseline) $\rightarrow$ 60.0%**, surfacing exact household items for Suhoor, cake baking, and sanitization.

### 2. Phonetic Franco-to-Arabic Transliteration & Slang Map
- **Implementation:** Added lightweight transliteration and dialect expansion in [src/arabic_english_text_normalizer.py](../src/arabic_english_text_normalizer.py) (`normalize_and_expand_query`) mapping Egyptian Franco and slang terms (`gehina` $\rightarrow$ `جهينة`, `laban` $\rightarrow$ `لبن`, `3esh` $\rightarrow$ `عيش`, `shepsy` $\rightarrow$ `شيبسي`, `قوطة` $\rightarrow$ `طماطم`, `كولا` $\rightarrow$ `كولا بيبسي مشروبات غازية`).
- **Impact:** Franco & Typos Recall reached **100.0%** with **0.9733** MRR@5, while Egyptian Slang reached **92.0%** Recall@5.

### 3. Calibrated Fast Lexical Bypass & Candidate Scaling
- Short unexpanded queries ($\le 3$ words) check the PostgreSQL GIN trigram index first; only strong title matches (`word_similarity >= 0.62`) or exact SKU matches take the `< 5ms` lexical fast path. Weak partial trigram collisions (such as `"كولا"` matching `"جرانولا"` at `~0.50`) fall back automatically to dense vector + lexical hybrid scoring.
- Maintains warm p50 latency at **66.35 ms** and p95 latency at **134.02 ms** on standard CPU.

---

## 5. Artifact Verification Summary

| Component | Path | Status |
|---|---|---|
| Text Normalizer & Franco Map | [arabic_english_text_normalizer.py](../src/arabic_english_text_normalizer.py) | Active with intent tags & Franco/slang expansion |
| Embeddings & Index Pipeline | [build_product_embeddings_index.py](../src/build_product_embeddings_index.py) | 768-dim `multilingual-e5-base` HNSW + GIN indexes |
| Hybrid Search Engine | [hybrid_product_search_engine.py](../src/hybrid_product_search_engine.py) | Active with `0.62` lexical bypass & thread-safe pooling |
| Benchmark Evaluation Runner | [run_recall_mrr_latency_evaluation.py](../benchmarks/run_recall_mrr_latency_evaluation.py) | Verified: **87.00%** Recall@5, **0.8192** MRR@5 |
| Detailed Benchmark JSON | [evaluation_detailed_results.json](../benchmarks/evaluation_detailed_results.json) | Full 100-query results logged |
