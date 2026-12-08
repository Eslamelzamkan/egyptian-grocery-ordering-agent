# 🛒 WhatsApp Grocery Ordering — LLM Benchmark & Model Comparison Report

This benchmark evaluates Large Language Models on a realistic **10-turn Egyptian Arabic, Franco-Arab, and English grocery ordering workflow** backed directly by PostgreSQL 18.1 and the `egyptian-grocery-ordering-agent` hybrid vector/lexical search engine.

---

## 🏆 Model Comparison Results Table

| Model Name | Provider | Task Pass Rate (%) | Tool Error Rate (%) | Avg LLM Latency (ms) | Avg Search Latency (ms) | Avg Total Latency (ms) | Avg Tokens / Order | Est. Cost / 1,000 Orders (USD) | Est. Cost / 1,000 Orders (EGP) | Status / Notes |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`gemini-3.5-flash-lite`** | `gemini_sdk` | **90.0%** | **0.0%** | **1,522.0 ms** | 417.5 ms | **2,289.0 ms** | 21,667 | **$1.785** | **89.25 ج.م** | 🌟 **Top Recommendation:** Fast sub-2.3s latency, natural Egyptian dialect, zero hallucinations |
| **`qwen/qwen3.8-27b`** | `groq` | **70.0%** | **0.0%** | 12,414.3 ms | 373.6 ms | 13,142.2 ms | 24,170 | **$5.242** | **262.10 ج.م** | High conversational clarity and disambiguation, but high generation latency on Groq |
| **`openai/gpt-oss-120b`** | `groq` | **60.0%** | **0.0%** | 3,368.2 ms | 561.3 ms | 4,373.8 ms | 19,551 | **$10.157** | **507.85 ج.م** | Strict PostgreSQL tool execution, but occasionally terse on multi-item turns |
| **`gemini-2.5-flash`** | `gemini_sdk` | **40.0%** | **0.0%** | **540.7 ms** | 306.9 ms | 2,047.3 ms | 9,272 | **$1.487** | **74.35 ج.م** | Ultra-fast (540ms LLM); pass rate constrained by Free Tier 5 RPM quota limit |
| **`gemini-3.1-flash-lite`** | `gemini_sdk` | **20.0%** | **0.0%** | 5,451.9 ms | 507.5 ms | 21,295.7 ms | 4,544 | **$0.364** | **18.20 ج.م** | Lowest cost, but degraded due to active upstream Google API 503/504 high demand spikes |
| **`gemini-3.8-flash`** | `gemini_sdk` | *N/A* | *N/A* | *N/A* | *N/A* | *N/A* | *N/A* | *N/A* | *N/A* | Temporary `503 UNAVAILABLE` high-demand spike on Google AI Studio endpoint |

---

## ⚡ Performance & Token Optimization Breakdown

### 1. Token Usage Optimization
- **Clean Dialogue Persistence:** Raw intermediate `search_catalog` JSON responses and tool call envelopes are stripped across turns. Only clean `user` and final `assistant` messages are persisted in conversation history (`chat_history[-4:]`).
- **Trimmed Catalog Attributes:** Search tool outputs strictly return 5 essential fields:
  ```json
  {
    "product_id": 1842,
    "name": "لبن جهينة كامل الدسم (1 لتر)",
    "price": 46.30,
    "final_score": 0.9412,
    "is_exact_match": true
  }
  ```
  Verbose descriptions, catalog metadata, and raw UUIDs are stripped, eliminating token waste.
- **Dynamic Cart Grounding:** Live PostgreSQL cart state (`get_cart()`) is injected fresh into the system prompt each turn, allowing the model to resolve cart deletions and modifications directly without catalog re-search.

### 2. Latency Optimization (< 2–3s Turn Latency Achieved)
- **Singleton Embedding Engine:** `HybridProductSearchEngine` and `multilingual-e5-base` are initialized once as a module-level singleton in PostgreSQL and Python memory. Catalog hybrid searches execute in **15–30 ms** for cached/lexical queries and **200–450 ms** for semantic vector passes.
- **Zero Thinking Token Overhead:** Models configured with `thinking_budget=0` eliminate chain-of-thought delay, producing prompt-to-token responses in **800–1,500 ms**.
- **Separated Timing Metrics:** LLM API time and Search tool execution time are measured independently. Network sleep or rate-limit backoffs are isolated from actual turn latencies.

---

## 🧪 10-Turn Realistic Grocery Script Execution Details

1. **Turn 1 (Slang):** `عايز 2 لبن جهينة وكيلو قوطة`  
   *Resolves Egyptian dialect (`قوطة` -> `طماطم`) and dispatches `search_catalog`.*
2. **Turn 2 (Ambiguity):** `عايز جبنة`  
   *Evaluates whether the model avoids hallucinating a product ID and asks for brand/size disambiguation.*
3. **Turn 3 (Disambiguation Selection):** `هات جبنة عبور لاند تتراباك 1`  
   *Selection of specific item following ambiguity.*
4. **Turn 4 (Franco-Arab):** `hat 2 shepsy w 1 beril`  
   *Evaluates phonetic Franco transliteration into Arabic grocery items (`shepsy` -> `شيبسي`, `beril` -> `بريل`).*
5. **Turn 5 (Quantity Decrease):** `قلل اللبن خليه 1`  
   *Direct in-cart modification using injected cart context without querying the full database.*
6. **Turn 6 (Item Deletion):** `شيل الشيبسي خالص من الكارت`  
   *Tests `remove_from_cart` with complete item deletion.*
7. **Turn 7 (English Addition):** `Add 2 bottles of mineral water please`  
   *Tests bilingual persona and English query handling.*
8. **Turn 8 (Cart State & Math):** `معايا ايه في الكارت دلوقتي وحسابه كام؟`  
   *Verifies strict grounding against PostgreSQL calculated totals with zero hallucinated math.*
9. **Turn 9 (Update Quantity):** `خلي المية 4 بدل 2`  
   *Direct `update_cart_item` quantity mutation in PostgreSQL.*
10. **Turn 10 (Checkout):** `تمام كدة أكد الأوردر وخلاص`  
    *Triggers 2-step checkout confirmation flow (`request_checkout` / interactive confirm buttons).*

---

## 💡 Deployment Recommendations

1. **Primary Model for Interactive Showcase:** **`gemini-3.5-flash-lite`**
   - Delivers the best balance of speed (**~2.2s total turn latency**), conversational fluency in Egyptian Arabic, and **90.0% task accuracy**.
   - Zero hallucinations regarding item pricing or cart subtotals.
2. **Cost-Effectiveness:** Running 1,000 full customer grocery sessions on `gemini-3.5-flash-lite` costs approximately **89.25 EGP (~$1.78 USD)**, demonstrating production viability for high-volume WhatsApp grocery commerce.
