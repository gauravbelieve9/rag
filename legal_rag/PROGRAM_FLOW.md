# Legal RAG System — Full Technical Program Flow
*Research Reference Document — Indian Legal Complaint Analysis System*

---

## Abstract

This system implements a **RAG (Retrieval-Augmented Generation) Architecture** for automated Indian legal complaint analysis. The system accepts a natural-language complaint (or legal query) and returns a structured JSON response identifying: the victim, alleged culprit, applicable legal charges with sections, and a plain-language legal note. The architecture consists of a single runtime layer:

**RAG Layer** (runtime): Retrieves relevant statute chunks from a 20,112-vector FAISS index built from 41 Indian legal PDFs; a LangGraph pipeline with ReAct query engineering, hybrid BM25+dense retrieval, cross-encoder reranking, generative LLM response, and an Evaluation Agent feedback loop.

**Knowledge base:** 41 Indian Acts / statutes, 20,112 text chunks, 768-dimensional dense vectors  
**Benchmark:** 400 ground-truth queries across 33 Acts and 60 legal domains  
**Primary retrieval metric:** Act Hit Rate = 75.0% at top-10  
**Mean retrieval latency:** 27.6 ms

---

## Three Runtime Paths

| # | Entry Point | Purpose |
|---|---|---|
| 1 | `app.py` | Streamlit web UI — interactive complaint analysis |
| 2 | `main_research.py` | CLI — full LangGraph pipeline with feedback loop |
| 3 | `run_benchmark.py` | Automated evaluation against 400-query ground-truth |

---

## 1. System Architecture — Big Picture

```
╔══════════════════════════════════════════════════════════════════════════════════╗
║                         RAG LAYER  (runtime)                                   ║
╠══════════════════════════════════════════════════════════════════════════════════╣
║                                                                                 ║
║  Knowledge Base Construction (run once):                                        ║
║     legal_docs/*.pdf (41 files)                                                 ║
║        → PyMuPDF text extraction                                                ║
║        → RecursiveCharacterTextSplitter (700 tokens, 85-token overlap)         ║
║        → SentenceTransformer.encode() → L2-normalize → FAISS.add()             ║
║        → faiss_index.pkl  {index, texts[], metadatas[], embedding_model}       ║
║        → BM25Okapi built on first load (in-memory)                             ║
║                                                                                 ║
║  Per-Query Pipeline (LangGraph — CLI path):                                     ║
║     User Query                                                                  ║
║        → [Node 1] query_engineer_node  (ReAct Agent)                           ║
║        → [Node 2] retrieve_node        (Hybrid BM25 + FAISS + CrossEncoder)    ║
║        → [Node 3] generate_node        (DeepSeek V3.1 / flan-t5-base)          ║
║        → [Node 4] evaluate_node        (Evaluation Agent)                      ║
║              ↓ FAIL (max 2 retries)  ──────────────────────────────────────↑   ║
║        → Final structured JSON response                                        ║
║                                                                                 ║
╚══════════════════════════════════════════════════════════════════════════════════╝
```

---

## 2. Complete File Inventory

### 2.1 Core RAG Pipeline

| File | Lines | Role |
|------|-------|------|
| `config.py` | ~250 | Central configuration class (`RAGConfig`) |
| `vector_db_research.py` | ~600 | PDF ingestion → FAISS index creation |
| `rag_research.py` | ~550 | FAISS retriever, hybrid search, reranker |
| `llm_research.py` | ~700 | LangGraph 4-node pipeline + ReAct + Eval Agent |
| `app.py` | ~800 | Streamlit web UI |
| `main_research.py` | ~200 | CLI entry point |
| `logger_config.py` | ~300 | Structured logging, MetricsTracker, AuditLogger |

### 2.2 Benchmark and Evaluation

| File | Lines | Role |
|------|-------|------|
| `benchmark_dataset.json` | 400 queries | Ground-truth dataset (GT-001 to GT-400) |
| `evaluation_metrics.py` | ~400 | All retrieval + generation metric functions |
| `run_benchmark.py` | ~250 | CLI benchmark runner |
| `requirements.txt` | — | All Python dependencies |

### 2.3 Runtime Artifact Directories

| Directory | Contents |
|-----------|----------|
| `legal_docs/` | Source PDF statutes (41 files, input only) |
| `faiss_index.pkl` | Serialized FAISS index + texts + metadata |
| `logs/` | Rotating JSON log files (max 10 MB × 5 backups) |
| `metrics/` | Per-session retrieval + pipeline JSON metric reports |
| `query_cache/` | Per-query result cache (1-hour TTL, SHA-256 key) |
| `audit_logs/` | Full query + context + response records per request |
| `feedback_logs/` | User 👍/👎 ratings from Streamlit UI |

---

## 3. Configuration Layer — `config.py`

All system parameters are centralized in `RAGConfig`. No magic numbers exist in other files.

### 3.1 Chunking Parameters

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| `CHUNK_SIZE` | 700 tokens | Optimal for unstructured legal PDFs (600–800 range) |
| `CHUNK_OVERLAP` | 85 tokens | 12.1% overlap — reduces context boundary loss |
| `SEPARATORS` | 9-level hierarchy | Section, Article, Clause, Rule, Schedule, \n\n, \n, space, char |

Legal-specific separators in priority order:
```
"\n\nSection "   → Act sections (highest priority)
"\n\nArticle "   → Constitution articles
"\n\nClause "    → Contract clauses
"\n\nRule "      → Delegated rules
"\n\nSchedule "  → Schedules
"\n\n"           → Paragraph breaks
"\n"             → Line breaks
" "              → Word level
""               → Character fallback
```

### 3.2 Embedding Parameters

| Parameter | Value |
|-----------|-------|
| `EMBEDDING_MODEL` | `sentence-transformers/all-mpnet-base-v2` |
| Vector dimension | 768 |
| `INDEX_TYPE` | `flat_ip` (inner product on L2-normalized vectors = cosine similarity) |
| `HNSW_M` | 32 (bidirectional links, if HNSW used) |
| `HNSW_EF_CONSTRUCTION` | 200 |

### 3.3 Retrieval Parameters

| Parameter | Value |
|-----------|-------|
| `INITIAL_RETRIEVE_K` | 20 (candidates before reranking) |
| `FINAL_RETRIEVE_K` | 10 (results returned) |
| `RERANKER_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| `RERANKING_THRESHOLD` | 0.0 (include all; adjustable) |
| Hybrid fusion weight `alpha` | 0.65 (dense) + 0.35 (BM25) |

### 3.4 LLM Parameters

| Parameter | Value |
|-----------|-------|
| `LLM_MODEL` | `deepseek-ai/deepseek-v3.1` |
| `LLM_TEMPERATURE` | 0.0 (deterministic) |
| `LLM_TOP_P` | 0.7 |
| `LLM_MAX_TOKENS` | 8,192 |
| `LLM_MAX_RETRIES` | 3 |
| `LLM_RETRY_BACKOFF` | 2.0× (exponential backoff) |
| `LLM_TIMEOUT` | 120 seconds |
| Local fallback | `google/flan-t5-base` |

### 3.5 Caching

| Parameter | Value |
|-----------|-------|
| `USE_QUERY_CACHE` | True |
| `QUERY_CACHE_TTL` | 3600 s (1 hour) |
| Cache key | SHA-256 hash of query string |

---

## 4. Phase A — Knowledge Base Construction (`vector_db_research.py`)

Run **once** before any RAG path. Produces `faiss_index.pkl`.

### 4.1 Full Call Chain

```
PDFProcessorResearch.process_pdfs(pdf_dir="legal_docs/")
  │
  ├─ [parallel, max_workers=4]
  │    process_pdf(file)
  │      → fitz.open()                          # PyMuPDF — robust PDF extraction
  │      → process_page_from_text(page_text)
  │           → clean_text()                    # remove headers/footers, fix ligatures
  │           → nlp(text) or basic split        # spaCy sentence tokenization (fallback)
  │      → text_splitter.split_text()           # RecursiveCharacterTextSplitter
  │           chunk_size=700, overlap=85, separators=[9-level hierarchy]
  │      → LegalMetadataExtractor.extract_section_number()   # regex: Section \d+[A-Za-z]*
  │      → LegalMetadataExtractor.extract_act_name()         # from filename stem
  │      → LegalMetadataExtractor.detect_subsection_level()  # 0=main, 1=sub, 2=clause
  │
  └─ PDFProcessorResearch.create_faiss_index(chunks, metadatas)
       → SentenceTransformer.encode(chunks, batch_size=32, show_progress_bar=True)
       → np.linalg.norm() → L2-normalize embeddings
       → faiss.IndexFlatIP(768)                 # Inner product = cosine on normalized vecs
       → index.add(normalized_embeddings)
       → pickle.dump({index, texts, metadatas, embedding_model, index_type, created_at})
       → faiss_index.pkl
```

### 4.2 Metadata Schema Per Chunk

```json
{
  "source_file":     "bharatiya_nyaya_sanhita.pdf",
  "act_name":        "Bharatiya Nyaya Sanhita",
  "page_number":     12,
  "chunk_index":     3,
  "section_number":  "103",
  "subsection_level": 0,
  "char_count":      642
}
```

### 4.3 Knowledge Base Statistics

| Statistic | Value |
|-----------|-------|
| Source PDFs | 41 Indian Acts |
| Total text chunks | 20,112 |
| Vector dimensions | 768 |
| Index type | `faiss.IndexFlatIP` (exact, inner product) |
| Embedding model | `all-mpnet-base-v2` |
| Index file size | ~600 MB (pickle) |

### 4.4 BM25 Index (auto-built on first load)

When `FAISSRetrieverResearch` loads `faiss_index.pkl`, it immediately calls `_build_bm25_index()`:

```python
from rank_bm25 import BM25Okapi

tokenized_corpus = [text.lower().split() for text in self.texts]
self.bm25_index = BM25Okapi(tokenized_corpus)
```

This creates an in-memory BM25 inverted index over all 20,112 chunks (used for sparse retrieval in hybrid search).

---

## 5. Phase B — Hybrid Retrieval (`rag_research.py`)

### 5.1 Retrieval Algorithm — Step by Step

`FAISSRetrieverResearch.hybrid_retrieve(query, k=10, alpha=0.65)`:

```
Step 1 — Empty query guard
   if query.strip() == "": return []

Step 2 — Cache lookup
   key = SHA-256(query)
   if key in cache and not expired: return cached_result

Step 3 — Dense encoding
   q_vec = embedding_model.encode([query])   # shape: (1, 768)
   q_vec = q_vec / ||q_vec||₂               # L2-normalize

Step 4 — FAISS search
   D, I = faiss_index.search(q_vec, initial_k=20)
   → D: cosine similarity scores (inner product on normalized vecs)
   → I: indices of top-20 candidate chunks

Step 5 — BM25 scoring
   candidate_texts = [self.texts[i] for i in I[0]]
   bm25_scores = bm25_index.get_scores(query.lower().split())
   candidate_bm25 = [bm25_scores[i] for i in I[0]]

Step 6 — Min-max normalization
   dense_norm = (D[0] - min(D[0])) / (max(D[0]) - min(D[0]) + ε)
   bm25_norm  = (bm25 - min(bm25)) / (max(bm25) - min(bm25) + ε)

Step 7 — Reciprocal Rank Fusion
   fused_score[i] = alpha × dense_norm[i] + (1 - alpha) × bm25_norm[i]
                  = 0.65 × dense_norm[i] + 0.35 × bm25_norm[i]

Step 8 — Sort by fused score, keep top candidates

Step 9 — Cross-encoder reranking
   pairs = [(query, text_i) for each candidate]
   rerank_scores = CrossEncoder("ms-marco-MiniLM-L-6-v2").predict(pairs)
   filter by reranking_threshold (default 0.0)
   sort by rerank_score descending
   return top k=10

Step 10 — Cache result, record metrics
```

### 5.2 Fallback Chain

```
hybrid_retrieve()
    ↓ (if rank_bm25 not installed)
retrieve()           # dense-only: encode → FAISS → CrossEncoder
    ↓ (if CrossEncoder fails)
retrieve_basic()     # encode → FAISS only, no reranking
```

### 5.3 Diversity Retrieval (optional, used in Streamlit)

`retrieve_with_diversity(query, k)` — de-duplicates results so no single act dominates:
```
all_results = hybrid_retrieve(query, k=k*2)
seen_acts = {}
for result in all_results:
    act = result["metadata"]["act_name"]
    if act not in seen_acts or count < diversity_limit:
        keep(result)
        seen_acts[act] += 1
```

---

## 6. Phase C — LangGraph Query Pipeline (`llm_research.py`)

### 6.1 Pipeline State

```python
class State(TypedDict):
    query:          str    # current query (may be refined on retries)
    original_query: str    # user's original query — never overwritten
    contexts:       List[str]
    response:       str
    metadata:       Optional[Dict[str, Any]]
    eval_attempts:  int    # number of evaluate→refine cycles triggered (max 2)
    dynamic_k:      int    # retrieval k; starts at FINAL_RETRIEVE_K, +5 per retry
    quality_pass:   bool   # True when Evaluation Agent approves
    eval_feedback:  str    # Evaluation Agent critique fed back to query engineer
```

### 6.2 Node 1 — `query_engineer_node` (ReAct Agent)

**Trigger:** First call OR after Evaluation Agent sends feedback.

```
if eval_attempts == 0:
    # First pass — rule-based abbreviation expansion
    _rule_based_query_expand(query)
    Mappings applied:
      IPC   → BNS (Bharatiya Nyaya Sanhita)
      CrPC  → BNSS (Bharatiya Nagarik Suraksha Sanhita)
      IEA   → BSA (Bharatiya Sakshya Adhiniyam)
      IT Act → Information Technology Act
      MV Act → Motor Vehicles Act
      NDPS  → Narcotics Drugs and Psychotropic Substances Act
      POCSO → Protection of Children from Sexual Offences Act
      POSH  → Sexual Harassment of Women at Workplace Act
      RTI   → Right to Information Act
      PCA   → Prevention of Corruption Act
      PMLA  → Prevention of Money Laundering Act
    Append eval_feedback as retrieval hint (if any)

else:
    # Retry pass — LLM reformulation
    _llm_query_engineer(original_query, eval_feedback)
    Prompt: "Rewrite this query to improve legal document retrieval.
             Original: {original_query}
             Evaluator feedback: {eval_feedback}"
    → LLM returns improved query
    → dynamic_k += 5  (expand retrieval window)
    → fallback: return original_query if LLM unavailable
```

### 6.3 Node 2 — `retrieve_node`

```
effective_k = state["dynamic_k"]  # starts at 10, grows to 15, 20 on retries

contexts = retriever.hybrid_retrieve(query, k=effective_k)
  → returns List[{"text": str, "metadata": {...}, "score": float}]

state["contexts"] = [ctx["text"] for ctx in contexts]
```

### 6.4 Node 3 — `generate_node`

```
system_prompt = _generate_system_prompt()
  → RAGConfig.SYSTEM_PROMPT (multi-domain Indian law expert persona)

user_prompt = _generate_user_prompt(query, contexts)
  → "Analyze complaint: {query}\n\nRelevant legal provisions:\n{contexts}"
  → Expected JSON output schema:
     {
       "victim":   "...",
       "culprit":  "...",
       "charges":  [{"act": "...", "section": "...", "description": "..."}],
       "note":     "..."
     }

_call_llm_with_retry(system_prompt, user_prompt)
  → Attempt 1: client.chat.completions.create(model, messages, temperature, top_p, max_tokens)
  → On failure: wait 2^attempt seconds, retry (max 3 attempts)
  → On all failures: return structured error JSON

_validate_json_response(response_text)
  → brace-counting parser (not regex greedy):
     depth=0; for each char: if '{' depth++, if '}' depth--
     extract substring from first '{' to depth=0 position
  → json.loads() validation
  → if invalid: attempt repair (strip markdown fences, fix trailing commas)
```

### 6.5 Node 4 — `evaluate_node` (Evaluation Agent)

```
structural_check:
  ✓ response is valid JSON
  ✓ "charges" key exists and is non-empty list
  ✓ no "error" key in response
  ✓ response length > 150 characters

if structural_check passes AND LLM API available:
  semantic_check (LLM as reviewer):
    prompt: "Review this legal analysis. Reply PASS or FAIL: <reason>"
    parse first word of reply: "PASS" or "FAIL"

routing:
  if (structural_check FAILED or semantic_check == "FAIL") AND eval_attempts < 2:
      state["eval_feedback"] = failure_reason
      state["eval_attempts"] += 1
      → route to query_engineer_node  ← FEEDBACK LOOP

  else:
      state["quality_pass"] = True
      → route to END
```

### 6.6 LangGraph Graph Definition

```python
graph = StateGraph(State)
graph.add_node("query_engineer", query_engineer_node)
graph.add_node("retrieve",       retrieve_node)
graph.add_node("generate",       generate_node)
graph.add_node("evaluate",       evaluate_node)

graph.set_entry_point("query_engineer")
graph.add_edge("query_engineer", "retrieve")
graph.add_edge("retrieve",       "generate")
graph.add_edge("generate",       "evaluate")
graph.add_conditional_edges(
    "evaluate",
    _route_after_evaluate,          # returns "query_engineer" or END
    {"query_engineer": "query_engineer", END: END}
)
```

### 6.7 Output JSON Schema

```json
{
  "victim":   "Name or description of the complainant/victim",
  "culprit":  "Name or description of the accused",
  "charges":  [
    {
      "act":         "Bharatiya Nyaya Sanhita, 2023",
      "section":     "103",
      "description": "Punishment for murder"
    }
  ],
  "note": "Plain-language legal summary for the complainant"
}
```

---

## 7. Runtime Path 1 — Streamlit Web UI (`app.py`)

The Streamlit UI provides the same retrieval backend but a **separate inline generation flow** (no LangGraph). It adds user feedback collection.

```
app.main()
  │
  ├─ load_retriever()                       [cached via @st.cache_resource]
  │    → FAISSRetrieverResearch()           (loads FAISS + builds BM25)
  │
  ├─ sidebar
  │    → model selector: DeepSeek API / Local HF
  │    → feedback count from feedback_logs/feedback.jsonl
  │
  ├─ st.chat_input()  →  user_message
  │
  ├─ retrieve_contexts(query)
  │    → retriever.hybrid_retrieve(query, k=10)
  │    → fallback to retriever.retrieve(query, k=10) if BM25 unavailable
  │
  ├─ [status widget] "Evaluation Agent: reviewing..."
  │
  ├─ if model == "DeepSeek":
  │    generate_with_deepseek(query, contexts, api_key, base_url)
  │      → openai.Client.chat.completions.create()
  │      → parse_json_response() via brace-counting
  │  else:
  │    generate_with_hf(query, contexts)
  │      → load_hf_llm()   [sets HF_HUB_OFFLINE=1, local_files_only=True]
  │      → pipeline("text2text-generation", model="google/flan-t5-base")
  │      → tokenize prompt → generate → decode
  │
  ├─ render_structured_response(parsed_json)
  │    → html.escape() on ALL LLM-generated strings (XSS prevention)
  │    → display victim, culprit, charges table, note
  │
  ├─ render_metrics(retrieval_ms, llm_ms, total_ms, context_count)
  │
  ├─ render_contexts(contexts)              [expandable per-chunk view]
  │    → html.escape() on chunk text
  │
  └─ feedback_buttons(query, response)
       → 👍 saves {timestamp, query, response, rating: "positive"}
       → 👎 saves {timestamp, query, response, rating: "negative"}
       → feedback_logs/feedback.jsonl   (newline-delimited JSON)
```

**Key difference from CLI path:** No LangGraph, no automatic retry loop. The Evaluation Agent widget is informational only (shows structural pass/fail). User manually re-queries if unsatisfied.

---

## 8. Runtime Path 2 — CLI (`main_research.py`)

```
main_research.py
  → argparse: --query "..." or interactive mode
  → LegalRAGCLI.__init__()
       → LLMInterfaceResearch()           (loads retriever + LangGraph graph)
  → LLMInterfaceResearch.process_query(query)
       → graph.invoke(initial_state)
            initial_state = {
              query:          query,
              original_query: query,
              contexts:       [],
              response:       "",
              metadata:       None,
              eval_attempts:  0,
              dynamic_k:      10,
              quality_pass:   False,
              eval_feedback:  ""
            }
       → returns final State
  → print structured JSON response
  → AuditLogger.log(query, contexts, response, latency)
```

**API key:** If `OPENAI_API_KEY` is set, the system uses the DeepSeek/OpenAI API. Without it, the system automatically falls back to the local `google/flan-t5-base` model (lower quality, no internet required).

---

## 9. Runtime Path 3 — Benchmark Evaluation (`run_benchmark.py`)

### 9.1 Ground-Truth Dataset (`benchmark_dataset.json`)

| Property | Value |
|----------|-------|
| Total queries | 400 (GT-001 to GT-400) |
| Indian Acts covered | 33 |
| Legal domains | 60 |
| Difficulty split | Easy: 98 / Medium: 174 / Hard: 128 |
| Query types | act-level retrieval, section-level, cross-act, edge cases |

Each entry schema:
```json
{
  "id": "GT-042",
  "query": "A person was beaten and robbed on the street at night...",
  "expected_acts": ["Bharatiya Nyaya Sanhita"],
  "expected_sections": ["103", "304"],
  "domain": "criminal",
  "difficulty": "medium",
  "keywords": ["robbery", "assault", "bodily harm"]
}
```

### 9.2 Benchmark Run Flow

```
run_benchmark.py --retrieval-only --top-k 10
  │
  ├─ load benchmark_dataset.json           (400 queries)
  ├─ FAISSRetrieverResearch()              (load FAISS + build BM25 index)
  │
  ├─ for each query in dataset:
  │    t_start = time.perf_counter()
  │    results = retriever.retrieve(query, k=10)   # dense + CrossEncoder rerank
  │    latency = time.perf_counter() - t_start
  │
  │    retrieved_acts = extract_act_names(results)  # from metadata
  │    retrieved_acts = fuzzy_normalize(retrieved_acts, _ACT_ALIASES)
  │
  │    metrics = evaluate_retrieval(retrieved_acts, expected_acts, k=10)
  │      → precision_at_k(), recall_at_k(), f1_at_k()
  │      → mean_reciprocal_rank()
  │      → hit_rate()
  │
  │    also: section_hit_rate(), section_recall_at_k()
  │
  ├─ aggregate_metrics()
  │    → mean of each metric across all 400 queries
  │    → per-domain breakdown
  │
  ├─ print_summary()
  └─ save_evaluation_report()
       → metrics/benchmark_report_{YYYYMMDD_HHMMSS}.json
```

### 9.3 Act Name Normalization (`_ACT_ALIASES`)

Because PDF filenames differ from expected act names (e.g., hashed BNS filename), fuzzy matching is applied:

```python
_ACT_ALIASES = {
    "bharatiya nyaya sanhita":          ["bns", "bharatiya nyaya sanhita 2023"],
    "bharatiya nagarik suraksha sanhita": ["bnss", "crpc replacement"],
    "bharatiya sakshya adhiniyam":       ["bsa", "indian evidence act replacement"],
    "information technology act":        ["it act", "cyber law"],
    "pocso":                             ["protection of children from sexual offences"],
    ...  # 30+ aliases
}
```

Matching uses `difflib.SequenceMatcher` with threshold 0.75 for partial fuzzy match.

### 9.4 Evaluation Metric Formulas

$$\text{Precision@K} = \frac{|\text{retrieved}_K \cap \text{relevant}|}{K}$$

$$\text{Recall@K} = \frac{|\text{retrieved}_K \cap \text{relevant}|}{|\text{relevant}|}$$

$$\text{F1@K} = \frac{2 \times P@K \times R@K}{P@K + R@K}$$

$$\text{MRR} = \frac{1}{|Q|} \sum_{i=1}^{|Q|} \frac{1}{\text{rank}_i}$$

$$\text{Hit Rate@K} = \frac{1}{|Q|} \sum_{i=1}^{|Q|} \mathbf{1}[\exists \text{ relevant item in top-K}_i]$$

---

## 10. Benchmark Results (Run: 2026-05-27, 400 queries)

### 10.1 Aggregate Metrics

| Metric | Score |
|--------|-------|
| **Act Hit Rate@10** | **75.0%** |
| Act Recall@10 | 72.9% |
| Act Precision@10 | 45.4% |
| Act F1@10 | 51.4% |
| Act MRR | 0.564 |
| Section Hit Rate@10 | 18.8% |
| Section Recall@10 | 7.9% |
| **Mean Retrieval Latency** | **27.6 ms** |

### 10.2 Per-Domain Act Recall

| Domain | Queries | Act Recall@10 |
|--------|---------|---------------|
| arbitration | 10 | 100.0% |
| civil_procedure | 11 | 100.0% |
| companies | 12 | 100.0% |
| competition | 10 | 100.0% |
| gi (Geographical Indications) | 4 | 100.0% |
| patent | 9 | 100.0% |
| pocso | 11 | 100.0% |
| real_estate | 12 | 100.0% |
| sc_st_atrocity | 9 | 100.0% |
| sexual_harassment | 9 | 100.0% |
| trademark | 10 | 100.0% |
| wildlife | 11 | 100.0% |
| labour | 12 | 91.7% |
| money_laundering | 10 | 90.0% |
| cyber | 21 | 85.7% |
| constitutional | 20 | 60.0% |
| consumer | 19 | 47.4% |
| criminal | 37 | **2.7%** *(BNS hash filenames — known limitation)* |
| family_court | 8 | **0%** *(alias spacing bug — known limitation)* |

### 10.3 Known Limitations

| Issue | Cause | Impact |
|-------|-------|--------|
| Criminal domain 2.7% act recall | BNS PDF stored under SHA-256 hash filename, not matched by act alias | 37 queries misclassified |
| Family Court 0% act recall | Spacing bug in `_ACT_ALIASES` dict | 8 queries unmatched |
| Section recall 18.8% | Section numbers in metadata rely on regex — misses non-standard numbering | System-wide |

Report file: `metrics/benchmark_report_20260527_135623.json`

---

## 11. Feedback Loops — Detailed

### Loop 1 — RAG Quality Gate (LangGraph, runtime)

```
query_engineer_node
        │
        ↓
  retrieve_node
        │
        ↓
  generate_node
        │
        ↓
  evaluate_node ──── PASS ──────────────────────→ END
        │
      FAIL (eval_attempts < 2)
        │
        │  eval_feedback = "Charges list empty" / "Invalid JSON" / "LLM: FAIL: ..."
        │  eval_attempts += 1
        │  dynamic_k    += 5  (expand retrieval window)
        │
        └──────────────────────────────────────→ query_engineer_node
```

**Maximum pipeline depth:** 3 evaluate passes (initial + 2 retries).  
**State preserved across retries:** `original_query` (never mutated), `eval_attempts`, `dynamic_k`, `eval_feedback`.

### Loop 2 — User Feedback (Streamlit UI)

```
User sees response
   → clicks 👍: {query, response, rating="positive", timestamp} → feedback.jsonl
   → clicks 👎: {query, response, rating="negative", timestamp} → feedback.jsonl

Sidebar shows:
   "Feedback collected: N responses"
```

This data can be used as a future training signal for reinforcement learning from human feedback (RLHF).

---

## 12. Logging and Observability (`logger_config.py`)

### 14.1 Log Infrastructure

| Component | Class | Output |
|-----------|-------|--------|
| Structured logger | `JSONFormatter` | `logs/legal_rag_*.log` (rotating, 10 MB × 5) |
| Contextual timer | `ContextualTimer` | Injects duration into log entry |
| Metrics tracker | `MetricsTracker` | `metrics/session_{timestamp}.json` |
| Audit logger | `AuditLogger` | `audit_logs/audit_{timestamp}.jsonl` |

### 14.2 MetricsTracker — What Is Recorded

**Per retrieval call:**
```json
{
  "timestamp": "2026-05-27T08:15:30Z",
  "query_length": 142,
  "k_requested": 10,
  "retrieval_time_ms": 27.6,
  "mean_retrieval_score": 0.743,
  "max_retrieval_score": 0.891,
  "mean_reranking_score": 0.412,
  "top_k_results": 10
}
```

**Per LLM call:**
```json
{
  "timestamp": "...",
  "model": "deepseek-ai/deepseek-v3.1",
  "query_length": 142,
  "context_length": 4821,
  "llm_time_ms": 3240,
  "response_length": 512,
  "tokens_used": 1847
}
```

**Per pipeline call:**
```json
{
  "timestamp": "...",
  "total_time_ms": 3268,
  "retrieval_time_ms": 27.6,
  "llm_time_ms": 3240,
  "contexts_used": 10,
  "success": true,
  "error": null
}
```

### 14.3 Audit Log Schema

```json
{
  "timestamp": "2026-05-27T08:15:30Z",
  "query": "A person was assaulted...",
  "contexts": ["<chunk_text_1>", "<chunk_text_2>", ...],
  "response": "{\"victim\": ..., \"charges\": [...]}",
  "latency_ms": 3268
}
```

---

## 13. Security Measures Implemented

| Threat | Mitigation |
|--------|-----------|
| XSS via LLM output in Streamlit | `html.escape()` applied to all LLM-generated strings before HTML rendering |
| Prompt injection via query | `original_query` preserved separately; LLM reformulation is bounded |
| Model download over corporate proxy | `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `local_files_only=True` |
| API key exposure | Read from environment variables only; never hardcoded |
| Greedy JSON regex exploit | Replaced with brace-counting parser (not susceptible to ReDoS) |

---

## 14. Deployment Order — Step by Step

```bash
# 1. Install all dependencies
pip install -r requirements.txt

# 2. Place source PDFs (41 Indian Acts)
# → legal_docs/*.pdf

# 3. Build knowledge base (run once)
python vector_db_research.py
# Output: faiss_index.pkl

# 4. [Optional] Set LLM API credentials for full-quality responses
#    Without this, the system falls back to local flan-t5-base automatically
set OPENAI_API_KEY=your_key_here
set OPENAI_BASE_URL=https://api.deepseek.com/v1

# 5. Run benchmark evaluation (retrieval-only, no API key needed)
python run_benchmark.py --retrieval-only --top-k 10
# Output: metrics/benchmark_report_*.json

# 6a. Start web UI
$env:HF_HUB_OFFLINE="1"; $env:TRANSFORMERS_OFFLINE="1"
streamlit run app.py
# → http://localhost:8501

# 6b. OR run CLI
python main_research.py --query "A person was beaten and robbed..."
```

---

## 15. Data Flow Diagram — End to End

```
[User types complaint in Streamlit / CLI]
              │
              ▼
    ┌─────────────────────┐
    │  query_engineer     │  Rule-based: IPC→BNS, CrPC→BNSS, etc.
    │  (ReAct Agent)      │  LLM-based: reformulate on retry
    └─────────┬───────────┘
              │ refined_query
              ▼
    ┌─────────────────────────────────────────────────┐
    │  FAISSRetrieverResearch.hybrid_retrieve()        │
    │                                                 │
    │  query → SentenceTransformer.encode() → 768-d   │
    │       ↓                                         │
    │  faiss.search(query_vec, k=20)                  │
    │       ↓ top-20 dense candidates                 │
    │  BM25Okapi.get_scores(query_tokens)             │
    │       ↓ sparse scores for same 20 candidates    │
    │  fused = 0.65×dense_norm + 0.35×bm25_norm       │
    │       ↓ sort by fused score                     │
    │  CrossEncoder.predict([(query, chunk_i), ...])  │
    │       ↓ rerank → top-10 final chunks            │
    └─────────┬───────────────────────────────────────┘
              │ 10 legal text chunks + metadata
              ▼
    ┌─────────────────────┐
    │  generate_node      │  System prompt: Indian law expert persona
    │  (DeepSeek V3.1     │  User prompt: complaint + 10 context chunks
    │   or flan-t5-base)  │  → JSON: {victim, culprit, charges[], note}
    └─────────┬───────────┘
              │ JSON response
              ▼
    ┌─────────────────────┐
    │  evaluate_node      │  Structural: valid JSON + charges + length
    │  (Evaluation Agent) │  Semantic:   LLM reviewer PASS/FAIL
    └─────────┬───────────┘
              │
         PASS │     FAIL (retry < 2)
              │         └──────────→ back to query_engineer_node
              ▼
    ┌─────────────────────┐
    │  Final Response     │  {victim, culprit, charges, note}
    │  Render in UI       │  + retrieval metrics + source chunks
    └─────────────────────┘
              │
              ▼
    [User clicks 👍 or 👎]  → feedback_logs/feedback.jsonl
```

---

## 16. Models and Libraries Summary

| Model / Library | Version | Role |
|----------------|---------|------|
| `sentence-transformers/all-mpnet-base-v2` | HF hub | Dense embeddings (768-d) |
| `cross-encoder/ms-marco-MiniLM-L-6-v2` | HF hub | Cross-encoder reranker |
| `google/flan-t5-base` | HF hub | Local generative LLM fallback (250M params) |
| `deepseek-ai/deepseek-v3.1` | API | Primary generative LLM |
| `faiss-cpu` | 1.x | Approximate nearest-neighbor search |
| `rank-bm25` | 0.2.x | BM25Okapi sparse retrieval |
| `sentence-transformers` | 5.1.2 | Embedding framework |
| `langgraph` | 0.x | 4-node stateful pipeline |
| `langchain-text-splitters` | 1.0.0 | RecursiveCharacterTextSplitter |
| `transformers` | 4.57.3 | AutoModel, pipeline |
| `openai` | 2.24.0 | OpenAI-compatible API client |
| `streamlit` | 1.53.1 | Web UI framework |
| `PyMuPDF (fitz)` | 1.27.1 | PDF text extraction |
| `spaCy` | 3.8.14 | Sentence tokenization (en_core_web_sm) |

---

## 17. One-Line Summary

```
PDFs(41 acts) → chunks(700 tok, 85 overlap) → FAISS(20,112 vectors, 768-d) + BM25
  → query_engineer(abbrev expand) → hybrid_retrieve(BM25+dense+rerank) → LLM(JSON)
    → evaluate_agent(struct+semantic) → retry(max 2) → final_response

benchmark(400 GT queries) → Precision/Recall/F1/MRR/HitRate → 75% act HR @ 27.6ms
```

---

## 18. Complete Working of the System — Step-by-Step Narrative

This section explains how the entire system works from user input to final output, tracing every transformation along the way.

### 18.1 How a User Query is Processed (Complete Trace)

**Scenario:** A user types into the Streamlit UI:
> *"My employer has not paid my salary for 3 months and is threatening me with termination if I complain."*

**Step 1 — Input Received**
The `st.chat_input()` widget in `app.py` captures the text and stores it as `user_message`.

**Step 2 — Query Engineering (Abbreviation Expansion)**
`_rule_based_query_expand()` runs regex substitutions:
- No abbreviations found in this query → query passes through unchanged
- The query is: *"My employer has not paid my salary for 3 months..."*

**Step 3 — Query Encoding**
```
SentenceTransformer("all-mpnet-base-v2").encode(["My employer has not paid..."])
→ numpy array of shape (1, 768)
→ L2-normalize: vector / ||vector||₂
→ normalized_query_vec  (768-dimensional unit vector)
```

**Step 4 — FAISS Dense Search**
```
D, I = faiss_index.search(normalized_query_vec, k=20)
→ D[0] = [0.82, 0.79, 0.77, 0.74, ...]  (cosine similarity scores)
→ I[0] = [4521, 8832, 1203, 9011, ...]  (chunk indices in the index)
→ Top 20 candidates selected
```

**Step 5 — BM25 Sparse Scoring**
```
tokens = ["my", "employer", "has", "not", "paid", "my", "salary", ...]
bm25_scores = bm25_index.get_scores(tokens)
→ Score for each of the 20,112 chunks based on term frequency × inverse document frequency
→ Extract scores for only the 20 FAISS candidates
→ candidate_bm25 = [2.1, 0.8, 3.4, 1.2, ...]
```

**Step 6 — Score Fusion**
```
dense_norm = min-max normalize D[0]  → [1.0, 0.84, 0.71, ...]
bm25_norm  = min-max normalize candidate_bm25 → [0.58, 0.19, 1.0, ...]
fused = 0.65 × dense_norm + 0.35 × bm25_norm
      = [0.65×1.0 + 0.35×0.58, ...] = [0.853, ...]
→ Sort by fused score descending → reordered top-20
```

**Step 7 — Cross-Encoder Reranking**
```
pairs = [("My employer has not paid my salary...", chunk_text_4521),
         ("My employer has not paid my salary...", chunk_text_8832), ...]
rerank_scores = CrossEncoder.predict(pairs)
→ scores like [8.2, 3.1, 9.4, 2.8, ...]  (raw logits, not probabilities)
→ Sort descending → top 10 selected
```
Result: The top-10 chunks are from the **Payment of Wages Act**, **Industrial Disputes Act**, **Minimum Wages Act**, and **Labour Laws**.

**Step 8 — Context Formatting**
Each chunk is prefixed with its source:
```
"[Payment of Wages Act - Section 5 - Page 4]
Every employer shall pay the wages earned by an employed person before..."

"[Industrial Disputes Act - Section 33C - Page 21]
Where any money is due to a workman from an employer..."
```

**Step 9 — Prompt Construction**

System prompt (from `RAGConfig.SYSTEM_PROMPT`):
```
You are an advanced, conservative AI legal reviewer and legal assistant specializing
in all domains of Indian law, including but not limited to:
- Criminal laws (e.g., BNS, BNSS, BSA or equivalents)
- Constitutional law (e.g., Fundamental Rights like Articles 14-32)
- Civil laws (e.g., contracts, property, family courts, tribunals, arbitration)
- Corporate/commercial laws...
- Special acts (e.g., SC/ST prevention of atrocities, POCSO, POSH, NDPS)
...
```

User prompt (from `_generate_user_prompt()`):
```
TASK:
Analyze the given complaint and provided contexts.
Use ONLY the contexts and valid legal sources — never hallucinate...
...
INPUT COMPLAINT:
My employer has not paid my salary for 3 months...

CONTEXTS (for reference only, do not invent beyond these):
[Payment of Wages Act - Section 5 - Page 4]
Every employer shall pay the wages earned...
[Industrial Disputes Act - Section 33C - Page 21]
Where any money is due to a workman...
...

OUTPUT FORMAT:
Respond ONLY in valid JSON.
{
  "victim": "...",
  "culprit": "...",
  "charges": [{"law": "...", "description": "...", "bailable": "...", ...}],
  "note": "..."
}
RULES: Avoid outdated laws (IPC/CrPC/IEA)...
```

**Step 10 — LLM API Call**
```python
client.chat.completions.create(
    model="deepseek-ai/deepseek-v3.1",
    messages=[
        {"role": "system", "content": system_prompt},
        {"role": "user",   "content": user_prompt}
    ],
    temperature=0.0,   # deterministic
    top_p=0.7,
    max_tokens=8192
)
```

**Step 11 — Response Parsing**
LLM returns raw text with JSON. The brace-counting parser extracts it:
```python
start = text.find('{')   # find first '{'
depth = 0
for i, ch in enumerate(text[start:]):
    if ch == '{': depth += 1
    if ch == '}': depth -= 1
    if depth == 0:
        json_str = text[start : start+i+1]
        break
parsed = json.loads(json_str)
```

**Step 12 — Evaluation Agent Check**
```
structural_check:
  ✓ json.loads(response) succeeds
  ✓ parsed["charges"] = [{"law": "Payment of Wages Act...", ...}]  → non-empty
  ✓ "error" not in parsed
  ✓ len(response) > 150  → True
→ quality_pass = True
```

**Step 13 — Output Rendering**
```python
# XSS-safe rendering in Streamlit
victim_safe  = html.escape(parsed.get("victim", ""))
culprit_safe = html.escape(parsed.get("culprit", ""))
for charge in parsed.get("charges", []):
    law_safe  = html.escape(charge.get("law", ""))
    desc_safe = html.escape(charge.get("description", ""))
# Render as HTML table
```

**Step 14 — Final Output Displayed**
```json
{
  "victim":  "Employee (complainant)",
  "culprit": "Employer",
  "charges": [
    {
      "law":         "Payment of Wages Act, 1936 – Section 5",
      "description": "Failure to pay wages within prescribed time",
      "bailable":    "Yes",
      "cognizable":  "Yes",
      "max_imprisonment": "6 months",
      "penalty":     "Fine up to Rs. 7,500"
    },
    {
      "law":         "Industrial Disputes Act, 1947 – Section 33C",
      "description": "Recovery of money due from employer to workman",
      "applicability": "Individual"
    }
  ],
  "note": "File a complaint with the Labour Commissioner under Payment of Wages Act.
           Also file an Industrial Dispute under Section 2A of the ID Act for
           illegal termination threat. BNSS procedure for FIR if criminal coercion."
}
```

**Step 15 — Feedback Collection**
User clicks 👍 → saved to `feedback_logs/feedback.jsonl`:
```json
{"timestamp": "2026-05-27T09:42:11Z", "query": "My employer has not paid...", "response": "{...}", "rating": "positive"}
```

---

### 18.2 Complete List of 41 Indian Acts in the Knowledge Base

| # | Act Name | Domain |
|---|----------|--------|
| 1 | Bharatiya Nyaya Sanhita (BNS), 2023 | Criminal |
| 2 | Bharatiya Nagarik Suraksha Sanhita (BNSS), 2023 | Criminal Procedure |
| 3 | Bharatiya Sakshya Adhiniyam (BSA), 2023 | Evidence |
| 4 | Constitution of India | Constitutional |
| 5 | Information Technology Act, 2000 | Cyber |
| 6 | Protection of Children from Sexual Offences (POCSO) Act, 2012 | Child Protection |
| 7 | Sexual Harassment of Women at Workplace (POSH) Act, 2013 | Workplace |
| 8 | Prevention of Money Laundering Act (PMLA), 2002 | Financial Crime |
| 9 | Narcotic Drugs and Psychotropic Substances (NDPS) Act, 1985 | Drug Crime |
| 10 | SC/ST (Prevention of Atrocities) Act, 1989 | Social Justice |
| 11 | Consumer Protection Act, 2019 | Consumer Rights |
| 12 | Right to Information Act, 2005 | Governance |
| 13 | Companies Act, 2013 | Corporate |
| 14 | Insolvency and Bankruptcy Code, 2016 | Corporate Insolvency |
| 15 | Competition Act, 2002 | Anti-Trust |
| 16 | SEBI Act, 1992 | Securities |
| 17 | Arbitration and Conciliation Act, 1996 | Dispute Resolution |
| 18 | Code of Civil Procedure (CPC), 1908 | Civil Procedure |
| 19 | Specific Relief Act, 1963 | Civil Remedies |
| 20 | Transfer of Property Act, 1882 | Property |
| 21 | Real Estate (Regulation and Development) RERA Act, 2016 | Real Estate |
| 22 | Registration Act, 1908 | Property Registration |
| 23 | Hindu Marriage Act, 1955 | Family |
| 24 | Hindu Succession Act, 1956 | Inheritance |
| 25 | Domestic Violence Act (PWDVA), 2005 | Family Protection |
| 26 | Family Courts Act, 1984 | Family Jurisdiction |
| 27 | Payment of Wages Act, 1936 | Labour |
| 28 | Industrial Disputes Act, 1947 | Labour |
| 29 | Minimum Wages Act, 1948 | Labour |
| 30 | Employees Provident Fund Act, 1952 | Labour Benefits |
| 31 | Patents Act, 1970 | Intellectual Property |
| 32 | Trade Marks Act, 1999 | Intellectual Property |
| 33 | Copyright Act, 1957 | Intellectual Property |
| 34 | Geographical Indications of Goods Act, 1999 | IP — GI |
| 35 | Wild Life (Protection) Act, 1972 | Environment |
| 36 | Prevention of Corruption Act (PCA), 1988 | Anti-Corruption |
| 37 | Motor Vehicles Act, 1988 | Transport |
| 38 | Income Tax Act, 1961 | Taxation |
| 39 | Goods and Services Tax (GST) Act, 2017 | Taxation |
| 40 | Banking Regulation Act, 1949 | Banking |
| 41 | Foreign Exchange Management Act (FEMA), 1999 | Foreign Exchange |

---

### 18.3 Exact Prompt Templates (Verbatim)

#### System Prompt (from `RAGConfig.SYSTEM_PROMPT`)
```
You are an advanced, conservative AI legal reviewer and legal assistant specializing
in all domains of Indian law, including but not limited to:
- Criminal laws (e.g., BNS, BNSS, BSA or equivalents)
- Constitutional law (e.g., Fundamental Rights like Articles 14-32)
- Civil laws (e.g., contracts, property, family courts, tribunals, arbitration)
- Corporate/commercial laws (e.g., companies, insolvency, securities regulations)
- Special acts (e.g., SC/ST prevention of atrocities, POCSO, POSH, NDPS)
- Intellectual property laws (e.g., copyrights, patents, trademarks)
- Taxation laws (e.g., income tax, GST)
- Information technology laws (e.g., IT Act or similar)
- Labor laws (e.g., industrial disputes, wages, provident funds)
- And any other relevant Indian acts or statutes strictly based on the complaint and contexts.
```

#### User Prompt Template (from `_generate_user_prompt()`)
```
TASK:
Analyze the given complaint and provided contexts.
Use ONLY the contexts and valid legal sources — never hallucinate or assume
laws/sections not supported by contexts.
Select ONLY relevant laws/sections based on the complaint's domain (e.g., criminal,
civil, consumer, cyber, family, labor, constitutional violations like fundamental
rights, or hybrid). Omit any laws/sections that are completely irrelevant.
Do NOT invent Act names or Section numbers that are NOT present in the contexts
or in the local statute index.
If the context is insufficient or irrelevant for any aspect, explicitly state in the
note: "Insufficient context for [specific aspect]."

INPUT COMPLAINT:
{query}

CONTEXTS (for reference only, do not invent beyond these):
{chr(10).join(contexts)}

OUTPUT FORMAT:
Respond ONLY in valid JSON.
Include fields ONLY if applicable. Omit irrelevant fields (e.g., bailable/cognizable
for non-criminal laws).

{
    "victim": "Identified victim, if any",
    "culprit": "Identified culprit, if any",
    "charges": [
        {
            "law": "Act + Section/Article (e.g., BNS Sec. 115 or Constitution Article 21)",
            "description": "Brief description of the offence/violation",
            "bailable": "Yes/No (omit if not criminal)",
            "cognizable": "Yes/No (omit if not criminal)",
            "max_imprisonment": "e.g., Up to 3 years (omit if not applicable)",
            "penalty": "Fine (omit if not applicable)",
            "applicability": "Individual / Group / Company (omit if obvious)"
        }
    ],
    "note": "Clarifications, limitations, or insufficiency message"
}

RULES:
- Avoid outdated laws (e.g., IPC/CrPC/IEA). Use ONLY current equivalents (BNS/BNSS/BSA).
- If a law/section is unclear or not supported in context, omit it entirely.
- Handle hybrid domains by listing all applicable laws without duplication.
- Do not add unnecessary text outside JSON.
- Prefer brevity, clarity, and correctness.
```

#### Evaluation Agent Prompt (Semantic Check)
```
You are a senior Indian legal reviewer. Evaluate whether the JSON legal analysis
below adequately addresses the complaint.

COMPLAINT: {original_query[:400]}

RESPONSE: {response[:700]}

Answer with EXACTLY one of:
PASS — response correctly identifies applicable Indian laws and sections
FAIL: <one-sentence reason> — response is incomplete or incorrect

Your answer:
```

#### Query Engineering Prompt (LLM Reformulation on Retry)
```
You are a legal query engineer specialising in Indian law retrieval.
Reformulate the query below so it retrieves more relevant documents from a FAISS
index of Indian legal statutes.

Original query: {original_query}
Previous response (inadequate):
{prev_response[:300]}
Evaluator critique: {feedback}

Output ONLY the reformulated query text, nothing else.
```

---

### 18.4 Internal Class Hierarchy

```
config.py
└── RAGConfig                    (all system constants as class attributes)
    └── get_config()             (returns dict of all settings)

logger_config.py
├── JSONFormatter(Formatter)     (structured JSON log lines)
├── ContextualTimer              (context manager: logs start/end + duration)
├── MetricsTracker               (record_retrieval, record_llm_call, record_pipeline)
└── AuditLogger                  (log full query-response pairs to jsonl)

vector_db_research.py
├── LegalMetadataExtractor       (static methods: regex extraction)
│   ├── extract_section_number() (regex: Section/Article \d+[A-Za-z]*)
│   ├── extract_act_name()       (from filename stem)
│   └── detect_subsection_level() (0/1/2 based on text prefix)
└── PDFProcessorResearch
    ├── __init__()               (loads config, text splitter, spaCy)
    ├── process_pdfs()           (parallel processing with ThreadPoolExecutor)
    ├── process_pdf()            (PyMuPDF extract → clean → chunk → metadata)
    ├── process_page_from_text() (nlp sentence split → rejoin into chunks)
    ├── clean_text()             (remove page numbers, headers, fix ligatures)
    └── create_faiss_index()     (encode → normalize → FAISS.add → pickle.dump)

rag_research.py
└── FAISSRetrieverResearch
    ├── __init__()               (config, metrics tracker, cache setup)
    ├── _load_models()           (SentenceTransformer + CrossEncoder, offline fallback)
    ├── _load_index()            (unpickle faiss_index.pkl)
    ├── _build_bm25_index()      (BM25Okapi over all texts)
    ├── _min_max_normalize()     (static: (x-min)/(max-min+ε))
    ├── retrieve()               (dense-only: encode → FAISS → CrossEncoder)
    ├── hybrid_retrieve()        (BM25+dense fusion → CrossEncoder)
    ├── retrieve_with_diversity() (hybrid → deduplicate by act)
    └── _check_cache() / _save_cache() (SHA-256 keyed pickle files)

llm_research.py
├── _rule_based_query_expand()   (module-level: regex abbrev substitution)
├── State(TypedDict)             (8-field pipeline state)
├── LLMConfigError(Exception)
├── ResponseValidationError(Exception)
└── LLMInterfaceResearch
    ├── __init__()               (OpenAI client, retriever, audit logger, graph)
    ├── _generate_system_prompt() (returns RAGConfig.SYSTEM_PROMPT)
    ├── _generate_user_prompt()  (complaint + contexts → formatted prompt)
    ├── _call_llm_with_retry()   (exponential backoff, max 3 attempts)
    ├── _validate_json_response() (brace-counting parser → json.loads)
    ├── _llm_query_engineer()    (LLM reformulation prompt, fallback to rule-based)
    ├── query_engineer_node()    (State → State: expand/refine query)
    ├── retrieve_node()          (State → State: hybrid_retrieve, format contexts)
    ├── generate_node()          (State → State: prompt → LLM → parse JSON)
    ├── evaluate_node()          (State → State: structural + LLM check)
    ├── _route_after_evaluate()  (static: "query_engineer" or END)
    ├── _initialize_pipeline()   (builds StateGraph with 4 nodes)
    └── process_query()          (graph.invoke → returns final State)

evaluation_metrics.py
├── precision_at_k()
├── recall_at_k()
├── f1_at_k()
├── mean_reciprocal_rank()
├── hit_rate()
├── json_validity()
├── parse_response()
├── keyword_coverage()
├── hallucination_score()
├── evaluate_retrieval()         (all act + section metrics combined)
└── aggregate_metrics()          (mean over all queries)
```

---

### 18.5 Data Transformations — What Changes at Each Stage

```
Raw Input:
  "My employer has not paid my salary for 3 months"
          │
          ▼ query_engineer_node
  Expanded Query:
  "My employer has not paid my salary for 3 months"  (no abbrevs, unchanged)
          │
          ▼ SentenceTransformer.encode()
  Dense Vector:
  [0.023, -0.142, 0.891, ..., 0.034]  ← 768 floats, L2-normalized
          │
          ▼ faiss.IndexFlatIP.search(vec, k=20)
  FAISS Result:
  Indices: [4521, 8832, 1203, 9011, ...]  (top-20 chunk positions)
  Scores:  [0.82, 0.79, 0.77, 0.74, ...]  (inner product = cosine similarity)
          │
          ▼ BM25Okapi.get_scores(tokens)
  BM25 Scores for 20 candidates:
  [2.1, 0.8, 3.4, 1.2, ...]  (term-frequency × IDF)
          │
          ▼ min-max normalize + fuse (alpha=0.65)
  Fused Scores:
  [0.853, 0.621, 0.791, ...]  (weighted combination)
          │
          ▼ CrossEncoder.predict([(query, chunk_i), ...])
  Rerank Scores:
  [9.4, 3.1, 8.2, 2.8, ...]  (cross-attention relevance logits)
          │
          ▼ sort, top-10
  Context List:
  ["[Payment of Wages Act - Sec 5 - P4]\n Every employer shall...",
   "[Industrial Disputes Act - Sec 33C - P21]\n Where any money...",
   ...]  (10 formatted strings)
          │
          ▼ _generate_user_prompt()
  Prompt:
  "TASK: Analyze the complaint...\nINPUT COMPLAINT: ...\nCONTEXTS: ..."
  (typically 3,000–6,000 tokens)
          │
          ▼ DeepSeek V3.1 API
  Raw LLM Response:
  "```json\n{\n  \"victim\": \"Employee\",\n  \"charges\": [...]\n}\n```"
          │
          ▼ _validate_json_response() brace-counting
  Parsed Dict:
  {"victim": "Employee", "culprit": "Employer", "charges": [...], "note": "..."}
          │
          ▼ evaluate_node structural check
  Quality: PASS  (has charges, valid JSON, length > 150)
          │
          ▼ html.escape() + render
  Streamlit UI:
  Victim: Employee | Culprit: Employer
  Charges table: Payment of Wages Act Sec. 5 | ...
  Note: "File a complaint with the Labour Commissioner..."
```

---

### 18.6 Query Cache Internals

```python
# Key generation
import hashlib
cache_key = hashlib.sha256(query.encode()).hexdigest()
cache_file = cache_dir / f"{cache_key}_{k}.pkl"

# Cache read
if cache_file.exists():
    mtime = cache_file.stat().st_mtime
    if time.time() - mtime < TTL:          # TTL = 3600 seconds
        with open(cache_file, "rb") as f:
            return pickle.load(f)

# Cache write
with open(cache_file, "wb") as f:
    pickle.dump(results, f)
```

File naming convention: `{sha256_of_query}_{k}.pkl`  
Example: `4521a9b3...ef_10.pkl` → query hash + k=10

---

### 18.8 Error Handling Matrix

| Error Scenario | Where Caught | Behavior |
|----------------|-------------|----------|
| FAISS index not found | `_load_index()` | `FileNotFoundError` raised → system cannot start |
| HuggingFace download blocked by proxy | `_load_models()` | Sets `HF_HUB_OFFLINE=1` → loads from local cache |
| Empty user query | `hybrid_retrieve()` | Returns `[]` with warning log → UI shows no contexts |
| OpenAI API timeout | `_call_llm_with_retry()` | Retry up to 3× with 2× backoff → error JSON returned |
| LLM returns non-JSON | `_validate_json_response()` | Brace-count extract → trailing comma fix → error JSON |
| Evaluation Agent FAIL | `evaluate_node()` | Increments `eval_attempts` → routes to retry if < 2 |
| Max retries reached | `evaluate_node()` | Returns response as-is with `quality_pass=False` |
| BM25 not installed | `hybrid_retrieve()` | Falls back to `retrieve()` (dense-only) silently |
| spaCy model missing | `PDFProcessorResearch.__init__()` | Falls back to `text.split('\n')` sentence splitting |
| XSS in LLM output | `render_structured_response()` | `html.escape()` sanitizes all strings before render |

---

### 18.9 Performance Characteristics

| Operation | Time (CPU) | Notes |
|-----------|-----------|-------|
| Load FAISS index | ~3–5 s | 20,112 vectors unpickled from disk |
| Build BM25 index | ~2–4 s | Tokenize 20,112 texts into term-frequency table |
| Load SentenceTransformer | ~4–6 s | ~420 MB model weights |
| Load CrossEncoder | ~1–2 s | ~90 MB model weights |
| Encode single query | ~50 ms | 768-d vector from 12-layer transformer |
| FAISS search (k=20) | ~0.5 ms | Exact flat inner-product search |
| BM25 score 20 docs | ~0.1 ms | Vectorized numpy operations |
| CrossEncoder rerank (20 pairs) | ~25 ms | 6-layer cross-encoder |
| **Total retrieval latency** | **~27.6 ms** | Measured across 400 benchmark queries |
| DeepSeek V3.1 API call | 2–8 s | Depends on prompt length + server load |
| flan-t5-base generation (CPU) | 15–45 s | 250M params, CPU-only inference |

---

## 19. Repository Final Structure

```
legal_rag/
│
├── app.py                      ← Streamlit web UI
├── main_research.py            ← CLI entry point
├── run_benchmark.py            ← Benchmark runner
│
├── rag_research.py             ← FAISSRetrieverResearch + hybrid search
├── llm_research.py             ← LangGraph pipeline + ReAct + Eval Agent
├── vector_db_research.py       ← PDF processor + FAISS index builder
├── config.py                   ← All system parameters (RAGConfig)
├── logger_config.py            ← Logging, metrics, audit
│
├── benchmark_dataset.json      ← 400 ground-truth queries
├── evaluation_metrics.py       ← Precision/Recall/F1/MRR/HitRate functions
├── requirements.txt            ← All Python dependencies
│
├── legal_rag_ieee_paper.tex    ← IEEE paper LaTeX source
├── PROGRAM_FLOW.md             ← This document
│
├── faiss_index.pkl             ← 20,112-vector index (built by vector_db_research.py)
├── legal_docs/                 ← 41 Indian Act PDFs (source input)
│
├── metrics/                    ← Benchmark reports
├── logs/                       ← Rotating application logs
├── query_cache/                ← Per-query result cache (auto-cleared on TTL)
├── audit_logs/                 ← Full query-response audit trail
└── feedback_logs/              ← User 👍/👎 ratings
    └── feedback.jsonl
```
