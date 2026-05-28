# Legal RAG System — Deployment Guide

How to copy this project to another computer and run it from scratch.

---

## 1. What to Put in the ZIP

From the `legal_rag/` folder, include **everything listed below**. Do NOT skip any of these:

```
legal_rag/
├── app.py                          ← Streamlit web UI (main entry point)
├── config.py
├── llm_research.py
├── rag_research.py
├── vector_db_research.py
├── main_research.py
├── logger_config.py
├── test_pipeline.py
├── evaluation_metrics.py
├── run_benchmark.py
├── download_model.py
├── check_hw.py
├── requirements.txt
├── faiss_index.pkl                 ← 73.6 MB  — the vector index (REQUIRED)
├── benchmark_dataset.json          ← evaluation queries
├── legal_docs/                     ← all 40+ source PDF acts (REQUIRED)
├── query_cache/                    ← can be empty, will be re-populated
├── logs/                           ← can be empty
├── metrics/                        ← can be empty
└── audit_logs/                     ← can be empty
```

> **Total size: ~200–300 MB** (FAISS index + legal PDFs + source code)

---

## 2. Requirements on the Target Computer

| Requirement | Minimum |
|---|---|
| OS | Windows 10/11, Ubuntu 20.04+, or macOS 12+ |
| Python | **3.10 – 3.13** (tested on 3.13.7) |
| RAM | **16 GB** minimum, **32 GB** recommended (models run on CPU) |
| Disk space | **5 GB** free (for project + HF model cache) |
| GPU | Not required — runs fully on CPU |
| Internet | Not required at runtime (all models bundled) |

---

## 3. Step-by-Step Installation

### Step 1 — Install Python 3.10–3.13

Download from https://www.python.org/downloads/  
During install on Windows: **check "Add Python to PATH"**.

Verify:
```bash
python --version
# Should print: Python 3.13.x  (or 3.10 / 3.11 / 3.12)
```

### Step 2 — Unzip the project

Extract the ZIP to any folder, e.g.:
- Windows: `C:\legal_rag\`
- Linux/Mac: `~/legal_rag/`

Open a terminal and go into that folder:
```bash
cd C:\legal_rag          # Windows
# or
cd ~/legal_rag           # Linux/Mac
```

### Step 3 — Create a virtual environment

```bash
python -m venv .venv
```

Activate it:
```bash
# Windows (PowerShell)
.venv\Scripts\Activate.ps1

# Windows (Command Prompt)
.venv\Scripts\activate.bat

# Linux / Mac
source .venv/bin/activate
```

You should see `(.venv)` in your prompt.

### Step 4 — Install all dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

This installs (exact tested versions):

| Package | Version |
|---|---|
| streamlit | 1.53.1 |
| transformers | 4.57.3 |
| sentence-transformers | 5.1.2 |
| langchain | 1.2.8 |
| langchain-community | 0.4.1 |
| langchain-text-splitters | 1.0.0 |
| langgraph | latest |
| faiss-cpu | latest |
| rank-bm25 | latest |
| openai | 2.24.0 |
| PyMuPDF | 1.27.1 |
| pypdf | 6.4.0 |
| spacy | 3.8.14 |
| torch (CPU) | 2.9.1 |
| pyyaml, python-dotenv, numpy, tqdm | latest |

> **If pip install fails on a package**, try adding `--only-binary :all:` for that package.  
> For `faiss-cpu` on Linux you may need: `pip install faiss-cpu --no-binary faiss-cpu`

### Step 5 — Download the spaCy language model

```bash
python -m spacy download en_core_web_sm
```

### Step 6 — Copy the Hugging Face model cache (recommended)

The system uses these models from HuggingFace cache:

| Model | Size | Purpose |
|---|---|---|
| `google/flan-t5-base` | 948 MB | Local LLM fallback |
| `sentence-transformers/all-mpnet-base-v2` | 418 MB | Embeddings |
| `cross-encoder/ms-marco-MiniLM-L-6-v2` | 88 MB | Re-ranking |

**Option A — Copy from source computer (no internet needed on target):**

Copy the entire HuggingFace cache folder to the same location on the target:
```
# Source location (Windows):
C:\Users\<YourName>\.cache\huggingface\hub\

# Target location (Windows):
C:\Users\<NewName>\.cache\huggingface\hub\
```
```
# Linux/Mac:
~/.cache/huggingface/hub/
```

Include these subfolders:
- `models--google--flan-t5-base`
- `models--sentence-transformers--all-mpnet-base-v2`
- `models--cross-encoder--ms-marco-MiniLM-L-6-v2`

**Option B — Re-download on target (requires internet):**

```bash
python -c "
from sentence_transformers import SentenceTransformer, CrossEncoder
SentenceTransformer('sentence-transformers/all-mpnet-base-v2')
CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
AutoTokenizer.from_pretrained('google/flan-t5-base')
AutoModelForSeq2SeqLM.from_pretrained('google/flan-t5-base')
print('All models downloaded.')
"
```

---

## 4. How to Run the System

### Option A — Streamlit Web UI (recommended)

```bash
# Windows PowerShell
$env:HF_HUB_OFFLINE="1"
$env:TRANSFORMERS_OFFLINE="1"
$env:PYTHONIOENCODING="utf-8"
python -m streamlit run app.py

# Linux/Mac
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONIOENCODING=utf-8 python -m streamlit run app.py
```

Open your browser at: **http://localhost:8501**

### Option B — Command-line research pipeline

```bash
# Windows PowerShell
$env:HF_HUB_OFFLINE="1"; $env:TRANSFORMERS_OFFLINE="1"; $env:PYTHONIOENCODING="utf-8"
python main_research.py

# Linux/Mac
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python main_research.py
```

### Option C — Run system health checks

```bash
python test_pipeline.py
# Should print: ALL TESTS PASSED
```

---

## 5. Optional — Use a Real LLM (DeepSeek / OpenAI API)

Without an API key the system automatically falls back to the local `flan-t5-base` model (lower quality).

To enable a cloud LLM, create a `.env` file in the project folder:

```env
# For DeepSeek (recommended)
OPENAI_API_KEY=your_deepseek_api_key_here
DEEPSEEK_BASE_URL=https://api.deepseek.com/v1

# Or for OpenAI
OPENAI_API_KEY=your_openai_api_key_here
```

---

## 6. Quick Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError` for any package | Run `pip install -r requirements.txt` again inside `.venv` |
| `python` not found on Windows | Use `python3` or reinstall Python with "Add to PATH" checked |
| `spacy model not found` | Run `python -m spacy download en_core_web_sm` |
| `FileNotFoundError: faiss_index.pkl` | Make sure you copied `faiss_index.pkl` into the project folder |
| `models--google--flan-t5-base not found` | Copy HF cache or re-download (see Step 6 Option B) |
| Streamlit opens but gives LLM errors | No API key is set — this is normal; local flan-t5 is used |
| `PermissionError` on log file | Close any other running instances of the app |
| Very slow generation | Expected on CPU-only; `flan-t5-base` takes 10–90s per query |
| PowerShell script error on Activate.ps1 | Run: `Set-ExecutionPolicy RemoteSigned -Scope CurrentUser` |

---

## 7. Minimal ZIP Checklist

Before zipping, confirm these critical files are included:

- [ ] `faiss_index.pkl` (73.6 MB) — without this, no retrieval works
- [ ] `legal_docs/` folder with all PDFs — needed to re-build index if required
- [ ] `requirements.txt`
- [ ] All `.py` files

The HuggingFace cache (`flan-t5-base`, `all-mpnet-base-v2`, `ms-marco-MiniLM-L-6-v2`) should either be copied separately or re-downloaded on the target.

---

## 8. Estimated ZIP Size

| What | Size |
|---|---|
| FAISS index | ~74 MB |
| Legal PDF documents | ~100 MB |
| Python source files | <1 MB |
| **Total project ZIP** | **~175 MB** |
| HF model cache (separate copy) | ~1.45 GB |
| **Grand total with cache** | **~1.6 GB** |
