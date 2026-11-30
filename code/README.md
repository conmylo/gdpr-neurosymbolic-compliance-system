# GDPR Compliance System

A neuro-symbolic GDPR compliance checker: a **symbolic decision tree** (nodes
E1–E28, GDPR + Greek Law 4624/2019) drives the assessment, and a **RAG pipeline**
grounds the legal explanations in the actual legislation and EDPB guidance.

The UI is a self-contained Streamlit app. Retrieval uses ChromaDB +
`multilingual-e5-large` embeddings; explanations are generated with OpenAI.

## Features

- **Decision-tree engine** over `decision_tree.yaml` (E1–E28) producing
  `ALLOWED` / `NOT_ALLOWED` / `ALLOWED_WITH_SAFEGUARDS`.
- **Unified compliance narrative** — a single flowing summary ("you comply
  with X, but not with Y; to comply, do Z") instead of raw lists.
- **Advanced legal chunking** (`rag/hierarchical_chunking.py`): hierarchical
  (ΚΕΦΑΛΑΙΟ → Άρθρο → παράγραφος → στοιχείο), clause-boundary, and
  enriched-with-summary chunking, tuned for Greek legal texts.
- **Node-aware, bilingual-robust retrieval** that balances primary legislation
  and EDPB guidance.
- **Verification & RAGAS evaluation suite** (`scripts/evaluate.py`): 29 edge
  scenarios + decision-tree coverage + retrieval/generation metrics.

## Quick start

```powershell
# 1. Install dependencies (use a virtual environment)
pip install -r requirements.txt

# 2. Configure secrets
Copy-Item .env.example .env      # then edit .env and set OPENAI_API_KEY

# 3. Build the RAG index from the PDFs in data/legal_documents/
python rag/ingestion.py

# 4. Launch the app
streamlit run app.py
```

The app runs without RAG if `OPENAI_API_KEY` is unset or the index is missing —
you still get the full decision-tree assessment, just without LLM explanations.

> **Note:** building the index downloads `multilingual-e5-large` (~2 GB) and
> embeds ~1000 chunks; on CPU this takes several minutes.

## Evaluation

```powershell
python scripts/evaluate.py                     # edge scenarios + coverage + retrieval RAGAS (no LLM cost)
python scripts/evaluate.py --with-generation   # also faithfulness, answer-relevance, text-citation (OpenAI)
python scripts/evaluate.py --edge-only         # only the decision-tree checks
python scripts/evaluate.py --json report.json  # also write a JSON report
```

See [FEATURES.md](../docs/FEATURES.md) for the full description of the chunking
techniques and evaluation metrics.

## Project structure

```
gdpr-compliance-system/
├── app.py                 # Streamlit UI + compliance narrative
├── engine.py              # Decision-tree traversal engine
├── decision_tree.yaml     # Nodes E1–E28
├── models.py              # Dataclasses (ProcessingActivity, ComplianceResult, ...)
├── config.py              # Env-driven configuration
├── evaluation.py          # Edge scenarios + RAGAS metrics + coverage
├── verify.py              # YAML / dry-run sanity checks
├── rag/
│   ├── hierarchical_chunking.py  # hierarchical + clause-boundary + enriched chunking
│   ├── chunking.py               # legacy character-level chunkers (reference only)
│   ├── ingestion.py              # PDF → chunks → Chroma index
│   ├── pipeline.py               # retrieval + generation
│   └── prompts.py                # legal prompts (Greek)
├── scripts/
│   ├── evaluate.py        # verification & evaluation suite
│   ├── inspect_greek_pdf.py
│   └── rag_test.py
├── data/legal_documents/  # source PDFs (GDPR, Law 4624/2019, EDPB guidelines)
├── requirements.txt
├── .env.example
└── chroma_db/             # generated index (gitignored)
```

## Configuration

All settings come from `.env` (see `.env.example`): `OPENAI_API_KEY`,
`OPENAI_MODEL`, `EMBEDDING_MODEL`, `CHROMA_PERSIST_DIR`, `CHROMA_COLLECTION`,
`RETRIEVAL_K`.

## License / data

The PDFs in `data/legal_documents/` are public legal/official texts (GDPR, Greek
Law 4624/2019, EDPB guidelines), included for reproducibility of the index.
