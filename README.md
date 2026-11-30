# Neuro-Symbolic GDPR Compliance System

**MSc Thesis** — MSc in Law and Informatics, University of Macedonia, May 2026

**Author:** Konstantinos Mylonas
**Supervisors:** Prof. Evgenia Alexandropoulou, Prof. Konstantinos Psannis

## About

A neuro-symbolic system that assesses whether a data processing activity complies with the GDPR and Greek Law 4624/2019, and explains why. A symbolic decision tree of 28 legal checkpoints drives the assessment (allowed / not allowed / allowed with safeguards), while a Retrieval-Augmented Generation (RAG) pipeline grounds each explanation in the actual legislation and EDPB guidance.

## Repository structure

```
├── code/                           # Source code (Streamlit app, decision-tree engine, RAG pipeline) — see code/README.md
├── docs/                           # Feature and deployment documentation
├── report/                         # LaTeX source of the thesis
└── ThesisMylonasKonstantinos.pdf   # Final thesis (in Greek, with English abstract)
```

## Getting started

```bash
cd code
pip install -r requirements.txt
cp .env.example .env        # then set OPENAI_API_KEY
python rag/ingestion.py
streamlit run app.py
```

Full setup, evaluation and configuration details are in [`code/README.md`](code/README.md). Chunking techniques and evaluation metrics are described in [`docs/FEATURES.md`](docs/FEATURES.md).
