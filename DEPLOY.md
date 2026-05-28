Deployment Guide

This document describes simple deployment options for the Streamlit GDPR Compliance Checker.

Local (developer)

- Follow README steps. Use a virtual environment (venv) and install `requirements.txt`.
- For RAG features, ensure `CHROMA_PERSIST_DIR` is writable and `OPENAI_API_KEY` is set.

Docker (simple)

Create a Dockerfile in the repository root similar to:

```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY . .
RUN pip install --upgrade pip && pip install -r requirements.txt
ENV PYTHONUNBUFFERED=1
EXPOSE 8501
CMD ["streamlit","run","app.py","--server.port","8501","--server.address","0.0.0.0"]
```

Build & run:

```powershell
docker build -t gdpr-checker .
docker run -p 8501:8501 -v ${PWD}/chroma_db:/app/chroma_db -e OPENAI_API_KEY=sk-... gdpr-checker
```

Notes

- The image bundles the source PDFs; build the index once (`python rag/ingestion.py`)
  or mount a prebuilt `chroma_db/` as shown above.
- If using GPUs for embedding models, adapt the base image and install CUDA drivers.

Managed hosting

- Streamlit Cloud supports apps from GitHub repos; ensure `requirements.txt` is at repo root or adjust cloud settings.
- For RAG, enable persistent storage for the Chroma DB (or use remote vector DB) and set OpenAI key in secrets.

Security

- Never commit `OPENAI_API_KEY` or secrets to the repository. Use environment variables or secret manager.

Support

Tell me where you want to deploy (local Docker, Streamlit Cloud, or other) and I can produce a ready-to-use Dockerfile and minimal CI config.
