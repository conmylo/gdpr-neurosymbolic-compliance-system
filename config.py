import os
from dotenv import load_dotenv

load_dotenv()

OPENAI_API_KEY       = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL         = os.getenv("OPENAI_MODEL", "gpt-4o")
OPENAI_TEMPERATURE   = float(os.getenv("OPENAI_TEMPERATURE", "0.0"))
BASE_DIR             = os.path.dirname(__file__)
CHROMA_PERSIST_DIR   = os.getenv("CHROMA_PERSIST_DIR", os.path.join(BASE_DIR, "chroma_db"))
CHROMA_COLLECTION    = os.getenv("CHROMA_COLLECTION", "gdpr_legal_docs")
EMBEDDING_MODEL      = os.getenv("EMBEDDING_MODEL", "intfloat/multilingual-e5-large")
RETRIEVAL_K          = int(os.getenv("RETRIEVAL_K", "5"))
DECISION_TREE_PATH   = os.getenv("DECISION_TREE_PATH", os.path.join(BASE_DIR, "decision_tree.yaml"))
