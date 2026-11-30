import sys
from pathlib import Path

# Fix imports when run as standalone script
project_root = Path(__file__).parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import fitz   # PyMuPDF
from dataclasses import dataclass, field
from sentence_transformers import SentenceTransformer
import config
from rag.hierarchical_chunking import (
    ChunkingConfig,
    StructuralChunk,
    chunk_structured_legal,
    chunk_guidance,
)


@dataclass
class LegalChunk:
    text:          str
    embed_text:    str
    source:        str
    source_file:   str
    doc_type:      str
    chapter:       str
    section:       str
    article:       str
    article_title: str
    paragraph:     str
    points:        list[str]
    breadcrumb:    str
    summary:       str
    node_relevance: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------- #
# Node mapping is SOURCE-AWARE: a bare article number means different things in
# the GDPR than in Law 4624/2019, so each source keeps its own map. Articles not
# listed map to no node (they simply won't be retrieved for a decision node).
# --------------------------------------------------------------------------- #

GDPR_ARTICLE_NODE_MAP: dict[str, list[str]] = {
    "4":  ["E1", "E1a"],
    "5":  ["E4", "E5", "E6", "E7", "E8", "E9", "E10", "E11", "E23"],
    "6":  ["E4", "E12", "E13", "E14", "E15", "E16", "E17", "E17a", "E18", "E18a", "E18b", "E18c", "E18d", "E18e", "E21"],
    "7":  ["E13", "E14", "E15", "E16", "E17"],
    "8":  ["E2", "E2a"],
    "9":  ["E3", "E22", "E22a", "E22b"],
    "10": ["E3", "E22", "E22a", "E22b"],
    "13": ["E5", "E16"],
    "14": ["E5", "E16"],
    "17": ["E9", "E22", "E22a", "E22b"],
    "25": ["E23"],
    "28": ["E27"],
    "30": ["E24"],
    "32": ["E10", "E27"],
    "33": ["E28"],
    "34": ["E28"],
    "35": ["E25"],
    "37": ["E26"],
    "38": ["E26"],
    "39": ["E26"],
}

# Greek Law 4624/2019 — only the articles the decision tree actually references.
GREEK_LAW_ARTICLE_NODE_MAP: dict[str, list[str]] = {
    "21": ["E2", "E2a"],     # consent age for ISS / children in Greece
    "22": ["E22b"],          # special categories — national exceptions
}

# EDPB guidelines carry no article hierarchy; map each guidance file to the nodes
# whose subject matter it explains so the chunks surface through the node filter.
GUIDANCE_NODE_MAP: dict[str, list[str]] = {
    "edpb_guidelines_consent.pdf":     ["E2", "E2a", "E13", "E14", "E15", "E16", "E17"],
    "edpb_guidelines_art25.pdf":       ["E23"],
    "edpb_guidelines_data_breach.pdf": ["E28"],
}


def _classify(pdf_name: str) -> tuple[str, str, str]:
    """Return (doc_type, source_label, breadcrumb_label) for a PDF filename."""
    name = pdf_name.lower()
    if "4624" in name:
        return "greek_law", "Νόμος 4624/2019", "ν.4624/2019"
    if "edpb" in name or "guideline" in name:
        return "guidance", "EDPB Guidelines", "EDPB"
    if "gdpr" in name:
        return "gdpr", "ΓΚΠΔ (Κανονισμός 2016/679)", "ΓΚΠΔ"
    # default: treat as structured GDPR-style text
    return "gdpr", "ΓΚΠΔ (Κανονισμός 2016/679)", "ΓΚΠΔ"


def _node_relevance(doc_type: str, source_file: str, article: str) -> list[str]:
    if doc_type == "gdpr":
        return GDPR_ARTICLE_NODE_MAP.get(article, [])
    if doc_type == "greek_law":
        return GREEK_LAW_ARTICLE_NODE_MAP.get(article, [])
    if doc_type == "guidance":
        return GUIDANCE_NODE_MAP.get(source_file, [])
    return []


def load_document(pdf_path: Path) -> list[LegalChunk]:
    doc = fitz.open(str(pdf_path))
    full_text = "\n".join(p.get_text() for p in doc)
    doc_type, source, doc_label = _classify(pdf_path.name)
    cfg = ChunkingConfig()

    if doc_type == "guidance":
        structural = chunk_guidance(
            full_text, source=source, source_file=pdf_path.name, doc_label=doc_label, cfg=cfg
        )
    else:
        structural = chunk_structured_legal(
            full_text, source=source, source_file=pdf_path.name,
            doc_type=doc_type, doc_label=doc_label, cfg=cfg,
        )

    chunks: list[LegalChunk] = []
    for sc in structural:
        chunks.append(LegalChunk(
            text=sc.text,
            embed_text=sc.embed_text,
            source=sc.source,
            source_file=sc.source_file,
            doc_type=sc.doc_type,
            chapter=sc.chapter,
            section=sc.section,
            article=sc.article,
            article_title=sc.article_title,
            paragraph=sc.paragraph,
            points=sc.points,
            breadcrumb=sc.breadcrumb,
            summary=sc.summary,
            node_relevance=_node_relevance(sc.doc_type, sc.source_file, sc.article),
        ))
    return chunks


def build_index(chunks: list[LegalChunk]) -> None:
    embedder = SentenceTransformer(config.EMBEDDING_MODEL)
    try:
        import chromadb
    except Exception:
        chromadb = None

    if chromadb is None:
        print("chromadb not available — skipping index build")
        return

    from chromadb.config import Settings
    client = chromadb.PersistentClient(
        path=config.CHROMA_PERSIST_DIR,
        settings=Settings(anonymized_telemetry=False),
    )
    # Rebuild cleanly so re-ingestion never leaves stale chunks behind.
    try:
        client.delete_collection(config.CHROMA_COLLECTION)
    except Exception:
        pass
    collection = client.get_or_create_collection(
        name=config.CHROMA_COLLECTION, metadata={"hnsw:space": "cosine"}
    )

    texts, ids, metas = [], [], []
    for i, c in enumerate(chunks):
        texts.append(c.embed_text)
        ids.append(f"{c.doc_type}_art{c.article or 'NA'}_p{c.paragraph or 'NA'}_{i}")
        meta = {
            "source":         c.source,
            "source_file":    c.source_file,
            "doc_type":       c.doc_type,
            "chapter":        c.chapter,
            "section":        c.section,
            "article":        c.article,
            "article_title":  c.article_title,
            "paragraph":      c.paragraph,
            "points":         ",".join(c.points),
            "breadcrumb":     c.breadcrumb,
            "summary":        c.summary,
            "node_relevance": ",".join(c.node_relevance),
        }
        # Per-node boolean flags so retrieval can filter by decision node inside
        # the query (Chroma `where`), instead of ranking 1000+ chunks globally and
        # then discarding the non-matching ones (which starved nodes like E10).
        for n in c.node_relevance:
            meta[f"node_{n}"] = True
        metas.append(meta)
    embeddings = embedder.encode(texts, batch_size=32, show_progress_bar=True).tolist()
    collection.add(documents=texts, embeddings=embeddings, ids=ids, metadatas=metas)
    print(f"Indexed {len(chunks)} chunks.")


def run_ingestion():
    base = Path(__file__).resolve().parent.parent / "data" / "legal_documents"
    if not base.exists():
        print(f"No legal_documents directory at {base.resolve()} — nothing to index.")
        return

    pdfs = list(base.glob("*.pdf"))
    if not pdfs:
        print(f"No PDF files found in {base.resolve()} — place GDPR/legal PDFs there and re-run.")
        return

    chunks: list[LegalChunk] = []
    for p in pdfs:
        try:
            print(f"Loading PDF: {p.name}")
            doc_chunks = load_document(p)
            print(f"  -> {len(doc_chunks)} chunks")
            chunks += doc_chunks
        except Exception as e:
            print(f"Failed to load {p}: {e}")
    if chunks:
        build_index(chunks)
    else:
        print("No chunks extracted — nothing indexed.")


if __name__ == "__main__":
    run_ingestion()
