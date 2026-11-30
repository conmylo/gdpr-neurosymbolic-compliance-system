# GDPR Compliance System - Advanced Features Documentation

## Overview

This GDPR Compliance Checker has been enhanced with three major improvements:

### 1. Unified Compliance Reporting 📊

The system now generates a **comprehensive, single-page compliance summary** that presents:

- **Compliant Areas**: What the system satisfies (e.g., "Data Minimization," "Accountability")
- **Non-Compliant Areas**: What violates GDPR (e.g., "Missing DPA," "No Consent")
- **Critical Gaps**: High-risk missing controls
- **Recommended Actions**: Concrete steps to improve compliance

**Example Output:**
```
Τομείς συμμόρφωσης: Λογοδοσία, Διαφάνεια, Ακεραιότητα δεδομένων
Τομείς μη-συμμόρφωσης: Νόμιμη βάση, Συναίνεση
Κρίσιμα κενά: Έλλειψη DPIA για υψηλής ειδίκευσης επεξεργασία
Προτεινόμενες ενέργειες: Εκτελέστε DPIA, Τεκμηριώστε νόμιμη βάση
```

This replaces the previous minimal 2-3 sentence results with a full structured assessment.

### 2. Enhanced RAG Explanations 📖

Legal explanations from the RAG system are now:

- **Longer**: 4-5 sentences instead of 2 (configurable in `rag/prompts.py`)
- **More Detailed**: Include specific examples and legal reasoning
- **Better Structured**: Break down complex requirements with sub-points
- **More Analytical**: Explain implications and context

**Previous:** "Source says Article 6 requires lawful basis. Must have one."

**New:** "Article 6(1) establishes that processing is lawful only when based on one of six grounds: (a) consent, (b) contract necessity, (c) legal obligation, (d) vital interests, (e) public task, or (f) legitimate interests. For each processing activity, identify which ground applies and document it clearly..."

### 3. Advanced Chunking & Evaluation 🔬

#### A. Hierarchical & Clause-Boundary Chunking (`rag/hierarchical_chunking.py`)

The ingestion pipeline applies three chunking techniques tuned for the structure
of Greek-language legal texts (GDPR/ΓΚΠΔ and Law 4624/2019):

1. **Hierarchical Chunking (Ιεραρχική Κατάτμηση)** — the raw PDF text is parsed
   into its legal hierarchy (`ΚΕΦΑΛΑΙΟ → Τμήμα → Άρθρο → παράγραφος → στοιχείο`).
   Every leaf chunk carries the full breadcrumb of where it sits in the document
   tree, e.g. `ΓΚΠΔ > ΚΕΦΑΛΑΙΟ II — Αρχές > Άρθρο 6 — Νομιμότητα της επεξεργασίας > παρ. 1`.

2. **Clause-Boundary Chunking (Κατάτμηση βάσει Συνόρων Ρητρών)** — within a
   paragraph, text is split only at legal clause boundaries: the paragraph
   chapeau (lead-in), the lettered sub-points (`α) β) γ) ... στ) ...`), and only
   as a last resort sentence ends. A sub-point is never cut in half. When a
   paragraph's clauses overflow the target size, the chapeau is repeated on the
   continuation chunk so each chunk stays self-contained.

3. **Enriched Chunking with Summary (Εμπλουτισμένη Κατάτμηση με Περίληψη)** — each
   chunk's embedded text is prefixed with its source, breadcrumb and a heuristic
   article summary (derived deterministically from the title + first sentence, no
   LLM call), so the vector encodes structural context, not just a bare clause.

Unstructured guidance PDFs (EDPB, English) have no article hierarchy, so they are
routed through `chunk_guidance()`, which packs clauses by sentence and strips
table-of-contents dot-leaders.

**Configuration:**
```python
from rag.hierarchical_chunking import ChunkingConfig, chunk_structured_legal

cfg = ChunkingConfig(
    target_size=1100,  # preferred chunk length (chars)
    max_size=1600,     # ceiling before an oversized clause is sentence-split
    min_size=60,       # drop fragments shorter than this
)
chunks = chunk_structured_legal(
    raw_text, source="ΓΚΠΔ (Κανονισμός 2016/679)",
    source_file="gdpr_official.pdf", doc_type="gdpr", doc_label="ΓΚΠΔ", cfg=cfg,
)
```

> The legacy character-level strategies (`RecursiveCharacterChunker`,
> `SemanticChunker`, `AdaptiveChunker`) remain available in `rag/chunking.py` for
> reference/comparison, but ingestion no longer uses them.

#### B. Verification & RAGAS Evaluation (`evaluation.py`, `scripts/evaluate.py`)

Two independent tracks. The RAG track drives the **real** retrieval pipeline (it
no longer scores a hardcoded sample).

**Track 1 — Symbolic verification (edge scenarios).** 29 hand-built answer paths
through the decision tree, each asserting the terminal result **and** the cited
articles. Covers all three outcomes (ALLOWED / NOT_ALLOWED / ALLOWED_WITH_SAFEGUARDS)
across scope, principles, consent, special categories and obligations. No index
or API key needed. Reported alongside **Decision-tree coverage** (node / edge /
leaf coverage) which quantifies how much of the tree the scenarios exercise and
lists the uncovered branches.

**Track 2 — RAG evaluation (RAGAS-style)** against a gold set of node queries:
- **Retrieval Coverage** (hit rate): does every RAG node return ≥1 source?
- **Context Relevance**: mean (1 − cosine distance) of retrieved chunks.
- **Citation / Article Accuracy**: do retrieved chunks cite the legally-correct
  articles for that node? (precision + hit@k) — the key legal-RAG metric.
- **Context Recall**: fraction of gold keywords present in the retrieved context.
- **Faithfulness** *(needs LLM)*: are the answer's claims grounded in context?
- **Answer Relevance** *(needs LLM)*: cross-lingual cosine of query vs answer.
- **Text Citation Accuracy** *(needs LLM)*: do the articles the GENERATED answer
  actually cites match the legally-correct ones for that node? (precision + hit) —
  distinct from retrieval citation accuracy (catches "retrieved right, cited wrong").

Retrieval metrics need only the embedder + Chroma index (no LLM cost). The two
generation metrics run only with `--with-generation` (uses `OPENAI_API_KEY`).

**Run Evaluation:**
```powershell
python scripts/evaluate.py                     # edge scenarios + retrieval RAGAS (free)
python scripts/evaluate.py --with-generation   # also faithfulness + answer-relevance (OpenAI)
python scripts/evaluate.py --edge-only         # only the decision-tree checks
python scripts/evaluate.py --json report.json  # also write a JSON report
```

Representative output:
```
Edge Scenarios : 29/29 passed (100%)
Decision-tree coverage : nodes 100% · edges 82% · leaves 64%

node   n  ctxRel  citPrec  citHit  recall  overall
E10    5    0.81     1.00       1    1.00     0.94
E2     5    0.83     1.00       1    1.00     0.94
...
Retrieval Coverage : 100%   Citation Hit@k : 1.00
Context Recall     : 0.95   Overall RAG    : 0.93
```

## New Models & Dataclasses

### `ComplianceSummary` (in `models.py`)

```python
@dataclass
class ComplianceSummary:
    overall_result: Literal["ALLOWED", "NOT_ALLOWED", "ALLOWED_WITH_SAFEGUARDS"]
    compliant_areas: list[str]         # What's satisfied
    non_compliant_areas: list[str]     # What's violated
    critical_gaps: list[str]           # High-risk missing controls
    recommended_actions: list[str]     # Steps to improve
    primary_articles: list[str]        # Key GDPR articles
    confidence_level: float            # 0-1 assessment confidence
    generated_explanation: str         # Executive summary text
```

## Configuration Changes

### RAG Prompts (`rag/prompts.py`)

Enhanced system prompt:
- Increased from 2 to 4-5 sentence requirement
- Added explicit request for examples
- Emphasis on detailed reasoning
- Same strict grounding in sources

### Ingestion (`rag/ingestion.py`)

Now uses the hierarchical / clause-boundary chunker (`rag/hierarchical_chunking.py`):
- Parses the document tree and keeps clauses (sub-points) atomic
- Each chunk carries a hierarchical breadcrumb + heuristic summary in its metadata
- **Source-aware node mapping**: a bare article number means different things in
  the GDPR vs. Law 4624/2019, so each source has its own `*_ARTICLE_NODE_MAP`
  (e.g. `Άρθρο 8` is child consent in the GDPR but DPO duties in 4624/2019)
- EDPB guidance PDFs are mapped to nodes by subject via `GUIDANCE_NODE_MAP`
- `build_index()` drops and recreates the collection so re-ingestion is clean

## Usage Examples

### Generate Unified Report

```python
from engine import DecisionTreeEngine
from app import _generate_compliance_summary

engine = DecisionTreeEngine(config.DECISION_TREE_PATH)
result = engine.evaluate_deterministic(activity_data)
summary = _generate_compliance_summary(result)

print(summary.generated_explanation)
print("Compliant:", summary.compliant_areas)
print("Critical Gaps:", summary.critical_gaps)
```

### Evaluate RAG Quality

```python
from evaluation import RAGEvaluator
from rag.pipeline import RAGPipeline

evaluator = RAGEvaluator()
pipeline = RAGPipeline()

gold = evaluator.rag_gold[0]                       # e.g. node E2
metrics = evaluator.evaluate_retrieval(pipeline, gold)
metrics = evaluator.evaluate_generation(pipeline, gold, metrics)  # optional, uses OpenAI
metrics.overall = evaluator.overall_score(metrics)
print(f"{gold.node}: citation_hit={metrics.citation_hit} overall={metrics.overall}")
```

### Test Edge Cases

```python
from evaluation import RAGEvaluator
from engine import DecisionTreeEngine

evaluator = RAGEvaluator()
results = evaluator.run_edge_case_tests(engine)

for scenario, result in results.items():
    status = "✅" if result['passed'] else "❌"
    print(f"{status} {scenario}: {result['got']}")
```

## Performance Considerations

### Chunking Performance
- Recursive chunking: ~10-50ms per article (PyMuPDF overhead)
- Semantic refinement: ~5-20ms per chunk
- Overall index time: ~2-5 seconds for GDPR full text

### RAG Performance
- RAGAS evaluation: ~50-100ms per query (no external API calls)
- Faithfulness check: O(n*m) where n=claims, m=documents
- Can be cached for repeated queries

### Streamlit UI
- Summary generation: <100ms
- Rendering: <500ms for full report
- No blocking operations

## Troubleshooting

### RAG Output Too Short
Check `rag/prompts.py`:
```python
# Change from 2 sentences
# Δώσε ακριβώς 2 προτάσεις

# To flexible length
# Δώσε μια λεπτομερή ανάλυση (4-5 προτάσεις)
```

### Wrong Chunking Behavior
Adjust `ChunkingConfig`:
```python
ChunkingConfig(
    chunk_size=800,      # Larger chunks
    chunk_overlap=200,   # More overlap
)
```

### Low RAGAS Scores
- Increase `RETRIEVAL_K` in config.py (get more documents)
- Improve RAG prompt quality
- Verify PDFs are properly indexed with correct metadata

## Files Modified/Created

**New Files:**
- `rag/hierarchical_chunking.py` - Hierarchical + clause-boundary + enriched chunking (used by ingestion)
- `rag/chunking.py` - Legacy character-level chunking strategies (reference only)
- `evaluation.py` - RAGAS framework and edge case tests
- `scripts/evaluate.py` - Evaluation script

**Modified Files:**
- `models.py` - Added `ComplianceSummary` dataclass
- `app.py` - Added unified report generation
- `rag/prompts.py` - Enhanced prompt for longer explanations
- `rag/ingestion.py` - Integrated advanced chunking
- `config.py` - Fixed path handling

## Next Steps

1. **Run Evaluation:**
   ```bash
   cd gdpr-compliance-system
   python scripts/evaluate.py
   ```

2. **Test in Streamlit:**
   ```bash
   streamlit run app.py
   ```

3. **Customize for Your PDFs:**
   - Place GDPR/Greek Law PDFs in `data/legal_documents/`
   - Run ingestion: `python rag/ingestion.py`
   - Verify metadata in `chroma_db/`

4. **Tune for Your Use Case:**
   - Adjust `GDPR_ARTICLE_NODE_MAP` / `GREEK_LAW_ARTICLE_NODE_MAP` / `GUIDANCE_NODE_MAP` in `rag/ingestion.py`
   - Tune `ChunkingConfig` (target/max/min size) in `rag/hierarchical_chunking.py`
   - Customize `ComplianceSummary` area labels
   - Modify edge cases in `evaluation.py`

---

**Version:** 2.0 with Advanced Evaluation & Reporting  
**Last Updated:** May 2026
