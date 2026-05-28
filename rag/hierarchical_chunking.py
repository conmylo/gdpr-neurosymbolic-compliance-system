"""
Advanced legal-document chunking for RAG ingestion.

Three techniques tuned for GDPR (EL) and Greek Law 4624/2019 texts:

1. Hierarchical chunking (Ιεραρχική Κατάτμηση)
   The raw PDF text is parsed into its legal hierarchy
   (ΚΕΦΑΛΑΙΟ -> Τμήμα -> Άρθρο -> παράγραφος -> στοιχείο). Every leaf chunk
   carries the full breadcrumb of the structure it came from, so retrieval and
   citation know exactly where a clause sits in the document tree.

2. Clause-boundary chunking (Κατάτμηση βάσει Συνόρων Ρητρών)
   Within a paragraph, text is split only at legal clause boundaries: the
   paragraph chapeau (lead-in), the lettered sub-points (α) β) γ) ... στ) ...),
   and, only as a last resort for an oversized single clause, sentence ends.
   A sub-point is never cut in half — that would destroy its legal meaning. When
   a paragraph's clauses overflow the target size, the chapeau is repeated on the
   continuation chunk so each chunk stays self-contained.

3. Enriched chunking with summary (Εμπλουτισμένη Κατάτμηση με Περίληψη)
   Each chunk's embedded text is prefixed with its source, hierarchical
   breadcrumb and a heuristic article summary, so the vector encodes structural
   context rather than a bare clause. Summaries are derived deterministically
   from the article title and first sentence (no LLM call).
"""

import re
from dataclasses import dataclass, field
from typing import Optional


# --------------------------------------------------------------------------- #
# Tunables
# --------------------------------------------------------------------------- #

@dataclass
class ChunkingConfig:
    target_size: int = 1100   # preferred chunk length in characters
    max_size:    int = 1600   # hard ceiling before a single clause is sentence-split
    min_size:    int = 60     # drop fragments shorter than this (page numbers, etc.)


# --------------------------------------------------------------------------- #
# Output record — one indexed chunk plus its structural metadata
# --------------------------------------------------------------------------- #

@dataclass
class StructuralChunk:
    text:          str            # raw clause text (what a human reads)
    embed_text:    str            # enriched text actually embedded
    doc_type:      str            # "gdpr" | "greek_law" | "guidance"
    source:        str
    source_file:   str
    chapter:       str = ""
    chapter_title: str = ""
    section:       str = ""
    article:       str = ""
    article_title: str = ""
    paragraph:     str = ""
    points:        list[str] = field(default_factory=list)
    breadcrumb:    str = ""
    summary:       str = ""


# --------------------------------------------------------------------------- #
# Text normalisation
# --------------------------------------------------------------------------- #

# Greek PDFs hyphenate across line ends (e.g. "δια-\nτάξεις"). The hyphen+newline
# is purely typographic, so join the word back together. Structural newlines (which
# never follow a mid-word hyphen) are preserved for the heading/paragraph parsers.
_HYPHEN_WRAP = re.compile(r"([^\W\d_])-\n(?=[^\W\d_])", re.UNICODE)


def clean_text(raw: str) -> str:
    text = _HYPHEN_WRAP.sub(r"\1", raw)
    # collapse runs of spaces/tabs but keep newlines (the structural signal)
    text = re.sub(r"[ \t]+", " ", text)
    # trim trailing spaces before newlines
    text = re.sub(r" *\n", "\n", text)
    return text


# --------------------------------------------------------------------------- #
# Heading / boundary patterns
# --------------------------------------------------------------------------- #

# Chapter headings are ALL-CAPS at line start. Lower-case "Κεφάλαιο ..." cross
# references inside running text are deliberately NOT matched.
_CHAPTER_RE = re.compile(
    r"(?m)^ *ΚΕΦΑΛΑΙΟ +([IVXLCDM]+|[Α-Ω]΄?) *\n *(.+)"
)
_SECTION_RE = re.compile(
    r"(?m)^ *Τμήμα +(\d+) *\n *(.+)"
)
_ARTICLE_RE = re.compile(
    r"(?m)^ *Άρθρο +(\d+) *\n"
)

# Paragraph marker: "1." / "2." at line start. GDPR renders "1.\n" (dot+newline),
# Greek law renders "1. " (dot+space) — so accept any whitespace after the dot.
_PARA_RE = re.compile(r"(?m)^ *(\d+)\.\s")

# Sub-point ("στοιχείο") marker at line start: Greek letters (α) β) ... στ) ... ια)),
# Latin letters (a) b)) or digits with a closing paren (1) 2) — used in definitions).
_POINT_RE = re.compile(
    r"(?m)^ *((?:[α-ωϊϋΐΰάέήίόύώ]{1,3}|[a-z]{1,2}|\d{1,2}))\) "
)

# Sentence splitter (last-resort fallback for an oversized single clause).
_SENT_RE = re.compile(r"(?<=[.;··!?:])\s+")


@dataclass
class _Heading:
    start: int
    body_start: int      # offset where content after the heading line begins
    kind: str            # "chapter" | "section" | "article"
    number: str
    title: str


def _collect_headings(text: str) -> list[_Heading]:
    heads: list[_Heading] = []
    for m in _CHAPTER_RE.finditer(text):
        heads.append(_Heading(m.start(), m.end(), "chapter", m.group(1).strip(), m.group(2).strip()))
    for m in _SECTION_RE.finditer(text):
        heads.append(_Heading(m.start(), m.end(), "section", m.group(1).strip(), m.group(2).strip()))
    for m in _ARTICLE_RE.finditer(text):
        heads.append(_Heading(m.start(), m.end(), "article", m.group(1).strip(), ""))
    heads.sort(key=lambda h: h.start)
    return heads


# --------------------------------------------------------------------------- #
# Sentence packing — groups sentences up to target size, never exceeding max
# --------------------------------------------------------------------------- #

def _split_sentences(text: str) -> list[str]:
    return [s for s in _SENT_RE.split(text.strip()) if s.strip()]


def _pack(units: list[str], cfg: ChunkingConfig, separator: str = " ") -> list[str]:
    """Greedily pack pre-split units into chunks <= target_size (best effort)."""
    chunks: list[str] = []
    buf = ""
    for u in units:
        u = u.strip()
        if not u:
            continue
        candidate = (buf + separator + u) if buf else u
        if len(candidate) <= cfg.target_size or not buf:
            buf = candidate
        else:
            chunks.append(buf)
            buf = u
    if buf:
        chunks.append(buf)
    return chunks


def _split_oversized_clause(text: str, cfg: ChunkingConfig) -> list[str]:
    """A single clause longer than max_size: split at sentence boundaries."""
    if len(text) <= cfg.max_size:
        return [text]
    return _pack(_split_sentences(text), cfg)


# --------------------------------------------------------------------------- #
# Clause-boundary chunking inside one paragraph
# --------------------------------------------------------------------------- #

def _split_paragraph_into_clauses(para_text: str) -> tuple[str, list[tuple[str, str]]]:
    """Return (chapeau, [(label, clause_text), ...]).

    The chapeau is the lead-in text before the first lettered sub-point; it is
    what makes the sub-points interpretable (e.g. "... εφόσον ισχύει μία από τις
    ακόλουθες προϋποθέσεις:"). If the paragraph has no sub-points the chapeau is
    the whole paragraph and the list is empty.
    """
    matches = list(_POINT_RE.finditer(para_text))
    if not matches:
        return para_text.strip(), []

    chapeau = para_text[: matches[0].start()].strip()
    clauses: list[tuple[str, str]] = []
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(para_text)
        label = m.group(1)
        clause_text = para_text[m.start():end].strip()
        clauses.append((label, clause_text))
    return chapeau, clauses


def _chunk_paragraph(para_text: str, cfg: ChunkingConfig) -> list[tuple[str, list[str]]]:
    """Clause-boundary chunking for one paragraph.

    Returns a list of (chunk_text, [point_labels_in_chunk]).

    Sub-points are packed into groups up to target_size and never split across
    chunks. The paragraph chapeau (lead-in) is then prefixed onto every group as
    context, as long as it still fits within max_size; otherwise the chapeau is
    emitted once as its own chunk so it is never lost.
    """
    chapeau, clauses = _split_paragraph_into_clauses(para_text)

    # No sub-points: pack the paragraph by sentences if it is oversized.
    if not clauses:
        return [(c, []) for c in _split_oversized_clause(chapeau, cfg)]

    # Pass 1 — group atomic clauses up to target_size.
    groups: list[tuple[str, list[str]]] = []
    cur, cur_labels = "", []

    def flush_group():
        nonlocal cur, cur_labels
        if cur.strip():
            groups.append((cur.strip(), list(cur_labels)))
        cur, cur_labels = "", []

    for label, clause in clauses:
        if len(clause) > cfg.max_size:
            flush_group()
            for piece in _split_oversized_clause(clause, cfg):
                groups.append((piece, [label]))
            continue
        candidate = (cur + "\n" + clause) if cur else clause
        if cur and len(candidate) > cfg.target_size:
            flush_group()
            cur, cur_labels = clause, [label]
        else:
            cur, cur_labels = candidate, cur_labels + [label]
    flush_group()

    # Pass 2 — prefix the chapeau as context where it fits.
    if not chapeau:
        return groups

    out: list[tuple[str, list[str]]] = []
    chapeau_emitted = False
    for text, labels in groups:
        if len(chapeau) + 1 + len(text) <= cfg.max_size:
            out.append((chapeau + "\n" + text, labels))
        else:
            if not chapeau_emitted:
                out.append((chapeau, []))
                chapeau_emitted = True
            out.append((text, labels))
    return out


# --------------------------------------------------------------------------- #
# Enrichment helpers
# --------------------------------------------------------------------------- #

def _first_sentence(text: str, limit: int = 240) -> str:
    snippet = text.strip()[:limit * 2]
    parts = _SENT_RE.split(snippet)
    first = parts[0].strip() if parts else snippet
    return first[:limit].strip()


def _build_breadcrumb(doc_label: str, chapter: str, chapter_title: str,
                      section: str, article: str, article_title: str,
                      paragraph: str) -> str:
    parts = [doc_label]
    if chapter:
        parts.append(f"ΚΕΦΑΛΑΙΟ {chapter}" + (f" — {chapter_title}" if chapter_title else ""))
    if section:
        parts.append(f"Τμήμα {section}")
    if article:
        parts.append(f"Άρθρο {article}" + (f" — {article_title}" if article_title else ""))
    if paragraph:
        parts.append(f"παρ. {paragraph}")
    return " > ".join(parts)


def _enrich(source: str, source_file: str, breadcrumb: str, summary: str, text: str) -> str:
    return (
        f"[ΠΗΓΗ] {source} ({source_file})\n"
        f"[ΔΟΜΗ] {breadcrumb}\n"
        f"[ΠΕΡΙΛΗΨΗ] {summary}\n"
        f"[ΚΕΙΜΕΝΟ]\n{text}"
    )


# --------------------------------------------------------------------------- #
# Public entry points
# --------------------------------------------------------------------------- #

def chunk_structured_legal(
    raw_text: str,
    *,
    source: str,
    source_file: str,
    doc_type: str,
    doc_label: str,
    cfg: Optional[ChunkingConfig] = None,
) -> list[StructuralChunk]:
    """Hierarchical + clause-boundary chunking for an article-structured legal text.

    `doc_label` is the short label used in breadcrumbs (e.g. "ΓΚΠΔ", "ν.4624/2019").
    """
    cfg = cfg or ChunkingConfig()
    text = clean_text(raw_text)
    heads = _collect_headings(text)

    out: list[StructuralChunk] = []

    for idx, head in enumerate(heads):
        if head.kind != "article":
            continue

        # Body runs from the end of this article's heading line to the next
        # heading of ANY kind (so a following chapter heading is excluded).
        body_end = heads[idx + 1].start if idx + 1 < len(heads) else len(text)
        body = text[head.body_start:body_end].strip()

        # Determine the chapter/section in force at this article's position.
        chapter = chapter_title = section = ""
        for h in heads[:idx]:
            if h.kind == "chapter":
                chapter, chapter_title, section = h.number, h.title, ""
            elif h.kind == "section":
                section = h.number

        # First line of the body is the article title; the rest is content.
        lines = body.split("\n", 1)
        article_title = lines[0].strip()
        content = lines[1].strip() if len(lines) > 1 else ""
        if not content:
            content, article_title = article_title, ""

        summary_base = _first_sentence(content)
        summary = f"Άρθρο {head.number}" + (f" — {article_title}" if article_title else "")
        if summary_base:
            summary = f"{summary}: {summary_base}"

        # Split content into paragraphs (1., 2., ...) — or one pseudo-paragraph.
        para_marks = list(_PARA_RE.finditer(content))
        if para_marks:
            paragraphs: list[tuple[str, str]] = []
            for i, m in enumerate(para_marks):
                p_end = para_marks[i + 1].start() if i + 1 < len(para_marks) else len(content)
                paragraphs.append((m.group(1), content[m.end():p_end].strip()))
            lead = content[: para_marks[0].start()].strip()
            if len(lead) >= cfg.min_size:
                paragraphs.insert(0, ("", lead))
        else:
            paragraphs = [("", content)]

        for para_num, para_text in paragraphs:
            if len(para_text) < cfg.min_size:
                continue
            breadcrumb = _build_breadcrumb(
                doc_label, chapter, chapter_title, section,
                head.number, article_title, para_num,
            )
            for chunk_text, labels in _chunk_paragraph(para_text, cfg):
                if len(chunk_text) < cfg.min_size:
                    continue
                out.append(StructuralChunk(
                    text=chunk_text,
                    embed_text=_enrich(source, source_file, breadcrumb, summary, chunk_text),
                    doc_type=doc_type,
                    source=source,
                    source_file=source_file,
                    chapter=chapter,
                    chapter_title=chapter_title,
                    section=section,
                    article=head.number,
                    article_title=article_title,
                    paragraph=para_num,
                    points=labels,
                    breadcrumb=breadcrumb,
                    summary=summary,
                ))

    return out


def chunk_guidance(
    raw_text: str,
    *,
    source: str,
    source_file: str,
    doc_label: str,
    cfg: Optional[ChunkingConfig] = None,
) -> list[StructuralChunk]:
    """Clause/recursive chunking for unstructured guidance docs (EDPB, English).

    These have no Άρθρο hierarchy, so we pack paragraphs by sentence at clause
    granularity and tag every chunk with the document label as its breadcrumb.
    """
    cfg = cfg or ChunkingConfig()
    text = clean_text(raw_text)

    # Drop table-of-contents lines (dot leaders like "Imbalance of power....... 8").
    # 4+ consecutive dots never occur in real prose but define every TOC entry.
    text = re.sub(r"(?m)^.*\.{4,}.*$", "", text)

    # Split on blank-line paragraph boundaries first, then pack by sentence.
    blocks = [b.strip() for b in re.split(r"\n\s*\n", text) if b.strip()]
    units: list[str] = []
    for b in blocks:
        b = re.sub(r"\s*\n\s*", " ", b)  # flatten intra-block line wraps
        if len(b) <= cfg.max_size:
            units.append(b)
        else:
            units.extend(_split_sentences(b))

    out: list[StructuralChunk] = []
    for chunk_text in _pack(units, cfg):
        if len(chunk_text) < cfg.min_size:
            continue
        summary = _first_sentence(chunk_text)
        breadcrumb = doc_label
        out.append(StructuralChunk(
            text=chunk_text,
            embed_text=_enrich(source, source_file, breadcrumb, summary, chunk_text),
            doc_type="guidance",
            source=source,
            source_file=source_file,
            breadcrumb=breadcrumb,
            summary=summary,
        ))
    return out
