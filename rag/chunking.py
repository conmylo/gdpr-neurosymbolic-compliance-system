"""
Advanced chunking techniques for legal documents.
Supports recursive chunking, semantic chunking with overlap, and adaptive sizing.
"""

import re
from typing import List, Tuple
from dataclasses import dataclass


@dataclass
class ChunkingConfig:
    """Configuration for advanced chunking strategies."""
    chunk_size: int = 500  # Characters per chunk
    chunk_overlap: int = 100  # Character overlap between chunks
    min_chunk_size: int = 100  # Minimum chunk size to avoid tiny fragments
    preserve_sentences: bool = True  # Try to split at sentence boundaries
    preserve_paragraphs: bool = True  # Keep paragraph boundaries when possible


class RecursiveCharacterChunker:
    """
    Recursive character chunking that respects document structure.
    Tries to split at sentence boundaries first, then line breaks, then characters.
    Maintains configurable overlap between chunks.
    """

    def __init__(self, config: ChunkingConfig = None):
        self.config = config or ChunkingConfig()
        self.separators = [
            "\n\n",  # Paragraph boundary
            "\n",  # Line break
            ". ",  # Sentence boundary
            "! ",
            "? ",
            " ",  # Word boundary
            "",  # Character level
        ]

    def split_text(self, text: str) -> List[str]:
        """Split text using recursive strategy with overlap."""
        chunks = []
        separator = self.separators[-1]

        for sep in self.separators:
            if sep in text:
                separator = sep
                break

        if separator:
            splits = text.split(separator)
        else:
            splits = [text]

        good_splits = [s for s in splits if len(s) > self.config.min_chunk_size]

        if not good_splits:
            return [text] if text else []

        # Merge splits respecting chunk_size with overlap
        chunks = self._merge_splits(good_splits, separator)
        return chunks

    def _merge_splits(self, splits: List[str], separator: str) -> List[str]:
        """Merge splits into chunks with configurable overlap."""
        separator_len = len(separator)
        good_splits = []

        for s in splits:
            if len(s) < self.config.min_chunk_size:
                continue
            if len(s) > self.config.chunk_size:
                # Recursively split large items
                recursive_chunks = self.split_text(s)
                good_splits.extend(recursive_chunks)
            else:
                good_splits.append(s)

        # Now merge chunks with overlap
        merged = []
        current_chunk = ""

        for split in good_splits:
            test_merge = current_chunk + separator + split if current_chunk else split
            if len(test_merge) <= self.config.chunk_size:
                current_chunk = test_merge
            else:
                if current_chunk:
                    merged.append(current_chunk)
                # Add overlap to the next chunk
                current_chunk = split

        if current_chunk:
            merged.append(current_chunk)

        # Add overlap between chunks
        if self.config.chunk_overlap > 0:
            overlapped = []
            for i, chunk in enumerate(merged):
                if i == 0:
                    overlapped.append(chunk)
                else:
                    # Include last N characters of previous chunk for context
                    prev_chunk = merged[i - 1]
                    overlap_text = prev_chunk[-self.config.chunk_overlap:] if len(prev_chunk) > self.config.chunk_overlap else prev_chunk
                    overlapped.append(overlap_text + separator + chunk)
            return overlapped
        return merged


class SemanticChunker:
    """
    Semantic chunking that identifies boundaries using linguistic features.
    Splits on discourse markers, topic shifts, and logical boundaries.
    """

    def __init__(self, config: ChunkingConfig = None):
        self.config = config or ChunkingConfig()
        self.topic_shift_markers = [
            "shall", "must", "may", "is", "are",
            "furthermore", "however", "therefore",
            "provided that", "in addition", "notwithstanding",
        ]

    def split_text(self, text: str) -> List[str]:
        """Split text based on semantic boundaries."""
        # First, use recursive chunking for structural boundaries
        recursive_chunker = RecursiveCharacterChunker(self.config)
        initial_chunks = recursive_chunker.split_text(text)

        # Further refine based on discourse markers
        refined_chunks = []
        for chunk in initial_chunks:
            refined = self._refine_semantic_boundaries(chunk)
            refined_chunks.extend(refined)

        return refined_chunks

    def _refine_semantic_boundaries(self, text: str) -> List[str]:
        """Identify and respect semantic boundaries within a chunk."""
        sentences = re.split(r'(?<=[.!?])\s+', text)
        chunks = []
        current_chunk = ""

        for sentence in sentences:
            test_chunk = current_chunk + " " + sentence if current_chunk else sentence
            if len(test_chunk) <= self.config.chunk_size:
                current_chunk = test_chunk
            else:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                current_chunk = sentence

        if current_chunk:
            chunks.append(current_chunk.strip())

        return chunks


class AdaptiveChunker:
    """
    Adaptive chunking that adjusts chunk size based on document structure and importance.
    Legal documents often have varying density; this respects that.
    """

    def __init__(self, config: ChunkingConfig = None):
        self.config = config or ChunkingConfig()
        self.importance_keywords = [
            "article", "shall", "must", "may not", "provided",
            "notwithstanding", "except", "unless",
        ]

    def split_text(self, text: str) -> List[Tuple[str, float]]:
        """
        Split text adaptively, returning chunks with importance scores.
        Returns: List of (chunk_text, importance_score) tuples.
        """
        recursive_chunker = RecursiveCharacterChunker(self.config)
        chunks = recursive_chunker.split_text(text)

        scored_chunks = []
        for chunk in chunks:
            importance = self._score_importance(chunk)
            scored_chunks.append((chunk, importance))

        return scored_chunks

    def _score_importance(self, text: str) -> float:
        """Score chunk importance based on keyword presence and structure."""
        score = 0.5  # Base score

        # Count importance keywords
        keyword_count = sum(1 for kw in self.importance_keywords if kw.lower() in text.lower())
        score += keyword_count * 0.1

        # Boost if contains article reference
        if re.search(r'\bartcile\s+\d+', text, re.IGNORECASE):
            score += 0.3

        # Boost if contains "shall" (mandatory language)
        if "shall" in text.lower():
            score += 0.2

        return min(score, 1.0)  # Clamp to [0, 1]
