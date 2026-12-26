from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from smolagents import Tool

try:
    from rank_bm25 import BM25Okapi  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover
    BM25Okapi = None


_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


@dataclass(frozen=True)
class KnowledgeChunk:
    source: str
    section: str
    text: str


class _PurePythonBM25:
    """Fallback Okapi BM25 scorer when rank-bm25 is not installed."""

    def __init__(self, corpus_tokens: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.corpus_tokens = corpus_tokens
        self.k1 = k1
        self.b = b
        self.doc_count = len(corpus_tokens)
        self.doc_lens = [len(doc) for doc in corpus_tokens]
        self.avgdl = (sum(self.doc_lens) / self.doc_count) if self.doc_count else 0.0

        doc_freqs: dict[str, int] = {}
        self.term_freqs: list[dict[str, int]] = []
        for tokens in corpus_tokens:
            tf: dict[str, int] = {}
            for tok in tokens:
                tf[tok] = tf.get(tok, 0) + 1
            self.term_freqs.append(tf)
            for tok in tf:
                doc_freqs[tok] = doc_freqs.get(tok, 0) + 1

        self.idf: dict[str, float] = {}
        for term, df in doc_freqs.items():
            # BM25+ / Robertson-Sparck Jones smoothed IDF (avoids negative scores on common terms)
            self.idf[term] = math.log(1.0 + (self.doc_count - df + 0.5) / (df + 0.5))

    def get_scores(self, query_tokens: list[str]) -> list[float]:
        scores = [0.0] * self.doc_count
        if not self.doc_count or self.avgdl == 0.0:
            return scores

        for idx, tf in enumerate(self.term_freqs):
            dl = self.doc_lens[idx]
            denom_base = self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl))
            score = 0.0
            for term in query_tokens:
                freq = tf.get(term, 0)
                if freq == 0:
                    continue
                idf = self.idf.get(term, 0.0)
                score += idf * ((freq * (self.k1 + 1.0)) / (freq + denom_base))
            scores[idx] = score
        return scores


class KnowledgeBaseTool(Tool):
    name = "search_knowledge_base"
    description = (
        "Searches local Markdown reference notes using BM25 lexical ranking for "
        "D&D 5e/5.5e character builds, Avatar: The Last Airbender lore, and "
        "video game guides (such as GTA 6)."
    )
    inputs = {
        "query": {
            "type": "string",
            "description": "Search keywords or question to look up in the local knowledge base.",
        },
        "top_k": {
            "type": "integer",
            "description": "Maximum number of matching chunks to return (default: 4).",
            "nullable": True,
        },
    }
    output_type = "string"

    def __init__(
        self,
        kb_dir: str | Path = "knowledge_base",
        chunk_size: int = 800,
        overlap: int = 120,
    ):
        super().__init__()
        self.kb_dir = Path(kb_dir)
        self.chunk_size = max(200, chunk_size)
        self.overlap = max(0, min(overlap, self.chunk_size // 2))
        self.chunks: list[KnowledgeChunk] = []
        self._bm25: Any = None
        self._use_rank_bm25 = False
        self.reload()

    def reload(self) -> None:
        """Reload all Markdown files from kb_dir and rebuild the BM25 index."""
        chunks: list[KnowledgeChunk] = []
        if self.kb_dir.exists():
            for path in sorted(self.kb_dir.rglob("*.md")):
                raw = path.read_text(encoding="utf-8")
                chunks.extend(self._chunk_markdown(path.name, raw))

        self.chunks = chunks
        tokenized_corpus = [
            _tokenize(f"{c.source} {c.section} {c.text}") for c in self.chunks
        ]

        if not tokenized_corpus:
            self._bm25 = None
            self._use_rank_bm25 = False
            return

        if BM25Okapi is not None:
            self._bm25 = BM25Okapi(tokenized_corpus)
            self._use_rank_bm25 = True
        else:
            self._bm25 = _PurePythonBM25(tokenized_corpus)
            self._use_rank_bm25 = False

    def _chunk_markdown(self, source: str, content: str) -> list[KnowledgeChunk]:
        sections: list[tuple[str, str]] = []
        current_heading = "General"
        buffer: list[str] = []

        for line in content.splitlines():
            if line.startswith("#"):
                if buffer:
                    sections.append((current_heading, "\n".join(buffer).strip()))
                    buffer = []
                current_heading = line.lstrip("#").strip() or "General"
            else:
                buffer.append(line)

        if buffer:
            sections.append((current_heading, "\n".join(buffer).strip()))

        out: list[KnowledgeChunk] = []
        step = max(1, self.chunk_size - self.overlap)
        for heading, body in sections:
            if not body:
                continue
            if len(body) <= self.chunk_size:
                out.append(KnowledgeChunk(source=source, section=heading, text=body))
                continue
            for start in range(0, len(body), step):
                piece = body[start : start + self.chunk_size].strip()
                if piece:
                    out.append(KnowledgeChunk(source=source, section=heading, text=piece))
        return out

    def forward(self, query: str, top_k: int | None = 4) -> str:
        if not self.chunks or self._bm25 is None:
            return f"Knowledge base at '{self.kb_dir}' is empty or missing."

        query_tokens = _tokenize(query)
        if not query_tokens:
            return "Please provide a non-empty search query."

        scores = self._bm25.get_scores(query_tokens)
        ranked = sorted(
            ((float(score), idx) for idx, score in enumerate(scores) if score > 0.0),
            key=lambda item: item[0],
            reverse=True,
        )

        limit = 4 if top_k is None else max(1, min(int(top_k), 10))
        top_hits = ranked[:limit]
        if not top_hits:
            return "No matching notes found in the local knowledge base."

        formatted: list[str] = []
        for score, idx in top_hits:
            chunk = self.chunks[idx]
            formatted.append(
                f"[{chunk.source} — {chunk.section} | bm25={score:.2f}]\n{chunk.text}"
            )
        return "\n\n---\n\n".join(formatted)
