"""
Ingestion: PDFs -> page text -> overlapping chunks -> embeddings -> FAISS index.

    python src/ingest.py                       # OpenAI embeddings (default)
    python src/ingest.py --backend hash        # offline, no API calls
    python src/ingest.py --chunk-size 200 --overlap 50

Chunk size and overlap are exposed as flags on purpose: varying them and
measuring the effect is what evaluate.py does, and it's the most interesting
thing you can say about this project in an interview.
"""

import argparse
import json
from dataclasses import dataclass, asdict
from pathlib import Path

import faiss
import numpy as np
from pypdf import PdfReader

from embeddings import get_embedder

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
INDEX_DIR = ROOT / "index"


@dataclass
class Chunk:
    """One retrievable unit of text, with enough metadata to cite it."""

    chunk_id: int
    source: str  # filename the text came from
    page: int  # page the chunk starts on (1-indexed)
    page_end: int  # page the chunk ends on; equals `page` when it fits on one
    text: str


def read_pdf_words(pdf_path: Path) -> list[tuple[str, int]]:
    """Return [(word, page_number)] so each chunk can report its page."""
    reader = PdfReader(str(pdf_path))
    words: list[tuple[str, int]] = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        for word in text.split():
            words.append((word, page_number))
    return words


def chunk_words(
    words: list[tuple[str, int]],
    source: str,
    chunk_size: int,
    overlap: int,
    start_id: int,
) -> list[Chunk]:
    """Slide a fixed-size window over the words, stepping by (size - overlap).

    Overlap matters: without it, a sentence spanning a chunk boundary gets
    split and neither half retrieves well. With it, the full sentence appears
    intact in at least one chunk.
    """
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    chunks: list[Chunk] = []
    step = chunk_size - overlap
    for start in range(0, max(len(words), 1), step):
        window = words[start : start + chunk_size]
        if len(window) < 20:  # trailing scrap, not worth indexing
            continue
        chunks.append(
            Chunk(
                chunk_id=start_id + len(chunks),
                source=source,
                page=window[0][1],
                # A chunk routinely straddles a page break, and the bigger the
                # chunk the more often it does. Recording the span (not just the
                # start) is what lets evaluate.py judge a hit fairly across
                # chunk sizes -- otherwise large chunks get marked wrong for
                # containing the right text under the wrong start page.
                page_end=window[-1][1],
                text=" ".join(word for word, _ in window),
            )
        )
    return chunks


def build_index(
    backend: str,
    chunk_size: int,
    overlap: int,
    index_dir: Path = INDEX_DIR,
    embedder=None,
    verbose: bool = True,
) -> dict:
    """Build an index and write it to `index_dir`; return the metadata written.

    `index_dir` and `embedder` are injectable so evaluate.py can sweep configs
    in-process -- writing each trial to a scratch directory (leaving the real
    index alone) and reusing one cached embedder across trials.
    """
    pdf_paths = sorted(DATA_DIR.glob("*.pdf"))
    if not pdf_paths:
        raise SystemExit(f"No PDFs in {DATA_DIR}. Run: python src/fetch_papers.py")

    all_chunks: list[Chunk] = []
    for pdf_path in pdf_paths:
        words = read_pdf_words(pdf_path)
        chunks = chunk_words(words, pdf_path.name, chunk_size, overlap, len(all_chunks))
        all_chunks.extend(chunks)
        if verbose:
            print(f"{pdf_path.name}: {len(words):>6} words -> {len(chunks):>4} chunks")

    if verbose:
        print(f"\n{len(all_chunks)} chunks total. Embedding with {backend}...")
    if embedder is None:
        embedder = get_embedder(backend)
    vectors = embedder.embed([chunk.text for chunk in all_chunks])

    # IndexFlatIP = exact inner-product search. Vectors are L2-normalized in
    # embeddings.py, so inner product is exactly cosine similarity.
    # Exact search is the right call at this scale; approximate indexes (IVF,
    # HNSW) only pay off in the hundreds of thousands of vectors.
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)

    meta = {
        "backend": backend,
        "embedding_model": embedder.name,
        "dim": int(vectors.shape[1]),
        "chunk_size": chunk_size,
        "overlap": overlap,
        "num_chunks": len(all_chunks),
        "num_documents": len(pdf_paths),
    }

    index_dir.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(index_dir / "vectors.faiss"))
    (index_dir / "chunks.json").write_text(
        json.dumps([asdict(chunk) for chunk in all_chunks], indent=1)
    )
    (index_dir / "meta.json").write_text(json.dumps(meta, indent=1))
    if verbose:
        print(f"Indexed {index.ntotal} vectors ({vectors.shape[1]}d) -> {index_dir}")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the RAG index.")
    parser.add_argument("--backend", default="openai", choices=["openai", "hash"])
    parser.add_argument("--chunk-size", type=int, default=300, help="words per chunk")
    parser.add_argument("--overlap", type=int, default=60, help="words shared with previous chunk")
    args = parser.parse_args()
    build_index(args.backend, args.chunk_size, args.overlap)


if __name__ == "__main__":
    main()
