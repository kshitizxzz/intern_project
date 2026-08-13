"""
Retrieval + grounded answering.

    python src/rag.py "What problem does multi-head attention solve?"
    python src/rag.py "What is RAG?" --k 8
    python src/rag.py "..." --retrieve-only        # inspect retrieval, no LLM call

The generation step is deliberately constrained: the model is told to answer
only from the retrieved passages, cite them by number, and say so when the
answer isn't there. That constraint is the whole point of RAG -- it converts
"the model recalls something plausible" into "the model reports what the
sources say, with receipts."
"""

import argparse
import json
import textwrap
from dataclasses import dataclass
from pathlib import Path

import faiss

from embeddings import get_embedder

ROOT = Path(__file__).resolve().parent.parent
INDEX_DIR = ROOT / "index"

SYSTEM_PROMPT = """You answer questions using only the numbered context passages provided.

Rules:
- Use only information present in the passages. Do not add outside knowledge.
- Cite the passages you used inline, like [1] or [2][3].
- If the passages do not contain the answer, say exactly what is missing rather \
than guessing. A grounded "the provided sources don't cover this" is a correct answer.
- Be concise and specific. Prefer the paper's own terminology."""


@dataclass
class Retrieved:
    rank: int
    score: float
    source: str
    page: int
    page_end: int
    text: str


def load_index(index_dir: Path = INDEX_DIR) -> tuple[faiss.Index, list[dict], dict]:
    if not (index_dir / "vectors.faiss").exists():
        raise SystemExit("No index found. Run: python src/ingest.py")
    index = faiss.read_index(str(index_dir / "vectors.faiss"))
    chunks = json.loads((index_dir / "chunks.json").read_text())
    meta = json.loads((index_dir / "meta.json").read_text())
    return index, chunks, meta


def retrieve(
    question: str,
    k: int = 5,
    loaded: tuple[faiss.Index, list[dict], dict] | None = None,
    embedder=None,
) -> list[Retrieved]:
    """Embed the question, find the k nearest chunks by cosine similarity.

    `loaded` and `embedder` let a caller (evaluate.py) hand in an already-open
    index and embedder instead of re-reading both off disk for every question.
    The CLI path passes neither, so it behaves exactly as before.
    """
    index, chunks, meta = loaded if loaded is not None else load_index()
    if embedder is None:
        embedder = get_embedder(meta["backend"])
    query_vector = embedder.embed([question])

    scores, indices = index.search(query_vector, k)

    results: list[Retrieved] = []
    for rank, (score, chunk_index) in enumerate(zip(scores[0], indices[0]), start=1):
        if chunk_index < 0:  # FAISS pads with -1 when k > ntotal
            continue
        chunk = chunks[int(chunk_index)]
        results.append(
            Retrieved(
                rank=rank,
                score=float(score),
                source=chunk["source"],
                page=chunk["page"],
                page_end=chunk.get("page_end", chunk["page"]),
                text=chunk["text"],
            )
        )
    return results


def format_pages(item: Retrieved) -> str:
    """'4' for a chunk on one page, '4-5' for one that straddles a break."""
    return str(item.page) if item.page_end == item.page else f"{item.page}-{item.page_end}"


def build_prompt(question: str, passages: list[Retrieved]) -> str:
    blocks = [
        f"[{item.rank}] (source: {item.source}, page {format_pages(item)})\n{item.text}"
        for item in passages
    ]
    return f"CONTEXT PASSAGES\n\n{chr(10).join(blocks)}\n\nQUESTION: {question}"


def answer(question: str, k: int = 5, model: str = "gpt-4o-mini") -> tuple[str, list[Retrieved]]:
    from openai import OpenAI

    passages = retrieve(question, k)
    response = OpenAI().chat.completions.create(
        model=model,
        temperature=0,  # deterministic: we want reporting, not creativity
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_prompt(question, passages)},
        ],
    )
    return response.choices[0].message.content, passages


def print_sources(passages: list[Retrieved]) -> None:
    print("\nSOURCES")
    for item in passages:
        preview = " ".join(item.text.split())[:150]
        print(f"  [{item.rank}] {item.score:.3f}  {item.source} p.{format_pages(item)}")
        print(f"      {preview}...")


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask a question against the indexed papers.")
    parser.add_argument("question")
    parser.add_argument("--k", type=int, default=5, help="passages to retrieve")
    parser.add_argument("--model", default="gpt-4o-mini")
    parser.add_argument(
        "--retrieve-only",
        action="store_true",
        help="show retrieved passages without calling the LLM",
    )
    args = parser.parse_args()

    if args.retrieve_only:
        print_sources(retrieve(args.question, args.k))
        return

    text, passages = answer(args.question, args.k, args.model)
    print("\nANSWER")
    print(textwrap.fill(text, width=88, initial_indent="  ", subsequent_indent="  "))
    print_sources(passages)


if __name__ == "__main__":
    main()
