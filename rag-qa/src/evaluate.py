"""
Retrieval evaluation: sweep chunking configs, measure which one retrieves best.

    python src/evaluate.py                          # full sweep, both backends
    python src/evaluate.py --backends hash          # offline, no API cost
    python src/evaluate.py --chunk-sizes 300 --overlaps 60   # single config
    python src/evaluate.py --check-refusals         # also test out-of-corpus behaviour

Answers the question a RAG system lives or dies on: is the right passage
actually in the top k? Generation quality is downstream of that -- a fluent
answer built on the wrong passage is still wrong, so retrieval is what gets
measured here.

Scoring note: a retrieved chunk counts as relevant when its source matches AND
its page span intersects the labelled pages. Span, not start page, because a
chunk that begins on page 4 and runs onto page 5 genuinely contains page 5's
text. Scoring on start page alone would penalise large chunks for straddling
page breaks -- which would corrupt the very comparison this sweep exists to make.
"""

import argparse
import csv
import hashlib
import json
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from embeddings import get_embedder
from ingest import build_index
from rag import load_index, retrieve

ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = ROOT / "eval"
TESTSET_PATH = EVAL_DIR / "testset.json"
CACHE_DIR = EVAL_DIR / ".embed_cache"

# Phrases that mark a grounded refusal. Crude on purpose: the system prompt asks
# for an explicit "the sources don't cover this", so a keyword check is enough
# to tell refusal from confabulation without paying for an LLM judge.
REFUSAL_MARKERS = (
    "do not contain",
    "don't contain",
    "does not contain",
    "doesn't contain",
    "do not cover",
    "don't cover",
    "does not cover",
    "doesn't cover",
    "not provided",
    "no information",
    "not mentioned",
    "not present",
    "cannot answer",
    "can't answer",
    "unable to answer",
    "not discussed",
    "not addressed",
)


@dataclass
class Metrics:
    """Averages over the in-corpus questions of one config."""

    precision_at_k: float
    recall_at_k: float
    hit_rate_at_k: float
    mrr: float
    num_questions: int
    ood_mean_top_score: float  # mean top-1 score on out-of-corpus questions


class CachingEmbedder:
    """Wraps a real embedder, memoising vectors by content hash.

    A sweep re-embeds the same test questions once per config, and re-running
    the sweep re-embeds everything. Both are pure waste against a paid API, so
    the cache is keyed on (model, text) and persisted between runs.
    """

    def __init__(self, inner):
        self.inner = inner
        self.name = inner.name
        self.dim = inner.dim
        self.hits = 0
        self.misses = 0

        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        self.path = CACHE_DIR / f"{self.name.replace('/', '_')}.npz"
        self.cache: dict[str, np.ndarray] = {}
        if self.path.exists():
            with np.load(self.path) as stored:
                self.cache = {key: stored[key] for key in stored.files}

    def _key(self, text: str) -> str:
        return hashlib.sha256(f"{self.name}\x00{text}".encode()).hexdigest()

    def embed(self, texts: list[str]) -> np.ndarray:
        keys = [self._key(text) for text in texts]
        missing = [text for text, key in zip(texts, keys) if key not in self.cache]

        if missing:
            # Deduplicate before calling out; identical chunks are common in
            # papers (headers, references) and cost the same as unique ones.
            unique = list(dict.fromkeys(missing))
            fresh = self.inner.embed(unique)
            for text, vector in zip(unique, fresh):
                self.cache[self._key(text)] = vector
            self.misses += len(unique)

        self.hits += len(texts) - len(missing)
        return np.array([self.cache[key] for key in keys], dtype="float32")

    def save(self) -> None:
        np.savez(self.path, **self.cache)


def load_testset() -> tuple[list[dict], list[dict]]:
    """Split the labelled set into in-corpus questions and out-of-corpus ones."""
    entries = json.loads(TESTSET_PATH.read_text())
    in_corpus = [entry for entry in entries if entry["expected_source"]]
    out_of_corpus = [entry for entry in entries if not entry["expected_source"]]
    return in_corpus, out_of_corpus


def is_relevant(item, entry: dict) -> bool:
    """True when the chunk is from the right paper and overlaps the right pages."""
    if item.source != entry["expected_source"]:
        return False
    span = set(range(item.page, item.page_end + 1))
    return bool(span & set(entry["expected_pages"]))


def score_config(entries: list[dict], ood: list[dict], loaded, embedder, k: int) -> Metrics:
    precisions, recalls, hits, reciprocal_ranks = [], [], [], []

    for entry in entries:
        results = retrieve(entry["question"], k=k, loaded=loaded, embedder=embedder)
        flags = [is_relevant(item, entry) for item in results]

        # precision@k: what share of what we showed the model was on target.
        precisions.append(sum(flags) / k)

        # recall@k: what share of the labelled pages we actually surfaced.
        expected_pages = set(entry["expected_pages"])
        covered = set()
        for item, relevant in zip(results, flags):
            if relevant:
                covered |= set(range(item.page, item.page_end + 1)) & expected_pages
        recalls.append(len(covered) / len(expected_pages) if expected_pages else 0.0)

        # hit-rate@k: did we get anything useful at all. The metric that most
        # closely tracks "will the answer be right".
        hits.append(1.0 if any(flags) else 0.0)

        # MRR: how high up the first useful passage landed.
        rank = next((i for i, flag in enumerate(flags, start=1) if flag), None)
        reciprocal_ranks.append(1.0 / rank if rank else 0.0)

    # Out-of-corpus questions have no correct chunk, so retrieval metrics are
    # meaningless for them. What is informative is how confident the retriever
    # looks when it has nothing -- a high top score on a question the corpus
    # can't answer is the case a similarity threshold would need to catch.
    ood_scores = [
        retrieve(entry["question"], k=1, loaded=loaded, embedder=embedder)[0].score
        for entry in ood
    ]

    return Metrics(
        precision_at_k=float(np.mean(precisions)),
        recall_at_k=float(np.mean(recalls)),
        hit_rate_at_k=float(np.mean(hits)),
        mrr=float(np.mean(reciprocal_ranks)),
        num_questions=len(entries),
        ood_mean_top_score=float(np.mean(ood_scores)) if ood_scores else 0.0,
    )


def check_refusals(ood: list[dict], k: int, model: str) -> float:
    """Fraction of out-of-corpus questions the generator refuses to answer.

    Costs one LLM call per question, so it sits behind a flag. Runs against
    whatever index is currently in index/ -- it is a property of generation,
    not of the chunking config being swept.
    """
    from rag import answer

    refused = 0
    for entry in ood:
        text, _ = answer(entry["question"], k=k, model=model)
        lowered = text.lower()
        did_refuse = any(marker in lowered for marker in REFUSAL_MARKERS)
        refused += did_refuse
        print(f"  [{'refused' if did_refuse else 'ANSWERED'}] {entry['question']}")
        if not did_refuse:
            print(f"      -> {' '.join(text.split())[:160]}")
    return refused / len(ood) if ood else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Sweep chunking configs and score retrieval.")
    parser.add_argument("--backends", nargs="+", default=["hash", "openai"])
    parser.add_argument("--chunk-sizes", nargs="+", type=int, default=[150, 300, 600])
    parser.add_argument("--overlaps", nargs="+", type=int, default=[0, 60, 120])
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--model", default="gpt-4o-mini", help="model for --check-refusals")
    parser.add_argument(
        "--check-refusals",
        action="store_true",
        help="also ask the LLM the out-of-corpus questions and check it declines",
    )
    args = parser.parse_args()

    in_corpus, ood = load_testset()
    print(f"{len(in_corpus)} in-corpus questions, {len(ood)} out-of-corpus, k={args.k}\n")

    rows = []
    scratch = Path(tempfile.mkdtemp(prefix="rag-eval-"))
    try:
        for backend in args.backends:
            embedder = CachingEmbedder(get_embedder(backend))
            for chunk_size in args.chunk_sizes:
                for overlap in args.overlaps:
                    if overlap >= chunk_size:
                        continue  # ingest rejects this; skip rather than crash
                    label = f"{backend:>6} size={chunk_size:<4} overlap={overlap:<4}"
                    print(f"building {label} ...", end=" ", flush=True)

                    meta = build_index(
                        backend,
                        chunk_size,
                        overlap,
                        index_dir=scratch,
                        embedder=embedder,
                        verbose=False,
                    )
                    loaded = load_index(scratch)
                    metrics = score_config(in_corpus, ood, loaded, embedder, args.k)

                    print(
                        f"{meta['num_chunks']:>5} chunks  "
                        f"P@{args.k}={metrics.precision_at_k:.3f}  "
                        f"hit={metrics.hit_rate_at_k:.3f}  "
                        f"MRR={metrics.mrr:.3f}"
                    )
                    rows.append(
                        {
                            "backend": backend,
                            "embedding_model": meta["embedding_model"],
                            "chunk_size": chunk_size,
                            "overlap": overlap,
                            "num_chunks": meta["num_chunks"],
                            "k": args.k,
                            "precision_at_k": round(metrics.precision_at_k, 4),
                            "recall_at_k": round(metrics.recall_at_k, 4),
                            "hit_rate_at_k": round(metrics.hit_rate_at_k, 4),
                            "mrr": round(metrics.mrr, 4),
                            "ood_mean_top_score": round(metrics.ood_mean_top_score, 4),
                        }
                    )
            embedder.save()
            print(f"  (embedding cache: {embedder.hits} hits, {embedder.misses} new)\n")
    finally:
        shutil.rmtree(scratch, ignore_errors=True)

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    results_path = EVAL_DIR / "results.csv"
    with results_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    header = f"{'backend':>7} {'size':>5} {'ovlp':>5} {'chunks':>7} {'P@k':>7} {'R@k':>7} {'hit':>7} {'MRR':>7}"
    print("\n" + header)
    print("-" * len(header))
    for row in sorted(rows, key=lambda r: -r["precision_at_k"]):
        print(
            f"{row['backend']:>7} {row['chunk_size']:>5} {row['overlap']:>5} "
            f"{row['num_chunks']:>7} {row['precision_at_k']:>7.3f} {row['recall_at_k']:>7.3f} "
            f"{row['hit_rate_at_k']:>7.3f} {row['mrr']:>7.3f}"
        )

    best = max(rows, key=lambda r: r["precision_at_k"])
    default = next(
        (r for r in rows if r["chunk_size"] == 300 and r["overlap"] == 60),
        None,
    )
    print(f"\nbest: {best['backend']} size={best['chunk_size']} overlap={best['overlap']} "
          f"-> P@{args.k}={best['precision_at_k']:.3f}")
    if default and default is not best:
        print(f"default (300/60, {default['backend']}): P@{args.k}={default['precision_at_k']:.3f}")
    print(f"wrote {results_path}")

    if args.check_refusals:
        print("\nout-of-corpus refusal check (uses the index in index/):")
        rate = check_refusals(ood, args.k, args.model)
        print(f"refusal rate: {rate:.0%} of {len(ood)} questions")


if __name__ == "__main__":
    main()
