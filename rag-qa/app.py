"""
Streamlit front end for the RAG Q&A system.

Local:   streamlit run rag-qa/app.py
Deploy:  push to GitHub, then share.streamlit.io -> New app -> main file rag-qa/app.py

Runs with no API key: it falls back to the offline `hash` backend, so the
deployed demo is free to host and safe to share publicly. Add an OpenAI key in
Streamlit secrets to switch on semantic embeddings and generated answers.

The PDFs are not committed to git (licensing, repo size), so this fetches them
from arXiv on first run if data/ is empty.
"""

import os
import sys
from pathlib import Path

import streamlit as st

APP_DIR = Path(__file__).parent
sys.path.insert(0, str(APP_DIR / "src"))

import fetch_papers  # noqa: E402
from embeddings import get_embedder  # noqa: E402
from ingest import build_index  # noqa: E402
from rag import SYSTEM_PROMPT, build_prompt, format_pages, load_index, retrieve  # noqa: E402

st.set_page_config(page_title="RAG Q&A over ML Papers", page_icon="🔍", layout="centered")

DATA_DIR = APP_DIR / "data"


def get_api_key() -> str | None:
    """Streamlit secrets first, then environment. Neither is required."""
    try:
        if "OPENAI_API_KEY" in st.secrets:
            return st.secrets["OPENAI_API_KEY"]
    except Exception:  # no secrets.toml at all -- fine
        pass
    return os.environ.get("OPENAI_API_KEY")


API_KEY = get_api_key()
if API_KEY:
    os.environ["OPENAI_API_KEY"] = API_KEY


@st.cache_resource(show_spinner="Downloading papers from arXiv (first run only)...")
def ensure_corpus() -> int:
    if not list(DATA_DIR.glob("*.pdf")):
        fetch_papers.main()
    return len(list(DATA_DIR.glob("*.pdf")))


@st.cache_resource(show_spinner="Building the index...")
def prepare(backend: str, chunk_size: int, overlap: int):
    """Build once per unique config; reuse the open index and embedder after that."""
    ensure_corpus()
    meta = build_index(backend, chunk_size, overlap, verbose=False)
    return meta, load_index(), get_embedder(backend)


@st.cache_data(show_spinner=False)
def cached_answer(question: str, k: int, model: str, config: tuple) -> tuple[str, list]:
    """`config` is part of the cache key: change the chunking, get a fresh answer."""
    from openai import OpenAI

    _, loaded, embedder = prepare(*config)
    passages = retrieve(question, k, loaded=loaded, embedder=embedder)
    response = OpenAI().chat.completions.create(
        model=model,
        temperature=0,  # reporting, not creativity
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_prompt(question, passages)},
        ],
    )
    return response.choices[0].message.content, passages


# ---------------------------------------------------------------- sidebar

with st.sidebar:
    st.header("Settings")

    if API_KEY:
        backend = st.radio(
            "Embeddings",
            ["openai", "hash"],
            help="openai = real semantic vectors. hash = offline word buckets, free.",
        )
    else:
        backend = "hash"
        st.info("No API key found — running the offline `hash` backend.")
        st.caption(
            "Add `OPENAI_API_KEY` under **Settings → Secrets** on Streamlit Cloud "
            "to enable semantic embeddings and generated answers."
        )

    k = st.slider("Passages to retrieve (k)", 1, 8, 5)
    chunk_size = st.select_slider("Chunk size (words)", [150, 300, 600], value=300)
    overlap = st.select_slider("Overlap (words)", [0, 60, 120], value=60)

    if overlap >= chunk_size:
        st.error("Overlap must be smaller than chunk size.")
        st.stop()

    meta, loaded, embedder = prepare(backend, chunk_size, overlap)
    st.caption(
        f"{meta['num_chunks']} chunks from {meta['num_documents']} papers · "
        f"{meta['dim']}d · {meta['embedding_model']}"
    )

    st.divider()
    st.caption(
        "Measured on a labelled test set: precision@5 rose from 0.114 (300/60) to "
        "0.206 (150/120) on the offline backend. See eval/results.csv."
    )

# ---------------------------------------------------------------- main

st.title("RAG Q&A over ML Papers")
st.caption(
    "Corpus: Attention Is All You Need, RAG, BERT, GPT-3, Chain-of-Thought, ReAct. "
    "Answers are grounded in retrieved passages and cited by page."
)

EXAMPLES = {
    "Attention": "What problem does multi-head attention solve?",
    "Scaling": "Why divide the dot products by the square root of the key dimension?",
    "RAG": "How does retrieval-augmented generation reduce hallucination?",
    "CoT": "When does chain-of-thought prompting improve accuracy?",
    "Off-topic": "Who won the 2010 FIFA World Cup?",
}

st.write("**Try one:**")
for column, (label, example) in zip(st.columns(len(EXAMPLES)), EXAMPLES.items()):
    if column.button(label, help=example, use_container_width=True):
        st.session_state.question = example

question = st.text_input(
    "Your question", key="question", placeholder="e.g. What is scaled dot-product attention?"
)

if question:
    if backend == "openai":
        with st.spinner("Generating grounded answer..."):
            try:
                text, passages = cached_answer(
                    question, k, "gpt-4o-mini", (backend, chunk_size, overlap)
                )
                st.markdown("### Answer")
                st.markdown(text)
            except Exception as error:  # noqa: BLE001
                st.error(f"Generation failed: {error}")
                passages = retrieve(question, k, loaded=loaded, embedder=embedder)
    else:
        passages = retrieve(question, k, loaded=loaded, embedder=embedder)
        st.info(
            "Retrieval only — the offline backend has no generator. "
            "Add an API key to see grounded answers with citations."
        )

    st.markdown("### Retrieved passages")
    for passage in passages:
        with st.expander(
            f"[{passage.rank}]  {passage.score:.3f}  ·  "
            f"{passage.source}  p.{format_pages(passage)}"
        ):
            st.write(passage.text)

    if passages:
        top = passages[0].score
        # Only meaningful with real embeddings. On the hash backend, off-topic
        # questions score HIGHER than real ones (mean 0.47 out-of-corpus), so a
        # threshold here would be worse than useless.
        if backend == "openai" and top < 0.30:
            st.warning(
                f"Top similarity is only {top:.3f}. The corpus probably doesn't "
                "cover this question."
            )
        elif backend == "hash":
            st.caption(
                f"Top score {top:.3f} — note that on the offline backend, scores do "
                "not reliably separate on-topic from off-topic questions."
            )

with st.expander("How this works"):
    st.markdown(
        """
1. **Chunk** — each paper is split into overlapping word windows, tracking the page
   span so every passage can be cited. Overlap stops an answer being severed at a
   chunk boundary.
2. **Embed** — each chunk becomes a vector. Vectors are L2-normalised, so inner
   product *is* cosine similarity.
3. **Index** — FAISS `IndexFlatIP`, exact brute-force search. Correct at this scale;
   approximate indexes (IVF, HNSW) only pay off in the millions of vectors.
4. **Retrieve** — the question is embedded with the *same* model, then the k nearest
   chunks are returned.
5. **Generate** — passages go into the prompt with an instruction to answer only from
   them, cite them, and say so when the answer isn't there. Temperature 0.

**Honest limitation:** on the `hash` backend, off-topic questions score *higher* on
average (0.47) than real ones, because bag-of-words matching rewards common words.
Switch to `openai` embeddings and that inverts. The contrast is the clearest possible
argument for why semantic embeddings exist.
"""
    )
