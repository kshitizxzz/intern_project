# RAG Q&A over ML Papers

A retrieval-augmented question answering system over six foundational AI papers —
Attention Is All You Need, RAG, BERT, GPT-3, Chain-of-Thought, and ReAct. Ask a
question, get an answer grounded in retrieved passages and cited by page.

Built to be read in one sitting: five small files, no frameworks, every design
choice commented with the reason behind it.

**Live demo:** _(paste your Streamlit URL here after deploying)_

---

## Pipeline

```
PDFs → overlapping chunks (page-span tracked)
     → embeddings (L2-normalised)
     → FAISS IndexFlatIP (inner product = cosine similarity)
     → top-k retrieval
     → grounded generation with inline citations
```

## Run locally

```bash
pip install -r requirements.txt

python rag-qa/src/fetch_papers.py                 # download the corpus
python rag-qa/src/ingest.py --backend hash        # build index, free & offline
python rag-qa/src/rag.py "What problem does multi-head attention solve?" --retrieve-only

streamlit run rag-qa/app.py                       # the web app
```

With an OpenAI key, drop `--backend hash` for real semantic embeddings and
generated answers:

```bash
export OPENAI_API_KEY="sk-..."
python rag-qa/src/ingest.py
python rag-qa/src/rag.py "How does RAG reduce hallucination?"
```

## Deploy

The app runs **without an API key** — it falls back to the offline backend — so the
hosted demo costs nothing and is safe to share.

1. Push to a public GitHub repo (see below).
2. [share.streamlit.io](https://share.streamlit.io) → **New app** → select the repo.
3. Main file path: `rag-qa/app.py` → Deploy.
4. *Optional:* **Settings → Secrets** → `OPENAI_API_KEY = "sk-..."` → save.

PDFs and the index are gitignored; the app re-downloads the papers from arXiv on
first run and rebuilds the index into a `@st.cache_resource` cache. Containers stay
stateless and the repo stays small.

---

## Evaluation

Retrieval is measured, not assumed. `eval/testset.json` holds labelled questions
tagged with the paper and page span that should be retrieved; `evaluate.py` sweeps
chunking configurations and scores precision@k, recall@k, hit rate, and MRR, with an
embedding cache so sweeps don't re-pay for identical chunks.

```bash
python rag-qa/src/evaluate.py --backends hash
```

Results on the offline backend (`eval/results.csv`):

| chunk | overlap | chunks | precision@5 | hit@5 | MRR |
|---:|---:|---:|---:|---:|---:|
| 300 | 60 | 436 | 0.114 | 0.429 | 0.290 |
| 150 | 60 | 1156 | 0.154 | 0.486 | 0.360 |
| **150** | **120** | 3463 | **0.206** | 0.400 | 0.317 |
| 600 | 0 | 176 | 0.120 | **0.514** | 0.333 |

Two things worth reading off this table:

**Smaller chunks with more overlap win on precision** — 0.114 → 0.206, an 80%
relative improvement over the default config. Finer chunks isolate the relevant
passage instead of burying it in surrounding text.

**Hit rate moves the other way**, favouring 600-word chunks. That is partly an
artifact: bigger chunks mean fewer of them, so any 5 cover more of the corpus.
Precision and hit rate answer different questions, and quoting only the flattering
one is how RAG demos mislead.

The out-of-corpus controls score a mean 0.47 on the hash backend — *higher* than most
genuine questions. Bag-of-words matching rewards common words, so it cannot tell an
off-topic question from a real one. That single number is the argument for semantic
embeddings, and re-running with `--backends openai` is the natural next experiment.

---

## Layout

| Path | What it does |
|---|---|
| `rag-qa/app.py` | Streamlit UI |
| `rag-qa/src/fetch_papers.py` | Downloads the corpus from arXiv |
| `rag-qa/src/embeddings.py` | OpenAI + offline hash backends behind one interface |
| `rag-qa/src/ingest.py` | Parse, chunk, embed, build the FAISS index |
| `rag-qa/src/rag.py` | Retrieve, prompt, generate, CLI |
| `rag-qa/src/evaluate.py` | Config sweep and retrieval scoring |
