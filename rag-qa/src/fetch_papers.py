"""
Download the paper corpus from arXiv.

Run this once on your own machine:  python src/fetch_papers.py
"""

import ssl
import time
import urllib.request
from pathlib import Path

import certifi

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# python.org builds on macOS don't wire up the system trust store, so urllib
# fails HTTPS with CERTIFICATE_VERIFY_FAILED unless we hand it a CA bundle.
# certifi ships one; using it explicitly keeps this script portable instead of
# depending on whether "Install Certificates.command" was ever run.
SSL_CONTEXT = ssl.create_default_context(cafile=certifi.where())

# Six papers that also happen to be the exact reading list for your interviews.
PAPERS = {
    "1706.03762": "Attention Is All You Need (Transformer)",
    "2005.11401": "Retrieval-Augmented Generation for Knowledge-Intensive NLP",
    "1810.04805": "BERT",
    "2005.14165": "GPT-3 / Language Models are Few-Shot Learners",
    "2201.11903": "Chain-of-Thought Prompting",
    "2210.03629": "ReAct: Synergizing Reasoning and Acting",
}


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    for arxiv_id, title in PAPERS.items():
        target = DATA_DIR / f"{arxiv_id}.pdf"
        if target.exists() and target.stat().st_size > 10_000:
            print(f"[skip] {arxiv_id}  {title}")
            continue

        url = f"https://arxiv.org/pdf/{arxiv_id}"
        print(f"[get ] {arxiv_id}  {title}")
        request = urllib.request.Request(url, headers={"User-Agent": "rag-qa-project/1.0"})
        try:
            with urllib.request.urlopen(request, timeout=60, context=SSL_CONTEXT) as response:
                target.write_bytes(response.read())
            print(f"       saved {target.stat().st_size // 1024} KB")
        except Exception as error:  # noqa: BLE001
            print(f"       FAILED: {error}")
        time.sleep(1)  # be polite to arXiv

    total = len(list(DATA_DIR.glob("*.pdf")))
    print(f"\n{total} PDFs in {DATA_DIR}")


if __name__ == "__main__":
    main()
