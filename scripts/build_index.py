"""
Precomputes embeddings for the quote library and saves them to a disk cache.

At the current scale (tens to a few hundred quotes), this script isn't strictly
necessary -- ComfortBot recomputes embeddings from scratch on every startup, which
only takes a fraction of a second to a few seconds. This script exists for two
reasons:
1. If the quote library grows to thousands of entries, or a larger
   sentence-transformer model is used, recomputing on every startup would get slow --
   at that point, the cache this script produces can just be loaded directly instead.
2. To independently verify that the "data -> embedding" step is producing sensible
   results (e.g. printing the most similar quote pairs and manually eyeballing whether
   they make sense), without needing to go through the full chat interface every time.

Usage:
    python scripts/build_index.py --data_path data/quotes_real.jsonl --backend sentence_transformer
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_loader import load_quotes
from src.embedding_backend import get_embedding_backend
from src.retrieval import _normalize


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", default="data/quotes_placeholder.jsonl")
    parser.add_argument("--backend", default="tfidf", choices=["tfidf", "sentence_transformer"])
    parser.add_argument("--out_dir", default="index_cache")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    quotes = load_quotes(args.data_path)
    backend = get_embedding_backend(args.backend)
    texts = [q.text for q in quotes]

    backend.fit(texts)
    embeddings = _normalize(backend.embed(texts))

    np.save(os.path.join(args.out_dir, "embeddings.npy"), embeddings)
    with open(os.path.join(args.out_dir, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump([q.__dict__ for q in quotes], f, ensure_ascii=False, indent=2)

    print(f"Index cache generated: {args.out_dir}/embeddings.npy ({embeddings.shape}), "
          f"{args.out_dir}/metadata.json ({len(quotes)} quotes)")

    # Simple sanity check: print each quote's most similar other quote (excluding
    # itself), for a manual eyeball check on whether it makes sense.
    print("\n--- Sanity check: each quote's most similar counterpart ---")
    sims = embeddings @ embeddings.T
    np.fill_diagonal(sims, -np.inf)
    for i, q in enumerate(quotes):
        j = int(np.argmax(sims[i]))
        print(f"[{q.id}] {q.text[:20]}...  <-->  [{quotes[j].id}] {quotes[j].text[:20]}... "
              f"(sim={sims[i][j]:.3f})")


if __name__ == "__main__":
    main()
