"""Sample text from a character n-gram model trained on Tiny Shakespeare."""
from __future__ import annotations

import argparse

import numpy as np

from ngram_lm import NGramModel, Vocab, load_text, split


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--order", type=int, default=5)
    parser.add_argument("--k", type=float, default=0.01)
    parser.add_argument("--length", type=int, default=300)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--prompt", default="ROMEO:\n")
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()

    text = load_text()
    vocab = Vocab.from_text(text)
    train, _, _ = split(vocab.encode(text))
    model = NGramModel(args.order, vocab.size, vocab.bos, k=args.k).fit(train)

    rng = np.random.default_rng(args.seed)
    ids = model.sample(args.length, rng, prompt=vocab.encode(args.prompt), temperature=args.temperature)
    print(args.prompt + vocab.decode(ids))


if __name__ == "__main__":
    main()
