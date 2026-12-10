"""Fit character n-gram models of increasing order and compare them on held-out text.

For each order, the smoothing constant k is chosen on the validation split and
the chosen model is then scored once on the test split.
"""
from __future__ import annotations

import argparse
import math
import time

from ngram_lm import NGramModel, Vocab, load_text, split

K_GRID = [0.001, 0.01, 0.1, 0.5, 1.0]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-order", type=int, default=7)
    args = parser.parse_args()

    text = load_text()
    vocab = Vocab.from_text(text)
    train, val, test = split(vocab.encode(text))
    print(f"{len(text):,} characters, vocabulary of {vocab.size}; "
          f"train {len(train):,} / val {len(val):,} / test {len(test):,}")
    print(f"uniform baseline perplexity: {vocab.size}\n")

    header = f"{'order':>5} {'contexts':>9} {'train PPL':>9} {'val PPL k=0':>11} {'best k':>7} " \
             f"{'val PPL':>8} {'test PPL':>8} {'bits/char':>9} {'secs':>5}"
    print(header)
    print("-" * len(header))
    for order in range(1, args.max_order + 1):
        start = time.perf_counter()
        model = NGramModel(order, vocab.size, vocab.bos, k=0.0).fit(train)
        mle_val = model.perplexity(val)              # k = 0: the raw maximum-likelihood model
        best_k, best_val = None, math.inf
        for k in K_GRID:
            model.k = k
            v = model.perplexity(val)
            if v < best_val:
                best_k, best_val = k, v
        model.k = best_k
        test_ppl = model.perplexity(test)
        train_ppl = model.perplexity(train)
        bits = math.log2(test_ppl)
        secs = time.perf_counter() - start
        mle = "inf" if math.isinf(mle_val) else f"{mle_val:.2f}"
        print(f"{order:>5} {len(model.counts):>9,} {train_ppl:>9.2f} {mle:>11} {best_k:>7g} "
              f"{best_val:>8.2f} {test_ppl:>8.2f} {bits:>9.3f} {secs:>5.1f}")


if __name__ == "__main__":
    main()
