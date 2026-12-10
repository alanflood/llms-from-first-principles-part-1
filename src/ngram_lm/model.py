"""A character n-gram language model, written to be read.

An order-n model predicts each character from the n - 1 characters before it:

    P(x_t | x_1, ..., x_{t-1})  ~=  P(x_t | x_{t-n+1}, ..., x_{t-1})

Training is counting. With add-k smoothing the probability of character c after
context h is

    P(c | h) = (count(h, c) + k) / (count(h) + k * V)

where V is the vocabulary size. k = 0 gives the maximum-likelihood estimate.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict

import numpy as np


class NGramModel:
    def __init__(self, order: int, vocab_size: int, bos: int, k: float = 1.0) -> None:
        if order < 1:
            raise ValueError("order must be at least 1")
        if k < 0:
            raise ValueError("k must be non-negative")
        self.order = order
        self.vocab_size = vocab_size
        self.bos = bos            # id used to pad contexts before the start of the text
        self.k = k
        self.counts: dict[tuple[int, ...], Counter[int]] = defaultdict(Counter)
        self.totals: dict[tuple[int, ...], int] = {}

    # ------------------------------------------------------------------ training
    def _padded(self, ids: list[int]) -> list[int]:
        return [self.bos] * (self.order - 1) + list(ids)

    def contexts(self, ids: list[int]):
        """Yield (context, next_id) for every position in ids."""
        padded = self._padded(ids)
        n = self.order
        for i in range(n - 1, len(padded)):
            yield tuple(padded[i - n + 1:i]), padded[i]

    def fit(self, ids: list[int]) -> NGramModel:
        """Count how often each character follows each context."""
        self.counts = defaultdict(Counter)
        for context, nxt in self.contexts(ids):
            self.counts[context][nxt] += 1
        self.totals = {h: sum(c.values()) for h, c in self.counts.items()}
        return self

    # --------------------------------------------------------------- prediction
    def prob(self, context: tuple[int, ...], nxt: int) -> float:
        """P(nxt | context) with add-k smoothing."""
        seen = self.counts.get(context)
        count = seen[nxt] if seen else 0
        total = self.totals.get(context, 0)
        denom = total + self.k * self.vocab_size
        if denom == 0:
            # k = 0 and a context never seen in training: the MLE is undefined.
            return 0.0
        return (count + self.k) / denom

    def distribution(self, context: tuple[int, ...]) -> np.ndarray:
        """The full next-character distribution after `context` (sums to 1)."""
        return np.array([self.prob(context, c) for c in range(self.vocab_size)])

    # --------------------------------------------------------------- evaluation
    def nll(self, ids: list[int]) -> float:
        """Average negative log-likelihood per character, in nats (the cross-entropy)."""
        total = 0.0
        for context, nxt in self.contexts(ids):
            p = self.prob(context, nxt)
            if p == 0.0:
                return math.inf
            total -= math.log(p)
        return total / len(ids)

    def perplexity(self, ids: list[int]) -> float:
        """exp(cross-entropy): the effective number of equally likely choices per character."""
        return math.exp(self.nll(ids))

    # --------------------------------------------------------------- generation
    def sample(self, length: int, rng: np.random.Generator, prompt: list[int] | None = None,
               temperature: float = 1.0) -> list[int]:
        """Generate `length` characters, one at a time, each conditioned on the last n - 1."""
        history = self._padded(prompt or [])
        out: list[int] = []
        for _ in range(length):
            context = tuple(history[len(history) - self.order + 1:]) if self.order > 1 else ()
            p = self.distribution(context)
            if temperature != 1.0:
                p = reshape(p, temperature)
            nxt = int(rng.choice(self.vocab_size, p=p))
            out.append(nxt)
            history.append(nxt)
        return out


def reshape(p: np.ndarray, temperature: float) -> np.ndarray:
    """Sharpen (T < 1) or flatten (T > 1) a distribution: p_i^(1/T), renormalised.

    This is the same as dividing logits by T before a softmax, since log p are logits.
    """
    if temperature <= 0:
        out = np.zeros_like(p)
        out[np.argmax(p)] = 1.0
        return out
    q = np.power(p, 1.0 / temperature)
    return q / q.sum()
