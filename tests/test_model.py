import math

import numpy as np
import pytest

from ngram_lm import NGramModel, Vocab, reshape, split

TEXT = "abracadabra"


@pytest.fixture
def vocab() -> Vocab:
    return Vocab.from_text(TEXT)


def test_vocab_round_trip(vocab):
    assert vocab.chars == ("a", "b", "c", "d", "r")
    assert vocab.decode(vocab.encode(TEXT)) == TEXT
    assert vocab.bos == 5


def test_mle_is_normalised_counts(vocab):
    ids = vocab.encode(TEXT)
    m = NGramModel(2, vocab.size, vocab.bos, k=0.0).fit(ids)
    a, b, c, r = (vocab.encode(x)[0] for x in "abcr")
    # "a" is followed by b, c, d, b once each in "abracadabra" (the final "a" has no successor)
    assert m.prob((a,), b) == pytest.approx(2 / 4)
    assert m.prob((a,), c) == pytest.approx(1 / 4)
    assert m.prob((r,), a) == 1.0


@pytest.mark.parametrize("order", [1, 2, 3])
@pytest.mark.parametrize("k", [0.0, 0.5, 1.0])
def test_distributions_sum_to_one(vocab, order, k):
    ids = vocab.encode(TEXT)
    m = NGramModel(order, vocab.size, vocab.bos, k=k).fit(ids)
    for context, _ in m.contexts(ids):
        assert m.distribution(context).sum() == pytest.approx(1.0)


def test_unseen_context_with_smoothing_is_uniform(vocab):
    m = NGramModel(3, vocab.size, vocab.bos, k=1.0).fit(vocab.encode(TEXT))
    assert np.allclose(m.distribution((0, 0)), 1 / vocab.size)


def test_chain_rule_log_probability_matches_nll(vocab):
    ids = vocab.encode(TEXT)
    m = NGramModel(2, vocab.size, vocab.bos, k=0.5).fit(ids)
    log_p = sum(math.log(m.prob(h, x)) for h, x in m.contexts(ids))
    assert m.nll(ids) == pytest.approx(-log_p / len(ids))


def test_uniform_model_has_perplexity_equal_to_vocab_size(vocab):
    m = NGramModel(1, vocab.size, vocab.bos, k=1e12).fit(vocab.encode(TEXT))
    assert m.perplexity(vocab.encode("cab")) == pytest.approx(vocab.size)


def test_zero_probability_makes_perplexity_infinite(vocab):
    m = NGramModel(2, vocab.size, vocab.bos, k=0.0).fit(vocab.encode(TEXT))
    assert math.isinf(m.perplexity(vocab.encode("dd")))   # "d" is never followed by "d"


def test_sampling_is_reproducible_with_a_seed(vocab):
    m = NGramModel(2, vocab.size, vocab.bos, k=0.1).fit(vocab.encode(TEXT))
    draw = lambda s: m.sample(20, np.random.default_rng(s))
    assert draw(3) == draw(3)


def test_temperature_reshapes_distribution():
    p = np.array([0.5, 0.3, 0.2])
    assert np.allclose(reshape(p, 1.0), p)
    assert reshape(p, 0.5)[0] > p[0]                 # sharper
    assert reshape(p, 2.0)[0] < p[0]                 # flatter
    assert reshape(p, 0).tolist() == [1.0, 0.0, 0.0]  # greedy


def test_split_is_contiguous():
    tr, va, te = split(list(range(10)))
    assert tr + va + te == list(range(10)) and len(tr) == 8
