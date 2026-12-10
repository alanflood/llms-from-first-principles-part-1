# LLMs from First Principles, Part 1: Next-Token Prediction from Scratch

Companion code for the article [Next-Token Prediction from Scratch](article/next-token-prediction-from-scratch.md) on [The Confidence Interval](https://theconfidenceinterval.com), the first post in the *LLMs from First Principles* series.

It builds a character-level n-gram language model using nothing but counting, then:

- trains models of order 1 to 7 on Tiny Shakespeare,
- chooses the add-k smoothing constant on a validation split,
- reports cross-entropy (bits per character) and perplexity on a held-out test split,
- generates text with an adjustable temperature.

The code is written to be read: the whole model is one short class in [`src/ngram_lm/model.py`](src/ngram_lm/model.py).

## Requirements

- Python 3.11+
- NumPy (installed below)
- Internet access on first run, to download Tiny Shakespeare (about 1.1 MB). The file is checked against a SHA-256 hash and cached in `data/`.

Everything runs on a laptop CPU in a few seconds.

## Setup

```bash
python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows PowerShell
.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -e ".[dev]"
```

## Compare model orders

```bash
python scripts/evaluate.py
```

For each order the script counts n-grams on the training split (80%), picks k from {0.001, 0.01, 0.1, 0.5, 1} by validation perplexity (10%), and scores the chosen model once on the test split (10%). The splits are contiguous so the same speeches can't leak between them.

## Generate text

```bash
python scripts/generate.py --order 4 --k 0.1 --length 200
python scripts/generate.py --order 4 --k 0.1 --length 200 --temperature 0.5
```

Options: `--order`, `--k`, `--length`, `--temperature`, `--prompt` (default `"ROMEO:\n"`) and `--seed` (default 1234).

## Tests

```bash
pytest
```

The tests check that counting gives the maximum-likelihood estimate, every next-character distribution sums to one, unseen contexts become uniform under smoothing, the chain rule matches the reported cross-entropy, a uniform model has perplexity equal to the vocabulary size, and sampling is reproducible with a seed.

## Data

Tiny Shakespeare is a plain-text collection of Shakespeare's plays (public domain), as distributed in [karpathy/char-rnn](https://github.com/karpathy/char-rnn).

## Licence

MIT
