"""Companion code for "Next-Token Prediction from Scratch" (LLMs from First Principles, part 1)."""
from .data import Vocab, load_text, split
from .model import NGramModel, reshape

__all__ = ["NGramModel", "Vocab", "load_text", "reshape", "split"]
