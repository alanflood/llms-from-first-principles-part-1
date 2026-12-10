"""Tiny Shakespeare: download, character vocabulary and train/validation/test split."""
from __future__ import annotations

import hashlib
import urllib.request
from dataclasses import dataclass
from pathlib import Path

URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
SHA256 = "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"
DATA_DIR = Path(__file__).resolve().parents[2] / "data"


def load_text(path: Path | None = None) -> str:
    """Return the Tiny Shakespeare corpus (about 1.1 million characters), downloading it once."""
    path = path or DATA_DIR / "tinyshakespeare.txt"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(URL, timeout=60) as resp:
            path.write_bytes(resp.read())
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != SHA256:
        raise ValueError(f"unexpected checksum for {path}: {digest}")
    return raw.decode("utf-8")


@dataclass(frozen=True)
class Vocab:
    """Maps characters to integer ids and back.

    Ids 0..size-1 are the characters the model predicts. One extra id, `bos`,
    marks "before the start of the text" and only ever appears in contexts.
    """

    chars: tuple[str, ...]

    @classmethod
    def from_text(cls, text: str) -> Vocab:
        return cls(tuple(sorted(set(text))))

    @property
    def size(self) -> int:
        return len(self.chars)

    @property
    def bos(self) -> int:
        return len(self.chars)

    def encode(self, text: str) -> list[int]:
        index = {c: i for i, c in enumerate(self.chars)}
        return [index[c] for c in text]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.chars[i] for i in ids)


def split(ids: list[int], train: float = 0.8, val: float = 0.1) -> tuple[list[int], list[int], list[int]]:
    """Contiguous train / validation / test split.

    Contiguous rather than shuffled: shuffled characters would leak the same
    sentences into every split and make the held-out numbers meaningless.
    """
    a = int(len(ids) * train)
    b = int(len(ids) * (train + val))
    return ids[:a], ids[a:b], ids[b:]
