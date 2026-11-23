"""Token counting.

The default counter is a fast, dependency-free approximation (~1.3 tokens per word
for French/English with sub-word tokenizers). Install a precise counter with
`set_token_counter` if a model-specific tokenizer is available.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable

_WORD_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def _approx(text: str) -> int:
    if not text:
        return 0
    return max(1, math.ceil(len(_WORD_RE.findall(text)) * 1.3))


_counter: Callable[[str], int] = _approx


def count_tokens(text: str) -> int:
    return _counter(text)


def set_token_counter(counter: Callable[[str], int]) -> None:
    global _counter
    _counter = counter
