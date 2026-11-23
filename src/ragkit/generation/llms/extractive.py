from __future__ import annotations

import math
import re
from collections.abc import AsyncIterator, Sequence

from ragkit.core.interfaces import LLM
from ragkit.core.models import ChatMessage, LLMDelta, LLMResult
from ragkit.core.registry import register
from ragkit.core.tokens import count_tokens
from ragkit.generation._text import fold, significant_stems

DEFAULT_NO_ANSWER = "Je n'ai pas trouvé d'information fiable à ce sujet dans la documentation."

_EXCERPT_RE = re.compile(r'<extrait\s+id="(\d+)">\s*(.*?)\s*</extrait>', re.S)
_QUESTION_RE = re.compile(r"<question>\s*(.*?)\s*</question>", re.S)
_SENTENCE_RE = re.compile(r"(?<=[.!?…])\s+|\n+")
_BULLET_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)]|#+)\s*")


def parse_prompt(messages: Sequence[ChatMessage]) -> tuple[str, list[tuple[int, str]]]:
    """Extract ``(question, [(n, excerpt_body)])`` from the RAG user message (see prompts.py)."""
    user = next((m.content for m in reversed(messages) if m.role == "user"), "")
    q = _QUESTION_RE.search(user)
    question = q.group(1) if q else user
    excerpts = []
    for m in _EXCERPT_RE.finditer(user):
        n, body = int(m.group(1)), m.group(2)
        lines = body.split("\n", 1)
        # first line is the "[n] title — version — date — section — url" header
        body = lines[1] if lines[0].lstrip().startswith(f"[{n}]") and len(lines) > 1 else body
        excerpts.append((n, body))
    return question, excerpts


@register("llm", "extractive")
class ExtractiveLLM(LLM):
    """Offline "LLM" for demos/tests: picks the excerpt sentences that best match the question.

    No model, no network. It parses the numbered excerpts of the prompt built by
    ``generation.prompts`` and answers with the best sentences followed by ``[n]`` citations,
    or with the no-answer message when nothing overlaps the question.
    """

    model_name = "extractive"

    def __init__(
        self,
        max_sentences: int = 3,
        max_sentence_chars: int = 400,
        min_overlap_ratio: float = 0.34,
        no_answer_message: str = DEFAULT_NO_ANSWER,
        stream_chunk_chars: int = 12,
    ):
        self.max_sentences = max_sentences
        self.max_sentence_chars = max_sentence_chars
        self.min_overlap_ratio = min_overlap_ratio
        self.no_answer_message = no_answer_message
        self.stream_chunk_chars = stream_chunk_chars

    def answer(self, messages: Sequence[ChatMessage]) -> str:
        question, excerpts = parse_prompt(messages)
        system = next((m.content for m in messages if m.role == "system"), "")
        english = "you are the documentation assistant" in system.lower()
        q_stems = significant_stems(question)
        if not q_stems or not excerpts:
            return self.no_answer_message
        needed = max(1, math.ceil(self.min_overlap_ratio * len(q_stems)))

        scored: list[
            tuple[int, int, int, int, str]
        ] = []  # (-overlap, excerpt_pos, sent_pos, n, text)
        for pos, (n, body) in enumerate(excerpts):
            sentences = [s.strip() for s in _SENTENCE_RE.split(body) if s and s.strip()]
            for spos, sentence in enumerate(sentences):
                text = _BULLET_RE.sub("", sentence).strip()
                if len(text) < 15:
                    continue
                overlap = len(q_stems & significant_stems(text))
                if overlap >= needed:
                    scored.append((-overlap, pos, spos, n, text[: self.max_sentence_chars]))
        if not scored:
            return self.no_answer_message

        picked: list[tuple[int, int, int, str]] = []
        seen: set[str] = set()
        for _, pos, spos, n, text in sorted(scored)[: self.max_sentences * 3]:
            key = fold(text)
            if key in seen:
                continue
            seen.add(key)
            picked.append((pos, spos, n, text))
            if len(picked) == self.max_sentences:
                break
        picked.sort()
        body = " ".join(f"{text.rstrip('.!?… ')} [{n}]." for _, _, n, text in picked)
        return (
            f"{'According to the documentation:' if english else 'Selon la documentation :'} {body}"
        )

    async def complete(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        model: str | None = None,
        json_mode: bool = False,
    ) -> LLMResult:
        text = self.answer(messages)
        return LLMResult(
            text=text,
            model=self.model_name,
            tokens_in=sum(count_tokens(m.content) for m in messages),
            tokens_out=count_tokens(text),
            finish_reason="stop",
            latency_ms=0,
        )

    async def stream(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        model: str | None = None,
    ) -> AsyncIterator[LLMDelta]:
        text = self.answer(messages)
        for piece in re.findall(r"\S+\s*", text):
            yield LLMDelta(text=piece)
        yield LLMDelta(
            finish_reason="stop",
            tokens_in=sum(count_tokens(m.content) for m in messages),
            tokens_out=count_tokens(text),
        )
