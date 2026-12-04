"""Token-aware chunking that keeps exact original text and character offsets."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


class TokenCounter(Protocol):
    def token_spans(self, text: str) -> list[tuple[int, int]]: ...
    def count_tokens(self, text: str) -> int: ...


@dataclass(frozen=True)
class ChunkingConfig:
    chunk_size: int = 256  # content tokens per chunk
    overlap: int = 32  # tokens shared with the previous chunk
    max_tokens: int = 512  # model input limit, including special tokens

    def __post_init__(self) -> None:
        if self.chunk_size < 1:
            raise ValueError("chunk_size must be at least 1")
        if not 0 <= self.overlap < self.chunk_size:
            raise ValueError("overlap must be >= 0 and smaller than chunk_size")
        if self.chunk_size + 2 > self.max_tokens:  # + [CLS] and [SEP]
            raise ValueError(f"chunk_size {self.chunk_size} + 2 special tokens exceeds max_tokens {self.max_tokens}")

    @property
    def config_id(self) -> str:
        return f"chunk={self.chunk_size}/{self.overlap},max={self.max_tokens},chunker=v1"


@dataclass(frozen=True)
class Chunk:
    index: int
    start: int  # character offsets into the original document text
    end: int
    text: str  # == original[start:end]
    token_count: int  # model input length including special tokens


def chunk_text(text: str, tokenizer: TokenCounter, config: ChunkingConfig = ChunkingConfig()) -> list[Chunk]:
    """Split ``text`` into overlapping token windows.

    Returns [] for empty/whitespace-only text. Raises if any chunk would exceed the
    model limit when re-tokenized on its own (never silently truncated).
    """
    spans = tokenizer.token_spans(text)
    if not spans:
        return []
    step = config.chunk_size - config.overlap
    chunks: list[Chunk] = []
    first = 0
    while True:
        window = spans[first : first + config.chunk_size]
        start, end = window[0][0], window[-1][1]
        piece = text[start:end]
        tokens = tokenizer.count_tokens(piece)
        if tokens > config.max_tokens:
            raise ValueError(f"chunk {len(chunks)} has {tokens} tokens, above the {config.max_tokens}-token limit")
        chunks.append(Chunk(index=len(chunks), start=start, end=end, text=piece, token_count=tokens))
        if first + config.chunk_size >= len(spans):  # this window reached the last token
            return chunks
        first += step
