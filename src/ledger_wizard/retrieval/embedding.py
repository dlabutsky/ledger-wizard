"""Thin wrapper around FastEmbed's BAAI/bge-small-en-v1.5 (quantized ONNX, CPU).

* passages: ``passage_embed`` with no prefix
* queries:  ``query_embed`` with the BGE retrieval instruction, added exactly once
* token counting with the model's own tokenizer, but *without* its silent 512-token truncation
"""

from __future__ import annotations

import math
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

MODEL_NAME = "BAAI/bge-small-en-v1.5"
DIMENSIONS = 384
MAX_INPUT_TOKENS = 512  # including [CLS] and [SEP]
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


MODEL_SOURCE = "Qdrant/bge-small-en-v1.5-onnx-Q"  # FastEmbed's Hugging Face source for MODEL_NAME


def default_cache_dir() -> Path:
    """Model cache outside the repository; override with LEDGERWIZARD_MODEL_CACHE."""
    env = os.environ.get("LEDGERWIZARD_MODEL_CACHE")
    return Path(env) if env else Path.home() / ".ledgerwizard" / "models" / "fastembed"


def is_model_cached(cache_dir: Path | None = None) -> bool:
    """True if the ONNX model is already in the local cache (loading it then needs no download)."""
    root = cache_dir or default_cache_dir()
    repo = "models--" + MODEL_SOURCE.replace("/", "--")
    return any(root.glob(f"{repo}/snapshots/*/model_optimized.onnx"))


class Embedder(Protocol):
    model_name: str
    dim: int
    max_tokens: int

    def token_spans(self, text: str) -> list[tuple[int, int]]: ...
    def count_tokens(self, text: str) -> int: ...
    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]: ...
    def embed_query(self, query: str) -> list[float]: ...


def validate_vector(vector: Sequence[float], dim: int) -> list[float]:
    """Reject wrong-sized, non-finite or zero vectors instead of storing them."""
    values = [float(v) for v in vector]
    if len(values) != dim:
        raise ValueError(f"embedding has {len(values)} dimensions, expected {dim}")
    if not all(math.isfinite(v) for v in values):
        raise ValueError("embedding contains NaN or infinite values")
    if not any(values):
        raise ValueError("embedding is the zero vector")
    return values


def with_query_instruction(query: str) -> str:
    """Add the BGE instruction once; an already-prefixed query is not prefixed again."""
    q = query.strip()
    if q.startswith(QUERY_INSTRUCTION.strip()):
        q = q[len(QUERY_INSTRUCTION.strip()):].strip()
    if not q:
        raise ValueError("query is empty")
    return QUERY_INSTRUCTION + q


class BgeEmbedder:
    """One loaded model instance; reuse it for indexing and querying."""

    model_name = MODEL_NAME
    dim = DIMENSIONS
    max_tokens = MAX_INPUT_TOKENS

    def __init__(self, cache_dir: Path | None = None):
        from fastembed import TextEmbedding
        from tokenizers import Tokenizer

        self.cache_dir = Path(cache_dir or default_cache_dir())  # reported in provenance manifests
        self._model = TextEmbedding(
            MODEL_NAME, cache_dir=str(self.cache_dir), providers=["CPUExecutionProvider"]
        )
        # FastEmbed's tokenizer truncates at 512 tokens; a copy without truncation lets us *measure*.
        self._tokenizer = Tokenizer.from_str(self._model.model.tokenizer.to_str())
        self._tokenizer.no_truncation()
        self._tokenizer.no_padding()

    def token_spans(self, text: str) -> list[tuple[int, int]]:
        """Character offsets of each token in ``text`` (special tokens excluded)."""
        return list(self._tokenizer.encode(text, add_special_tokens=False).offsets)

    def count_tokens(self, text: str) -> int:
        """Model input length including special tokens, never truncated."""
        return len(self._tokenizer.encode(text).ids)

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        for t in texts:
            if self.count_tokens(t) > self.max_tokens:
                raise ValueError(f"passage of {self.count_tokens(t)} tokens exceeds the {self.max_tokens}-token limit")
        return [validate_vector(v, self.dim) for v in self._model.passage_embed(list(texts))]

    def embed_query(self, query: str) -> list[float]:
        text = with_query_instruction(query)
        n = self.count_tokens(text)
        if n > self.max_tokens:
            raise ValueError(f"query of {n} tokens (with instruction) exceeds the {self.max_tokens}-token limit")
        (vector,) = list(self._model.query_embed([text]))
        return validate_vector(vector, self.dim)
