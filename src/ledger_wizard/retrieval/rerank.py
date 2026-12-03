"""Optional cross-encoder reranking with FastEmbed + ONNX Runtime (CPU only, no PyTorch).

Model: ``Xenova/ms-marco-MiniLM-L-6-v2``, FastEmbed's ONNX export of
``cross-encoder/ms-marco-MiniLM-L6-v2`` (Apache-2.0; English; trained on MS MARCO passage ranking;
6 layers, 384 hidden units; 512-token input for query + passage; ``onnx/model.onnx`` is ~91 MB).
FastEmbed's only quantized cross-encoder is the 0.57 GB multilingual bge-reranker-v2-m3-int8, so the
small English model on FastEmbed's supported path was preferred over self-registering an int8 file.

A cross-encoder reads query and passage *together* and returns one relevance logit per pair. The
logits order passages for that query; they are not calibrated probabilities and are not comparable
across queries.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

from ledger_wizard.retrieval.embedding import default_cache_dir

RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"
RERANK_UPSTREAM = "cross-encoder/ms-marco-MiniLM-L6-v2"
RERANK_MAX_TOKENS = 512  # query + passage, including special tokens
RERANK_DOWNLOAD_MB = 91


class Reranker(Protocol):
    model_name: str

    def score(self, query: str, passages: Sequence[str]) -> list[float]: ...


def is_reranker_cached(cache_dir: Path | None = None) -> bool:
    """True if the reranker's ONNX file is already in the local cache (no download needed)."""
    root = cache_dir or default_cache_dir()
    repo = "models--" + RERANK_MODEL.replace("/", "--")
    return any(root.glob(f"{repo}/snapshots/*/onnx/model.onnx"))


class CrossEncoderReranker:
    """One loaded cross-encoder; constructing it downloads the model if it is not cached."""

    model_name = RERANK_MODEL
    max_tokens = RERANK_MAX_TOKENS

    def __init__(self, cache_dir: Path | None = None):
        from fastembed.rerank.cross_encoder import TextCrossEncoder
        from tokenizers import Tokenizer

        self.cache_dir = Path(cache_dir or default_cache_dir())  # reported in provenance manifests
        self._model = TextCrossEncoder(
            RERANK_MODEL, cache_dir=str(self.cache_dir), providers=["CPUExecutionProvider"]
        )
        # FastEmbed truncates pairs at 512 tokens; an untruncated copy lets us refuse instead of truncating.
        self._tokenizer = Tokenizer.from_str(self._model.model.tokenizer.to_str())
        self._tokenizer.no_truncation()
        self._tokenizer.no_padding()

    def pair_tokens(self, query: str, passage: str) -> int:
        return len(self._tokenizer.encode(query, passage).ids)

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        """One relevance logit per passage, in input order."""
        for p in passages:
            n = self.pair_tokens(query, p)
            if n > self.max_tokens:
                raise ValueError(f"query + passage is {n} tokens, above the reranker's {self.max_tokens}-token limit")
        return [float(s) for s in self._model.rerank(query, list(passages))]
