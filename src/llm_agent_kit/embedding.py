"""
Text Embedding Service
======================

Thread-safe singleton API for generating text embeddings
using ``sentence-transformers``.

Requires: ``pip install llm-agent-kit[embedding]``
"""

import os
import threading
from typing import List

__all__ = ["TextEmbeddingAPI"]

_DEFAULT_MODEL_NAME = "sentence-transformers/all-mpnet-base-v2"


class TextEmbeddingAPI:
    """Singleton API for text embedding using sentence-transformers.

    The heavy model is loaded only once per process, even when
    accessed by multiple threads.
    """

    _load_lock = threading.Lock()
    _shared_model = None

    def __init__(self) -> None:
        pass

    @property
    def model(self):
        """Thread-safe lazy access to the shared SentenceTransformer."""
        if TextEmbeddingAPI._shared_model is None:
            with TextEmbeddingAPI._load_lock:
                if TextEmbeddingAPI._shared_model is None:
                    self._load_model()
        return TextEmbeddingAPI._shared_model

    def text_embedding(self, texts: List[str]):
        """Generate embeddings for a list of texts.

        Args:
            texts: A list of input strings.

        Returns:
            A numpy array of shape ``(n_texts, embedding_dim)``.
        """
        return self.model.encode(texts)

    def _load_model(self):
        try:
            import torch
            from sentence_transformers import SentenceTransformer
        except ImportError:
            raise ImportError(
                "Missing dependencies for embedding service. "
                "Install them via: pip install llm-agent-kit[embedding]"
            )

        model_path = os.getenv("EMBEDDING_MODEL_PATH") or _DEFAULT_MODEL_NAME
        device = "cuda" if torch.cuda.is_available() else "cpu"

        try:
            TextEmbeddingAPI._shared_model = SentenceTransformer(
                str(model_path), device=device
            )
        except Exception as e:
            raise RuntimeError(
                f"Failed to load embedding model from '{model_path}': {e}"
            )
