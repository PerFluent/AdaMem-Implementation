from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, List, Optional, Sequence

from openai import OpenAI


@dataclass(slots=True)
class EmbeddingBackendConfig:
    backend: str = "api"
    api_model: str = "text-embedding-3-small"
    api_base_url: Optional[str] = None
    api_key: Optional[str] = None
    local_model: str = "sentence-transformers/all-MiniLM-L6-v2"


@dataclass(slots=True)
class ClusteringBackendConfig:
    backend: str = "similarity"
    min_topic_size: int = 2
    use_hdbscan: bool = True


@dataclass(slots=True)
class SemanticToolkitConfig:
    embedding: EmbeddingBackendConfig
    clustering: ClusteringBackendConfig


class SemanticToolkit:
    """Semantic helpers driven entirely by explicit config.

    No automatic fallback is performed. If the configured backend is unavailable,
    an error is raised so deployment behavior remains predictable.
    """

    def __init__(self, config: SemanticToolkitConfig):
        self.config = config
        self._sentence_model = None
        self._bertopic_cls = None
        self._openai_client = None

    def embed_texts(self, texts: Sequence[str]) -> List[List[float]]:
        text_list = [text for text in texts if text]
        if not text_list:
            return []

        backend = self.config.embedding.backend
        if backend == "api":
            client = self._get_openai_client()
            response = client.embeddings.create(
                model=self.config.embedding.api_model,
                input=list(text_list),
            )
            return [list(item.embedding) for item in response.data]

        if backend == "local":
            model = self._get_sentence_model()
            vectors = model.encode(list(text_list), normalize_embeddings=True)
            return [list(vector) for vector in vectors]

        if backend == "mem0":
            raise ValueError("SemanticToolkit does not manage mem0 embeddings directly. Use Mem0EmbeddingAdapter with backend=mem0.")

        raise ValueError(f"Unsupported embedding backend: {backend}")

    def cluster_documents(
        self,
        documents: Sequence[str],
        *,
        embeddings: Optional[Sequence[Sequence[float]]] = None,
    ) -> Optional[List[int]]:
        if len(documents) < 2:
            return None

        backend = self.config.clustering.backend
        if backend == "similarity":
            return None

        if backend != "bertopic_local":
            raise ValueError(f"Unsupported clustering backend: {backend}")

        bertopic_cls = self._get_bertopic_cls()
        topic_model = bertopic_cls(
            min_topic_size=self.config.clustering.min_topic_size,
            calculate_probabilities=False,
            verbose=False,
        )
        topics, _ = topic_model.fit_transform(list(documents), embeddings=list(embeddings) if embeddings else None)
        return [int(topic) for topic in topics]

    def _get_openai_client(self) -> OpenAI:
        if self._openai_client is not None:
            return self._openai_client
        api_key = self.config.embedding.api_key
        if not api_key:
            raise ValueError("Embedding backend is 'api' but embedding.api_key is missing in YAML config.")
        base_url = self.config.embedding.api_base_url
        self._openai_client = OpenAI(api_key=api_key, base_url=base_url)
        return self._openai_client

    def _get_sentence_model(self):
        if self._sentence_model is not None:
            return self._sentence_model
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError("sentence-transformers is required for embedding.backend=local.") from exc
        self._sentence_model = SentenceTransformer(self.config.embedding.local_model)
        return self._sentence_model

    def _get_bertopic_cls(self):
        if self._bertopic_cls is not None:
            return self._bertopic_cls
        try:
            from bertopic import BERTopic
        except ImportError as exc:
            raise ImportError("BERTopic is required for clustering.backend=bertopic_local.") from exc
        self._bertopic_cls = BERTopic
        return self._bertopic_cls


class Mem0EmbeddingAdapter:
    """Embedding adapter with explicit backend selection and no implicit fallback."""

    def __init__(self, mem0_memory: Any, semantic_toolkit: Optional[SemanticToolkit] = None):
        self.mem0_memory = mem0_memory
        self.semantic_toolkit = semantic_toolkit

    def embed_texts(self, texts: Iterable[str]) -> List[List[float]]:
        text_list = [text for text in texts if text]
        if not text_list:
            return []

        if self.semantic_toolkit is None:
            raise ValueError("Semantic toolkit config is required. Do not omit semantic_toolkit from YAML config.")

        if self.semantic_toolkit is not None:
            backend = self.semantic_toolkit.config.embedding.backend
            if backend in {"api", "local"}:
                return self.semantic_toolkit.embed_texts(text_list)
            if backend == "mem0":
                return self._embed_with_mem0(text_list)
            raise ValueError(f"Unsupported embedding backend: {backend}")
        raise ValueError("Semantic toolkit config is required. Do not omit semantic_toolkit from YAML config.")

    def _embed_with_mem0(self, texts: Sequence[str]) -> List[List[float]]:
        if not hasattr(self.mem0_memory, "embedding_model"):
            raise ValueError("Embedding backend is 'mem0' but mem0 memory has no embedding_model.")
        vectors: List[List[float]] = []
        for text in texts:
            vector = self.mem0_memory.embedding_model.embed(text, "search")
            vectors.append(list(vector or []))
        return vectors
