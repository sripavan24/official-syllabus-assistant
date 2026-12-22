import logging

from langchain_ollama import OllamaEmbeddings
from django.conf import settings

logger = logging.getLogger(__name__)


def get_embeddings() -> OllamaEmbeddings:
    logger.debug(
        "RAG embedding client created: model=%s base_url=%s",
        settings.OLLAMA_EMBEDDING_MODEL,
        settings.OLLAMA_BASE_URL,
    )
    return OllamaEmbeddings(
        model=settings.OLLAMA_EMBEDDING_MODEL,
        base_url=settings.OLLAMA_BASE_URL,
    )
