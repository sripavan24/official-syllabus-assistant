import logging
import re

from langchain_core.documents import Document as LangChainDocument

from syllabus.services.vector_store import search_documents

logger = logging.getLogger(__name__)

_FOLLOW_UP_PREFIXES = (
    "and ",
    "how about ",
    "what about ",
    "what does it ",
    "what is it ",
    "what are they ",
    "explain that",
    "explain this",
    "tell me more",
    "give an example of it",
    "give an example of that",
    "compare these",
)
_FOLLOW_UP_REFERENCE_PATTERN = re.compile(
    r"\b(?:it|that|they|them|this|these|those|its|their)\b", re.IGNORECASE
)
_CONTEXTUAL_FOLLOW_UP_PREFIXES = ("and ", "how about ", "what about ")


def is_follow_up_question(
    question: str, history: list[tuple[str, str]] | None = None
) -> bool:
    """Detect an anaphoric continuation only when a prior user topic exists."""
    if not history or not any(role == "user" and content.strip() for role, content in history):
        return False
    lowered_question = question.strip().casefold()
    if not lowered_question:
        return False
    if lowered_question.startswith(_CONTEXTUAL_FOLLOW_UP_PREFIXES):
        return True
    return lowered_question.startswith(_FOLLOW_UP_PREFIXES) and bool(
        _FOLLOW_UP_REFERENCE_PATTERN.search(lowered_question)
    )


def build_retrieval_query(
    question: str, history: list[tuple[str, str]] | None = None
) -> str:
    normalized_question = question.strip()
    follow_up = is_follow_up_question(normalized_question, history)
    logger.debug(
        "RAG follow-up detection: question=%r is_follow_up=%s history_messages=%d",
        normalized_question,
        follow_up,
        len(history or []),
    )
    if not follow_up:
        return normalized_question

    previous_user_questions = [
        content for role, content in history if role == "user" and content.strip()
    ]
    if not previous_user_questions:
        return normalized_question
    retrieval_query = f"{previous_user_questions[-1]}\n{normalized_question}"
    logger.debug("RAG follow-up retrieval query: %r", retrieval_query)
    return retrieval_query


def retrieve_context(
    query: str, *, document_id: str | None = None, limit: int = 5
) -> list[tuple[LangChainDocument, float]]:
    return search_documents(query, document_id=document_id, limit=limit)


def format_sources(
    results: list[tuple[LangChainDocument, float]],
) -> list[dict[str, object]]:
    sources: list[dict[str, object]] = []
    seen: set[tuple[str, int]] = set()
    for document, distance in results:
        metadata = document.metadata
        source_key = (str(metadata["document_id"]), int(metadata["page_number"]))
        if source_key in seen:
            continue
        seen.add(source_key)
        sources.append(
            {
                "document_id": source_key[0],
                "document_name": metadata["filename"],
                "page_number": source_key[1],
                "retrieval_distance": float(distance),
            }
        )
    return sources
