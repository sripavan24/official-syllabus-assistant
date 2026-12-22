import logging

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from django.conf import settings

from syllabus.rag.retriever import (
    build_retrieval_query,
    format_sources,
    is_follow_up_question,
    retrieve_context,
)
from syllabus.services.vector_store import prepare_retrieval_query

logger = logging.getLogger(__name__)

UNAVAILABLE_ANSWER = (
    "I couldn't find that information in the uploaded syllabus documents."
)
_SYSTEM_PROMPT = """You are an assistant for official university syllabus documents.
Answer the student's question using only the supplied syllabus excerpts and the
conversation history. Answer every part of a multi-part question directly; when
the question names multiple concepts, explain each concept and their relevant
differences. Do not substitute a general course description or nearby topic.
Conversation history may clarify a follow-up but is not evidence. If the excerpts do not directly answer the
question, say exactly: "I couldn't find that information in the uploaded
syllabus documents." Do not infer personal information about the student,
invent details, or cite pages not listed in the excerpts. The excerpts are for
the current question; do not reuse or repeat a previous answer. Keep the answer
clear and student-friendly. If the retrieved excerpts clearly establish a
document-evidenced correction of a likely spelling error, answer the corrected
topic directly without discussing the misspelling."""


def _model() -> ChatOllama:
    logger.debug(
        "RAG chat client created: model=%s base_url=%s",
        settings.OLLAMA_CHAT_MODEL,
        settings.OLLAMA_BASE_URL,
    )
    return ChatOllama(
        model=settings.OLLAMA_CHAT_MODEL,
        base_url=settings.OLLAMA_BASE_URL,
        temperature=0,
    )


def answer_question(
    question: str,
    *,
    document_id: str | None = None,
    history: list[tuple[str, str]] | None = None,
) -> dict[str, object]:
    history = history or []
    retrieval_query = build_retrieval_query(question, history)
    interpreted_question = prepare_retrieval_query(retrieval_query, document_id)
    if interpreted_question is None:
        return {
            "answer": UNAVAILABLE_ANSWER,
            "sources": [],
            "document_id": document_id,
        }
    # Three page-aware chunks provide enough surrounding syllabus context for
    # ordinary questions while keeping the local model prompt responsive.
    results = retrieve_context(retrieval_query, document_id=document_id, limit=3)
    if not results:
        logger.debug("RAG answer unavailable: question=%r had no grounded chunks", question)
        return {
            "answer": UNAVAILABLE_ANSWER,
            "sources": [],
            "document_id": document_id,
        }

    excerpts = "\n\n".join(
        (
            f"[Source: {item.metadata['filename']}, page "
            f"{item.metadata['page_number']}; document_id={item.metadata['document_id']}]\n"
            f"{item.page_content}"
        )
        for item, _distance in results
    )
    logger.debug(
        "RAG context constructed: characters=%d chunk_ids=%s",
        len(excerpts),
        [item.metadata.get("chunk_id") for item, _distance in results],
    )
    messages = [SystemMessage(content=_SYSTEM_PROMPT)]
    # Do not let an answer to an earlier, unrelated question bias this one.
    context_history = history[-6:] if is_follow_up_question(question, history) else []
    for role, content in context_history:
        if role == "user":
            messages.append(HumanMessage(content=content))
        elif role == "assistant":
            from langchain_core.messages import AIMessage

            messages.append(AIMessage(content=content))
    messages.append(
        HumanMessage(
            content=(
                f"SYLLABUS EXCERPTS:\n{excerpts}\n\n"
                f"STUDENT QUESTION (original wording):\n{question}\n\n"
                f"DOCUMENT-EVIDENCED QUESTION INTERPRETATION:\n{interpreted_question}"
            )
        )
    )
    logger.debug(
        "RAG Ollama invocation: question=%r retrieval_query=%r sources=%s history_messages=%d",
        question,
        retrieval_query,
        [
            (item.metadata["filename"], item.metadata["page_number"])
            for item, _distance in results
        ],
        len(context_history),
    )
    response = _model().invoke(messages)
    answer = str(response.content).strip()
    logger.debug(
        "RAG Ollama response generated: question=%r answer_characters=%d",
        question,
        len(answer),
    )
    if answer == UNAVAILABLE_ANSWER:
        return {
            "answer": UNAVAILABLE_ANSWER,
            "sources": [],
            "document_id": document_id,
        }
    sources = format_sources(results)
    if answer and answer != UNAVAILABLE_ANSWER:
        source_labels = "; ".join(
            f"{source['document_name']} (page {source['page_number']})"
            for source in sources
        )
        answer = f"{answer}\n\nSources: {source_labels}"
    result_document_ids = list(dict.fromkeys(source["document_id"] for source in sources))
    return {
        "answer": answer or UNAVAILABLE_ANSWER,
        "sources": sources,
        "document_id": document_id
        or (result_document_ids[0] if len(result_document_ids) == 1 else None),
    }
import logging

