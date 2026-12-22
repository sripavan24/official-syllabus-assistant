import json

from django.conf import settings
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_ollama import ChatOllama

from syllabus.agents.tools.search_tool import search_syllabus
from syllabus.agents.tools.subject_tool import get_subject_list
from syllabus.agents.tools.unit_tool import get_unit_details
from syllabus.rag.chain import UNAVAILABLE_ANSWER, answer_question
from syllabus.rag.retriever import (
    build_retrieval_query,
    format_sources,
    is_follow_up_question,
    retrieve_context,
)

_TOOLS = [search_syllabus, get_subject_list, get_unit_details]
_TOOLS_BY_NAME = {tool.name: tool for tool in _TOOLS}
_AGENT_PROMPT = """You answer questions only from official syllabus documents.
Choose the most suitable syllabus tool before answering: search for general
questions, get the subject list for subject-list requests, and get unit details
for a specific subject/unit. Answer only what the student's question asks; do
not replace an unrelated or personal question with a course summary. Treat tool
results as the only evidence. If results do not directly answer the question,
say the information is unavailable in the uploaded syllabus. Do not invent
subjects, units, facts, or citations. Tool results may include retrieval
distances; they are not probabilities."""


def _model() -> ChatOllama:
    return ChatOllama(
        model=settings.OLLAMA_CHAT_MODEL,
        base_url=settings.OLLAMA_BASE_URL,
        temperature=0,
    )


def answer_with_agent(
    question: str,
    *,
    document_id: str | None = None,
    history: list[tuple[str, str]] | None = None,
) -> dict[str, object]:
    retrieval_query = build_retrieval_query(question, history)
    if not retrieve_context(retrieval_query, document_id=document_id):
        return {
            "answer": UNAVAILABLE_ANSWER,
            "sources": [],
            "document_id": document_id,
        }

    model = _model().bind_tools(_TOOLS)
    messages = [SystemMessage(content=_AGENT_PROMPT)]
    context_history = (
        (history or [])[-6:] if is_follow_up_question(question, history) else []
    )
    for role, content in context_history:
        if role == "user":
            messages.append(HumanMessage(content=content))
        elif role == "assistant":
            messages.append(AIMessage(content=content))
    messages.append(
        HumanMessage(
            content=(
                f"document_id={document_id or 'all ready documents'}\n"
                f"Recent user-question context (only to resolve follow-ups): "
                f"{retrieval_query if retrieval_query != question else 'none'}\n"
                f"Student question: {question}"
            )
        )
    )
    observations: list[dict[str, object]] = []
    for _ in range(4):
        response = model.invoke(messages)
        messages.append(response)
        if not response.tool_calls:
            if not observations:
                break
            has_evidence = any(
                bool(observation.get("matches")) or bool(observation.get("subjects"))
                for observation in observations
            )
            if not has_evidence:
                return answer_question(
                    question,
                    document_id=document_id,
                    history=history,
                )
            answer = str(response.content).strip() or UNAVAILABLE_ANSWER
            source_records = [
                source
                for observation in observations
                for source in observation.get("sources", [])
                if isinstance(source, dict)
            ]
            return {
                "answer": answer,
                "sources": _unique_sources(source_records),
                "document_id": document_id
                or _single_document_id(source_records),
            }

        for tool_call in response.tool_calls:
            tool_instance = _TOOLS_BY_NAME.get(tool_call["name"])
            if tool_instance is None:
                tool_output = json.dumps({"error": "Unknown syllabus tool."})
            else:
                arguments = dict(tool_call.get("args") or {})
                if document_id and "document_id" in tool_instance.args:
                    arguments["document_id"] = document_id
                try:
                    tool_output = str(tool_instance.invoke(arguments))
                except (TypeError, ValueError) as exc:
                    tool_output = json.dumps({"error": str(exc)})
            try:
                observation = json.loads(tool_output)
                if isinstance(observation, dict):
                    observations.append(observation)
            except json.JSONDecodeError:
                observations.append({"matches": []})
            messages.append(
                ToolMessage(content=tool_output, tool_call_id=tool_call["id"])
            )

    if not observations:
        return answer_question(
            question,
            document_id=document_id,
            history=history,
        )

    fallback_results = retrieve_context(question, document_id=document_id)
    fallback_sources = format_sources(fallback_results)
    return {
        "answer": UNAVAILABLE_ANSWER,
        "sources": fallback_sources,
        "document_id": document_id or _single_document_id(fallback_sources),
    }


def _unique_sources(sources: list[dict[str, object]]) -> list[dict[str, object]]:
    unique: dict[tuple[object, object], dict[str, object]] = {}
    for source in sources:
        key = (source.get("document_id"), source.get("page_number"))
        unique.setdefault(key, source)
    return list(unique.values())


def _single_document_id(sources: list[dict[str, object]]) -> str | None:
    document_ids = list(
        dict.fromkeys(str(source["document_id"]) for source in sources if "document_id" in source)
    )
    return document_ids[0] if len(document_ids) == 1 else None
