import json

from langchain_core.tools import tool

from syllabus.rag.retriever import format_sources, retrieve_context


@tool
def search_syllabus(query: str, document_id: str | None = None) -> str:
    """Search uploaded syllabus documents for evidence relevant to a question."""
    if not query.strip():
        return json.dumps({"error": "A non-empty search query is required."})
    results = retrieve_context(query, document_id=document_id, limit=5)
    return json.dumps(
        {
            "matches": [
                {
                    "text": document.page_content,
                    "document_id": document.metadata["document_id"],
                    "filename": document.metadata["filename"],
                    "page_number": document.metadata["page_number"],
                    "retrieval_distance": float(distance),
                }
                for document, distance in results
            ],
            "sources": format_sources(results),
        }
    )
