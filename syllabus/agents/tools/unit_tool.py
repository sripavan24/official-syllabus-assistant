import json

from django.core.exceptions import ValidationError
from django.db.models import Q
from langchain_core.tools import tool

from syllabus.models import Document, DocumentChunk


@tool
def get_unit_details(
    subject: str, unit: str, document_id: str | None = None
) -> str:
    """Find syllabus text mentioning a specific subject and unit."""
    if not subject.strip() or not unit.strip():
        return json.dumps({"error": "Both subject and unit are required."})
    subject = subject.strip()
    unit = unit.strip()
    documents = Document.objects.filter(
        processing_status=Document.ProcessingStatus.READY
    )
    if document_id:
        try:
            documents = documents.filter(id=document_id)
            if not documents.exists():
                return json.dumps({"error": "The requested ready syllabus was not found."})
        except (ValidationError, ValueError):
            return json.dumps({"error": "The requested ready syllabus was not found."})

    unit_matches = DocumentChunk.objects.filter(document__in=documents).filter(
        Q(content__icontains=unit)
    )
    unit_matches = unit_matches.filter(content__icontains=subject)

    matches = [
        {
            "text": chunk.content,
            "document_id": str(chunk.document_id),
            "document_name": chunk.document.filename,
            "page_number": chunk.page_number,
        }
        for chunk in unit_matches[:10]
    ]
    sources = list(
        {
            (match["document_id"], match["page_number"]): {
                "document_id": match["document_id"],
                "document_name": match["document_name"],
                "page_number": match["page_number"],
            }
            for match in matches
        }.values()
    )
    return json.dumps({"matches": matches, "sources": sources})
