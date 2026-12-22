import json
import re

from django.db.models import QuerySet
from django.core.exceptions import ValidationError
from langchain_core.tools import tool

from syllabus.models import Document, DocumentChunk

_SUBJECT_LABEL = re.compile(
    r"^\s*(?:subject|course|paper)\s*(?:name|title)?\s*[:\-]\s*(.+?)\s*$",
    re.IGNORECASE,
)


def extract_subjects(chunks: QuerySet[DocumentChunk]) -> list[dict[str, object]]:
    subjects: dict[str, dict[str, object]] = {}
    for chunk in chunks:
        for line in chunk.content.splitlines():
            match = _SUBJECT_LABEL.match(line)
            if match:
                name = match.group(1).strip(" .:-")
                if name:
                    subjects.setdefault(
                        name.casefold(),
                        {
                            "name": name,
                            "document_id": str(chunk.document_id),
                            "document_name": chunk.document.filename,
                            "page_number": chunk.page_number,
                        },
                    )
    return list(subjects.values())


@tool
def get_subject_list(document_id: str | None = None) -> str:
    """Find explicitly labeled subject or course names in ready uploaded syllabi."""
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

    subjects = [
        subject
        for document in documents
        for subject in extract_subjects(document.chunks.all())
    ]
    return json.dumps(
        {
            "document_id": document_id,
            "subjects": subjects,
            "sources": [
                {
                    "document_id": subject["document_id"],
                    "document_name": subject["document_name"],
                    "page_number": subject["page_number"],
                }
                for subject in subjects
            ],
            "note": (
                "Only explicitly labeled subject/course names are listed."
                if subjects
                else "No explicitly labeled subject/course names were found."
            ),
        }
    )
