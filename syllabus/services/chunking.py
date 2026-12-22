from langchain_core.documents import Document as LangChainDocument
from langchain_text_splitters import RecursiveCharacterTextSplitter

from syllabus.services.pdf_processor import ExtractedPage

_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    add_start_index=True,
)


def chunk_pages(
    pages: list[ExtractedPage], *, document_id: str, filename: str
) -> list[LangChainDocument]:
    chunks: list[LangChainDocument] = []
    for page in pages:
        if not page.text:
            continue
        page_chunks = _splitter.create_documents(
            [page.text],
            metadatas=[
                {
                    "document_id": document_id,
                    "filename": filename,
                    "page_number": page.page_number,
                }
            ],
        )
        for chunk_index, chunk in enumerate(page_chunks):
            chunk_id = f"{document_id}:{page.page_number}:{chunk_index}"
            chunk.metadata["chunk_id"] = chunk_id
            chunks.append(chunk)
    return chunks
