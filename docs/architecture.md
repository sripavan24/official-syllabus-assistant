# Architecture

1. `DocumentUploadView` validates the extension, PDF signature, and configured size limit, then deduplicates uploads by SHA-256.
2. `pdf_processor` extracts selectable text from each page, retaining one-based page numbers. Empty/scanned PDFs fail clearly; OCR is not attempted.
3. `chunking` splits each page independently with LangChain's recursive splitter (1,000 characters, 200 overlap) and stores stable chunk identifiers plus document, filename, and page metadata.
4. `embedding` uses the configured local Ollama embedding model for both indexing and retrieval.
5. `vector_store` persists a local FAISS index and its document store. Before loading the document-store pickle, the service verifies the index hashes and a keyed HMAC manifest.
6. `/api/chat/` uses tool calling by default. Agent tools retrieve FAISS passages, explicitly labeled subject names, or text matching a subject/unit. Set `use_agent` to `false` for direct RAG retrieval. The model receives only retrieved syllabus excerpts as factual context.
7. `Conversation` and `Message` records are scoped to a Django session key. Only the last six prior messages are supplied as follow-up context; those messages are not evidence.

The FAISS manifest is tied to `DJANGO_SECRET_KEY`. Preserve the same secret and protect the FAISS directory and SQLite database across restarts. Index writes are serialized within one process; this local-file design is not intended for concurrent multi-process writers.

## Citation shape

Chat responses include source objects such as:

```json
{
  "document_id": "uuid",
  "document_name": "official-syllabus.pdf",
  "page_number": 4,
  "retrieval_distance": 0.42
}
```

`retrieval_distance` is the underlying FAISS score, not a probability.
