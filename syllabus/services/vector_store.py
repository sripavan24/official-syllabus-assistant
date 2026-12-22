import hashlib
import hmac
import json
import logging
import os
import re
import threading
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from django.conf import settings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document as LangChainDocument

from syllabus.models import Document, DocumentChunk
from syllabus.services.embedding import get_embeddings

logger = logging.getLogger(__name__)

_INDEX_NAME = "syllabus"
_MANIFEST_NAME = "manifest.json"
_lock = threading.RLock()
_vector_store: FAISS | None = None
_QUERY_STOP_WORDS = {
    "a", "an", "and", "are", "can", "do", "does", "for", "how", "i", "in",
    "is", "of", "the", "to", "what", "which", "with", "who", "when", "where",
    "why", "explain", "tell", "me", "about", "please",
}


class VectorIndexError(RuntimeError):
    """Raised if the local index is missing, untrusted, or unreadable."""


def _index_paths() -> tuple[Path, Path, Path]:
    root = Path(settings.FAISS_INDEX_DIR).resolve()
    base = Path(settings.BASE_DIR).resolve()
    if os.path.commonpath((str(root), str(base))) != str(base):
        raise VectorIndexError("FAISS_INDEX_DIR must be inside the project directory.")
    return (
        root / f"{_INDEX_NAME}.faiss",
        root / f"{_INDEX_NAME}.pkl",
        root / _MANIFEST_NAME,
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as index_file:
        for block in iter(lambda: index_file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _manifest_signature(index_hash: str, docstore_hash: str) -> str:
    payload = json.dumps(
        {
            "embedding_model": settings.OLLAMA_EMBEDDING_MODEL,
            "index_sha256": index_hash,
            "docstore_sha256": docstore_hash,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hmac.new(
        settings.SECRET_KEY.encode("utf-8"), payload, hashlib.sha256
    ).hexdigest()


def _legacy_manifest_signature(index_hash: str, docstore_hash: str) -> str:
    payload = json.dumps(
        {"index_sha256": index_hash, "docstore_sha256": docstore_hash},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hmac.new(
        settings.SECRET_KEY.encode("utf-8"), payload, hashlib.sha256
    ).hexdigest()


def _write_manifest(index_file: Path, docstore_file: Path, manifest_file: Path) -> None:
    index_hash = _sha256(index_file)
    docstore_hash = _sha256(docstore_file)
    manifest = {
        "embedding_model": settings.OLLAMA_EMBEDDING_MODEL,
        "index_sha256": index_hash,
        "docstore_sha256": docstore_hash,
        "signature": _manifest_signature(index_hash, docstore_hash),
    }
    temporary_path = manifest_file.with_suffix(".tmp")
    temporary_path.write_text(json.dumps(manifest), encoding="utf-8")
    os.replace(temporary_path, manifest_file)


def _verify_local_index(
    index_file: Path, docstore_file: Path, manifest_file: Path
) -> bool:
    try:
        manifest: dict[str, Any] = json.loads(manifest_file.read_text(encoding="utf-8"))
        index_hash = _sha256(index_file)
        docstore_hash = _sha256(docstore_file)
    except (OSError, ValueError, TypeError) as exc:
        raise VectorIndexError("The local FAISS index is incomplete or unreadable.") from exc

    if not isinstance(manifest, dict):
        raise VectorIndexError("The local FAISS index manifest is invalid.")
    expected_signature = _manifest_signature(index_hash, docstore_hash)
    is_legacy_manifest = "embedding_model" not in manifest
    legacy_signature_is_valid = hmac.compare_digest(
        str(manifest.get("signature", "")),
        _legacy_manifest_signature(index_hash, docstore_hash),
    )
    if (
        (not is_legacy_manifest and manifest.get("embedding_model") != settings.OLLAMA_EMBEDDING_MODEL)
        or
        manifest.get("index_sha256") != index_hash
        or manifest.get("docstore_sha256") != docstore_hash
        or not (
            hmac.compare_digest(str(manifest.get("signature", "")), expected_signature)
            or (is_legacy_manifest and legacy_signature_is_valid)
        )
    ):
        if manifest.get("embedding_model") != settings.OLLAMA_EMBEDDING_MODEL:
            raise VectorIndexError(
                "The local FAISS index was built with a different embedding model. "
                "Re-upload or reindex the syllabus documents."
            )
        raise VectorIndexError(
            "The local FAISS index failed integrity verification; it was not loaded."
        )
    return is_legacy_manifest


def _rebuild_index_from_database(root: Path) -> FAISS | None:
    """Safely rebuild a legacy index from persisted ready document chunks."""
    chunks = list(
        DocumentChunk.objects.filter(
            document__processing_status=Document.ProcessingStatus.READY
        ).select_related("document")
    )
    if not chunks:
        return None
    documents = [
        LangChainDocument(
            page_content=chunk.content,
            metadata={
                "chunk_id": chunk.id,
                "document_id": str(chunk.document_id),
                "filename": chunk.document.filename,
                "page_number": chunk.page_number,
            },
        )
        for chunk in chunks
    ]
    logger.info(
        "Rebuilding FAISS index from %d persisted chunks for embedding model %s.",
        len(documents),
        settings.OLLAMA_EMBEDDING_MODEL,
    )
    store = FAISS.from_documents(
        documents,
        get_embeddings(),
        ids=[document.metadata["chunk_id"] for document in documents],
    )
    store.save_local(str(root), index_name=_INDEX_NAME)
    index_file, docstore_file, manifest_file = _index_paths()
    _write_manifest(index_file, docstore_file, manifest_file)
    return store


def rebuild_vector_store_from_database() -> int:
    """Re-embed ready persisted chunks and atomically replace the local index."""
    global _vector_store
    with _lock:
        index_file, _docstore_file, _manifest_file = _index_paths()
        index_file.parent.mkdir(parents=True, exist_ok=True)
        rebuilt_store = _rebuild_index_from_database(index_file.parent)
        _vector_store = rebuilt_store
        if rebuilt_store is None:
            return 0
        return len(rebuilt_store.index_to_docstore_id)


def get_vector_store() -> FAISS | None:
    global _vector_store
    with _lock:
        if _vector_store is not None:
            logger.debug("RAG FAISS index cache reused; query embeddings are never cached.")
            return _vector_store

        index_file, docstore_file, manifest_file = _index_paths()
        root = index_file.parent
        root.mkdir(parents=True, exist_ok=True)
        present = [path.exists() for path in (index_file, docstore_file, manifest_file)]
        if not any(present):
            return None
        if not all(present):
            raise VectorIndexError("The local FAISS index is incomplete.")

        needs_metadata_rebuild = _verify_local_index(
            index_file, docstore_file, manifest_file
        )
        try:
            if needs_metadata_rebuild:
                _vector_store = _rebuild_index_from_database(root)
            else:
                _vector_store = FAISS.load_local(
                    str(root),
                    get_embeddings(),
                    index_name=_INDEX_NAME,
                    allow_dangerous_deserialization=True,
                )
            if _vector_store is None:
                return None
            logger.debug("RAG FAISS index loaded from %s", root)
        except Exception as exc:
            raise VectorIndexError("The verified local FAISS index could not be loaded.") from exc
        return _vector_store


def add_documents(documents: list[LangChainDocument]) -> None:
    global _vector_store
    if not documents:
        raise ValueError("At least one text chunk is required to build the index.")
    with _lock:
        store = get_vector_store()
        if store is None:
            store = FAISS.from_documents(
                documents,
                get_embeddings(),
                ids=[doc.metadata["chunk_id"] for doc in documents],
            )
            _vector_store = store
        else:
            new_documents: list[LangChainDocument] = []
            new_ids: list[str] = []
            for document in documents:
                chunk_id = str(document.metadata["chunk_id"])
                if isinstance(store.docstore.search(chunk_id), LangChainDocument):
                    continue
                new_documents.append(document)
                new_ids.append(chunk_id)
            if not new_documents:
                return
            store.add_documents(new_documents, ids=new_ids)

        index_file, docstore_file, manifest_file = _index_paths()
        index_file.parent.mkdir(parents=True, exist_ok=True)
        store.save_local(str(index_file.parent), index_name=_INDEX_NAME)
        _write_manifest(index_file, docstore_file, manifest_file)


def _question_terms(query: str) -> set[str]:
    """Extract generic, non-stop-word terms used for relevance validation."""
    return {
        word
        for word in re.findall(r"[a-z0-9]+", query.casefold())
        if word not in _QUERY_STOP_WORDS and len(word) > 2
    }


def _acronym_tokens(query: str) -> set[str]:
    """Return short acronym candidates; expansion must be document-evidenced."""
    return {
        token.casefold()
        for token in re.findall(r"\b[A-Za-z]{2,5}\b", query)
        if token.casefold() not in _QUERY_STOP_WORDS
        and (token.isupper() or len(token) <= 3)
    }


def _uppercase_acronym_tokens(query: str) -> set[str]:
    return {
        token.casefold()
        for token in re.findall(r"\b[A-Za-z]{2,5}\b", query)
        if token.casefold() not in _QUERY_STOP_WORDS and token.isupper()
    }


def _document_acronyms(document_id: str | None, query: str) -> dict[str, str]:
    """Derive high-confidence acronym expansions from ready uploaded text."""
    requested = _acronym_tokens(query)
    if not requested:
        return {}

    chunks = DocumentChunk.objects.filter(
        document__processing_status=Document.ProcessingStatus.READY
    )
    if document_id:
        chunks = chunks.filter(document_id=document_id)

    candidates: dict[str, Counter[str]] = {token: Counter() for token in requested}
    for content in chunks.values_list("content", flat=True).iterator():
        words = re.findall(r"[A-Za-z]+", content)
        for length in range(2, 6):
            for start in range(len(words) - length + 1):
                phrase_words = words[start : start + length]
                if not all(word[:1].isupper() for word in phrase_words):
                    continue
                acronym = "".join(word[0] for word in phrase_words).casefold()
                if acronym in candidates:
                    candidates[acronym][" ".join(phrase_words).casefold()] += 1

    expansions: dict[str, str] = {}
    for acronym, matches in candidates.items():
        if matches:
            phrase, occurrences = matches.most_common(1)[0]
            # Repeated title-cased occurrences are strong evidence that this is
            # an abbreviation defined by the uploaded document, not a guess.
            if occurrences >= 2 and (
                not document_id or _has_explicit_acronym_definition(
                    chunks, phrase, acronym
                )
            ):
                expansions[acronym] = phrase
    return expansions


def _has_explicit_acronym_definition(
    chunks, phrase: str, acronym: str
) -> bool:
    """Require `Phrase (ABC)` evidence before expanding inside one document."""
    phrase_pattern = r"\s+".join(re.escape(word) for word in phrase.split())
    abbreviation_pattern = re.escape(acronym)
    pattern = re.compile(
        rf"(?:\b{phrase_pattern}\b\s*\(\s*{abbreviation_pattern}\s*\)"
        rf"|\b{abbreviation_pattern}\b\s*\(\s*{phrase_pattern}\s*\))",
        re.IGNORECASE,
    )
    return any(
        pattern.search(content)
        for content in chunks.values_list("content", flat=True).iterator()
    )


def _correct_query_spelling(query: str, document_id: str | None) -> tuple[str, dict[str, str]]:
    """Correct a typo only if a close technical phrase is in the documents.

    Individual-word correction is intentionally avoided: a document can contain
    many unrelated words that happen to be edit-distance neighbours.
    """
    raw_terms = [
        word
        for word in re.findall(r"[A-Za-z0-9]+", query.casefold())
        if word not in _QUERY_STOP_WORDS and len(word) > 2
    ]
    if len(raw_terms) < 2:
        return query, {}

    query_phrase = " ".join(raw_terms)
    phrase_candidates: set[str] = set()
    chunks = DocumentChunk.objects.filter(
        document__processing_status=Document.ProcessingStatus.READY
    )
    if document_id:
        chunks = chunks.filter(document_id=document_id)
    for content in chunks.values_list("content", flat=True).iterator():
        words = [word.casefold() for word in re.findall(r"[A-Za-z]{3,}", content)]
        for phrase_length in (2, 3, 4):
            for start in range(len(words) - phrase_length + 1):
                candidate_words = words[start : start + phrase_length]
                # An exact anchor word makes the correction document-specific
                # and avoids rewriting an unrelated question.
                if not set(candidate_words).intersection(raw_terms):
                    continue
                phrase_candidates.add(" ".join(candidate_words))

    if not phrase_candidates:
        return query, {}
    best_phrase = max(
        phrase_candidates,
        key=lambda candidate: SequenceMatcher(None, query_phrase, candidate).ratio(),
    )
    ratio = SequenceMatcher(None, query_phrase, best_phrase).ratio()
    if ratio < 0.75 or best_phrase == query_phrase:
        return query, {}

    corrected = query
    for term in raw_terms:
        corrected = re.sub(rf"\b{re.escape(term)}\b", "", corrected, flags=re.IGNORECASE)
    corrected = re.sub(r"\s+", " ", f"{corrected.strip()} {best_phrase}").strip()
    corrected = re.sub(r"\s+[?.!,;:]+", "", corrected)
    return corrected, {query_phrase: best_phrase}


def normalize_query(
    query: str, *, acronym_expansions: dict[str, str] | None = None
) -> str:
    """Expand only acronym meanings that are evidenced in the uploaded text."""
    normalized = query.strip()
    for acronym, expansion in (acronym_expansions or {}).items():
        normalized = re.sub(
            rf"\b{re.escape(acronym)}\b",
            expansion,
            normalized,
            flags=re.IGNORECASE,
        )
    return normalized


def _matched_terms(document: LangChainDocument, terms: set[str]) -> set[str]:
    tokens = re.findall(r"[a-z0-9]+", document.page_content.casefold())
    token_set = set(tokens)
    joined_tokens = {
        "".join(tokens[start : start + width])
        for width in (2, 3)
        for start in range(len(tokens) - width + 1)
    }
    matched: set[str] = set()
    for term in terms:
        variants = {term}
        if term.endswith("ies") and len(term) > 4:
            variants.add(f"{term[:-3]}y")
        if term.endswith("es") and len(term) > 4:
            variants.add(term[:-2])
        elif term.endswith("s") and len(term) > 3:
            variants.add(term[:-1])
        if term.endswith("ed") and len(term) > 4:
            variants.add(term[:-2])
        if term.endswith("ing") and len(term) > 5:
            variants.add(term[:-3])
        if variants.intersection(token_set | joined_tokens):
            matched.add(term)
    return matched


def _has_sufficient_term_coverage(matched_terms: set[str], query_terms: set[str]) -> bool:
    if not query_terms:
        return False
    if len(query_terms) < 3:
        return bool(matched_terms)
    return len(matched_terms) / len(query_terms) >= 2 / 3


def prepare_retrieval_query(query: str, document_id: str | None = None) -> str | None:
    """Return a document-evidenced query interpretation, or None if unsafe."""
    requested_acronyms = _acronym_tokens(query)
    uppercase_acronyms = _uppercase_acronym_tokens(query)
    acronym_expansions = _document_acronyms(document_id, query)
    unresolved_acronyms = uppercase_acronyms.difference(acronym_expansions)
    if unresolved_acronyms:
        logger.debug(
            "RAG query interpretation rejected: raw_query=%r unresolved_document_acronyms=%s",
            query,
            sorted(unresolved_acronyms),
        )
        return None
    normalized_query = normalize_query(query, acronym_expansions=acronym_expansions)
    corrected_query, spelling_corrections = _correct_query_spelling(
        normalized_query, document_id
    )
    if not _question_terms(corrected_query):
        logger.debug(
            "RAG query interpretation rejected: raw_query=%r reason=no-evidenced-query-terms",
            query,
        )
        return None
    logger.debug(
        "RAG query interpretation: raw_query=%r interpreted_query=%r acronym_expansions=%s spelling_corrections=%s",
        query,
        corrected_query,
        acronym_expansions,
        spelling_corrections,
    )
    return corrected_query


def _embed_query(query: str) -> list[float]:
    """Generate a new Ollama embedding for every normalized user question."""
    try:
        logger.debug("RAG embedding current query: %r", query)
        embedding = get_embeddings().embed_query(query)
        fingerprint = hashlib.sha256(
            json.dumps(embedding, separators=(",", ":")).encode("utf-8")
        ).hexdigest()[:12]
        logger.debug(
            "RAG embedding generated: dimensions=%d fingerprint=%s",
            len(embedding),
            fingerprint,
        )
        return embedding
    except Exception as exc:
        raise VectorIndexError("Ollama could not embed the syllabus question.") from exc


def _rank_results(
    query_terms: set[str], results: list[tuple[LangChainDocument, float]]
) -> list[tuple[LangChainDocument, float]]:
    """Combine FAISS distance with generic direct term coverage."""
    if not query_terms:
        return results

    def relevance(item: tuple[LangChainDocument, float]) -> tuple[float, float]:
        document, distance = item
        lexical_coverage = len(_matched_terms(document, query_terms)) / len(query_terms)
        # FAISS distance remains the main signal; lexical coverage promotes a
        # passage that explicitly discusses every concept in a multi-part question.
        hybrid_score = -float(distance) + (0.35 * lexical_coverage)
        return hybrid_score, -float(distance)

    return sorted(results, key=relevance, reverse=True)


def _distinct_page_results(
    results: list[tuple[LangChainDocument, float]], limit: int
) -> list[tuple[LangChainDocument, float]]:
    """Keep one strongest chunk per document page for a varied LLM context."""
    selected: list[tuple[LangChainDocument, float]] = []
    seen_pages: set[tuple[str, int]] = set()
    for document, distance in results:
        page_key = (
            str(document.metadata["document_id"]),
            int(document.metadata["page_number"]),
        )
        if page_key in seen_pages:
            continue
        seen_pages.add(page_key)
        selected.append((document, distance))
        if len(selected) == limit:
            break
    return selected


def search_documents(
    query: str, *, document_id: str | None = None, limit: int = 5
) -> list[tuple[LangChainDocument, float]]:
    normalized_query = prepare_retrieval_query(query, document_id)
    if normalized_query is None:
        return []
    query_terms = _question_terms(normalized_query)
    logger.debug(
        "RAG retrieval request: raw_query=%r normalized_query=%r document_id=%s limit=%d query_terms=%s",
        query,
        normalized_query,
        document_id or "all-ready-documents",
        limit,
        sorted(query_terms),
    )
    store = get_vector_store()
    if store is None:
        return []
    if document_id:
        filters = {"document_id": document_id}
    else:
        ready_document_ids = list(
            Document.objects.filter(
                processing_status=Document.ProcessingStatus.READY
            ).values_list("id", flat=True)
        )
        if not ready_document_ids:
            return []
        filters = {"document_id": {"$in": [str(item) for item in ready_document_ids]}}
    candidate_limit = max(limit * 4, 20)
    try:
        query_embedding = _embed_query(normalized_query)
        results = store.similarity_search_with_score_by_vector(
            query_embedding,
            k=candidate_limit,
            filter=filters,
            fetch_k=max(candidate_limit * 10, 100),
        )
    except Exception as exc:
        raise VectorIndexError("FAISS could not complete the syllabus search.") from exc
    eligible_results: list[tuple[LangChainDocument, float]] = []
    for document, score in results:
        matched_terms = _matched_terms(document, query_terms)
        has_coverage = _has_sufficient_term_coverage(matched_terms, query_terms)
        distance_cutoff = (
            settings.RAG_MAX_LEXICAL_RETRIEVAL_DISTANCE
            if has_coverage
            else settings.RAG_MAX_RETRIEVAL_DISTANCE
        )
        if score > distance_cutoff:
            logger.debug(
                "RAG candidate rejected: chunk_id=%s page=%s score=%.6f cutoff=%.6f reason=distance-above-cutoff",
                document.metadata.get("chunk_id"),
                document.metadata.get("page_number"),
                score,
                distance_cutoff,
            )
            continue
        if not has_coverage:
            logger.debug(
                "RAG candidate rejected: chunk_id=%s page=%s score=%.6f matched_terms=%s reason=insufficient-query-term-coverage",
                document.metadata.get("chunk_id"),
                document.metadata.get("page_number"),
                score,
                sorted(matched_terms),
            )
            continue
        logger.debug(
            "RAG candidate accepted: chunk_id=%s page=%s score=%.6f matched_terms=%s",
            document.metadata.get("chunk_id"),
            document.metadata.get("page_number"),
            score,
            sorted(matched_terms),
        )
        eligible_results.append((document, score))
    selected_results = _distinct_page_results(
        _rank_results(query_terms, eligible_results), limit
    )
    logger.debug(
        "RAG FAISS results: candidates=%d eligible=%d selected=%s",
        len(results),
        len(eligible_results),
        [
            {
                "chunk_id": document.metadata.get("chunk_id"),
                "page": document.metadata.get("page_number"),
                "score": round(float(score), 6),
                "text": document.page_content[:180].replace("\n", " "),
            }
            for document, score in selected_results
        ],
    )
    return selected_results


def reset_vector_store_cache() -> None:
    global _vector_store
    with _lock:
        _vector_store = None
