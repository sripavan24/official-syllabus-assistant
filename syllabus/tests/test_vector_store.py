import tempfile
import uuid
from pathlib import Path
from unittest.mock import Mock, patch

from django.conf import settings
from django.test import TestCase, override_settings
from langchain_core.documents import Document as LangChainDocument
from langchain_core.embeddings import Embeddings

from syllabus.models import Document
from syllabus.services.vector_store import (
    VectorIndexError,
    add_documents,
    reset_vector_store_cache,
    search_documents,
)


class FixedEmbeddings(Embeddings):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return [len(text) / 100, text.count("syllabus") / 10, 0.1]


class VectorStoreTests(TestCase):
    def setUp(self):
        reset_vector_store_cache()
        self.temp_directory = tempfile.TemporaryDirectory(dir=settings.BASE_DIR)
        self.settings_override = override_settings(
            FAISS_INDEX_DIR=Path(self.temp_directory.name)
        )
        self.settings_override.enable()
        self.embeddings_patch = patch(
            "syllabus.services.vector_store.get_embeddings",
            return_value=FixedEmbeddings(),
        )
        self.embeddings_patch.start()

    def tearDown(self):
        self.embeddings_patch.stop()
        reset_vector_store_cache()
        self.settings_override.disable()
        self.temp_directory.cleanup()

    def test_persists_and_filters_by_document_id(self):
        document_ids = [str(uuid.uuid4()), str(uuid.uuid4())]
        for index, document_id in enumerate(document_ids):
            Document.objects.create(
                id=document_id,
                filename=f"syllabus-{index}.pdf",
                file_path=f"syllabi/{document_id}.pdf",
                sha256=str(index) * 64,
                processing_status=Document.ProcessingStatus.READY,
            )
        chunks = [
            LangChainDocument(
                page_content=f"Unit {index + 1} official syllabus topics",
                metadata={
                    "document_id": document_id,
                    "filename": f"syllabus-{index}.pdf",
                    "page_number": index + 1,
                    "chunk_id": f"{document_id}:{index + 1}:0",
                },
            )
            for index, document_id in enumerate(document_ids)
        ]

        add_documents(chunks)
        reset_vector_store_cache()
        results = search_documents("syllabus topics", document_id=document_ids[1])

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0][0].metadata["document_id"], document_ids[1])
        self.assertEqual(results[0][0].metadata["page_number"], 2)

    def test_rejects_modified_local_docstore_before_loading(self):
        document_id = str(uuid.uuid4())
        Document.objects.create(
            id=document_id,
            filename="official.pdf",
            file_path=f"syllabi/{document_id}.pdf",
            sha256="a" * 64,
            processing_status=Document.ProcessingStatus.READY,
        )
        add_documents(
            [
                LangChainDocument(
                    page_content="official syllabus",
                    metadata={
                        "document_id": document_id,
                        "filename": "official.pdf",
                        "page_number": 1,
                        "chunk_id": f"{document_id}:1:0",
                    },
                )
            ]
        )
        reset_vector_store_cache()
        (Path(self.temp_directory.name) / "syllabus.pkl").write_bytes(b"tampered")

        with self.assertRaises(VectorIndexError):
            search_documents("syllabus")

    @patch("syllabus.services.vector_store.get_vector_store")
    @patch("syllabus.services.vector_store._embed_query", return_value=[0.1, 0.2])
    @patch(
        "syllabus.services.vector_store.prepare_retrieval_query",
        return_value="what is my name",
    )
    def test_filters_retrieval_distances_above_configured_cutoff(
        self, prepare_query, embed_query, get_store
    ):
        document = LangChainDocument(
            page_content="name syllabus details",
            metadata={
                "document_id": "doc-123",
                "filename": "official.pdf",
                "page_number": 1,
            },
        )
        store = Mock()
        store.similarity_search_with_score_by_vector.return_value = [
            (document, 0.5),
            (document, 1.2),
        ]
        get_store.return_value = store

        results = search_documents("what is my name", document_id="doc-123")

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0][1], 0.5)
        embed_query.assert_called_once_with("what is my name")
