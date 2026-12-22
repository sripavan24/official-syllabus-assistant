from unittest.mock import Mock, patch

from django.test import SimpleTestCase, TestCase
from langchain_core.documents import Document as LangChainDocument

from syllabus.services.vector_store import (
    _acronym_tokens,
    _correct_query_spelling,
    _distinct_page_results,
    _has_sufficient_term_coverage,
    _matched_terms,
    normalize_query,
    search_documents,
)
from syllabus.models import Document, DocumentChunk


class RetrievalQualityTests(SimpleTestCase):
    def test_lowercase_short_acronym_is_considered_for_document_derived_expansion(self):
        self.assertIn("ml", _acronym_tokens("What is ml?"))

    def test_expands_only_document_evidenced_acronyms_before_embedding(self):
        self.assertEqual(
            normalize_query(
                "What is ML?", acronym_expansions={"ml": "machine learning"}
            ),
            "What is machine learning?",
        )
        self.assertEqual(normalize_query("What is DL?"), "What is DL?")

    def test_relevance_requires_a_question_term_in_the_chunk(self):
        document = LangChainDocument(
            page_content="Machine learning uses examples to improve performance.",
            metadata={"document_id": "doc-1", "page_number": 1},
        )

        self.assertEqual(_matched_terms(document, {"college", "name"}), set())

    def test_matches_plural_compounds_split_across_document_words(self):
        document = LangChainDocument(
            page_content="TEXT BOOKS: Introduction to Machine Learning.",
            metadata={"document_id": "doc-1", "page_number": 3},
        )

        matched = _matched_terms(
            document, {"textbooks", "recommended", "machine", "learning"}
        )

        self.assertEqual(matched, {"textbooks", "machine", "learning"})
        self.assertTrue(
            _has_sufficient_term_coverage(
                matched, {"textbooks", "recommended", "machine", "learning"}
            )
        )

    def test_context_uses_distinct_pages(self):
        first = LangChainDocument(
            page_content="first", metadata={"document_id": "doc-1", "page_number": 2}
        )
        duplicate_page = LangChainDocument(
            page_content="duplicate", metadata={"document_id": "doc-1", "page_number": 2}
        )
        next_page = LangChainDocument(
            page_content="next", metadata={"document_id": "doc-1", "page_number": 3}
        )

        results = _distinct_page_results(
            [(first, 0.2), (duplicate_page, 0.3), (next_page, 0.4)], limit=3
        )

        self.assertEqual([item.page_content for item, _ in results], ["first", "next"])

    @patch("syllabus.services.vector_store._embed_query")
    @patch("syllabus.services.vector_store.get_vector_store")
    @patch("syllabus.services.vector_store._document_acronyms")
    @patch("syllabus.services.vector_store._correct_query_spelling")
    def test_each_question_uses_a_fresh_embedding_and_faiss_search(
        self, correct_query_spelling, document_acronyms, get_vector_store, embed_query
    ):
        machine_learning = LangChainDocument(
            page_content="Machine learning learns from training examples.",
            metadata={"document_id": "doc-1", "page_number": 6, "chunk_id": "ml"},
        )
        regression = LangChainDocument(
            page_content="Regression predicts a continuous target value.",
            metadata={"document_id": "doc-1", "page_number": 45, "chunk_id": "reg"},
        )
        store = Mock()
        store.similarity_search_with_score_by_vector.side_effect = [
            [(machine_learning, 0.2)],
            [(regression, 0.3)],
        ]
        get_vector_store.return_value = store
        embed_query.side_effect = [[0.1, 0.2], [0.8, 0.9]]
        document_acronyms.return_value = {"ml": "machine learning"}
        correct_query_spelling.side_effect = lambda query, _document_id: (query, {})

        first = search_documents("What is ml?", document_id="doc-1", limit=1)
        second = search_documents("What is regression?", document_id="doc-1", limit=1)

        self.assertEqual(first[0][0].metadata["chunk_id"], "ml")
        self.assertEqual(second[0][0].metadata["chunk_id"], "reg")
        self.assertEqual(
            embed_query.call_args_list[0].args, ("What is machine learning?",)
        )
        self.assertEqual(embed_query.call_args_list[1].args, ("What is regression?",))
        self.assertEqual(
            store.similarity_search_with_score_by_vector.call_args_list[0].args[0],
            [0.1, 0.2],
        )
        self.assertEqual(
            store.similarity_search_with_score_by_vector.call_args_list[1].args[0],
            [0.8, 0.9],
        )


class TechnicalSpellingCorrectionTests(TestCase):
    def setUp(self):
        self.document = Document.objects.create(
            filename="deep-learning.pdf",
            file_path="syllabi/deep-learning.pdf",
            sha256="d" * 64,
            processing_status=Document.ProcessingStatus.READY,
        )
        DocumentChunk.objects.create(
            id=f"{self.document.id}:39:0",
            document=self.document,
            page_number=39,
            content="Recurrent Neural Network (RNN) processes sequential data.",
        )

    def test_document_evidenced_phrase_correction_fixes_rnn_typo(self):
        corrected, corrections = _correct_query_spelling(
            "What is reconnect nerunal network?", str(self.document.id)
        )

        self.assertIn("recurrent neural network", corrected)
        self.assertEqual(
            corrections["reconnect nerunal network"], "recurrent neural network"
        )

    def test_weak_single_word_overlap_is_not_sufficient_evidence(self):
        self.assertFalse(
            _has_sufficient_term_coverage({"network"}, {"reconnect", "nerunal", "network"})
        )

    def test_scoped_acronym_without_explicit_definition_is_not_expanded(self):
        DocumentChunk.objects.create(
            id=f"{self.document.id}:40:0",
            document=self.document,
            page_number=40,
            content="Memory LSTM controls long-term dependencies.",
        )

        from syllabus.services.vector_store import _document_acronyms

        self.assertEqual(_document_acronyms(str(self.document.id), "What is ml?"), {})
        self.assertTrue(
            _has_sufficient_term_coverage(
                {"recurrent", "neural", "network"},
                {"recurrent", "neural", "network"},
            )
        )
