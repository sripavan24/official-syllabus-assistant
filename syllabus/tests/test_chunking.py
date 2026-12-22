from django.test import SimpleTestCase

from syllabus.services.chunking import chunk_pages
from syllabus.services.pdf_processor import ExtractedPage


class ChunkPagesTests(SimpleTestCase):
    def test_chunks_preserve_document_and_page_metadata(self):
        chunks = chunk_pages(
            [ExtractedPage(page_number=7, text="syllabus text " * 200)],
            document_id="doc-123",
            filename="official.pdf",
        )

        self.assertGreater(len(chunks), 1)
        self.assertTrue(
            all(
                chunk.metadata["document_id"] == "doc-123"
                and chunk.metadata["filename"] == "official.pdf"
                and chunk.metadata["page_number"] == 7
                and chunk.metadata["chunk_id"].startswith("doc-123:7:")
                for chunk in chunks
            )
        )

    def test_pages_are_chunked_independently(self):
        chunks = chunk_pages(
            [
                ExtractedPage(page_number=1, text="first page"),
                ExtractedPage(page_number=2, text="second page"),
            ],
            document_id="doc-123",
            filename="official.pdf",
        )

        self.assertEqual([chunk.metadata["page_number"] for chunk in chunks], [1, 2])
