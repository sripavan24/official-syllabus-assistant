import tempfile
from pathlib import Path

import pymupdf
from django.test import SimpleTestCase

from syllabus.services.pdf_processor import PDFProcessingError, extract_pdf_pages


class ExtractPDFPagesTests(SimpleTestCase):
    def test_extracts_text_and_preserves_blank_page_numbers(self):
        with tempfile.TemporaryDirectory() as directory:
            pdf_path = Path(directory) / "syllabus.pdf"
            document = pymupdf.open()
            document.new_page()
            page = document.new_page()
            page.insert_text((72, 72), "Course outline")
            document.save(pdf_path)
            document.close()

            pages = extract_pdf_pages(pdf_path)

        self.assertEqual([page.page_number for page in pages], [1, 2])
        self.assertEqual(pages[0].text, "")
        self.assertIn("Course outline", pages[1].text)

    def test_rejects_scanned_pdf_without_extractable_text(self):
        with tempfile.TemporaryDirectory() as directory:
            pdf_path = Path(directory) / "scanned.pdf"
            document = pymupdf.open()
            document.new_page()
            document.save(pdf_path)
            document.close()

            with self.assertRaises(PDFProcessingError):
                extract_pdf_pages(pdf_path)
