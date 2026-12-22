from unittest.mock import patch

from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase
from rest_framework.test import APIClient

from syllabus.models import Conversation, Document, Message


class RootURLTests(TestCase):
    def test_root_serves_the_syllabus_assistant_interface(self):
        response = self.client.get("/")

        self.assertEqual(response.status_code, 200)
        self.assertTemplateUsed(response, "syllabus/index.html")


class DocumentUploadAPITests(TestCase):
    def setUp(self):
        self.client = APIClient()

    @patch("syllabus.views._process_document")
    def test_upload_reuses_identical_pdf(self, process_document):
        pdf_bytes = b"%PDF-1.7\nmock document"
        first_response = self.client.post(
            "/api/documents/upload/",
            {"file": SimpleUploadedFile("official.pdf", pdf_bytes, "application/pdf")},
            format="multipart",
        )
        second_response = self.client.post(
            "/api/documents/upload/",
            {"file": SimpleUploadedFile("official.pdf", pdf_bytes, "application/pdf")},
            format="multipart",
        )

        self.assertEqual(first_response.status_code, 201)
        self.assertEqual(second_response.status_code, 200)
        self.assertEqual(first_response.data["id"], second_response.data["id"])
        self.assertEqual(Document.objects.count(), 1)
        process_document.assert_called_once()

    def test_upload_rejects_non_pdf(self):
        response = self.client.post(
            "/api/documents/upload/",
            {"file": SimpleUploadedFile("notes.txt", b"not a pdf", "text/plain")},
            format="multipart",
        )

        self.assertEqual(response.status_code, 400)
        self.assertEqual(Document.objects.count(), 0)


class ChatHistoryAPITests(TestCase):
    @patch("syllabus.views.answer_with_agent")
    def test_history_is_limited_to_the_callers_session(self, answer_with_agent):
        answer_with_agent.return_value = {
            "answer": "Unit 1 covers algorithms.",
            "sources": [],
            "document_id": None,
        }
        first_client = APIClient()
        second_client = APIClient()

        response = first_client.post(
            "/api/chat/",
            {"question": "What does Unit 1 cover?", "use_agent": True},
            format="json",
        )
        first_history = first_client.get("/api/chat/history/")
        second_history = second_client.get("/api/chat/history/")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(first_history.data["messages"]), 2)
        self.assertEqual(second_history.data, {"messages": []})
        self.assertEqual(Conversation.objects.count(), 1)
        self.assertEqual(Message.objects.count(), 2)

        clear_response = first_client.delete("/api/chat/history/")
        self.assertEqual(clear_response.status_code, 204)
        self.assertEqual(first_client.get("/api/chat/history/").data, {"messages": []})

    @patch("syllabus.views.answer_question")
    def test_chat_uses_direct_rag_by_default(self, answer_question):
        answer_question.return_value = {
            "answer": "Machine learning is a field of study.",
            "sources": [],
            "document_id": None,
        }

        response = self.client.post(
            "/api/chat/", {"question": "what is ml"}, format="json"
        )

        self.assertEqual(response.status_code, 200)
        answer_question.assert_called_once_with(
            "what is ml", document_id=None, history=[]
        )
