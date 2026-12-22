import hashlib
import logging

from django.conf import settings
from django.db import IntegrityError, transaction
from django.http import Http404
from django.utils import timezone
from drf_spectacular.utils import extend_schema
from rest_framework import status
from rest_framework.parsers import FormParser, MultiPartParser
from rest_framework.response import Response
from rest_framework.exceptions import ValidationError as SerializerValidationError
from rest_framework.serializers import UUIDField
from rest_framework.views import APIView

from syllabus.agents.agent import answer_with_agent
from syllabus.agents.tools.subject_tool import extract_subjects
from syllabus.models import Conversation, Document, DocumentChunk, Message
from syllabus.rag.chain import answer_question
from syllabus.serializers import (
    ChatHistoryResponseSerializer,
    ChatResponseSerializer,
    ChatRequestSerializer,
    ConversationHistorySerializer,
    DocumentSerializer,
    DocumentUploadSerializer,
    HealthResponseSerializer,
    SubjectsResponseSerializer,
)
from syllabus.services.chunking import chunk_pages
from syllabus.services.pdf_processor import PDFProcessingError, extract_pdf_pages
from syllabus.services.vector_store import VectorIndexError, add_documents

logger = logging.getLogger(__name__)


def _process_document(document: Document) -> None:
    document.processing_status = Document.ProcessingStatus.PROCESSING
    document.error_message = ""
    document.save(update_fields=["processing_status", "error_message"])
    try:
        pages = extract_pdf_pages(document.file_path.path)
        chunks = chunk_pages(
            pages, document_id=str(document.id), filename=document.filename
        )
        add_documents(chunks)
        with transaction.atomic():
            DocumentChunk.objects.bulk_create(
                [
                    DocumentChunk(
                        id=str(chunk.metadata["chunk_id"]),
                        document=document,
                        page_number=int(chunk.metadata["page_number"]),
                        content=chunk.page_content,
                    )
                    for chunk in chunks
                ],
                ignore_conflicts=True,
            )
            document.page_count = len(pages)
            document.processing_status = Document.ProcessingStatus.READY
            document.save(
                update_fields=["page_count", "processing_status", "error_message"]
            )
    except (PDFProcessingError, VectorIndexError, OSError, ValueError) as exc:
        document.processing_status = Document.ProcessingStatus.FAILED
        document.error_message = str(exc)
        document.save(update_fields=["processing_status", "error_message"])
        raise


def _conversation_for_request(request) -> Conversation:
    if not request.session.session_key:
        request.session.create()
    request.session["session_initialized"] = True
    conversation, _created = Conversation.objects.get_or_create(
        session_id=request.session.session_key
    )
    return conversation


class DocumentUploadView(APIView):
    parser_classes = [MultiPartParser, FormParser]

    @extend_schema(
        operation_id="documents_upload",
        request=DocumentUploadSerializer,
        responses={201: DocumentSerializer, 200: DocumentSerializer, 422: DocumentSerializer},
    )
    def post(self, request):
        serializer = DocumentUploadSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        try:
            document, created = serializer.create_document()
        except IntegrityError:
            uploaded_file = serializer.validated_data["file"]
            uploaded_file.seek(0)
            digest = hashlib.sha256()
            for block in uploaded_file.chunks():
                digest.update(block)
            document = Document.objects.get(sha256=digest.hexdigest())
            created = False

        if created:
            try:
                _process_document(document)
            except (PDFProcessingError, VectorIndexError, OSError, ValueError) as exc:
                logger.warning("Syllabus processing failed for %s: %s", document.id, exc)
                return Response(
                    DocumentSerializer(document).data,
                    status=status.HTTP_422_UNPROCESSABLE_ENTITY,
                )
            except Exception:
                document.processing_status = Document.ProcessingStatus.FAILED
                document.error_message = "Unexpected processing failure."
                document.save(update_fields=["processing_status", "error_message"])
                logger.exception("Unexpected syllabus processing failure for %s", document.id)
                return Response(
                    DocumentSerializer(document).data,
                    status=status.HTTP_500_INTERNAL_SERVER_ERROR,
                )

        response_status = (
            status.HTTP_201_CREATED
            if created
            else status.HTTP_200_OK
        )
        return Response(
            DocumentSerializer(document).data,
            status=response_status,
        )


class DocumentListView(APIView):
    @extend_schema(
        operation_id="documents_list",
        responses=DocumentSerializer(many=True),
    )
    def get(self, request):
        documents = Document.objects.all()
        return Response(DocumentSerializer(documents, many=True).data)


class DocumentDetailView(APIView):
    @extend_schema(
        operation_id="documents_retrieve",
        responses={200: DocumentSerializer, 404: None},
    )
    def get(self, request, document_id):
        try:
            document = Document.objects.get(id=document_id)
        except (Document.DoesNotExist, ValueError):
            raise Http404("Syllabus document was not found.")
        return Response(DocumentSerializer(document).data)


class ChatView(APIView):
    @extend_schema(
        operation_id="chat_create",
        request=ChatRequestSerializer,
        responses={200: ChatResponseSerializer, 400: None, 404: None, 409: None},
    )
    def post(self, request):
        serializer = ChatRequestSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        question = serializer.validated_data["question"]
        document_id = serializer.validated_data.get("document_id")
        if document_id:
            document = Document.objects.filter(id=document_id).first()
            if not document:
                return Response(
                    {"detail": "Syllabus document was not found."},
                    status=status.HTTP_404_NOT_FOUND,
                )
            if document.processing_status != Document.ProcessingStatus.READY:
                return Response(
                    {"detail": "Syllabus document is not ready for questions."},
                    status=status.HTTP_409_CONFLICT,
                )
            document_id = str(document.id)

        conversation = _conversation_for_request(request)
        previous_messages = list(conversation.messages.order_by("-timestamp")[:6])
        history = [
            (message.role, message.content)
            for message in reversed(previous_messages)
        ]
        Message.objects.create(
            conversation=conversation, role=Message.Role.USER, content=question
        )
        try:
            if serializer.validated_data["use_agent"]:
                result = answer_with_agent(
                    question, document_id=document_id, history=history
                )
            else:
                result = answer_question(
                    question, document_id=document_id, history=history
                )
        except (VectorIndexError, OSError) as exc:
            logger.exception("Syllabus retrieval failed.")
            return Response(
                {"detail": str(exc)}, status=status.HTTP_503_SERVICE_UNAVAILABLE
            )
        except Exception:
            logger.exception("Syllabus assistant failed.")
            return Response(
                {"detail": "The assistant could not complete the request."},
                status=status.HTTP_503_SERVICE_UNAVAILABLE,
            )

        Message.objects.create(
            conversation=conversation,
            role=Message.Role.ASSISTANT,
            content=str(result["answer"]),
        )
        return Response(result)


class ChatHistoryView(APIView):
    @extend_schema(
        operation_id="chat_history_retrieve",
        responses=ChatHistoryResponseSerializer,
    )
    def get(self, request):
        if not request.session.session_key:
            return Response({"messages": []})
        conversation = Conversation.objects.filter(
            session_id=request.session.session_key
        ).first()
        if not conversation:
            return Response({"messages": []})
        return Response(ConversationHistorySerializer(conversation).data)

    @extend_schema(operation_id="chat_history_clear", responses={204: None})
    def delete(self, request):
        if request.session.session_key:
            Conversation.objects.filter(
                session_id=request.session.session_key
            ).delete()
        return Response(status=status.HTTP_204_NO_CONTENT)


class SubjectsView(APIView):
    @extend_schema(
        operation_id="subjects_list",
        responses={200: SubjectsResponseSerializer, 400: None, 404: None},
    )
    def get(self, request):
        document_id = request.query_params.get("document_id")
        documents = Document.objects.filter(
            processing_status=Document.ProcessingStatus.READY
        )
        if document_id:
            try:
                document_id = str(UUIDField().run_validation(document_id))
            except SerializerValidationError:
                return Response(
                    {"document_id": ["A valid UUID is required."]},
                    status=status.HTTP_400_BAD_REQUEST,
                )
            documents = documents.filter(id=document_id)
        if not documents.exists() and document_id:
            return Response(
                {"detail": "Ready syllabus document was not found."},
                status=status.HTTP_404_NOT_FOUND,
            )

        subjects: dict[str, dict[str, object]] = {}
        for document in documents:
            for subject in extract_subjects(document.chunks.all()):
                subjects.setdefault(str(subject["name"]).casefold(), subject)
        return Response(
            {
                "subjects": list(subjects.values()),
                "note": (
                    "Only explicitly labeled subject/course names are listed."
                    if subjects
                    else "No explicitly labeled subject/course names were found."
                ),
            }
        )


class HealthView(APIView):
    @extend_schema(
        operation_id="health_retrieve",
        responses={200: HealthResponseSerializer, 503: HealthResponseSerializer},
    )
    def get(self, request):
        from langchain_ollama import ChatOllama

        from syllabus.services.embedding import get_embeddings

        try:
            ChatOllama(
                model=settings.OLLAMA_CHAT_MODEL,
                base_url=settings.OLLAMA_BASE_URL,
                temperature=0,
            ).invoke("Reply with OK.")
            get_embeddings().embed_query("health check")
            ollama_status = "available"
        except Exception as exc:
            logger.info("Ollama health check failed: %s", exc)
            ollama_status = "unavailable"
        return Response(
            {
                "status": "ok",
                "ollama": ollama_status,
                "chat_model": settings.OLLAMA_CHAT_MODEL,
                "embedding_model": settings.OLLAMA_EMBEDDING_MODEL,
                "checked_at": timezone.now(),
            },
            status=(
                status.HTTP_200_OK
                if ollama_status == "available"
                else status.HTTP_503_SERVICE_UNAVAILABLE
            ),
        )
