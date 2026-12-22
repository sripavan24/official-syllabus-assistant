import hashlib

from django.conf import settings
from rest_framework import serializers

from syllabus.models import Conversation, Document, Message


class DocumentUploadSerializer(serializers.Serializer):
    file = serializers.FileField()

    def validate_file(self, uploaded_file):
        if not uploaded_file.name.lower().endswith(".pdf"):
            raise serializers.ValidationError("Only PDF files are accepted.")
        if len(uploaded_file.name) > 255:
            raise serializers.ValidationError("Filename must be 255 characters or fewer.")
        if uploaded_file.size > settings.MAX_UPLOAD_SIZE:
            raise serializers.ValidationError(
                f"PDF must be no larger than {settings.MAX_UPLOAD_SIZE} bytes."
            )
        header = uploaded_file.read(1024)
        uploaded_file.seek(0)
        if b"%PDF-" not in header:
            raise serializers.ValidationError("The uploaded file does not have a PDF header.")
        return uploaded_file

    def create_document(self) -> tuple[Document, bool]:
        uploaded_file = self.validated_data["file"]
        digest = hashlib.sha256()
        for block in uploaded_file.chunks():
            digest.update(block)
        file_digest = digest.hexdigest()
        existing = Document.objects.filter(sha256=file_digest).first()
        if existing:
            return existing, False
        return (
            Document.objects.create(
                filename=uploaded_file.name,
                file_path=uploaded_file,
                sha256=file_digest,
            ),
            True,
        )


class DocumentSerializer(serializers.ModelSerializer):
    class Meta:
        model = Document
        fields = (
            "id",
            "filename",
            "upload_date",
            "processing_status",
            "page_count",
            "error_message",
        )
        read_only_fields = fields


class ChatRequestSerializer(serializers.Serializer):
    question = serializers.CharField(max_length=4000, trim_whitespace=True)
    document_id = serializers.UUIDField(required=False, allow_null=True)
    # Direct RAG requires one model response.  The optional tool agent can
    # require several model/tool rounds, so reserve it for explicit requests.
    use_agent = serializers.BooleanField(default=False)

    def validate_question(self, value: str) -> str:
        if not value.strip():
            raise serializers.ValidationError("Question cannot be blank.")
        return value.strip()


class MessageSerializer(serializers.ModelSerializer):
    class Meta:
        model = Message
        fields = ("role", "content", "timestamp")
        read_only_fields = fields


class ConversationHistorySerializer(serializers.ModelSerializer):
    messages = MessageSerializer(many=True, read_only=True)

    class Meta:
        model = Conversation
        fields = ("id", "created_at", "messages")


class ChatHistoryResponseSerializer(serializers.Serializer):
    id = serializers.UUIDField(required=False, allow_null=True)
    created_at = serializers.DateTimeField(required=False, allow_null=True)
    messages = MessageSerializer(many=True)


class SourceSerializer(serializers.Serializer):
    document_id = serializers.UUIDField()
    document_name = serializers.CharField()
    page_number = serializers.IntegerField(min_value=1)
    retrieval_distance = serializers.FloatField(required=False)


class ChatResponseSerializer(serializers.Serializer):
    answer = serializers.CharField()
    sources = SourceSerializer(many=True)
    document_id = serializers.UUIDField(required=False, allow_null=True)


class SubjectSerializer(serializers.Serializer):
    name = serializers.CharField()
    document_id = serializers.UUIDField()
    document_name = serializers.CharField()
    page_number = serializers.IntegerField(min_value=1)


class SubjectsResponseSerializer(serializers.Serializer):
    subjects = SubjectSerializer(many=True)
    note = serializers.CharField()


class HealthResponseSerializer(serializers.Serializer):
    status = serializers.CharField()
    ollama = serializers.ChoiceField(choices=("available", "unavailable"))
    chat_model = serializers.CharField()
    embedding_model = serializers.CharField()
    checked_at = serializers.DateTimeField()
