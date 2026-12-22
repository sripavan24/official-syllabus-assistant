from django.urls import path

from syllabus.views import (
    ChatHistoryView,
    ChatView,
    DocumentDetailView,
    DocumentListView,
    DocumentUploadView,
    HealthView,
    SubjectsView,
)

urlpatterns = [
    path("documents/upload/", DocumentUploadView.as_view(), name="document-upload"),
    path("documents/", DocumentListView.as_view(), name="document-list"),
    path(
        "documents/<uuid:document_id>/",
        DocumentDetailView.as_view(),
        name="document-detail",
    ),
    path("chat/", ChatView.as_view(), name="chat"),
    path("chat/history/", ChatHistoryView.as_view(), name="chat-history"),
    path("subjects/", SubjectsView.as_view(), name="subjects"),
    path("health/", HealthView.as_view(), name="health"),
]
