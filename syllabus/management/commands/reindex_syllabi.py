from django.core.management.base import BaseCommand, CommandError

from syllabus.services.vector_store import VectorIndexError, rebuild_vector_store_from_database


class Command(BaseCommand):
    help = "Rebuild the local FAISS index from ready syllabus chunks using the configured Ollama embedding model."

    def handle(self, *args, **options):
        try:
            count = rebuild_vector_store_from_database()
        except VectorIndexError as exc:
            raise CommandError(str(exc)) from exc
        if not count:
            self.stdout.write(self.style.WARNING("No ready syllabus chunks were available to index."))
            return
        self.stdout.write(self.style.SUCCESS(f"Rebuilt FAISS index with {count} chunks."))
