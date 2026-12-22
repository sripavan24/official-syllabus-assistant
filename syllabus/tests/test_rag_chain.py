from unittest.mock import Mock, patch

from django.test import SimpleTestCase, TestCase
from langchain_core.messages import AIMessage
from langchain_core.documents import Document as LangChainDocument

from syllabus.rag.chain import UNAVAILABLE_ANSWER, answer_question
from syllabus.rag.retriever import build_retrieval_query


class RetrievalQueryTests(SimpleTestCase):
    def test_standalone_question_ignores_conversation_history(self):
        history = [
            ("user", "Tell me about Unit 1"),
            ("assistant", "Unit 1 is about learning models."),
        ]

        self.assertEqual(build_retrieval_query("what is my name", history), "what is my name")

    def test_follow_up_uses_previous_user_question_not_assistant_answer(self):
        history = [
            ("user", "What are the types of learning?"),
            ("assistant", "There are supervised and unsupervised types."),
        ]

        self.assertEqual(
            build_retrieval_query("What about the second one?", history),
            "What are the types of learning?\nWhat about the second one?",
        )


class AnswerQuestionRelevanceTests(TestCase):
    @patch("syllabus.rag.chain._model")
    @patch("syllabus.rag.chain.retrieve_context", return_value=[])
    def test_returns_unavailable_without_calling_llm_when_no_relevant_context(
        self, retrieve_context, model_factory
    ):
        result = answer_question("what is my name")

        self.assertEqual(result["answer"], UNAVAILABLE_ANSWER)
        self.assertEqual(result["sources"], [])
        model_factory.assert_not_called()

    @patch("syllabus.rag.chain._model")
    @patch("syllabus.rag.chain.retrieve_context")
    def test_standalone_question_does_not_send_old_history_to_model(
        self, retrieve_context, model_factory
    ):
        document = Mock()
        document.metadata = {
            "filename": "syllabus.pdf",
            "page_number": 1,
            "document_id": "doc-123",
        }
        document.page_content = "Supervised learning uses labelled data."
        retrieve_context.return_value = [(document, 0.2)]
        model = Mock()
        model.invoke.return_value = AIMessage(content="A grounded answer.")
        model_factory.return_value = model

        answer_question(
            "what is supervised learning",
            history=[("user", "what is ml"), ("assistant", "ML definition")],
        )

        messages = model.invoke.call_args.args[0]
        self.assertFalse(any(message.content == "ML definition" for message in messages))

    @patch("syllabus.rag.chain._model")
    @patch("syllabus.rag.chain.retrieve_context")
    def test_answer_contains_the_retrieved_document_and_page_reference(
        self, retrieve_context, model_factory
    ):
        document = LangChainDocument(
            page_content="Machine learning is learning from examples.",
            metadata={
                "document_id": "doc-123",
                "filename": "official-ml.pdf",
                "page_number": 6,
            },
        )
        retrieve_context.return_value = [(document, 0.2)]
        model = Mock()
        model.invoke.return_value = AIMessage(content="Machine learning learns from examples.")
        model_factory.return_value = model

        result = answer_question("What is machine learning?")

        self.assertIn("official-ml.pdf (page 6)", result["answer"])
        self.assertEqual(result["sources"][0]["page_number"], 6)
