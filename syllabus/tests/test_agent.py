import json
from unittest.mock import Mock, patch

from django.test import SimpleTestCase
from langchain_core.messages import AIMessage

from syllabus.agents.agent import answer_with_agent


class AgentFallbackTests(SimpleTestCase):
    @patch("syllabus.agents.agent.answer_question")
    @patch("syllabus.agents.agent._model")
    @patch("syllabus.agents.agent.retrieve_context", return_value=[(None, 0.5)])
    def test_uses_grounded_rag_when_model_skips_tool_calling(
        self, retrieve_context, model_factory, answer_question
    ):
        model = Mock()
        bound_model = Mock()
        model.bind_tools.return_value = bound_model
        bound_model.invoke.return_value = AIMessage(
            content="I couldn't find that information."
        )
        model_factory.return_value = model
        answer_question.return_value = {
            "answer": "Unit 1 covers learning models.",
            "sources": [
                {
                    "document_id": "doc-123",
                    "document_name": "syllabus.pdf",
                    "page_number": 2,
                }
            ],
            "document_id": "doc-123",
        }

        result = answer_with_agent(
            "What topics are covered in Unit 1?",
            document_id="doc-123",
            history=[("user", "Tell me about the syllabus.")],
        )

        self.assertEqual(result["document_id"], "doc-123")
        self.assertEqual(len(result["sources"]), 1)
        answer_question.assert_called_once_with(
            "What topics are covered in Unit 1?",
            document_id="doc-123",
            history=[("user", "Tell me about the syllabus.")],
        )

    @patch("syllabus.agents.agent._TOOLS_BY_NAME")
    @patch("syllabus.agents.agent.answer_question")
    @patch("syllabus.agents.agent._model")
    @patch("syllabus.agents.agent.retrieve_context", return_value=[(None, 0.5)])
    def test_uses_grounded_rag_when_selected_tool_has_no_matches(
        self, retrieve_context, model_factory, answer_question, tools_by_name
    ):
        model = Mock()
        bound_model = Mock()
        model.bind_tools.return_value = bound_model
        bound_model.invoke.side_effect = [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "get_subject_list",
                        "args": {"document_id": "doc-123"},
                        "id": "call-1",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="No subjects found."),
        ]
        model_factory.return_value = model
        subject_tool = Mock()
        subject_tool.args = {"document_id": {"type": "string"}}
        subject_tool.invoke.return_value = json.dumps(
            {"subjects": [], "sources": []}
        )
        tools_by_name.get.return_value = subject_tool
        answer_question.return_value = {
            "answer": "Unit 1 covers learning models.",
            "sources": [{"document_id": "doc-123", "page_number": 2}],
            "document_id": "doc-123",
        }

        result = answer_with_agent(
            "What topics are covered in Unit 1?",
            document_id="doc-123",
        )

        self.assertEqual(len(result["sources"]), 1)
        subject_tool.invoke.assert_called_once()
        answer_question.assert_called_once_with(
            "What topics are covered in Unit 1?",
            document_id="doc-123",
            history=None,
        )

    @patch("syllabus.agents.agent._model")
    @patch("syllabus.agents.agent.retrieve_context", return_value=[])
    def test_refuses_unrelated_question_before_calling_model(
        self, retrieve_context, model_factory
    ):
        result = answer_with_agent("what is my name")

        self.assertEqual(
            result["answer"],
            "I couldn't find that information in the uploaded syllabus documents.",
        )
        self.assertEqual(result["sources"], [])
        model_factory.assert_not_called()
