"""
Regression Test Suite for Policy Disambiguation, Cross-Contamination Prevention, and UI Auto-Scroll.

Verifies:
1. "What is the sick leave entitlement?" distinguishes sick leave from annual leave.
2. "I'm feeling sick. What leave can I take?" prevents annual leave substitution when sick leave is absent.
3. "Leave approve panrathu yaaru?" Tanglish maps to leave approval and never returns remote work.
4. "What is the notice period for taking annual leave?" returns notice period, not entitlement.
5. "Which policy section explains leave approval?" refuses when absent and returns approval section when present.
6. "Who approves leave requests?" searches leave approval specifically without cross-contamination.
7. Multi-part question with supported + unsupported inquiries answers supported with citation and refers unsupported to HR.
8. Multi-part question with multiple supported inquiries answers both parts with proper citations.
9. Unsupported policy questions safely refuse and route to the HR Help Desk.
10. Streamlit UI auto-scroll component and anchor exist in app.py.
"""

from __future__ import annotations

import unittest
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from app import DemoEmbeddingModel, inject_chat_autoscroll
from src.generation import MockLLMClient, PolicyAnswer, STANDARD_REFUSAL_MESSAGE
from src.pipeline import EnterprisePolicyCopilot
from src.retrieval.query_understanding import QueryNormalizer, normalize_policy_query


class TestPolicyConfusionAndScroll(unittest.TestCase):
    """Regression test suite for query disambiguation and auto-scrolling."""

    @classmethod
    def setUpClass(cls):
        cls.repo_root = Path(__file__).resolve().parent.parent
        cls.fixtures_dir = cls.repo_root / "data" / "sample" / "fixtures"
        cls.register_path = cls.repo_root / "data" / "sample" / "synthetic_document_register.json"

        cls.copilot = EnterprisePolicyCopilot(
            register=cls.register_path,
            embedding_model=DemoEmbeddingModel(dimension=64),
            as_of_date="2025-06-01",
        )
        cls.copilot.load_and_index_documents(
            documents_dir=cls.fixtures_dir,
            recursive=True,
            filter_active_versions=True,
        )

    def test_01_sick_leave_entitlement_never_returns_annual_leave(self):
        """'What is the sick leave entitlement?' must not substitute annual leave entitlement."""
        answer = self.copilot.ask("What is the sick leave entitlement?")
        # POL-SL-002 does not exist in default fixtures, so it must refuse safely
        self.assertTrue(answer.is_refusal)
        self.assertIn("hr-helpdesk@company.com", answer.answer.lower())
        self.assertNotIn("25 days", answer.answer.lower())
        self.assertNotIn("POL-AL-001", [c.doc_id for c in answer.citations])

    def test_02_feeling_sick_never_returns_annual_leave(self):
        """'I'm feeling sick. What leave can I take?' must not substitute annual leave."""
        answer = self.copilot.ask("I'm feeling sick. What leave can I take?")
        self.assertTrue(answer.is_refusal)
        self.assertIn("hr-helpdesk@company.com", answer.answer.lower())
        self.assertNotIn("25 days", answer.answer.lower())

    def test_03_tanglish_leave_approval_never_returns_remote_work(self):
        """'Leave approve panrathu yaaru?' must not map to remote work eligibility."""
        norm = normalize_policy_query("Leave approve panrathu yaaru?")
        self.assertEqual(norm.intent, "leave_approval")
        self.assertIn("who approves", norm.normalized_query.lower())

        answer = self.copilot.ask("Leave approve panrathu yaaru?")
        # Must never return remote work or POL-RW-001
        self.assertNotIn("POL-RW-001", [c.doc_id for c in answer.citations])
        self.assertNotIn("remote work", answer.answer.lower())

    def test_04_notice_period_returns_notice_not_entitlement(self):
        """'What is the notice period for taking annual leave?' returns notice rule, not general entitlement."""
        answer = self.copilot.ask("What is the notice period for taking annual leave?")
        self.assertEqual(answer.status, "answered")
        self.assertIn("advance notice", answer.answer.lower())
        self.assertIn("20 working days", answer.answer.lower())

    def test_05_which_section_leave_approval_refuses_when_absent(self):
        """'Which policy section explains leave approval?' refuses when absent rather than returning annual leave."""
        answer = self.copilot.ask("Which policy section explains leave approval?")
        self.assertTrue(answer.is_refusal)
        self.assertIn("hr-helpdesk@company.com", answer.answer.lower())
        self.assertNotIn("25 days", answer.answer.lower())

    def test_06_leave_approval_answers_when_policy_indexed(self):
        """When a leave approval policy section is present, copilot answers correctly with citations."""
        copilot_with_approval = EnterprisePolicyCopilot(
            register=self.register_path,
            embedding_model=DemoEmbeddingModel(dimension=64),
            as_of_date="2025-06-01",
        )
        custom_sections = [
            {
                "doc_id": "POL-LA-003",
                "document_title": "Leave Administration Policy",
                "section_heading": "2. Leave Approval Authority",
                "section_content": "All annual leave requests must be approved by the employee's direct line manager through the HR portal.",
                "version": "1.0",
                "effective_date": "2025-01-01",
            }
        ]
        copilot_with_approval.load_and_index_sections(custom_sections)
        answer = copilot_with_approval.ask("Who approves leave requests?")
        self.assertEqual(answer.status, "answered")
        self.assertIn("direct line manager", answer.answer.lower())
        self.assertIn("POL-LA-003", [c.doc_id for c in answer.citations])

    def test_07_multipart_supported_and_unsupported_parts(self):
        """Multi-part question with one supported part and one unsupported part."""
        query = "What is the annual leave entitlement and who approves leave requests?"
        answer = self.copilot.ask(query)
        # Supported part (annual leave entitlement) is answered
        self.assertIn("25 days", answer.answer)
        self.assertIn("POL-AL-001", [c.doc_id for c in answer.citations])
        # Unsupported part (who approves leave) directs to HR Help Desk
        self.assertIn("hr-helpdesk@company.com", answer.answer)
        # Only POL-AL-001 should be cited
        self.assertEqual([c.doc_id for c in answer.citations], ["POL-AL-001"])

    def test_08_multipart_both_supported_parts(self):
        """Multi-part question where all inquiries are supported in policy."""
        query = "What is the dinner meal limit and when must expense claims be submitted?"
        answer = self.copilot.ask(query)
        self.assertEqual(answer.status, "answered")
        self.assertIn("$50", answer.answer)
        self.assertIn("30", answer.answer)
        self.assertIn("POL-TE-002", [c.doc_id for c in answer.citations])

    def test_09_unsupported_pet_or_crypto_refusal(self):
        """Unsupported policy questions refuse safely and route to HR Help Desk."""
        answer = self.copilot.ask("Can I buy cryptocurrency using my company card?")
        self.assertTrue(answer.is_refusal)
        self.assertIn("hr-helpdesk@company.com", answer.answer.lower())
        self.assertEqual(len(answer.citations), 0)

    def test_10_app_ui_autoscroll_elements(self):
        """Check that app.py defines inject_chat_autoscroll and chat-bottom-anchor."""
        app_code = (self.repo_root / "app.py").read_text(encoding="utf-8")
        self.assertIn("def inject_chat_autoscroll", app_code)
        self.assertIn("chat-bottom-anchor", app_code)
        self.assertIn("scrollChatToBottom", app_code)
        self.assertIn("scroll-behavior: smooth", app_code)


if __name__ == "__main__":
    unittest.main()
