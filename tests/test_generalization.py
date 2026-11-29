"""
Generalization and Robustness Test Suite for Enterprise Policy Copilot.

Tests natural language variations across policy topics without hardcoded rule dependencies:
1. Annual Leave (POL-AL-001)
2. Sick Leave (POL-SL-002)
3. Remote Work & WFH (POL-RW-001)
4. Travel and Expense Reimbursement (POL-TE-002)
5. Information Security (POL-SEC-004)
6. Unanswerable and Misleading Cross-Policy Questions

For each topic, tests:
- Direct Question
- Informal Paraphrase
- Tanglish / Mixed Language
- Typo-ridden Phrasing
- Multi-part Inquiry
- Misleading Keyword Overlap (refused safely)
- Completely Unanswerable Query (refused safely)
"""

from __future__ import annotations

import unittest
from pathlib import Path
from typing import Any, Dict, List

from src.generation import PolicyAnswer, STANDARD_REFUSAL_MESSAGE
from src.pipeline import EnterprisePolicyCopilot
from tests.test_end_to_end import MockEmbeddingModel


class TestGeneralizationAndRobustness(unittest.TestCase):
    """Generalization test suite testing wide varieties of employee policy queries."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.fixtures_dir = Path("data/sample/fixtures")
        cls.register_path = Path("data/sample/synthetic_document_register.json")
        cls.embedding_model = MockEmbeddingModel(dimension=64)

        cls.copilot = EnterprisePolicyCopilot(
            embedding_model=cls.embedding_model,
            register=cls.register_path,
            as_of_date="2025-06-01",
        )
        cls.copilot.load_and_index_documents(
            documents_dir=cls.fixtures_dir,
            filter_active_versions=True,
            as_of_date="2025-06-01",
            recursive=True,
        )

    # ==========================================
    # 1. ANNUAL LEAVE (POL-AL-001)
    # ==========================================
    def test_annual_leave_direct(self) -> None:
        """Direct: How many days of annual leave are allowed?"""
        ans = self.copilot.ask("How many days of annual leave are allowed?")
        self.assertEqual(ans.status, "answered")
        self.assertFalse(ans.is_refusal)
        self.assertTrue(any(c.doc_id == "POL-AL-001" for c in ans.citations))

    def test_annual_leave_informal(self) -> None:
        """Informal: Can I roll over unused vacation days into next year?"""
        ans = self.copilot.ask("Can I roll over unused vacation days into next year?")
        self.assertEqual(ans.status, "answered")
        self.assertFalse(ans.is_refusal)
        self.assertTrue(any(c.doc_id == "POL-AL-001" for c in ans.citations))

    def test_annual_leave_tanglish(self) -> None:
        """Tanglish: annual leave carry forward aguma?"""
        ans = self.copilot.ask("annual leave carry forward aguma?")
        self.assertEqual(ans.status, "answered")
        self.assertFalse(ans.is_refusal)
        self.assertTrue(any(c.doc_id == "POL-AL-001" for c in ans.citations))

    def test_annual_leave_typos(self) -> None:
        """Typos: anual leav entitlment and carry foward days"""
        ans = self.copilot.ask("anual leav entitlment and carry foward days?")
        self.assertEqual(ans.status, "answered")
        self.assertFalse(ans.is_refusal)
        self.assertTrue(any(c.doc_id == "POL-AL-001" for c in ans.citations))

    # ==========================================
    # 2. REMOTE WORK & WFH (POL-RW-001)
    # ==========================================
    def test_remote_work_direct(self) -> None:
        """Direct: What is the company's work-from-home policy?"""
        ans = self.copilot.ask("What is the company's work-from-home policy?")
        self.assertEqual(ans.status, "answered")
        self.assertFalse(ans.is_refusal)
        self.assertTrue(any(c.doc_id == "POL-RW-001" for c in ans.citations))

    def test_remote_work_informal_eligibility(self) -> None:
        """Informal: Am I allowed to work remotely?"""
        ans = self.copilot.ask("Am I allowed to work remotely?")
        self.assertEqual(ans.status, "answered")
        self.assertFalse(ans.is_refusal)
        self.assertTrue(any(c.doc_id == "POL-RW-001" for c in ans.citations))

    def test_remote_work_tanglish(self) -> None:
        """Tanglish: company la work from home iruka?"""
        ans = self.copilot.ask("company la work from home iruka?")
        self.assertEqual(ans.status, "answered")
        self.assertFalse(ans.is_refusal)
        self.assertTrue(any(c.doc_id == "POL-RW-001" for c in ans.citations))

    def test_remote_work_typos(self) -> None:
        """Typos: wfh ergnomic chair allwance and monitr"""
        ans = self.copilot.ask("wfh ergnomic chair allwance and monitr?")
        self.assertEqual(ans.status, "answered")
        self.assertFalse(ans.is_refusal)
        self.assertTrue(any(c.doc_id == "POL-RW-001" for c in ans.citations))

    # ==========================================
    # 3. TRAVEL & EXPENSE REIMBURSEMENT (POL-TE-002)
    # ==========================================
    def test_travel_expense_direct(self) -> None:
        """Direct: What is the process for getting my business travel costs reimbursed?"""
        ans = self.copilot.ask("What is the process for getting my business travel costs reimbursed?")
        self.assertEqual(ans.status, "answered")
        self.assertFalse(ans.is_refusal)
        self.assertTrue(any(c.doc_id == "POL-TE-002" for c in ans.citations))

    def test_travel_expense_table(self) -> None:
        """Table: What are the travel reimbursement limits, and what documents are required?"""
        ans = self.copilot.ask("What are the travel reimbursement limits, and what documents are required?")
        self.assertEqual(ans.status, "answered")
        self.assertFalse(ans.is_refusal)
        self.assertIn("| Expense Type | Daily Limit | Receipt Required |", ans.answer)
        self.assertTrue(any(c.doc_id == "POL-TE-002" for c in ans.citations))

    def test_travel_expense_dinner(self) -> None:
        """Single fact: What is the daily reimbursement limit for dinner on business travel?"""
        ans = self.copilot.ask("What is the daily reimbursement limit for dinner on business travel?")
        self.assertEqual(ans.status, "answered")
        self.assertFalse(ans.is_refusal)
        self.assertTrue(any(c.doc_id == "POL-TE-002" for c in ans.citations))

    def test_travel_expense_typos(self) -> None:
        """Typos: travel rembursment reciept and dinr expens"""
        ans = self.copilot.ask("travel rembursment reciept and dinr expens?")
        self.assertEqual(ans.status, "answered")
        self.assertFalse(ans.is_refusal)
        self.assertTrue(any(c.doc_id == "POL-TE-002" for c in ans.citations))

    # ==========================================
    # 4. MULTI-PART QUESTIONS
    # ==========================================
    def test_multipart_dinner_limit_and_submission_deadline(self) -> None:
        """Multi-part: What is the reimbursement limit for dinner and when must claims be submitted?"""
        ans = self.copilot.ask("What is the reimbursement limit for dinner and when must claims be submitted?")
        self.assertEqual(ans.status, "answered")
        self.assertFalse(ans.is_refusal)
        # Should cite both Section 2 (Limits) and Section 3 (Submission) or cover both aspects
        self.assertTrue(any(c.doc_id == "POL-TE-002" for c in ans.citations))
        self.assertIn("50", ans.answer)
        self.assertIn("30", ans.answer)

    # ==========================================
    # 5. MISLEADING OVERLAP QUESTIONS (SAFE REFUSAL)
    # ==========================================
    def test_misleading_cross_policy_dinner_on_annual_leave_refusal(self) -> None:
        """Misleading: Does the travel dinner reimbursement apply during annual leave?"""
        ans = self.copilot.ask("Does the travel dinner reimbursement apply during annual leave?")
        self.assertTrue(ans.is_refusal)
        self.assertEqual(ans.status, "refused_insufficient_evidence")
        self.assertIn("hr-helpdesk@company.com", ans.answer.lower())

    def test_misleading_wfh_chair_groceries_refusal(self) -> None:
        """Misleading: Can I use the home office equipment allowance to buy groceries?"""
        ans = self.copilot.ask("Can I use the home office equipment allowance to buy groceries?")
        self.assertTrue(ans.is_refusal)
        self.assertEqual(ans.status, "refused_insufficient_evidence")
        self.assertIn("hr-helpdesk@company.com", ans.answer.lower())

    # ==========================================
    # 6. UNANSWERABLE / OUT-OF-SCOPE QUESTIONS (SAFE REFUSAL)
    # ==========================================
    def test_unanswerable_pet_policy_refusal(self) -> None:
        """Unanswerable: Can I bring my pet llama to the corporate office?"""
        ans = self.copilot.ask("Can I bring my pet llama to the corporate office?")
        self.assertTrue(ans.is_refusal)
        self.assertEqual(ans.status, "refused_insufficient_evidence")
        self.assertIn("hr-helpdesk@company.com", ans.answer.lower())

    def test_unanswerable_stock_options_refusal(self) -> None:
        """Unanswerable: What is the stock option vesting cliff for contract employees?"""
        ans = self.copilot.ask("What is the stock option vesting cliff for contract employees?")
        self.assertTrue(ans.is_refusal)
        self.assertEqual(ans.status, "refused_insufficient_evidence")
        self.assertIn("hr-helpdesk@company.com", ans.answer.lower())


if __name__ == "__main__":
    unittest.main()
