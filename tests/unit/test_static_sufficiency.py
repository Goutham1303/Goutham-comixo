"""Source capability checks must be narrow and must not invent live facts."""

import unittest

from rag.agent.sufficiency import (
    LIVE_APPLICATIONS, LIVE_STOCK, static_evidence_limit, static_limit_message,
)


class StaticSufficiencyTests(unittest.TestCase):
    def test_explicit_current_inventory(self):
        for question in (
            "Is the hamper in stock for delivery in Chennai today?",
            "Are these meals currently in stock?",
            "Is the book still in stock?",
        ):
            with self.subTest(question=question):
                reason = static_evidence_limit(question)
                self.assertEqual(reason, "live_stock_unavailable")
                self.assertEqual(static_limit_message(reason), LIVE_STOCK)

    def test_explicit_current_applications(self):
        for question in (
            "Is the company still accepting applications for a delivery role today?",
            "Are they currently accepting job applications for the analyst position?",
        ):
            with self.subTest(question=question):
                reason = static_evidence_limit(question)
                self.assertEqual(reason, "live_application_status_unavailable")
                self.assertEqual(static_limit_message(reason), LIVE_APPLICATIONS)

    def test_mixed_asks_still_go_through_evidence_assessment(self):
        for question in (
            "Is the hamper in stock today and what does it contain?",
            "Is the hamper in stock today? What is its weight?",
            "Is the hamper in stock today, tell me its displayed price?",
            "Is the company still accepting applications for the role and what are its requirements?",
            "Is the role open today or can I apply for another role?",
        ):
            with self.subTest(question=question):
                self.assertIsNone(static_evidence_limit(question))

    def test_historical_and_documented_questions_not_overridden(self):
        for question in (
            "Was the hamper in stock last year?",
            "Is the hamper listed as in stock today in the PDF?",
            "Is the product in stock according to the brochure?",
            "Does the document say that applications are still open?",
            "Is the company accepting applications for the role?",
            "What is the advertised price?",
        ):
            with self.subTest(question=question):
                self.assertIsNone(static_evidence_limit(question))

    def test_numeric_constraints_and_other_statuses_left_to_model(self):
        for question in (
            "Could I book for tomorrow with four items?",
            "Is delivery available today?",
            "Is the shop open today?",
            "Can I order the hamper now?",
            "How much is the starting price today?",
        ):
            with self.subTest(question=question):
                self.assertIsNone(static_evidence_limit(question))

    def test_fixed_public_message_never_echoes_input(self):
        reason = static_evidence_limit("Is PRIVATE-PRODUCT in stock today?")
        self.assertEqual(reason, "live_stock_unavailable")
        self.assertNotIn("PRIVATE", static_limit_message(reason))
        self.assertIsNone(static_limit_message("PRIVATE_REASON"))
