"""Pure tests for narrowly scoped deterministic clarification hints."""

import unittest

from rag.agent.contracts import Message
from rag.agent.resolution import cookr_clarification_hint


def hint(question, *previous, company="Cookr"):
    history = [Message(role="user", content=text) for text in previous]
    return cookr_clarification_hint(question, history, company_name=company)


class ResolutionHintTests(unittest.TestCase):
    def test_generic_pricing_questions_after_two_services(self):
        for question in ("What rates would apply to me?", "What are the fees?", "How much does it cost?"):
            with self.subTest(question=question):
                result = hint(question, "I'm considering meal subscriptions and event catering.")
                self.assertEqual(result.reason, "multiple_service_options")
                self.assertIn("subscription", result.question)
                self.assertIn("party order", result.question)

    def test_specific_or_explicit_comparison_is_not_overridden(self):
        for question in ("What are party order rates?", "Compare the prices of both.",
                         "What rates would apply to me and what is the cancellation policy?",
                         "What are the rates for meal subscriptions?"):
            with self.subTest(question=question):
                self.assertIsNone(hint(question, "Meal subscriptions and party orders."))

    def test_context_disambiguation_not_overridden(self):
        for message in ("I'm filling in a subscription form.",
                        "I chose party orders instead of meal subscriptions.",
                        "I want to compare both meal subscriptions and party orders."):
            with self.subTest(message=message):
                self.assertIsNone(hint("What are the rates?", message))
        self.assertIsNone(hint("What are the rates?", "Meal subscriptions and party orders.",
                               "Let's talk about meal subscriptions."))

    def test_unspecified_role_requires_clarification(self):
        for question in ("How do I change my availability on Cookr?", "Where can I update my availability?"):
            with self.subTest(question=question):
                result = hint(question)
                self.assertEqual(result.reason, "unspecified_marketplace_role")
                self.assertIn("home chef", result.question)
                self.assertIn("delivery partner", result.question)

    def test_role_and_other_availability_requests_not_overridden(self):
        for question in ("How do I change my availability as a rider?",
                         "Is this product available today?", "How do I change my cooking availability?"):
            with self.subTest(question=question):
                self.assertIsNone(hint(question))
        self.assertIsNone(hint("How do I change my availability?", "I work as a delivery partner."))
        self.assertIsNone(hint("How do I change my availability?", "I run a home kitchen."))

    def test_dynamic_site_and_anonymous_document_not_subject_to_cookr_rules(self):
        for company in ("FirstClub", None, "Other"):
            with self.subTest(company=company):
                self.assertIsNone(hint("How do I change my availability?", company=company))
                self.assertIsNone(hint("What are the rates?", "Meal subscriptions and party orders.", company=company))

    def test_only_fixed_text_returned_and_assistant_history_not_used_as_rule_input(self):
        history = [Message(role="user", content="PrivateName: meal subscriptions and party orders."),
                   Message(role="assistant", content="PRIVATE_ASSISTANT content")]
        result = cookr_clarification_hint("What are the rates?", history, company_name="Cookr")
        self.assertNotIn("Private", result.question)
        self.assertNotIn("PRIVATE", result.question)
        self.assertIsNone(cookr_clarification_hint("What are the rates?", history[1:], company_name="Cookr"))
