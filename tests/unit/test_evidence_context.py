"""Pure evidence preparation tests, without database or model SDKs."""

import json
import unittest
from types import SimpleNamespace

from rag.agent.errors import ChatError
from rag.agent.evidence import MAX_EVIDENCE_BYTES, evidence_bytes, model_evidence, prepare_evidence


def hit(chunk_id, text="A complete passage.", **changes):
    return SimpleNamespace(**{
        "chunk_id": str(chunk_id), "doc_id": "cookr", "source_filename": "cookr.pdf",
        "pdf_sha256": "a" * 64, "page": 1, "heading_path": ("Services",),
        "source_text": text, "chunk_text": "PRIVATE_INDEX_CONTEXT",
        "source_url": "https://example.test/services", "rank": 1, "score": 0.9,
        **changes,
    })


class TestEvidenceContext(unittest.TestCase):
    def test_preserves_rank_and_top_five(self):
        hits = [hit(i) for i in range(20)]
        prepared = prepare_evidence(hits, "turn")
        self.assertEqual(list(prepared.evidence.values()), hits[:5])
        self.assertEqual(prepared.metrics["evidence_retrieved_candidates"], 20)
        self.assertEqual(prepared.metrics["evidence_selected_count"], 5)

    def test_respects_configured_top_k(self):
        hits = [hit(i) for i in range(5)]
        self.assertEqual(list(prepare_evidence(hits, "turn", limit=2).evidence.values()), hits[:2])

    def test_dedup_keeps_first_and_fills_unique_window(self):
        first = hit(1)
        duplicate = hit(1, rank=2)
        second = hit(2)
        prepared = prepare_evidence([first, duplicate, second], "turn", limit=2)
        self.assertEqual(list(prepared.evidence.values()), [first, second])
        self.assertEqual(prepared.metrics["evidence_duplicate_candidates"], 1)

    def test_conflicting_duplicate_and_wrong_corpus_fail_closed(self):
        for hits in ([hit(1), hit(1, "Different source.")], [hit(1, doc_id="other")]):
            with self.assertRaises(ChatError) as caught:
                prepare_evidence(hits, "turn", doc_id="cookr")
            self.assertEqual(caught.exception.code, "invalid_retrieval_response")

    def test_complete_source_and_metadata_remain_intact(self):
        source = '  Exact quote "with  spaces"\nSecond line.  '
        original = hit("one", source, page=7, heading_path=("Products", "Pricing"))
        prepared = prepare_evidence([original], "turn")
        key, selected = next(iter(prepared.evidence.items()))
        self.assertIs(selected, original)
        self.assertEqual(model_evidence(prepared.evidence), [{
            "id": key, "heading_path": ("Products", "Pricing"), "source_text": source,
        }])
        self.assertEqual(selected.source_url, original.source_url)
        self.assertEqual(selected.pdf_sha256, original.pdf_sha256)
        self.assertNotIn("PRIVATE_INDEX_CONTEXT", json.dumps(model_evidence(prepared.evidence)))

    def test_budget_omits_whole_passages_not_truncates(self):
        first = hit(1, "a" * 7000)
        second = hit(2, "b" * 7000)
        third = hit(3, "c" * 1000)
        prepared = prepare_evidence([first, second, third], "turn")
        self.assertEqual(list(prepared.evidence.values()), [first, third])
        self.assertEqual(prepared.metrics["evidence_budget_drops"], 1)
        self.assertTrue(prepared.metrics["evidence_context_omitted"])
        self.assertLessEqual(evidence_bytes(prepared.evidence), MAX_EVIDENCE_BYTES)
        self.assertEqual(len(second.source_text), 7000)

    def test_no_replacement_from_beyond_top_k(self):
        hits = [hit(1, "🙂" * 4000), hit(2, "Small candidate.")]
        prepared = prepare_evidence(hits, "turn", limit=1)
        self.assertEqual(prepared.evidence, {})
        self.assertEqual(prepared.metrics["evidence_budget_drops"], 1)

    def test_unicode_and_json_escaping_are_counted(self):
        original = hit(1, '🙂 "quote" \\ newline\n')
        prepared = prepare_evidence([original], "turn")
        expected = len(json.dumps(model_evidence(prepared.evidence), ensure_ascii=False).encode("utf-8"))
        self.assertEqual(evidence_bytes(prepared.evidence), expected)
        self.assertEqual(prepared.metrics["evidence_selected_bytes"], expected)

    def test_empty_and_whitespace_evidence(self):
        for hits in ([], [hit(1, "  \n  ")]):
            prepared = prepare_evidence(hits, "turn")
            self.assertEqual(prepared.evidence, {})
            self.assertEqual(prepared.metrics["evidence_selected_count"], 0)

    def test_per_turn_ids_and_content_free_metrics(self):
        first = prepare_evidence([hit(1, "PRIVATE_SOURCE")], "nonce1")
        second = prepare_evidence([hit(1, "PRIVATE_SOURCE")], "nonce2")
        self.assertTrue(set(first.evidence).isdisjoint(second.evidence))
        self.assertNotIn("PRIVATE", json.dumps(first.metrics))
        self.assertNotIn("nonce1", json.dumps(first.metrics))

    def test_invalid_limits_and_candidate_counts_rejected(self):
        for hits, limit in (([hit(1)], 0), ([hit(1)], 6), ([hit(i) for i in range(21)], 5)):
            with self.assertRaises(ChatError):
                prepare_evidence(hits, "turn", limit=limit)
