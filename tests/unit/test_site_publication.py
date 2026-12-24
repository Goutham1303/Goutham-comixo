from types import SimpleNamespace

import pytest

from rag.indexing.inputs import IndexContract, IndexingError, Settings
from rag.indexing.publish_site import assign_sources
from rag.indexing.uploads import SITE_COLLECTION, UploadIndex
from rag.ingestion.chunk import build_chunks, fingerprint
from rag.ingestion.parse import Block, Page
from rag.retrieval.search import SearchSettings
from rag.storage.sites import source_url
from tests.unit.test_studio_uploads import FakeQdrant

GUEST = "https://cookr.in/food-subscription-guest.html"
PLANS = "https://cookr.in/food-subscription.html"


def test_source_assignment_is_section_local_and_skips_ambiguous_or_unapproved_links():
    pages = [Page(1, "", (
        Block("Plans", 2), Block("Plan details.\nS21 " + PLANS),
        Block("Durations", 2), Block("Choose a duration.\nS20 " + GUEST),
        Block("Ambiguous", 2), Block("S20 " + GUEST + "\nS21 " + PLANS),
        Block("Unapproved", 2), Block("S22 https://example.com/unapproved"),
    ))]
    rows = build_chunks(pages, {"doc_id": "fixture", "filename": "test.pdf", "sha256": "0" * 64, "page_count": 1}, fingerprint("fixture"))
    assign_sources(rows, pages, {"cookr.in"}, {})
    assert {row["heading_path"][-1]: row["source_url"] for row in rows} == {
        "Plans": PLANS, "Durations": GUEST, "Ambiguous": None, "Unapproved": None,
    }
    assign_sources(rows, pages, {"cookr.in"}, {(1, ("Ambiguous",)): PLANS + "#plans"})
    assert next(r for r in rows if r["heading_path"] == ["Ambiguous"])["source_url"] == PLANS + "#plans"


@pytest.mark.parametrize("url", ["javascript:alert(1)", "http://cookr.in", "https://cookr.in@evil.example/", "https://other.example/"])
def test_approved_source_url_rejects_unsafe_or_unapproved_links(url):
    assert not source_url(url, {"cookr.in"})


def test_publish_restore_and_retrieve_carry_the_source_url_and_check_isolation():
    qdrant = FakeQdrant(collection=SITE_COLLECTION)
    gemini = SimpleNamespace(models=SimpleNamespace(embed_content=lambda **kwargs: SimpleNamespace(
        embeddings=[SimpleNamespace(values=[1.0] * 768) for _ in kwargs["contents"]],
    )))
    index = UploadIndex(qdrant, gemini, SearchSettings(Settings(IndexContract(), 12, 0, None, None, None)),
                        collection=SITE_COLLECTION)

    def rows(doc, url):
        made = build_chunks([Page(1, "", (Block(f"Guide {doc}"),))],
                            {"doc_id": doc, "filename": "test.pdf", "sha256": "0" * 64, "page_count": 1}, fingerprint("fixture"))
        return tuple({**row, "source_url": url} for row in made)

    a, b = rows("one", GUEST), rows("two", PLANS)
    plan = index.index("one", a)
    index.index("two", b)
    keys = tuple(row["chunk_id"] for row in a)
    restored = index.restore("one", keys, plan.index_fingerprint)
    assert restored == a
    retriever = index.retriever("one", restored)
    hit, = retriever.hybrid("What does the guide say?", fusion="dbsf")
    assert hit.doc_id == "one" and hit.source_url == GUEST
    wrong = next(point for point in qdrant.points.values() if point.payload["doc_id"] == "two")
    qdrant.foreign = wrong
    with pytest.raises(IndexingError, match="provenance"):
        retriever.hybrid("Some other guide?", fusion="dbsf")
    point = next(point for point in qdrant.points.values() if point.payload["doc_id"] == "one")
    point.payload = {**point.payload, "source_url": PLANS}
    assert index.restore("one", keys, plan.index_fingerprint) is None


def test_markdown_publisher_preserves_headings_links_and_qdrant_payload(tmp_path):
    from rag.indexing.publish_site import prepare

    source = tmp_path / "FirstClub_Website_Knowledge_Base.md"
    source.write_text(
        "# First Club\n\nAbout the service.\n\n"
        "## Plans\n\nRead the plan information.\n\n"
        "**Source:** [Plans](https://first.example/plans#offers)\n"
        "```text\nSource: https://first.example/not-a-source\n```\n\n"
        "Delivery\n--------\n\nRead the delivery information.\n"
        "- Source URL: <https://first.example/delivery>\n\n"
        "## Other\n\n[Ordinary navigation link](https://first.example/other)\n",
        encoding="utf-8",
    )
    settings = Settings(IndexContract(), 12, 0, None, None, None)
    args = SimpleNamespace(
        site="firstclub", name="First Club", frame_origin=["http://127.0.0.1:5500"], source_host=["first.example"],
        pdf_url=None, replace_revision=None, source=source, source_map=None,
    )
    release, plan = prepare(args, settings.contract)
    assert prepare(args, settings.contract) == (release, plan)
    assert release.site_key == "firstclub"
    assert all(chunk["page"] is None and chunk["pdf_sha256"] is None for chunk in plan.chunks)
    assert all(chunk["source_filename"] == source.name for chunk in plan.chunks)
    urls = {tuple(chunk["heading_path"]): chunk["source_url"] for chunk in plan.chunks}
    assert urls == {
        ("First Club",): None,
        ("First Club", "Plans"): "https://first.example/plans#offers",
        ("First Club", "Delivery"): "https://first.example/delivery",
        ("First Club", "Other"): None,
    }

    qdrant = FakeQdrant(collection=SITE_COLLECTION)
    gemini = SimpleNamespace(models=SimpleNamespace(embed_content=lambda **kwargs: SimpleNamespace(
        embeddings=[SimpleNamespace(values=[1.0] * 768) for _ in kwargs["contents"]],
    )))
    index = UploadIndex(qdrant, gemini, SearchSettings(settings), collection=SITE_COLLECTION)
    assert index.index(plan.doc_id, plan.chunks).index_fingerprint == release.version
    rows = index.restore(plan.doc_id, release.chunk_ids, release.version)
    assert rows == plan.chunks
    hits = index.retriever(plan.doc_id, rows).hybrid("What plans are there?", fusion="dbsf")
    matching = [hit for hit in hits if hit.heading_path[-1] == "Plans"]
    assert matching and matching[0].page is None
    assert matching[0].source_url == "https://first.example/plans#offers"


def test_markdown_source_override_uses_null_page_and_rejects_pdf_attachment(tmp_path):
    import json

    from rag.indexing.publish_site import prepare

    source = tmp_path / "firstclub.MD"
    source.write_text("## Plans\n\nChoose a plan.\n", encoding="utf-8")
    sidecar = tmp_path / "sources.json"
    mapped = {"page": None, "heading_path": ["Plans"], "source_url": "https://first.example/plans"}
    sidecar.write_text(json.dumps([mapped]), encoding="utf-8")
    args = SimpleNamespace(
        site="firstclub", name="First Club", frame_origin=["http://127.0.0.1:5500"], source_host=["first.example"],
        pdf_url=None, replace_revision=None, source=source, source_map=sidecar,
    )
    release, plan = prepare(args, IndexContract())
    assert plan.chunks[0]["source_url"] == mapped["source_url"]
    sidecar.write_text(json.dumps([{**mapped, "source_url": "https://first.example/plans#intro"}]), encoding="utf-8")
    new_release, _ = prepare(args, IndexContract())
    assert release.version != new_release.version
    assert release.doc_id != new_release.doc_id
    sidecar.write_text(json.dumps([{**mapped, "page": 1}]), encoding="utf-8")
    with pytest.raises(ValueError, match="invalid key"):
        prepare(args, IndexContract())

    args.pdf_url = "https://first.example/guide.pdf"
    with pytest.raises(ValueError, match="only available for PDF"):
        prepare(args, IndexContract())


@pytest.mark.parametrize("raw", [b"\xffbad", b"\xef\xbb\xbf", b"# Title\x00"])
def test_invalid_markdown_input_is_rejected(raw):
    from rag.ingestion.markdown import markdown_page

    with pytest.raises(ValueError):
        markdown_page(raw)
