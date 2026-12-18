"""Prepare a public widget corpus locally, then optionally publish to Qdrant and Neon."""

import argparse
import hashlib
import json
import logging
import re
import sys
from contextlib import ExitStack
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import NAMESPACE_URL, uuid5

import psycopg
from psycopg.rows import dict_row

from rag.agent.settings import direct_database, settings_values
from rag.indexing.inputs import ENV_PATH, HASH, IndexingError
from rag.indexing.providers import gemini_client, qdrant_client
from rag.indexing.uploads import SITE_COLLECTION, UploadIndex, UploadPlan
from rag.ingestion.chunk import DEFAULT_CAP, build_chunks, fingerprint, sections
from rag.ingestion.markdown import markdown_lines, markdown_page
from rag.ingestion.parse import Tesseract, extract_pages
from rag.retrieval.search import load_search_settings
from rag.storage.sites import MAX_CHUNKS, SITE_KEY, SiteRelease, activate, source_url, valid_origin

SOURCE_LINE = re.compile(r"^[ \t]*S\d{2,}[ \t]+(https://\S+)[ \t]*$", re.MULTILINE)
MD_SOURCE = re.compile(
    r"^[ ]{0,3}(?:[-*+][ \t]+)?(?:\*\*|__)?"
    r"Sources?(?:[ \t]+(?:URL|link))?(?:\*\*|__)?[ \t]*:[ \t]*(?:\*\*|__)?[ \t]*(.+)$",
    re.IGNORECASE,
)
MD_LINK = re.compile(r"\[[^\[\]]+\]\(<?(https://[^\s<>()]+)>?\)")
MAX_SOURCE_BYTES = 12 * 1024 * 1024
MAX_PAGES = 100


def markdown_sources(text):
    for line, code in markdown_lines(text):
        if code:
            continue
        line = line.rstrip("\r\n")
        if match := SOURCE_LINE.fullmatch(line):
            yield match[1]
        elif match := MD_SOURCE.fullmatch(line):
            target = match[1].strip()
            if link := MD_LINK.fullmatch(target):
                yield link[1]
            else:
                yield target[1:-1] if target.startswith("<") and target.endswith(">") else target


def read_overrides(path, hosts, *, markdown=False):
    if path is None:
        return {}
    rows = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(rows, list) or len(rows) > MAX_CHUNKS:
        raise ValueError("Source map must be a bounded array of page, heading_path and source_url entries.")
    result = {}
    for row in rows:
        page = row.get("page") if isinstance(row, dict) else None
        valid_page = page is None if markdown else type(page) is int and page >= 1
        if (
            not isinstance(row, dict) or set(row) != {"page", "heading_path", "source_url"}
            or not valid_page
            or not isinstance(row["heading_path"], list)
            or not all(isinstance(title, str) and title.strip() for title in row["heading_path"])
            or not source_url(row["source_url"], hosts)
        ):
            raise ValueError("Source map contains an invalid key or an unapproved HTTPS URL.")
        key = (row["page"], tuple(row["heading_path"]))
        if key in result:
            raise ValueError("Source map contains a duplicate page and heading path.")
        result[key] = row["source_url"]
    return result


def assign_sources(chunks, pages, hosts, overrides, *, markdown=False):
    claimed = set()
    grouped = {}
    for chunk in chunks:
        grouped.setdefault(chunk["page"], []).append(chunk)
    for page in pages:
        source = page.source
        page_chunks = iter(grouped.get(page.number, ()))
        chunk = next(page_chunks, None)
        for section in sections(page):
            key = (None if markdown else page.number, section.heading_path)
            text = source[section.start:section.ends[-1]]
            links = frozenset(markdown_sources(text) if markdown else SOURCE_LINE.findall(text))
            # A section with multiple references requires an explicit attribution.
            url = next(iter(links)) if len(links) == 1 else None
            if key in overrides:
                if key in claimed:
                    raise ValueError("Mapped page and heading identify multiple sections.")
                url = overrides[key]
                claimed.add(key)
            url = url if source_url(url, hosts) else None
            while chunk is not None and chunk["source_start"] < section.ends[-1]:
                chunk["source_url"] = url
                chunk = next(page_chunks, None)
    if set(overrides) != claimed:
        raise ValueError("A source map entry did not match the document's extracted page and heading path.")


def pdf_pages(content, tesseract):
    import pymupdf

    with pymupdf.open(stream=content, filetype="pdf") as pdf:
        page_count = len(pdf)
        if pdf.needs_pass or pdf.is_repaired or not 1 <= page_count <= MAX_PAGES:
            raise ValueError("Use a valid, unlocked PDF with 1–100 pages.")
    pages = extract_pages(content, page_count, Tesseract(executable=tesseract))
    if sum(len(page.source) for page in pages) > 350_000:
        raise ValueError("The PDF has too much extracted text for one widget corpus.")
    return pages


def prepare(args, contract):
    if not SITE_KEY.fullmatch(args.site) or not 1 <= len(args.name.strip()) <= 80:
        raise ValueError("Use a lowercase site key and a display name of at most 80 characters.")
    origins = tuple(sorted(set(args.frame_origin)))
    if not 1 <= len(origins) <= 10 or not all(valid_origin(origin) for origin in origins):
        raise ValueError("Supply exact frame origins, using HTTPS outside loopback.")
    hosts = frozenset(args.source_host)
    if any(not source_url(f"https://{host}", {host}) for host in hosts):
        raise ValueError("Each source host must be a lowercase public hostname.")
    if args.pdf_url and not source_url(args.pdf_url):
        raise ValueError("Use an approved versioned HTTPS URL for the hosted PDF.")
    if args.replace_revision and not HASH.fullmatch(args.replace_revision):
        raise ValueError("Replacement requires the exact registry revision.")
    extension = args.source.suffix.lower()
    markdown = extension == ".md"
    if extension not in {".pdf", ".md"}:
        raise ValueError("Choose a PDF or a UTF-8 Markdown (.md) source.")
    if markdown and args.pdf_url:
        raise ValueError("--pdf-url is only available for PDF releases.")
    with args.source.open("rb") as file:
        content = file.read(MAX_SOURCE_BYTES + 1)
    if not 0 < len(content) <= MAX_SOURCE_BYTES:
        raise ValueError("Choose a source file no larger than 12 MB.")
    if markdown:
        pages = [markdown_page(content)]
        recipe = fingerprint({
            "widget_markdown_pipeline": 1, "token_cap": DEFAULT_CAP,
            "packages": {"bpe-openai": version("bpe-openai")},
        })
    else:
        pages = pdf_pages(content, args.tesseract)
        recipe = fingerprint({
            "widget_pipeline": 1, "token_cap": DEFAULT_CAP,
            "packages": {name: version(name) for name in ("PyMuPDF", "PyMuPDF4LLM", "pymupdf-layout", "bpe-openai")},
        })
    manifest = {
        "doc_id": args.site, "filename": args.source.name, "sha256": hashlib.sha256(content).hexdigest(),
        "page_count": len(pages),
    }
    chunks = build_chunks(pages, manifest, recipe)
    if len(chunks) > MAX_CHUNKS:
        raise ValueError("The source generated too many chunks for one widget corpus.")
    overrides = read_overrides(args.source_map, hosts, markdown=markdown)
    assign_sources(chunks, pages, hosts, overrides, markdown=markdown)
    if markdown:
        for chunk in chunks:
            chunk["page"] = None
            chunk["pdf_sha256"] = None
    # Include source attribution and the vector contract in document identity. Updating links
    # produces a new publication, so readers of the old release keep seeing a consistent corpus.
    identity = uuid5(NAMESPACE_URL, "urn:cookr:widget:" + fingerprint([asdict(contract), chunks]))
    for chunk in chunks:
        chunk["doc_id"] = str(identity)
        chunk["chunk_id"] = fingerprint([str(identity), chunk["chunk_id"]])
    plan = UploadPlan(str(identity), tuple(chunks), contract, SITE_COLLECTION)
    release = SiteRelease(args.site, args.name.strip(), identity, plan.index_fingerprint,
                          tuple(row["chunk_id"] for row in chunks), origins, args.pdf_url)
    return release, plan


def save_artifact(root, release, plan):
    folder = root / release.site_key
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{release.version}.jsonl"
    with NamedTemporaryFile(dir=folder, delete=False, mode="w", encoding="utf-8", newline="\n") as file:
        temp = Path(file.name)
        try:
            for row in plan.chunks:
                file.write(json.dumps(row, ensure_ascii=False) + "\n")
            file.close()
            temp.replace(path)
        finally:
            file.close()
            temp.unlink(missing_ok=True)
    return path


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--site", required=True)
    cli.add_argument("--name", required=True)
    cli.add_argument("--source", "--pdf", dest="source", type=Path, required=True,
                     help="Path to a PDF or UTF-8 Markdown file. --pdf remains an alias.")
    cli.add_argument("--source-host", action="append", default=[])
    cli.add_argument("--source-map", type=Path)
    cli.add_argument("--frame-origin", action="append", required=True)
    cli.add_argument("--pdf-url")
    cli.add_argument("--tesseract", default="tesseract")
    cli.add_argument("--output", type=Path, default=Path("data/processed/sites"))
    cli.add_argument("--replace-revision")
    cli.add_argument("--publish", action="store_true")
    args = cli.parse_args()
    logging.disable(logging.CRITICAL)
    try:
        config = load_search_settings(ENV_PATH, live=args.publish, require_voyage=False)
        release, plan = prepare(args, config.index.contract)
        artifact = save_artifact(args.output, release, plan)
        if args.publish:
            dsn = direct_database(settings_values())
            with ExitStack() as stack:
                qdrant = qdrant_client(config.index)
                stack.callback(qdrant.close)
                gemini = gemini_client(config.index)
                stack.callback(gemini.close)
                index = UploadIndex(qdrant, gemini, config, collection=SITE_COLLECTION)
                # A site becomes active only after the full, fingerprinted Qdrant inventory is verified.
                index.index(plan.doc_id, plan.chunks)
                if index.restore(plan.doc_id, release.chunk_ids, release.version) is None:
                    raise IndexingError("Published vectors could not be verified against the release.")
                conn = stack.enter_context(psycopg.connect(dsn, connect_timeout=5, row_factory=dict_row))
                activate(conn, release, replace_revision=args.replace_revision)
        print(json.dumps({
            "status": "published" if args.publish else "dry_run",
            "site": release.site_key, "version": release.version, "revision": release.revision,
            "chunks": len(plan.chunks), "linked_chunks": sum(row["source_url"] is not None for row in plan.chunks),
            "artifact": str(artifact),
        }))
    except (ValueError, IndexingError) as exc:
        print(f"Site publish failed: {exc}", file=sys.stderr)
        return 1
    except Exception:  # noqa: BLE001 - do not print SDK errors, credentials or connection strings
        print("Site publish failed. Check the source file, dependencies, and development service configuration.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
