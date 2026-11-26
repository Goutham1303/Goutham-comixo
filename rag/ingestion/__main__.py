"""Publish a local chunk dataset and development evidence coverage report."""

import argparse
import hashlib
import json
import os
import sys
from importlib.metadata import version
from pathlib import Path
from statistics import mean
from tempfile import NamedTemporaryFile, TemporaryDirectory

from evals.validate import (
    CORPUS_DIR,
    GOLDEN_PATH,
    MANIFEST_PATH,
    read_cases,
    read_manifest,
)
from rag.ingestion.chunk import DEFAULT_CAP, ENCODING, build_chunks, fingerprint
from rag.ingestion.coverage import development_coverage
from rag.ingestion.parse import Tesseract, extract_pages, verified_pdf_bytes

DEFAULT_OUTPUT = CORPUS_DIR.parent / "processed" / "cookr"
PIPELINE_VERSION = 1


def json_bytes(value, *, indent=None):
    return (json.dumps(value, ensure_ascii=False, indent=indent) + "\n").encode("utf-8")


def publish(output, files):
    run_id = fingerprint({name: hashlib.sha256(contents).hexdigest() for name, contents in files.items()})
    runs = output / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    run = runs / run_id
    if not run.exists():
        with TemporaryDirectory(dir=runs) as temp:
            staging = Path(temp) / "run"
            staging.mkdir()
            for name, contents in files.items():
                (staging / name).write_bytes(contents)
            try:
                staging.rename(run)
            except OSError:
                if not run.exists():
                    raise
    if any((run / name).read_bytes() != contents for name, contents in files.items()):
        raise ValueError(f"existing output differs from the validated run at {run}")

    # A single atomic pointer replacement exposes all artifacts together.
    with NamedTemporaryFile(dir=output, delete=False) as pending:
        temp_pointer = Path(pending.name)
        try:
            pending.write(json_bytes({"run": f"runs/{run_id}"}))
            pending.close()
            os.replace(temp_pointer, output / "current.json")
        finally:
            pending.close()
            temp_pointer.unlink(missing_ok=True)
    return run


def ingest(manifest_path, corpus_dir, dataset_path, output, cap, ocr):
    manifest = read_manifest(manifest_path)
    pdf = verified_pdf_bytes(manifest, corpus_dir)
    rows, errors = read_cases(dataset_path)
    if errors:
        raise ValueError("\n".join(errors))
    settings = {
        "pipeline_version": PIPELINE_VERSION,
        "max_tokens": cap,
        "tokenizer": ENCODING,
        "packages": {
            name: version(name) for name in ("PyMuPDF", "PyMuPDF4LLM", "pymupdf-layout", "bpe-openai")
        },
        "ocr": {
            "engine": ocr.executable, "language": ocr.language, "dpi": ocr.dpi,
            "tessdata_dir": str(ocr.tessdata_dir) if ocr.tessdata_dir is not None else None,
        },
    }
    pipeline_fingerprint = fingerprint(settings)
    pages = extract_pages(pdf, manifest["page_count"], ocr)
    chunks = build_chunks(pages, manifest, pipeline_fingerprint, cap)
    coverage = development_coverage((case for _, case in rows), pages, chunks, manifest["doc_id"])
    tokens = [chunk["token_count"] for chunk in chunks]
    report = {
        "source": manifest,
        "pipeline_fingerprint": pipeline_fingerprint,
        "settings": settings,
        "pages_read": [page.number for page in pages],
        "ocr_pages": [page.number for page in pages if page.ocr],
        "table_pages": [page.number for page in pages if any(block.table for block in page.blocks)],
        "warnings": [{"page": page.number, "message": warning} for page in pages for warning in page.warnings],
        "chunk_count": len(chunks),
        "tokens": {"min": min(tokens), "max": max(tokens), "mean": round(mean(tokens), 2), "total": sum(tokens)},
        "development_coverage": coverage["counts"],
    }
    run = publish(output, {
        "chunks.jsonl": b"".join(json_bytes(chunk) for chunk in chunks),
        "ingestion_report.json": json_bytes(report, indent=2),
        "development_coverage.json": json_bytes(coverage, indent=2),
    })
    return run, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument("--corpus-dir", type=Path, default=CORPUS_DIR)
    parser.add_argument("--dataset", type=Path, default=GOLDEN_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_CAP)
    parser.add_argument("--tesseract", default="tesseract", help="Tesseract executable or path")
    parser.add_argument("--ocr-language", default="eng", help="Tesseract languages, e.g. eng+tam")
    parser.add_argument("--tessdata-dir", type=Path)
    args = parser.parse_args()
    ocr = Tesseract(executable=args.tesseract, language=args.ocr_language, tessdata_dir=args.tessdata_dir)
    try:
        if args.max_tokens < 1:
            raise ValueError("max tokens must be a positive integer")
        run, report = ingest(args.manifest, args.corpus_dir, args.dataset, args.output_dir, args.max_tokens, ocr)
    except (OSError, ValueError, RuntimeError, ImportError, KeyError, TypeError) as exc:
        print(f"Ingestion failed: {exc}", file=sys.stderr)
        return 1
    print(f"Published {report['chunk_count']} chunks from {len(report['pages_read'])} physical pages to {run}")
    print(f"Maximum tokens: {report['tokens']['max']}; OCR pages: {len(report['ocr_pages'])}")
    print("Development evidence: " + ", ".join(f"{name}={count}" for name, count in report["development_coverage"].items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
