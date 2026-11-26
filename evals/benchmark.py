"""Reproducible development retrieval benchmark with resumable stage artifacts."""

import argparse
import hashlib
import json
import logging
import sys
import warnings
from contextlib import contextmanager
from importlib.metadata import version
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter, sleep

from evals.retrieval_scoring import method_paths, summarize
from evals.validate import CORPUS_DIR, GOLDEN_PATH, MANIFEST_PATH, case_errors
from rag.indexing.inputs import ENV_PATH, INPUT_ROOT, IndexingError, load_index_input
from rag.ingestion.chunk import fingerprint
from rag.ingestion.parse import verified_pdf_bytes
from rag.retrieval.search import FUSIONS, load_search_settings
from rag.retrieval.session import search_session

BENCHMARK_VERSION = 1
OUTPUT = GOLDEN_PATH.parent / "results" / "phase4"
SMOKE_IDS = ("cookr-010", "cookr-006")


def development_cases(data, corpus, *, smoke=False):
    cases = []
    seen = set()
    for line in data.decode("utf-8-sig").split("\n"):
        if not line.strip():
            continue
        case = json.loads(line)
        if case["split"] != "dev":
            continue
        if smoke and case["id"] not in SMOKE_IDS:
            continue
        if list(case_errors(case, corpus, None)) or case["id"] in seen:
            raise IndexingError("golden.jsonl has an invalid or duplicate development case")
        cases.append(case)
        seen.add(case["id"])
    if not cases or (smoke and seen != set(SMOKE_IDS)):
        raise IndexingError("requested development cases are missing from the golden dataset")
    return cases


def write_text(path, content):
    with NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf-8", newline="\n") as temp:
        pending = Path(temp.name)
        try:
            temp.write(content)
            temp.close()
            pending.replace(path)
        finally:
            temp.close()
            pending.unlink(missing_ok=True)


def write_json(path, value):
    write_text(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


@contextmanager
def benchmark_lock(directory):
    directory.mkdir(parents=True, exist_ok=True)
    lock = directory / "benchmark.lock"
    try:
        lock.touch(exist_ok=False)
    except FileExistsError:
        raise IndexingError("benchmark checkpoint is already in use") from None
    try:
        yield
    finally:
        lock.unlink()


class Benchmark:
    def __init__(self, retriever, checkpoint, fusions, *, voyage_interval=0):
        self.retriever = retriever
        self.path = checkpoint
        self.fusions = fusions
        self.states = json.loads(checkpoint.read_bytes()) if checkpoint.exists() else {}
        self.throttled = set()
        self.unsupported = {}
        self.embedding_cache = {}
        self.voyage_interval = voyage_interval
        self.voyage_last = None

    def attempts(self, provider):
        if provider == "gemini":
            return sum(self.retriever.gemini_attempts.values())
        if provider == "voyage":
            return self.retriever.voyage_attempts
        return self.retriever.reader.attempts["query_points"]

    def stage(self, state, name, provider, action):
        current = state["stages"].get(name, {})
        if current.get("status") == "ok":
            return current["result"]
        if provider in self.throttled or name in self.unsupported:
            return None
        if provider == "voyage" and self.voyage_last is not None:
            delay = self.voyage_last + self.voyage_interval - perf_counter()
            if delay > 0:
                sleep(delay)
        before, started = self.attempts(provider), perf_counter()
        try:
            value = action()
        except IndexingError as exc:
            error = str(exc)
            if "HTTP 429" in error:
                self.throttled.add(provider)
            if error.startswith("unsupported "):
                self.unsupported[name] = error
            entry = {"status": "failed", "error": error}
        else:
            entry = {"status": "ok", "result": value}
        elapsed, calls = perf_counter() - started, self.attempts(provider) - before
        if provider == "voyage" and calls:
            self.voyage_last = started
        entry.update(seconds=elapsed)
        state["stages"][name] = entry
        state["attempts"].append({
            "stage": name, "provider": provider, "status": entry["status"], "seconds": elapsed, "calls": calls,
            **({"error": entry["error"]} if "error" in entry else {}),
        })
        write_json(self.path, self.states)
        return entry.get("result")

    def run_case(self, case_id, question):
        state = self.states.setdefault(case_id, {"stages": {}, "attempts": []})
        retriever = self.retriever
        vector = self.stage(
            state, "embedding", "gemini",
            lambda: self.embedding_cache[question] if question in self.embedding_cache else retriever.embedding(question),
        )
        if vector is not None:
            self.embedding_cache[question] = vector
            self.stage(
                state, "dense", "qdrant",
                lambda: [hit.reference() for hit in retriever.dense(question, vector=vector)],
            )
        self.stage(state, "bm25", "qdrant", lambda: [hit.reference() for hit in retriever.sparse(question)])
        if vector is None:
            return
        for fusion in self.fusions:
            self.stage(
                state, fusion, "qdrant",
                lambda fusion=fusion: [hit.reference() for hit in retriever.hybrid(question, fusion, vector=vector)],
            )

    def run_rerank(self, case_id, question, fusion):
        state = self.states[case_id]
        fused = state["stages"].get(fusion, {})
        if fused.get("status") == "ok":
            candidates = [self.retriever.restore(ref) for ref in fused["result"]]
            self.stage(
                state, f"{fusion}_voyage", "voyage",
                lambda: [hit.reference() for hit in self.retriever.rerank(question, candidates)],
            )


def bench_description(plan, settings, dataset_hash, cases, fusions):
    return {
        **plan.describe(), "benchmark_version": BENCHMARK_VERSION, "golden_sha256": dataset_hash,
        "split": "dev", "query_policy": "verbatim_question", "case_ids": [case["id"] for case in cases],
        "case_count": len(cases), "evidence_annotations": sum(len(case["evidence"]) for case in cases),
        "follow_up_cases": [case["id"] for case in cases if "follow_up" in case["tags"]],
        "settings": settings.describe(), "fusion_methods": list(fusions),
        "packages": {name: version(name) for name in ("qdrant-client", "google-genai", "voyageai")},
    }


def run_benchmark(plan, cases, settings, description, fusions, output, *, voyage_interval=0):
    cluster_hash = hashlib.sha256(settings.index.qdrant_url.encode()).hexdigest()
    bench_dir = output / fingerprint({"benchmark": description, "endpoint_hash": cluster_hash})
    with benchmark_lock(bench_dir), search_session(plan, settings) as (retriever, pin):
        bench = Benchmark(retriever, bench_dir / "checkpoint.json", fusions, voyage_interval=voyage_interval)
        for index, case in enumerate(cases, 1):
            bench.run_case(case["id"], case["question"])
            if index % 8 == 0 or index == len(cases):
                print(f"Retrieved {index}/{len(cases)} development cases", file=sys.stderr, flush=True)
        for fusion in fusions:
            for index, case in enumerate(cases, 1):
                bench.run_rerank(case["id"], case["question"], fusion)
                if "voyage" in bench.throttled:
                    print(f"Voyage rate limit reached during {fusion} reranking; checkpoint saved", file=sys.stderr)
                    break
                if index % 8 == 0 or index == len(cases):
                    print(f"Processed {index}/{len(cases)} cases for {fusion} reranking", file=sys.stderr, flush=True)
            if "voyage" in bench.throttled:
                break
        summary, rankings = summarize(cases, bench.states, plan.chunks, fusions)
        for method, ranks in rankings.items():
            write_json(bench_dir / f"{method}.rankings.json", ranks)
            write_text(
                bench_dir / f"{method}.scored.jsonl",
                "".join(json.dumps(case, ensure_ascii=False) + "\n" for case in cases if case["id"] in ranks),
            )
        complete = all(item["status"] == "complete" for item in summary["methods"].values())
        report = {
            **description, "status": "complete" if complete else "incomplete",
            "index_verification_this_invocation": pin, "throttled_providers_this_invocation": sorted(bench.throttled),
            "voyage_interval_seconds_this_invocation": voyage_interval,
            "unsupported_configurations_this_invocation": bench.unsupported, **summary,
        }
        write_json(bench_dir / "report.json", report)
    return bench_dir, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="run the subscription and Ambattur development cases")
    parser.add_argument("--rrf-only", action="store_true", help="omit the optional DBSF comparisons")
    parser.add_argument("--voyage-interval", type=float, default=0, help="minimum seconds between Voyage requests (0–60)")
    parser.add_argument("--output-root", type=Path, default=OUTPUT)
    args = parser.parse_args()
    logging.disable(logging.CRITICAL)
    warnings.simplefilter("ignore")
    try:
        if not isfinite(args.voyage_interval) or not 0 <= args.voyage_interval <= 60:
            raise IndexingError("--voyage-interval must be between 0 and 60 seconds")
        settings = load_search_settings(ENV_PATH, live=not args.dry_run, require_voyage=True)
        plan = load_index_input(INPUT_ROOT, MANIFEST_PATH, settings.index.contract)
        dataset = GOLDEN_PATH.read_bytes()
        cases = development_cases(dataset, plan.corpus, smoke=args.smoke)
        fusions = ("rrf",) if args.rrf_only else FUSIONS
        description = bench_description(plan, settings, hashlib.sha256(dataset).hexdigest(), cases, fusions)
        if args.dry_run:
            try:
                verified_pdf_bytes(plan.corpus, CORPUS_DIR)
            except (OSError, ValueError):
                raise IndexingError("the local corpus PDF is unreadable or differs from the manifest SHA-256") from None
            print(json.dumps({**description, "methods": list(method_paths(fusions))}, ensure_ascii=True, indent=2))
            return 0
        directory, report = run_benchmark(
            plan, cases, settings, description, fusions, args.output_root, voyage_interval=args.voyage_interval,
        )
    except IndexingError as exc:
        print(f"Benchmark failed: {exc}", file=sys.stderr)
        return 1
    except Exception:  # noqa: BLE001 - avoid echoing provider credentials in tracebacks
        print("Benchmark failed during local IO or response validation", file=sys.stderr)
        return 1
    print(f"Benchmark {report['status']}: {directory / 'report.json'}")
    for name, item in report["methods"].items():
        scores = item["at_5"]
        print(f"{name}: {item['completed_cases']}/{len(cases)} completed; Recall@5={scores['recall']}; MRR@5={scores['mrr']}")
    return 0 if report["status"] == "complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())
