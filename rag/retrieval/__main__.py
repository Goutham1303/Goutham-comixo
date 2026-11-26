"""Retrieve one question from the verified Cookr development index."""

import argparse
import json
import logging
import sys
import warnings
from dataclasses import asdict

from evals.validate import MANIFEST_PATH
from rag.indexing.inputs import ENV_PATH, INPUT_ROOT, IndexingError, load_index_input
from rag.retrieval.search import load_search_settings
from rag.retrieval.session import search_session


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question")
    parser.add_argument("--method", choices=("dense", "bm25", "rrf", "rrf_voyage", "dbsf", "dbsf_voyage"), default="rrf")
    args = parser.parse_args()
    logging.disable(logging.CRITICAL)
    warnings.simplefilter("ignore")
    try:
        if not args.question.strip():
            raise IndexingError("a nonempty question is required")
        rerank = args.method.endswith("_voyage")
        settings = load_search_settings(ENV_PATH, live=True, require_voyage=rerank)
        plan = load_index_input(INPUT_ROOT, MANIFEST_PATH, settings.index.contract)
        with search_session(plan, settings) as (retriever, _):
            if args.method == "dense":
                hits = retriever.dense(args.question)
            elif args.method == "bm25":
                hits = retriever.sparse(args.question)
            else:
                hits = retriever.hybrid(args.question, args.method.split("_")[0])
                if rerank:
                    hits = retriever.rerank(args.question, hits)
            report = {
                "collection": retriever.collection, "method": args.method,
                "results": [asdict(hit) for hit in hits[:settings.final_k]],
            }
    except IndexingError as exc:
        print(f"Retrieval failed: {exc}", file=sys.stderr)
        return 1
    except Exception:  # noqa: BLE001 - avoid passing SDK tracebacks to the terminal
        print("Retrieval failed during local IO or response validation", file=sys.stderr)
        return 1
    print(json.dumps(report, ensure_ascii=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
