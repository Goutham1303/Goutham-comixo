"""Exercise the staged HTTP API locally using a verified artifact and fake providers."""

import argparse
import os
import statistics
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

from fastapi.testclient import TestClient

from deploy import runtime
from evals.validate import MANIFEST_PATH, normalize_whitespace
from rag.agent.service import ChatService
from rag.indexing.inputs import INPUT_ROOT, IndexingError
from rag.retrieval.search import RankedChunk
from rag.storage.chat import MemoryThreads

FIXTURE_TOKEN = "offlinefixturetoken" * 2


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def smoke(root=INPUT_ROOT, manifest=MANIFEST_PATH):
    plan = runtime.verify_artifacts(root, manifest)
    chunk = plan.chunks[0]
    quote = normalize_whitespace(chunk["source_text"])[:180].strip()
    hit = RankedChunk(
        chunk["chunk_id"], chunk["doc_id"], chunk["source_filename"], chunk["pdf_sha256"],
        chunk["page"], tuple(chunk["heading_path"]), chunk["source_text"], chunk["chunk_text"], 1, 1.0, "dbsf",
    )

    class Search:
        def hybrid(self, question, *, fusion):
            require(fusion == "dbsf", "Unexpected retrieval method")
            return [hit]

    class Model:
        def ask(self, stage, instruction, schema, data, turn):
            if stage == "assess":
                value = {
                    "outcome": "answer", "clarification": "", "requested_details": [],
                    "supported_facts": [{"statement": quote, "evidence_ids": [data["evidence"][0]["id"]]}],
                }
            elif stage == "generate":
                value = {"claims": [{"text": quote, "sources": [
                    {"evidence_id": data["evidence"][0]["id"], "quote": quote},
                ]}]}
            elif stage == "verify":
                value = {"supported": [True], "covered": [True], "missing_parts_are_requests": True}
            else:
                raise AssertionError(f"Unexpected fixture graph stage {stage}")
            return schema.model_validate(value)

    @contextmanager
    def service():
        yield ChatService(MemoryThreads(), Model(), Search, collection=plan.collection)

    with TemporaryDirectory() as tmp:
        settings = Path(tmp) / "settings"
        settings.write_text(
            "APP_ENV=dev\nQDRANT_COLLECTION=dev_docs\nLANGFUSE_TRACING_ENVIRONMENT=dev\nTRACE_CONTENT=false\n",
            encoding="utf-8",
        )
        with patch.object(runtime, "ENV_PATH", settings), patch.dict(os.environ, {
            "APP_ENV": "dev", "QDRANT_COLLECTION": "dev_docs", "LANGFUSE_TRACING_ENVIRONMENT": "dev",
            "TRACE_CONTENT": "false", "COOKR_DEV_AUTH_TOKEN": FIXTURE_TOKEN,
        }):
            app = runtime.deployment(service, lambda: runtime.verify_artifacts(root, manifest))
            client = TestClient(app)
            require(client.get("/health/ready").status_code == 503, "API became ready before startup.")

            for _ in range(2):
                with TestClient(app) as active:
                    require(active.get("/health/live").status_code == active.get("/health/ready").status_code == 200,
                            "The API did not pass its probes.")
                    require(active.post("/v1/chat", json={"question": "Quote the document."}).status_code == 401,
                            "The API accepted an unauthenticated chat request.")

                    def query(_):
                        start = perf_counter()
                        result = active.post("/v1/chat", headers={"Authorization": f"Bearer {FIXTURE_TOKEN}"},
                                             json={"question": "Quote an excerpt from the document."})
                        require(result.status_code == 200, f"Fixture chat returned HTTP {result.status_code}.")
                        response = result.json()
                        require(response["outcome"] == "answer" and response["text"] == quote,
                                "Unexpected fixture answer.")
                        citation = response["citations"][0]
                        require((citation["chunk_id"], citation["page"]) == (chunk["chunk_id"], chunk["page"]),
                                "Unexpected fixture citation.")
                        return (perf_counter() - start) * 1000

                    with ThreadPoolExecutor(max_workers=10) as executor:
                        times = list(executor.map(query, range(10)))
                require(client.get("/health/ready").status_code == 503, "API readiness persisted after shutdown.")

            for directory, collection in [(Path(tmp), plan.collection), (root, "wrong")]:
                with patch.dict(os.environ, {"COOKR_COLLECTION": collection}):
                    try:
                        with TestClient(runtime.deployment(service, lambda directory=directory: runtime.verify_artifacts(directory, manifest))):
                            raise AssertionError("Invalid staging artifact was accepted")
                    except IndexingError:
                        pass
    return times


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=INPUT_ROOT)
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    args = parser.parse_args()
    latency = smoke(args.root, args.manifest)
    print(f"10 fixture requests: median {statistics.median(latency):.1f} ms, maximum {max(latency):.1f} ms")
    if os.name == "nt":
        import psutil

        print("Process peak working set bytes:", psutil.Process().memory_info().peak_wset)
    else:
        import resource

        print("Linux process peak RSS KiB:", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
