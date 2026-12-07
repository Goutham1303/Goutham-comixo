"""Offline ASGI smoke using the mounted artifact and in-memory provider substitutes."""
import argparse
import os
import statistics
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from fastapi.testclient import TestClient

from deploy import runtime
from rag.agent.service import ChatService
from rag.indexing.inputs import INPUT_ROOT, IndexingError
from rag.retrieval.search import RankedChunk
from rag.storage.chat import MemoryThreads


def smoke(root=INPUT_ROOT):
    plan = runtime.verify_artifacts(root)
    chunk = plan.chunks[0]
    quote = chunk["source_text"][:800].strip()
    citation = {key: chunk[key] for key in (
        "chunk_id", "doc_id", "source_filename", "pdf_sha256", "page", "heading_path",
    )}

    class Search:
        def hybrid(self, question, fusion):
            return [RankedChunk(chunk["chunk_id"], chunk["doc_id"], chunk["source_filename"],
                                chunk["pdf_sha256"], chunk["page"], tuple(chunk["heading_path"]),
                                chunk["source_text"], chunk["chunk_text"], 1, 1.0, fusion)]

    class Model:
        def ask(self, stage, instruction, schema, data, turn):
            if stage == "resolve":
                value = {"action": "verbatim", "text": ""}
            elif stage == "assess":
                value = {"outcome": "answer", "clarification": "",
                         "supported_facts": [{"statement": quote[:220], "evidence_ids": [data["evidence"][0]["id"]]}],
                         "requested_details": [{"detail": "excerpt", "status": "answered"}]}
            elif stage == "generate":
                value = {"claims": [{"text": quote, "sources": [{"evidence_id": data["evidence"][0]["id"],
                                                                  "quote": quote}]}]}
            else:
                assert stage == "verify"
                value = {"supported": [True], "covered": [True], "missing_parts_are_requests": True}
            return schema.model_validate(value)

    @contextmanager
    def service():
        yield ChatService(MemoryThreads(), Model(), Search, collection=plan.collection)

    with tempfile.TemporaryDirectory() as tmp:
        settings = Path(tmp) / "settings"
        settings.write_text("APP_ENV=dev\nQDRANT_COLLECTION=dev_docs\nLANGFUSE_TRACING_ENVIRONMENT=dev\n")
        with patch.object(runtime, "ENV_PATH", settings), patch.dict(os.environ, {
            "APP_ENV": "dev", "COOKR_DEV_AUTH_TOKEN": "a" * 32
        }):
            app = runtime.deployment(service, lambda: runtime.verify_artifacts(root))
            assert TestClient(app).get("/health/ready").status_code == 503
            with TestClient(app) as client:
                assert client.get("/health/live").status_code == client.get("/health/ready").status_code == 200

                def query(_):
                    start = perf_counter()
                    result = client.post("/v1/chat", headers={"Authorization": "Bearer " + "a" * 32},
                                         json={"question": "Quote an excerpt from the document."})
                    assert result.status_code == 200
                    response = result.json()
                    assert response["outcome"] == "answer"
                    assert response["text"] == quote and response["text"] in chunk["source_text"]
                    assert response["citations"] == [citation]
                    return (perf_counter() - start) * 1000

                with ThreadPoolExecutor(10) as executor:
                    times = list(executor.map(query, range(10)))
            for directory, collection in [(Path(tmp), plan.collection), (root, "wrong")]:
                with patch.dict(os.environ, {"COOKR_COLLECTION": collection}):
                    try:
                        with TestClient(runtime.deployment(service, lambda directory=directory: runtime.verify_artifacts(directory))):
                            raise AssertionError("invalid artifact accepted")
                    except IndexingError:
                        pass
            with patch.dict(os.environ, {"APP_ENV": "prod"}):
                try:
                    runtime.require_staging()
                except IndexingError:
                    pass
                else:
                    raise AssertionError("production accepted development credentials")
    return times


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=INPUT_ROOT)
    latency = smoke(parser.parse_args().root)
    print(f"10 fixture requests: median {statistics.median(latency):.1f} ms, maximum {max(latency):.1f} ms")
    if os.name == "nt":
        import psutil
        print("Process peak working set bytes:", psutil.Process().memory_info().peak_wset)
    else:
        import resource
        print("Linux process peak RSS KiB:", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
