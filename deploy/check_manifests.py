"""Check staging manifest invariants offline with PyYAML."""
from pathlib import Path

import yaml


def main():
    docs = [doc for path in sorted(Path(__file__).with_name("eks").glob("*.yaml"))
            for doc in yaml.safe_load_all(path.read_bytes())]
    assert len(docs) == 4
    for doc in docs:
        assert doc["metadata"]["namespace"] == "cookr-staging"
        spec = doc["spec"]
        if doc["kind"] == "Service":
            assert spec["type"] == "ClusterIP" and spec["selector"] == {"app": "cookr-api"}
            continue
        pod = spec["template"]["spec"]
        container, = pod["containers"]
        name = container["name"]
        image = "index" if name == "index" else "api"
        assert container["image"] == f"cookr-{image}:phase7-rc1"
        assert container["resources"]["limits"]["memory"] == "512Mi"
        assert pod["securityContext"]["runAsNonRoot"]
        volumes = {v["name"]: v for v in pod["volumes"]}
        assert volumes["settings"]["secret"]["secretName"].startswith("cookr-dev-")
        if name == "api":
            assert volumes["artifacts"]["persistentVolumeClaim"]["readOnly"]
            assert container["readinessProbe"]["httpGet"]["path"] == "/health/ready"
        if name == "index":
            assert spec["parallelism"] == spec["completions"] == 1
            assert spec["backoffLimit"] == 1 and spec["activeDeadlineSeconds"] > 0
    print("Validated staging Deployment, ClusterIP Service, migration Job and indexing Job.")


if __name__ == "__main__":
    main()
