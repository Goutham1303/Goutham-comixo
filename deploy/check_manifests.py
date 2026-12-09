"""Check staging manifests offline. Kubernetes admission validation is separate."""

import argparse
import re
from pathlib import Path

import yaml

PIN_NAMES = ("COOKR_RUN_ID", "COOKR_COLLECTION", "COOKR_CORPUS_SHA256")
DIGEST_IMAGE = re.compile(r"(?:localhost(?::[0-9]+)?|[^/\s]+[.:][^/\s]+)/[^@\s]+@sha256:[a-f0-9]{64}")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_manifest_directory(directory, *, release=False):
    resources = [item for path in sorted(directory.glob("*.yaml"))
                 for item in yaml.safe_load_all(path.read_text(encoding="utf-8-sig"))]
    kinds = sorted(item["kind"] for item in resources)
    require(kinds == ["Deployment", "Job", "Job", "Service"], "Expected one Deployment, two Jobs and one Service.")
    pods = {}
    for item in resources:
        require(item["metadata"]["namespace"] == "cookr-staging", "Resource is outside cookr-staging.")
        spec = item["spec"]
        if item["kind"] == "Service":
            require(spec["type"] == "ClusterIP" and spec["selector"] == {"app": "cookr-api"},
                    "Expected an internal Cookr API Service.")
            continue
        pod = spec["template"]["spec"]
        container, = pod["containers"]
        name = container["name"]
        require(name in {"api", "index", "migrate"} and name not in pods, "Unexpected or duplicate container.")
        require(item["kind"] == ("Deployment" if name == "api" else "Job"), f"{name}: wrong workload kind.")
        image = container["image"]
        if release:
            require(DIGEST_IMAGE.fullmatch(image), f"{name}: expected a registry image digest.")
        else:
            require(image == f"cookr-{'index' if name == 'index' else 'api'}:phase7-rc1",
                    f"{name}: unexpected local image tag.")
        security = container["securityContext"]
        require(pod["automountServiceAccountToken"] is False and pod["securityContext"]["runAsNonRoot"] is True
                and security["allowPrivilegeEscalation"] is False and "ALL" in security["capabilities"]["drop"],
                f"{name}: expected staging pod security settings.")
        env = {entry["name"]: entry for entry in container["env"]}
        require(env["APP_ENV"]["value"] == "dev" and env["TRACE_CONTENT"]["value"] == "false",
                f"{name}: expected dev settings and metadata-only traces.")
        volumes = {volume["name"]: volume for volume in pod["volumes"]}
        settings_secret = {"api": "cookr-dev-api", "index": "cookr-dev-index", "migrate": "cookr-dev-migration"}[name]
        require(volumes["settings"]["secret"]["secretName"] == settings_secret, f"{name}: wrong settings Secret.")
        mounts = {mount["name"]: mount for mount in container["volumeMounts"]}
        require(mounts["settings"]["mountPath"] == "/app/.env" and mounts["settings"]["readOnly"] is True,
                f"{name}: settings must be mounted read-only at /app/.env.")
        if name == "api":
            require(env["COOKR_DEV_AUTH_TOKEN"] == {"name": "COOKR_DEV_AUTH_TOKEN", "valueFrom": {
                "secretKeyRef": {"name": settings_secret, "key": "bearer"}}}, "API bearer must come from its Secret.")
            require(mounts["artifacts"]["readOnly"] is True
                    and volumes["artifacts"]["persistentVolumeClaim"]["readOnly"] is True,
                    "API artifacts must be read-only.")
            require("deploy.runtime:app" in container["command"], "API must start the staging application.")
            for probe, endpoint in (("startupProbe", "/health/ready"), ("readinessProbe", "/health/ready"),
                                    ("livenessProbe", "/health/live")):
                require(container[probe]["httpGet"]["path"] == endpoint, f"API: unexpected {probe} path.")
        if name == "index":
            require(spec["parallelism"] == spec["completions"] == 1 and spec["activeDeadlineSeconds"] > 0,
                    "Expected a bounded single-publisher Job.")
            require(container["command"][-2:] == ["-m", "deploy.index_job"], "Unexpected indexing entry point.")
        pods[name] = (image, env)
    require(pods["api"][0] == pods["migrate"][0], "API and migration must use the same API image.")
    pins = tuple(pods["api"][1][name]["value"] for name in PIN_NAMES)
    require(all(re.fullmatch(pattern, value)
                for pattern, value in zip((r"[a-f0-9]{64}", r"dev_docs_v_[a-f0-9]{64}", r"[a-f0-9]{64}"), pins, strict=True)),
            "Invalid API release pins.")
    require(pins == tuple(pods["index"][1][name]["value"] for name in PIN_NAMES),
            "The API and indexing Job must use identical release pins.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path(__file__).with_name("eks"))
    parser.add_argument("--release", action="store_true", help="require digest-pinned registry images")
    args = parser.parse_args()
    try:
        check_manifest_directory(args.directory, release=args.release)
    except (OSError, TypeError, KeyError, yaml.YAMLError):
        parser.exit(1, "Invalid staging manifest structure.\n")
    except ValueError as exc:
        parser.exit(1, f"Invalid staging manifests: {exc}\n")
    print("Validated the staging API, Service, migration Job and indexing Job.")


if __name__ == "__main__":
    main()
