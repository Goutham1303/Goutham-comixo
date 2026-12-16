# Cookr staging checks

Run commands from the repository root. The Kubernetes API workload starts `deploy.runtime:app`. The indexing job starts `python -m deploy.index_job`. Studio is a separate local application.

## Offline checks

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -m deploy.check_manifests
& $py -m pytest -q tests/unit
```

The unit suite creates a small synthetic artifact, exports a read-only bundle layout and exercises the staging HTTP app with fake providers and in-memory threads. For an existing release bundle, run `python -m deploy.fixture_smoke --root <bundle>` with its three release pins set.

To run the separate live infrastructure smoke from the repository root, use `python -m tests.integration.provider_smoke`. It checks OpenRouter structured chat, direct Gemini embeddings, Qdrant and Neon. Voyage, the pooled Neon endpoint and Langfuse are checked when configured. The smoke uses the same environment-over-file precedence as the backend. Test the configured chat provider with an authenticated staging chat request, to exercise retrieval, verification and persistence together.

## Staging release

1. Build the API and index images. The container commands use `python` on the image PATH and expect application sources under `/app`. The API image needs `deploy/runtime.py` and the index image needs `deploy/runtime.py` plus `deploy/index_job.py`.
2. Render a release-specific copy of `deploy/eks` using fully qualified registry image digests. Use the same API digest for the API Deployment and migration Job. Set unique Job names for the release.
3. Verify the release copy using `python -m deploy.check_manifests --release --directory <release-directory>`. Validate that copy with the intended cluster’s server-side dry run before applying it.
4. Provision the three Secrets and input, work and immutable artifact PVCs described in the staging runbook. Keep the API artifact volume read-only and mount the contents of the exported bundle at the volume root. Match the run ID, collection and corpus hash in the API and index manifests to that release.
5. Run the migration Job, then the indexing Job. Wait for each to succeed before rolling out the API. Verify readiness and make an authenticated staging request.

The mounted settings file must explicitly contain `APP_ENV=dev`, `QDRANT_COLLECTION=dev_docs` and `LANGFUSE_TRACING_ENVIRONMENT=dev`. The pod must also set `APP_ENV=dev`. Use metadata-only tracing in staging. Recreate affected workloads when rotating the mounted settings or bearer so the new pod reads them. Keep `COOKR_DEV_AUTH_TOKEN` for internal staging clients. Production identity and production provider resources are separate release requirements.

Official Kubernetes references for [images](https://kubernetes.io/docs/concepts/containers/images/), [Secrets](https://kubernetes.io/docs/concepts/configuration/secret/) and [health probes](https://kubernetes.io/docs/concepts/workloads/pods/probes/).
