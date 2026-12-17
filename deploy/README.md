# Phase 7 staging runbook

Run PowerShell from the repository root. All manifests target an existing `cookr-staging` namespace. This staging adapter intentionally accepts only explicit dev configuration. The immutable corpus manifest ships in both images. The application root in Linux is /app. Production promotion needs the decisions below.

## Runtime contract

- The API uses the locked base dependencies. python-dotenv is available through pydantic-settings. The imports of ingestion.chunk and evals.validate supply hashing, schema and text helpers. Their tokenizer and PDF imports are lazy. The graph also imports the optional OpenAI adapter. No extras are necessary for the API.
- The indexer adds the locked index extra for PyMuPDF4LLM, PyMuPDF, layout and BPE, plus OS Tesseract and English language data. The Job processes the single PDF named by evals/corpus.json. Mount the raw directory and development labels only into this workload. Ingestion uses labels for its coverage report and publication checks two labelled smoke queries. Supply other OCR languages explicitly if a revised corpus requires them.
- Existing settings readers open /app/.env. Provide an environment-specific Secret key named settings as a read-only file, including explicit APP_ENV=dev, QDRANT_COLLECTION=dev_docs and LANGFUSE_TRACING_ENVIRONMENT=dev. Also set APP_ENV=dev in the pod environment. Use separate Secret objects for the API, migration and indexer. Keep the synthetic/local development bearer restricted to trusted internal staging clients.
- API settings require OPENROUTER_API_KEY and OPENROUTER_CHAT_MODEL for chat, GEMINI_API_KEY for embeddings, QDRANT_URL, a read-only QDRANT_API_KEY, DATABASE_DIRECT_URL for rag-dev and metadata-only dev Langfuse credentials (LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY, LANGFUSE_BASE_URL). The process reads COOKR_DEV_AUTH_TOKEN separately from Secret key bearer. Set REQUEST_TIMEOUT_SECONDS=30, CHAT_PROVIDER_TIMEOUT_SECONDS=12, GRAPH_RECURSION_LIMIT=16 and PROVIDER_MAX_RETRIES=1. DATABASE_URL is the pooled URL for ordinary application SQL. The checkpoint saver and migration use the direct TLS endpoint. Provision the migration account with schema privileges and the API account with the necessary runtime table privileges.
- Indexer settings need the dev Gemini and write-capable dev Qdrant credentials and the same index contract. GEMINI_EMBEDDING_MODEL=gemini-embedding-001, EMBEDDING_DIMENSIONS=768, named dense cosine and BM25 sparse fields, cloud inference and IDF. Keep all publishers on one shared writable work PVC. An exclusive outer lock covers ingestion through publication; the existing publisher takes a separate indexing/publisher.lock. Investigate abandoned locks against active pods and workstation publishers before removal.
- The API reads an immutable release PVC at /app/data/processed/cookr. It contains current.json and one runs/<run-id> directory with chunks.jsonl, ingestion_report.json and coverage.sha256. The digest sidecar allows reconstruction of the original run fingerprint without supplying evaluation data. Startup validates the corpus identity, physical pages, chunk inventory, run digest, expected physical collection, live alias, schema, point inventory and smoke receipt. It opens the checkpoint pool and checks migrated tables. Only then does the app mount chat and become ready. Probes read local state. The index check is once per process. A new release or external alias change requires a controlled rollout. Readiness does not continuously attest remote health.
- Startup has a 90-second provider budget and a two-minute Kubernetes startup probe window. One worker per pod drains with a 40-second Uvicorn graceful timeout and a 50-second termination grace period. API requests start at 250m CPU and 256Mi memory. The indexer requests 500m and 384Mi. Both have a 512Mi container limit. These are initial scheduling settings.

## Verified offline on Windows

```powershell
$py = '.\.venv\Scripts\python.exe'
$uv = '.\.venv\Scripts\uv.exe'
& $uv lock --check --offline
& $uv sync --locked --offline --dry-run --extra index --extra dev --extra eval
& $py -m pytest tests/unit -q -p no:cacheprovider
& $py -m deploy.check_manifests
$env:APP_ENV='dev'
$env:COOKR_RUN_ID='818db9436fcf042a78aed70ff43dbd748cd300277a443538ddb512d02cef111d'
$env:COOKR_COLLECTION='dev_docs_v_6854073d83d875f82346606d2a4566b20ec4702ad84ac3c019b0982723869995'
$env:COOKR_CORPUS_SHA256='36c2ca8a233403724b43a98395a144f417e32c98b8e60ec6dd975845390cf64b'
& $py -m deploy.export_artifact --destination data/processed/phase7
$bundle = (Resolve-Path "data/processed/phase7/$env:COOKR_RUN_ID").Path
& $py -m deploy.fixture_smoke --root $bundle
& $py -m rag.indexing --dry-run
```

The YAML check parses all four resources and checks staging invariants with PyYAML. Kubernetes OpenAPI and admission validation remain pending. Docker, kubectl and kubeconform were unavailable here. Git reported no repository metadata. The clean-directory smoke repeated with only the API image source files, mounted artifact and fixture harness, using the host Python environment. It served ten concurrent requests in median 46.2 ms, maximum 49.1 ms, with a peak process working set of 180,600,832 bytes.

84 unit tests passed. The offline index dry run validated 103 chunks with zero embedding calls and zero upserts. Ten concurrent in-process TestClient requests with fake models, fake retrieval and in-memory checkpoints produced cited responses. One Windows fixture run measured median 47.4 ms, maximum 49.7 ms and process peak working set 180,883,456 bytes. The process high-water mark includes startup. This fixture also checks uninitialized readiness, missing artifacts, a mismatched collection and rejection of production settings. Linux container and real EKS measurements remain pending.

## Local container checks pending Docker

The build downloads pinned Python packages, base layers and OS packages as needed. The smoke commands run with networking disabled. Use the exported bundle and variables above. The fixture harness is a read-only test mount and is absent from the normal image.

```powershell
docker build -f Dockerfile.api -t cookr-api:phase7-rc1 .
docker build -f Dockerfile.index -t cookr-index:phase7-rc1 .
$fixture = (Resolve-Path deploy/fixture_smoke.py).Path
docker run --rm --network none -e COOKR_RUN_ID -e COOKR_COLLECTION -e COOKR_CORPUS_SHA256 --mount "type=bind,src=$bundle,dst=/app/data/processed/cookr,readonly" --mount "type=bind,src=$fixture,dst=/app/deploy/fixture_smoke.py,readonly" cookr-api:phase7-rc1 python -m deploy.fixture_smoke
docker run --rm --network none cookr-api:phase7-rc1 python -c "import os,shutil,importlib.util as u; import deploy.runtime; assert os.getuid()!=0 and not shutil.which('tesseract') and all(u.find_spec(x) is None for x in ['pymupdf','pymupdf4llm','bpe_openai','fastembed','torch','pytest'])"
$raw=(Resolve-Path data/raw).Path
$labels=(Resolve-Path evals/golden.jsonl).Path
$output = (New-Item -ItemType Directory -Path (Join-Path 'data/processed' ('phase7-container-ingestion-' + [guid]::NewGuid().ToString('N')))).FullName
docker run --rm --network none --mount "type=bind,src=$raw,dst=/fixtures/raw,readonly" --mount "type=bind,src=$labels,dst=/fixtures/golden.jsonl,readonly" --mount "type=bind,src=$output,dst=/output" cookr-index:phase7-rc1 python -m rag.ingestion --manifest /app/evals/corpus.json --corpus-dir /fixtures/raw --dataset /fixtures/golden.jsonl --output-dir /output
if ($LASTEXITCODE -ne 0) { throw 'Container ingestion failed' }
$run = (Get-Content -Raw "$output/current.json" | ConvertFrom-Json).run
$chunkHash = (Get-FileHash "$output/$run/chunks.jsonl" -Algorithm SHA256).Hash.ToLowerInvariant()
[PSCustomObject]@{
    RunId = Split-Path -Leaf $run
    RunMatchesRelease = (Split-Path -Leaf $run) -eq $env:COOKR_RUN_ID
    ChunksSha256 = $chunkHash
    ChunksMatchRelease = $chunkHash -eq '2d3c5bdb49caf3b2a2b87fec876897b546cf4f4634988907d555be2e71ea5283'
}
```

## Authorized staging only

Prepare the signed immutable API and index image digests in the approved registry. Replace both local image tags in a release-specific copy of deploy/eks with the exact registry@sha256 references (including the API image in migrate.yaml). Populate the versioned input PVC with raw/<corpus filename> and golden.jsonl. Provide the shared index work PVC and the three staging Secrets described above. For the API PVC, copy the **contents** of the exported run-specific bundle to the volume root, snapshot it and mount read-only. Bind each PVC to the intended release and namespace. Restrict cluster ingress and RBAC. Confirm the context against the intended staging account.

Archive the rendered manifests, both image digests, artifact run ID, corpus and chunks hashes, Qdrant alias and verified physical target, migration version and previous working release together. Current chunks SHA-256 is 2d3c5bdb49caf3b2a2b87fec876897b546cf4f4634988907d555be2e71ea5283. The API manifest carries the run, corpus hash and physical target. A changed package, OCR setting or platform can produce a different ingestion identity. Review that run and update the release pins and PVC together before attempting publication. The index Job verifies the resulting local plan against its release pins before calling the publisher. The publisher stages and verifies the physical version, runs dense and sparse retrieval smoke checks, stores its receipt, then switches the alias. Retain the old physical collection and its artifact.

```powershell
# Set RELEASE_DIR to the directory of digest-pinned manifests.
$r=$env:RELEASE_DIR
kubectl config current-context
# Offline validation with a preinstalled official Kubernetes schema cache
kubeconform -strict -summary -schema-location $env:KUBE_SCHEMA_TEMPLATE $r
# Later against the intended cluster
kubectl apply --dry-run=server -f $r
kubectl apply -f "$r/migrate.yaml"
kubectl -n cookr-staging wait --for=condition=complete job/cookr-migrate-phase7 --timeout=3m
kubectl apply -f "$r/index.yaml"
kubectl -n cookr-staging wait --for=condition=complete job/cookr-index-phase7 --timeout=31m
kubectl apply -f "$r/api.yaml"
kubectl -n cookr-staging rollout status deployment/cookr-api --timeout=5m
kubectl -n cookr-staging port-forward service/cookr-api 8080:80
# Second terminal
Invoke-RestMethod http://localhost:8080/health/ready
```

Stop on any failed command. Use unique migration/index Job names for later releases. Independently verify migration and publication reports. Schedule about ten concurrent real queries, including multi-turn and deadline cases, with the approved staging identity. Capture per-container cgroup memory.peak (or equivalent high-water metric), latency percentiles, restarts and OOM events for API and representative PDF/OCR jobs. The review targets **under 500,000,000 bytes** under representative load.

## Rollback and retention

Serialize alias changes with all publishers. Verify the recorded previous physical target and its artifact/receipt, and confirm the current target still belongs to the release being rolled back. For an existing alias use the atomic alias operation below in an authorized PowerShell session. Supply the expected current and previous target and a short-lived staging publisher credential via the environment. Roll back with the archived previous API manifest to restore both its image digest and matching mount/pins. Check database migration compatibility first.

```powershell
$base=$env:STAGING_QDRANT_URL
$headers=@{'api-key'=$env:STAGING_PUBLISHER_KEY}
$current=(Invoke-RestMethod "$base/aliases" -Headers $headers).result.aliases | Where-Object alias_name -eq dev_docs
if (!$current -or $current.collection_name -ne $env:EXPECTED_CURRENT_COLLECTION) { throw 'Alias changed' }
$old=$env:PREVIOUS_COLLECTION
if ($old -notmatch '^dev_docs_v_[a-f0-9]{64}$') { throw 'Invalid previous collection' }
$body=@{actions=@(@{delete_alias=@{alias_name='dev_docs'}},@{create_alias=@{alias_name='dev_docs';collection_name=$old}})} | ConvertTo-Json -Depth 6
Invoke-RestMethod "$base/collections/aliases" -Method Post -Headers $headers -ContentType application/json -Body $body
kubectl apply -f "$env:PREVIOUS_RELEASE_DIR/api.yaml"
kubectl -n cookr-staging rollout status deployment/cookr-api --timeout=5m
```

Agree on retention periods, audit requirements and the rollback window first. A separately authorized scheduled job should select expired inactive threads in batches, lock each thread, remove its LangGraph checkpoints, blobs, writes, receipts and ownership rows transactionally, and verify replay/deletion behavior. Protect active threads and retry safely. Inventory index versions against live aliases, deployed image/artifact tuples and rollback holds before pruning. Test dry-run inventories and restoration in staging before enabling scheduled deletion.

## Release gates

Phase 6 is quota-paused at 19/48 development completions. Keep the failures and deferrals for review. Complete the development answer evaluation, review citations and claim faithfulness, and confirm partial/abstention behavior. The older evaluation used direct Gemini. The current chat candidate uses OpenRouter for generation and grading, DBSF and at most five chunks without Voyage. Start a new evaluation checkpoint for the OpenRouter candidate. Dharmesh's review specifies Gemini 3.8 Flash generation, Flash-Lite grading and Voyage reranking and allows the winning fusion. The owner must approve the exact shipping model and reranker, evaluate the agreed configuration, freeze the release identity and acceptance criteria, then run the 12 held-out cases.

Production remains blocked. The owner must specify the identity provider, issuer/audience and stable user-to-thread authorization mapping. Implement and verify that adapter before enabling production chat. The current settings, publisher, smoke receipt checks, alias and trace environment are development-specific. Production needs isolated OpenRouter credentials for chat and Gemini credentials for embeddings, prod_docs in an isolated Qdrant target, rag-prod direct and pooled Neon URLs with separate migration/runtime privileges, prod Langfuse settings and environment-specific publication and rollback tests. The staging startup rejects APP_ENV=prod. Require approved data retention, licensing, secret rotation, rollback rehearsal and measured EKS capacity before rollout.
