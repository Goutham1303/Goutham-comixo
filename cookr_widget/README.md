# Embed a published chat widget

The widget serves public guides. A site key such as `cookr` resolves to an active version in Neon's `cookr_widget_sites` table. Versioned chunks and their source URLs live in the separate `cookr_widget_corpora_v1` collection in Qdrant. Each turn filters the dense and sparse searches by the published document ID. Studio keeps its internal upload and pinned-PDF workflows.

## Publish Cookr in development

Use a writable development Qdrant credential, your Gemini embedding key, and a development Neon direct URL authorized for setup and publication. Run from the repo root in Windows PowerShell:

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -m rag.storage setup
$publish = @(
  '-m', 'rag.indexing.publish_site',
  '--site', 'cookr', '--name', 'Cookr',
  '--pdf', '.\data\raw\Cookr_Detailed_Website_Knowledge_Base.pdf',
  '--source-host', 'cookr.in',
  '--frame-origin', 'http://127.0.0.1:5500'
)
& $py @publish
# Review the local artifact and linked chunk count. Then publish to the dev services.
& $py @publish --publish
```

The first invocation is a dry run. The command only activates the Neon row after Qdrant confirms and verifies the full version. For a replacement, supply `--replace-revision` with the **active registry revision** returned by the previous publication. Concurrent changes to the active row cause the replacement to fail safely. The same release can be published again without inserting duplicate chunks. A failed publish can leave an inactive Qdrant version. Keep retired versions for rollback until your team has a retention process.

Only publish approved public content. The PDF itself stays local unless your team hosts an approved version and supplies its URL with `--pdf-url`. When using a hosted PDF, use an immutable URL for these exact bytes.

### Publish another site

Run the same command with its own `--site`, `--name`, `--pdf`, `--source-host`, and `--frame-origin`. Repeat `--source-host` or `--frame-origin` to approve more than one value. Use exact lowercase source hostnames. The command accepts Cookr-style `S20 https://…` lines within sections. For other PDFs or ambiguous sections, pass `--source-map` with explicit mappings:

```json
[
  {
    "page": 8,
    "heading_path": ["Subscription requests and add-ons", "Duration and quantity"],
    "source_url": "https://cookr.in/food-subscription-guest.html"
  }
]
```

Use the exact full heading path from the dry-run artifact. An explicit mapping may include a verified HTML fragment. Sections with no reliable approved source retain PDF page and section information. The answer inherits URLs from the supporting indexed chunks, and the shared renderer shows **View PDF** when a PDF is available and **View on website** when the citation has a URL.


### Publish an existing Markdown guide

Pass the local Markdown file directly. A Studio upload remains in its own collection, so publishing this file creates the widget version and site registration. This first command is a dry run:

```powershell
$py = '.\.venv\Scripts\python.exe'
$firstClub = @(
  '-m', 'rag.indexing.publish_site',
  '--site', 'firstclub', '--name', 'First Club',
  '--source', 'C:\path\to\FirstClub_Website_Knowledge_Base.md',
  '--frame-origin', 'http://127.0.0.1:5500'
)
& $py @firstClub
# Once the dry run succeeds, publish using the same options:
& $py @firstClub --publish
```

Use UTF-8 Markdown. Citations use the filename and heading path, with no PDF page number. The publisher recognises section-local source lines such as `Source: https://example.com/page` or `**Source:** [Plans](https://example.com/plans)`. Add the exact approved hostname with `--source-host` to include links. If your sources are documented another way, pass `--source-map` with `"page": null` and the full Markdown heading path. The publisher skips ambiguous links unless you supply an explicit mapping. `--pdf-url` applies only to PDFs. Keep using `--pdf` or use `--source` for the existing PDF workflow.

## Run the widget and local host

```powershell
$env:COOKR_WIDGET_ORIGIN = 'http://127.0.0.1:8766'
$env:COOKR_WIDGET_FRAME_ANCESTORS = 'http://127.0.0.1:5500'
$env:COOKR_WIDGET_SESSION_SECRET = .\.venv\Scripts\python.exe -c "import secrets; print(secrets.token_hex(32))"
.\.venv\Scripts\python.exe -m uvicorn cookr_widget.app:app --host 127.0.0.1 --port 8766
```

Open a second terminal:

```powershell
.\.venv\Scripts\python.exe -m http.server 5500 --bind 127.0.0.1 --directory cookr_widget/demo
```

Open [the demo host](http://127.0.0.1:5500). The two origins exercise the iframe behavior. A site is frameable only from the intersection of its registry frame origins and the widget process allowlist. The launcher loads the iframe on first click, keeps it on close, and streams progress before the verified answer. Opening a registered site doesn’t require the legacy local pinned artifacts.

## Hosted embed

```html
<script defer src="https://chat.example.com/widget/assets/launcher.js"
        data-site="cookr" data-label="Ask Cookr"></script>
```

Use the API image with a separate service command of `uvicorn cookr_widget.app:app --host 0.0.0.0 --port 8000 --workers 1`. Provide the existing cloud service settings, the exact HTTPS widget origin, a persistent signing secret from a secret store, and a global frame allowlist. Give the runtime a read-only Qdrant key and allow it to read the registry. The publisher needs separate write credentials. The runtime also needs the existing Neon chat privileges. If the host sets a Content Security Policy, allow the widget origin in its script, style, and frame directives. Disable proxy buffering for `/widget/chat`.

Tokens bind to the site and corpus version. When the active version changes, an old token is rejected and the visitor reconnects to start a new chat. This keeps context from one guide version out of another. URLs and release pointers are operator-approved configuration. The iframe allowlist controls embedding and does not provide access control for private guides. Built-in traffic limits are per process. Put shared gateway limits in place before adding replicas or enabling public traffic, and agree on chat history retention before launch.
