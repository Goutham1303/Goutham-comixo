# Embed the Cookr chat widget

The widget is a separate chat-only app. It searches the same verified, pinned Cookr corpus as the API. It accepts only `?site=cookr`, and visitors cannot upload a file or select a collection. Publishing a new corpus still uses the existing ingestion and indexing workflow. Restart the widget after a release to pick up the published index.

## Local demo on Windows

Use the existing OpenRouter chat, Gemini embeddings, Qdrant, processed Cookr artifacts, and direct Neon connection settings. If the development database has not been set up for the current repo version, run the existing `python -m rag.storage setup` command first.

Run this from the repo root in PowerShell. The local signing key lasts for the lifetime of this shell. A restart with a new key expires any previous widget sessions.

```powershell
$env:COOKR_WIDGET_ORIGIN = 'http://127.0.0.1:8766'
$env:COOKR_WIDGET_FRAME_ANCESTORS = 'http://127.0.0.1:5500'
$env:COOKR_WIDGET_SESSION_SECRET = .\.venv\Scripts\python.exe -c "import secrets; print(secrets.token_hex(32))"
.\.venv\Scripts\python.exe -m uvicorn cookr_widget.app:app --host 127.0.0.1 --port 8766
```

In a second PowerShell terminal at the repo root, serve the demo host:

```powershell
.\.venv\Scripts\python.exe -m http.server 5500 --bind 127.0.0.1 --directory cookr_widget/demo
```

Open [the demo host](http://127.0.0.1:5500) and click **Ask Cookr** at the bottom right. The two ports exercise a cross-origin iframe. Use the exact addresses above. To open the chat directly, visit [the widget page](http://127.0.0.1:8766/widget?site=cookr).

## Attach it to your website

Add this tag to the host page with your deployed widget origin:

```html
<script defer src="https://chat.example.com/widget/assets/launcher.js" data-site="cookr"></script>
```

The launcher loads its stylesheet and opens `/widget?site=cookr` in the iframe on first click. It keeps the conversation when the panel closes and reopens. Reloading the host page starts a new chat. The widget streams stage updates, then displays the complete verified answer. Disable response buffering for `/widget/chat` on your proxy so progress reaches the iframe as it happens. If the host has a Content Security Policy, permit the widget origin in its `script-src`, `style-src`, and `frame-src` directives.

## Hosted staging

The API image includes the widget. Run a separate service from that image, with its command set to `uvicorn cookr_widget.app:app --host 0.0.0.0 --port 8000 --workers 1`. Publish it behind HTTPS, mount the same verified ingestion artifacts, and supply the existing development staging service credentials. The backend still uses the repository's development index and storage configuration. Use isolated, approved services and agree on chat-history retention before opening it to public traffic.

| Setting | Required value |
| --- | --- |
| `COOKR_WIDGET_ORIGIN` | The widget's exact scheme, hostname, and port if nondefault. Use HTTPS outside loopback. |
| `COOKR_WIDGET_FRAME_ANCESTORS` | Space-delimited list of exact site origins allowed to embed the widget. Include every ancestor origin for nested frames. |
| `COOKR_WIDGET_SESSION_SECRET` | A random 32-byte key as 64 hex characters. Inject it from a secret store. |
| `COOKR_WIDGET_PDF_URL` | Optional URL of an approved copy of the same pinned PDF, preferably a versioned HTTPS URL. Without it, citation markers jump to the answer's source list, which shows page and section. |

The iframe opens an eight-hour session with its own signed token and conversation owner. It keeps that token in memory and sends it only to its own chat API. Widget scope events record reasons without excerpts, and widget traces exclude chat content. The existing Neon conversation history still stores user questions for follow-ups.

Built-in rate and concurrency limits are per process. Run one worker for the demo. Apply shared rate limits at the gateway before scaling to multiple workers or replicas and trust forwarded client IPs only from your proxy. Limit request size and enforce appropriate timeouts at the gateway. The iframe origin allowlist controls which pages can frame the UI. Anonymous traffic can still reach a public API, so keep provider spend and request limits in place.
