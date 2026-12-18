const byId = (id) => document.getElementById(id);
const fileInput = byId("file");
const question = byId("question");
const transcript = byId("transcript");
const cloudStudio = document.body.dataset.cloudStudio === "true";
let documentInfo = null;
let thread = null;
let sourceUrl = null;
let busy = false;
let retry = null;
const {addMessage, addAnswer, sourceCitation} = createChatRenderer({
  transcript,
  assistantLabel: () => documentInfo?.assistant_label ?? (cloudStudio ? "Assistant" : "Cookr"),
  pdfUrl: () => sourceUrl,
});

function notice(message) {
  byId("notice").textContent = message;
  byId("notice").hidden = !message;
}

function refresh() {
  const ready = documentInfo && (!documentInfo.status || documentInfo.status === "Ready");
  question.disabled = busy || !ready;
  byId("send").disabled = busy || !ready || !question.value.trim();
  byId("upload").disabled = busy;
  byId("drop").disabled = busy;
  byId("new-chat").disabled = busy || !ready;
  byId("retry-index").hidden = documentInfo?.status !== "Failed";
  byId("retry-index").disabled = busy;
}

function resetChat() {
  thread = null;
  retry = null;
  transcript.querySelectorAll(".message").forEach((row) => row.remove());
  byId("welcome").hidden = false;
  question.value = "";
  notice("");
  refresh();
}

function requestError(data) {
  const error = Error(typeof data.detail === "string" ? data.detail : "The request could not be processed.");
  error.canShowExcerpts = data.can_show_excerpts === true;
  return error;
}

function studioFetch(url, options) {
  return fetch(url, {
    method: "POST",
    ...options,
    headers: {"X-Cookr-Studio": "1", ...options.headers},
  });
}

async function request(url, options) {
  const response = await studioFetch(url, options);
  const data = await response.json();
  if (!response.ok) throw requestError(data);
  return data;
}

async function streamAnswer(url, options, onProgress) {
  const response = await studioFetch(url, options);
  if (!response.ok) throw requestError(await response.json());
  return readChatStream(response, onProgress, requestError);
}

function showDocument(data) {
  documentInfo = data;
  const status = byId("top-status");
  status.textContent = data.status ?? "Ready";
  status.dataset.status = data.status ?? "Ready";
  const topSource = byId("top-source");
  topSource.textContent = data.filename;
  topSource.title = data.filename;
  topSource.hidden = false;
  byId("filename").textContent = data.filename;
  byId("document").querySelector(".file-icon").textContent = data.pages == null ? "MD" : "PDF";
  const size = data.pages == null ? "Markdown" : data.pages + (data.pages === 1 ? " page" : " pages");
  byId("pages").textContent = data.status ? data.status + " · " + size : size;
  byId("document").hidden = false;
  byId("drop").hidden = true;
  byId("starters").hidden = Boolean(data.status && data.status !== "Ready");
  question.placeholder = "Ask about this document…";
  refresh();
}

async function waitForIndex(data) {
  showDocument(data);
  while (data.status === "Indexing") {
    notice("Indexing the selected document…");
    await new Promise((resolve) => setTimeout(resolve, 750));
    data = await request("/api/documents/" + data.id, {method: "GET", cache: "no-store"});
    showDocument(data);
  }
  if (data.status === "Failed") {
    notice("Indexing failed. Check the cloud settings, then retry indexing.");
  } else {
    notice(data.skipped ? data.skipped + " page(s) had no selectable text and were skipped." : "");
  }
}

async function loadFile(file) {
  if (!file || busy) return;
  const pdf = file.name.toLowerCase().endsWith(".pdf");
  if (!pdf && !(cloudStudio && file.name.toLowerCase().endsWith(".md"))) {
    return notice(cloudStudio ? "Choose a PDF or Markdown (.md) file." : "Choose a PDF file.");
  }
  if (file.size > 12 * 1024 * 1024) return notice("Choose a file up to 12 MB.");
  busy = true;
  refresh();
  notice("Reading the document…");
  try {
    const data = await request("/api/documents?name=" + encodeURIComponent(file.name), {
      headers: {"Content-Type": pdf ? "application/pdf" : "text/markdown"}, body: file,
    });
    if (sourceUrl) URL.revokeObjectURL(sourceUrl);
    sourceUrl = data.pages == null ? null : URL.createObjectURL(file.slice(0, file.size, "application/pdf"));
    resetChat();
    await waitForIndex(data);
  } catch (error) {
    notice(error.message);
  } finally {
    busy = false;
    fileInput.value = "";
    refresh();
    if (documentInfo) question.focus();
  }
}

function addExcerptAction(message, documentId, pdfUrl, text) {
  const button = document.createElement("button");
  button.type = "button";
  button.className = "excerpt-action";
  const kind = pdfUrl ? "PDF" : "Markdown";
  button.textContent = "Show " + kind + " excerpts";
  const panel = document.createElement("section");
  panel.className = "excerpt-panel";
  panel.setAttribute("aria-live", "polite");
  button.addEventListener("click", async () => {
    button.disabled = true;
    panel.textContent = "Searching this " + kind + " document…";
    try {
      const data = await request("/api/documents/" + documentId + "/excerpts", {
        headers: {"Content-Type": "application/json"}, body: JSON.stringify({question: text}),
      });
      if (!message.isConnected) return;
      const label = document.createElement("strong");
      label.textContent = kind + " excerpts · Local text search";
      panel.replaceChildren(label);
      if (!data.excerpts.length) {
        const empty = document.createElement("p");
        empty.textContent = "No relevant excerpts were found in this document.";
        panel.append(empty);
      }
      for (const excerpt of data.excerpts) {
        const sources = document.createElement("div");
        sources.className = "sources";
        sources.append(sourceCitation(excerpt, pdfUrl));
        const quote = document.createElement("blockquote");
        quote.textContent = excerpt.text;
        panel.append(sources, quote);
      }
      button.hidden = true;
      transcript.scrollTop = transcript.scrollHeight;
    } catch (error) {
      panel.textContent = error.message;
      button.disabled = false;
    }
  });
  message.append(button, panel);
}

async function send(event) {
  event.preventDefault();
  const text = question.value.trim();
  if (!text || busy || !documentInfo || (documentInfo.status && documentInfo.status !== "Ready")) return;
  busy = true;
  notice("");
  byId("welcome").hidden = true;
  if (!retry || retry.text !== text) {
    addMessage("user", text);
    retry = {text, key: crypto.randomUUID()};
  }
  retry.failure?.remove();
  question.value = "";
  refresh();
  const waiting = addMessage("assistant", "Reading the evidence…");
  waiting.classList.add("pending");
  waiting.setAttribute("role", "status");
  try {
    const url = "/api/documents/" + documentInfo.id + "/chat";
    const options = {
      headers: {"Content-Type": "application/json", "Idempotency-Key": retry.key},
      body: JSON.stringify({question: text, thread_id: thread}),
    };
    const answer = cloudStudio
      ? await streamAnswer(url + "/stream", options, (message) => { waiting.lastChild.textContent = message; })
      : await request(url, options);
    thread = answer.thread_id;
    retry = null;
    waiting.remove();
    addAnswer(answer);
  } catch (error) {
    waiting.remove();
    question.value = text;
    if (error.canShowExcerpts) {
      retry.failure = addMessage("failed", error.message);
      addExcerptAction(retry.failure, documentInfo.id, sourceUrl, text);
    } else {
      notice(error.message);
    }
  } finally {
    busy = false;
    refresh();
    question.focus();
  }
}

byId("upload").addEventListener("click", () => fileInput.click());
byId("retry-index").addEventListener("click", async () => {
  if (busy || documentInfo?.status !== "Failed") return;
  busy = true;
  refresh();
  try {
    await waitForIndex(await request("/api/documents/" + documentInfo.id + "/retry", {}));
  } catch (error) {
    notice(error.message);
  } finally {
    busy = false;
    refresh();
  }
});
byId("drop").addEventListener("click", () => fileInput.click());
fileInput.addEventListener("change", () => loadFile(fileInput.files[0]));
byId("new-chat").addEventListener("click", resetChat);
const drop = byId("drop");
drop.addEventListener("dragover", (event) => { event.preventDefault(); drop.classList.add("drag"); });
drop.addEventListener("dragleave", () => drop.classList.remove("drag"));
drop.addEventListener("drop", (event) => {
  event.preventDefault();
  drop.classList.remove("drag");
  loadFile(event.dataTransfer.files[0]);
});
for (const button of byId("starters").querySelectorAll("button")) {
  button.addEventListener("click", () => {
    question.value = button.textContent;
    refresh();
    question.focus();
  });
}
question.addEventListener("input", refresh);
question.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    byId("composer").requestSubmit();
  }
});
byId("composer").addEventListener("submit", send);
