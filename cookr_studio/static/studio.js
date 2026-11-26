const byId = (id) => document.getElementById(id);
const fileInput = byId("file");
const question = byId("question");
const transcript = byId("transcript");
let documentInfo = null;
let thread = null;
let sourceUrl = null;
let busy = false;
let retry = null;

function notice(message) {
  byId("notice").textContent = message;
  byId("notice").hidden = !message;
}

function refresh() {
  question.disabled = busy || !documentInfo;
  byId("send").disabled = busy || !documentInfo || !question.value.trim();
  byId("upload").disabled = busy;
  byId("drop").disabled = busy;
  byId("new-chat").disabled = busy || !documentInfo;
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

async function request(url, options) {
  const response = await fetch(url, {
    method: "POST",
    ...options,
    headers: {"X-Cookr-Studio": "1", ...options.headers},
  });
  const data = await response.json();
  if (!response.ok) {
    const error = Error(typeof data.detail === "string" ? data.detail : "The request could not be processed.");
    error.canShowExcerpts = data.can_show_excerpts === true;
    throw error;
  }
  return data;
}

async function loadFile(file) {
  if (!file || busy) return;
  if (!file.name.toLowerCase().endsWith(".pdf")) return notice("Choose a PDF file.");
  if (file.size > 12 * 1024 * 1024) return notice("Choose a PDF up to 12 MB.");
  busy = true;
  refresh();
  notice("Reading PDF…");
  try {
    const data = await request("/api/documents?name=" + encodeURIComponent(file.name), {
      headers: {"Content-Type": "application/pdf"}, body: file,
    });
    documentInfo = data;
    if (sourceUrl) URL.revokeObjectURL(sourceUrl);
    sourceUrl = URL.createObjectURL(file);
    resetChat();
    byId("top-status").textContent = data.filename;
    byId("filename").textContent = data.filename;
    byId("pages").textContent = data.pages + (data.pages === 1 ? " page" : " pages");
    byId("document").hidden = false;
    byId("drop").hidden = true;
    byId("starters").hidden = false;
    question.placeholder = "Ask about this PDF…";
    if (data.skipped) notice(data.skipped + " page(s) had no selectable text and were skipped.");
  } catch (error) {
    notice(error.message);
  } finally {
    busy = false;
    fileInput.value = "";
    refresh();
    if (documentInfo) question.focus();
  }
}

function pdfPageLink(citation, pdfUrl) {
  const link = document.createElement("a");
  link.textContent = "PDF page " + citation.page;
  link.href = pdfUrl + "#page=" + citation.page;
  link.target = "_blank";
  link.rel = "noopener noreferrer";
  link.title = citation.source_filename;
  return link;
}

function addMessage(role, text, citations = []) {
  const row = document.createElement("article");
  row.className = "message " + role;
  if (role === "assistant") {
    const label = document.createElement("span");
    label.className = "message-label";
    label.textContent = "Cookr";
    row.append(label);
  }
  row.append(document.createTextNode(text));
  if (citations.length) {
    const sources = document.createElement("div");
    sources.className = "sources";
    for (const citation of citations) {
      sources.append(pdfPageLink(citation, sourceUrl));
    }
    row.append(sources);
  }
  transcript.append(row);
  transcript.scrollTop = transcript.scrollHeight;
  return row;
}

function addExcerptAction(message, documentId, pdfUrl, text) {
  const button = document.createElement("button");
  button.type = "button";
  button.className = "excerpt-action";
  button.textContent = "Show PDF excerpts";
  const panel = document.createElement("section");
  panel.className = "excerpt-panel";
  panel.setAttribute("aria-live", "polite");
  button.addEventListener("click", async () => {
    button.disabled = true;
    panel.textContent = "Searching this PDF…";
    try {
      const data = await request("/api/documents/" + documentId + "/excerpts", {
        headers: {"Content-Type": "application/json"}, body: JSON.stringify({question: text}),
      });
      if (!message.isConnected) return;
      const label = document.createElement("strong");
      label.textContent = "PDF excerpts · Local text search";
      panel.replaceChildren(label);
      if (!data.excerpts.length) {
        const empty = document.createElement("p");
        empty.textContent = "No relevant excerpts were found in this PDF.";
        panel.append(empty);
      }
      for (const excerpt of data.excerpts) {
        const sources = document.createElement("div");
        sources.className = "sources";
        const link = pdfPageLink(excerpt, pdfUrl);
        const heading = excerpt.heading_path.join(" › ");
        link.textContent = "PDF page " + excerpt.page + (heading ? " · " + heading : "");
        sources.append(link);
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
  if (!text || busy || !documentInfo) return;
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
  try {
    const answer = await request("/api/documents/" + documentInfo.id + "/chat", {
      headers: {"Content-Type": "application/json", "Idempotency-Key": retry.key},
      body: JSON.stringify({question: text, thread_id: thread}),
    });
    thread = answer.thread_id;
    retry = null;
    waiting.remove();
    addMessage("assistant", answer.text, answer.citations);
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
