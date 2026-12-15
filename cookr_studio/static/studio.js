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
let answerSequence = 0;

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
  if (!response.body) throw Error("The chat connection closed. Please retry.");
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let pending = "";
  try {
    while (true) {
      const {done, value} = await reader.read();
      if (done) throw Error("The chat connection closed. Please retry.");
      const lines = (pending + value).split("\n");
      pending = lines.pop();
      for (const line of lines) {
        if (!line) continue;
        const event = JSON.parse(line);
        if (event.type === "progress") onProgress(event.message);
        if (event.type === "answer") return event.data;
        if (event.type === "error") throw requestError(event.data);
      }
    }
  } finally {
    await reader.cancel().catch(() => {});
    reader.releaseLock();
  }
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

function sourceCitation(citation, pdfUrl) {
  const pdf = citation.page != null;
  const linkedPdf = pdf && Boolean(pdfUrl);
  const element = document.createElement(linkedPdf ? "a" : "span");
  const heading = (citation.heading_path ?? []).map((name) => name.trim()).filter(Boolean).join(" › ");
  const label = pdf ? "PDF page " + citation.page : citation.source_filename;
  element.textContent = heading ? label + " · " + heading : label;
  if (linkedPdf) {
    element.href = pdfUrl + "#page=" + citation.page;
    element.target = "_blank";
    element.rel = "noopener noreferrer";
    element.title = citation.source_filename;
  }
  return element;
}

function messageArticle(role) {
  const row = document.createElement("article");
  row.className = "message " + role;
  if (role === "assistant") {
    const label = document.createElement("div");
    label.className = "message-label";
    label.textContent = documentInfo?.assistant_label ?? (cloudStudio ? "Assistant" : "Cookr");
    row.append(label);
  }
  return row;
}

function appendMessage(row) {
  transcript.append(row);
  transcript.scrollTop = transcript.scrollHeight;
  return row;
}

function addMessage(role, text, citations = []) {
  const row = messageArticle(role);
  row.append(document.createTextNode(text));
  if (citations.length) {
    const sources = document.createElement("div");
    sources.className = "sources";
    for (const citation of citations) {
      sources.append(sourceCitation(citation, sourceUrl));
    }
    row.append(sources);
  }
  return appendMessage(row);
}

function usablePresentation(answer) {
  const p = answer.presentation;
  if (!p || !Array.isArray(answer.citations) || typeof p.message !== "string" || !Array.isArray(p.claims) ||
      !Array.isArray(p.limitations) || !Array.isArray(p.notices)) return false;
  if (p.message && p.claims.length) return false;
  const strings = [...p.limitations, ...p.notices];
  if (!strings.every((text) => typeof text === "string" && text.trim())) return false;
  if (!p.claims.every((claim) => claim && typeof claim.text === "string" && claim.text.trim() &&
      Array.isArray(claim.citation_indices) && claim.citation_indices.length > 0 &&
      claim.citation_indices.every((index) => Number.isInteger(index) && answer.citations[index]))) return false;
  const body = p.message || p.claims.map((claim) => claim.text).join("\n");
  return [body, p.limitations.join("\n"), ...p.notices].filter(Boolean).join("\n\n") === answer.text;
}

function appendCallout(body, heading, lines, kind) {
  if (!lines.length) return;
  const panel = document.createElement("div");
  panel.className = "answer-callout " + kind;
  const label = document.createElement("strong");
  label.textContent = heading;
  panel.append(label);
  if (lines.length > 1) {
    const list = document.createElement("ul");
    for (const text of lines) {
      const item = document.createElement("li");
      item.textContent = text;
      list.append(item);
    }
    panel.append(list);
  } else {
    const paragraph = document.createElement("p");
    paragraph.textContent = lines[0];
    panel.append(paragraph);
  }
  body.append(panel);
}

function addAnswer(answer) {
  if (!usablePresentation(answer)) {
    return addMessage("assistant", answer.text, Array.isArray(answer.citations) ? answer.citations : []);
  }
  const {claims, message, limitations, notices} = answer.presentation;
  const row = messageArticle("assistant");
  row.classList.add("answer");
  const heading = row.querySelector(".message-label");
  if (answer.outcome === "partial_answer") {
    const status = document.createElement("span");
    status.className = "answer-status";
    status.textContent = "Partial answer";
    heading.append(status);
  }
  const body = document.createElement("div");
  body.className = "answer-body";
  row.append(body);
  const sourcePrefix = "answer-source-" + (++answerSequence) + "-";

  if (message) {
    const paragraph = document.createElement("p");
    paragraph.textContent = message;
    body.append(paragraph);
  }

  const list = claims.length > 1 ? document.createElement("ul") : null;
  if (list) {
    list.className = "answer-points";
    body.append(list);
  }
  for (const claim of claims) {
    const element = document.createElement(list ? "li" : "p");
    element.append(document.createTextNode(claim.text));
    for (const index of claim.citation_indices) {
      const citation = answer.citations[index];
      const marker = document.createElement("a");
      const label = citation.page != null ? "PDF page " + citation.page : citation.source_filename;
      marker.className = "citation-marker";
      marker.textContent = index + 1;
      marker.setAttribute("aria-label", "Source " + (index + 1) + ", " + label);
      marker.title = label;
      if (citation.page != null && sourceUrl) {
        marker.href = sourceUrl + "#page=" + citation.page;
        marker.target = "_blank";
        marker.rel = "noopener noreferrer";
      } else {
        marker.href = "#" + sourcePrefix + index;
      }
      element.append(marker);
    }
    (list ?? body).append(element);
  }
  appendCallout(body, "What the source doesn’t specify", limitations, "limitation");
  appendCallout(body, "Scope note", notices, "scope");

  if (answer.citations.length) {
    const sources = document.createElement("div");
    sources.className = "answer-sources";
    const label = document.createElement("strong");
    label.textContent = answer.citations.length === 1 ? "Source" : "Sources";
    const links = document.createElement("ol");
    links.className = "source-list";
    answer.citations.forEach((citation, index) => {
      const item = document.createElement("li");
      item.id = sourcePrefix + index;
      const entry = sourceCitation(citation, sourceUrl);
      const number = document.createElement("span");
      number.className = "source-number";
      number.textContent = index + 1;
      entry.prepend(number);
      item.append(entry);
      links.append(item);
    });
    sources.append(label, links);
    row.append(sources);
  }
  return appendMessage(row);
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
