const byId = (id) => document.getElementById(id);
const transcript = byId("transcript");
const question = byId("question");
const suggestions = [...document.querySelectorAll("[data-question]")];
const initialWelcome = byId("welcome");
const site = new URL(location.href).searchParams.get("site");
const endPoint = (path) => "/widget/" + path + "?" + new URLSearchParams({site});
let session = null;
let pdf = null;
let thread = null;
let pending = null;
let busy = false;
let parentOrigin = null;
let displayName = "Assistant";
const {addMessage, addAnswer} = createChatRenderer({
  transcript, assistantLabel: () => displayName, pdfUrl: () => pdf,
});

function refresh() {
  question.disabled = busy || !session;
  byId("send").disabled = busy || !session || !question.value.trim();
  byId("new-chat").disabled = busy || !session;
  for (const suggestion of suggestions) suggestion.disabled = busy || !session;
}

function showError(message, retry) {
  byId("error-message").textContent = message;
  byId("chat-error").hidden = !message;
  byId("retry").hidden = !retry;
}

function requestError(result, status) {
  const error = new Error(result?.message || "Chat is temporarily unavailable.");
  error.status = status;
  return error;
}

async function post(path, headers, data, onProgress) {
  const response = await fetch(endPoint(path), {
    method: "POST", cache: "no-store", credentials: "omit",
    headers: {"Content-Type": "application/json", ...headers}, body: JSON.stringify(data),
  });
  if (!response.ok) {
    const result = await response.json().catch(() => null);
    throw requestError(result, response.status);
  }
  if (onProgress && response.headers.get("content-type")?.includes("application/x-ndjson")) {
    return readChatStream(response, onProgress, (result, status) => requestError(result, status ?? result.status));
  }
  return response.json();
}

async function connect({focus = false, clear = false} = {}) {
  if (busy) return;
  busy = true;
  refresh();
  try {
    const result = await post("session", {}, {});
    if (clear) resetConversation();
    session = result.token;
    displayName = result.display_name;
    document.title = "Ask " + displayName;
    byId("widget-title").textContent = document.title;
    byId("widget-description").textContent = "Answers from the " + displayName + " guide";
    question.placeholder = "Ask about " + displayName + "…";
    pdf = result.pdf_url;
    showError("");
  } catch (error) {
    showError(error.status ? error.message : "Couldn’t connect to chat.", true);
  } finally {
    busy = false;
    refresh();
    if (focus && session) question.focus({preventScroll: true});
  }
}

function resetConversation() {
  thread = null;
  pending = null;
  transcript.replaceChildren(initialWelcome);
  initialWelcome.hidden = false;
  question.value = "";
  showError("");
  refresh();
}

async function send(text) {
  if (busy || !session || !text) return;
  if (pending?.text !== text) {
    addMessage("user", text);
    pending = {text, key: crypto.randomUUID()};
  }
  initialWelcome.hidden = true;
  question.value = "";
  busy = true;
  refresh();
  showError("");
  const working = addMessage("assistant", "");
  working.classList.add("pending");
  const progress = document.createElement("span");
  progress.className = "chat-progress";
  progress.setAttribute("role", "status");
  progress.textContent = "Starting chat…";
  working.append(progress);
  let recoverable = false;
  try {
    const answer = await post("chat", {
      Accept: "application/x-ndjson",
      Authorization: "Bearer " + session,
      "Idempotency-Key": pending.key,
    }, {question: text, thread_id: thread}, (message) => {
      if (progress.textContent !== message) progress.textContent = message;
    });
    thread = answer.thread_id;
    pending = null;
    working.remove();
    addAnswer(answer);
  } catch (error) {
    working.remove();
    question.value = text;
    if (error.status === 401) {
      session = null;
      showError("This chat expired. Reconnect to start a new conversation.", true);
    } else if (error.status === 404) {
      pending = null;
      showError("This conversation is unavailable. Use New conversation to start again.");
    } else {
      recoverable = true;
      showError(error.status ? error.message : "The connection dropped. Please retry.", true);
    }
  } finally {
    busy = false;
    refresh();
    if (recoverable) byId("retry").focus({preventScroll: true});
    else if (session) question.focus({preventScroll: true});
    else byId("retry").focus({preventScroll: true});
  }
}

byId("composer").addEventListener("submit", (event) => {
  event.preventDefault();
  send(question.value.trim());
});
question.addEventListener("input", refresh);
question.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    byId("composer").requestSubmit();
  }
});
for (const suggestion of suggestions) {
  suggestion.addEventListener("click", () => send(suggestion.dataset.question));
}
byId("new-chat").addEventListener("click", () => {
  resetConversation();
  question.focus({preventScroll: true});
});
byId("retry").addEventListener("click", () => {
  if (!session) connect({focus: true, clear: Boolean(pending)});
  else send(question.value.trim());
});
function close() {
  if (parentOrigin) window.parent.postMessage({type: "cookr:close"}, parentOrigin);
}
window.addEventListener("message", (event) => {
  if (window.parent !== window && event.source === window.parent && event.data?.type === "cookr:open") {
    parentOrigin = event.origin;
    byId("close").hidden = false;
    if (session && !busy) question.focus({preventScroll: true});
    else byId("close").focus({preventScroll: true});
  }
});
byId("close").addEventListener("click", close);
window.addEventListener("keydown", (event) => {
  if (event.key === "Escape") close();
});
connect();
