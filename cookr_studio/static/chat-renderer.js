function createChatRenderer({transcript, assistantLabel, pdfUrl}) {
  let answerSequence = 0;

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

  function websiteLink(citation) {
    try {
      const url = new URL(citation.source_url);
      if (url.protocol !== "https:" || url.username || url.password) return null;
      const link = document.createElement("a");
      link.href = url.href;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      const host = url.hostname;
      link.textContent = host === "cookr.in" || host === "www.cookr.in" ? "View on Cookr" : "View on website";
      link.title = host;
      return link;
    } catch {
      return null;
    }
  }

  function sourceEntry(citation, pdf) {
    const link = websiteLink(citation);
    if (!link) return sourceCitation(citation, pdf);
    const card = document.createElement("div");
    card.className = "source-entry";
    const label = sourceCitation(citation, null);
    const actions = document.createElement("div");
    actions.className = "source-actions";
    if (citation.page != null && pdf) {
      const doc = sourceCitation(citation, pdf);
      doc.textContent = "View PDF";
      actions.append(doc);
    }
    actions.append(link);
    card.append(label, actions);
    return card;
  }

  function messageArticle(role) {
    const row = document.createElement("article");
    row.className = "message " + role;
    if (role === "user") row.setAttribute("aria-label", "Your message");
    if (role === "assistant") {
      const label = document.createElement("div");
      label.className = "message-label";
      label.textContent = assistantLabel();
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
        sources.append(sourceEntry(citation, pdfUrl()));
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
        const source = pdfUrl();
        if (citation.page != null && source && !websiteLink(citation)) {
          marker.href = source + "#page=" + citation.page;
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
        const entry = sourceEntry(citation, pdfUrl());
        const number = document.createElement("span");
        number.className = "source-number";
        number.textContent = index + 1;
        number.setAttribute("aria-hidden", "true");
        const label = entry.classList.contains("source-entry") ? entry.firstElementChild : entry;
        label.prepend(number);
        item.append(entry);
        links.append(item);
      });
      sources.append(label, links);
      row.append(sources);
    }
    return appendMessage(row);
  }

  return {addMessage, addAnswer, sourceCitation};
}
