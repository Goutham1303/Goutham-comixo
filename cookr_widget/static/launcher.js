(() => {
  const script = document.currentScript;
  const site = script?.dataset.site;
  if (!site) return;
  const title = script.dataset.label || (site === "cookr" ? "Ask Cookr" : "Ask a question");
  const origin = new URL(script.src).origin;

  function mount() {
    if (document.querySelector("[data-cookr-chat]")) return;
    const stylesheet = document.createElement("link");
    stylesheet.rel = "stylesheet";
    stylesheet.href = origin + "/widget/assets/launcher.css";

    const root = document.createElement("div");
    root.dataset.cookrChat = "";
    root.hidden = true;
    const panel = document.createElement("div");
    panel.className = "cookr-chat-panel";
    panel.id = "cookr-chat-panel";
    panel.hidden = true;
    const launcher = document.createElement("button");
    launcher.type = "button";
    launcher.className = "cookr-chat-launcher";
    launcher.setAttribute("aria-controls", panel.id);

    const mark = document.createElement("span");
    mark.className = "cookr-chat-mark";
    mark.setAttribute("aria-hidden", "true");
    const label = document.createElement("span");
    label.textContent = title;
    launcher.append(mark, label);
    root.append(panel, launcher);
    document.body.append(root);
    // Avoid showing an unstyled launcher if the host blocks the external CSS.
    stylesheet.addEventListener("load", () => { root.hidden = false; });
    document.head.append(stylesheet);

    let frame;
    function focusChat() {
      if (panel.hidden || !frame) return;
      frame.focus();
      frame.contentWindow?.postMessage({type: "cookr:open"}, origin);
    }

    function setOpen(open) {
      panel.hidden = !open;
      launcher.setAttribute("aria-expanded", String(open));
      launcher.setAttribute("aria-label", open ? "Close " + title : "Open " + title);
      if (!open) {
        if (frame) launcher.focus();
        return;
      }
      if (!frame) {
        frame = document.createElement("iframe");
        frame.title = title;
        frame.setAttribute("sandbox", "allow-scripts allow-same-origin allow-forms allow-popups allow-popups-to-escape-sandbox");
        frame.referrerPolicy = "no-referrer";
        const url = new URL("/widget", origin);
        url.searchParams.set("site", site);
        frame.src = url.href;
        frame.addEventListener("load", focusChat);
        panel.append(frame);
      }
      focusChat();
    }

    window.addEventListener("message", (event) => {
      if (event.origin === origin && event.source === frame?.contentWindow && event.data?.type === "cookr:close") {
        setOpen(false);
      }
    });
    launcher.addEventListener("click", () => setOpen(panel.hidden));
    setOpen(false);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", mount, {once: true});
  } else {
    mount();
  }
})();
