/* ragkit web UI: vanilla JS, no build step. All dynamic text goes through textContent or
 * escapeHtml() (markdown-lite escapes first, then adds a fixed set of tags). */
(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const state = {
    config: null,
    me: null,
    conversationId: null,
    conversations: [],
    streaming: false,
    abort: null,
  };

  // ------------------------------------------------------------------ utilities

  function escapeHtml(s) {
    return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  }

  function el(tag, opts = {}, children = []) {
    const node = document.createElement(tag);
    if (opts.class) node.className = opts.class;
    if (opts.text !== undefined) node.textContent = opts.text;
    if (opts.type) node.type = opts.type;
    if (opts.attrs) for (const [k, v] of Object.entries(opts.attrs)) node.setAttribute(k, v);
    if (opts.on) for (const [k, v] of Object.entries(opts.on)) node.addEventListener(k, v);
    for (const c of children) node.append(c);
    return node;
  }

  let toastTimer = null;
  function toast(message, isError = false) {
    const t = $("toast");
    t.textContent = message;
    t.classList.toggle("error", isError);
    t.classList.remove("hidden");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => t.classList.add("hidden"), 5000);
  }

  function isHttpUrl(u) {
    return typeof u === "string" && /^https?:\/\//i.test(u);
  }

  // ------------------------------------------------------------------ markdown-lite

  function inlineMarkdown(escaped) {
    const stash = [];
    const keep = (html) => `\u0000${stash.push(html) - 1}\u0000`;
    let s = escaped.replace(/`([^`\n]+)`/g, (_, c) => keep(`<code>${c}</code>`));
    s = s.replace(/\[([^\]\n]+)\]\((https?:\/\/[^\s)]+)\)/g, (_, text, url) =>
      keep(`<a href="${url}" target="_blank" rel="noopener noreferrer">${text}</a>`));
    s = s.replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>");
    s = s.replace(/(^|[^*\w])\*(\S(?:[^*\n]*\S)?)\*(?!\w)/g, "$1<em>$2</em>");
    s = s.replace(/\[(\d{1,3})\]/g, (_, n) => `<button type="button" class="cite" data-n="${n}">[${n}]</button>`);
    for (let i = 0; i < 3; i++) s = s.replace(/\u0000(\d+)\u0000/g, (_, i2) => stash[Number(i2)]);
    return s;
  }

  function renderMarkdown(text) {
    const blocks = [];
    const hold = (code) => `\u0001${blocks.push(`<pre><code>${code.replace(/\n$/, "")}</code></pre>`) - 1}\u0001`;
    let src = escapeHtml(text.replace(/\r\n/g, "\n"));
    src = src.replace(/```[^\n]*\n([\s\S]*?)```/g, (_, code) => hold(code));
    src = src.replace(/```[^\n]*\n([\s\S]*)$/, (_, code) => hold(code)); // still streaming

    const out = [];
    let para = [];
    let list = null;
    const flushPara = () => {
      if (para.length) out.push(`<p>${para.map(inlineMarkdown).join("<br>")}</p>`);
      para = [];
    };
    const closeList = () => {
      if (list) out.push(`</${list}>`);
      list = null;
    };
    for (const line of src.split("\n")) {
      let m;
      if (!line.trim()) {
        flushPara();
        closeList();
      } else if ((m = line.match(/^\u0001(\d+)\u0001$/))) {
        flushPara();
        closeList();
        out.push(blocks[Number(m[1])]);
      } else if ((m = line.match(/^(#{1,3})\s+(.*)$/))) {
        flushPara();
        closeList();
        const lvl = m[1].length + 2;
        out.push(`<h${lvl}>${inlineMarkdown(m[2])}</h${lvl}>`);
      } else if ((m = line.match(/^\s*[-*•]\s+(.*)$/))) {
        flushPara();
        if (list !== "ul") { closeList(); out.push("<ul>"); list = "ul"; }
        out.push(`<li>${inlineMarkdown(m[1])}</li>`);
      } else if ((m = line.match(/^\s*\d+[.)]\s+(.*)$/))) {
        flushPara();
        if (list !== "ol") { closeList(); out.push("<ol>"); list = "ol"; }
        out.push(`<li>${inlineMarkdown(m[1])}</li>`);
      } else {
        closeList();
        para.push(line);
      }
    }
    flushPara();
    closeList();
    return out.join("").replace(/\u0001(\d+)\u0001/g, (_, i) => blocks[Number(i)]);
  }

  // ------------------------------------------------------------------ API

  function authHeaders() {
    const h = {};
    if (state.config && state.config.auth_mode === "dev") {
      const user = localStorage.getItem("ragkit.devUser");
      const groups = localStorage.getItem("ragkit.devGroups");
      if (user) h["X-Dev-User"] = user;
      if (groups !== null) h["X-Dev-Groups"] = groups;
    } else {
      const token = sessionStorage.getItem("ragkit.token");
      if (token) h["Authorization"] = `Bearer ${token}`;
    }
    return h;
  }

  async function apiError(res) {
    let message = `Erreur ${res.status}`;
    try {
      const body = await res.json();
      if (body && body.error && body.error.message) message = body.error.message;
    } catch (_) { /* not JSON */ }
    const err = new Error(message);
    err.status = res.status;
    return err;
  }

  async function api(path, { method = "GET", body, signal } = {}) {
    const headers = authHeaders();
    const opts = { method, headers, signal };
    if (body instanceof FormData) {
      opts.body = body;
    } else if (body !== undefined) {
      opts.body = JSON.stringify(body);
      headers["Content-Type"] = "application/json";
    }
    const res = await fetch(path, opts);
    if (!res.ok) throw await apiError(res);
    return res.status === 204 ? null : res.json();
  }

  async function readSSE(res, onEvent) {
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    const handleFrame = (frame) => {
      let event = "message";
      const data = [];
      for (const line of frame.split("\n")) {
        if (line.startsWith(":")) continue; // heartbeat
        if (line.startsWith("event:")) event = line.slice(6).trim();
        else if (line.startsWith("data:")) data.push(line.slice(5).replace(/^ /, ""));
      }
      if (!data.length) return;
      const raw = data.join("\n");
      let payload;
      try { payload = JSON.parse(raw); } catch (_) { payload = raw; }
      onEvent(event, payload);
    };
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true }).replace(/\r\n/g, "\n");
      let idx;
      while ((idx = buffer.indexOf("\n\n")) !== -1) {
        handleFrame(buffer.slice(0, idx));
        buffer = buffer.slice(idx + 2);
      }
    }
    if (buffer.trim()) handleFrame(buffer);
  }

  // ------------------------------------------------------------------ messages view

  const messagesEl = () => $("messages");

  function scrollDown(force = false) {
    const m = messagesEl();
    const nearBottom = m.scrollHeight - m.scrollTop - m.clientHeight < 140;
    if (force || nearBottom) m.scrollTop = m.scrollHeight;
  }

  function clearMessages() {
    messagesEl().replaceChildren($("empty"));
    $("empty").classList.remove("hidden");
  }

  function addUserMessage(text) {
    $("empty").classList.add("hidden");
    const bubble = el("div", { class: "bubble", text });
    messagesEl().append(el("div", { class: "msg user" }, [bubble]));
    scrollDown(true);
  }

  function textOfToken(payload) {
    if (typeof payload === "string") return payload;
    if (payload && typeof payload === "object") return payload.text ?? payload.delta ?? payload.token ?? "";
    return "";
  }

  const STAGES = { retrieval: "Recherche dans la documentation…", generation: "Rédaction de la réponse…" };
  function statusText(payload) {
    if (typeof payload === "string") return payload;
    if (payload && typeof payload === "object") return payload.message || STAGES[payload.stage] || "Traitement en cours…";
    return "Traitement en cours…";
  }

  function normalizeCitations(payload) {
    const list = Array.isArray(payload) ? payload : (payload && payload.citations) || [];
    return list.filter((c) => c && typeof c === "object");
  }

  /** Builds an assistant message block and returns handles to update it. */
  function createAssistantView() {
    $("empty").classList.add("hidden");
    const statusEl = el("div", { class: "status", text: "Réflexion en cours…" });
    const answerEl = el("div", { class: "answer" });
    const sourcesEl = el("div", { class: "sources" });
    const actionsEl = el("div", { class: "actions hidden" });
    const bubble = el("div", { class: "bubble" }, [statusEl, answerEl, sourcesEl, actionsEl]);
    const root = el("div", { class: "msg assistant" }, [bubble]);
    messagesEl().append(root);

    const view = { root, bubble, statusEl, answerEl, sourcesEl, actionsEl, citations: [], messageId: null };

    answerEl.addEventListener("click", (ev) => {
      const target = ev.target.closest(".cite");
      if (target) openSource(view, Number(target.dataset.n));
    });
    return view;
  }

  function setAnswer(view, text, streaming) {
    view.answerEl.innerHTML = renderMarkdown(text);
    view.answerEl.classList.toggle("caret", Boolean(streaming));
    scrollDown();
  }

  function openSource(view, n) {
    const card = view.sourcesEl.querySelector(`[data-index="${n}"]`);
    if (!card) return;
    view.sourcesEl.classList.add("open");
    card.scrollIntoView({ block: "nearest", behavior: "smooth" });
    card.classList.add("flash");
    setTimeout(() => card.classList.remove("flash"), 1200);
  }

  async function openDocument(documentId) {
    try {
      const res = await fetch(`/v1/documents/${encodeURIComponent(documentId)}/raw`, { headers: authHeaders() });
      if (!res.ok) throw await apiError(res);
      const blob = await res.blob();
      window.open(URL.createObjectURL(blob), "_blank", "noopener");
    } catch (err) {
      toast(err.message, true);
    }
  }

  async function sendFeedback(payload, okMessage) {
    try {
      await api("/v1/feedback", { method: "POST", body: payload });
      toast(okMessage);
      return true;
    } catch (err) {
      toast(err.message, true);
      return false;
    }
  }

  function renderSources(view) {
    view.sourcesEl.replaceChildren();
    for (const c of view.citations) {
      const meta = [
        c.version ? `v${c.version}` : null,
        c.section_path || null,
        c.page != null ? `p. ${c.page}` : null,
      ].filter(Boolean).join(" · ");
      const head = el("div", { class: "source-head" }, [
        el("span", { class: "source-title", text: `[${c.index}] ${c.title || "Source"}` }),
        el("span", { class: "source-meta", text: meta }),
      ]);
      const actions = el("div", { class: "source-actions" });
      if (isHttpUrl(c.url)) {
        actions.append(el("a", { text: "Ouvrir la source", attrs: { href: c.url, target: "_blank", rel: "noopener noreferrer" } }));
      } else if (c.document_id) {
        actions.append(el("button", { class: "linkish", type: "button", text: "Ouvrir le document", on: { click: () => openDocument(c.document_id) } }));
      }
      if (c.chunk_id && view.messageId) {
        const btn = el("button", { class: "linkish", type: "button", text: "Source obsolète" });
        btn.addEventListener("click", async () => {
          const ok = await sendFeedback(
            { message_id: view.messageId, kind: "obsolete_source", chunk_id: c.chunk_id, score: -1 },
            "Merci, la source a été signalée comme obsolète.");
          if (ok) { btn.disabled = true; btn.textContent = "Signalée"; }
        });
        actions.append(btn);
      }
      const card = el("div", { class: "source", attrs: { "data-index": String(c.index) } }, [head]);
      if (c.snippet) card.append(el("p", { class: "source-snippet", text: c.snippet }));
      card.append(actions);
      view.sourcesEl.append(card);
    }
  }

  function renderActions(view) {
    view.actionsEl.replaceChildren();
    view.actionsEl.classList.remove("hidden");
    if (view.citations.length) {
      const toggle = el("button", { class: "chip", type: "button", text: `Sources (${view.citations.length})` });
      toggle.addEventListener("click", () => view.sourcesEl.classList.toggle("open"));
      view.actionsEl.append(toggle);
    }
    if (!view.messageId) return;

    const up = el("button", { class: "chip", type: "button", text: "👍", attrs: { "aria-label": "Réponse utile" } });
    const down = el("button", { class: "chip", type: "button", text: "👎", attrs: { "aria-label": "Réponse insatisfaisante" } });
    const commentBox = el("div", { class: "fb-comment hidden" });
    const input = el("input", { type: "text", attrs: { placeholder: "Un commentaire ? (facultatif)", maxlength: "1000" } });
    const sendBtn = el("button", { class: "chip", type: "button", text: "Envoyer" });
    commentBox.append(input, sendBtn);
    let score = 0;

    const rate = async (value, chip) => {
      const ok = await sendFeedback({ message_id: view.messageId, score: value, kind: "rating" }, "Merci pour votre retour !");
      if (!ok) return;
      score = value;
      up.classList.toggle("selected", chip === up);
      down.classList.toggle("selected", chip === down);
      commentBox.classList.remove("hidden");
    };
    up.addEventListener("click", () => rate(1, up));
    down.addEventListener("click", () => rate(-1, down));
    sendBtn.addEventListener("click", async () => {
      const comment = input.value.trim();
      if (!comment) return;
      const ok = await sendFeedback({ message_id: view.messageId, score, kind: "rating", comment }, "Commentaire envoyé.");
      if (ok) { commentBox.replaceChildren(el("span", { class: "fb-done", text: "Commentaire envoyé ✓" })); }
    });
    input.addEventListener("keydown", (ev) => { if (ev.key === "Enter") { ev.preventDefault(); sendBtn.click(); } });
    view.actionsEl.append(up, down, commentBox);
  }

  function finalizeAssistant(view, text) {
    view.statusEl.remove();
    setAnswer(view, text, false);
    renderSources(view);
    renderActions(view);
    scrollDown();
  }

  function showAssistantError(view, message) {
    view.root.classList.add("error");
    view.statusEl.remove();
    if (!view.answerEl.textContent) view.answerEl.textContent = message;
    else view.answerEl.append(el("p", { class: "status", text: message }));
  }

  // ------------------------------------------------------------------ conversations

  function conversationLabel(conv) {
    if (conv.title) return conv.title;
    const d = conv.created_at ? new Date(conv.created_at) : null;
    return d && !isNaN(d) ? `Conversation du ${d.toLocaleDateString("fr-FR")}` : "Conversation";
  }

  function renderConversationList() {
    const list = $("conversations");
    list.replaceChildren();
    $("no-conversations").classList.toggle("hidden", state.conversations.length > 0);
    for (const conv of state.conversations) {
      const del = el("button", { class: "conv-del", type: "button", text: "✕", attrs: { "aria-label": "Supprimer la conversation", title: "Supprimer" } });
      del.addEventListener("click", (ev) => { ev.stopPropagation(); deleteConversation(conv.id); });
      const item = el("li", { class: "conv-item" + (conv.id === state.conversationId ? " active" : "") }, [
        el("span", { class: "conv-title", text: conversationLabel(conv) }),
        del,
      ]);
      item.addEventListener("click", () => openConversation(conv.id));
      list.append(item);
    }
  }

  async function refreshConversations() {
    try {
      state.conversations = await api("/v1/conversations");
    } catch (err) {
      state.conversations = [];
      if (err.status !== 401) toast(err.message, true);
    }
    renderConversationList();
  }

  function viewFromRecord(record) {
    const view = createAssistantView();
    view.messageId = record.id;
    view.citations = normalizeCitations(record.citations);
    finalizeAssistant(view, record.content || "");
  }

  async function openConversation(id) {
    if (state.streaming) return;
    try {
      const messages = await api(`/v1/conversations/${encodeURIComponent(id)}/messages`);
      state.conversationId = id;
      clearMessages();
      for (const m of messages) {
        if (m.role === "user") addUserMessage(m.content);
        else viewFromRecord(m);
      }
      const conv = state.conversations.find((c) => c.id === id);
      $("chat-title").textContent = conv ? conversationLabel(conv) : "Conversation";
      renderConversationList();
      scrollDown(true);
      $("sidebar").classList.remove("open");
    } catch (err) {
      toast(err.message, true);
    }
  }

  async function deleteConversation(id) {
    if (!confirm("Supprimer cette conversation ?")) return;
    try {
      await api(`/v1/conversations/${encodeURIComponent(id)}`, { method: "DELETE" });
      if (state.conversationId === id) newConversation();
      await refreshConversations();
    } catch (err) {
      toast(err.message, true);
    }
  }

  function newConversation() {
    if (state.streaming) return;
    state.conversationId = null;
    clearMessages();
    $("chat-title").textContent = "Nouvelle conversation";
    renderConversationList();
    $("sidebar").classList.remove("open");
    $("question").focus();
  }

  // ------------------------------------------------------------------ chat

  function setStreaming(on) {
    state.streaming = on;
    $("send").classList.toggle("hidden", on);
    $("stop").classList.toggle("hidden", !on);
    $("question").disabled = on;
    if (!on) $("question").focus();
  }

  async function lastAssistantRecord(conversationId) {
    const messages = await api(`/v1/conversations/${encodeURIComponent(conversationId)}/messages`);
    return [...messages].reverse().find((m) => m.role === "assistant") || null;
  }

  async function ask(question) {
    setStreaming(true);
    addUserMessage(question);
    if (!state.conversationId) $("chat-title").textContent = question.length > 60 ? `${question.slice(0, 57)}…` : question;
    const view = createAssistantView();
    state.abort = new AbortController();
    let text = "";
    let meta = {};
    let failed = false;
    let frame = null;
    const schedule = () => {
      if (frame === null) frame = requestAnimationFrame(() => { frame = null; setAnswer(view, text, true); });
    };

    try {
      const res = await fetch("/v1/chat", {
        method: "POST",
        headers: { ...authHeaders(), "Content-Type": "application/json", Accept: "text/event-stream" },
        body: JSON.stringify({ question, conversation_id: state.conversationId, stream: true }),
        signal: state.abort.signal,
      });
      if (!res.ok) throw await apiError(res);
      await readSSE(res, (event, payload) => {
        if (event === "status") {
          view.statusEl.textContent = statusText(payload);
        } else if (event === "token") {
          text += textOfToken(payload);
          view.statusEl.classList.add("hidden");
          schedule();
        } else if (event === "citations") {
          view.citations = normalizeCitations(payload);
        } else if (event === "done") {
          // `done` carries the authoritative ChatResponse: it replaces the streamed text.
          meta = payload && typeof payload === "object" ? payload : {};
          if (typeof meta.answer === "string") text = meta.answer;
          if (Array.isArray(meta.citations)) view.citations = normalizeCitations(meta.citations);
        } else if (event === "error") {
          failed = true;
          showAssistantError(view, (payload && payload.message) || "Une erreur est survenue.");
        }
      });
    } catch (err) {
      failed = true;
      if (err.name === "AbortError") showAssistantError(view, "Génération interrompue.");
      else showAssistantError(view, err.message || "Une erreur est survenue.");
    } finally {
      if (frame !== null) cancelAnimationFrame(frame);
      state.abort = null;
    }

    if (!failed) {
      view.messageId = meta.message_id || null;
      if (meta.conversation_id) state.conversationId = meta.conversation_id;
      finalizeAssistant(view, text);
    }
    await refreshConversations();
    if (!state.conversationId && state.conversations.length) state.conversationId = state.conversations[0].id;
    if (!failed && state.conversationId && !view.messageId) {
      try {
        const record = await lastAssistantRecord(state.conversationId);
        if (record) {
          view.messageId = record.id;
          if (!view.citations.length) view.citations = normalizeCitations(record.citations);
          finalizeAssistant(view, text || record.content || "");
        }
      } catch (_) { /* feedback simply stays unavailable */ }
    }
    renderConversationList();
    setStreaming(false);
  }

  // ------------------------------------------------------------------ admin, identity

  async function loadMe() {
    try {
      state.me = await api("/v1/me");
    } catch (err) {
      state.me = null;
      if (err.status === 401) toast("Authentification requise : renseignez votre jeton d'accès.", true);
      else toast(err.message, true);
    }
    const me = state.me;
    $("whoami").textContent = me ? `Connecté : ${me.name || me.email || me.id}${me.is_admin ? " (admin)" : ""}` : "";
    $("upload-panel").classList.toggle("hidden", !(me && me.is_admin));
  }

  async function upload() {
    const input = $("upload-file");
    if (!input.files.length) return toast("Choisissez un fichier.", true);
    const form = new FormData();
    form.append("file", input.files[0]);
    const acl = $("upload-acl").value.trim();
    if (acl) form.append("acl", acl);
    $("upload-send").disabled = true;
    try {
      const doc = await api("/v1/documents", { method: "POST", body: form });
      toast(`Document indexé : ${doc.title}`);
      input.value = "";
    } catch (err) {
      toast(err.message, true);
    } finally {
      $("upload-send").disabled = false;
    }
  }

  async function reloadIdentity() {
    state.conversationId = null;
    clearMessages();
    $("chat-title").textContent = "Nouvelle conversation";
    await loadMe();
    await refreshConversations();
  }

  function setupPanels() {
    const cfg = state.config;
    if (cfg.company_name) $("brand-name").textContent = `Assistant · ${cfg.company_name}`;
    if (cfg.auth_mode === "dev") {
      $("dev-panel").classList.remove("hidden");
      $("dev-user").value = localStorage.getItem("ragkit.devUser") ?? cfg.dev_user ?? "";
      $("dev-groups").value = localStorage.getItem("ragkit.devGroups") ?? (cfg.dev_groups || []).join(",");
      $("dev-apply").addEventListener("click", () => {
        localStorage.setItem("ragkit.devUser", $("dev-user").value.trim());
        localStorage.setItem("ragkit.devGroups", $("dev-groups").value.trim());
        reloadIdentity();
      });
    } else {
      $("token-panel").classList.remove("hidden");
      $("token-apply").addEventListener("click", () => {
        sessionStorage.setItem("ragkit.token", $("token-input").value.trim());
        $("token-input").value = "";
        reloadIdentity();
      });
    }
  }

  // ------------------------------------------------------------------ init

  function autoGrow() {
    const q = $("question");
    q.style.height = "auto";
    q.style.height = `${Math.min(q.scrollHeight, 180)}px`;
  }

  async function init() {
    try {
      state.config = await (await fetch("/v1/config")).json();
    } catch (_) {
      state.config = { auth_mode: "oidc" };
      toast("Impossible de charger la configuration.", true);
    }
    setupPanels();
    const max = state.config.max_question_chars;
    if (max) $("question").maxLength = max;

    $("composer").addEventListener("submit", (ev) => {
      ev.preventDefault();
      const q = $("question").value.trim();
      if (!q || state.streaming) return;
      $("question").value = "";
      autoGrow();
      ask(q);
    });
    $("question").addEventListener("input", autoGrow);
    $("question").addEventListener("keydown", (ev) => {
      if (ev.key === "Enter" && !ev.shiftKey && !ev.isComposing) {
        ev.preventDefault();
        $("composer").requestSubmit();
      }
    });
    $("stop").addEventListener("click", () => state.abort && state.abort.abort());
    $("new-chat").addEventListener("click", newConversation);
    $("toggle-sidebar").addEventListener("click", () => $("sidebar").classList.toggle("open"));
    $("upload-send").addEventListener("click", upload);
    $("erase-data").addEventListener("click", async () => {
      if (!confirm("Effacer définitivement toutes vos conversations ?")) return;
      try {
        const res = await api("/v1/me/data", { method: "DELETE" });
        toast(`${res.deleted} élément(s) supprimé(s).`);
        await reloadIdentity();
      } catch (err) {
        toast(err.message, true);
      }
    });

    await loadMe();
    await refreshConversations();
    $("question").focus();
  }

  init();
})();
