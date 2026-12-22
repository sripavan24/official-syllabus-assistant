(() => {
  const state = { documents: [], selectedId: null, busy: false };
  const $ = (selector) => document.querySelector(selector);
  const list = $("#document-list"), messages = $("#messages"), welcome = $("#welcome");
  const input = $("#question-input"), send = $("#send-button"), form = $("#chat-form");

  const escapeHtml = (value) => String(value).replace(/[&<>'"]/g, (char) => ({ "&":"&amp;", "<":"&lt;", ">":"&gt;", "'":"&#39;", '"':"&quot;" })[char]);
  const toast = (message) => { const node = $("#toast"); node.textContent = message; node.classList.add("show"); setTimeout(() => node.classList.remove("show"), 3200); };
  const request = async (url, options = {}) => { const response = await fetch(url, options); const data = response.status === 204 ? null : await response.json(); if (!response.ok) throw new Error(data?.detail || data?.file?.[0] || "Request failed."); return data; };
  const selectedDocument = () => state.documents.find((document) => document.id === state.selectedId);
  const scrollToBottom = () => { const area = $("#chat-scroll"); area.scrollTop = area.scrollHeight; };

  function renderDocuments() {
    if (!state.documents.length) { list.innerHTML = '<p class="empty-documents">No syllabus uploaded yet.</p>'; return; }
    list.innerHTML = state.documents.map((document) => {
      const selected = document.id === state.selectedId ? " selected" : "";
      const stateClass = document.processing_status === "failed" ? "failed" : "";
      return `<button class="document-item${selected}" data-document-id="${document.id}"><span class="document-name">${escapeHtml(document.filename)}</span><span class="document-meta"><span class="document-status ${stateClass}">${escapeHtml(document.processing_status)}</span> · ${document.page_count || 0} pages</span></button>`;
    }).join("");
    list.querySelectorAll("[data-document-id]").forEach((button) => button.addEventListener("click", () => { state.selectedId = button.dataset.documentId; renderDocuments(); updateTitle(); }));
  }
  function updateTitle() { const document = selectedDocument(); $("#chat-title").textContent = document ? document.filename : "Ask about your syllabus"; }
  async function loadDocuments() {
    try { state.documents = await request("/api/documents/"); const current = state.documents.find((doc) => doc.id === state.selectedId); if (!current) state.selectedId = state.documents.find((doc) => doc.processing_status === "ready")?.id || null; renderDocuments(); updateTitle(); }
    catch (error) { toast(error.message); }
  }
  function addMessage(role, text, sources = []) {
    welcome.hidden = true;
    const node = document.createElement("article"); node.className = `message ${role}`;
    const sourceHtml = sources.map((source) => `<span class="source">${escapeHtml(source.document_name)} · p. ${source.page_number}</span>`).join("");
    node.innerHTML = `<div class="message-avatar">${role === "assistant" ? "S" : "You"}</div><div class="message-body"><div class="message-label">${role === "assistant" ? "Syllabus Assistant" : "You"}</div><div class="message-content">${escapeHtml(text)}</div>${sourceHtml ? `<div class="sources">${sourceHtml}</div>` : ""}</div>`;
    messages.append(node); scrollToBottom(); return node;
  }
  function setBusy(busy) { state.busy = busy; send.disabled = busy; input.disabled = busy; }
  async function ask(question) {
    const text = question.trim(); if (!text || state.busy) return;
    addMessage("user", text); input.value = ""; resizeInput(); setBusy(true);
    const pending = addMessage("assistant", "Searching your syllabus", []); pending.querySelector(".message-content").classList.add("typing");
    try {
      const payload = { question: text }; if (state.selectedId) payload.document_id = state.selectedId;
      const answer = await request("/api/chat/", { method:"POST", headers:{ "Content-Type":"application/json" }, body:JSON.stringify(payload) });
      pending.querySelector(".message-content").classList.remove("typing"); pending.querySelector(".message-content").textContent = answer.answer;
      if (answer.sources?.length) { const sources = document.createElement("div"); sources.className = "sources"; sources.innerHTML = answer.sources.map((source) => `<span class="source">${escapeHtml(source.document_name)} · p. ${source.page_number}</span>`).join(""); pending.querySelector(".message-body").append(sources); }
    } catch (error) { pending.querySelector(".message-content").classList.remove("typing"); pending.querySelector(".message-content").textContent = `I couldn’t complete that request: ${error.message}`; }
    finally { setBusy(false); input.focus(); scrollToBottom(); }
  }
  async function upload(file) {
    if (!file) return; const button = $("#upload-trigger"); button.disabled = true; button.textContent = "Uploading…";
    try { const data = new FormData(); data.append("file", file); const uploadedDocument = await request("/api/documents/upload/", { method:"POST", body:data }); await loadDocuments(); state.selectedId = uploadedDocument.id; renderDocuments(); updateTitle(); toast(uploadedDocument.processing_status === "ready" ? "Syllabus indexed and ready." : `Upload finished: ${uploadedDocument.processing_status}`); }
    catch (error) { toast(error.message); }
    finally { button.disabled = false; button.innerHTML = "<span>＋</span> Upload syllabus"; $("#file-input").value = ""; }
  }
  function resizeInput() { input.style.height = "auto"; input.style.height = `${Math.min(input.scrollHeight, 160)}px`; }
  async function checkHealth() { try { const health = await request("/api/health/"); const online = health.ollama === "available"; $("#health-dot").className = `status-dot ${online ? "online" : "offline"}`; $("#health-label").textContent = online ? "Local AI ready" : "Local AI unavailable"; } catch { $("#health-dot").className = "status-dot offline"; $("#health-label").textContent = "API unavailable"; } }
  form.addEventListener("submit", (event) => { event.preventDefault(); ask(input.value); });
  input.addEventListener("input", resizeInput); input.addEventListener("keydown", (event) => { if (event.key === "Enter" && !event.shiftKey) { event.preventDefault(); form.requestSubmit(); } });
  $("#upload-trigger").addEventListener("click", () => $("#file-input").click()); $("#file-input").addEventListener("change", (event) => upload(event.target.files[0])); $("#refresh-documents").addEventListener("click", loadDocuments);
  document.querySelectorAll("[data-question]").forEach((button) => button.addEventListener("click", () => ask(button.dataset.question)));
  $("#clear-history").addEventListener("click", async () => { try { await request("/api/chat/history/", { method:"DELETE" }); messages.innerHTML = ""; welcome.hidden = false; toast("Chat history cleared."); } catch (error) { toast(error.message); } });
  loadDocuments(); checkHealth();
})();
