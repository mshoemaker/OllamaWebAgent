(() => {
  "use strict";

  const state = {
    meta: null,
    sessions: [],
    activeSessionId: null,
    snapshot: null,
    lastSeq: 0,
    ws: null,
    reconnectDelay: 1000,
    reconnectTimer: null,
    streamingEl: null,
    streamingRaw: "",
    pendingImages: [], // { dataUrl, base64 }
    approvalTimer: null,
    pendingApproval: null,
  };

  const $ = (id) => document.getElementById(id);

  // ---- HTML-escape-first safe Markdown renderer (zero raw HTML, zero remote images) ----
  function escapeHtml(str) {
    return String(str || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function renderInline(escaped) {
    // Inline code first (protect content inside backticks)
    const codeSlots = [];
    let s = escaped.replace(/`([^`\n]+)`/g, (_, code) => {
      const idx = codeSlots.length;
      codeSlots.push(`<code>${code}</code>`);
      return `\u0000CODE${idx}\u0000`;
    });

    // Block remote Markdown images: render as safe text label instead of <img>
    s = s.replace(/!\[([^\]]*)\]\(([^)]+)\)/g, (_, alt) => `[image: ${alt || "blocked"}]`);

    // Safe http/https links only
    s = s.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, (_, label, url) => {
      return `<a href="${url}" target="_blank" rel="noopener noreferrer">${label}</a>`;
    });

    // Bold & italic
    s = s.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    s = s.replace(/(^|[\s(])\*([^*\n]+)\*(?=[\s).,!?:;]|$)/g, "$1<em>$2</em>");

    // Restore inline code
    s = s.replace(/\u0000CODE(\d+)\u0000/g, (_, i) => codeSlots[Number(i)]);
    return s;
  }

  function renderMarkdown(raw) {
    const text = String(raw || "").replace(/\r\n/g, "\n");
    const blocks = [];
    const fenceRe = /```([a-zA-Z0-9_-]*)\n([\s\S]*?)```/g;
    let last = 0;
    let m;
    while ((m = fenceRe.exec(text)) !== null) {
      if (m.index > last) {
        blocks.push({ type: "text", content: text.slice(last, m.index) });
      }
      blocks.push({ type: "code", lang: m[1], content: m[2] });
      last = fenceRe.lastIndex;
    }
    if (last < text.length) {
      blocks.push({ type: "text", content: text.slice(last) });
    }

    const htmlParts = [];
    for (const blk of blocks) {
      if (blk.type === "code") {
        htmlParts.push(`<pre><code>${escapeHtml(blk.content)}</code></pre>`);
        continue;
      }
      const lines = blk.content.split("\n");
      let inList = false;
      let para = [];

      const flushPara = () => {
        if (para.length) {
          htmlParts.push(`<p>${para.map((l) => renderInline(escapeHtml(l))).join("<br>")}</p>`);
          para = [];
        }
      };
      const closeList = () => {
        if (inList) {
          htmlParts.push("</ul>");
          inList = false;
        }
      };

      for (const line of lines) {
        const trimmed = line.trim();
        if (!trimmed) {
          flushPara();
          closeList();
          continue;
        }
        const hMatch = trimmed.match(/^(#{1,3})\s+(.+)$/);
        if (hMatch) {
          flushPara();
          closeList();
          const lvl = hMatch[1].length;
          htmlParts.push(`<h${lvl}>${renderInline(escapeHtml(hMatch[2]))}</h${lvl}>`);
          continue;
        }
        const liMatch = trimmed.match(/^[-*]\s+(.+)$/);
        if (liMatch) {
          flushPara();
          if (!inList) {
            htmlParts.push("<ul>");
            inList = true;
          }
          htmlParts.push(`<li>${renderInline(escapeHtml(liMatch[1]))}</li>`);
          continue;
        }
        closeList();
        para.push(line);
      }
      flushPara();
      closeList();
    }
    return htmlParts.join("");
  }

  // ---- API helper ----
  async function api(path, opts = {}) {
    const resp = await fetch(path, {
      credentials: "same-origin",
      headers: { "Content-Type": "application/json", ...(opts.headers || {}) },
      ...opts,
    });
    const data = await resp.json().catch(() => ({}));
    if (resp.status === 401 && path !== "/api/login") {
      showLogin();
      throw new Error("Unauthorized");
    }
    if (!resp.ok) {
      throw new Error(data.detail || `HTTP ${resp.status}`);
    }
    return data;
  }

  // ---- View switching ----
  function showLogin(errMsg = "") {
    disconnectWs();
    $("app-view").classList.add("hidden");
    $("login-view").classList.remove("hidden");
    if (errMsg) {
      $("login-error").textContent = errMsg;
      $("login-error").classList.remove("hidden");
    } else {
      $("login-error").classList.add("hidden");
    }
    $("token-input").focus();
  }

  function showApp() {
    $("login-view").classList.add("hidden");
    $("app-view").classList.remove("hidden");
  }

  function openDrawer(open) {
    $("sidebar").classList.toggle("open", open);
    $("drawer-backdrop").classList.toggle("hidden", !open);
  }

  // ---- UI rendering ----
  function setConnStatus(kind, text) {
    const dot = $("conn-dot");
    dot.className = `dot ${kind}`;
    $("status-text").textContent = text;
  }

  function setRunningUI(running, waitingGpu = false) {
    $("send-btn").classList.toggle("hidden", running);
    $("stop-btn").classList.toggle("hidden", !running);
    $("mode-select").disabled = running;
    $("model-select").disabled = running;
    $("project-select").disabled = running;
    $("cwd-input").disabled = running;
    $("cwd-apply-btn").disabled = running;
    $("think-toggle").disabled = running;
    if (running) {
      setConnStatus("busy", waitingGpu ? "Waiting for GPU..." : "Working...");
    } else if (state.ws && state.ws.readyState === WebSocket.OPEN) {
      setConnStatus("online", "Connected");
    }
  }

  function renderMetaControls() {
    if (!state.meta) return;
    $("host-label").textContent = state.meta.hostname || "OllamaWeb";

    const modeSel = $("mode-select");
    modeSel.innerHTML = "";
    for (const m of state.meta.allowed_modes || ["plan", "ask", "accept-edits"]) {
      const opt = document.createElement("option");
      opt.value = m;
      opt.textContent = m;
      modeSel.appendChild(opt);
    }

    const modelSel = $("model-select");
    modelSel.innerHTML = "";
    const models = state.meta.models || [];
    if (models.length === 0 && state.meta.default_model) {
      const opt = document.createElement("option");
      opt.value = state.meta.default_model;
      opt.textContent = state.meta.default_model;
      modelSel.appendChild(opt);
    } else {
      for (const m of models) {
        const opt = document.createElement("option");
        opt.value = m.name;
        opt.textContent = `${m.name} (${m.size_gb} GB)`;
        modelSel.appendChild(opt);
      }
    }

    const projSel = $("project-select");
    projSel.innerHTML = '<option value="">-- Jump to project --</option>';
    for (const [alias, p] of Object.entries(state.meta.projects || {})) {
      const opt = document.createElement("option");
      opt.value = p;
      opt.textContent = `${alias} (${p})`;
      projSel.appendChild(opt);
    }
  }

  function renderSessionsList() {
    const list = $("sessions-list");
    list.innerHTML = "";
    for (const s of state.sessions) {
      const item = document.createElement("div");
      item.className = "session-item" + (s.session_id === state.activeSessionId ? " active" : "");

      const meta = document.createElement("div");
      meta.className = "session-item-meta";
      const nameEl = document.createElement("div");
      nameEl.className = "session-item-name";
      const badge = s.has_pending_approval ? " [APPROVAL]" : s.running ? " [RUN]" : "";
      nameEl.textContent = `${s.name || s.session_id}${badge}`;

      const subEl = document.createElement("div");
      subEl.className = "session-item-sub";
      subEl.textContent = `${s.model || ""} · ${s.turns || 0} turns`;

      meta.appendChild(nameEl);
      meta.appendChild(subEl);
      item.appendChild(meta);

      const delBtn = document.createElement("button");
      delBtn.className = "session-del-btn";
      delBtn.title = "Delete session";
      delBtn.textContent = "\u00d7";
      delBtn.addEventListener("click", async (ev) => {
        ev.stopPropagation();
        if (!confirm(`Delete session "${s.name || s.session_id}"?`)) return;
        try {
          await api(`/api/sessions/${encodeURIComponent(s.session_id)}`, { method: "DELETE" });
          await refreshSessions();
          if (s.session_id === state.activeSessionId) {
            if (state.sessions.length > 0) {
              await selectSession(state.sessions[0].session_id);
            } else {
              await createNewSession();
            }
          }
        } catch (err) {
          appendNotice(`Delete failed: ${err.message}`, true);
        }
      });
      item.appendChild(delBtn);

      item.addEventListener("click", async () => {
        openDrawer(false);
        await selectSession(s.session_id);
      });
      list.appendChild(item);
    }
  }

  function scrollBottom() {
    const feed = $("chat-feed");
    feed.scrollTop = feed.scrollHeight;
  }

  function appendMessage(role, content, extra = {}) {
    const feed = $("chat-feed");
    const box = document.createElement("div");
    box.className = `msg ${role}`;
    const roleEl = document.createElement("div");
    roleEl.className = "msg-role";
    roleEl.textContent = extra.label || role;
    const bodyEl = document.createElement("div");
    bodyEl.className = "msg-body";
    if (role === "user") {
      bodyEl.textContent = content;
    } else {
      bodyEl.innerHTML = renderMarkdown(content);
    }
    box.appendChild(roleEl);
    box.appendChild(bodyEl);
    feed.appendChild(box);
    scrollBottom();
    return bodyEl;
  }

  function appendNotice(text, isError = false) {
    const feed = $("chat-feed");
    const box = document.createElement("div");
    box.className = `msg ${isError ? "error" : "notice"}`;
    box.textContent = text;
    feed.appendChild(box);
    scrollBottom();
  }

  function appendToolChip(title, detailText) {
    const feed = $("chat-feed");
    const details = document.createElement("details");
    details.className = "tool-chip";
    const summary = document.createElement("summary");
    summary.textContent = title;
    details.appendChild(summary);
    if (detailText) {
      const pre = document.createElement("pre");
      pre.textContent = detailText;
      details.appendChild(pre);
    }
    feed.appendChild(details);
    scrollBottom();
  }

  function applySnapshot(snap) {
    state.snapshot = snap;
    state.lastSeq = snap.last_seq || 0;
    state.streamingEl = null;
    state.streamingRaw = snap.streaming_text || "";

    $("session-title").textContent = snap.name || snap.session_id;
    const modeBadge = $("mode-badge");
    modeBadge.textContent = snap.mode;
    modeBadge.className = `pill mode-${snap.mode}`;

    $("mode-select").value = snap.mode;
    if (snap.model) {
      const modelSel = $("model-select");
      if (![...modelSel.options].some((o) => o.value === snap.model)) {
        const opt = document.createElement("option");
        opt.value = snap.model;
        opt.textContent = snap.model;
        modelSel.appendChild(opt);
      }
      modelSel.value = snap.model;
    }
    $("cwd-input").value = snap.cwd || "";
    $("think-toggle").checked = Boolean(snap.think);

    const tok = snap.tokens || {};
    $("ctx-badge").textContent = tok.ctx_max
      ? `Ctx ${(tok.ctx_used || 0).toLocaleString()} / ${tok.ctx_max.toLocaleString()}`
      : "";

    const todoBar = $("todo-bar");
    if (snap.todos && snap.todos.length) {
      const icons = { pending: "[ ]", in_progress: "[~]", completed: "[x]" };
      todoBar.textContent = snap.todos.map((t) => `${icons[t.status] || "[ ]"} ${t.content}`).join("\n");
      todoBar.classList.remove("hidden");
    } else {
      todoBar.classList.add("hidden");
    }

    const feed = $("chat-feed");
    feed.innerHTML = "";
    for (const m of snap.messages || []) {
      if (m.role === "user") {
        const prefix = m.image_count ? `[${m.image_count} image(s)] ` : "";
        appendMessage("user", prefix + (m.content || ""));
      } else if (m.role === "assistant") {
        if (m.content) {
          appendMessage("assistant", m.content);
        } else if (m.tool_calls && m.tool_calls.length) {
          appendToolChip(`Calling: ${m.tool_calls.join(", ")}`, "");
        }
      } else if (m.role === "tool") {
        appendToolChip(`Tool result: ${m.tool_name || "tool"}`, m.content || "");
      }
    }

    if (snap.streaming_text) {
      state.streamingEl = appendMessage("assistant", snap.streaming_text);
      state.streamingRaw = snap.streaming_text;
    }

    setRunningUI(Boolean(snap.running), Boolean(snap.waiting_for_gpu));
    renderApprovalCard(snap.pending_approval || null);
  }

  // ---- Approval Card (Milestone 2) ----
  function renderDiffHtml(diffText) {
    const lines = String(diffText || "").split("\n");
    return lines
      .map((line) => {
        const esc = escapeHtml(line);
        if (line.startsWith("+++") || line.startsWith("---")) return `<span class="diff-hunk">${esc}</span>`;
        if (line.startsWith("+")) return `<span class="diff-add">${esc}</span>`;
        if (line.startsWith("-")) return `<span class="diff-del">${esc}</span>`;
        if (line.startsWith("@@")) return `<span class="diff-hunk">${esc}</span>`;
        return `<span class="diff-ctx">${esc}</span>`;
      })
      .join("");
  }

  function renderApprovalCard(approval) {
    if (state.approvalTimer) {
      clearInterval(state.approvalTimer);
      state.approvalTimer = null;
    }
    state.pendingApproval = approval;
    const dock = $("approval-dock");
    if (!approval) {
      dock.innerHTML = "";
      dock.classList.add("hidden");
      return;
    }

    dock.classList.remove("hidden");
    const card = document.createElement("div");
    card.className = "approval-card";

    const head = document.createElement("div");
    head.className = "approval-head";
    const title = document.createElement("div");
    title.className = "approval-title";
    title.textContent = approval.title || `Approve ${approval.tool_name}`;
    const timer = document.createElement("div");
    timer.className = "approval-timer";
    head.appendChild(title);
    head.appendChild(timer);
    card.appendChild(head);

    if (approval.high_stakes || approval.reason) {
      const warn = document.createElement("div");
      warn.className = "approval-warn";
      warn.textContent = `${approval.high_stakes ? "HIGH STAKES: " : ""}${approval.reason || "Review carefully before approving."}`;
      card.appendChild(warn);
    }

    if (approval.preview_error) {
      const warn = document.createElement("div");
      warn.className = "approval-warn";
      warn.textContent = `Preview error (approval disabled): ${approval.preview_error}`;
      card.appendChild(warn);
    }

    if (approval.summary) {
      const sum = document.createElement("div");
      sum.className = "approval-summary";
      sum.textContent = approval.summary;
      card.appendChild(sum);
    }

    if (approval.diff) {
      const diffBox = document.createElement("div");
      diffBox.className = "diff-box";
      diffBox.innerHTML = renderDiffHtml(approval.diff);
      card.appendChild(diffBox);
    }

    const actions = document.createElement("div");
    actions.className = "approval-actions";

    const denyBtn = document.createElement("button");
    denyBtn.className = "btn danger";
    denyBtn.textContent = "Deny";

    const approveBtn = document.createElement("button");
    approveBtn.className = "btn success";
    approveBtn.textContent = "Approve";
    if (approval.preview_error) approveBtn.disabled = true;

    const sendDecision = async (approved) => {
      denyBtn.disabled = true;
      approveBtn.disabled = true;
      try {
        await api(`/api/sessions/${encodeURIComponent(state.activeSessionId)}/approve`, {
          method: "POST",
          body: JSON.stringify({ approval_id: approval.approval_id, approved }),
        });
      } catch (err) {
        appendNotice(`Approval response error: ${err.message}`, true);
      }
    };

    denyBtn.addEventListener("click", () => sendDecision(false));
    approveBtn.addEventListener("click", () => sendDecision(true));

    actions.appendChild(denyBtn);
    actions.appendChild(approveBtn);
    card.appendChild(actions);

    dock.innerHTML = "";
    dock.appendChild(card);

    const updateCountdown = () => {
      const left = Math.max(0, Math.ceil((approval.expires_at * 1000 - Date.now()) / 1000));
      timer.textContent = `Auto-denies in ${left}s`;
      if (left <= 0 && state.approvalTimer) {
        clearInterval(state.approvalTimer);
        state.approvalTimer = null;
      }
    };
    updateCountdown();
    state.approvalTimer = setInterval(updateCountdown, 500);
  }

  // ---- WebSocket with replay + exponential backoff ----
  function disconnectWs() {
    if (state.reconnectTimer) {
      clearTimeout(state.reconnectTimer);
      state.reconnectTimer = null;
    }
    if (state.ws) {
      try { state.ws.close(); } catch (_) {}
      state.ws = null;
    }
  }

  function connectWs(sessionId) {
    disconnectWs();
    if (!sessionId) return;
    const proto = location.protocol === "https:" ? "wss:" : "ws:";
    const url = `${proto}//${location.host}/ws/sessions/${encodeURIComponent(sessionId)}?since=${state.lastSeq}`;
    setConnStatus("busy", "Connecting...");
    const ws = new WebSocket(url);
    state.ws = ws;

    ws.onopen = () => {
      state.reconnectDelay = 1000;
      if (state.snapshot && state.snapshot.running) {
        setConnStatus("busy", state.snapshot.waiting_for_gpu ? "Waiting for GPU..." : "Working...");
      } else {
        setConnStatus("online", "Connected");
      }
    };

    ws.onmessage = (ev) => {
      let msg;
      try { msg = JSON.parse(ev.data); } catch (_) { return; }
      if (typeof msg.seq === "number") {
        if (msg.seq <= state.lastSeq) return;
        state.lastSeq = msg.seq;
      }
      handleEvent(msg);
    };

    ws.onclose = (ev) => {
      if (ev.code === 4401) {
        showLogin("Session expired. Sign in again.");
        return;
      }
      if (state.ws !== ws) return;
      setConnStatus("offline", "Reconnecting...");
      const delay = state.reconnectDelay;
      state.reconnectDelay = Math.min(10000, state.reconnectDelay * 2);
      state.reconnectTimer = setTimeout(() => {
        if (state.activeSessionId === sessionId) connectWs(sessionId);
      }, delay);
    };
  }

  function handleEvent(ev) {
    switch (ev.type) {
      case "ping":
        if (state.ws && state.ws.readyState === WebSocket.OPEN) {
          state.ws.send(JSON.stringify({ type: "pong" }));
        }
        break;
      case "resync":
      case "state":
        if (ev.snapshot) applySnapshot(ev.snapshot);
        break;
      case "user_message":
        state.streamingEl = null;
        state.streamingRaw = "";
        setRunningUI(true);
        appendMessage("user", (ev.image_count ? `[${ev.image_count} image(s)] ` : "") + (ev.content || ""));
        break;
      case "thinking":
        setRunningUI(true);
        setConnStatus("busy", `Step ${ev.step}...`);
        break;
      case "token":
        if (!state.streamingEl) {
          state.streamingRaw = "";
          state.streamingEl = appendMessage("assistant", "");
        }
        state.streamingRaw += ev.chunk || "";
        state.streamingEl.innerHTML = renderMarkdown(state.streamingRaw);
        scrollBottom();
        break;
      case "tool_start":
        state.streamingEl = null;
        state.streamingRaw = "";
        appendToolChip(
          `Running: ${ev.name} (step ${ev.step})`,
          JSON.stringify(ev.arguments || {}, null, 2)
        );
        break;
      case "tool_done":
        appendToolChip(`Done: ${ev.name} — ${ev.summary} (${ev.elapsed_s}s)`, "");
        break;
      case "approval_request":
        renderApprovalCard(ev.approval || null);
        refreshSessions();
        break;
      case "approval_resolved":
        renderApprovalCard(null);
        appendNotice(`Approval ${ev.reason || (ev.approved ? "approved" : "denied")}.`);
        refreshSessions();
        break;
      case "notice":
        appendNotice(ev.text || "");
        break;
      case "command_result":
        appendMessage("assistant", ev.text || "", { label: ev.command || "command" });
        break;
      case "turn_done":
      case "cancelled":
        state.streamingEl = null;
        state.streamingRaw = "";
        setRunningUI(false);
        renderApprovalCard(null);
        if (ev.snapshot) applySnapshot(ev.snapshot);
        refreshSessions();
        break;
      case "error":
        state.streamingEl = null;
        state.streamingRaw = "";
        setRunningUI(false);
        renderApprovalCard(null);
        appendNotice(`Error: ${ev.error || "Unknown error"}`, true);
        refreshSessions();
        break;
    }
  }

  // ---- Session operations ----
  async function refreshSessions() {
    try {
      const data = await api("/api/sessions");
      state.sessions = data.sessions || [];
      renderSessionsList();
    } catch (_) {}
  }

  async function selectSession(sessionId) {
    state.activeSessionId = sessionId;
    state.lastSeq = 0;
    const snap = await api(`/api/sessions/${encodeURIComponent(sessionId)}`);
    applySnapshot(snap);
    renderSessionsList();
    connectWs(sessionId);
  }

  async function createNewSession() {
    const snap = await api("/api/sessions", { method: "POST", body: JSON.stringify({}) });
    await refreshSessions();
    await selectSession(snap.session_id);
  }

  async function bootApp() {
    showApp();
    state.meta = await api("/api/meta");
    renderMetaControls();
    await refreshSessions();
    if (state.sessions.length > 0) {
      await selectSession(state.sessions[0].session_id);
    } else {
      await createNewSession();
    }
  }

  // ---- Image upload (client-side downscale to keep payload compact) ----
  function renderImagePreviews() {
    const bar = $("image-preview-bar");
    bar.innerHTML = "";
    if (!state.pendingImages.length) {
      bar.classList.add("hidden");
      return;
    }
    bar.classList.remove("hidden");
    state.pendingImages.forEach((img, idx) => {
      const wrap = document.createElement("div");
      wrap.className = "img-thumb";
      const el = document.createElement("img");
      el.src = img.dataUrl;
      const btn = document.createElement("button");
      btn.type = "button";
      btn.textContent = "\u00d7";
      btn.addEventListener("click", () => {
        state.pendingImages.splice(idx, 1);
        renderImagePreviews();
      });
      wrap.appendChild(el);
      wrap.appendChild(btn);
      bar.appendChild(wrap);
    });
  }

  function resizeImageToJpeg(file, maxDim = 1400) {
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onerror = () => reject(new Error("Failed to read image"));
      reader.onload = () => {
        const img = new Image();
        img.onerror = () => reject(new Error("Invalid image"));
        img.onload = () => {
          let { width, height } = img;
          if (Math.max(width, height) > maxDim) {
            const scale = maxDim / Math.max(width, height);
            width = Math.round(width * scale);
            height = Math.round(height * scale);
          }
          const canvas = document.createElement("canvas");
          canvas.width = width;
          canvas.height = height;
          const ctx = canvas.getContext("2d");
          ctx.drawImage(img, 0, 0, width, height);
          const dataUrl = canvas.toDataURL("image/jpeg", 0.85);
          resolve({ dataUrl, base64: dataUrl.split(",")[1] });
        };
        img.src = reader.result;
      };
      reader.readAsDataURL(file);
    });
  }

  // ---- Event listeners ----
  $("login-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const token = $("token-input").value.trim();
    if (!token) return;
    $("login-btn").disabled = true;
    $("login-error").classList.add("hidden");
    try {
      await api("/api/login", { method: "POST", body: JSON.stringify({ token }) });
      $("token-input").value = "";
      await bootApp();
    } catch (err) {
      $("login-error").textContent = err.message;
      $("login-error").classList.remove("hidden");
    } finally {
      $("login-btn").disabled = false;
    }
  });

  $("logout-btn").addEventListener("click", async () => {
    try { await api("/api/logout", { method: "POST" }); } catch (_) {}
    openDrawer(false);
    showLogin();
  });

  $("menu-btn").addEventListener("click", () => openDrawer(true));
  $("close-drawer-btn").addEventListener("click", () => openDrawer(false));
  $("drawer-backdrop").addEventListener("click", () => openDrawer(false));
  $("new-session-btn").addEventListener("click", async () => {
    openDrawer(false);
    await createNewSession();
  });

  async function patchSetting(payload) {
    if (!state.activeSessionId) return;
    try {
      const snap = await api(`/api/sessions/${encodeURIComponent(state.activeSessionId)}`, {
        method: "PATCH",
        body: JSON.stringify(payload),
      });
      applySnapshot(snap);
      refreshSessions();
    } catch (err) {
      appendNotice(`Settings update failed: ${err.message}`, true);
    }
  }

  $("mode-select").addEventListener("change", (e) => patchSetting({ mode: e.target.value }));
  $("model-select").addEventListener("change", (e) => patchSetting({ model: e.target.value }));
  $("think-toggle").addEventListener("change", (e) => patchSetting({ think: e.target.checked }));
  $("project-select").addEventListener("change", (e) => {
    if (e.target.value) {
      patchSetting({ cwd: e.target.value });
      e.target.value = "";
    }
  });
  $("cwd-apply-btn").addEventListener("click", () => {
    const val = $("cwd-input").value.trim();
    if (val) patchSetting({ cwd: val });
  });

  $("attach-btn").addEventListener("click", () => $("image-input").click());
  $("image-input").addEventListener("change", async (e) => {
    const files = [...(e.target.files || [])];
    e.target.value = "";
    for (const f of files) {
      if (state.pendingImages.length >= 4) break;
      try {
        const res = await resizeImageToJpeg(f);
        state.pendingImages.push(res);
      } catch (err) {
        appendNotice(`Image skipped: ${err.message}`, true);
      }
    }
    renderImagePreviews();
  });

  const promptInput = $("prompt-input");
  promptInput.addEventListener("input", () => {
    promptInput.style.height = "auto";
    promptInput.style.height = `${Math.min(140, promptInput.scrollHeight)}px`;
  });
  promptInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      $("composer-form").requestSubmit();
    }
  });

  $("composer-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const prompt = promptInput.value.trim();
    if (!prompt && !state.pendingImages.length) return;
    if (!state.activeSessionId) return;

    const images = state.pendingImages.map((i) => i.base64);
    promptInput.value = "";
    promptInput.style.height = "auto";
    state.pendingImages = [];
    renderImagePreviews();

    try {
      await api(`/api/sessions/${encodeURIComponent(state.activeSessionId)}/turn`, {
        method: "POST",
        body: JSON.stringify({ prompt, images: images.length ? images : null }),
      });
    } catch (err) {
      appendNotice(`Send failed: ${err.message}`, true);
    }
  });

  $("stop-btn").addEventListener("click", async () => {
    if (!state.activeSessionId) return;
    try {
      await api(`/api/sessions/${encodeURIComponent(state.activeSessionId)}/stop`, { method: "POST" });
      setConnStatus("busy", "Stopping...");
    } catch (err) {
      appendNotice(`Stop failed: ${err.message}`, true);
    }
  });

  // Register lightweight PWA service worker (caches static shell only, never /api or /ws)
  if ("serviceWorker" in navigator) {
    navigator.serviceWorker.register("/sw.js").catch(() => {});
  }

  // Boot: check existing session cookie
  (async () => {
    try {
      const me = await api("/api/auth/me");
      if (me.authenticated) {
        await bootApp();
      } else {
        showLogin();
      }
    } catch (_) {
      showLogin();
    }
  })();
})();
