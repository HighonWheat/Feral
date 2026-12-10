/* ==========================================================================
   Feral Desktop Studio — Frontend Controller (`ui/app.js`)
   ========================================================================== */
const state = {
  snapshot: null,
  ws: null,
  streamingCardEl: null,
  streamingThinkText: "",
  streamingAnswerText: "",
  draggedAgentId: null,
  thinkingMode: null, // null | "deep" | "fast"
  slashOpen: false,
  slashFiltered: [],
  slashIndex: 0,
  activeSessionId: null,
  sessions: [],
  isGenerating: false,
  pendingAttachments: [],
  mentionOpen: false,
  mentionItems: [],
  mentionIndex: 0,
  mentionTokenStart: -1,
  mentionTimer: null,
  workspaceFilesCache: [],
  cmdkOpen: false,
  cmdkItems: [],
  cmdkIndex: 0,
  editingEntryId: null,
  speakingEntryId: null,
  speechRec: null,
  isRecordingVoice: false,
};

let toastTimer = null;
function showToast(text) {
  const el = document.getElementById("studio-toast");
  if (!el) return;
  el.textContent = text;
  el.classList.remove("hidden");
  if (toastTimer) clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.add("hidden"), 2500);
}

function setGeneratingUI(active) {
  state.isGenerating = Boolean(active);
  const stopBtn = document.getElementById("btn-stop-chat");
  const sendBtn = document.getElementById("btn-send-chat");
  if (stopBtn) stopBtn.classList.toggle("hidden", !state.isGenerating);
  if (sendBtn) sendBtn.disabled = state.isGenerating;
}

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function formatInlineCode(str) {
  return escapeHtml(str).replace(/`([^`]+)`/g, '<code class="inline-code">$1</code>');
}

function prettyStatus(str) {
  const s = String(str ?? "");
  if (!s) return "Idle";
  return s.charAt(0).toUpperCase() + s.slice(1).toLowerCase();
}

function cleanConsoleLog(lines) {
  return (lines || [])
    .map((l) => String(l).replace(/^\[\d{2}:\d{2}:\d{2}\]\s*\[([A-Z]+)\]\s*/, "$1 · ").replace(/`/g, ""))
    .join("\n");
}

function highlightCodeSyntax(escapedCode) {
  return escapedCode
    .replace(/(#.*$)/gm, '<span class="tok-comment">$1</span>')
    .replace(
      /\b(def|class|return|import|from|if|elif|else|for|while|try|except|finally|with|as|assert|True|False|None|async|await)\b/g,
      '<span class="tok-kw">$1</span>'
    )
    .replace(/\b(\d+(?:\.\d+)?)\b/g, '<span class="tok-num">$1</span>');
}

function formatUnifiedDiff(diffText) {
  return escapeHtml(diffText)
    .split("\n")
    .map((line) => {
      if (line.startsWith("+") && !line.startsWith("+++")) {
        return `<span class="diff-add">${line}</span>`;
      }
      if (line.startsWith("-") && !line.startsWith("---")) {
        return `<span class="diff-del">${line}</span>`;
      }
      return line;
    })
    .join("\n");
}

function renderMarkdownWithCodeBlocks(rawText) {
  if (!rawText) return "";
  const parts = [];
  const codeBlockRegex = /```([a-zA-Z0-9_-]*)\n([\s\S]*?)```/g;
  let lastIndex = 0;
  let match;

  while ((match = codeBlockRegex.exec(rawText)) !== null) {
    if (match.index > lastIndex) {
      parts.push({ type: "text", content: rawText.slice(lastIndex, match.index) });
    }
    parts.push({
      type: "code",
      lang: match[1] || "code",
      content: match[2].replace(/\n$/, ""),
    });
    lastIndex = codeBlockRegex.lastIndex;
  }
  if (lastIndex < rawText.length) {
    parts.push({ type: "text", content: rawText.slice(lastIndex) });
  }

  return parts
    .map((p) => {
      if (p.type === "code") {
        const encoded = encodeURIComponent(p.content);
        const highlighted = highlightCodeSyntax(escapeHtml(p.content));
        return `
          <div class="code-block-wrap">
            <div class="code-block-header">
              <span>${escapeHtml(p.lang)}</span>
              <button class="copy-code-btn" onclick="copyCodeBlock(this, '${encoded}')">Copy</button>
            </div>
            <pre class="code-block-pre"><code>${highlighted}</code></pre>
          </div>
        `;
      } else {
        const blocks = escapeHtml(p.content)
          .split(/\n{2,}/)
          .map((blk) => {
            const trimmed = blk.trim();
            if (!trimmed) return "";
            const fmt = trimmed
              .replace(
                /\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g,
                '<a href="$2" target="_blank" rel="noopener noreferrer">$1 &#8599;</a>'
              )
              .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
              .replace(
                /`([^`]+)`/g,
                '<code style="background:rgba(255,255,255,0.06);padding:1.5px 6px;border-radius:5px;color:#f3f4f6;font-family:var(--font-mono);font-size:12.5px;">$1</code>'
              );
            if (/^#{1,3}\s+/.test(fmt)) {
              return `<h3>${fmt.replace(/^#{1,3}\s+/, "")}</h3>`;
            }
            const tblLines = fmt.split("\n").map((l) => l.trim());
            if (tblLines.length >= 2 && tblLines[0].startsWith("|") && /^\|[\s:-]+\|/.test(tblLines[1])) {
              const splitRow = (r) => r.replace(/^\||\|$/g, "").split("|").map((c) => c.trim());
              const headers = splitRow(tblLines[0]).map((h) => `<th>${h}</th>`).join("");
              const rows = tblLines
                .slice(2)
                .filter((r) => r.startsWith("|"))
                .map((r) => `<tr>${splitRow(r).map((c) => `<td>${c}</td>`).join("")}</tr>`)
                .join("");
              return `<table class="md-table"><thead><tr>${headers}</tr></thead><tbody>${rows}</tbody></table>`;
            }
            if (/^&gt;\s?/.test(fmt)) {
              return `<blockquote>${fmt.replace(/^&gt;\s?/gm, "").replace(/\n/g, "<br/>")}</blockquote>`;
            }
            if (trimmed === "---") {
              return `<hr style="border:none;border-top:1px solid var(--border-subtle);margin:12px 0;"/>`;
            }
            return `<p>${fmt.replace(/\n/g, "<br/>")}</p>`;
          })
          .join("");
        return blocks;
      }
    })
    .join("");
}

window.copyCodeBlock = function (btnEl, encodedCode) {
  const decoded = decodeURIComponent(encodedCode);
  navigator.clipboard.writeText(decoded).then(() => {
    const prev = btnEl.textContent;
    btnEl.textContent = "Copied";
    setTimeout(() => {
      btnEl.textContent = prev;
    }, 1400);
  });
};

const EMPTY_HERO_HTML = `
  <div class="empty-hero" id="chat-empty-hero">
    <div class="empty-hero-icon">
      <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"></polygon></svg>
    </div>
    <h1>What should we build or debug?</h1>
    <div class="empty-hero-chips">
      <button class="hero-chip" onclick="sendChatMessage('Run \`python -m unittest discover -s tests\` with \`run_powershell\`, read \`src/discounts.py\`, patch the discount bug with \`apply_diff_patch\`, and re-run the unit test to verify exit_code=0.')">Fix failing discount tests</button>
      <button class="hero-chip" onclick="sendChatMessage('Run \`ast_repo_map\` on \`.\` to map all Python classes and functions in the workspace.')">Map Python symbols</button>
      <button class="hero-chip" onclick="sendChatMessage('Read lines 1 to 10 of \`src/checkout.py\` using \`read_file_lines\` and summarize how \`checkout_total\` works.')">Explain checkout_total</button>
      <button class="hero-chip" onclick="sendChatMessage('Use \`web_research\` with query \`python unittest discover\` to look up unittest CLI flags.')">Lookup unittest flags</button>
    </div>
  </div>
`;

/* ==========================================================================
   1. SNAPSHOT RENDERING ACROSS ALL 5 MODULES
   ========================================================================== */
function applySnapshot(snap) {
  if (!snap) return;
  state.snapshot = snap;

  const hw = snap.integrations_panel?.hardware_cookbook || {};
  const wd = snap.workbenches?.loop_watchdog || {};
  const allocGb = ((hw.vram_allocated_mib || 7643) / 1024).toFixed(1);
  const totalGb = ((hw.total_vram_mib || 16276) / 1024).toFixed(1);

  document.getElementById("top-gpu-name").textContent = (hw.device_name || "RTX 5070 Ti").replace("NVIDIA GeForce ", "");
  document.getElementById("top-vram-bar").style.width = `${hw.vram_utilization_pct || 47}%`;
  document.getElementById("top-vram-text").textContent = `${allocGb} / ${totalGb} GB`;
  document.getElementById("top-watchdog-text").textContent = `Temp ${(wd.current_temperature ?? 0).toFixed(2)}`;

  if (snap.workspace_root) {
    const wsPill = document.getElementById("active-workspace-pill");
    const wsLbl = document.getElementById("active-workspace-label");
    const parts = String(snap.workspace_root).replace(/\\/g, "/").split("/").filter(Boolean);
    if (wsLbl) wsLbl.textContent = parts[parts.length - 1] || snap.workspace_root;
    if (wsPill) wsPill.title = `${snap.workspace_root} (click to switch folder)`;
  }

  renderChatHub(snap.chat_hub);
  renderAgentsBoard(snap.agents_board);
  renderKnowledgeBase(snap.knowledge_base);
  renderIntegrationsPanel(snap.integrations_panel);
  renderWorkbenches(snap.workbenches);
}

function renderChatHub(chatHub) {
  if (!chatHub) return;
  const ctx = chatHub.context_panel || {};
  const models = chatHub.available_models || [];
  const comp = chatHub.compaction || {};

  const modelSelect = document.getElementById("ctx-model-select");
  if (modelSelect && models.length > 0) {
    const ids = models.map((m) => m.id);
    if (ctx.model_id && !ids.includes(ctx.model_id)) {
      ids.unshift(ctx.model_id);
    }
    modelSelect.innerHTML = ids
      .map((id) => `<option value="${escapeHtml(id)}">${escapeHtml(id)}</option>`)
      .join("");
  }
  if (modelSelect) {
    if (ctx.model_id) {
      modelSelect.value = ctx.model_id;
      document.getElementById("active-model-banner").textContent = ctx.model_id;
    }
    if (modelSelect.selectedIndex < 0 && modelSelect.options.length > 0) {
      modelSelect.selectedIndex = 0;
    }
  }

  const sysTextarea = document.getElementById("ctx-system-prompt");
  if (sysTextarea && document.activeElement !== sysTextarea && ctx.system_prompt) {
    sysTextarea.value = ctx.system_prompt;
  }

  if (typeof ctx.temperature === "number") {
    document.getElementById("ctx-temp-slider").value = ctx.temperature;
    document.getElementById("ctx-temp-val").textContent = ctx.temperature.toFixed(2);
  }
  if (typeof ctx.max_new_tokens === "number") {
    document.getElementById("ctx-tokens-slider").value = ctx.max_new_tokens;
    document.getElementById("ctx-tokens-val").textContent = ctx.max_new_tokens;
  }
  if (typeof ctx.steering_scale === "number") {
    const steerSlider = document.getElementById("ctx-steer-slider");
    const steerVal = document.getElementById("ctx-steer-val");
    if (steerSlider) steerSlider.value = ctx.steering_scale;
    if (steerVal) steerVal.textContent = ctx.steering_scale.toFixed(2);
  }

  const activeTok = comp.active_tokens || 0;
  const maxTok = comp.max_context_tokens || 4096;
  const pct = Math.min(100, Math.round((activeTok / maxTok) * 100));
  document.getElementById("chat-token-gauge").textContent = `${activeTok.toLocaleString()} / ${maxTok.toLocaleString()} tok`;
  document.getElementById("chat-token-bar").style.width = `${Math.max(5, pct)}%`;
  document.getElementById("compaction-pass-label").textContent = `Compaction #${comp.compaction_count || 0}`;
  document.getElementById("ctx-agent-state-md").textContent = comp.agent_state_markdown || "# AGENT_STATE.md";

  if (chatHub.active_session_id) {
    state.activeSessionId = chatHub.active_session_id;
  }
  if (Array.isArray(chatHub.sessions)) {
    state.sessions = chatHub.sessions;
    renderSessionThreadsList();
  }
  if (typeof chatHub.is_generating === "boolean") {
    setGeneratingUI(chatHub.is_generating);
  }
  if ("thinking_mode" in chatHub && chatHub.thinking_mode !== undefined) {
    setThinkingMode(chatHub.thinking_mode);
  }

  if (!state.streamingCardEl) {
    const streamEl = document.getElementById("chat-stream");
    if (Array.isArray(chatHub.messages) && chatHub.messages.length > 0) {
      const total = chatHub.messages.length;
      streamEl.innerHTML = chatHub.messages.map((m, idx) => renderChatMessageCard(m, idx, total)).join("");
      if (state.editingEntryId === null) {
        streamEl.scrollTop = streamEl.scrollHeight;
      }
    } else {
      streamEl.innerHTML = EMPTY_HERO_HTML;
    }
  }
}

function renderSessionThreadsList() {
  const listEl = document.getElementById("session-threads-list");
  if (!listEl) return;
  if (!state.sessions || state.sessions.length === 0) {
    listEl.innerHTML = `<div style="padding:4px 10px;font-size:11.5px;color:var(--text-muted);">Current thread</div>`;
    return;
  }
  listEl.innerHTML = state.sessions
    .map((s) => {
      const isAct = s.session_id === state.activeSessionId;
      const pinIcon = s.pinned ? `<span class="thread-pin-dot" title="Pinned">&#9733;</span>` : "";
      return `
        <div class="thread-row ${isAct ? "active" : ""}"
             onclick="activateSessionThread('${escapeHtml(s.session_id)}')"
             ondblclick="promptRenameSession(event, '${escapeHtml(s.session_id)}')"
             title="${escapeHtml(s.title)} (double-click to rename)">
          <span class="thread-title-text">${pinIcon}${escapeHtml(s.title)}</span>
          <span class="thread-row-actions" onclick="event.stopPropagation()">
            <button type="button" class="thread-mini-btn" title="${s.pinned ? "Unpin" : "Pin"}" onclick="togglePinSession('${escapeHtml(s.session_id)}', ${!s.pinned})">${s.pinned ? "&#9733;" : "&#9734;"}</button>
            <button type="button" class="thread-mini-btn" title="Delete thread" onclick="deleteSessionThread('${escapeHtml(s.session_id)}')">&times;</button>
          </span>
        </div>
      `;
    })
    .join("");
}

window.createNewSessionThread = async function () {
  state.editingEntryId = null;
  const res = await fetch("/api/sessions", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ title: "New thread" }),
  });
  if (res.ok) {
    const data = await res.json();
    if (data.snapshot) applySnapshot(data.snapshot);
    document.getElementById("chat-input")?.focus();
  }
};

window.activateSessionThread = async function (sessionId) {
  if (!sessionId || sessionId === state.activeSessionId) return;
  state.editingEntryId = null;
  const res = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}/activate`, { method: "POST" });
  if (res.ok) {
    const data = await res.json();
    if (data.snapshot) applySnapshot(data.snapshot);
    const chatTab = document.querySelector('.nav-tab[data-target="view-chat"]');
    if (chatTab && !chatTab.classList.contains("active")) chatTab.click();
  }
};

window.togglePinSession = async function (sessionId, pinned) {
  const res = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ pinned }),
  });
  if (res.ok) {
    const data = await res.json();
    if (data.snapshot) applySnapshot(data.snapshot);
  }
};

window.promptRenameSession = async function (ev, sessionId) {
  ev.stopPropagation();
  const curr = state.sessions.find((x) => x.session_id === sessionId);
  const nextTitle = window.prompt("Rename thread:", curr ? curr.title : "");
  if (!nextTitle || !nextTitle.trim()) return;
  const res = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ title: nextTitle.trim() }),
  });
  if (res.ok) {
    const data = await res.json();
    if (data.snapshot) applySnapshot(data.snapshot);
  }
};

window.deleteSessionThread = async function (sessionId) {
  const res = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}`, { method: "DELETE" });
  if (res.ok) {
    const data = await res.json();
    if (data.snapshot) applySnapshot(data.snapshot);
    showToast("Thread removed");
  }
};

window.exportActiveSessionMarkdown = async function () {
  const sid = state.activeSessionId;
  if (!sid) return;
  const res = await fetch(`/api/sessions/${encodeURIComponent(sid)}/export?format=md`);
  if (!res.ok) return;
  const mdText = await res.text();
  downloadMarkdownBlob(mdText, `feral-${sid}.md`);
  showToast("Exported conversation as Markdown");
};

function downloadMarkdownBlob(mdText, filename) {
  const blob = new Blob([mdText], { type: "text/markdown;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

window.copyRawMessage = function (btnEl, encodedText) {
  const decoded = decodeURIComponent(encodedText);
  navigator.clipboard.writeText(decoded).then(() => {
    const prev = btnEl.textContent;
    btnEl.textContent = "Copied";
    setTimeout(() => {
      btnEl.textContent = prev;
    }, 1300);
  });
};

window.startEditUserTurn = function (entryId) {
  state.editingEntryId = entryId;
  if (state.snapshot?.chat_hub) renderChatHub(state.snapshot.chat_hub);
  setTimeout(() => document.getElementById(`inline-edit-ta-${entryId}`)?.focus(), 20);
};

window.cancelEditUserTurn = function () {
  state.editingEntryId = null;
  if (state.snapshot?.chat_hub) renderChatHub(state.snapshot.chat_hub);
};

window.submitEditUserTurn = async function (entryId) {
  const ta = document.getElementById(`inline-edit-ta-${entryId}`);
  const text = ta ? ta.value.trim() : "";
  if (!text) return;
  state.editingEntryId = null;
  setGeneratingUI(true);
  try {
    const res = await fetch("/api/chat/edit", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        entry_id: entryId,
        message: text,
        max_steps: 5,
        thinking_mode: state.thinkingMode,
      }),
    });
    const data = await res.json();
    state.streamingCardEl = null;
    if (!res.ok) {
      showToast(data.detail || "Unable to edit turn");
      await refreshSnapshot();
      return;
    }
    if (data.snapshot) applySnapshot(data.snapshot);
  } finally {
    setGeneratingUI(false);
  }
};

window.regenerateLastResponse = async function () {
  if (state.isGenerating) return;
  setGeneratingUI(true);
  try {
    const res = await fetch("/api/chat/regenerate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        max_steps: 5,
        thinking_mode: state.thinkingMode,
      }),
    });
    const data = await res.json();
    state.streamingCardEl = null;
    if (!res.ok) {
      showToast(data.detail || "Unable to regenerate");
      return;
    }
    if (data.steps && data.steps.length > 0) {
      const lastStep = data.steps[data.steps.length - 1];
      document.getElementById("last-speed-badge").textContent = `${lastStep.tokens_per_sec} tok/s`;
    }
    if (data.snapshot) applySnapshot(data.snapshot);
  } finally {
    setGeneratingUI(false);
  }
};

window.stopActiveGeneration = async function () {
  await fetch("/api/chat/stop", { method: "POST" });
  setGeneratingUI(false);
  showToast("Stopping generation…");
};

window.toggleSpeakMessage = function (entryId, encodedText) {
  if (!("speechSynthesis" in window)) {
    showToast("Speech synthesis not supported in this browser");
    return;
  }
  if (window.speechSynthesis.speaking && state.speakingEntryId === entryId) {
    window.speechSynthesis.cancel();
    state.speakingEntryId = null;
    if (state.snapshot?.chat_hub) renderChatHub(state.snapshot.chat_hub);
    return;
  }
  window.speechSynthesis.cancel();
  const plain = decodeURIComponent(encodedText)
    .replace(/```[\s\S]*?```/g, " Code block omitted. ")
    .replace(/[#*_`>|]/g, " ")
    .replace(/\[([^\]]+)\]\([^)]+\)/g, "$1");
  const utter = new SpeechSynthesisUtterance(plain);
  state.speakingEntryId = entryId;
  utter.onend = () => {
    state.speakingEntryId = null;
    if (state.snapshot?.chat_hub) renderChatHub(state.snapshot.chat_hub);
  };
  window.speechSynthesis.speak(utter);
  if (state.snapshot?.chat_hub) renderChatHub(state.snapshot.chat_hub);
};

function renderChatMessageCard(entry, idx = 0, totalMsgs = 1) {
  const encodedContent = encodeURIComponent(entry.content || "");
  if (entry.role === "user") {
    const attPills =
      Array.isArray(entry.attachments) && entry.attachments.length > 0
        ? `<div class="msg-attachments-row">${entry.attachments
            .map((a) => `<span class="msg-file-chip">${escapeHtml(a)}</span>`)
            .join("")}</div>`
        : "";

    if (typeof entry.id === "number" && state.editingEntryId === entry.id) {
      return `
        <div class="msg-card user">
          <div class="inline-edit-box">
            <textarea id="inline-edit-ta-${entry.id}" class="textarea-control" style="min-height:68px;font-family:var(--font-sans);">${escapeHtml(entry.content || "")}</textarea>
            <div style="display:flex;justify-content:flex-end;gap:8px;">
              <button type="button" class="btn-secondary" style="padding:4px 10px;font-size:12px;" onclick="cancelEditUserTurn()">Cancel</button>
              <button type="button" class="btn-primary" style="padding:4px 12px;font-size:12px;" onclick="submitEditUserTurn(${entry.id})">Save &amp; resend</button>
            </div>
          </div>
        </div>
      `;
    }

    const editBtn =
      typeof entry.id === "number"
        ? `<button type="button" class="msg-action-btn" onclick="startEditUserTurn(${entry.id})">Edit</button>`
        : "";
    return `
      <div class="msg-card user">
        ${attPills}
        <div class="user-bubble">${renderMarkdownWithCodeBlocks(entry.content)}</div>
        <div class="msg-actions-bar">
          <button type="button" class="msg-action-btn" onclick="copyRawMessage(this, '${encodedContent}')">Copy</button>
          ${editBtn}
        </div>
      </div>
    `;
  }

  const thinkBlock = entry.think
    ? `
      <details class="think-drawer">
        <summary class="think-summary">
          <span>&#9656; Thought process</span>
          <span style="font-size:11px;color:var(--text-muted);">View reasoning</span>
        </summary>
        <div class="think-body">${escapeHtml(entry.think)}</div>
      </details>
    `
    : "";

  const toolStatus = entry.tool_observation?.includes("[exit_code=0]") ? "exit 0" : "executed";
  const toolBlock = entry.tool_call
    ? `
      <details class="think-drawer">
        <summary class="think-summary">
          <span>&#9656; Ran <code style="font-family:var(--font-mono);color:var(--text-primary);">${escapeHtml(entry.tool_call.name)}</code></span>
          <span style="font-family:var(--font-mono);font-size:11px;color:var(--status-ok);">${toolStatus}</span>
        </summary>
        <div class="think-body">${escapeHtml(JSON.stringify(entry.tool_call.arguments, null, 2))}${
          entry.tool_observation ? "\n\n" + escapeHtml(entry.tool_observation) : ""
        }</div>
      </details>
    `
    : "";

  const vf = entry.vision_frame;
  const visionBlock =
    vf && vf.base64_png
      ? `
      <div class="inline-vision-card">
        <div class="inline-vision-bar">
          <span>Browser view &middot; <strong>${escapeHtml(vf.title || "Live page")}</strong></span>
          ${
            vf.url && vf.url.startsWith("http")
              ? `<a href="${escapeHtml(vf.url)}" target="_blank" rel="noopener noreferrer">${escapeHtml(vf.url)} &#8599;</a>`
              : ""
          }
        </div>
        <img class="inline-vision-img" src="data:image/png;base64,${vf.base64_png}" alt="${escapeHtml(vf.title || "Browser capture")}" />
      </div>
    `
      : "";

  const ansBlock = entry.content
    ? `<div class="md-content">${renderMarkdownWithCodeBlocks(entry.content)}</div>`
    : "";

  const isLatestAssistant = idx === totalMsgs - 1;
  const isSpeaking = typeof entry.id === "number" && state.speakingEntryId === entry.id;
  const actionsBlock = entry.content
    ? `
      <div class="msg-actions-bar">
        <button type="button" class="msg-action-btn" onclick="copyRawMessage(this, '${encodedContent}')">Copy</button>
        ${
          isLatestAssistant
            ? `<button type="button" class="msg-action-btn" onclick="regenerateLastResponse()">Regenerate</button>`
            : ""
        }
        ${
          typeof entry.id === "number"
            ? `<button type="button" class="msg-action-btn" onclick="toggleSpeakMessage(${entry.id}, '${encodedContent}')">${
                isSpeaking ? "Stop audio" : "Read aloud"
              }</button>`
            : ""
        }
      </div>
    `
    : "";

  const speedLabel = entry.tokens_per_sec ? `${entry.tokens_per_sec} tok/s` : "";

  return `
    <div class="msg-card assistant">
      <div class="assistant-meta">
        <strong style="color:var(--text-secondary);font-weight:600;">Feral</strong>
        ${speedLabel ? `<span>&middot; ${escapeHtml(speedLabel)}</span>` : ""}
      </div>
      ${thinkBlock}
      ${toolBlock}
      ${visionBlock}
      ${ansBlock}
      ${actionsBlock}
    </div>
  `;
}

/* ==========================================================================
   2. MODULE 2: AUTONOMOUS AGENTS BOARD & TASK PIPELINE
   ========================================================================== */
function renderAgentsBoard(board) {
  if (!board) return;
  const cards = board.cards || [];
  document.getElementById("badge-agents-count").textContent = cards.length;

  const gridEl = document.getElementById("agents-grid");
  gridEl.innerHTML = cards
    .map(
      (c, idx) => `
      <div class="agent-card"
           draggable="true"
           data-agent-id="${escapeHtml(c.agent_id)}"
           data-col="${c.grid_col}"
           data-row="${c.grid_row}"
           ondragstart="onAgentDragStart(event, '${escapeHtml(c.agent_id)}')"
           ondragover="onAgentDragOver(event)"
           ondrop="onAgentDrop(event, ${idx % 3}, ${Math.floor(idx / 3)})">
        <div class="agent-card-top">
          <div>
            <div class="agent-title">${escapeHtml(c.name)}</div>
            <div style="font-family:var(--font-mono);font-size:11px;color:var(--text-muted);margin-top:2px;">
              ${escapeHtml(c.agent_id)} &middot; Step ${c.steps_completed}/${c.max_steps}
            </div>
          </div>
          <span class="status-badge status-${escapeHtml(c.status)}">${escapeHtml(c.status)}</span>
        </div>

        <div class="agent-goal">${formatInlineCode(c.goal)}</div>

        <pre class="agent-console">${escapeHtml(cleanConsoleLog(c.console_log))}</pre>

        <div class="agent-actions">
          <span style="font-family:var(--font-mono);font-size:11px;color:var(--text-muted);">
            ${c.child_context_tokens || 0} &rarr; ${c.parent_summary_tokens || 0} tok
          </span>
          <div style="display:flex;gap:6px;">
            <button class="btn-secondary" style="padding:5px 10px;font-size:12px;" onclick="controlAgentCard('${escapeHtml(c.agent_id)}', 'pause')">Pause</button>
            <button class="btn-secondary" style="padding:5px 10px;font-size:12px;" onclick="controlAgentCard('${escapeHtml(c.agent_id)}', 'resume')">Resume</button>
            <button class="btn-primary" style="padding:5px 12px;font-size:12px;" onclick="deployAgentCard('${escapeHtml(c.agent_id)}')">Deploy</button>
          </div>
        </div>
      </div>
    `
    )
    .join("");

  document.querySelectorAll("#agents-grid .agent-console").forEach((el) => {
    el.scrollTop = el.scrollHeight;
  });

  const dag = board.dag || {};
  document.getElementById("dag-mission-title").textContent = dag.goal || "Autonomous workflow";
  document.getElementById("dag-progress-label").textContent = `${dag.progress_pct || 0}% (${dag.completed_nodes || 0}/${dag.total_nodes || 0})`;
  document.getElementById("dag-progress-bar").style.width = `${dag.progress_pct || 0}%`;

  const dagList = document.getElementById("dag-nodes-list");
  dagList.innerHTML = (dag.nodes || [])
    .map(
      (n) => `
      <div class="dag-node-card">
        <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:12px;margin-bottom:4px;">
          <span style="font-weight:600;font-size:13px;color:var(--text-primary);line-height:1.4;">${formatInlineCode(n.title)}</span>
          <span class="status-badge status-${escapeHtml(n.status)}" style="flex-shrink:0;">${escapeHtml(prettyStatus(n.status))}</span>
        </div>
        <div style="font-size:11.5px;color:var(--text-muted);">
          ${escapeHtml(n.assigned_agent)}${(n.dependencies || []).length ? ` &middot; after ${escapeHtml(n.dependencies.join(", "))}` : ""}
        </div>
      </div>
    `
    )
    .join("");
}

window.onAgentDragStart = function (ev, agentId) {
  state.draggedAgentId = agentId;
  ev.currentTarget.classList.add("dragging");
};

window.onAgentDragOver = function (ev) {
  ev.preventDefault();
};

window.onAgentDrop = async function (ev, targetCol, targetRow) {
  ev.preventDefault();
  const agentId = state.draggedAgentId;
  if (!agentId) return;
  await fetch(`/api/agents/${encodeURIComponent(agentId)}/move`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ grid_col: targetCol, grid_row: targetRow }),
  });
  await refreshSnapshot();
};

window.deployAgentCard = async function (agentId) {
  await fetch(`/api/agents/${encodeURIComponent(agentId)}/deploy`, { method: "POST" });
  await refreshSnapshot();
};

window.controlAgentCard = async function (agentId, action) {
  await fetch(`/api/agents/${encodeURIComponent(agentId)}/control`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ action }),
  });
  await refreshSnapshot();
};

/* ==========================================================================
   3. MODULE 3: KNOWLEDGE BASE & VECTOR STORAGE
   ========================================================================== */
function renderKnowledgeBase(kb) {
  if (!kb) return;
  const cols = kb.collections || [];
  document.getElementById("badge-kb-count").textContent = cols.length;

  const sel = document.getElementById("kb-target-collection");
  if (sel && cols.length > 0) {
    const prevVal = sel.value;
    sel.innerHTML = cols
      .map((c) => `<option value="${escapeHtml(c.collection_id)}">${escapeHtml(c.name)}</option>`)
      .join("");
    if (prevVal && cols.some((c) => c.collection_id === prevVal)) {
      sel.value = prevVal;
    }
  }

  const grid = document.getElementById("kb-collections-grid");
  grid.innerHTML = cols
    .map(
      (c) => `
      <div class="collection-card" id="col-card-${escapeHtml(c.collection_id)}">
        <div class="agent-card-top">
          <div>
            <div class="agent-title">${escapeHtml(c.name)}</div>
            <div style="font-family:var(--font-mono);font-size:11px;color:var(--text-muted);margin-top:2px;">
              ${escapeHtml(c.collection_id)} &middot; ${c.embedding_dim}d cosine
            </div>
          </div>
          <span class="status-badge status-${escapeHtml(c.status)}">${escapeHtml(c.status)}</span>
        </div>
        <div style="font-size:12.5px;color:var(--text-secondary);">${escapeHtml(c.description || "Local vector cluster")}</div>
        <div>
          <div class="field-label" style="margin-bottom:5px;">
            <span>Indexed</span>
            <span id="prog-text-${escapeHtml(c.collection_id)}">${(c.embedding_progress_pct ?? 100).toFixed(0)}%</span>
          </div>
          <div class="progress-track">
            <div class="progress-fill" id="prog-bar-${escapeHtml(c.collection_id)}" style="width:${c.embedding_progress_pct ?? 100}%;"></div>
          </div>
        </div>
        <div style="display:flex;gap:8px;flex-wrap:wrap;">
          <span class="subtle-pill">${c.document_count} ${c.document_count === 1 ? "file" : "files"}</span>
          <span class="subtle-pill">${c.chunk_count} ${c.chunk_count === 1 ? "chunk" : "chunks"}</span>
          ${(c.documents || []).map((d) => `<span class="subtle-pill">${escapeHtml(d)}</span>`).join("")}
        </div>
      </div>
    `
    )
    .join("");
}

/* ==========================================================================
   4. MODULE 4: INTEGRATIONS & HARDWARE TELEMETRY
   ========================================================================== */
function renderIntegrationsPanel(panel) {
  if (!panel) return;
  const cfg = panel.config || {};
  const hw = panel.hardware_cookbook || {};

  document.getElementById("int-searxng-enabled").checked = !!cfg.searxng_enabled;
  document.getElementById("int-searxng-endpoint").value = cfg.searxng_endpoint || "http://localhost:8080/search";
  document.getElementById("int-headless-enabled").checked = !!cfg.headless_browser_enabled;
  document.getElementById("int-vision-enabled").checked = !!cfg.vision_screenshots_enabled;

  document.getElementById("int-email-enabled").checked = !!cfg.email_enabled;
  document.getElementById("int-imap-host").value = cfg.imap_host || "127.0.0.1";
  document.getElementById("int-imap-port").value = cfg.imap_port || 1143;
  document.getElementById("int-smtp-host").value = cfg.smtp_host || "127.0.0.1";
  document.getElementById("int-smtp-port").value = cfg.smtp_port || 1025;
  document.getElementById("int-email-account").value = cfg.email_account || "feral-agent@localhost.local";

  document.getElementById("int-calendar-enabled").checked = !!cfg.calendar_sync_enabled;
  document.getElementById("int-caldav-endpoint").value = cfg.caldav_endpoint || "http://localhost:5232/feral/calendar.ics";
  document.getElementById("int-watchdog-enabled").checked = !!cfg.loop_watchdog_enabled;
  document.getElementById("int-timetravel-enabled").checked = !!cfg.git_time_travel_enabled;

  document.getElementById("hw-arch-badge").textContent = `${hw.architecture || "NVIDIA Blackwell"} · ${hw.compute_capability || "sm_120"}`;
  document.getElementById("hw-vram-detail").textContent = `${Math.round(hw.vram_allocated_mib || 7643).toLocaleString()} / ${Math.round(hw.total_vram_mib || 16276).toLocaleString()} MB`;
  document.getElementById("hw-vram-bar").style.width = `${hw.vram_utilization_pct || 47}%`;

  const thermalEl = document.getElementById("hw-thermal-val");
  if (thermalEl) {
    thermalEl.textContent = `${hw.gpu_temp_celsius || 46}°C · ${Math.round(hw.gpu_power_watts || 62)} W`;
  }

  const rec = hw.cookbook_recommendations || {};
  const gguf = rec.gguf_artifact || {};
  document.getElementById("hw-cookbook-box").textContent = [
    `Device       : ${hw.device_name || "NVIDIA GeForce RTX 5070 Ti"}`,
    `VRAM Free    : ${hw.vram_free_mib || 8466} MiB free (${hw.vram_reserved_mib || 7810} MiB reserved)`,
    `Recipe       : ${rec.active_precision_recipe || "4-bit NF4 + DoRA Norm Fusion"}`,
    `Safe Context : ${rec.max_safe_context_tokens || 8192} tokens (compacts @ ${rec.compactor_trigger_tokens || 3072})`,
    `GGUF Export  : ${gguf.filename || "feral-qwen3.5-9b-grpo-q4_k_m.gguf"} (${gguf.size_mib || 3964} MiB)`,
  ].join("\n");
}

/* ==========================================================================
   5. MODULE 5: DEVELOPER WORKBENCHES
   ========================================================================== */
function renderWorkbenches(wb) {
  if (!wb) return;
  const diffs = wb.diff_ledger || [];
  document.getElementById("diff-count-badge").textContent = `${diffs.length} ${diffs.length === 1 ? "patch" : "patches"}`;
  const diffList = document.getElementById("workbench-diff-list");
  diffList.innerHTML = diffs.length
    ? diffs
        .slice()
        .reverse()
        .map(
          (d) => `
        <div class="dag-node-card">
          <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
            <span style="font-family:var(--font-mono);font-size:12px;font-weight:500;">#${d.patch_id} &middot; ${escapeHtml(d.path)}</span>
            <button class="btn-secondary" style="padding:3px 9px;font-size:11.5px;" onclick="rollbackPatch(${d.patch_id})">Revert</button>
          </div>
          <pre class="diff-pre">${formatUnifiedDiff(d.unified_diff)}</pre>
        </div>
      `
        )
        .join("")
    : `<div style="color:var(--text-muted);font-size:13px;">No patches recorded yet.</div>`;

  const tt = wb.git_time_travel || {};
  document.getElementById("git-head-badge").textContent = `HEAD: ${tt.head_short_sha || "init"} · Strikes ${tt.consecutive_strikes || 0}/${tt.max_strikes || 3}`;
  const gitList = document.getElementById("workbench-git-list");
  gitList.innerHTML = (tt.checkpoints || [])
    .slice()
    .reverse()
    .map(
      (cp) => `
      <div class="dag-node-card" style="display:flex;justify-content:space-between;align-items:center;">
        <div>
          <div style="font-family:var(--font-mono);font-size:11.5px;color:${cp.verified_green ? "var(--status-ok)" : "var(--text-secondary)"};">
            #${cp.checkpoint_id} &middot; ${escapeHtml(cp.short_sha)} ${cp.verified_green ? "&bull; Verified" : ""}
          </div>
          <div style="font-size:12.5px;margin-top:2px;">${escapeHtml(cp.label)}</div>
        </div>
        <button class="btn-secondary" style="padding:4px 10px;font-size:11.5px;" onclick="rollbackGit(${cp.checkpoint_id})">Restore</button>
      </div>
    `
    )
    .join("");

  const termHist = wb.terminal_history || [];
  const termLog = document.getElementById("workbench-term-log");
  if (termHist.length > 0) {
    termLog.textContent = termHist
      .map((h) => `PS> ${h.command}\n${h.output}`)
      .join("\n\n");
    termLog.scrollTop = termLog.scrollHeight;
  }

  const frames = wb.vision_frames || [];
  const vBox = document.getElementById("workbench-vision-box");
  if (frames.length > 0) {
    const latest = frames[frames.length - 1];
    vBox.innerHTML = `
      <div style="font-size:12px;color:var(--text-secondary);">
        ${escapeHtml(latest.title)} &middot; ${latest.width}&times;${latest.height} (${latest.file_size_kb} KB)
      </div>
      ${
        latest.base64_png
          ? `<img src="data:image/png;base64,${latest.base64_png}" style="width:100%;max-height:190px;object-fit:contain;border:1px solid var(--border-subtle);border-radius:8px;" />`
          : ""
      }
    `;
  } else {
    vBox.innerHTML = `<div style="color:var(--text-muted);font-size:13px;">Click "Capture browser frame" to render a live 1280&times;800 viewport preview.</div>`;
  }
}

window.rollbackPatch = async function (patchId) {
  await fetch("/api/workbenches/rollback-patch", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ patch_id: patchId }),
  });
  await refreshSnapshot();
};

window.rollbackGit = async function (cpId) {
  await fetch("/api/workbenches/rollback-git", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ checkpoint_id_or_sha: cpId }),
  });
  await refreshSnapshot();
};

/* ==========================================================================
   6. NETWORK, WEBSOCKET & INTERACTIVE EVENT BINDINGS
   ========================================================================== */
async function refreshSnapshot() {
  const res = await fetch("/api/snapshot");
  if (res.ok) {
    const snap = await res.json();
    applySnapshot(snap);
  }
}

function connectWebSocket() {
  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  const ws = new WebSocket(`${proto}//${location.host}/ws`);
  state.ws = ws;

  ws.onopen = () => {
    document.getElementById("ws-status-dot").style.background = "var(--status-ok)";
    document.getElementById("ws-status-label").textContent = "Live";
  };

  ws.onmessage = (ev) => {
    const msg = JSON.parse(ev.data);
    if (msg.type === "snapshot") {
      applySnapshot(msg.snapshot);
    } else if (msg.type === "chat_stream_token") {
      handleStreamingToken(msg);
    } else if (msg.type === "chat_assistant") {
      state.streamingCardEl = null;
      state.streamingThinkText = "";
      state.streamingAnswerText = "";
      refreshSnapshot();
    } else if (msg.type === "generation_state") {
      setGeneratingUI(msg.is_generating);
    } else if (msg.type === "agent_card_updated") {
      refreshSnapshot();
    } else if (msg.type === "kb_embedding_progress") {
      const bar = document.getElementById(`prog-bar-${msg.collection_id}`);
      const txt = document.getElementById(`prog-text-${msg.collection_id}`);
      if (bar) bar.style.width = `${msg.progress_pct}%`;
      if (txt) txt.textContent = `${msg.progress_pct.toFixed(0)}%`;
    }
  };

  ws.onclose = () => {
    document.getElementById("ws-status-dot").style.background = "var(--status-warn)";
    document.getElementById("ws-status-label").textContent = "Syncing";
    setTimeout(connectWebSocket, 2500);
  };
}

function handleStreamingToken(msg) {
  const streamEl = document.getElementById("chat-stream");
  const emptyHero = document.getElementById("chat-empty-hero");
  if (emptyHero) emptyHero.remove();

  if (!state.streamingCardEl) {
    state.streamingThinkText = "";
    state.streamingAnswerText = "";
    const card = document.createElement("div");
    card.className = "msg-card assistant";
    card.innerHTML = `
      <div class="assistant-meta">
        <strong style="color:var(--text-primary);font-weight:600;">Feral</strong>
        <span>&middot; Thinking…</span>
      </div>
      <details class="think-drawer" open>
        <summary class="think-summary"><span>&#9656; Thought process</span></summary>
        <div class="think-body" id="live-think-box"></div>
      </details>
      <div class="md-content" id="live-ans-box" style="white-space:pre-wrap;"></div>
    `;
    streamEl.appendChild(card);
    state.streamingCardEl = card;
  }
  if (msg.section === "think") {
    state.streamingThinkText += msg.text;
    const tb = state.streamingCardEl.querySelector("#live-think-box");
    if (tb) tb.textContent = state.streamingThinkText;
  } else {
    state.streamingAnswerText += msg.text;
    const ab = state.streamingCardEl.querySelector("#live-ans-box");
    if (ab) ab.textContent = state.streamingAnswerText;
  }
  streamEl.scrollTop = streamEl.scrollHeight;
}

/* ==========================================================================
   SLASH COMMAND PALETTE (Discord / Antigravity Style)
   ========================================================================== */
const SLASH_ICONS = {
  think: '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 2a7 7 0 0 1 7 7c0 2.38-1.19 4.47-3 5.74V17a2 2 0 0 1-2 2h-4a2 2 0 0 1-2-2v-2.26C6.19 13.47 5 11.38 5 9a7 7 0 0 1 7-7z"/><line x1="9" y1="22" x2="15" y2="22"/></svg>',
  fast: '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/></svg>',
  fix: '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M14.7 6.3a1 1 0 0 0 0 1.4l1.6 1.6a1 1 0 0 0 1.4 0l3.77-3.77a6 6 0 0 1-7.94 7.94l-6.91 6.91a2.12 2.12 0 0 1-3-3l6.91-6.91a6 6 0 0 1 7.94-7.94l-3.76 3.76z"/></svg>',
  map: '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="18" cy="5" r="3"/><circle cx="6" cy="12" r="3"/><circle cx="18" cy="19" r="3"/><line x1="8.59" y1="13.51" x2="15.42" y2="17.49"/><line x1="15.41" y1="6.51" x2="8.59" y2="10.49"/></svg>',
  run: '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="4 17 10 11 4 5"/><line x1="12" y1="19" x2="20" y2="19"/></svg>',
  research: '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><line x1="2" y1="12" x2="22" y2="12"/><path d="M12 2a15.3 15.3 0 0 1 4 10 15.3 15.3 0 0 1-4 10 15.3 15.3 0 0 1-4-10 15.3 15.3 0 0 1 4-10z"/></svg>',
  kb: '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M21 12c0 1.66-4 3-9 3s-9-1.34-9-3"/><path d="M3 5v14c0 1.66 4 3 9 3s9-1.34 9-3V5"/></svg>',
  agent: '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="3" width="7" height="7" rx="1.5"/><rect x="14" y="3" width="7" height="7" rx="1.5"/><rect x="14" y="14" width="7" height="7" rx="1.5"/><rect x="3" y="14" width="7" height="7" rx="1.5"/></svg>',
  compact: '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="4 14 10 14 10 20"/><polyline points="20 10 14 10 14 4"/><line x1="14" y1="10" x2="21" y2="3"/><line x1="3" y1="21" x2="10" y2="14"/></svg>',
  model: '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="4" y1="21" x2="4" y2="14"/><line x1="4" y1="10" x2="4" y2="3"/><line x1="12" y1="21" x2="12" y2="12"/><line x1="12" y1="8" x2="12" y2="3"/><line x1="20" y1="21" x2="20" y2="16"/><line x1="20" y1="12" x2="20" y2="3"/></svg>',
  rollback: '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="1 4 1 10 7 10"/><path d="M3.51 15a9 9 0 1 0 2.13-9.36L1 10"/></svg>',
  clear: '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 6h18"/><path d="M8 6V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"/><path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6"/></svg>',
};

const SLASH_COMMANDS = [
  {
    name: "think",
    argHint: "[prompt]",
    desc: "Deep step-by-step <think> reasoning (1,024 token budget) or toggle Deep Think mode",
    category: "Reasoning",
    icon: SLASH_ICONS.think,
    instantIfNoArgs: false,
    keywords: "reasoning chain of thought deep cot brain",
  },
  {
    name: "fast",
    argHint: "[prompt]",
    desc: "Concise low-latency response mode (256 token cap, brief <think>)",
    category: "Reasoning",
    icon: SLASH_ICONS.fast,
    instantIfNoArgs: false,
    keywords: "quick speed concise direct turbo",
  },
  {
    name: "fix",
    argHint: "[file or test]",
    desc: "Autonomous inspect, surgical diff patch, and PowerShell unittest loop",
    category: "Engineering",
    icon: SLASH_ICONS.fix,
    instantIfNoArgs: false,
    keywords: "debug patch bug repair unittest",
  },
  {
    name: "map",
    argHint: "[directory]",
    desc: "Extract Python AST classes and functions across the workspace",
    category: "Tools",
    icon: SLASH_ICONS.map,
    instantIfNoArgs: false,
    keywords: "ast repo symbols structure files",
  },
  {
    name: "run",
    argHint: "<command>",
    desc: "Execute a command in the stateful Windows PowerShell session",
    category: "Tools",
    icon: SLASH_ICONS.run,
    instantIfNoArgs: false,
    keywords: "powershell terminal shell cli execute",
  },
  {
    name: "research",
    argHint: "<query or url>",
    desc: "Search local docs, SearXNG, or extract clean Markdown from a URL",
    category: "Tools",
    icon: SLASH_ICONS.research,
    instantIfNoArgs: false,
    keywords: "web browser docs search scrape url",
  },
  {
    name: "kb",
    argHint: "<question>",
    desc: "Run 384-dim cosine similarity search across your vector knowledge base",
    category: "Memory",
    icon: SLASH_ICONS.kb,
    instantIfNoArgs: false,
    keywords: "rag vectors chromadb embeddings documents",
  },
  {
    name: "agent",
    argHint: "<goal>",
    desc: "Spawn an isolated autonomous sub-agent card sharing GPU weights",
    category: "Agents",
    icon: SLASH_ICONS.agent,
    instantIfNoArgs: false,
    keywords: "subagent worker board spawn autonomous",
  },
  {
    name: "compact",
    argHint: "",
    desc: "Compress older conversation turns and pin state to AGENT_STATE.md",
    category: "Memory",
    icon: SLASH_ICONS.compact,
    instantIfNoArgs: true,
    keywords: "summarize memory context tokens compress",
  },
  {
    name: "steer",
    argHint: "[0.0 - 2.0]",
    desc: "Tune 10-layer SVD refusal-subspace steering scale (default 1.25, 0 = off)",
    category: "Reasoning",
    icon: SLASH_ICONS.model,
    instantIfNoArgs: false,
    keywords: "refusal steering subspace abliteration scale",
  },
  {
    name: "model",
    argHint: "[grpo | sft | gguf | base]",
    desc: "Switch active local checkpoint or open Context & tuning drawer",
    category: "Workspace",
    icon: SLASH_ICONS.model,
    instantIfNoArgs: false,
    keywords: "checkpoint qwen dora gguf context tuning",
  },
  {
    name: "rollback",
    argHint: "[checkpoint_id]",
    desc: "Git time-travel workspace back to the last verified green commit",
    category: "Workspace",
    icon: SLASH_ICONS.rollback,
    instantIfNoArgs: true,
    keywords: "git undo revert reset checkpoint",
  },
  {
    name: "new",
    argHint: "[title]",
    desc: "Start a fresh persistent thread while keeping past threads in the sidebar",
    category: "Workspace",
    icon: SLASH_ICONS.fast,
    instantIfNoArgs: true,
    keywords: "thread session create conversation",
  },
  {
    name: "export",
    argHint: "",
    desc: "Download the active conversation thread as a clean Markdown (.md) file",
    category: "Workspace",
    icon: SLASH_ICONS.kb,
    instantIfNoArgs: true,
    keywords: "download save markdown transcript share",
  },
  {
    name: "workspace",
    argHint: "[folder_path]",
    desc: "Show or switch Feral's active local repository directory",
    category: "Workspace",
    icon: SLASH_ICONS.map,
    instantIfNoArgs: false,
    keywords: "folder directory repo cwd switch path",
  },
  {
    name: "clear",
    argHint: "",
    desc: "Start a fresh thread and reset the Loop Watchdog",
    category: "Workspace",
    icon: SLASH_ICONS.clear,
    instantIfNoArgs: true,
    keywords: "reset new chat clean wipe",
  },
];

function setThinkingMode(mode) {
  state.thinkingMode = mode;
  const slot = document.getElementById("active-mode-pill-slot");
  if (!slot) return;
  if (!mode) {
    slot.innerHTML = "";
    return;
  }
  const label = mode === "deep" ? "Deep Think · 1024 tok" : "Fast Mode · 256 tok";
  slot.innerHTML = `
    <span class="active-mode-pill">
      <span>/${mode === "deep" ? "think" : "fast"} &middot; ${label}</span>
      <button type="button" title="Clear mode" onclick="clearThinkingMode()">&times;</button>
    </span>
  `;
}

window.clearThinkingMode = function () {
  setThinkingMode(null);
};

function appendChatStatusCard(title, markdownBody) {
  const streamEl = document.getElementById("chat-stream");
  const emptyHero = document.getElementById("chat-empty-hero");
  if (emptyHero) emptyHero.remove();
  streamEl.insertAdjacentHTML(
    "beforeend",
    `
      <div class="msg-card assistant">
        <div class="assistant-meta">
          <strong style="color:var(--accent);font-weight:600;">${escapeHtml(title)}</strong>
        </div>
        <div class="md-content">${renderMarkdownWithCodeBlocks(markdownBody)}</div>
      </div>
    `
  );
  streamEl.scrollTop = streamEl.scrollHeight;
}

function updateSlashMenuFromInput() {
  const input = document.getElementById("chat-input");
  const val = input.value;
  // Open menu when input starts with `/` and user is still typing the command token (no space yet)
  const match = val.match(/^\/([a-zA-Z0-9_-]*)$/);
  if (!match) {
    closeSlashMenu();
    return;
  }
  const q = match[1].toLowerCase();
  const prefixMatches = SLASH_COMMANDS.filter((c) => c.name.startsWith(q));
  const keywordMatches = SLASH_COMMANDS.filter(
    (c) => !c.name.startsWith(q) && (c.desc.toLowerCase().includes(q) || c.keywords.includes(q))
  );
  const filtered = [...prefixMatches, ...keywordMatches];
  if (filtered.length === 0) {
    closeSlashMenu();
    return;
  }
  state.slashFiltered = filtered;
  state.slashIndex = Math.min(state.slashIndex, filtered.length - 1);
  state.slashOpen = true;
  renderSlashMenu();
}

function renderSlashMenu() {
  const menuEl = document.getElementById("slash-menu");
  const listEl = document.getElementById("slash-list");
  if (!menuEl || !listEl) return;
  if (!state.slashOpen || state.slashFiltered.length === 0) {
    menuEl.classList.add("hidden");
    return;
  }
  menuEl.classList.remove("hidden");
  listEl.innerHTML = state.slashFiltered
    .map(
      (cmd, idx) => `
      <div class="slash-item ${idx === state.slashIndex ? "active" : ""}"
           role="option"
           aria-selected="${idx === state.slashIndex}"
           data-slash-idx="${idx}"
           onmouseenter="onSlashHover(${idx})"
           onmousedown="onSlashPick(event, ${idx})">
        <div class="slash-item-left">
          <div class="slash-icon">${cmd.icon}</div>
          <div style="min-width:0;">
            <div class="slash-cmd-line">
              <span class="slash-cmd-name">/${escapeHtml(cmd.name)}</span>
              ${cmd.argHint ? `<span class="slash-cmd-arg">${escapeHtml(cmd.argHint)}</span>` : ""}
            </div>
            <div class="slash-cmd-desc">${escapeHtml(cmd.desc)}</div>
          </div>
        </div>
        <span class="slash-cat-pill">${escapeHtml(cmd.category)}</span>
      </div>
    `
    )
    .join("");

  const activeRow = listEl.querySelector(".slash-item.active");
  if (activeRow) {
    activeRow.scrollIntoView({ block: "nearest" });
  }
}

window.onSlashHover = function (idx) {
  state.slashIndex = idx;
  const listEl = document.getElementById("slash-list");
  if (!listEl) return;
  listEl.querySelectorAll(".slash-item").forEach((el, i) => {
    el.classList.toggle("active", i === idx);
  });
};

window.onSlashPick = function (ev, idx) {
  ev.preventDefault();
  applySlashSelection(idx, true);
};

function closeSlashMenu() {
  state.slashOpen = false;
  const menuEl = document.getElementById("slash-menu");
  if (menuEl) menuEl.classList.add("hidden");
}

function applySlashSelection(idx, allowInstantRun) {
  const cmd = state.slashFiltered[idx];
  if (!cmd) return;
  const input = document.getElementById("chat-input");
  closeSlashMenu();

  if (allowInstantRun && cmd.instantIfNoArgs) {
    input.value = "";
    executeSlashCommand(`/${cmd.name}`);
    return;
  }
  input.value = `/${cmd.name} `;
  input.focus();
}

async function executeSlashCommand(rawText) {
  const m = rawText.match(/^\/([a-zA-Z0-9_-]+)(?:\s+([\s\S]*))?$/);
  if (!m) return false;
  const cmdName = m[1].toLowerCase();
  const argText = (m[2] || "").trim();

  // Instant pure UI navigation when invoked with no argument
  if (cmdName === "kb" && !argText) {
    document.querySelector('.nav-tab[data-target="view-kb"]')?.click();
    return true;
  }
  if (cmdName === "agent" && !argText) {
    document.querySelector('.nav-tab[data-target="view-agents"]')?.click();
    return true;
  }
  if ((cmdName === "model" || cmdName === "context" || cmdName === "steer") && !argText) {
    document.getElementById("context-sidebar").classList.remove("collapsed");
    return true;
  }

  const statusLabels = {
    research: "Searching the web & capturing browser view…",
    agent: "Deploying autonomous sub-agent…",
    fix: "Running autonomous inspect, patch & unittest loop…",
    run: "Executing in persistent PowerShell…",
    map: "Mapping Python AST symbols…",
    kb: "Querying 384-dim vector knowledge base…",
    think: "Enabling Deep Think…",
    fast: "Switching to Fast Mode…",
    compact: "Compacting context window…",
    rollback: "Restoring Git checkpoint…",
  };

  const streamEl = document.getElementById("chat-stream");
  const emptyHero = document.getElementById("chat-empty-hero");
  if (emptyHero && cmdName !== "clear") emptyHero.remove();

  let pendingEl = null;
  if (cmdName !== "clear") {
    streamEl.insertAdjacentHTML(
      "beforeend",
      renderChatMessageCard({ id: "NOW", role: "user", content: rawText })
    );
    pendingEl = document.createElement("div");
    pendingEl.className = "msg-card assistant";
    pendingEl.innerHTML = `
      <div class="assistant-meta">
        <strong style="color:var(--accent);font-weight:600;">Feral</strong>
        <span>&middot; ${escapeHtml(statusLabels[cmdName] || `Running /${cmdName}…`)}</span>
      </div>
    `;
    streamEl.appendChild(pendingEl);
    streamEl.scrollTop = streamEl.scrollHeight;
  }

  setGeneratingUI(true);
  try {
    const collection_id = document.getElementById("kb-target-collection")?.value || "feral-core-specs";
    const res = await fetch("/api/slash/execute", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ command: rawText, collection_id }),
    });
    const data = await res.json();
    state.streamingCardEl = null;
    if (pendingEl) pendingEl.remove();

    if (data.export_markdown) {
      downloadMarkdownBlob(data.export_markdown, `feral-${data.session_id || "thread"}.md`);
      showToast("Exported conversation as Markdown");
    }
    if ("thinking_mode" in data) {
      setThinkingMode(data.thinking_mode);
    }
    if (data.navigate_tab) {
      document.querySelector(`.nav-tab[data-target="${data.navigate_tab}"]`)?.click();
    }
    if (data.open_context_panel) {
      document.getElementById("context-sidebar").classList.remove("collapsed");
    }
    if (data.steps && data.steps.length > 0) {
      const lastStep = data.steps[data.steps.length - 1];
      document.getElementById("last-speed-badge").textContent = `${lastStep.tokens_per_sec} tok/s`;
    } else if (data.entry && data.entry.tokens_per_sec > 0) {
      document.getElementById("last-speed-badge").textContent = `${data.entry.tokens_per_sec} tok/s`;
    }
    if (data.snapshot) {
      applySnapshot(data.snapshot);
    }
  } finally {
    setGeneratingUI(false);
  }
  return true;
}

/* ==========================================================================
   @FILE WORKSPACE MENTION AUTOCOMPLETE, FILE ATTACHMENTS & CTRL+K PALETTE
   ========================================================================== */
function closeMentionMenu() {
  state.mentionOpen = false;
  const el = document.getElementById("mention-menu");
  if (el) el.classList.add("hidden");
}

async function fetchWorkspaceFiles(query = "") {
  try {
    const res = await fetch(`/api/workspace/files?q=${encodeURIComponent(query)}&limit=25`);
    if (!res.ok) return [];
    const data = await res.json();
    const files = data.files || [];
    if (!query) state.workspaceFilesCache = files;
    return files;
  } catch {
    return [];
  }
}

function updateMentionMenuFromInput() {
  const input = document.getElementById("chat-input");
  if (!input) return;
  const cursor = input.selectionStart ?? input.value.length;
  const before = input.value.slice(0, cursor);
  const m = before.match(/(?:^|\s)@([A-Za-z0-9_./\\-]*)$/);
  if (!m) {
    closeMentionMenu();
    return;
  }
  const q = m[1];
  state.mentionTokenStart = cursor - q.length - 1; // index of `@`
  if (state.mentionTimer) clearTimeout(state.mentionTimer);
  state.mentionTimer = setTimeout(async () => {
    const files = await fetchWorkspaceFiles(q);
    if (files.length === 0) {
      closeMentionMenu();
      return;
    }
    state.mentionItems = files;
    state.mentionIndex = Math.min(state.mentionIndex, files.length - 1);
    state.mentionOpen = true;
    renderMentionMenu();
  }, 45);
}

function renderMentionMenu() {
  const menuEl = document.getElementById("mention-menu");
  const listEl = document.getElementById("mention-list");
  if (!menuEl || !listEl) return;
  if (!state.mentionOpen || state.mentionItems.length === 0) {
    menuEl.classList.add("hidden");
    return;
  }
  menuEl.classList.remove("hidden");
  listEl.innerHTML = state.mentionItems
    .map((f, idx) => {
      const kb = (f.size_bytes / 1024).toFixed(1);
      return `
        <div class="slash-item ${idx === state.mentionIndex ? "active" : ""}"
             role="option"
             onmouseenter="onMentionHover(${idx})"
             onmousedown="onMentionPick(event, ${idx})">
          <div class="slash-item-left">
            <div class="slash-icon" style="font-family:var(--font-mono);font-size:12px;">@</div>
            <div style="min-width:0;">
              <div class="slash-cmd-line">
                <span class="slash-cmd-name">@${escapeHtml(f.path)}</span>
              </div>
              <div class="slash-cmd-desc">Inject numbered file context into prompt</div>
            </div>
          </div>
          <span class="slash-cat-pill">${kb} KB</span>
        </div>
      `;
    })
    .join("");
  listEl.querySelector(".slash-item.active")?.scrollIntoView({ block: "nearest" });
}

window.onMentionHover = function (idx) {
  state.mentionIndex = idx;
  document.querySelectorAll("#mention-list .slash-item").forEach((el, i) => {
    el.classList.toggle("active", i === idx);
  });
};

window.onMentionPick = function (ev, idx) {
  ev.preventDefault();
  applyMentionSelection(idx);
};

function applyMentionSelection(idx) {
  const item = state.mentionItems[idx];
  const input = document.getElementById("chat-input");
  if (!item || !input) return;
  const cursor = input.selectionStart ?? input.value.length;
  const start = state.mentionTokenStart >= 0 ? state.mentionTokenStart : cursor;
  const inserted = `@${item.path} `;
  input.value = input.value.slice(0, start) + inserted + input.value.slice(cursor);
  const nextPos = start + inserted.length;
  closeMentionMenu();
  input.focus();
  input.setSelectionRange(nextPos, nextPos);
  autoResizeComposer();
}

function renderAttachmentChips() {
  const box = document.getElementById("composer-attachments");
  if (!box) return;
  if (state.pendingAttachments.length === 0) {
    box.classList.add("hidden");
    box.innerHTML = "";
    return;
  }
  box.classList.remove("hidden");
  box.innerHTML = state.pendingAttachments
    .map(
      (a, idx) => `
      <span class="attachment-chip">
        <span>${escapeHtml(a.filename)}</span>
        <button type="button" title="Remove attachment" onclick="removeAttachmentChip(${idx})">&times;</button>
      </span>
    `
    )
    .join("");
}

window.removeAttachmentChip = function (idx) {
  state.pendingAttachments.splice(idx, 1);
  renderAttachmentChips();
};

async function addFilesToComposer(fileList) {
  for (const file of Array.from(fileList || [])) {
    if (file.size > 512 * 1024) {
      showToast(`Skipped ${file.name} (> 512 KB)`);
      continue;
    }
    const text = await file.text();
    state.pendingAttachments.push({ filename: file.name, content: text });
  }
  renderAttachmentChips();
}

function autoResizeComposer() {
  const el = document.getElementById("chat-input");
  if (!el) return;
  el.style.height = "auto";
  el.style.height = `${Math.min(180, Math.max(44, el.scrollHeight))}px`;
}

function toggleVoiceDictation() {
  const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
  const btn = document.getElementById("btn-voice-input");
  if (!SR) {
    showToast("Browser Speech-to-Text not available here");
    return;
  }
  if (state.isRecordingVoice && state.speechRec) {
    state.speechRec.stop();
    return;
  }
  const rec = new SR();
  rec.lang = "en-US";
  rec.interimResults = false;
  rec.maxAlternatives = 1;
  state.speechRec = rec;
  state.isRecordingVoice = true;
  if (btn) btn.classList.add("recording");
  showToast("Listening… speak your prompt");

  rec.onresult = (ev) => {
    const transcript = ev.results?.[0]?.[0]?.transcript || "";
    if (transcript) {
      const input = document.getElementById("chat-input");
      input.value = (input.value ? input.value.trimEnd() + " " : "") + transcript;
      autoResizeComposer();
      input.focus();
    }
  };
  rec.onerror = () => {
    showToast("Voice dictation stopped");
  };
  rec.onend = () => {
    state.isRecordingVoice = false;
    if (btn) btn.classList.remove("recording");
  };
  rec.start();
}

async function openCmdk() {
  state.cmdkOpen = true;
  state.cmdkIndex = 0;
  const modal = document.getElementById("cmdk-modal");
  const input = document.getElementById("cmdk-input");
  if (!modal || !input) return;
  modal.classList.remove("hidden");
  input.value = "";
  if (state.workspaceFilesCache.length === 0) {
    fetchWorkspaceFiles("").then(() => {
      if (state.cmdkOpen) updateCmdkItems(input.value);
    });
  }
  updateCmdkItems("");
  input.focus();
}

function closeCmdk() {
  state.cmdkOpen = false;
  document.getElementById("cmdk-modal")?.classList.add("hidden");
}

function updateCmdkItems(query) {
  const q = (query || "").trim().toLowerCase();
  const pool = [];

  // 1. Studio actions & views
  const navActions = [
    { label: "New conversation thread", sub: "Save current chat and open a fresh thread", tag: "Thread", run: () => window.createNewSessionThread() },
    { label: "Export conversation as Markdown (.md)", sub: "Download full thread transcript", tag: "Export", run: () => window.exportActiveSessionMarkdown() },
    { label: "Switch workspace folder…", sub: state.snapshot?.workspace_root || "Change active local directory", tag: "Workspace", run: () => promptSwitchWorkspace() },
    { label: "Open Chat workspace", sub: "Main autonomous coding & research hub", tag: "View", run: () => document.querySelector('.nav-tab[data-target="view-chat"]')?.click() },
    { label: "Open Autonomous Agents board", sub: "Sub-agent cards & SQLite Task DAG", tag: "View", run: () => document.querySelector('.nav-tab[data-target="view-agents"]')?.click() },
    { label: "Open Knowledge Base", sub: "384-dim cosine vector collections", tag: "View", run: () => document.querySelector('.nav-tab[data-target="view-kb"]')?.click() },
    { label: "Open Developer Workbenches", sub: "Diff ledger, Git checkpoints, PowerShell & Vision", tag: "View", run: () => document.querySelector('.nav-tab[data-target="view-workbenches"]')?.click() },
    { label: "Toggle Context & tuning drawer", sub: "Model, system prompt, temperature & SVD steering", tag: "Tuning", run: () => document.getElementById("context-sidebar")?.classList.toggle("collapsed") },
  ];
  pool.push(...navActions);

  // 2. Saved threads
  for (const s of state.sessions || []) {
    pool.push({
      label: s.title,
      sub: `${s.message_count || 0} messages · ${s.session_id}`,
      tag: s.pinned ? "Pinned" : "Thread",
      run: () => window.activateSessionThread(s.session_id),
    });
  }

  // 3. Slash commands
  for (const c of SLASH_COMMANDS) {
    pool.push({
      label: `/${c.name} ${c.argHint}`.trim(),
      sub: c.desc,
      tag: c.category,
      run: () => {
        document.querySelector('.nav-tab[data-target="view-chat"]')?.click();
        const inp = document.getElementById("chat-input");
        if (c.instantIfNoArgs) {
          executeSlashCommand(`/${c.name}`);
        } else if (inp) {
          inp.value = `/${c.name} `;
          inp.focus();
        }
      },
    });
  }

  // 4. Workspace files
  for (const f of state.workspaceFilesCache || []) {
    pool.push({
      label: `@${f.path}`,
      sub: "Insert workspace file mention into chat composer",
      tag: "File",
      run: () => {
        document.querySelector('.nav-tab[data-target="view-chat"]')?.click();
        const inp = document.getElementById("chat-input");
        if (inp) {
          inp.value = (inp.value ? inp.value.trimEnd() + " " : "") + `@${f.path} `;
          autoResizeComposer();
          inp.focus();
        }
      },
    });
  }

  state.cmdkItems = q
    ? pool.filter((it) => it.label.toLowerCase().includes(q) || it.sub.toLowerCase().includes(q) || it.tag.toLowerCase().includes(q)).slice(0, 24)
    : pool.slice(0, 18);
  state.cmdkIndex = 0;
  renderCmdkResults();
}

function renderCmdkResults() {
  const box = document.getElementById("cmdk-results");
  if (!box) return;
  if (state.cmdkItems.length === 0) {
    box.innerHTML = `<div style="padding:14px;text-align:center;color:var(--text-muted);font-size:13px;">No matching commands, threads, or files.</div>`;
    return;
  }
  box.innerHTML = state.cmdkItems
    .map(
      (it, idx) => `
      <div class="slash-item ${idx === state.cmdkIndex ? "active" : ""}"
           onmouseenter="onCmdkHover(${idx})"
           onmousedown="onCmdkPick(event, ${idx})">
        <div class="slash-item-left">
          <div style="min-width:0;">
            <div class="slash-cmd-line"><span class="slash-cmd-name" style="font-family:var(--font-sans);">${escapeHtml(it.label)}</span></div>
            <div class="slash-cmd-desc">${escapeHtml(it.sub)}</div>
          </div>
        </div>
        <span class="slash-cat-pill">${escapeHtml(it.tag)}</span>
      </div>
    `
    )
    .join("");
  box.querySelector(".slash-item.active")?.scrollIntoView({ block: "nearest" });
}

window.onCmdkHover = function (idx) {
  state.cmdkIndex = idx;
  document.querySelectorAll("#cmdk-results .slash-item").forEach((el, i) => {
    el.classList.toggle("active", i === idx);
  });
};

window.onCmdkPick = function (ev, idx) {
  ev.preventDefault();
  const chosen = state.cmdkItems[idx];
  closeCmdk();
  if (chosen && chosen.run) chosen.run();
};

async function promptSwitchWorkspace() {
  const curr = state.snapshot?.workspace_root || "";
  const nextPath = window.prompt("Switch active local workspace folder:", curr);
  if (!nextPath || !nextPath.trim() || nextPath.trim() === curr) return;
  const res = await fetch("/api/workspace/switch", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ path: nextPath.trim() }),
  });
  const data = await res.json();
  if (!res.ok) {
    showToast(data.detail || "Could not switch workspace");
    return;
  }
  state.workspaceFilesCache = data.files || [];
  if (data.snapshot) applySnapshot(data.snapshot);
  showToast(`Workspace: ${data.workspace_root}`);
}

async function dispatchLLMChat(message, opts = {}) {
  const maxSteps = opts.maxSteps || 5;
  const thinkingMode = opts.thinkingMode ?? state.thinkingMode;
  const displayUserText = opts.displayUserText || message;
  const attachmentsToSend = state.pendingAttachments.slice();
  state.pendingAttachments = [];
  renderAttachmentChips();

  const streamEl = document.getElementById("chat-stream");
  const emptyHero = document.getElementById("chat-empty-hero");
  if (emptyHero) emptyHero.remove();

  streamEl.insertAdjacentHTML(
    "beforeend",
    renderChatMessageCard({
      id: "NOW",
      role: "user",
      content: displayUserText,
      attachments: attachmentsToSend.map((a) => a.filename),
    })
  );
  streamEl.scrollTop = streamEl.scrollHeight;

  setGeneratingUI(true);
  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        message,
        max_steps: maxSteps,
        thinking_mode: thinkingMode,
        attachments: attachmentsToSend,
      }),
    });
    const data = await res.json();
    state.streamingCardEl = null;
    if (!res.ok) {
      appendChatStatusCard("Engine notice", data.detail || "Unable to complete generation.");
      return;
    }
    if (data.steps && data.steps.length > 0) {
      const lastStep = data.steps[data.steps.length - 1];
      document.getElementById("last-speed-badge").textContent = `${lastStep.tokens_per_sec} tok/s`;
    }
    if (data.snapshot) {
      applySnapshot(data.snapshot);
    }
  } finally {
    setGeneratingUI(false);
  }
}

window.sendChatMessage = async function (promptText) {
  const text = (promptText ?? document.getElementById("chat-input").value).trim();
  if (!text && state.pendingAttachments.length === 0) return;

  closeSlashMenu();
  closeMentionMenu();

  // Switch to Chat tab if invoked from left-rail quick tasks
  const chatTabBtn = document.querySelector('.nav-tab[data-target="view-chat"]');
  if (chatTabBtn && !chatTabBtn.classList.contains("active")) {
    chatTabBtn.click();
  }

  const chatInput = document.getElementById("chat-input");
  chatInput.value = "";
  chatInput.style.height = "";

  const effectiveText = text || "Review the attached file(s) and summarize key findings.";
  if (effectiveText.startsWith("/")) {
    const handled = await executeSlashCommand(effectiveText);
    if (handled) return;
  }

  await dispatchLLMChat(effectiveText);
};

document.addEventListener("DOMContentLoaded", () => {
  document.querySelectorAll(".nav-tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".nav-tab").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".module-view").forEach((v) => v.classList.remove("active"));
      btn.classList.add("active");
      const target = document.getElementById(btn.dataset.target);
      if (target) target.classList.add("active");
    });
  });

  document.getElementById("btn-toggle-context").addEventListener("click", () => {
    document.getElementById("context-sidebar").classList.toggle("collapsed");
  });
  const closeCtx = document.getElementById("btn-close-context");
  if (closeCtx) {
    closeCtx.addEventListener("click", () => {
      document.getElementById("context-sidebar").classList.add("collapsed");
    });
  }

  const toggleNewAgent = document.getElementById("btn-toggle-new-agent");
  if (toggleNewAgent) {
    toggleNewAgent.addEventListener("click", () => {
      const drawer = document.getElementById("new-agent-drawer");
      drawer.style.display = drawer.style.display === "none" ? "flex" : "none";
    });
  }

  document.getElementById("ctx-temp-slider").addEventListener("input", (e) => {
    document.getElementById("ctx-temp-val").textContent = parseFloat(e.target.value).toFixed(2);
  });
  document.getElementById("ctx-tokens-slider").addEventListener("input", (e) => {
    document.getElementById("ctx-tokens-val").textContent = e.target.value;
  });
  const steerSliderEl = document.getElementById("ctx-steer-slider");
  if (steerSliderEl) {
    steerSliderEl.addEventListener("input", (e) => {
      document.getElementById("ctx-steer-val").textContent = parseFloat(e.target.value).toFixed(2);
    });
  }
  document.getElementById("btn-save-context").addEventListener("click", async () => {
    await fetch("/api/context", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        model_id: document.getElementById("ctx-model-select").value,
        system_prompt: document.getElementById("ctx-system-prompt").value,
        temperature: parseFloat(document.getElementById("ctx-temp-slider").value),
        max_new_tokens: parseInt(document.getElementById("ctx-tokens-slider").value, 10),
        steering_scale: steerSliderEl ? parseFloat(steerSliderEl.value) : 1.25,
      }),
    });
    document.getElementById("context-sidebar").classList.add("collapsed");
    await refreshSnapshot();
  });

  document.querySelectorAll(".preset-btn").forEach((b) => {
    b.addEventListener("click", () => window.sendChatMessage(b.dataset.prompt));
  });
  document.getElementById("btn-send-chat").addEventListener("click", () => window.sendChatMessage());
  document.getElementById("btn-stop-chat")?.addEventListener("click", () => window.stopActiveGeneration());
  document.getElementById("btn-export-md")?.addEventListener("click", () => window.exportActiveSessionMarkdown());
  document.getElementById("btn-new-thread-rail")?.addEventListener("click", () => window.createNewSessionThread());
  document.getElementById("active-workspace-pill")?.addEventListener("click", () => promptSwitchWorkspace());
  document.getElementById("btn-open-cmdk")?.addEventListener("click", () => openCmdk());
  document.getElementById("btn-voice-input")?.addEventListener("click", () => toggleVoiceDictation());

  const attachBtn = document.getElementById("btn-attach-file");
  const chatFileInput = document.getElementById("chat-file-input");
  attachBtn?.addEventListener("click", () => chatFileInput?.click());
  chatFileInput?.addEventListener("change", async (e) => {
    if (e.target.files?.length) {
      await addFilesToComposer(e.target.files);
      chatFileInput.value = "";
    }
  });

  const composerBox = document.querySelector(".chat-composer");
  composerBox?.addEventListener("dragover", (e) => {
    e.preventDefault();
    composerBox.classList.add("dragover");
  });
  composerBox?.addEventListener("dragleave", () => composerBox.classList.remove("dragover"));
  composerBox?.addEventListener("drop", async (e) => {
    e.preventDefault();
    composerBox.classList.remove("dragover");
    if (e.dataTransfer?.files?.length) {
      await addFilesToComposer(e.dataTransfer.files);
    }
  });

  const chatInputEl = document.getElementById("chat-input");
  chatInputEl.addEventListener("paste", async (e) => {
    if (e.clipboardData?.files?.length) {
      e.preventDefault();
      await addFilesToComposer(e.clipboardData.files);
    }
  });

  chatInputEl.addEventListener("input", () => {
    autoResizeComposer();
    state.slashIndex = 0;
    state.mentionIndex = 0;
    updateSlashMenuFromInput();
    if (!state.slashOpen) {
      updateMentionMenuFromInput();
    } else {
      closeMentionMenu();
    }
  });

  chatInputEl.addEventListener("keydown", (e) => {
    if (state.mentionOpen) {
      if (e.key === "ArrowDown") {
        e.preventDefault();
        state.mentionIndex = (state.mentionIndex + 1) % state.mentionItems.length;
        renderMentionMenu();
        return;
      }
      if (e.key === "ArrowUp") {
        e.preventDefault();
        state.mentionIndex = (state.mentionIndex - 1 + state.mentionItems.length) % state.mentionItems.length;
        renderMentionMenu();
        return;
      }
      if (e.key === "Escape") {
        e.preventDefault();
        closeMentionMenu();
        return;
      }
      if (e.key === "Tab" || (e.key === "Enter" && !e.shiftKey)) {
        e.preventDefault();
        applyMentionSelection(state.mentionIndex);
        return;
      }
    }

    if (state.slashOpen) {
      if (e.key === "ArrowDown") {
        e.preventDefault();
        state.slashIndex = (state.slashIndex + 1) % state.slashFiltered.length;
        renderSlashMenu();
        return;
      }
      if (e.key === "ArrowUp") {
        e.preventDefault();
        state.slashIndex = (state.slashIndex - 1 + state.slashFiltered.length) % state.slashFiltered.length;
        renderSlashMenu();
        return;
      }
      if (e.key === "Escape") {
        e.preventDefault();
        closeSlashMenu();
        return;
      }
      if (e.key === "Tab") {
        e.preventDefault();
        applySlashSelection(state.slashIndex, false);
        return;
      }
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        const typed = chatInputEl.value.trim();
        const selected = state.slashFiltered[state.slashIndex];
        // If user already typed the exact command (e.g. `/think` or `/clear`) and hit Enter, execute immediately
        if (selected && typed.toLowerCase() === `/${selected.name}`) {
          closeSlashMenu();
          window.sendChatMessage();
        } else {
          applySlashSelection(state.slashIndex, true);
        }
        return;
      }
    }

    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      window.sendChatMessage();
    }
  });

  const slashBtn = document.getElementById("btn-slash-trigger");
  if (slashBtn) {
    slashBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      closeMentionMenu();
      if (state.slashOpen) {
        closeSlashMenu();
      } else {
        if (!chatInputEl.value.startsWith("/")) {
          chatInputEl.value = "/";
        }
        chatInputEl.focus();
        state.slashIndex = 0;
        updateSlashMenuFromInput();
      }
    });
  }

  const mentionBtn = document.getElementById("btn-mention-trigger");
  if (mentionBtn) {
    mentionBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      closeSlashMenu();
      if (state.mentionOpen) {
        closeMentionMenu();
      } else {
        const val = chatInputEl.value;
        chatInputEl.value = (val && !val.endsWith(" ") ? val + " " : val) + "@";
        chatInputEl.focus();
        state.mentionIndex = 0;
        updateMentionMenuFromInput();
      }
    });
  }

  // Global Ctrl+K Palette & Esc-to-Stop Keyboard Shortcuts
  const cmdkModal = document.getElementById("cmdk-modal");
  const cmdkInput = document.getElementById("cmdk-input");
  cmdkModal?.addEventListener("click", (e) => {
    if (e.target === cmdkModal) closeCmdk();
  });
  cmdkInput?.addEventListener("input", (e) => updateCmdkItems(e.target.value));
  cmdkInput?.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      e.preventDefault();
      closeCmdk();
    } else if (e.key === "ArrowDown" && state.cmdkItems.length) {
      e.preventDefault();
      state.cmdkIndex = (state.cmdkIndex + 1) % state.cmdkItems.length;
      renderCmdkResults();
    } else if (e.key === "ArrowUp" && state.cmdkItems.length) {
      e.preventDefault();
      state.cmdkIndex = (state.cmdkIndex - 1 + state.cmdkItems.length) % state.cmdkItems.length;
      renderCmdkResults();
    } else if (e.key === "Enter" && state.cmdkItems.length) {
      e.preventDefault();
      const chosen = state.cmdkItems[state.cmdkIndex];
      closeCmdk();
      if (chosen && chosen.run) chosen.run();
    }
  });

  document.addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
      e.preventDefault();
      if (state.cmdkOpen) closeCmdk();
      else openCmdk();
      return;
    }
    if (e.key === "Escape") {
      if (state.cmdkOpen) {
        closeCmdk();
      } else if (state.isGenerating && !state.slashOpen && !state.mentionOpen) {
        window.stopActiveGeneration();
      }
    }
  });

  document.addEventListener("click", (e) => {
    if (state.slashOpen && !e.target.closest(".chat-composer")) {
      closeSlashMenu();
    }
    if (state.mentionOpen && !e.target.closest(".chat-composer")) {
      closeMentionMenu();
    }
  });
  document.getElementById("btn-clear-chat").addEventListener("click", async () => {
    await window.createNewSessionThread();
  });

  document.getElementById("btn-create-agent").addEventListener("click", async () => {
    const name = document.getElementById("new-agent-name").value.trim() || "Autonomous Worker";
    const goal = document.getElementById("new-agent-goal").value.trim() || "Run `ast_repo_map` on `.` and summarize.";
    await fetch("/api/agents/create", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name, goal }),
    });
    document.getElementById("new-agent-name").value = "";
    document.getElementById("new-agent-goal").value = "";
    document.getElementById("new-agent-drawer").style.display = "none";
    await refreshSnapshot();
  });

  document.getElementById("btn-add-dag-node").addEventListener("click", async () => {
    const node_id = document.getElementById("dag-node-id").value.trim();
    const title = document.getElementById("dag-node-title").value.trim();
    const depsRaw = document.getElementById("dag-node-deps").value.trim();
    if (!node_id || !title) return;
    const depends_on = depsRaw ? depsRaw.split(",").map((s) => s.trim()).filter(Boolean) : [];
    await fetch("/api/dag/node", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ node_id, title, prompt: title, depends_on }),
    });
    await refreshSnapshot();
  });

  const dropzone = document.getElementById("kb-dropzone");
  const fileInput = document.getElementById("kb-file-input");
  dropzone.addEventListener("click", () => fileInput.click());
  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  });
  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
  dropzone.addEventListener("drop", async (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
    if (e.dataTransfer.files.length > 0) {
      await uploadFileToKB(e.dataTransfer.files[0]);
    }
  });
  fileInput.addEventListener("change", async (e) => {
    if (e.target.files.length > 0) {
      await uploadFileToKB(e.target.files[0]);
    }
  });

  async function uploadFileToKB(file) {
    const collection_id = document.getElementById("kb-target-collection").value || "feral-core-specs";
    const buf = await file.arrayBuffer();
    const bytes = new Uint8Array(buf);
    let binary = "";
    for (let i = 0; i < bytes.byteLength; i++) binary += String.fromCharCode(bytes[i]);
    const content_base64 = btoa(binary);

    await fetch("/api/kb/upload", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ collection_id, filename: file.name, content_base64 }),
    });
    await refreshSnapshot();
  }

  document.getElementById("btn-kb-upload-snippet").addEventListener("click", async () => {
    const collection_id = document.getElementById("kb-target-collection").value || "feral-core-specs";
    const filename = document.getElementById("kb-quick-filename").value.trim() || "note.md";
    const content_text = document.getElementById("kb-quick-content").value.trim();
    if (!content_text) return;
    await fetch("/api/kb/upload", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ collection_id, filename, content_text }),
    });
    document.getElementById("kb-quick-content").value = "";
    await refreshSnapshot();
  });

  document.getElementById("btn-kb-create-col").addEventListener("click", async () => {
    const collection_id = document.getElementById("kb-new-col-id").value.trim();
    const name = document.getElementById("kb-new-col-name").value.trim();
    const description = document.getElementById("kb-new-col-desc").value.trim();
    if (!collection_id || !name) return;
    await fetch("/api/kb/collections", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ collection_id, name, description }),
    });
    await refreshSnapshot();
  });

  document.getElementById("btn-kb-search").addEventListener("click", async () => {
    const collection_id = document.getElementById("kb-target-collection").value || "feral-core-specs";
    const query = document.getElementById("kb-query-input").value.trim();
    if (!query) return;
    const res = await fetch("/api/kb/query", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ collection_id, query, top_k: 3 }),
    });
    const data = await res.json();
    const listEl = document.getElementById("kb-results-list");
    listEl.innerHTML = (data.results || [])
      .map(
        (r) => `
        <div class="dag-node-card">
          <div style="display:flex;justify-content:space-between;font-family:var(--font-mono);font-size:11px;color:var(--status-ok);">
            <span>${escapeHtml(r.doc_name)} &middot; chunk #${r.chunk_index}</span>
            <span>Similarity ${r.similarity.toFixed(4)}</span>
          </div>
          <div style="font-size:12.5px;margin-top:4px;color:var(--text-primary);">${formatInlineCode(r.content.replace(/^#+\s*/gm, ""))}</div>
        </div>
      `
      )
      .join("");
  });

  document.getElementById("btn-save-integrations").addEventListener("click", async () => {
    await fetch("/api/integrations", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        searxng_enabled: document.getElementById("int-searxng-enabled").checked,
        searxng_endpoint: document.getElementById("int-searxng-endpoint").value.trim(),
        headless_browser_enabled: document.getElementById("int-headless-enabled").checked,
        vision_screenshots_enabled: document.getElementById("int-vision-enabled").checked,
        email_enabled: document.getElementById("int-email-enabled").checked,
        imap_host: document.getElementById("int-imap-host").value.trim(),
        imap_port: parseInt(document.getElementById("int-imap-port").value, 10),
        smtp_host: document.getElementById("int-smtp-host").value.trim(),
        smtp_port: parseInt(document.getElementById("int-smtp-port").value, 10),
        email_account: document.getElementById("int-email-account").value.trim(),
        calendar_sync_enabled: document.getElementById("int-calendar-enabled").checked,
        caldav_endpoint: document.getElementById("int-caldav-endpoint").value.trim(),
        loop_watchdog_enabled: document.getElementById("int-watchdog-enabled").checked,
        git_time_travel_enabled: document.getElementById("int-timetravel-enabled").checked,
      }),
    });
    await refreshSnapshot();
  });

  document.getElementById("btn-run-term").addEventListener("click", async () => {
    const command = document.getElementById("term-cmd-input").value.trim();
    if (!command) return;
    await fetch("/api/workbenches/terminal", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ command }),
    });
    await refreshSnapshot();
  });

  document.getElementById("btn-capture-vision").addEventListener("click", async () => {
    await fetch("/api/workbenches/vision", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query: "Feral Studio UI", url: location.origin }),
    });
    await refreshSnapshot();
  });

  // Render synchronous boot state so immediate viewports & screenshots have populated data
  applySnapshot({
    workspace_root: "E:/Qwen3.5 9b/outputs/command_center_workspace",
    chat_hub: {
      active_session_id: "sess-default",
      sessions: [
        { session_id: "sess-default", title: "New thread", pinned: false, message_count: 0 },
      ],
      messages: [],
      context_panel: {
        model_id: "Qwen3.5-9B-Feral-GRPO-DoRA",
        temperature: 0.0,
        max_new_tokens: 512,
      },
      available_models: [
        { id: "Qwen3.5-9B-Feral-GRPO-DoRA", backend: "transformers-4bit-dora" },
        { id: "Qwen3.5-9B-Feral-SFT-DoRA", backend: "transformers-4bit-dora" },
        { id: "feral-qwen3.5-9b-grpo-q4_k_m.gguf", backend: "gguf-q4_k_m" },
        { id: "Qwen3.5-9B-Base-ZeroShot", backend: "transformers-4bit" },
      ],
      compaction: {
        active_tokens: 184,
        max_context_tokens: 4096,
        trigger_ratio: 0.75,
        compaction_count: 0,
        agent_state_markdown:
          "# AGENT_STATE.md\n- Active Goal: Diagnose & patch checkout discount microservice\n- Modified Files: `src/discounts.py`",
      },
    },
    agents_board: {
      cards: [
        {
          agent_id: "agent-01",
          name: "Repo Architect",
          goal: "Map Python AST symbols across src/ and tests/ and isolate bug hotspots.",
          status: "Completed",
          grid_col: 0,
          grid_row: 0,
          steps_completed: 2,
          max_steps: 4,
          child_context_tokens: 412,
          parent_summary_tokens: 38,
          console_log: [
            "Initialized Repo Architect",
            "Running ast_repo_map on workspace root…",
            "Mapped src/discounts.py::apply_coupon and src/checkout.py::checkout_total",
          ],
        },
        {
          agent_id: "agent-02",
          name: "Patch Surgeon",
          goal: "Inspect failing unit tests, apply surgical diff patches, and verify exit_code=0.",
          status: "Running",
          grid_col: 1,
          grid_row: 0,
          steps_completed: 3,
          max_steps: 4,
          child_context_tokens: 451,
          parent_summary_tokens: 42,
          console_log: [
            "Inspecting src/discounts.py lines 1–5",
            "Applied surgical patch to apply_coupon()",
            "Syntax verified (exit_code=0)",
          ],
        },
        {
          agent_id: "agent-03",
          name: "Research Scout",
          goal: "Index technical specs into local vector clusters and capture browser frames.",
          status: "Idle",
          grid_col: 2,
          grid_row: 0,
          steps_completed: 0,
          max_steps: 4,
          child_context_tokens: 0,
          parent_summary_tokens: 0,
          console_log: [
            "Connected to 384-dim cosine vector store",
            "Standing by for document ingestion or web_research",
          ],
        },
      ],
      dag: {
        goal: "Diagnose, patch, and verify checkout microservice",
        progress_pct: 100.0,
        completed_nodes: 3,
        total_nodes: 3,
        nodes: [
          { node_id: "step-1-map", title: "AST repository mapping", assigned_agent: "Repo Architect", status: "COMPLETED", dependencies: [] },
          { node_id: "step-2-patch", title: "Patch src/discounts.py", assigned_agent: "Patch Surgeon", status: "COMPLETED", dependencies: ["step-1-map"] },
          { node_id: "step-3-verify", title: "Verify unit tests & commit", assigned_agent: "Patch Surgeon", status: "COMPLETED", dependencies: ["step-2-patch"] },
        ],
      },
    },
    knowledge_base: {
      collections: [
        {
          collection_id: "feral-core-specs",
          name: "Feral Architecture & Cookbook",
          description: "Specifications for Qwen3.5-9B DoRA, GRPO verifiable rewards, and Phase 6 self-healing.",
          document_count: 2,
          chunk_count: 4,
          embedding_dim: 384,
          embedding_progress_pct: 100.0,
          status: "Ready",
          documents: ["feral_system_architecture.md", "odysseus_ui_spec.pdf"],
        },
      ],
    },
    integrations_panel: {
      config: {
        searxng_enabled: false,
        searxng_endpoint: "http://localhost:8080/search",
        headless_browser_enabled: true,
        vision_screenshots_enabled: true,
        email_enabled: false,
        imap_host: "127.0.0.1",
        imap_port: 1143,
        smtp_host: "127.0.0.1",
        smtp_port: 1025,
        email_account: "feral-agent@localhost.local",
        calendar_sync_enabled: false,
        caldav_endpoint: "http://localhost:5232/feral/calendar.ics",
        loop_watchdog_enabled: true,
        git_time_travel_enabled: true,
      },
      hardware_cookbook: {
        device_name: "NVIDIA GeForce RTX 5070 Ti",
        architecture: "NVIDIA Blackwell",
        compute_capability: "sm_120",
        total_vram_mib: 16275.8,
        vram_allocated_mib: 7642.9,
        vram_reserved_mib: 7810.0,
        vram_free_mib: 8465.8,
        vram_utilization_pct: 47.0,
        gpu_core_utilization_pct: 18.0,
        gpu_temp_celsius: 46.0,
        gpu_power_watts: 62.4,
        cookbook_recommendations: {
          active_precision_recipe: "4-bit NF4 + DoubleQuant + BF16 + Fast DoRA Norm Fusion (7.29x speedup)",
          max_safe_context_tokens: 8192,
          compactor_trigger_tokens: 3072,
          gguf_artifact: {
            filename: "feral-qwen3.5-9b-grpo-q4_k_m.gguf",
            size_mib: 3964.0,
            ready: true,
          },
        },
      },
    },
    workbenches: {
      diff_ledger: [
        {
          patch_id: 1,
          path: "src/discounts.py",
          unified_diff:
            "--- a/src/discounts.py\n+++ b/src/discounts.py\n@@ -1,3 +1,3 @@\n def apply_coupon(price: float, percent_off: float) -> float:\n-    return round(price * (percent_off / 100.0), 2)\n+    return round(price * (1.0 - percent_off / 100.0), 2)",
        },
      ],
      git_time_travel: {
        head_short_sha: "green02",
        consecutive_strikes: 0,
        max_strikes: 3,
        checkpoints: [
          { checkpoint_id: 1, short_sha: "init001", label: "Initial workspace baseline", verified_green: true },
          { checkpoint_id: 2, short_sha: "green02", label: "Verified green after unit tests", verified_green: true },
        ],
      },
      terminal_history: [
        {
          cwd: "workspace",
          command: "python -m unittest discover -s tests",
          output: "..\n----------------------------------------------------------------------\nRan 2 tests in 0.002s\n\nOK",
          exit_code: 0,
        },
      ],
      vision_frames: [],
      loop_watchdog: { current_temperature: 0.0 },
    },
  });

  const params = new URLSearchParams(location.search);
  const tabParam = params.get("tab");
  if (tabParam) {
    const targetId = tabParam.startsWith("view-") ? tabParam : `view-${tabParam}`;
    const tabBtn = document.querySelector(`.nav-tab[data-target="${targetId}"]`);
    if (tabBtn) tabBtn.click();
  }
  if (params.get("panel") === "context") {
    document.getElementById("context-sidebar").classList.remove("collapsed");
  }
  if (params.get("slash") === "open") {
    const chatInput = document.getElementById("chat-input");
    chatInput.value = "/";
    updateSlashMenuFromInput();
  }
  if (params.get("cmdk") === "open") {
    openCmdk();
  }

  refreshSnapshot();
  connectWebSocket();
});
