const USER_ID = "web_user";
let sessionId = localStorage.getItem("travel_agent_session_id") || "web_session";
let currentState = {};
let rateLimitConfig = { max_requests: 10, window_seconds: 60 };

function escapeHtml(text) {
  return String(text)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function formatSimpleMarkdown(text) {
  const safe = escapeHtml(text);
  const withBold = safe.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
  // Highlight currency amounts, flight/airport codes, and percentages with mono receipt styling.
  const withReceiptMono = withBold.replace(
    /(?:[$¥€£₹₩₽₺฿₫₱₪₦₴৳]\s?\d[\d,]*(?:\.\d+)?|\b\d[\d,]*(?:\.\d+)?\s?[A-Z]{3}\b|\b[A-Z]{2}\d{2,4}\b|\b\d{1,3}%\b)/g,
    (match) => `<code class="receipt-mono">${match}</code>`
  );
  return withReceiptMono
    .split("\n")
    .map((line) => (line.trim() ? `<p>${line}</p>` : ""))
    .join("");
}

function switchView(viewId) {
  document.querySelectorAll(".site-tab").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.view === viewId);
  });
  document.querySelectorAll(".view-panel").forEach((panel) => {
    panel.classList.toggle("active", panel.id === viewId);
  });
}

function updateRateBadge(state) {
  const badge = document.getElementById("rateBadge");
  const rl = state.rate_limit;
  const maxReq = rateLimitConfig.max_requests || 10;
  if (!rl || typeof rl.count !== "number") {
    badge.textContent = `⏱ 0 / ${maxReq} Used (60s)`;
    return;
  }
  const expired = rl.window_end && Date.now() / 1000 >= rl.window_end;
  const used = expired ? 0 : rl.count;
  badge.textContent = `⏱ ${used} / ${maxReq} Used (60s)`;
}

function renderState(state) {
  currentState = state || {};
  updateRateBadge(currentState);

  const pills = document.getElementById("statePills");
  const displayEntries = Object.entries(currentState).filter(
    ([k]) => !["flight_plan", "hotel_plan", "final_itinerary", "rate_limit"].includes(k)
  );
  if (displayEntries.length === 0) {
    pills.innerHTML = '<span class="muted-note">No trip fields saved yet.</span>';
  } else {
    pills.innerHTML = displayEntries
      .map(([k, v]) => `<span class="state-pill">${escapeHtml(k)}: ${escapeHtml(v)}</span>`)
      .join("");
  }
}

function appendMessage(role, author, text) {
  const log = document.getElementById("chatLog");
  const div = document.createElement("div");
  const blocked =
    text.includes("Request blocked:") ||
    text.includes("Response blocked:") ||
    text.includes("Rate limit exceeded:");

  div.className = `msg ${role === "user" ? "msg-user" : "msg-agent"} ${blocked ? "msg-blocked" : ""}`;
  if (role === "user") {
    div.innerHTML = `<div class="msg-body">${formatSimpleMarkdown(text)}</div>`;
  } else {
    div.innerHTML = `
      <span class="msg-author">${escapeHtml(author)}</span>
      <div class="msg-body">${formatSimpleMarkdown(text)}</div>
    `;
  }
  log.appendChild(div);
  log.scrollTop = log.scrollHeight;
}

async function fetchState() {
  document.getElementById("sessionLabel").textContent = `Session: ${sessionId}`;
  const res = await fetch(
    `/api/state?user_id=${encodeURIComponent(USER_ID)}&session_id=${encodeURIComponent(sessionId)}`
  );
  const data = await res.json();
  if (data.rate_limit_config) {
    rateLimitConfig = data.rate_limit_config;
  }
  renderState(data.state || {});
}

async function fetchAuditLog() {
  const res = await fetch("/api/audit-log?limit=10");
  const data = await res.json();
  const container = document.getElementById("auditList");
  const entries = data.entries || [];
  if (entries.length === 0) {
    container.innerHTML = '<span class="muted-note">No audit entries yet.</span>';
    return;
  }
  container.innerHTML = entries
    .map(
      (e) => `
      <div class="audit-item ${e.blocked ? "is-blocked" : ""}">
        <div class="audit-meta">${escapeHtml(e.agent)} • ${e.blocked ? "BLOCKED" : "OK"} • ${escapeHtml(e.session_id || "")}</div>
        <div><strong>In:</strong> ${escapeHtml(e.user_input || "")}</div>
        <div><strong>Out:</strong> ${escapeHtml((e.agent_answer || "").slice(0, 220))}</div>
      </div>`
    )
    .join("");
}

async function sendChatMessage(text) {
  const trimmed = text.trim();
  if (!trimmed) return;

  switchView("viewPlanner");
  appendMessage("user", "user", trimmed);
  const sendBtn = document.getElementById("sendBtn");
  sendBtn.disabled = true;

  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        user_id: USER_ID,
        session_id: sessionId,
        message: trimmed,
      }),
    });
    const data = await res.json();
    for (const item of data.responses || []) {
      appendMessage("agent", item.author, item.text);
    }
    renderState(data.state || {});
    await fetchAuditLog();
  } catch (err) {
    appendMessage("agent", "system", `Error: ${err.message}`);
  } finally {
    sendBtn.disabled = false;
  }
}

document.querySelectorAll(".site-tab").forEach((btn) => {
  btn.addEventListener("click", () => switchView(btn.dataset.view));
});

document.getElementById("refreshStateBtn").addEventListener("click", fetchState);
document.getElementById("refreshAuditBtn").addEventListener("click", fetchAuditLog);

document.getElementById("newSessionBtn").addEventListener("click", async () => {
  const res = await fetch("/api/session/new", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ user_id: USER_ID }),
  });
  const data = await res.json();
  sessionId = data.session_id;
  localStorage.setItem("travel_agent_session_id", sessionId);
  document.getElementById("chatLog").innerHTML = "";
  appendMessage("agent", "travel_agent", `Started fresh session (${sessionId}).`);
  renderState(data.state || {});
});

document.getElementById("chatForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const input = document.getElementById("chatInput");
  const msg = input.value;
  input.value = "";
  await sendChatMessage(msg);
});

document.querySelectorAll(".chip").forEach((chip) => {
  chip.addEventListener("click", () => {
    sendChatMessage(chip.dataset.prompt || "");
  });
});

const POPULAR_CURRENCIES = ["USD", "EUR", "GBP", "INR", "JPY", "AUD", "CAD", "CHF", "SGD", "AED", "THB", "CNY", "KRW", "BRL", "MXN", "ZAR"];
let worldCurrencies = [];

function populateCurrencySelect(selectEl, currencies, preferredValue, filterText = "") {
  if (!selectEl) return;
  const query = filterText.trim().toLowerCase();
  const matches = query
    ? currencies.filter(
        (c) => c.code.toLowerCase().includes(query) || c.name.toLowerCase().includes(query)
      )
    : currencies;

  const currentVal = selectEl.value || preferredValue;
  selectEl.innerHTML = "";

  if (matches.length === 0) {
    const emptyOpt = document.createElement("option");
    emptyOpt.value = "";
    emptyOpt.textContent = "No matching currencies";
    selectEl.appendChild(emptyOpt);
    return;
  }

  if (!query) {
    const popularSet = new Set(POPULAR_CURRENCIES);
    const popularList = POPULAR_CURRENCIES
      .map((code) => matches.find((c) => c.code === code))
      .filter(Boolean);
    if (popularList.length > 0) {
      const popGroup = document.createElement("optgroup");
      popGroup.label = "Popular Currencies";
      for (const c of popularList) {
        const opt = document.createElement("option");
        opt.value = c.code;
        opt.textContent = `${c.code} — ${c.name}`;
        popGroup.appendChild(opt);
      }
      selectEl.appendChild(popGroup);
    }

    const allGroup = document.createElement("optgroup");
    allGroup.label = `All World Currencies (${matches.length})`;
    for (const c of matches) {
      if (popularSet.has(c.code)) continue;
      const opt = document.createElement("option");
      opt.value = c.code;
      opt.textContent = `${c.code} — ${c.name}`;
      allGroup.appendChild(opt);
    }
    selectEl.appendChild(allGroup);
  } else {
    for (const c of matches) {
      const opt = document.createElement("option");
      opt.value = c.code;
      opt.textContent = `${c.code} — ${c.name}`;
      selectEl.appendChild(opt);
    }
  }

  if (matches.some((c) => c.code === currentVal)) {
    selectEl.value = currentVal;
  } else if (matches.some((c) => c.code === preferredValue)) {
    selectEl.value = preferredValue;
  } else {
    selectEl.value = matches[0].code;
  }
}

async function loadWorldCurrencies() {
  try {
    const res = await fetch("/api/currencies");
    if (!res.ok) return;
    const data = await res.json();
    worldCurrencies = data.currencies || [];
    const badge = document.getElementById("currencyCountBadge");
    if (badge && worldCurrencies.length > 0) {
      badge.textContent = `${worldCurrencies.length} world currencies`;
    }
    populateCurrencySelect(document.getElementById("convFrom"), worldCurrencies, "USD");
    populateCurrencySelect(document.getElementById("convTo"), worldCurrencies, "EUR");
    populateCurrencySelect(document.getElementById("budCurrency"), worldCurrencies, "USD");
  } catch (_) {
    // Keep initial HTML fallback options if currency list endpoint fails.
  }
}

async function runCurrencyConversion() {
  const amount = Number(document.getElementById("convAmount").value || 0);
  const from_currency = document.getElementById("convFrom").value;
  const to_currency = document.getElementById("convTo").value;
  const el = document.getElementById("convResult");
  if (!from_currency || !to_currency) {
    el.textContent = "Please select both From and To currencies.";
    return;
  }
  el.textContent = "Converting...";
  try {
    const res = await fetch("/api/convert-currency", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ amount, from_currency, to_currency }),
    });
    const data = await res.json();
    if (!res.ok || data.error) {
      el.textContent = data.error || data.detail || `Conversion failed (${res.status})`;
    } else {
      const fromLabel = data.from_name && data.from_name !== data.from_currency ? ` (${data.from_name})` : "";
      const toLabel = data.to_name && data.to_name !== data.to_currency ? ` (${data.to_name})` : "";
      el.textContent = `${data.amount} ${data.from_currency}${fromLabel} = ${data.converted_amount} ${data.to_currency}${toLabel} • rate: ${data.rate} • ${data.source}`;
    }
  } catch (err) {
    el.textContent = `Conversion error: ${err.message}`;
  }
}

document.getElementById("convSearch").addEventListener("input", (e) => {
  if (worldCurrencies.length === 0) return;
  const filterText = e.target.value || "";
  populateCurrencySelect(document.getElementById("convFrom"), worldCurrencies, "USD", filterText);
  populateCurrencySelect(document.getElementById("convTo"), worldCurrencies, "EUR", filterText);
});

document.getElementById("swapCurrencyBtn").addEventListener("click", () => {
  const fromEl = document.getElementById("convFrom");
  const toEl = document.getElementById("convTo");
  const prevFrom = fromEl.value;
  const prevTo = toEl.value;
  if ([...fromEl.options].some((o) => o.value === prevTo)) {
    fromEl.value = prevTo;
  }
  if ([...toEl.options].some((o) => o.value === prevFrom)) {
    toEl.value = prevFrom;
  }
  runCurrencyConversion();
});

document.getElementById("convertBtn").addEventListener("click", runCurrencyConversion);

document.getElementById("budgetBtn").addEventListener("click", async () => {
  const payload = {
    days: Number(document.getElementById("budDays").value || 1),
    travelers: Number(document.getElementById("budTravelers").value || 1),
    flight_cost: Number(document.getElementById("budFlight").value || 0),
    hotel_per_night: Number(document.getElementById("budHotel").value || 0),
    food_per_day: Number(document.getElementById("budFood").value || 0),
    activities_per_day: Number(document.getElementById("budActivities").value || 0),
    local_transport_per_day: Number(document.getElementById("budTransport").value || 0),
    currency: document.getElementById("budCurrency").value || "USD",
  };
  const res = await fetch("/api/calculate-budget", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await res.json();
  const el = document.getElementById("budgetResult");
  if (data.error) {
    el.textContent = data.error;
  } else {
    el.textContent = `Per person: ${data.per_person_budget} ${data.currency} • Total (${data.travelers}x): ${data.total_budget} ${data.currency}`;
  }
});

loadWorldCurrencies();
fetchState();
fetchAuditLog();
