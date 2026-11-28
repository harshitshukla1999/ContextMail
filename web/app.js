// ContextMail frontend: plain JavaScript, no framework.
// All email content is inserted as text (never as HTML) to stay safe.

const EXAMPLES = [
  "Which emails require urgent action regarding the FERC strategy?",
  "What were the action items from the Accenture meeting?",
  "What did Jeff Dasovich send about California?",
  "What notices did Transwestern Pipeline post?",
];

// ---------- small DOM helper ----------

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (value === null || value === undefined || value === false) continue;
    if (key === "class") node.className = value;
    else if (key === "style") node.setAttribute("style", value);
    else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else node.setAttribute(key, value === true ? "" : value);
  }
  for (const child of children.flat()) {
    if (child === null || child === undefined || child === false) continue;
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return node;
}

const ICONS = {
  open: '<path d="M14 3h7v7"/><path d="M10 14L21 3"/><path d="M21 14v5a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h5"/>',
  spark: '<path d="M12 3l1.9 5.1L19 10l-5.1 1.9L12 17l-1.9-5.1L5 10l5.1-1.9z"/>',
  shield: '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><path d="M9 12l2 2 4-4"/>',
};

function icon(name) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.innerHTML = ICONS[name];  // static, trusted markup
  return svg;
}

function skeletons(n) {
  return Array.from({ length: n }, () => el("div", { class: "skeleton" }));
}

async function api(path) {
  const response = await fetch(path);
  if (!response.ok) {
    let detail = response.statusText;
    try { detail = (await response.json()).detail || detail; } catch (_) {}
    throw new Error(detail);
  }
  return response.json();
}

function loading(text) {
  return el("div", { class: "loading" }, el("div", { class: "spinner" }), text);
}

function errorCard(message) {
  return el("div", { class: "card error" }, message);
}

function shortDate(value) {
  const date = new Date(value);
  if (isNaN(date)) return value || "";
  return date.toLocaleDateString("en-GB", { day: "2-digit", month: "short", year: "numeric" });
}

function typeBadge(type) {
  return type ? el("span", { class: `badge type-${type}` }, type) : null;
}

function fmt(value, digits = 2) {
  return typeof value === "number" ? value.toFixed(digits) : "–";
}

// ---------- tabs ----------

const loaded = {};

function showView(name) {
  document.querySelectorAll(".tab").forEach((tab) =>
    tab.classList.toggle("active", tab.dataset.view === name));
  document.querySelectorAll(".view").forEach((view) =>
    view.classList.toggle("active", view.id === `view-${name}`));
  if (!loaded[name]) {
    loaded[name] = true;
    ({ actions: loadTasks, emails: loadEmails, evaluation: loadEvaluation })[name]?.();
  }
  window.scrollTo({ top: 0 });
}

document.querySelectorAll(".tab").forEach((tab) =>
  tab.addEventListener("click", () => showView(tab.dataset.view)));

function openEmail(emailId) {
  showView("emails");
  selectEmail(String(emailId));
}

// ============================================================
// ACTION CENTER
// ============================================================

const DEADLINE_LABEL = {
  overdue: "Overdue", due_soon: "Due soon", upcoming: "Upcoming",
  vague: "ASAP", stale: "Old deadline",
};

function signalBar(label, value) {
  const pct = Math.round((value || 0) * 100);
  return el("div", { class: "signal" },
    `${label} ${pct}%`,
    el("div", { class: "bar" }, el("i", { style: `width:${pct}%` })));
}

function taskCard(task) {
  const pct = Math.round(task.score * 100);
  const level = task.score >= 0.5 ? "p-high" : task.score >= 0.3 ? "p-mid" : "";
  return el("div", { class: `card task ${level}` },
    el("div", { class: "task-rank" },
      el("span", { class: "num" }, `#${task.rank}`),
      el("div", { class: "score-ring", style: `--p:${pct}`, title: "Priority score" },
        el("span", {}, fmt(task.score)))),
    el("div", {},
      el("div", { class: "task-title" }, task.description),
      el("div", { class: "task-meta" },
        typeBadge(task.email_type),
        DEADLINE_LABEL[task.deadline_status]
          ? el("span", { class: `badge ${task.deadline_status}` }, DEADLINE_LABEL[task.deadline_status])
          : null,
        el("span", {}, task.sender),
        el("span", { class: "dot" }),
        el("span", {}, task.subject || "(no subject)"),
        el("span", { class: "dot" }),
        el("span", {}, shortDate(task.date))),
      el("ul", { class: "reasons" }, task.reasons.map((reason) => el("li", {}, reason))),
      task.evidence_quote ? el("blockquote", { class: "evidence" }, task.evidence_quote) : null,
      el("div", { class: "task-foot" },
        el("div", { class: "signals" },
          signalBar("Deadline", task.deadline_score),
          signalBar("Urgency", task.urgency_score),
          signalBar("Recency", task.recency_score),
          signalBar("Type", task.type_score)),
        el("button", { class: "secondary", onclick: () => openEmail(task.email_id) },
          icon("open"), "Open email"))));
}

function kpi(label, value, sub, highlight = false) {
  return el("div", { class: `kpi${highlight ? " highlight" : ""}` },
    el("div", { class: "label" }, label),
    el("div", { class: "value" }, value),
    sub ? el("div", { class: "delta" }, sub) : null);
}

function taskKpis(data) {
  const tasks = data.tasks;
  const dueSoon = tasks.filter((t) => ["overdue", "due_soon", "upcoming"].includes(t.deadline_status)).length;
  const urgent = tasks.filter((t) => t.urgency_score > 0 || t.deadline_status === "vague").length;
  const requests = tasks.filter((t) => t.email_type === "request" || t.email_type === "meeting").length;
  const people = new Set(tasks.map((t) => t.sender)).size;
  return [
    kpi("Open tasks", data.total, `from ${people} people`, true),
    kpi("With a dated deadline", dueSoon, "due soon, upcoming or overdue"),
    kpi("Marked urgent", urgent, "urgency wording in the email"),
    kpi("Direct requests", requests, "requests and meetings"),
  ];
}

async function loadTasks() {
  const list = document.getElementById("task-list");
  const meta = document.getElementById("actions-meta");
  const ownerOnly = document.getElementById("owner-only").checked;
  const kpiBox = document.getElementById("task-kpis");
  list.replaceChildren(...skeletons(3));
  try {
    const data = await api(`/api/tasks?top=50&owner_only=${ownerOnly}`);
    meta.textContent =
      `Ranked by deadline, urgency, recency and email type, with the evidence behind every task. ` +
      `Simulated today: ${shortDate(data.now)}.`;
    kpiBox.replaceChildren(...taskKpis(data));
    list.replaceChildren(...(data.tasks.length
      ? data.tasks.map(taskCard)
      : [el("div", { class: "card muted" }, "No tasks found. Run task_extraction.py first.")]));
  } catch (error) {
    list.replaceChildren(errorCard(`Could not load tasks: ${error.message}`));
  }
}

document.getElementById("owner-only").addEventListener("change", loadTasks);

// ============================================================
// SEARCH & ASK
// ============================================================

// Minimal, safe Markdown: text is escaped by building nodes, then
// **bold**, bullet lists and [SOURCE n] references are recognised.
function renderAnswer(text, onSourceClick) {
  const container = el("div", { class: "answer" });
  let list = null;

  function inline(line) {
    const parts = [];
    const pattern = /(\*\*[^*]+\*\*|\[\s*SOURCE\s*(\d+)\s*\])/gi;
    let last = 0;
    let match;
    while ((match = pattern.exec(line)) !== null) {
      if (match.index > last) parts.push(line.slice(last, match.index));
      if (match[2]) {
        const n = Number(match[2]);
        parts.push(el("span", { class: "src-ref", onclick: () => onSourceClick(n) }, `Source ${n}`));
      } else {
        parts.push(el("strong", {}, match[0].slice(2, -2)));
      }
      last = match.index + match[0].length;
    }
    if (last < line.length) parts.push(line.slice(last));
    return parts;
  }

  for (const raw of text.split("\n")) {
    const line = raw.trim();
    const bullet = line.match(/^([*\-•]|\d+\.)\s+(.*)$/);
    if (bullet) {
      if (!list) { list = el("ul"); container.append(list); }
      list.append(el("li", {}, inline(bullet[2])));
    } else {
      list = null;
      if (line) container.append(el("p", {}, inline(line.replace(/^#+\s*/, ""))));
    }
  }
  return container;
}

function sourceCard(source) {
  return el("div", { class: "card source", id: `source-${source.source_number}` },
    el("div", { class: "source-head" },
      el("div", {},
        el("div", {},
          el("span", { class: "source-num" }, `SOURCE ${source.source_number}`),
          el("span", { class: "source-title" }, source.subject || "(no subject)")),
        el("div", { class: "muted small" },
          `${source.sender} → ${source.receiver || "?"} · ${shortDate(source.date)} · email ${source.email_id}`)),
      el("button", { class: "secondary", onclick: () => openEmail(source.email_id) }, icon("open"), "Open")),
    source.priority_score !== undefined
      ? el("div", { class: "source-scores" },
          el("span", { class: "metric" }, "Priority score", el("b", {}, fmt(source.priority_score))),
          source.deadline_status && source.deadline_status !== "none"
            ? el("span", { class: "metric" }, "Deadline", el("b", {}, DEADLINE_LABEL[source.deadline_status] || source.deadline_status))
            : null)
      : el("div", { class: "source-scores" },
      el("span", { class: "metric" }, "Cross-encoder", el("b", {}, fmt(source.ce_score))),
      el("span", { class: "metric" }, "Relevance", el("b", {}, fmt(source.relevance))),
      el("span", { class: "metric" }, "Final", el("b", {}, fmt(source.adjusted_score))),
      el("span", { class: "metric" }, "Semantic rank", el("b", {}, source.semantic_rank ?? "–")),
      el("span", { class: "metric" }, "BM25 rank", el("b", {}, source.bm25_rank ?? "–")),
      source.penalty ? el("span", { class: "metric" }, "Penalty", el("b", {}, fmt(source.penalty))) : null));
}

async function runSearch(query) {
  const result = document.getElementById("search-result");
  const button = document.querySelector("#search-form button");
  button.disabled = true;
  result.replaceChildren(loading("Searching 3,000 emails and writing a grounded answer…"));

  try {
    const data = await api(`/api/search?q=${encodeURIComponent(query)}`);

    const highlight = (n) => {
      const card = document.getElementById(`source-${n}`);
      if (!card) return;
      card.scrollIntoView({ behavior: "smooth", block: "center" });
      card.classList.remove("flash");
      void card.offsetWidth;
      card.classList.add("flash");
    };

    const fromActions = data.mode === "action_center";
    const answerBlock = data.answer
      ? el("div", { class: "card answer-card" },
          el("div", { class: "answer-head" },
            el("div", { class: "ai" }, icon("spark")),
            el("h3", {}, "Answer"),
            el("span", { class: "badge plain" }, fromActions
              ? "from your Action Center ranking"
              : `grounded in ${data.sources.length} email${data.sources.length === 1 ? "" : "s"}`)),
          renderAnswer(data.answer, highlight),
          data.low_confidence
            ? el("div", { class: "weak-note" },
                "Weak match: none of the emails is clearly about this question, so treat this answer with caution.")
            : null,
          fromActions
            ? el("button", { class: "secondary", style: "margin-top:14px", onclick: () => showView("actions") },
                "Open Action Center")
            : null)
      : errorCard(data.answer_error || "No answer.");

    result.replaceChildren(
      answerBlock,
      el("h3", { class: "section-title" }, `Sources (${data.sources.length})`),
      el("div", { class: "stack" }, data.sources.map(sourceCard)));
  } catch (error) {
    result.replaceChildren(errorCard(`Search failed: ${error.message}`));
  } finally {
    button.disabled = false;
  }
}

document.getElementById("search-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const query = document.getElementById("search-input").value.trim();
  if (query.length >= 2) runSearch(query);
});

document.getElementById("examples").append(...EXAMPLES.map((example) =>
  el("button", {
    class: "chip",
    onclick: () => {
      document.getElementById("search-input").value = example;
      runSearch(example);
    },
  }, example)));

// ============================================================
// EMAIL INTELLIGENCE
// ============================================================

let emailCache = [];
let selectedEmail = null;

function emailItem(email) {
  return el("div", {
    class: `email-item${email.email_id === selectedEmail ? " active" : ""}`,
    "data-id": email.email_id,
    onclick: () => selectEmail(email.email_id),
  },
    el("div", { class: "subj" }, email.subject || "(no subject)"),
    el("div", { class: "from" }, `${email.sender} · ${shortDate(email.date)}`),
    el("div", { class: "row" },
      typeBadge(email.email_type),
      email.task_count
        ? el("span", { class: "badge type-request" }, `${email.task_count} task${email.task_count > 1 ? "s" : ""}`)
        : null));
}

function renderEmailList() {
  const text = document.getElementById("email-filter").value.trim().toLowerCase();
  const type = document.getElementById("type-filter").value;
  const tasksOnly = document.getElementById("tasks-only").checked;

  const filtered = emailCache.filter((email) =>
    (!type || email.email_type === type) &&
    (!tasksOnly || email.task_count > 0) &&
    (!text || `${email.subject} ${email.sender} ${email.summary}`.toLowerCase().includes(text)));

  document.getElementById("email-count").textContent =
    `${filtered.length} of ${emailCache.length} processed emails`;
  document.getElementById("email-list").replaceChildren(...filtered.map(emailItem));
}

async function loadEmails() {
  const list = document.getElementById("email-list");
  list.replaceChildren(loading("Loading emails…"));
  try {
    const data = await api("/api/emails");
    emailCache = data.emails;
    renderEmailList();
  } catch (error) {
    list.replaceChildren(errorCard(`Could not load emails: ${error.message}`));
  }
}

["email-filter", "type-filter", "tasks-only"].forEach((id) =>
  document.getElementById(id).addEventListener("input", renderEmailList));

// Highlight evidence quotes inside the body (text nodes only)
function bodyWithHighlights(body, quotes) {
  const lower = body.toLowerCase();
  const ranges = [];
  for (const quote of quotes) {
    const q = (quote || "").trim().toLowerCase();
    if (q.length < 4) continue;
    const start = lower.indexOf(q);
    if (start >= 0) ranges.push([start, start + q.length]);
  }
  ranges.sort((a, b) => a[0] - b[0]);

  const pre = el("pre", { class: "body-text" });
  let position = 0;
  for (const [start, end] of ranges) {
    if (start < position) continue;
    pre.append(body.slice(position, start), el("mark", {}, body.slice(start, end)));
    position = end;
  }
  pre.append(body.slice(position));
  return pre;
}

function taskMini(task) {
  return el("div", { class: "task-mini" },
    el("strong", {}, task.description),
    el("div", { class: "row" },
      el("span", { class: "badge" }, `action by: ${task.action_by}`),
      task.deadline_type !== "none"
        ? el("span", { class: `badge ${task.deadline_type === "vague" ? "vague" : "upcoming"}` },
            `${task.deadline_type}: ${task.deadline_text || ""}${task.deadline_date ? ` (${task.deadline_date})` : ""}`)
        : null,
      task.requested_by ? el("span", { class: "muted small" }, `asked by ${task.requested_by}`) : null),
    el("blockquote", { class: "evidence" }, task.evidence_quote),
    task.urgency_evidence?.length
      ? el("div", { class: "muted small" }, `Urgency: ${task.urgency_evidence.join(", ")}`)
      : null);
}

async function selectEmail(emailId) {
  selectedEmail = emailId;
  document.querySelectorAll(".email-item").forEach((item) =>
    item.classList.toggle("active", item.dataset.id === emailId));

  const detail = document.getElementById("email-detail");
  detail.replaceChildren(loading("Loading email…"));

  try {
    const email = await api(`/api/email/${encodeURIComponent(emailId)}`);
    const extraction = email.extraction;
    const tasks = extraction?.tasks || [];

    detail.replaceChildren(
      el("div", { class: "card" },
        el("div", { class: "task-meta" },
          typeBadge(extraction?.email_type),
          el("span", {}, `email ${email.email_id}`),
          email.owner_role ? el("span", {}, `owner is ${email.owner_role}`) : null,
          email.duplicate_of ? el("span", {}, `duplicate of ${email.duplicate_of}`) : null),
        el("h2", { style: "margin-top:8px" }, email.subject || "(no subject)"),
        el("dl", { class: "headers" },
          el("dt", {}, "From"), el("dd", {}, email.sender),
          el("dt", {}, "To"), el("dd", {}, email.receiver || "–"),
          el("dt", {}, "Date"), el("dd", {}, email.date)),
        extraction
          ? el("div", { class: "summary-box" }, el("span", { class: "label" }, "AI summary"), extraction.summary)
          : el("div", { class: "summary-box muted" },
              "This email has not been processed by task extraction (only emails received by the owner are).")),

      extraction ? el("div", { class: "card", style: "margin-top:12px" },
        el("h3", {}, `Extracted tasks (${tasks.length})`),
        email.dropped_tasks
          ? el("div", { class: "note" }, icon("shield"),
              `${email.dropped_tasks} task(s) removed by the grounding check (quote not found in the email).`)
          : null,
        tasks.length
          ? el("div", { style: "margin-top:10px" }, tasks.map(taskMini))
          : el("p", { class: "muted" }, "No action items in this email.")) : null,

      el("div", { class: "card", style: "margin-top:12px" },
        el("h3", { style: "margin-bottom:10px" }, "Email text"),
        tasks.length ? el("p", { class: "muted small" }, "Evidence quotes are highlighted.") : null,
        bodyWithHighlights(email.body || "", tasks.map((t) => t.evidence_quote))));
  } catch (error) {
    detail.replaceChildren(errorCard(`Could not load email: ${error.message}`));
  }
}

// ============================================================
// EVALUATION
// ============================================================

function evalTable(section) {
  const numericCols = section.header.map((_, i) =>
    i > 0 && section.rows.every((row) => !isNaN(parseFloat(row[i])) || row[i] === "-"));

  // best value per numeric column (higher is better, except the "fewer is better" table)
  const lowerIsBetter = section.notes.some((n) => n.toLowerCase().includes("fewer is better"));
  const best = section.header.map((_, i) => {
    if (!numericCols[i]) return null;
    const values = section.rows.map((row) => parseFloat(row[i])).filter((v) => !isNaN(v));
    return lowerIsBetter ? Math.min(...values) : Math.max(...values);
  });
  const isPerQuestion = section.title.toLowerCase().includes("per-question");

  return el("table", {},
    el("thead", {}, el("tr", {}, section.header.map((h, i) =>
      el("th", { class: numericCols[i] ? "num" : "" }, h)))),
    el("tbody", {}, section.rows.map((row) =>
      el("tr", { class: row[0].includes("current") ? "current" : "" },
        row.map((cell, i) => {
          let cls = numericCols[i] ? "num" : "";
          if (lowerIsBetter) {
            // compare versions within the row: fewest sources is best
            const values = row.slice(1).map(parseFloat).filter((v) => !isNaN(v));
            if (i > 0 && parseFloat(cell) === Math.min(...values)) cls += " best";
          } else if (!isPerQuestion && numericCols[i] && parseFloat(cell) === best[i]) {
            cls += " best";
          }
          return el("td", { class: cls }, cell);
        })))));
}

function kpiCards(section) {
  const baseline = section.rows[0];
  const current = section.rows[section.rows.length - 1];
  return el("div", { class: "kpis" }, section.header.slice(1).map((name, idx) => {
    const highlight = idx === 0;
    const i = idx + 1;
    const before = parseFloat(baseline[i]);
    const after = parseFloat(current[i]);
    const change = before ? ((after - before) / before) * 100 : 0;
    return el("div", { class: `kpi${highlight ? " highlight" : ""}` },
      el("div", { class: "label" }, `${name} (held-out questions)`),
      el("div", { class: "value" }, after.toFixed(3)),
      el("div", { class: `delta${change > 0 ? " up" : ""}` }, `${change >= 0 ? "+" : ""}${change.toFixed(0)}% vs baseline (${before.toFixed(3)})`));
  }));
}

async function loadEvaluation() {
  const content = document.getElementById("eval-content");
  content.replaceChildren(loading("Loading results…"));
  try {
    const data = await api("/api/evaluation");
    document.getElementById("eval-intro").textContent = data.intro.join(" ");

    const heldOut = data.sections.find((s) => s.title.toLowerCase().startsWith("held-out"));
    const blocks = [];
    if (heldOut && heldOut.rows.length > 1) blocks.push(kpiCards(heldOut));

    for (const section of data.sections) {
      const table = el("div", { class: "card" },
        el("h3", { style: "margin-bottom:6px" }, section.title.charAt(0).toUpperCase() + section.title.slice(1)),
        section.notes.map((note) => el("p", { class: "muted small" }, note)),
        evalTable(section));
      if (section.title.toLowerCase().includes("per-question")) {
        blocks.push(el("details", { class: "card" },
          el("summary", {}, section.title), el("div", { style: "margin-top:10px" }, evalTable(section))));
      } else {
        blocks.push(table);
      }
    }
    content.replaceChildren(...blocks);
  } catch (error) {
    content.replaceChildren(errorCard(`Could not load evaluation: ${error.message}`));
  }
}

// ---------- sidebar stats ----------

async function loadStats() {
  try {
    const stats = await api("/api/health");
    const n = (v) => Number(v || 0).toLocaleString("en-US");
    document.getElementById("stat-emails").textContent = n(stats.emails);
    document.getElementById("stat-chunks").textContent = n(stats.chunks);
    document.getElementById("stat-analysed").textContent = n(stats.analysed);
    document.getElementById("stat-tasks").textContent = n(stats.tasks);
    document.getElementById("count-tasks").textContent = stats.tasks || "";
    document.getElementById("count-emails").textContent = stats.analysed || "";
  } catch (_) { /* sidebar stats are optional */ }
}

// ---------- start ----------
loaded.actions = true;
loadTasks();
loadStats();