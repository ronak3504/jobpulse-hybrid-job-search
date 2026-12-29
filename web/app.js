"use strict";

const $ = (id) => document.getElementById(id);
const SESSION_KEY = "jobpulse-session";
let sessionId = sessionStorage.getItem(SESSION_KEY);
let evalLoaded = false;

// All server text goes through textContent, never innerHTML.
function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  Object.assign(node, props);
  node.append(...children.filter((c) => c !== null && c !== undefined));
  return node;
}

async function api(path, options = {}) {
  const init = { method: options.method || "GET" };
  if (options.body !== undefined) {
    init.headers = { "Content-Type": "application/json" };
    init.body = JSON.stringify(options.body);
  }
  let response;
  try {
    response = await fetch(path, init);
  } catch {
    throw new Error("The server did not respond. Check that it is running, then try again.");
  }
  if (response.status === 204) return null;
  const data = await response.json().catch(() => null);
  if (!response.ok) {
    const detail = Array.isArray(data?.detail)
      ? data.detail.map((d) => d.msg).join("; ")
      : data?.detail;
    const error = new Error(detail || `Request failed with status ${response.status}.`);
    error.status = response.status;
    throw error;
  }
  return data;
}

const money = (n) => `$${n.toLocaleString("en-US")}`;
const ms = (n) => `${n.toFixed(2)} ms`;
const pct = (n) => `${(n * 100).toFixed(1)}%`;

/* Workspace */

function say(role, text, isError = false) {
  const item = el("li", { className: `${role}${isError ? " error" : ""}`, textContent: text });
  $("thread").append(item);
  item.scrollIntoView({ block: "nearest" });
}

function renderPreferences(p) {
  const chips = [];
  const add = (label, value) => chips.push(el("li", {}, el("b", { textContent: `${label} ` }), value));
  if (p) {
    p.roles.forEach((v) => add("Role", v));
    p.skills.forEach((v) => add("Skill", v));
    p.locations.forEach((v) => add("Location", v));
    if (p.remote !== null) add("Remote", p.remote ? "only" : "no, on-site");
    if (p.min_salary !== null) add("Minimum", money(p.min_salary));
  }
  if (!chips.length) chips.push(el("li", { textContent: "None yet. They appear as you chat." }));
  $("prefs").replaceChildren(...chips);
}

function renderLatency(latency) {
  if (!latency) return $("latency").replaceChildren();
  const stages = [
    ["BM25", latency.bm25_ms], ["Query embedding", latency.embed_ms],
    ["FAISS", latency.faiss_ms], ["Fusion and dedup", latency.fusion_ms],
  ];
  const longest = Math.max(...stages.map((s) => s[1]), 0.001);
  const grid = el("div", { className: "bars" });
  for (const [name, value] of stages) {
    const fill = el("div", { className: "fill" });
    fill.style.width = `${(value / longest) * 100}%`;
    const share = latency.total_ms ? pct(value / latency.total_ms) : "0%";
    grid.append(
      el("span", { textContent: name }),
      el("div", { className: "track", title: `${name}: ${ms(value)}, ${share} of search time` }, fill),
      el("span", { className: "num", textContent: ms(value) }),
    );
  }
  $("latency").replaceChildren(
    el("p", { className: "muted", textContent: `Search took ${ms(latency.total_ms)}` }), grid);
}

function scoreItem(label, value) {
  return el("div", {}, el("dt", { textContent: label }), el("dd", { textContent: value }));
}

function card(hit, match) {
  const job = hit.job;
  const stage = (s, digits) => (s ? `#${s.rank}, ${s.score.toFixed(digits)}` : "not in top results");
  const node = el("li", { className: "card" },
    el("h3", { textContent: `${hit.rank}. ${job.title}` }),
    el("p", { textContent: `${job.company}, ${job.location} (${job.remote ? "remote" : "on-site"}), ` +
      `${money(job.salary_min)} to ${money(job.salary_max)}` }),
    el("dl", { className: "scores" },
      scoreItem("RRF score", hit.rrf_score.toFixed(5)),
      scoreItem("BM25 rank, score", stage(hit.bm25, 2)),
      scoreItem("FAISS rank, score", stage(hit.dense, 3))),
    el("p", { className: "muted", textContent: job.skills.join(", ") }));
  if (match) {
    node.append(
      el("p", { className: "reasoning", textContent: match.reasoning }),
      el("details", {},
        el("summary", { textContent: `Evidence from the posting (${match.evidence.length})` }),
        el("ul", { className: "evidence" }, ...match.evidence.map((e) =>
          el("li", { textContent: `${e.field}: “${e.quote}”` })))));
  }
  node.append(el("details", {},
    el("summary", { textContent: "Full description" }), el("p", { textContent: job.description })));
  if (hit.duplicate_ids.length) {
    node.append(el("p", { className: "muted",
      textContent: `Reposts merged into this result: ${hit.duplicate_ids.length}` }));
  }
  return node;
}

function renderResults(hits, matches, emptyText) {
  $("results-title").textContent = hits.length ? `Ranked jobs (${hits.length})` : "Ranked jobs";
  $("cards").replaceChildren(...(hits.length
    ? hits.map((hit, i) => card(hit, matches?.[i]))
    : [el("li", { className: "muted", textContent: emptyText })]));
}

function badge(good, text) {
  return el("span", { className: `badge ${good ? "good" : "bad"}`, textContent: `${good ? "✓" : "✕"} ${text}` });
}

function renderInspector(data, kind) {
  if (kind === "chat") {
    const r = data.schema_report;
    const note = r.fallback_used ? "Schema invalid, template answer used"
      : r.repaired ? "Schema valid after one retry"
        : r.compliant ? "Schema compliant" : "Schema errors in tool calls";
    $("badge").replaceChildren(badge(r.compliant, note), " ",
      badge(data.grounding.grounded, data.grounding.grounded ? "Grounded" : "Unsupported claims removed"));
    $("trace").replaceChildren(...(data.tool_calls.length
      ? data.tool_calls.map((t) => el("li", {
        textContent: `${t.ok ? "✓" : "✕"} ${t.name}(${t.arguments}) → ${t.result} (${ms(t.elapsed_ms)})` }))
      : [el("li", { textContent: "No tool was called this turn." })]));
  } else {
    $("badge").replaceChildren(badge(true, "Schema compliant"));
    $("trace").replaceChildren(el("li", { textContent: "Search only: the agent was not involved." }));
  }
  $("json").textContent = JSON.stringify(data, null, 2);
}

async function send(event) {
  event.preventDefault();
  const text = $("message").value.trim();
  if (!text) return;
  const kind = document.querySelector("input[name=kind]:checked").value;
  $("send").disabled = $("new-session").disabled = true;
  say("user", text);
  try {
    if (kind === "chat") {
      const data = await api("/chat", { method: "POST", body: { message: text, session_id: sessionId } });
      if (sessionId && data.turn === 1 && $("thread").children.length > 1) {
        say("assistant", "Your earlier session had expired, so this is a new one.");
      }
      sessionId = data.session_id;
      sessionStorage.setItem(SESSION_KEY, sessionId);
      say("assistant", data.reply);
      renderPreferences(data.preferences);
      renderLatency(data.latency.search);
      renderResults(data.matches.map((m) => m.hit), data.matches, "No matching jobs this turn.");
      renderInspector(data, kind);
    } else {
      const data = await api("/search", { method: "POST", body: { query: text, mode: $("mode").value } });
      say("assistant", `Search found ${data.hits.length} results. Search does not use or change your preferences.`);
      renderLatency(data.latency);
      renderResults(data.hits, null, "No posting shares a term with that query.");
      renderInspector(data, kind);
    }
    $("message").value = "";
  } catch (error) {
    say("assistant", error.message, true);
  } finally {
    $("send").disabled = $("new-session").disabled = false;
    $("message").focus();
  }
}

function clearWorkspace() {
  $("thread").replaceChildren();
  renderPreferences(null);
  renderLatency(null);
  renderResults([], null, "Describe the job you want to see ranked matches here.");
  $("badge").replaceChildren();
  $("trace").replaceChildren();
  $("json").textContent = "Nothing to show until you send a message.";
}

async function newSession() {
  const old = sessionId;
  sessionId = null;
  sessionStorage.removeItem(SESSION_KEY);
  clearWorkspace();
  if (old) await api(`/sessions/${old}`, { method: "DELETE" }).catch(() => {});
}

async function restoreSession() {
  if (!sessionId) return;
  try {
    const data = await api(`/sessions/${sessionId}`);
    data.messages.forEach((m) => say(m.role, m.content));
    renderPreferences(data.preferences);
  } catch (error) {
    if (error.status === 404) {
      sessionId = null;
      sessionStorage.removeItem(SESSION_KEY);
    }
  }
}

/* Evaluation */

function table(caption, head, rows) {
  return el("div", { className: "scroll" }, el("table", {},
    el("caption", { textContent: caption }),
    el("thead", {}, el("tr", {}, ...head.map((h) => el("th", { scope: "col", textContent: h })))),
    el("tbody", {}, ...rows.map(([name, ...cells]) => el("tr", {},
      el("th", { scope: "row", textContent: name }),
      ...cells.map((c) => el("td", { textContent: c })))))));
}

function failureList(title, cases) {
  return el("section", { className: "failures" },
    el("h3", { textContent: `${title} (${cases.length})` }),
    ...(cases.length ? cases.map((f) => el("details", {},
      el("summary", { textContent: `${f.query}: Recall@5 ${f.recall_at_5.toFixed(2)}, ${f.relevant_total} relevant` }),
      el("ol", {}, ...f.top_5.map((j) => el("li", {
        textContent: `${j.relevant ? "✓ relevant" : "✕ not relevant"}: ${j.title}, ${j.location}` })))))
      : [el("p", { className: "muted", textContent: "None." })]));
}

function renderReport(r) {
  const tile = (label, value, note) => el("div", { className: "tile" },
    el("span", { textContent: label }), el("strong", { textContent: value }),
    el("span", { className: "muted", textContent: note }));
  const metrics = (entries) => entries.map(([k, m]) => [k, m.recall_at_5.toFixed(3), m.mrr.toFixed(3)]);
  const names = { bm25: "BM25", dense: "FAISS", hybrid: "Hybrid (RRF)" };
  const stages = { bm25_ms: "BM25", embed_ms: "Query embedding", faiss_ms: "FAISS",
    fusion_ms: "Fusion and dedup", search_total_ms: "Search total", agent_turn_ms: "Agent turn" };
  $("eval-status").textContent =
    `${new Date(r.created_at).toLocaleString()}: ${r.queries_evaluated} of ${r.queries_total} queries, ` +
    `${r.corpus_size.toLocaleString("en-US")} postings, ${r.embedding_provider} embeddings, ${r.llm_model}`;
  $("report").replaceChildren(
    el("div", { className: "tiles" },
      tile("Recall@5", r.recall_at_5.toFixed(3), "hybrid, no filters"),
      tile("MRR", r.mrr.toFixed(3), "hybrid, top 10"),
      tile("JSON schema compliance", pct(r.schema_compliance_rate), `${r.agent_turns} agent turns`),
      tile("Grounded turns", pct(r.grounding_rate), "no claim rejected")),
    el("div", { className: "tables" },
      table("Ranking quality", ["Ranker", "Recall@5", "MRR"], metrics([
        ...Object.entries(r.by_mode).map(([k, v]) => [names[k], v]), ["Agent with filters", r.agent]])),
      table("Hybrid by query type", ["Query type", "Recall@5", "MRR"],
        metrics(Object.entries(r.by_category).map(([k, v]) => [k.replace("_", " "), v]))),
      table("Latency (ms)", ["Stage", "p50", "p95"],
        Object.entries(r.latency).map(([k, v]) => [stages[k], v.p50.toFixed(2), v.p95.toFixed(2)]))),
    r.compliance_failures.length ? el("section", { className: "failures" },
      el("h3", { textContent: `Schema failures (${r.compliance_failures.length})` }),
      ...r.compliance_failures.map((c) => el("p", {
        textContent: `${c.query_id}, turn ${c.turn}, ${c.payload}: ${c.error}` }))) : "",
    failureList("Hybrid queries that missed relevant jobs", r.failures),
    failureList("Agent queries that missed relevant jobs", r.agent_failures));
}

async function loadReport() {
  try {
    renderReport(await api("/eval/latest"));
    evalLoaded = true;
  } catch (error) {
    $("eval-status").textContent = error.status === 404
      ? "No report yet. Run the evaluation to create one." : error.message;
  }
}

async function runEval() {
  const limit = $("limit").value;
  $("run-eval").disabled = true;
  $("eval-status").textContent = "Running the evaluation. The first run also builds its index.";
  try {
    renderReport(await api("/eval/run", { method: "POST", body: { limit: limit ? Number(limit) : null } }));
    evalLoaded = true;
  } catch (error) {
    $("eval-status").textContent = error.message;
  } finally {
    $("run-eval").disabled = false;
  }
}

/* Wiring */

const tabs = [["tab-work", "view-work"], ["tab-eval", "view-eval"]];
function showTab(id) {
  for (const [tab, view] of tabs) {
    const on = tab === id;
    $(tab).setAttribute("aria-selected", String(on));
    $(tab).tabIndex = on ? 0 : -1;
    $(view).hidden = !on;
  }
  if (id === "tab-eval" && !evalLoaded) loadReport();
}
tabs.forEach(([tab], i) => {
  $(tab).addEventListener("click", () => showTab(tab));
  $(tab).addEventListener("keydown", (event) => {
    if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
    const other = tabs[1 - i][0];
    showTab(other);
    $(other).focus();
  });
});
$("composer").addEventListener("submit", send);
$("message").addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    if (!$("send").disabled) $("composer").requestSubmit();
  }
});
document.querySelectorAll("input[name=kind]").forEach((input) =>
  input.addEventListener("change", () => { $("ranker").hidden = input.value !== "search"; }));
$("new-session").addEventListener("click", newSession);
$("toggle-json").addEventListener("click", () => {
  const show = $("inspector").hidden;
  $("inspector").hidden = !show;
  $("toggle-json").setAttribute("aria-expanded", String(show));
  $("toggle-json").textContent = show ? "Hide JSON inspector" : "Show JSON inspector";
});
$("run-eval").addEventListener("click", runEval);

clearWorkspace();
restoreSession();
api("/health").then((h) => {
  $("health").textContent = `${h.corpus_size.toLocaleString("en-US")} postings, ${h.embedding_provider} embeddings` +
    `${h.embedding_fallback ? " (MiniLM unavailable)" : ""}, ${h.llm_provider} model`;
}).catch((error) => { $("health").textContent = error.message; });
