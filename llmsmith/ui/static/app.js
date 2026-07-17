/* LLMSmith dashboard — vanilla JS, hash routing, SSE live runs. */
"use strict";

const $main = document.getElementById("main");
const $drawer = document.getElementById("drawer");

/* ── utils ─────────────────────────────────────────────────── */
async function api(path, opts = {}) {
  const res = await fetch("/api/v1" + path, {
    headers: { "Content-Type": "application/json" }, ...opts,
  });
  if (!res.ok) {
    let msg = res.statusText;
    try { msg = (await res.json()).detail || msg; } catch {}
    throw new Error(msg);
  }
  return res.json();
}
function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") node.className = v;
    else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else if (v !== null && v !== undefined) node.setAttribute(k, v);
  }
  for (const c of children.flat()) {
    if (c === null || c === undefined) continue;
    node.append(c.nodeType ? c : document.createTextNode(c));
  }
  return node;
}
const fmtPct = (x) => (x === null || x === undefined || Number.isNaN(x)) ? "—" : (x * 100).toFixed(1) + "%";
const fmtNum = (x, d = 3) => (x === null || x === undefined || Number.isNaN(x)) ? "—" : (+x).toFixed(d);
const fmtSE = (x) => (x === null || x === undefined || Number.isNaN(+x)) ? "± n/a" : "± " + (+x * 100).toFixed(1) + "pp";
function toast(msg, err = false) {
  const t = el("div", { class: "toast" + (err ? " err" : "") }, msg);
  document.getElementById("toast-holder").append(t);
  setTimeout(() => t.remove(), 4200);
}
function scoreColor(s) {
  if (s === null || s === undefined) return "var(--muted)";
  return s >= 0.8 ? "var(--ok)" : s >= 0.5 ? "var(--warn)" : "var(--fail)";
}
function scoreBar(score) {
  const pct = score === null || score === undefined ? 0 : Math.round(score * 100);
  return el("span", { class: "score-cell" },
    el("span", { class: "score-track" },
      el("span", { class: "score-fill", style: `width:${pct}%;background:${scoreColor(score)}` })),
    el("span", {}, score === null || score === undefined ? "—" : score.toFixed(2)));
}
function statusBadge(s) { return el("span", { class: `badge status-${s}` }, s); }
function passDot(t) {
  if (t.status === "error") return el("span", { class: "chip" }, el("span", { class: "dot error" }), "error");
  if (t.passed === true) return el("span", { class: "chip" }, el("span", { class: "dot ok" }), "pass");
  if (t.passed === false) return el("span", { class: "chip" }, el("span", { class: "dot fail" }), "fail");
  return el("span", { class: "chip" }, el("span", { class: "dot pending" }), "pending");
}

/* sparkline with SE band */
function sparkline(history, w = 150, h = 42) {
  const pts = history.filter((x) => x.pass_rate !== null && x.pass_rate !== undefined);
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("width", w); svg.setAttribute("height", h);
  svg.classList.add("spark");
  if (pts.length < 2) {
    if (pts.length === 1) {
      const c = document.createElementNS(svg.namespaceURI, "circle");
      c.setAttribute("cx", w / 2); c.setAttribute("cy", h - pts[0].pass_rate * (h - 8) - 4);
      c.setAttribute("r", 3); c.setAttribute("fill", "var(--accent)");
      svg.append(c);
    }
    return svg;
  }
  const x = (i) => 4 + (i / (pts.length - 1)) * (w - 8);
  const y = (v) => h - 4 - Math.max(0, Math.min(1, v)) * (h - 8);
  let band = "M";
  pts.forEach((p, i) => { band += `${x(i)},${y(p.pass_rate + (p.se || 0))} L`; });
  [...pts].reverse().forEach((p, i) => {
    band += `${x(pts.length - 1 - i)},${y(p.pass_rate - (p.se || 0))} L`;
  });
  const bandPath = document.createElementNS(svg.namespaceURI, "path");
  bandPath.setAttribute("d", band.slice(0, -2) + " Z");
  bandPath.setAttribute("fill", "rgba(91,141,239,.15)");
  svg.append(bandPath);
  const line = document.createElementNS(svg.namespaceURI, "path");
  line.setAttribute("d", "M" + pts.map((p, i) => `${x(i)},${y(p.pass_rate)}`).join(" L"));
  line.setAttribute("fill", "none"); line.setAttribute("stroke", "var(--accent)");
  line.setAttribute("stroke-width", "2");
  svg.append(line);
  const last = pts[pts.length - 1];
  const dot = document.createElementNS(svg.namespaceURI, "circle");
  dot.setAttribute("cx", x(pts.length - 1)); dot.setAttribute("cy", y(last.pass_rate));
  dot.setAttribute("r", 3); dot.setAttribute("fill", "var(--accent)");
  svg.append(dot);
  return svg;
}
function ciBar(lo, hi, point) {
  if ([lo, hi, point].some((v) => v === null || v === undefined || Number.isNaN(+v))) return el("span");
  lo = Math.max(0, Math.min(1, +lo)); hi = Math.max(0, Math.min(1, +hi));
  point = Math.max(0, Math.min(1, +point));
  return el("div", { class: "ci-bar", title: `95% CI [${fmtPct(lo)}, ${fmtPct(hi)}]` },
    el("div", { class: "range", style: `left:${lo * 100}%;width:${(hi - lo) * 100}%` }),
    el("div", { class: "point", style: `left:${point * 100}%` }));
}
function pageHead(title, crumbs = [], actions = []) {
  return el("div", { class: "page-head" },
    crumbs.length ? el("span", { class: "crumb" }, ...crumbs) : null,
    el("h1", {}, title),
    el("div", { class: "head-actions" }, ...actions));
}
function appendMain(...nodes) {
  $main.append(...nodes.filter((n) => n !== null && n !== undefined));
}
function drawerOpen(content) {
  $drawer.innerHTML = "";
  $drawer.append(content);
  $drawer.classList.remove("hidden");
}
function drawerClose() { $drawer.classList.add("hidden"); }
document.addEventListener("keydown", (e) => { if (e.key === "Escape") drawerClose(); });

/* ── views ─────────────────────────────────────────────────── */
async function viewOverview() {
  const { suites } = await api("/overview");
  const grid = el("div", { class: "grid suites" });
  for (const s of suites) {
    const latest = s.latest_run;
    const srcTotal = Object.values(s.sources || {}).reduce((a, b) => a + b, 0) || 1;
    const comp = el("div", { class: "comp-bar" });
    for (const key of ["manual", "synth", "from_trace"]) {
      const n = (s.sources || {})[key] || 0;
      if (n) comp.append(el("div", { class: key, style: `width:${(n / srcTotal) * 100}%` }));
    }
    grid.append(el("div", { class: "card clickable", onclick: () => (location.hash = `#/suite/${s.id}`) },
      el("div", { class: "card-title" },
        el("h3", {}, s.name),
        el("span", { class: `badge ${s.suite_type}` }, s.suite_type),
        s.se_warning ? el("span", { class: "badge se-warn", title: "SE ≥ 0.10 — need more cases" }, "low data") : null,
        s.saturated ? el("span", { class: "badge saturated" }, "saturated") : null),
      el("div", { class: "card-desc" }, s.description || ""),
      el("div", { class: "metric-row" },
        el("div", { class: "big-metric" },
          el("div", { class: "lbl" }, "pass rate"),
          el("div", { class: "val", style: `color:${scoreColor(latest?.pass_rate)}` }, fmtPct(latest?.pass_rate)),
          el("div", { class: "se" }, fmtSE(latest?.pass_rate_se))),
        sparkline(s.history || [])),
      latest?.metrics ? ciBar(latest.metrics.pass_rate_ci_lo, latest.metrics.pass_rate_ci_hi, latest.pass_rate) : null,
      comp,
      el("div", { class: "comp-legend" },
        el("span", {}, el("span", { class: "sw", style: "background:var(--accent)" }), `${(s.sources || {}).manual || 0} manual`),
        el("span", {}, el("span", { class: "sw", style: "background:var(--accent2)" }), `${(s.sources || {}).synth || 0} synth`),
        el("span", {}, el("span", { class: "sw", style: "background:var(--ok)" }), `${(s.sources || {}).from_trace || 0} from trace`),
        s.cases_needed > 0 ? el("span", { class: "muted", title: "cases needed to reach SE ≤ 0.05" }, `need +${s.cases_needed} for SE≤5pp`) : null)));
  }
  $main.innerHTML = "";
  $main.append(pageHead("Suites", [], [
    el("button", { class: "primary", onclick: seedDemo }, "Seed demo data"),
  ]), suites.length ? grid : el("div", { class: "empty" }, "No suites yet — seed the demo or add suites via the API/CLI."));
}

async function seedDemo() {
  toast("Seeding demo data + running evals…");
  try {
    const r = await api("/demo/seed", { method: "POST" });
    toast(r.seeded ? "Demo seeded — 3 runs executed" : "Demo data already present");
    route();
  } catch (e) { toast(e.message, true); }
}

async function viewSuite(id) {
  const s = await api(`/suites/${id}`);
  const prompts = (await api("/prompts")).prompts;
  const versions = prompts.flatMap((p) => p.versions.map((v) => ({ ...v, prompt_name: p.name })));
  const versionSel = el("select", {},
    ...versions.map((v) => el("option", { value: v.id, selected: v.is_main_head ? "" : null },
      `${v.prompt_name} v${v.version_number}${v.label ? " — " + v.label : ""} (${v.model_config?.model || "?"})`)));
  const kInput = el("input", { type: "number", value: "3", min: "1", max: "10", style: "width:64px" });
  const labelInput = el("input", {
    type: "text", placeholder: "auto: suite · version · model",
    style: "width:260px", title: "What is being tested — shows up in the runs list",
  });

  async function startRun() {
    try {
      const { run_id } = await api("/runs", {
        method: "POST",
        body: JSON.stringify({ suite_id: id, prompt_version_id: versionSel.value,
                               k: +kInput.value, label: labelInput.value || null }),
      });
      location.hash = `#/run/${run_id}`;
    } catch (e) { toast(e.message, true); }
  }

  $main.innerHTML = "";
  $main.append(
    pageHead(s.name, [el("a", { href: "#/overview" }, "suites"), " / "], [
      el("button", { class: "primary", onclick: startRun }, "▶ Run eval"),
      el("button", { onclick: () => (location.hash = `#/synth?suite=${id}`) }, "✦ Generate cases"),
    ]),
    el("div", { class: "form-row" },
      el("label", { class: "f" }, "prompt version", versionSel),
      el("label", { class: "f" }, "k (trials/case)", kInput),
      el("label", { class: "f" }, "run label (optional)", labelInput),
      el("span", { class: "muted" }, `scoring=${s.scoring}${s.pass_threshold ? ", threshold=" + s.pass_threshold : ""} · ${s.eval_mode}`)),
    el("div", { class: "section-label" }, `Checks (${s.checks.length})`),
    el("div", {}, ...s.checks.map((c) =>
      el("span", { class: "chip", title: JSON.stringify(c.expected) },
        el("span", { class: "dot ok" }), `${c.check_id} · ${c.eval_type} · w=${c.weight}`))),
    el("div", { class: "section-label" }, `Runs (${s.runs.length})`),
    runsTable(s.runs),
    el("div", { class: "section-label" }, `Test cases (${s.cases.length})`),
    el("table", {},
      el("thead", {}, el("tr", {}, el("th", {}, "label"), el("th", {}, "inputs"), el("th", {}, "reference (y)"), el("th", {}, "source"))),
      el("tbody", {}, ...s.cases.map((c) => el("tr", {},
        el("td", { class: "mono" }, c.label),
        el("td", { class: "mono", style: "max-width:420px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap" }, JSON.stringify(c.inputs)),
        el("td", { class: "muted", style: "max-width:280px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap" }, c.expected_output || "—"),
        el("td", {}, el("span", { class: "chip" }, c.source, c.synth_confidence ? ` ${c.synth_confidence.toFixed(2)}` : "")))))));
}

function runsTable(runs) {
  if (!runs.length) return el("div", { class: "empty" }, "No runs yet.");
  return el("table", {},
    el("thead", {}, el("tr", {},
      el("th", {}, "run"), el("th", {}, "suite"), el("th", {}, "test type"),
      el("th", {}, "status"), el("th", {}, "k"),
      el("th", {}, "pass rate"), el("th", {}, "pass@k"), el("th", {}, "pass^k"),
      el("th", {}, "errors"), el("th", {}, "started"))),
    el("tbody", {}, ...runs.map((r) => el("tr", { class: "rowlink", onclick: () => (location.hash = `#/run/${r.id}`) },
      el("td", { title: r.id },
        el("div", { style: "max-width:260px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;font-weight:600" },
          r.label || r.id.slice(0, 8)),
        el("div", { class: "muted mono", style: "font-size:11px" }, r.id.slice(0, 8))),
      el("td", {}, r.suite_name || "—"),
      el("td", {},
        r.suite_type ? el("span", { class: `badge ${r.suite_type}` }, r.suite_type) : "—",
        r.eval_mode && r.eval_mode !== "single_turn"
          ? el("span", { class: "chip", style: "margin-left:4px" }, r.eval_mode) : null),
      el("td", {}, statusBadge(r.status)),
      el("td", { class: "mono" }, r.k),
      el("td", { class: "mono" }, `${fmtPct(r.pass_rate)} ${fmtSE(r.pass_rate_se)}`),
      el("td", { class: "mono" }, fmtNum(r.pass_at_k, 2)),
      el("td", { class: "mono" }, fmtNum(r.pass_hat_k, 2)),
      el("td", { class: "mono" }, r.metrics?.n_errors ?? "—"),
      el("td", { class: "muted" }, (r.started_at || "").slice(0, 19))))));
}

async function viewRuns() {
  const { runs } = await api("/runs");
  $main.innerHTML = "";
  $main.append(pageHead("Runs"), runsTable(runs));
}

/* human-readable pass criterion for one check — "what was expected" */
function expectationText(c) {
  const exp = c.expected;
  const p = c.params || {};
  const ci = p.case_sensitive === false ? " (case-insensitive)" : "";
  switch (c.eval_type) {
    case "contains_all": return `output must contain ALL of: ${(exp || []).map((x) => `"${x}"`).join(", ")}${ci}`;
    case "contains_any": return `output must contain at least one of: ${(exp || []).map((x) => `"${x}"`).join(", ")}${ci}`;
    case "excludes": return `output must NOT contain: ${(exp || []).map((x) => `"${x}"`).join(", ")}${ci}`;
    case "regex": return `output must fully match pattern /${exp}/`;
    case "parse_check": return `output must parse as valid ${p.parse_as || "json"}`;
    case "length_range": return `output length must be ${exp?.[0]}–${exp?.[1]} ${p.unit || "chars"}`;
    case "transcript": {
      const lims = Object.entries(exp || {}).map(([k, v]) => `${k}=${v}`).join(", ");
      return `execution trace must stay within: ${lims || "(no limits)"}`;
    }
    case "tool_calls": {
      const names = (exp || []).map((x) => typeof x === "string" ? x
        : `${x.name}${x.params ? ` with ${JSON.stringify(x.params)}` : ""}`);
      const flags = [p.ordered ? "in order" : null, p.strict ? "no other tools" : null]
        .filter(Boolean).join(", ");
      return `must call tool(s): ${names.join(", ")}${flags ? ` (${flags})` : ""}`;
    }
    case "llm_judge": return `LLM judge scores against rubric: "${exp}" — passes at score ≥ ${p.threshold ?? 0.7}`;
    case "llm_panel": return `judge panel (${(p.models || []).length || "N"} models) mean score ≥ ${p.threshold ?? 0.7} on: "${exp}"`;
    case "pairwise": return `must be preferred over the alternative output (judged in both orders)`;
    case "similarity": return `must be ≥ ${p.threshold ?? 0.75} similar to the reference answer (y)`;
    case "rubric": return `weighted rubric: ${(exp || []).map((x) => x.name).join(", ")} — mean ≥ ${p.threshold ?? 0.7}`;
    case "human_queue": return `routed to human review: "${exp}"`;
    case "custom": return "custom scorer decides";
    default: return JSON.stringify(exp);
  }
}
function checkById(check_id) {
  return (window._checks || []).find((c) => c.check_id === check_id);
}

let activeSSE = null;
async function viewRun(id) {
  if (activeSSE) { activeSSE.close(); activeSSE = null; }
  const run = await api(`/runs/${id}`);
  window._checks = run.checks || [];
  window._scoring = { scoring: run.scoring, pass_threshold: run.pass_threshold };
  const m = run.metrics || {};
  $main.innerHTML = "";

  const progressWrap = el("div", {});
  if (run.status === "running" || run.status === "pending") {
    const fill = el("div", { class: "fill", style: "width:0%" });
    const label = el("span", { class: "muted mono" }, "waiting for events…");
    progressWrap.append(el("div", { class: "progress" }, fill), label);
    const es = new EventSource(`/api/v1/runs/${id}/stream`);
    activeSSE = es;
    es.addEventListener("progress", (e) => {
      const d = JSON.parse(e.data);
      fill.style.width = `${(d.done / d.total) * 100}%`;
      label.textContent = `${d.done}/${d.total} trials · ${d.errors} errors`;
    });
    es.addEventListener("run_complete", () => { es.close(); activeSSE = null; viewRun(id); });
    es.addEventListener("run_error", (e) => {
      es.close(); activeSSE = null;
      toast("Run failed: " + JSON.parse(e.data).error, true); viewRun(id);
    });
  }

  const kpis = el("div", { class: "kpis" },
    kpi("pass rate", fmtPct(run.pass_rate), fmtSE(run.pass_rate_se),
      m.se_warning ? "warn" : (run.pass_rate >= 0.8 ? "good" : run.pass_rate !== null ? "bad" : "")),
    kpi(`pass@${run.k}`, fmtNum(run.pass_at_k, 2), "≥1 of k passes"),
    kpi(`pass^${run.k}`, fmtNum(run.pass_hat_k, 2), "all k pass (reliability)"),
    kpi("error rate", fmtPct(m.error_rate), `${m.n_errors ?? 0} infra errors (A7)`, (m.error_rate || 0) > 0.02 ? "bad" : ""),
    kpi("latency p50/p90", `${m.latency_p50_ms ?? "—"}/${m.latency_p90_ms ?? "—"}`, "ms per LLM call"),
    kpi("cost", m.cost_usd_total === null || m.cost_usd_total === undefined ? "$0 local" : "$" + fmtNum(m.cost_usd_total, 4), `${fmtNum(m.n_spans_per_trial, 1)} spans/trial`));

  const clusters = el("div", {},
    ...(run.clusters || []).map((c) => el("span", {
      class: "cluster-chip", title: c.description || "",
      onclick: () => filterTrialsByCluster(c.name),
    }, el("span", { class: "n" }, c.size), c.name)));

  appendMain(
    pageHead(run.label || `Run ${id.slice(0, 8)}`, [el("a", { href: "#/runs" }, "runs"), " / "], [
      run.status === "running" ? el("button", { class: "danger", onclick: async () => { await api(`/runs/${id}`, { method: "DELETE" }); toast("Cancel requested"); } }, "Cancel") : null,
      el("button", { onclick: () => (location.hash = `#/compare?a=${id}`) }, "⇄ Compare"),
    ]),
    el("div", { class: "muted", style: "margin:-10px 0 12px" },
      `${run.suite_name} · prompt v${run.prompt_version?.version_number}` +
      `${run.prompt_version?.label ? " (" + run.prompt_version.label + ")" : ""} · ` +
      `${run.prompt_version?.model_config?.model || ""} · k=${run.k} · `,
      statusBadge(run.status)),
    run.error ? el("div", { class: "card", style: "border-color:var(--fail);margin-bottom:12px" }, el("span", { class: "mono", style: "color:var(--fail)" }, run.error)) : null,
    progressWrap,
    kpis,
    m.pass_rate_ci_lo !== undefined ? el("div", { class: "card", style: "padding:12px 16px" },
      el("div", { class: "muted", style: "font-size:11px;text-transform:uppercase;letter-spacing:.8px" },
        `95% CI (${m.ci_method || "?"}): [${fmtPct(m.pass_rate_ci_lo)}, ${fmtPct(m.pass_rate_ci_hi)}] over ${m.n_cases} cases`),
      ciBar(+m.pass_rate_ci_lo, +m.pass_rate_ci_hi, run.pass_rate)) : null,
    (run.clusters || []).length ? el("div", {}, el("div", { class: "section-label" }, "Failure clusters"), clusters) : null,
    el("div", { class: "section-label", style: "display:flex;align-items:center;gap:10px" },
      "Results",
      el("span", { style: "margin-left:6px" },
        el("button", { class: "small", id: "mode-case", onclick: () => setResultsMode("case") }, "by case"),
        el("button", { class: "small", id: "mode-trial", style: "margin-left:4px", onclick: () => setResultsMode("trial") }, "by trial"))),
    el("div", { id: "trials-holder" }, el("div", { class: "loading" }, "Loading trials…")));

  const { trials } = await api(`/runs/${id}/trials`);
  window._trials = trials;
  setResultsMode(window._resultsMode || "case");
}

let _resultsMode = "case";
function setResultsMode(mode) {
  _resultsMode = window._resultsMode = mode;
  for (const m of ["case", "trial"]) {
    const btn = document.getElementById(`mode-${m}`);
    if (btn) btn.style.borderColor = m === mode ? "var(--accent)" : "var(--line)";
  }
  const trials = window._trials || [];
  if (mode === "case") renderCases(trials);
  else renderTrials(trials);
}

/* group a run's trials by test case, ordered by trial_index */
function groupByCase(trials) {
  const map = new Map();
  for (const t of trials) {
    if (!map.has(t.test_case_id)) {
      map.set(t.test_case_id, {
        case_id: t.test_case_id, label: t.case_label,
        inputs: t.case_inputs, expected: t.case_expected,
        source: t.case_source, trials: [],
      });
    }
    map.get(t.test_case_id).trials.push(t);
  }
  const groups = [...map.values()];
  groups.forEach((g) => g.trials.sort((a, b) => a.trial_index - b.trial_index));
  // worst cases first — that's what you came to diagnose
  const worst = (g) => g.trials.reduce((acc, t) =>
    acc + (t.status === "error" ? 2 : t.passed === false ? 1 : 0), 0);
  groups.sort((a, b) => worst(b) - worst(a));
  return groups;
}

function trialDot(t, onclick, big = false) {
  const cls = t.status === "error" ? "error" : t.passed === true ? "ok"
    : t.passed === false ? "fail" : "pending";
  return el("span", {
    class: `tdot ${cls}${big ? " big" : ""}`,
    title: `trial #${t.trial_index}: ${t.status === "error" ? "error" : t.passed === true ? "pass" : t.passed === false ? "fail" : "pending"}${t.score !== null ? ` · score ${(+t.score).toFixed(2)}` : ""}`,
    onclick,
  });
}

function renderCases(trials) {
  const holder = document.getElementById("trials-holder");
  if (!holder) return;
  const groups = groupByCase(trials);
  holder.innerHTML = "";
  holder.append(el("table", {},
    el("thead", {}, el("tr", {},
      el("th", {}, "test case"), el("th", {}, "trials"), el("th", {}, "case score"),
      el("th", {}, "failing checks"), el("th", {}, "cluster"))),
    el("tbody", {}, ...groups.map((g) => {
      const scores = g.trials.filter((t) => t.score !== null).map((t) => t.score);
      const mean = scores.length ? scores.reduce((a, b) => a + b, 0) / scores.length : null;
      const failCounts = {};
      for (const t of g.trials) {
        for (const gr of t.grader_results || []) {
          if (gr.passed === false || gr.status === "error") {
            failCounts[gr.check_id] = (failCounts[gr.check_id] || 0) + 1;
          }
        }
      }
      const clusters = [...new Set(g.trials.map((t) => t.cluster).filter(Boolean))];
      return el("tr", { class: "rowlink", onclick: () => openCase(g, 0) },
        el("td", { class: "mono" }, g.label || g.case_id.slice(0, 8)),
        el("td", {}, ...g.trials.map((t, i) => trialDot(t, (e) => { e.stopPropagation(); openCase(g, i); }))),
        el("td", {}, scoreBar(mean)),
        el("td", {}, ...Object.entries(failCounts).map(([cid, n]) =>
          el("span", { class: "chip" }, el("span", { class: "dot fail" }), `${cid}${n > 1 ? " ×" + n : ""}`)),
          Object.keys(failCounts).length ? "" : el("span", { class: "muted" }, "—")),
        el("td", { class: "muted" }, clusters.join(", ")));
    }))));
}

/* ── case examination drawer: inputs → per-trial verdicts → waterfall ── */
async function openCase(group, selectedIdx = 0) {
  const detailHolder = el("div", {});
  const chipRow = el("div", { class: "trial-chips" });

  const renderSelected = (idx) => {
    [...chipRow.children].forEach((c, i) =>
      c.classList.toggle("selected", i === idx));
    detailHolder.innerHTML = "";
    detailHolder.append(trialDetail(group.trials[idx]));
  };

  group.trials.forEach((t, i) => {
    const chip = el("button", { class: "trial-chip", onclick: () => renderSelected(i) },
      trialDot(t, null, true), `#${t.trial_index}`,
      el("span", { class: "muted mono", style: "font-size:10px" },
        t.score !== null && t.score !== undefined ? (+t.score).toFixed(2) : "—"));
    chipRow.append(chip);
  });

  const checks = window._checks || [];
  const sc = window._scoring || {};
  const scoringNote = sc.scoring === "weighted"
    ? `weighted mean of check scores must reach ${sc.pass_threshold ?? 1}`
    : "ALL checks must pass (strict AND)";

  const wrap = el("div", {},
    el("div", { class: "drawer-head" },
      el("h2", {}, group.label || `Case ${group.case_id.slice(0, 8)}`),
      group.source ? el("span", { class: "chip" }, group.source) : null,
      el("button", { class: "drawer-close", onclick: drawerClose }, "✕ close")),
    el("div", { class: "section-label" }, "Inputs (x)"),
    el("div", { class: "output-box", style: "max-height:120px" },
      JSON.stringify(group.inputs, null, 2)),
    el("div", { class: "section-label" }, "Reference answer (y)"),
    group.expected
      ? el("div", { class: "output-box", style: "max-height:100px" }, group.expected)
      : el("div", { class: "muted", style: "font-size:12.5px" },
          "No reference answer for this case — it is graded purely against the pass criteria below."),
    checks.length ? el("div", {},
      el("div", { class: "section-label" }, `Pass criteria — ${scoringNote}`),
      ...checks.map((c) => el("div", { class: "criterion" },
        el("span", { class: "crit-id mono" }, c.check_id),
        el("span", {}, expectationText(c)),
        c.weight !== 1 ? el("span", { class: "muted mono", style: "margin-left:auto;flex:none" }, `w=${c.weight}`) : null))) : null,
    el("div", { class: "section-label" }, `Trials (k=${group.trials.length}) — click to examine`),
    chipRow,
    detailHolder);
  drawerOpen(wrap);
  renderSelected(selectedIdx);
}

/* everything you need to diagnose ONE trial: verdict, per-check details,
   output, and the trace waterfall */
function trialDetail(t) {
  const traceHolder = el("div", {}, el("span", { class: "muted" }, "loading trace…"));
  api(`/runs/${t.run_id}/traces?trial_id=${t.id}`).then(({ spans }) => {
    traceHolder.innerHTML = "";
    traceHolder.append(spans.length ? waterfall(spans)
      : el("span", { class: "muted" }, "no spans"));
  });
  return el("div", {},
    el("div", { class: "muted mono", style: "font-size:12px;margin-bottom:6px;display:flex;gap:10px;align-items:center" },
      passDot(t), `seed ${t.seed ?? "—"}`, `score ${fmtNum(t.score, 2)}`,
      t.cluster ? el("span", { class: "chip" }, t.cluster) : ""),
    t.error ? el("div", {},
      el("div", { class: "section-label" }, "Infrastructure error (excluded from pass rate — A7)"),
      el("div", { class: "output-box", style: "color:var(--fail)" }, t.error)) : null,
    el("div", { class: "section-label" }, "Grader results — expected vs got"),
    ...(t.grader_results || []).map((g) => {
      const check = checkById(g.check_id);
      return el("div", { class: "gr-item" },
        el("div", { class: "top" },
          el("span", { class: `dot ${g.status !== "ok" ? (g.status === "error" ? "error" : "pending") : (g.passed ? "ok" : "fail")}` }),
          el("b", {}, g.check_id), el("span", { class: "muted" }, g.eval_type),
          el("span", { style: "margin-left:auto" }, scoreBar(g.score))),
        check ? el("div", { class: "detail expected-line" },
          el("b", {}, "expected: "), expectationText(check)) : null,
        el("div", { class: "detail" },
          el("b", { style: "color:var(--muted)" }, "got: "), g.detail || g.error || ""));
    }),
    el("div", { class: "section-label" }, "Model output"),
    el("div", { class: "output-box" }, t.output_text || "(no output)"),
    el("div", { class: "section-label" }, "Trace waterfall"),
    traceHolder);
}

function kpi(label, value, sub, cls = "") {
  return el("div", { class: `kpi ${cls}` },
    el("div", { class: "lbl" }, label),
    el("div", { class: "val" }, value),
    sub ? el("div", { class: "sub" }, sub) : null);
}

function renderTrials(trials, clusterFilter = null) {
  const holder = document.getElementById("trials-holder");
  if (!holder) return;
  const shown = clusterFilter ? trials.filter((t) => t.cluster === clusterFilter) : trials;
  holder.innerHTML = "";
  if (clusterFilter) {
    holder.append(el("div", { style: "margin-bottom:8px" },
      el("span", { class: "chip" }, `cluster: ${clusterFilter}`),
      el("button", { class: "small", style: "margin-left:8px", onclick: () => renderTrials(trials) }, "clear filter")));
  }
  holder.append(el("table", {},
    el("thead", {}, el("tr", {},
      el("th", {}, "case"), el("th", {}, "#"), el("th", {}, "verdict"),
      el("th", {}, "score"), el("th", {}, "checks"), el("th", {}, "cluster"))),
    el("tbody", {}, ...shown.map((t) => el("tr", { class: "rowlink", onclick: () => openTrial(t) },
      el("td", { class: "mono" }, t.case_label || t.test_case_id.slice(0, 8)),
      el("td", { class: "mono muted" }, t.trial_index),
      el("td", {}, passDot(t)),
      el("td", {}, scoreBar(t.score)),
      el("td", {}, ...(t.grader_results || []).map((g) =>
        el("span", { class: "chip", title: g.detail || g.error || "" },
          el("span", { class: `dot ${g.status !== "ok" ? (g.status === "error" ? "error" : "pending") : (g.passed ? "ok" : "fail")}` }),
          g.check_id))),
      el("td", { class: "muted" }, t.cluster || ""))))));
}
function filterTrialsByCluster(name) { renderTrials(window._trials || [], name); }

/* flat-view rows open the same case drawer, preselected on that trial */
function openTrial(t) {
  const group = groupByCase(window._trials || [t])
    .find((g) => g.case_id === t.test_case_id)
    || { case_id: t.test_case_id, label: t.case_label, inputs: t.case_inputs,
         expected: t.case_expected, source: t.case_source, trials: [t] };
  const idx = group.trials.findIndex((x) => x.id === t.id);
  openCase(group, Math.max(0, idx));
}

/* Langfuse-style waterfall: nested rows, timing bars, tokens + cost. */
function waterfall(spans) {
  const parse = (s) => new Date((s || "").replace(" ", "T") + "Z").getTime();
  const byId = Object.fromEntries(spans.map((s) => [s.id, s]));
  const depth = (s) => {
    let d = 0, p = s.parent_span_id;
    while (p && byId[p] && d < 12) { d++; p = byId[p].parent_span_id; }
    return d;
  };
  const t0 = Math.min(...spans.map((s) => parse(s.started_at)));
  const total = Math.max(50, ...spans.map((s) => parse(s.started_at) - t0 + (s.latency_ms || 0)));
  const fmtMs = (ms) => ms >= 1000 ? (ms / 1000).toFixed(2) + "s" : ms + "ms";

  const box = el("div", { class: "wf" });
  box.append(el("div", { class: "wf-scale" },
    el("span", {}, "0"), el("span", {}, fmtMs(Math.round(total / 2))), el("span", {}, fmtMs(Math.round(total)))));

  for (const sp of spans) {
    const type = sp.span_type || "llm";
    const left = ((parse(sp.started_at) - t0) / total) * 100;
    const width = Math.max(0.6, ((sp.latency_ms || 1) / total) * 100);
    const tokens = sp.prompt_tokens !== null && sp.prompt_tokens !== undefined
      ? `${sp.prompt_tokens}→${sp.completion_tokens ?? 0} tok · ` : "";
    const cost = sp.cost_usd ? ` · $${sp.cost_usd.toFixed(5)}` : "";
    const row = el("div", { class: "wf-row", title: `${sp.name} (${type}) — ${fmtMs(sp.latency_ms || 0)}` },
      el("span", { class: "wf-name", style: `padding-left:${depth(sp) * 14}px` },
        el("span", { class: `wf-type ${type}` }, type),
        el("span", {}, sp.name || sp.model || "?")),
      el("span", { class: "wf-track" },
        el("span", { class: `wf-bar ${sp.status === "ok" ? type : "err"}`, style: `left:${left}%;width:${width}%` })),
      el("span", { class: "wf-meta" }, `${tokens}${fmtMs(sp.latency_ms || 0)}${cost}`));
    const detail = el("pre", { class: "span-json hidden" }, "loading…");
    row.addEventListener("click", async () => {
      detail.classList.toggle("hidden");
      if (!detail.dataset.loaded) {
        const full = await api(`/spans/${sp.id}`);
        detail.textContent = JSON.stringify(
          { status: full.status, error: full.error, messages_in: full.messages_in, message_out: full.message_out }, null, 2);
        detail.dataset.loaded = "1";
      }
    });
    box.append(row, detail);
  }
  box.append(el("div", { class: "wf-legend" },
    el("span", {}, el("span", { class: "wf-type node" }, "node"), " graph/code step"),
    el("span", {}, el("span", { class: "wf-type tool" }, "tool"), " tool call"),
    el("span", {}, el("span", { class: "wf-type llm" }, "llm"), " model call"),
    el("span", {}, el("span", { class: "wf-type judge" }, "judge"), " grading call")));
  return box;
}

async function viewCompare(params) {
  const { runs } = await api("/runs");
  const done = runs.filter((r) => r.status === "done");
  const selA = el("select", {}, ...done.map((r) => el("option", { value: r.id, selected: params.get("a") === r.id ? "" : null }, optLabel(r))));
  const selB = el("select", {}, ...done.map((r, i) => el("option", { value: r.id, selected: params.get("b") === r.id || (!params.get("b") && i === 1) ? "" : null }, optLabel(r))));
  function optLabel(r) {
    const name = r.label ? r.label.slice(0, 48) : r.id.slice(0, 8);
    return `${name} · ${fmtPct(r.pass_rate)} · k=${r.k} · ${(r.started_at || "").slice(0, 16)}`;
  }
  const result = el("div", {});

  async function go() {
    result.innerHTML = "";
    try {
      const c = await api(`/compare?run_a=${selA.value}&run_b=${selB.value}`);
      const dir = c.delta > 0 ? "improved" : c.delta < 0 ? "regressed" : "unchanged";
      const cls = c.significant ? (c.delta > 0 ? "sig-up" : "sig-down") : "";
      result.append(
        el("div", { class: `verdict ${cls}` },
          el("div", { class: "headline" },
            c.significant
              ? `Significant: B ${dir} by ${(Math.abs(c.delta) * 100).toFixed(1)}pp`
              : `No significant difference (Δ ${(c.delta * 100).toFixed(1)}pp)`),
          el("div", { class: "mono-line" },
            `paired over ${c.n_shared} shared cases · Δ 95% CI [${(c.ci_lo * 100).toFixed(1)}, ${(c.ci_hi * 100).toFixed(1)}]pp` +
            (c.p_value !== null ? ` · McNemar p=${c.p_value.toExponential(2)}` : " · bootstrap CI criterion")),
          el("div", { class: "mono-line" }, c.method),
          ...(c.warnings || []).map((w) => el("div", { class: "mono-line", style: "color:var(--warn)" }, "⚠ " + w))),
        el("div", { class: "kpis", style: "margin-top:14px" },
          kpi("run A", fmtPct(c.run_a.pass_rate), fmtSE(c.run_a.pass_rate_se)),
          kpi("run B", fmtPct(c.run_b.pass_rate), fmtSE(c.run_b.pass_rate_se)),
          kpi("Δ (B−A)", (c.delta > 0 ? "+" : "") + (c.delta * 100).toFixed(1) + "pp", "case-paired", c.significant ? (c.delta > 0 ? "good" : "bad") : "")));
    } catch (e) { result.append(el("div", { class: "empty" }, e.message)); }
  }

  $main.innerHTML = "";
  $main.append(pageHead("Compare runs"),
    el("div", { class: "muted", style: "margin:-8px 0 14px" },
      "Paired at case level (axiom A9): resamples cases, never trials. McNemar on discordant pairs for binary scores; bootstrap CI otherwise."),
    el("div", { class: "form-row" },
      el("label", { class: "f" }, "run A (baseline)", selA),
      el("label", { class: "f" }, "run B (candidate)", selB),
      el("button", { class: "primary", onclick: go }, "Compare")),
    result);
  if (done.length >= 2) go();
}

async function viewSynth(params) {
  const { suites } = await api("/overview");
  const sel = el("select", {}, ...suites.map((s) =>
    el("option", { value: s.id, selected: params.get("suite") === s.id ? "" : null }, s.name)));
  const nInput = el("input", { type: "number", value: "16", min: "4", max: "200", style: "width:70px" });
  const holder = el("div", {});

  async function generate() {
    holder.innerHTML = "";
    holder.append(el("div", { class: "loading" }, "Planning → executing → filtering…"));
    try {
      const { batch_id } = await api("/synth", {
        method: "POST",
        body: JSON.stringify({ suite_id: sel.value, target_n: +nInput.value }),
      });
      let batch;
      for (let i = 0; i < 120; i++) {
        await new Promise((r) => setTimeout(r, 700));
        batch = await api(`/synth/${batch_id}`);
        if (batch.status === "done" || batch.status === "failed") break;
      }
      renderBatch(batch);
    } catch (e) { holder.innerHTML = ""; holder.append(el("div", { class: "empty" }, e.message)); }
  }

  function renderBatch(batch) {
    holder.innerHTML = "";
    if (batch.status === "failed") { holder.append(el("div", { class: "empty" }, "Batch failed: " + batch.error)); return; }
    const live = batch.candidates.filter((c) => ["auto_accepted", "review_queue"].includes(c.status));
    const dropped = batch.candidates.filter((c) => c.status === "dropped");
    const selected = new Set(live.filter((c) => c.status === "auto_accepted").map((c) => c.id));
    const countLabel = el("span", { class: "muted" });
    const update = () => { countLabel.textContent = `${selected.size} selected`; };
    update();
    holder.append(
      el("div", { class: "section-label" },
        `Plan → ${batch.plan.map((p) => `${p.variant_type}×${p.count}`).join(" · ")}`),
      el("div", { style: "display:flex;gap:10px;align-items:center;margin-bottom:10px" },
        el("button", {
          class: "primary", onclick: async () => {
            const r = await api(`/synth/${batch.id}/review`, {
              method: "POST", body: JSON.stringify({ accept: [...selected] }),
            });
            toast(`Added ${r.added_cases} cases to the suite`);
            location.hash = `#/suite/${batch.suite_id}`;
          },
        }, "Add selected to suite"), countLabel,
        el("span", { class: "muted" }, `· ${dropped.length} dropped by filters`)),
      el("table", {},
        el("thead", {}, el("tr", {},
          el("th", {}, ""), el("th", {}, "variant"), el("th", {}, "inputs (x)"),
          el("th", {}, "reference (y)"), el("th", {}, "confidence"), el("th", {}, "gate"))),
        el("tbody", {},
          ...live.map((c) => {
            const cb = el("input", { type: "checkbox" });
            cb.checked = selected.has(c.id);
            cb.addEventListener("change", () => { cb.checked ? selected.add(c.id) : selected.delete(c.id); update(); });
            return el("tr", {},
              el("td", {}, cb),
              el("td", {}, el("span", { class: "chip" }, c.variant_type)),
              el("td", { class: "mono", style: "max-width:360px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap" }, JSON.stringify(c.inputs)),
              el("td", { class: "muted", style: "max-width:240px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap" }, c.expected_output || "—"),
              el("td", {}, scoreBar(c.confidence)),
              el("td", {}, el("span", { class: "chip" },
                el("span", { class: `dot ${c.status === "auto_accepted" ? "ok" : "pending"}` }),
                c.status === "auto_accepted" ? "auto ≥0.6" : "review")));
          }),
          ...dropped.map((c) => el("tr", { style: "opacity:.45" },
            el("td", {}, "✕"),
            el("td", {}, el("span", { class: "chip" }, c.variant_type)),
            el("td", { class: "mono", style: "max-width:360px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap" }, JSON.stringify(c.inputs)),
            el("td", { class: "muted" }, "—"),
            el("td", { class: "muted" }, "—"),
            el("td", { class: "muted" }, c.drop_reason))))));
  }

  $main.innerHTML = "";
  $main.append(pageHead("Synthetic test generation"),
    el("div", { class: "muted", style: "margin:-8px 0 14px" },
      "Plan-and-Act: a planner proposes variant types, an executor writes (x, y) pairs, then filters run — schema → dedup → faithfulness judge → diversity. Executor/judge must differ from the model under eval (leakage rule §8.1)."),
    el("div", { class: "form-row" },
      el("label", { class: "f" }, "suite", sel),
      el("label", { class: "f" }, "target n", nInput),
      el("button", { class: "primary", onclick: generate }, "✦ Generate")),
    holder);
}

async function viewReview() {
  const { pending } = await api("/review-queue");
  $main.innerHTML = "";
  $main.append(pageHead("Human review queue"),
    el("div", { class: "muted", style: "margin:-8px 0 14px" },
      "Judge escape-hatch results land here (never coerced to 0.5 — axiom: nothing is invented). Your verdict performs the one permitted mutation: pending_human → ok."));
  if (!pending.length) { $main.append(el("div", { class: "empty" }, "Queue is empty — nothing pending.")); return; }
  for (const p of pending) {
    const score = el("input", { type: "number", value: "0.5", min: "0", max: "1", step: "0.1", style: "width:70px" });
    const note = el("input", { type: "text", placeholder: "note (optional)", style: "flex:1" });
    const submit = async (passed) => {
      try {
        await api(`/review-queue/${p.grader_result_id}`, {
          method: "POST",
          body: JSON.stringify({ passed, score: passed ? Math.max(0.7, +score.value) : Math.min(0.3, +score.value), note: note.value }),
        });
        toast("Review submitted"); viewReview();
      } catch (e) { toast(e.message, true); }
    };
    $main.append(el("div", { class: "card", style: "margin-bottom:12px" },
      el("div", { class: "card-title" },
        el("span", { class: "chip" }, el("span", { class: "dot pending" }), p.eval_type),
        el("span", { class: "muted mono" }, `run ${p.run_id.slice(0, 8)}`),
        el("a", { href: `#/run/${p.run_id}`, style: "margin-left:auto;color:var(--accent)" }, "open run")),
      el("div", { class: "muted", style: "font-size:12px;margin-bottom:8px" }, p.detail || ""),
      el("div", { class: "output-box", style: "max-height:140px" }, p.output_text || "(no output)"),
      el("div", { style: "display:flex;gap:8px;margin-top:10px;align-items:center" },
        el("button", { class: "ok", onclick: () => submit(true) }, "✓ Pass"),
        el("button", { class: "danger", onclick: () => submit(false) }, "✕ Fail"),
        el("label", { class: "f" }, "score", score), note)));
  }
}

async function viewPrompts() {
  const { prompts } = await api("/prompts");
  $main.innerHTML = "";
  $main.append(pageHead("Prompts"));
  for (const p of prompts) {
    $main.append(el("div", { class: "card", style: "margin-bottom:14px" },
      el("div", { class: "card-title" }, el("h3", {}, p.name)),
      el("table", {},
        el("thead", {}, el("tr", {}, el("th", {}, "v"), el("th", {}, "label"), el("th", {}, "model"),
          el("th", {}, "last pass rate"), el("th", {}, "system prompt"), el("th", {}, ""))),
        el("tbody", {}, ...p.versions.map((v) => el("tr", {},
          el("td", { class: "mono" }, `v${v.version_number}${v.is_main_head ? " ★" : ""}`),
          el("td", {}, v.label || "—"),
          el("td", { class: "mono" }, v.model_config?.model || "—"),
          el("td", { class: "mono" }, v.last_pass_rate !== null ? `${fmtPct(v.last_pass_rate)} ${fmtSE(v.last_pass_rate_se)}` : "—"),
          el("td", { class: "muted", style: "max-width:380px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap" }, v.system_text),
          el("td", {}, v.is_main_head ? el("span", { class: "badge capability" }, "main") :
            el("button", { class: "small", onclick: async () => { await api(`/prompt-versions/${v.id}/promote`, { method: "POST" }); toast("Promoted to main"); viewPrompts(); } }, "promote"))))))));
  }
  if (!prompts.length) $main.append(el("div", { class: "empty" }, "No prompts yet."));
}

/* ── router ────────────────────────────────────────────────── */
async function updateReviewBadge() {
  try {
    const { pending } = await api("/review-queue");
    const b = document.getElementById("review-badge");
    b.textContent = pending.length;
    b.classList.toggle("hidden", pending.length === 0);
  } catch {}
}

async function route() {
  drawerClose();
  const hash = location.hash || "#/overview";
  const [path, query] = hash.slice(2).split("?");
  const params = new URLSearchParams(query || "");
  const seg = path.split("/");
  document.querySelectorAll("nav a").forEach((a) =>
    a.classList.toggle("active", a.dataset.nav === seg[0] || (seg[0] === "suite" && a.dataset.nav === "overview") || (seg[0] === "run" && a.dataset.nav === "runs")));
  $main.innerHTML = "";
  $main.append(el("div", { class: "loading" }, "Loading…"));
  try {
    if (seg[0] === "overview" || seg[0] === "") await viewOverview();
    else if (seg[0] === "suite") await viewSuite(seg[1]);
    else if (seg[0] === "runs") await viewRuns();
    else if (seg[0] === "run") await viewRun(seg[1]);
    else if (seg[0] === "compare") await viewCompare(params);
    else if (seg[0] === "synth") await viewSynth(params);
    else if (seg[0] === "review") await viewReview();
    else if (seg[0] === "prompts") await viewPrompts();
    else await viewOverview();
  } catch (e) {
    $main.innerHTML = "";
    $main.append(el("div", { class: "empty" }, "Error: " + e.message));
  }
  updateReviewBadge();
}
window.addEventListener("hashchange", route);
api("/health").then((h) => { document.getElementById("version").textContent = "v" + h.version; });
route();
