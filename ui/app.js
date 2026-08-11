/*
 * TrendSense AI — front-end logic.
 * Wires the UI to the real API (docs/03-app-flow.md §5). No framework, no
 * build step (docs/04-uiux-design-brief.md Decision U-1). The honesty rules
 * (docs/01-prd.md §5.2 / docs/02-trd.md §8) are enforced here in how a
 * response is rendered — an ungrounded result never looks like a low score.
 *
 * API base resolution: same host as the UI, port 8000, unless the page was
 * served with an explicit ?api= override. This keeps `docker compose up`
 * working with zero config while allowing a custom backend during dev.
 */
(function () {
  "use strict";

  const params = new URLSearchParams(location.search);
  const API = (params.get("api") || `${location.protocol}//${location.hostname}:8000`).replace(/\/$/, "");

  const $ = (sel) => document.querySelector(sel);
  const $$ = (sel) => Array.from(document.querySelectorAll(sel));

  let tags = ["suspense", "indie"];
  let lastPredictInput = null;
  let pollTimer = null;
  let connErrors = 0;

  // ---------------- API helpers ----------------
  async function api(path, opts) {
    const resp = await fetch(API + path, opts);
    connErrors = 0;
    $("#conn-error").classList.remove("show");
    return resp;
  }

  function onConnError() {
    connErrors += 1;
    if (connErrors >= 2) $("#conn-error").classList.add("show");
  }

  // ---------------- View routing ----------------
  function showView(name) {
    $$(".view").forEach((v) => v.classList.toggle("active", v.id === `view-${name}`));
    $$(".nav-item[data-view]").forEach((b) => b.classList.toggle("active", b.dataset.view === name));
    if (name === "archive") loadModels();
  }

  $$("[data-view]").forEach((el) =>
    el.addEventListener("click", (e) => {
      e.preventDefault();
      showView(el.dataset.view);
    })
  );

  // ---------------- Health / ribbon ----------------
  async function refreshHealth() {
    try {
      const resp = await api("/health");
      const h = await resp.json();
      renderRibbon(h);
      if (h.status === "ok") await refreshMetrics();
      else renderDashboardBlocked(h);
      updatePredictAvailability(h.status === "ok");
    } catch (e) {
      onConnError();
      renderRibbon(null);
      updatePredictAvailability(false);
    }
  }

  function renderRibbon(h) {
    const dot = $("#ribbon-dot"), label = $("#ribbon-label");
    if (!h) {
      dot.className = "dot bad"; label.textContent = "Cannot reach API";
      return;
    }
    if (h.status === "ok") {
      dot.className = "dot ok"; label.textContent = `Ready · model ${modelName(h.model_version)}`;
    } else if (h.reason === "no_model_loaded") {
      dot.className = "dot grey"; label.textContent = "No model trained yet";
    } else if (h.reason === "metrics_below_gate") {
      dot.className = "dot warn"; label.textContent = "Last run below quality bar";
    } else {
      dot.className = "dot bad"; label.textContent = `Degraded · ${h.reason || "unknown"}`;
    }
  }

  function modelName(v) { return v == null ? "—" : `v${v}`; }

  async function refreshMetrics() {
    try {
      const resp = await api("/metrics");
      if (!resp.ok) return;
      const m = await resp.json();
      const t = m.metrics.test_metrics;
      const base = m.metrics.positive_rate.test;
      $("#ribbon-model").textContent = modelName(m.model_version);
      $("#ribbon-prauc").textContent = t.pr_auc.toFixed(2);
      $("#ribbon-rocauc").textContent = t.roc_auc.toFixed(2);
      $("#ribbon-base").textContent = (base * 100).toFixed(1) + "%";
      renderDashboard(m);
      populateVocab(m.known_genres, m.known_languages);
    } catch (e) { /* ribbon already reflects connection state */ }
  }

  // ---------------- Dashboard ----------------
  function renderDashboard(m) {
    const t = m.metrics.test_metrics;
    const base = m.metrics.positive_rate.test;
    const lift = base > 0 ? (t.pr_auc / base) : 0;

    const hero = $("#dash-hero");
    hero.className = "score-card state-above";
    $("#dash-score").innerHTML = `${(t.roc_auc * 100).toFixed(0)}<span class="pct">%</span>`;
    $("#dash-verdict").textContent = "Model ready — evaluated honestly";
    $("#dash-verdict").style.color = "var(--ok)";
    $("#dash-sub").innerHTML =
      `ROC-AUC on held-out test. PR-AUC is <b>${lift.toFixed(1)}×</b> the ${(base * 100).toFixed(1)}% base rate — the model has learned a real pattern, not the majority class.`;

    const balThr = m.metrics.balanced_accuracy_threshold;
    const balAtOwnThr = m.metrics.test_metrics_at_balanced_accuracy_threshold
      ? m.metrics.test_metrics_at_balanced_accuracy_threshold.balanced_accuracy
      : null;

    const metrics = [
      { label: "PR-AUC", value: t.pr_auc.toFixed(3), accent: true, compare: `base ${(base * 100).toFixed(1)}%` },
      { label: "ROC-AUC", value: t.roc_auc.toFixed(3), compare: "imbalance-robust" },
      { label: "Precision", value: t.precision.toFixed(2), compare: `@ thr ${m.metrics.threshold.toFixed(2)}` },
      { label: "Recall", value: t.recall.toFixed(2), compare: "" },
      { label: "F1", value: t.f1.toFixed(2), compare: "" },
      { label: "Brier", value: t.brier_score.toFixed(3), compare: "lower better" },
      { label: "Raw accuracy", value: t.accuracy.toFixed(3), compare: "inflated — see note ↓" },
      balAtOwnThr != null
        ? { label: "Balanced accuracy", value: balAtOwnThr.toFixed(3), compare: balThr != null ? `@ its own thr ${balThr.toFixed(2)}` : "" }
        : { label: "Balanced accuracy", value: t.balanced_accuracy.toFixed(3), compare: `@ thr ${m.metrics.threshold.toFixed(2)}` },
    ];
    $("#dash-metrics").innerHTML = metrics.map((x) =>
      `<div class="metric-tile"><div class="label">${x.label}</div><div class="value${x.accent ? " accent" : ""}">${x.value}</div><div class="compare">${x.compare}</div></div>`
    ).join("");
  }

  function renderDashboardBlocked(h) {
    const hero = $("#dash-hero");
    hero.className = "score-card";
    $("#dash-score").textContent = "—";
    if (h.reason === "no_model_loaded") {
      $("#dash-verdict").textContent = "No model trained yet";
      $("#dash-sub").innerHTML = `Head to the <a data-view="train">Train</a> tab and upload a labelled CSV to get started.`;
    } else if (h.reason === "metrics_below_gate") {
      $("#dash-verdict").textContent = "Last run did not meet the quality bar";
      $("#dash-sub").textContent = "The last training run completed but its metrics were too weak to promote. The previous model (if any) is still being served.";
    } else {
      $("#dash-verdict").textContent = "Model unavailable";
      $("#dash-sub").textContent = `Reason: ${h.reason || "unknown"}.`;
    }
    $("#dash-verdict").style.color = "var(--text)";
    $("#dash-metrics").innerHTML = `<div class="placeholder" style="grid-column:1/-1;">No held-out metrics until a model is promoted.</div>`;
    // re-bind the injected data-view link
    $$("#dash-sub [data-view]").forEach((el) => el.addEventListener("click", (e) => { e.preventDefault(); showView(el.dataset.view); }));
  }

  // ---------------- Vocab (datalists) ----------------
  function populateVocab(genres, langs) {
    if (genres) $("#genre-list").innerHTML = genres.map((g) => `<option value="${escapeHtml(g)}">`).join("");
    if (langs) $("#lang-list").innerHTML = langs.map((l) => `<option value="${escapeHtml(l)}">`).join("");
  }

  // ---------------- Tags input ----------------
  function renderTags() {
    $("#tag-chips").innerHTML = tags.map((t, i) =>
      `<span class="chip">${escapeHtml(t)}<button type="button" aria-label="Remove ${escapeHtml(t)}" data-tag="${i}">×</button></span>`
    ).join("");
    $$("#tag-chips button").forEach((b) => b.addEventListener("click", () => { tags.splice(+b.dataset.tag, 1); renderTags(); updatePreview(); }));
    updatePreview();
  }
  $("#f-tags").addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === ",") {
      e.preventDefault();
      const v = e.target.value.trim().replace(/,$/, "");
      if (v && !tags.includes(v)) { tags.push(v); renderTags(); }
      e.target.value = "";
    }
  });

  // ---------------- Predict ----------------
  function buildPayload() {
    const dt = $("#f-time").value;
    const iso = dt ? new Date(dt).toISOString() : "";
    return {
      title: $("#f-title").value.trim(),
      genre: $("#f-genre").value.trim(),
      duration_minutes: Number($("#f-duration").value),
      upload_time: iso.replace(".000Z", "Z"),
      language: $("#f-language").value.trim(),
      tags: tags.slice(),
    };
  }

  function updatePreview() {
    $("#preview-json").textContent = JSON.stringify(buildPayload(), null, 2);
  }
  ["#f-title", "#f-genre", "#f-duration", "#f-time", "#f-language"].forEach((s) =>
    $(s).addEventListener("input", updatePreview)
  );

  function clearFieldErrors() { $$(".field-error").forEach((e) => (e.textContent = "")); }

  $("#predict-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    clearFieldErrors();
    const btn = $("#btn-predict");
    btn.disabled = true;
    btn.innerHTML = `<span class="spinner"></span> Scoring…`;
    try {
      const payload = buildPayload();
      lastPredictInput = payload;
      const resp = await api("/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await resp.json();
      if (resp.status === 422 && data.fields) {
        for (const [field, msg] of Object.entries(data.fields)) {
          const el = $(`.field-error[data-error="${field}"]`);
          if (el) el.textContent = msg;
        }
      } else {
        renderScore(data);
      }
    } catch (err) {
      onConnError();
    } finally {
      btn.disabled = false;
      btn.innerHTML = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 2l2 6h6l-5 4 2 6-5-4-5 4 2-6-5-4h6z"/></svg> Score content`;
    }
  });

  function renderScore(d) {
    const card = $("#score-card");
    const p = d.trending_probability;
    const thr = d.threshold;
    const grounded = d.grounded;

    let state, verdict;
    if (!grounded) { state = "state-ungrounded"; verdict = "NOT ENOUGH SIGNAL"; }
    else if (p >= thr) { state = "state-above"; verdict = "LIKELY TO TREND"; }
    else { state = "state-below"; verdict = "UNLIKELY TO TREND"; }
    card.className = "score-card " + state;

    const num = $("#s-number");
    num.className = "score-number" + (grounded ? "" : " approx");
    num.textContent = p.toFixed(2);

    $("#s-verdict").textContent = verdict;
    $("#s-sub").textContent = grounded
      ? ""
      : (d.detail || "The model does not have enough in-distribution signal to commit to a score.");

    // probability bar
    const bar = $("#s-bar");
    bar.style.display = "block";
    $("#s-fill").style.width = Math.round(p * 100) + "%";
    if (thr != null) { $("#s-thr").style.left = Math.round(thr * 100) + "%"; $("#s-thr").style.display = "block"; }
    else $("#s-thr").style.display = "none";

    // meta line
    const groundedTxt = grounded
      ? `<span class="grounded-yes">grounded ✓</span>`
      : `<span class="grounded-no">uncommitted estimate</span>`;
    $("#s-meta").innerHTML = `${groundedTxt} · model ${escapeHtml(d.model_version || "—")}`;

    // because
    const because = $("#s-because");
    if (grounded && d.top_features && d.top_features.length) {
      because.innerHTML = `<span class="because-label">Because</span>` +
        d.top_features.map((f) => `<span class="feature-chip">${escapeHtml(f)}</span>`).join("");
    } else {
      because.innerHTML = "";
    }

    $("#btn-see-evidence").style.display = grounded || d.ungrounded_reason === "unseen_categories" || d.neighbour_summary ? "block" : "none";
  }

  $("#btn-see-evidence").addEventListener("click", () => { loadSimilar(); showView("similar"); });

  $("#btn-reset").addEventListener("click", () => {
    $("#f-title").value = "Midnight Run";
    $("#f-genre").value = "Thriller";
    $("#f-language").value = "en";
    $("#f-duration").value = 24;
    $("#f-time").value = "2026-08-06T18:30";
    tags = ["suspense", "indie"];
    renderTags();
    clearFieldErrors();
  });

  function updatePredictAvailability(ready) {
    const btn = $("#btn-predict");
    const hint = $("#predict-blocked-hint");
    btn.disabled = !ready;
    if (!ready) {
      hint.style.display = "block";
      hint.textContent = "No model is loaded yet — train one on the Train tab before scoring.";
    } else {
      hint.style.display = "none";
    }
  }

  // ---------------- Similar / Evidence ----------------
  async function loadSimilar() {
    if (!lastPredictInput) return;
    const q = new URLSearchParams({
      title: lastPredictInput.title,
      genre: lastPredictInput.genre,
      language: lastPredictInput.language,
      tags: lastPredictInput.tags.join(","),
      duration_minutes: lastPredictInput.duration_minutes,
      k: "10",
    });
    try {
      const resp = await api("/similar?" + q.toString());
      if (!resp.ok) { $("#evidence-head").textContent = "No model available to compute similarity."; $("#neighbours").innerHTML = ""; return; }
      const d = await resp.json();
      renderNeighbours(d);
    } catch (e) { onConnError(); }
  }

  function renderNeighbours(d) {
    if (!d.neighbours.length || d.max_similarity < 0.1) {
      $("#evidence-head").innerHTML = `Nothing in the training set is much like this — which is why the model abstains.`;
      $("#neighbours").innerHTML = "";
      return;
    }
    const rate = (d.neighbour_trending_rate * 100).toFixed(0);
    $("#evidence-head").innerHTML =
      `<b>${rate}%</b> of the ${d.neighbours.length} most similar training items trended · closest match <b>${d.max_similarity.toFixed(2)}</b>`;
    $("#neighbours").innerHTML = d.neighbours.map((n) => `
      <div class="neighbour">
        <div class="n-title" title="${escapeHtml(n.title)}">${escapeHtml(n.title)}<span class="sim-val">${n.similarity.toFixed(2)}</span></div>
        <div class="n-meta">${escapeHtml(n.genre || "—")} · ${escapeHtml(n.language || "—")}</div>
        <span class="badge ${n.trended ? "trended" : "not-trended"}"><span class="b-dot"></span>${n.trended ? "trended" : "did not trend"}</span>
      </div>`).join("");
  }

  // ---------------- Archive / models ----------------
  async function loadModels() {
    try {
      const resp = await api("/models");
      const models = await resp.json();
      const body = $("#models-body");
      if (!models.length) {
        body.innerHTML = `<tr><td colspan="7"><div class="empty">No models trained yet.</div></td></tr>`;
        return;
      }
      body.innerHTML = models.map((m) => `
        <tr>
          <td><b>v${m.version}</b></td>
          <td style="font-family:var(--font-mono);font-size:12px;color:var(--text-dim);">${escapeHtml(m.feature_set || "—")}</td>
          <td>${m.test_roc_auc != null ? m.test_roc_auc.toFixed(3) : "—"}</td>
          <td>${m.test_pr_auc != null ? m.test_pr_auc.toFixed(3) : "—"}</td>
          <td style="color:var(--text-dim);font-size:13px;">${fmtDate(m.created_at)}</td>
          <td>${m.is_current
            ? `<span class="pill current"><span class="pill-dot" style="background:var(--primary);"></span>current</span>`
            : m.promoted
              ? `<span class="pill"><span class="pill-dot" style="background:var(--ok);"></span>promoted</span>`
              : `<span class="pill"><span class="pill-dot" style="background:var(--warn);"></span>below bar</span>`}</td>
          <td>${m.is_current ? "" : `<button class="btn btn-ghost" style="min-height:32px;padding:0 12px;font-size:13px;" data-promote="${m.version}">Promote</button>`}</td>
        </tr>`).join("");
      $$("[data-promote]").forEach((b) => b.addEventListener("click", () => promote(b.dataset.promote)));
    } catch (e) { onConnError(); }
  }

  async function promote(version) {
    try {
      await api(`/models/${version}/promote`, { method: "POST" });
      await loadModels();
      await refreshHealth();
    } catch (e) { onConnError(); }
  }

  $("#btn-refresh-models").addEventListener("click", loadModels);

  // ---------------- Train ----------------
  let selectedFile = null;
  const dz = $("#dropzone"), fileInput = $("#file-input");

  dz.addEventListener("click", () => fileInput.click());
  dz.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); fileInput.click(); } });
  dz.addEventListener("dragover", (e) => { e.preventDefault(); dz.classList.add("drag"); });
  dz.addEventListener("dragleave", () => dz.classList.remove("drag"));
  dz.addEventListener("drop", (e) => {
    e.preventDefault(); dz.classList.remove("drag");
    if (e.dataTransfer.files.length) setFile(e.dataTransfer.files[0]);
  });
  fileInput.addEventListener("change", () => { if (fileInput.files.length) setFile(fileInput.files[0]); });

  function setFile(f) {
    selectedFile = f;
    $("#file-name").textContent = f.name;
    $("#btn-train").disabled = false;
  }

  $("#btn-train").addEventListener("click", async () => {
    if (!selectedFile) return;
    const btn = $("#btn-train");
    btn.disabled = true;
    $("#train-banner-slot").innerHTML = "";
    $("#row-errors").style.display = "none";
    const form = new FormData();
    form.append("file", selectedFile);
    try {
      const resp = await api("/train", { method: "POST", body: form });
      const data = await resp.json();
      if (resp.status === 409) {
        banner("warn", `A training job (${data.job_id}) is already running. Wait for it to finish.`);
        btn.disabled = false;
        return;
      }
      if (!resp.ok) {
        banner("bad", `Upload rejected: ${data.error || "unknown error"}${data.detail ? " — " + data.detail : ""}`);
        btn.disabled = false;
        return;
      }
      $("#progress-wrap").style.display = "block";
      $("#progress-bar").value = 0;
      $("#progress-phase").textContent = "queued…";
      $("#progress-count").textContent = `0 / ${data.rows_received}`;
      pollStatus(data.job_id, data.rows_received);
    } catch (e) {
      onConnError();
      btn.disabled = false;
    }
  });

  function pollStatus(jobId, total) {
    if (pollTimer) clearTimeout(pollTimer);
    let interval = 750;
    const tick = async () => {
      try {
        const resp = await api(`/status?job_id=${jobId}`);
        const s = await resp.json();
        const done = s.rows_processed + s.rows_failed;
        const denom = s.rows_total || total || 1;
        const pct = Math.min(100, Math.round((done / denom) * 100));
        $("#progress-bar").value = pct;
        $("#progress-bar").setAttribute("aria-valuetext", `${done} of ${denom} rows`);
        $("#progress-phase").textContent = s.phase || s.status;
        $("#progress-count").textContent = `${done} / ${denom}${s.rows_failed ? ` · ${s.rows_failed} failed` : ""}`;

        if (s.status === "complete") {
          $("#progress-bar").value = 100;
          onTrainDone(s);
          return;
        }
        if (s.status === "failed") {
          onTrainFailed(s);
          return;
        }
        interval = Math.min(interval + 100, 3000);
        pollTimer = setTimeout(tick, interval);
      } catch (e) {
        onConnError();
        pollTimer = setTimeout(tick, 2000);
      }
    };
    tick();
  }

  function onTrainDone(s) {
    $("#btn-train").disabled = false;
    if (s.promoted) {
      banner("ok", `Model v${s.model_version} trained and promoted. It's now serving predictions.`);
    } else {
      banner("warn", `Model v${s.model_version} trained, but its metrics were below the quality bar — the previous model keeps serving. Reason: ${s.reason || "metrics_below_gate"}.`);
    }
    showRowErrors(s);
    refreshHealth();
    loadModels();
  }

  function onTrainFailed(s) {
    $("#btn-train").disabled = false;
    if (s.reason === "denylisted_columns_present") {
      const detail = s.row_error_sample && s.row_error_sample[0] ? s.row_error_sample[0].raw_excerpt : "";
      banner("bad", `Training rejected: this CSV contains columns that would leak the answer or don't exist for a brand-new upload (e.g. view counts, ratings). ${detail}`);
    } else {
      banner("bad", `Training failed: ${s.reason || "unknown"}. ${s.rows_processed} rows processed, ${s.rows_failed} failed.`);
    }
    showRowErrors(s);
  }

  function showRowErrors(s) {
    if (s.row_error_sample && s.row_error_sample.length) {
      $("#row-errors").style.display = "block";
      $("#row-errors-summary").textContent = s.reason === "denylisted_columns_present"
        ? "▸ show rejected-column detail"
        : `▸ ${s.rows_failed} row(s) failed — show reasons`;
      $("#row-errors-list").innerHTML = s.row_error_sample.map((e) =>
        `<li>${e.row_index >= 0 ? `row ${e.row_index}: ` : ""}${escapeHtml(e.reason)}${e.raw_excerpt ? ` — <span style="color:var(--text-faint);">${escapeHtml(e.raw_excerpt)}</span>` : ""}</li>`
      ).join("");
    }
  }

  function banner(kind, msg) {
    const icon = kind === "ok"
      ? `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M20 6L9 17l-5-5"/></svg>`
      : `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="9"/><path d="M12 8v5M12 16h.01"/></svg>`;
    $("#train-banner-slot").innerHTML = `<div class="banner ${kind}">${icon}<span>${escapeHtml(msg)}</span></div>`;
  }

  // ---------------- utils ----------------
  function escapeHtml(s) {
    return String(s == null ? "" : s).replace(/[&<>"']/g, (c) =>
      ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  }
  function fmtDate(iso) {
    try { return new Date(iso).toLocaleDateString(undefined, { month: "short", day: "numeric", year: "numeric" }); }
    catch { return iso; }
  }

  // ---------------- init ----------------
  renderTags();
  updatePreview();
  refreshHealth();
  setInterval(refreshHealth, 8000);
})();
