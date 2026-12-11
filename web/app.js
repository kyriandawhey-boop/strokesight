(function () {
  const $ = (s) => document.querySelector(s);
  const fileInput = $("#file");
  const drop = $("#drop");
  const btn = $("#analyze-btn");
  const err = $("#form-error");
  let file = null;
  let polling = null;
  let currentJob = null;
  let currentFile = null;

  const C = {
    s1: "#257de0", s2: "#f47230", s3: "#00b894", ref: "#8a93a3",
    drive: "#ff963c", rec: "#3ca0eb", good: "#0aac23", warn: "#fbb315", bad: "#dc3c3d",
  };
  const fmt = (v, d = 0) => (v == null || !isFinite(v) ? "–" : Number(v).toFixed(d));
  const pace = (s) => {
    if (!s || !isFinite(s)) return "–";
    const m = Math.floor(s / 60), r = s - m * 60;
    return `${m}:${r.toFixed(1).padStart(4, "0")}`;
  };

  const REDUCED = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const heroRower = document.getElementById("hero-rower");
  if (heroRower && window.Rower) Rower.mount(heroRower, { H: 1.83, rate: 26, drivePct: 33.3, dark: true, ariaLabel: "Animated rower showing the ideal stroke" });

  // Count a number up from 0 (respects reduced motion).
  function countUp(node, to, decimals, ms) {
    if (REDUCED || to == null || !isFinite(to)) { node.textContent = fmt(to, decimals); return; }
    const t0 = performance.now();
    const step = (t) => {
      const k = Math.min(1, (t - t0) / (ms || 900));
      const e = 1 - Math.pow(1 - k, 3);
      node.textContent = fmt(to * e, decimals);
      if (k < 1) requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  }

  // ---------- File selection ----------
  function setFile(f) {
    file = f;
    if (!f) return;
    drop.classList.add("has-file");
    $("#drop-title").textContent = f.name;
    $("#drop-sub").textContent = `${(f.size / 1048576).toFixed(1)} MB · ready to analyze`;
    btn.disabled = false;
    err.hidden = true;
  }
  fileInput.addEventListener("change", () => setFile(fileInput.files[0]));
  ["dragenter", "dragover"].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.add("drag"); }));
  ["dragleave", "drop"].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.remove("drag"); }));
  drop.addEventListener("drop", e => { if (e.dataTransfer.files[0]) setFile(e.dataTransfer.files[0]); });

  $("#upload-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!file) return;
    const h = +$("#height").value, d = +$("#drag").value;
    if (!(h >= 120 && h <= 230)) return showError("Enter a height between 120 and 230 cm.");
    if (!(d >= 60 && d <= 250)) return showError("Enter a drag factor between 60 and 250.");
    const fd = new FormData();
    fd.append("file", file);
    fd.append("height_cm", h);
    fd.append("drag_factor", d);
    currentFile = file.name;
    startProgress("Uploading video…");
    uploadWithProgress(fd);
  });

  function uploadWithProgress(fd) {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", "/api/analyze");
    xhr.upload.onprogress = (e) => { if (e.lengthComputable) setProgress("Uploading", e.loaded / e.total); };
    xhr.onload = () => {
      let body = {};
      try { body = JSON.parse(xhr.responseText); } catch (_) {}
      if (xhr.status >= 300) return fail(body.detail || `Upload failed (${xhr.status})`);
      poll(body.job_id);
    };
    xhr.onerror = () => fail("Upload failed. Check your connection and try again.");
    xhr.send(fd);
  }

  document.querySelectorAll("[data-demo]").forEach(b => b.addEventListener("click", async () => {
    document.getElementById("analyze").scrollIntoView({ behavior: "smooth" });
    currentFile = b.dataset.demo === "good" ? "Demo: clean stroke" : "Demo: common faults";
    startProgress("Running demo analysis…");
    try {
      const r = await fetch("/api/demo", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ preset: b.dataset.demo }) });
      const j = await r.json();
      if (!r.ok) throw new Error(j.detail || "Demo failed");
      poll(j.job_id);
    } catch (e) { fail(e.message); }
  }));

  // Deep link: /?demo=good or /?demo=needs-work runs a demo straight away.
  const qDemo = new URLSearchParams(location.search).get("demo");
  if (qDemo) {
    const b = document.querySelector(`[data-demo="${CSS.escape(qDemo)}"]`);
    if (b) setTimeout(() => b.click(), 50);
  }

  function showError(msg) { err.textContent = msg; err.hidden = false; }

  // ---------- Progress ----------
  const STAGES = ["Uploading", "Detecting body keypoints", "Calibrating camera & body", "Segmenting strokes & fitting force model", "Scoring against the ideal stroke", "Rendering annotated video"];
  const WEIGHTS = [0.08, 0.55, 0.03, 0.06, 0.02, 0.26];
  function startProgress(title) {
    clearInterval(polling);
    $("#progress").hidden = false;
    $("#progress-title").textContent = title;
    btn.disabled = true;
    err.hidden = true;
    const ul = $("#stage-list");
    ul.innerHTML = "";
    STAGES.forEach(s => { const li = document.createElement("li"); li.textContent = s; ul.appendChild(li); });
    setProgress("Uploading", 0);
  }
  function setProgress(stage, frac) {
    const k = Math.max(0, STAGES.indexOf(stage));
    let total = 0;
    for (let i = 0; i < k; i++) total += WEIGHTS[i];
    total += WEIGHTS[k] * Math.min(1, frac || 0);
    const pct = Math.round(100 * total);
    $("#bar-fill").style.width = pct + "%";
    $("#progress-pct").textContent = pct + "%";
    document.querySelectorAll("#stage-list li").forEach((li, i) => {
      li.className = i < k ? "done" : i === k ? "active" : "";
    });
  }
  function fail(msg) {
    clearInterval(polling);
    $("#progress-title").textContent = "Analysis stopped";
    showError(msg);
    btn.disabled = !file;
  }
  function poll(id) {
    $("#progress-title").textContent = "Analyzing…";
    polling = setInterval(async () => {
      try {
        const r = await fetch(`/api/jobs/${id}`);
        const j = await r.json();
        if (j.status === "error") return fail(j.error);
        if (j.stage) setProgress(j.stage, j.stage_progress);
        if (j.status === "done" && j.result) {
          clearInterval(polling);
          setProgress("Rendering annotated video", 1);
          $("#progress-title").textContent = "Done";
          btn.disabled = !file;
          renderResults(id, j.result);
        }
      } catch (e) { /* keep polling through blips */ }
    }, 700);
  }

  // ---------- Results ----------
  function statusEl(status) {
    const map = { good: ["✓", "On target"], fair: ["!", "Close"], poor: ["✕", "Work on it"], missing: ["–", "Not measured"] };
    const [icon, label] = map[status] || map.missing;
    const s = document.createElement("span");
    s.className = "status " + status;
    const i = document.createElement("i"); i.textContent = icon; s.appendChild(i);
    s.appendChild(document.createTextNode(label));
    return s;
  }

  function renderResults(id, R, refresh) {
    const sec = $("#results");
    sec.hidden = false;
    const sum = R.summary, sc = R.score, typ = R.typical;
    const lab = (l) => (R.pm5 && R.pm5.curve ? l.replace("(est.)", "(PM5)") : l);
    $("#results-title").textContent = R.source === "synthetic" ? "Demo rower · typical stroke report" : "Typical stroke report";
    $("#results-sub").textContent = `${sum.strokes_used} of ${sum.strokes_detected} strokes used (outliers removed) · ${fmt(R.video.duration_s, 1)} s of video at ${fmt(R.video.fps)} fps`;
    $("#download-json").href = `/api/jobs/${id}/report.json`;
    currentJob = id;
    currentFile = currentFile || (R.source === "synthetic" ? "Demo rower" : "Video");
    const url = new URL(location.href);
    url.searchParams.delete("demo");
    url.searchParams.set("job", id);
    history.replaceState(null, "", url.toString());
    renderQuality(R.quality);
    saveHistory(id, R);

    // Score ring
    const s = sc.overall || 0;
    const col = s >= 80 ? C.good : s >= 60 ? C.warn : C.bad;
    const circ = 2 * Math.PI * 78;
    $("#score-ring").innerHTML = `<svg viewBox="0 0 180 180"><circle cx="90" cy="90" r="78" fill="none" stroke="#eef2f7" stroke-width="14"/><circle cx="90" cy="90" r="78" fill="none" stroke="${col}" stroke-width="14" stroke-linecap="round" stroke-dasharray="${circ}" stroke-dashoffset="${circ}" class="ring-arc"/></svg><div class="ring-label"><b>0</b><span>out of 100</span><em></em></div>`;
    $("#score-ring em").textContent = sc.grade;
    const arc = $("#score-ring .ring-arc");
    requestAnimationFrame(() => requestAnimationFrame(() => arc.setAttribute("stroke-dashoffset", circ * (1 - s / 100))));
    countUp($("#score-ring b"), s, 0, 1100);

    const cl = $("#cat-list"); cl.innerHTML = "";
    sc.categories.forEach(c => {
      const row = document.createElement("div"); row.className = "cat";
      const lab = document.createElement("span"); lab.textContent = c.label; row.appendChild(lab);
      const tr = document.createElement("div"); tr.className = "cat-track";
      const fi = document.createElement("div"); fi.className = "cat-fill";
      const v = c.score == null ? 0 : c.score;
      fi.style.width = "0%";
      requestAnimationFrame(() => requestAnimationFrame(() => { fi.style.width = v + "%"; }));
      fi.style.background = v >= 80 ? C.good : v >= 60 ? C.warn : C.bad;
      tr.appendChild(fi); row.appendChild(tr);
      const b = document.createElement("b"); b.textContent = fmt(c.score); row.appendChild(b);
      cl.appendChild(row);
    });

    // Stat tiles
    const pmP = R.pm5 && R.pm5.pm5_power_w != null, pmF = R.pm5 && R.pm5.curve;
    const stats = [
      ["Stroke rate", fmt(sum.stroke_rate, 1), "strokes / min"],
      ["Ratio", "1 : " + fmt(sum.ratio, 1), `drive ${fmt(sum.drive_time, 2)} s · rec ${fmt(sum.recovery_time, 2)} s`],
      ["Stroke length", fmt(sum.stroke_length, 2) + " m", "handle travel"],
      [pmP ? "Power" : "Est. power", fmt(sum.power_w) + " W", pmP ? "from your PM5" : "flywheel energy balance"],
      [pmP ? "Pace" : "Est. pace", pace(sum.pace_500m_s), "per 500 m"],
      [pmF ? "Peak force" : "Est. peak force", fmt(sum.peak_force) + " N", pmF ? "from your PM5" : `peak handle ${fmt(sum.peak_handle_speed, 2)} m/s`],
    ];
    const sg = $("#stat-grid"); sg.innerHTML = "";
    stats.forEach(([a, b, c], k) => {
      const d = document.createElement("div"); d.className = "stat stat-in"; d.style.setProperty("--i", k);
      const s1 = document.createElement("span"); s1.textContent = a;
      const s2 = document.createElement("b"); s2.textContent = b;
      const s3 = document.createElement("small"); s3.textContent = c;
      d.append(s1, s2, s3); sg.appendChild(d);
    });

    // Video
    const v = $("#video");
    if (R.annotated_video) { v.src = `/api/jobs/${id}/video?ts=${Date.now()}`; v.parentElement.hidden = false; }

    // Stroke replay
    renderReplay(R);

    // Priorities
    const pr = $("#priorities"); pr.innerHTML = "";
    const items = sc.feedback.priorities;
    if (!items.length) {
      const d = document.createElement("div"); d.className = "empty-ok";
      d.textContent = "No major faults found. Your typical stroke is inside the ideal range on every measured point. Keep it consistent as the rate goes up.";
      pr.appendChild(d);
    }
    items.forEach((f, i) => {
      const d = document.createElement("div"); d.className = "prio " + f.severity;
      const top = document.createElement("div"); top.className = "prio-top";
      const h = document.createElement("h4"); h.textContent = `${i + 1}. ${lab(f.title)}`;
      const meta = document.createElement("span"); meta.className = "meta"; meta.textContent = `You ${f.value} · ideal ${f.ideal}`;
      top.append(h, meta);
      const p = document.createElement("p"); p.textContent = f.message;
      const dr = document.createElement("div"); dr.className = "drill";
      const b = document.createElement("b"); b.textContent = "Drill: ";
      dr.append(b, document.createTextNode(f.drill));
      d.append(top, p, dr);
      pr.appendChild(d);
    });
    const st = $("#strengths"); st.innerHTML = "";
    if (sc.feedback.strengths.length) {
      const h = document.createElement("h4"); h.textContent = "What you're doing well";
      const chips = document.createElement("div"); chips.className = "chips";
      sc.feedback.strengths.forEach(x => { const c = document.createElement("span"); c.className = "chip"; c.textContent = `✓ ${lab(x.title)} (${x.value})`; chips.appendChild(c); });
      st.append(h, chips);
    }

    const xs = Array.from({ length: 101 }, (_, i) => i);

    // Force curve
    renderForce(R);
    renderPm5Compare(R);

    // Sequencing
    if (typ.legs_v) {
      Charts.lineChart($("#chart-seq"), {
        x: xs, xDomain: [0, 100], xLabel: "Drive (%)", yLabel: "Speed (m/s)",
        xFmt: v => v + "%", xTipFmt: v => `${v}% of drive`, yFmt: v => v.toFixed(1), yTipFmt: v => v.toFixed(2) + " m/s",
        series: [
          { name: "Legs (seat)", y: typ.legs_v.mean, color: C.s1, width: 2.2 },
          { name: "Back (swing)", y: typ.trunk_v.mean, color: C.s2, width: 2.2 },
          { name: "Arms (draw)", y: typ.arms_v.mean, color: C.s3, width: 2.2 },
        ],
      });
    }

    // Trunk angle over cycle
    if (typ.trunk_cycle) {
      const m = R.score.metrics.reduce((a, r) => (a[r.key] = r, a), {});
      const dp = (typ.metrics.drive_pct || 33);
      const cIdeal = m.catch_trunk_deg, fIdeal = m.finish_trunk_deg;
      Charts.lineChart($("#chart-trunk"), {
        x: xs, xDomain: [0, 100], xLabel: "Stroke cycle (%), catch to catch", yLabel: "Trunk angle (°)",
        xFmt: v => v + "%", xTipFmt: v => `${v}% of cycle${v <= dp ? " · drive" : " · recovery"}`, yFmt: v => Math.round(v) + "°", yTipFmt: v => v.toFixed(1) + "°",
        vbands: [{ x0: 0, x1: dp, color: C.drive, opacity: 0.07 }, { x0: dp, x1: 100, color: C.rec, opacity: 0.06 }],
        hbands: [
          { y0: cIdeal.ideal_lo, y1: cIdeal.ideal_hi, x0: 0, x1: 12, color: C.good, opacity: 0.18, legend: "Ideal catch / finish range" },
          { y0: cIdeal.ideal_lo, y1: cIdeal.ideal_hi, x0: 88, x1: 100, color: C.good, opacity: 0.18 },
          { y0: fIdeal.ideal_lo, y1: fIdeal.ideal_hi, x0: dp - 6, x1: dp + 6, color: C.good, opacity: 0.18 },
        ],
        series: [{ name: "You", y: typ.trunk_cycle.mean, color: C.s1, width: 2.5, band: { lo: typ.trunk_cycle.mean.map((v, i) => v - typ.trunk_cycle.sd[i]), hi: typ.trunk_cycle.mean.map((v, i) => v + typ.trunk_cycle.sd[i]) } }],
      });
    }

    // Rhythm
    const rb = R.ideal.ratio_band;
    const dpct = 100 / (1 + (sum.ratio || 1));
    const idealPct = 100 / (1 + (rb.lo + rb.hi) / 2);
    $("#rhythm").innerHTML = "";
    const bar = document.createElement("div"); bar.className = "rhythm-bar";
    const d1 = document.createElement("div"); d1.style.width = dpct + "%"; d1.style.background = C.drive; d1.textContent = `Drive ${fmt(sum.drive_time, 2)} s`;
    const d2 = document.createElement("div"); d2.style.width = (100 - dpct) + "%"; d2.style.background = C.rec; d2.textContent = `Recovery ${fmt(sum.recovery_time, 2)} s`;
    bar.append(d1, d2);
    const beat = document.createElement("i"); beat.className = "rhythm-beat"; bar.appendChild(beat);
    const period = (sum.drive_time || 0) + (sum.recovery_time || 0);
    if (!REDUCED && period > 0 && beat.animate) {
      beat.animate([{ left: "0%" }, { left: dpct + "%", offset: sum.drive_time / period }, { left: "100%" }],
        { duration: period * 1000, iterations: Infinity, easing: "linear" });
    } else beat.hidden = true;
    const meta = document.createElement("div"); meta.className = "rhythm-meta";
    const a = document.createElement("span"); a.textContent = `Your ratio 1 : ${fmt(sum.ratio, 2)} at ${fmt(sum.stroke_rate, 1)} spm`;
    const b = document.createElement("span"); b.textContent = `Target 1 : ${fmt(rb.lo, 1)} to ${fmt(rb.hi, 1)} (drive ≈ ${fmt(idealPct)}% of stroke)`;
    meta.append(a, b);
    $("#rhythm").append(bar, meta);

    const se = R.series;
    const segs = [];
    let start = 0;
    for (let i = 1; i <= se.phase.length; i++) {
      if (i === se.phase.length || se.phase[i] !== se.phase[start]) {
        if (se.phase[start]) segs.push({ i0: Math.max(0, start - 1), i1: i - 1 + (i < se.phase.length ? 1 : 0), color: se.phase[start] === 1 ? C.drive : C.rec });
        start = i;
      }
    }
    Charts.lineChart($("#chart-timeline"), {
      x: se.t, legend: false, yLabel: "Handle (m)",
      xFmt: v => v + "s", xTipFmt: v => v.toFixed(1) + " s", yFmt: v => v.toFixed(1), yTipFmt: v => v.toFixed(2) + " m",
      series: [{ name: "Handle position", y: se.handle_x, color: "#c5ccd8", width: 2, segments: segs }],
    });

    // Metric table
    const mt = $("#metric-table"); mt.innerHTML = "";
    const thead = document.createElement("thead");
    thead.innerHTML = "<tr><th>Metric</th><th>You</th><th>Ideal</th><th>Score</th><th>Status</th></tr>";
    mt.appendChild(thead);
    const tb = document.createElement("tbody");
    const catLabel = Object.fromEntries(sc.categories.map(c => [c.key, c.label]));
    let lastCat = null;
    sc.metrics.forEach(r => {
      if (r.category !== lastCat) {
        const g = document.createElement("tr"); g.className = "group";
        const td = document.createElement("td"); td.colSpan = 5; td.textContent = catLabel[r.category] || r.category;
        g.appendChild(td); tb.appendChild(g); lastCat = r.category;
      }
      const tr = document.createElement("tr");
      [lab(r.label), r.display, r.ideal, r.score == null ? "–" : fmt(r.score)].forEach(t => { const td = document.createElement("td"); td.textContent = t; tr.appendChild(td); });
      const td = document.createElement("td"); td.appendChild(statusEl(r.status)); tr.appendChild(td);
      tb.appendChild(tr);
    });
    mt.appendChild(tb);

    // Stroke table
    const stt = $("#stroke-table"); stt.innerHTML = "";
    const th2 = document.createElement("thead");
    th2.innerHTML = "<tr><th>#</th><th>Rate</th><th>Drive</th><th>Recovery</th><th>Ratio</th><th>Length</th><th>Catch°</th><th>Finish°</th></tr>";
    stt.appendChild(th2);
    const tb2 = document.createElement("tbody");
    R.strokes.forEach(s => {
      const tr = document.createElement("tr");
      if (s.outlier) { tr.className = "outlier"; tr.title = "Excluded from the typical stroke as an outlier"; }
      [s.index, fmt(s.rate, 1), fmt(s.drive_time, 2) + "s", fmt(s.recovery_time, 2) + "s", "1:" + fmt(s.ratio, 1), fmt(s.length, 2) + "m", fmt(s.catch_trunk), fmt(s.finish_trunk)]
        .forEach(t => { const td = document.createElement("td"); td.textContent = t; tr.appendChild(td); });
      tb2.appendChild(tr);
    });
    stt.appendChild(tb2);

    // Calibration
    const cal = R.calibration;
    const kv = [
      ["Body side tracked", cal.side === "left" ? "Left (facing camera)" : "Right (facing camera)"],
      ["Tracking confidence", fmt(100 * cal.confidence) + "%"],
      ["Camera tilt corrected", fmt(cal.rail_angle_deg, 1) + "°"],
      ["Off-square correction", cal.x_foreshortening < 1 ? `×${fmt(1 / cal.x_foreshortening, 2)} horizontal` : "None needed"],
      ["Scale", `${fmt(cal.m_per_px * 1000, 2)} mm / px (${cal.method})`],
      ["Drag factor", fmt(R.settings.drag_factor)],
      ["Force fit error", typ.force ? `${fmt(typ.force.fit_rms_mm, 1)} mm RMS` : "–"],
      ["Power cross-check", typ.force && typ.force.magnitude_check ? typ.force.magnitude_check : "–"],
      ["Hands tracked (drive)", typ.handle_tracked_pct != null ? fmt(typ.handle_tracked_pct) + "% of samples" : "–"],
    ];
    const dl = $("#calib"); dl.innerHTML = "";
    kv.forEach(([k, v]) => { const dt = document.createElement("dt"); dt.textContent = k; const dd = document.createElement("dd"); dd.textContent = v; dl.append(dt, dd); });
    (cal.notes || []).forEach(n => { const dt = document.createElement("dt"); dt.textContent = "Note"; const dd = document.createElement("dd"); dd.textContent = n; dl.append(dt, dd); });

    if (!refresh) sec.scrollIntoView({ behavior: "smooth" });
  }

  // ---------- Stroke replay ----------
  function renderReplay(R) {
    const box = $("#replay"), card = box.closest(".card");
    const typ = R.typical || {};
    if (!window.Rower || !typ.seat_cycle || !typ.handle_cycle || !typ.trunk_cycle) { card.hidden = true; return; }
    card.hidden = false;
    Rower.mount(box, {
      H: (R.settings && R.settings.rower_height_m) || 1.8,
      cycle: { seat: typ.seat_cycle.mean, trunk: typ.trunk_cycle.mean, handle: typ.handle_cycle.mean },
      drivePct: (typ.metrics && typ.metrics.drive_pct) || 33,
      rate: R.summary.stroke_rate || 24,
      ghost: true, controls: true, readouts: true,
      ariaLabel: "Animated replay of your typical stroke",
    });
  }

  // ---------- Force curve (+ PM5) ----------
  function renderForce(R) {
    const typ = R.typical, xs = Array.from({ length: 101 }, (_, i) => i);
    const pm = R.pm5 && R.pm5.curve ? R.pm5 : null;
    const q = $("#force-quality");
    $("#force-title").textContent = pm ? "Force curve: PM5 vs video estimate vs ideal" : "Force curve (estimated) vs ideal";
    q.className = "badge" + (pm ? " badge-pm5" : "");
    $("#chart-force").innerHTML = "";
    if (!typ.force && !pm) { $("#chart-force").textContent = "Force curve could not be estimated for this clip."; return; }
    const f = typ.force;
    q.textContent = pm ? `Measured by PM5 · ${pm.strokes_used} strokes` : `Fit quality: ${f.quality}`;
    const series = [];
    const main = pm ? pm.curve : f.curve;
    const peak = Math.max(...main);
    const ideal = R.ideal.force_template.map(v => v * peak);
    series.push({ name: "Ideal shape (scaled to your peak)", y: ideal, color: C.ref, dash: true });
    if (pm) {
      series.push({ name: "PM5 (measured)", y: pm.curve, color: C.s3, width: 2.5, area: true, band: { lo: pm.curve.map((v, i) => Math.max(0, v - pm.sd[i])), hi: pm.curve.map((v, i) => v + pm.sd[i]) } });
      if (f) series.push({ name: "Video estimate", y: f.curve, color: C.s1, width: 2 });
    } else {
      series.push({ name: "You (estimated)", y: f.curve, color: C.s1, width: 2.5, area: true, band: { lo: f.curve.map((v, i) => Math.max(0, v - f.sd[i])), hi: f.curve.map((v, i) => v + f.sd[i]) } });
    }
    Charts.lineChart($("#chart-force"), {
      x: xs, xDomain: [0, 100], xLabel: "Drive (% of handle travel)", yLabel: "Force (N)", yZero: true,
      xFmt: v => v + "%", xTipFmt: v => `${v}% of drive`, yFmt: v => Math.round(v), yTipFmt: v => Math.round(v) + " N",
      series,
      markers: [{ x: xs[main.indexOf(peak)], y: peak, color: pm ? C.s3 : C.s1, label: `Peak ${Math.round(peak)} N` }],
    });
    $("#force-note").textContent = pm
      ? "Green is the force your PM5 measured (average of your strokes, ±1 SD band). Blue is what the video model estimated for the same piece. Shape metrics in your score now use the PM5 curve."
      : "Handle force from catch to finish, fitted to your handle's motion with an erg physics model. Power comes from an energy balance on the flywheel and is the most reliable number here; peak force is typically within ±20%, and fine shape detail needs PM5 data.";
  }

  function renderPm5Compare(R) {
    const box = $("#pm5-compare"), pm = R.pm5;
    $("#pm5-remove").hidden = !pm;
    $("#pm5-error").hidden = true;
    box.innerHTML = "";
    if (!pm) { box.hidden = true; return; }
    const ve = pm.video_estimate || {};
    const tiles = [];
    if (pm.metrics) {
      tiles.push(["Peak force", `${fmt(pm.metrics.peak_force)} N`, `video est. ${fmt(ve.peak_force)} N (${pm.video_peak_error_pct > 0 ? "+" : ""}${fmt(pm.video_peak_error_pct)}%)`]);
      tiles.push(["Peak position", `${fmt(pm.metrics.peak_position_pct)}%`, `video est. ${fmt(ve.peak_position_pct)}%`]);
      tiles.push(["Curve fullness", `${fmt(pm.metrics.force_ratio_pct)}%`, `video est. ${fmt(ve.force_ratio_pct)}%`]);
    }
    if (pm.pm5_power_w != null) tiles.push(["Power", `${fmt(pm.pm5_power_w)} W`, `video est. ${fmt(ve.power_w)} W (${pm.video_power_error_pct > 0 ? "+" : ""}${fmt(pm.video_power_error_pct)}%)`]);
    if (pm.pm5_stroke_rate != null) tiles.push(["PM5 rate", `${fmt(pm.pm5_stroke_rate, 1)} spm`, `video ${fmt(ve.stroke_rate, 1)} spm`]);
    tiles.forEach(([a, b, c]) => {
      const d = document.createElement("div");
      const s1 = document.createElement("span"); s1.textContent = a;
      const s2 = document.createElement("b"); s2.textContent = b;
      const s3 = document.createElement("small"); s3.textContent = c;
      d.append(s1, s2, s3); box.appendChild(d);
    });
    box.hidden = !tiles.length;
  }

  $("#pm5-file").addEventListener("change", async () => {
    const f = $("#pm5-file").files[0];
    if (!f || !currentJob) return;
    const fd = new FormData();
    fd.append("file", f);
    fd.append("units", $("#pm5-units").value);
    $("#pm5-error").hidden = true;
    try {
      const r = await fetch(`/api/jobs/${currentJob}/pm5`, { method: "POST", body: fd });
      const j = await r.json();
      if (!r.ok) throw new Error(j.detail || "Couldn't read that PM5 file.");
      renderResults(currentJob, j.result, true);
    } catch (e) {
      $("#pm5-error").textContent = e.message; $("#pm5-error").hidden = false;
    } finally { $("#pm5-file").value = ""; }
  });
  $("#pm5-remove").addEventListener("click", async () => {
    if (!currentJob) return;
    const r = await fetch(`/api/jobs/${currentJob}/pm5`, { method: "DELETE" });
    const j = await r.json();
    if (r.ok) renderResults(currentJob, j.result, true);
  });

  // ---------- Tracking quality ----------
  function renderQuality(q) {
    const card = $("#quality-card");
    if (!q) { card.hidden = true; return; }
    card.hidden = false;
    const g = $("#quality-grade");
    g.textContent = q.grade; g.className = "quality-grade g-" + q.grade;
    g.title = `Tracking score ${fmt(q.score)} / 100`;
    $("#quality-summary").textContent = q.summary;
    const cov = $("#coverage"); cov.innerHTML = "";
    const names = { shoulder: "Shoulders", elbow: "Elbows", hands: "Hands", hip: "Hips", knee: "Knees", ankle: "Ankles" };
    Object.entries(q.coverage_pct || {}).forEach(([k, v]) => {
      const s = document.createElement("span"); if (v < 85) s.className = "low";
      s.append(document.createTextNode(`${names[k] || k} `));
      const b = document.createElement("b"); b.textContent = fmt(v) + "%"; s.appendChild(b);
      cov.appendChild(s);
    });
    const ul = $("#quality-issues"); ul.innerHTML = "";
    (q.issues || []).forEach(i => {
      const li = document.createElement("li"); li.className = i.severity;
      const b = document.createElement("b"); b.textContent = i.title;
      const s = document.createElement("span"); s.textContent = i.fix;
      li.append(b, s); ul.appendChild(li);
    });
  }

  // ---------- History (this browser only) ----------
  const HKEY = "strokesight.history.v1";
  function loadHistory() { try { return JSON.parse(localStorage.getItem(HKEY)) || []; } catch (_) { return []; } }
  function saveHistory(id, R) {
    const h = loadHistory().filter(x => x.id !== id);
    const prev = loadHistory().find(x => x.id === id);
    h.unshift({
      id, name: (prev && prev.name) || currentFile, when: (prev && prev.when) || Date.now(),
      score: R.score.overall, rate: R.summary.stroke_rate, power: R.summary.power_w, grade: R.quality ? R.quality.grade : null,
      demo: R.source === "synthetic",
    });
    try { localStorage.setItem(HKEY, JSON.stringify(h.slice(0, 30))); } catch (_) {}
    renderHistory();
  }
  function renderHistory() {
    const h = loadHistory();
    $("#history").hidden = !h.length;
    const ul = $("#history-list"); ul.innerHTML = "";
    h.forEach(x => {
      const li = document.createElement("li");
      const a = document.createElement("a"); a.href = `?job=${encodeURIComponent(x.id)}`;
      a.addEventListener("click", e => { e.preventDefault(); openJob(x.id); });
      const n = document.createElement("span"); n.className = "h-name"; n.textContent = x.name;
      const d = document.createElement("span"); d.className = "h-date"; d.textContent = new Date(x.when).toLocaleDateString(undefined, { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" });
      const m = document.createElement("span"); m.className = "h-meta"; m.textContent = `${fmt(x.rate, 1)} spm · ${fmt(x.power)} W${x.grade ? " · tracking " + x.grade : ""}`;
      const s = document.createElement("span"); s.className = "h-score"; s.textContent = fmt(x.score);
      a.append(n, d, m, s); li.appendChild(a); ul.appendChild(li);
    });
    const real = h.filter(x => !x.demo && x.score != null).reverse();
    const tr = $("#history-trend"); tr.innerHTML = "";
    if (real.length >= 2) {
      tr.classList.add("chart", "chart-sm");
      Charts.lineChart(tr, {
        x: real.map((_, i) => i + 1), legend: false, yLabel: "Score", yDomain: [0, 100],
        xFmt: v => "#" + v, xTipFmt: v => `Session ${v}`, yFmt: v => Math.round(v), yTipFmt: v => Math.round(v) + " / 100",
        series: [{ name: "Score", y: real.map(x => x.score), color: C.s1, width: 2.2 }],
      });
    } else tr.className = "history-trend";
  }
  $("#history-clear").addEventListener("click", () => { localStorage.removeItem(HKEY); renderHistory(); });

  async function openJob(id) {
    try {
      const r = await fetch(`/api/jobs/${encodeURIComponent(id)}`);
      if (!r.ok) throw new Error("That analysis is no longer on the server.");
      const j = await r.json();
      if (j.status === "done" && j.result) {
        const h = loadHistory().find(x => x.id === id);
        currentFile = h ? h.name : null;
        renderResults(id, j.result);
      }
      else if (j.status === "error") showError(j.error);
      else { startProgress("Analyzing…"); poll(id); }
    } catch (e) {
      showError(e.message);
      document.getElementById("analyze").scrollIntoView();
    }
  }

  $("#copy-link").addEventListener("click", async () => {
    try { await navigator.clipboard.writeText(location.href); $("#copy-link").textContent = "Link copied"; }
    catch (_) { $("#copy-link").textContent = "Copy failed"; }
    setTimeout(() => { $("#copy-link").textContent = "Copy link"; }, 1800);
  });
  $("#print-report").addEventListener("click", () => window.print());

  renderHistory();
  const qJob = new URLSearchParams(location.search).get("job");
  if (qJob && !qDemo) openJob(qJob);
})();
