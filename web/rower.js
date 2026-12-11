/* Animated side-view rower on an erg, driven by a stroke cycle.
 *
 * Rower.mount(container, opts) draws a stick figure whose seat position, trunk
 * angle and handle position follow `opts.cycle` (101 samples, catch to catch,
 * metres, origin at the feet, +x toward the flywheel). Legs and arms are solved
 * with two-link inverse kinematics from segment lengths scaled to the rower's
 * height (Winter's proportions), so real analysis data and the ideal model use
 * the same body. No dependencies.
 */
(function () {
  const NS = "http://www.w3.org/2000/svg";
  // Segment lengths as a fraction of standing height (Winter).
  const SEG = { shank: 0.246, thigh: 0.245, trunk: 0.288, upper: 0.186, fore: 0.196, head: 0.05 };
  const HIP_Y = 0.06, HANDLE_Y = 0.25;       // in body heights, above the ankle
  const C = { drive: "#ff963c", rec: "#3ca0eb", body: "#1f7ae0", ghost: "#8a93a3" };
  const reduced = () => window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  const smooth = (a, b, x) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };

  /** The ideal stroke as a cycle: legs, then back, then arms on the drive; reversed on the recovery. */
  function idealCycle(H, drivePct) {
    const dp = drivePct || 33;
    const seatCatch = -0.20 * H, seatFinish = -0.475 * H;
    const tCatch = 25, tFinish = -14;
    const reachCatch = 0.33 * H, reachFinish = 0.10 * H;
    const seat = [], trunk = [], handle = [];
    for (let i = 0; i <= 100; i++) {
      let legs, tr, ar;
      if (i <= dp) {
        const u = i / dp;
        legs = smooth(0, 0.62, u); tr = smooth(0.22, 0.82, u); ar = smooth(0.55, 1, u);
      } else {
        const v = (i - dp) / (100 - dp);
        ar = 1 - smooth(0, 0.3, v); tr = 1 - smooth(0.12, 0.5, v); legs = 1 - smooth(0.38, 1, v);
      }
      const s = seatCatch + (seatFinish - seatCatch) * legs;
      const t = tCatch + (tFinish - tCatch) * tr;
      const sh = s + SEG.trunk * H * Math.sin(t * Math.PI / 180);
      seat.push(s); trunk.push(t); handle.push(sh + reachCatch + (reachFinish - reachCatch) * ar);
    }
    return { seat, trunk, handle };
  }

  // Two-link IK: joint between base B and target T. pick(a, b) chooses between the two solutions.
  function ik(B, T, a, b, pick) {
    const dx = T[0] - B[0], dy = T[1] - B[1];
    const d = Math.min(a + b - 1e-4, Math.max(Math.abs(a - b) + 1e-4, Math.hypot(dx, dy)));
    const phi = Math.atan2(dy, dx);
    const al = Math.acos(Math.min(1, Math.max(-1, (a * a + d * d - b * b) / (2 * a * d))));
    const j1 = [B[0] + a * Math.cos(phi + al), B[1] + a * Math.sin(phi + al)];
    const j2 = [B[0] + a * Math.cos(phi - al), B[1] + a * Math.sin(phi - al)];
    return pick(j1, j2);
  }

  /** Body pose (in body heights) at cycle index i (fractional). */
  function pose(cyc, H, i) {
    const n = cyc.seat.length - 1;
    const k = Math.max(0, Math.min(n, i)), k0 = Math.floor(k), k1 = Math.min(n, k0 + 1), f = k - k0;
    const lerp = (arr) => (arr[k0] + (arr[k1] - arr[k0]) * f) / H;
    const seat = lerp(cyc.seat), handleX = lerp(cyc.handle);
    const tDeg = (cyc.trunk[k0] + (cyc.trunk[k1] - cyc.trunk[k0]) * f);
    const t = tDeg * Math.PI / 180;
    const ankle = [0, 0], hip = [seat, HIP_Y];
    const knee = ik(ankle, hip, SEG.shank, SEG.thigh, (a, b) => (a[1] > b[1] ? a : b));
    const sh = [hip[0] + SEG.trunk * Math.sin(t), hip[1] + SEG.trunk * Math.cos(t)];
    const hand = [handleX, HANDLE_Y];
    const elbow = ik(sh, hand, SEG.upper, SEG.fore, (a, b) => (a[1] < b[1] ? a : b));
    const head = [sh[0] + 0.095 * Math.sin(t), sh[1] + 0.095 * Math.cos(t)];
    return { ankle, knee, hip, sh, elbow, hand, head, trunkDeg: tDeg };
  }

  function el(name, attrs, parent) {
    const e = document.createElementNS(NS, name);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  }
  const P = (p) => `${p[0].toFixed(4)},${(-p[1]).toFixed(4)}`;

  function drawErg(svg, dark) {
    const ink = dark ? "rgba(255,255,255,.28)" : "#c5ccd8";
    const ink2 = dark ? "rgba(255,255,255,.14)" : "#e3e7ee";
    const g = el("g", { class: "erg" }, svg);
    el("line", { x1: -0.62, y1: 0.0, x2: 0.40, y2: -0.03, stroke: ink, "stroke-width": 0.022, "stroke-linecap": "round" }, g); // rail
    el("line", { x1: -0.6, y1: 0.0, x2: -0.6, y2: 0.1, stroke: ink, "stroke-width": 0.018, "stroke-linecap": "round" }, g);
    el("line", { x1: 0.36, y1: -0.02, x2: 0.42, y2: 0.1, stroke: ink, "stroke-width": 0.018, "stroke-linecap": "round" }, g);
    el("line", { x1: -0.7, y1: 0.1, x2: 0.55, y2: 0.1, stroke: ink2, "stroke-width": 0.006 }, g); // floor
    el("circle", { cx: 0.43, cy: -0.17, r: 0.105, fill: ink2, stroke: ink, "stroke-width": 0.014 }, g); // flywheel housing
    el("circle", { class: "fly-spoke", cx: 0.43, cy: -0.17, r: 0.06, fill: "none", stroke: ink, "stroke-width": 0.01, "stroke-dasharray": "0.04 0.05" }, g);
    el("line", { x1: 0.40, y1: -0.27, x2: 0.33, y2: -0.43, stroke: ink, "stroke-width": 0.014, "stroke-linecap": "round" }, g); // monitor arm
    el("rect", { x: 0.27, y: -0.5, width: 0.1, height: 0.075, rx: 0.012, fill: ink2, stroke: ink, "stroke-width": 0.01 }, g);
    el("line", { x1: -0.035, y1: 0.06, x2: 0.07, y2: -0.085, stroke: ink, "stroke-width": 0.024, "stroke-linecap": "round" }, g); // footplate
    return g;
  }

  function makeFigure(svg, color, opacity, dashed) {
    const g = el("g", { opacity, fill: "none", stroke: color, "stroke-linecap": "round", "stroke-linejoin": "round" }, svg);
    const w = 0.03;
    const f = {
      g,
      chain: el("line", { stroke: dashed ? "none" : "#9aa3b2", "stroke-width": 0.006 }, g),
      seat: el("rect", { width: 0.12, height: 0.03, rx: 0.012, fill: dashed ? "none" : "#9aa3b2", stroke: "none" }, g),
      leg: el("polyline", { "stroke-width": w }, g),
      foot: el("line", { "stroke-width": w * 0.8 }, g),
      trunk: el("line", { "stroke-width": w * 1.25 }, g),
      arm: el("polyline", { "stroke-width": w * 0.85 }, g),
      head: el("circle", { r: SEG.head, fill: dashed ? "none" : color, "stroke-width": 0.012 }, g),
      handle: el("circle", { r: 0.02, fill: dashed ? "none" : "#16202e", stroke: dashed ? color : "none", "stroke-width": 0.008 }, g),
    };
    if (dashed) ["leg", "trunk", "arm", "foot"].forEach(k => f[k].setAttribute("stroke-dasharray", "0.025 0.02"));
    return f;
  }

  function placeFigure(f, p) {
    f.leg.setAttribute("points", [p.ankle, p.knee, p.hip].map(P).join(" "));
    f.foot.setAttribute("x1", 0); f.foot.setAttribute("y1", 0); f.foot.setAttribute("x2", 0.06); f.foot.setAttribute("y2", -0.075);
    f.trunk.setAttribute("x1", p.hip[0]); f.trunk.setAttribute("y1", -p.hip[1]);
    f.trunk.setAttribute("x2", p.sh[0]); f.trunk.setAttribute("y2", -p.sh[1]);
    f.arm.setAttribute("points", [p.sh, p.elbow, p.hand].map(P).join(" "));
    f.head.setAttribute("cx", p.head[0]); f.head.setAttribute("cy", -p.head[1]);
    f.handle.setAttribute("cx", p.hand[0]); f.handle.setAttribute("cy", -p.hand[1]);
    f.seat.setAttribute("x", p.hip[0] - 0.06); f.seat.setAttribute("y", -p.hip[1] + 0.025);
    f.chain.setAttribute("x1", p.hand[0]); f.chain.setAttribute("y1", -p.hand[1]);
    f.chain.setAttribute("x2", 0.36); f.chain.setAttribute("y2", -0.2);
  }

  function clockFace(deg) {
    // 12 o'clock is upright; each hour is 30°. Forward lean = past 12 toward 1.
    let h = deg / 30;
    const hr = h >= 0 ? (h < 0.25 ? 12 : Math.round(h * 2) / 2) : 12 + Math.round(h * 2) / 2;
    const whole = Math.floor(hr), half = hr % 1 !== 0;
    return `${whole === 0 ? 12 : whole}${half ? ":30" : ""} o'clock`;
  }

  function mount(container, o) {
    if (container._rower) container._rower.destroy();
    const H = o.H || 1.8;
    const cyc = o.cycle || idealCycle(H, o.drivePct);
    const dp = o.drivePct || 33;
    const period = 60 / (o.rate || 24);
    const ghostCyc = o.ghost ? idealCycle(H, dp) : null;
    const dark = !!o.dark;

    container.innerHTML = "";
    container.classList.add("rower");
    if (dark) container.classList.add("rower-dark");
    const stage = document.createElement("div"); stage.className = "rower-stage"; container.appendChild(stage);
    const svg = el("svg", { viewBox: "-0.72 -0.62 1.32 0.76", role: "img", "aria-label": o.ariaLabel || "Animated rower" }, stage);
    drawErg(svg, dark);
    const spoke = svg.querySelector(".fly-spoke");
    const ghost = ghostCyc ? makeFigure(svg, C.ghost, 0.75, true) : null;
    const fig = makeFigure(svg, dark ? "#e8f2ff" : C.body, 1, false);

    const chip = document.createElement("span"); chip.className = "rower-phase"; stage.appendChild(chip);
    let readouts = null, scrub = null, playBtn = null, speedSel = null, ghostBtn = null;
    if (o.readouts) {
      readouts = document.createElement("div"); readouts.className = "rower-readouts";
      readouts.innerHTML = "<div><span>Body angle</span><b data-k='trunk'>–</b><small data-k='clock'></small></div><div><span>Slide used</span><b data-k='slide'>–</b><small>of your seat travel</small></div><div><span>Stroke clock</span><b data-k='time'>–</b><small data-k='of'></small></div>";
      container.appendChild(readouts);
    }
    if (o.controls) {
      const bar = document.createElement("div"); bar.className = "rower-controls";
      playBtn = document.createElement("button"); playBtn.type = "button"; playBtn.className = "btn btn-sm btn-ghost-dark rower-play";
      scrub = document.createElement("div"); scrub.className = "rower-scrub";
      scrub.innerHTML = `<div class="rs-drive" style="width:${dp}%"></div><div class="rs-rec" style="width:${100 - dp}%"></div><div class="rs-head"></div><span class="rs-l">Catch</span><span class="rs-m" style="left:${dp}%">Finish</span><span class="rs-r">Catch</span>`;
      scrub.setAttribute("role", "slider"); scrub.setAttribute("aria-label", "Position in the stroke"); scrub.tabIndex = 0;
      speedSel = document.createElement("select"); speedSel.className = "rower-speed"; speedSel.setAttribute("aria-label", "Playback speed");
      [["1", "Real speed"], ["0.5", "½ speed"], ["0.25", "¼ speed"]].forEach(([v, t]) => { const op = document.createElement("option"); op.value = v; op.textContent = t; speedSel.appendChild(op); });
      bar.append(playBtn, scrub, speedSel);
      if (ghost) {
        ghostBtn = document.createElement("button"); ghostBtn.type = "button"; ghostBtn.className = "btn btn-sm btn-ghost-dark rower-ghost on";
        ghostBtn.textContent = "Ideal overlay"; ghostBtn.setAttribute("aria-pressed", "true");
        bar.appendChild(ghostBtn);
      }
      container.appendChild(bar);
    }

    let phase = 0, playing = !reduced() && o.autoplay !== false, last = null, raf = null, visible = true, speed = 1;
    const seatMin = Math.min(...cyc.seat), seatMax = Math.max(...cyc.seat);

    function frame(ph) {
      const i = ph * 100;
      const p = pose(cyc, H, i);
      placeFigure(fig, p);
      if (ghost) placeFigure(ghost, pose(ghostCyc, H, i));
      const drive = i <= dp;
      chip.textContent = drive ? "Drive" : "Recovery";
      chip.className = "rower-phase " + (drive ? "is-drive" : "is-rec");
      fig.handle.setAttribute("fill", drive ? C.drive : (dark ? "#e8f2ff" : "#16202e"));
      if (spoke) spoke.setAttribute("transform", `rotate(${(ph * 1440) % 360} 0.43 -0.17)`);
      if (readouts) {
        const q = (k) => readouts.querySelector(`[data-k='${k}']`);
        q("trunk").textContent = `${p.trunkDeg >= 0 ? "+" : ""}${p.trunkDeg.toFixed(0)}°`;
        q("clock").textContent = clockFace(p.trunkDeg);
        const used = seatMax - seatMin > 1e-6 ? (seatMax - (p.hip[0] * H)) / (seatMax - seatMin) : 0;
        q("slide").textContent = `${Math.round(100 * Math.max(0, Math.min(1, used)))}%`;
        q("time").textContent = `${(ph * period).toFixed(2)} s`;
        q("of").textContent = `of ${period.toFixed(2)} s · ${drive ? "drive" : "recovery"}`;
      }
      if (scrub) {
        scrub.querySelector(".rs-head").style.left = (ph * 100) + "%";
        scrub.setAttribute("aria-valuenow", Math.round(ph * 100));
      }
    }
    function tick(ts) {
      raf = null;
      if (last != null && playing) phase = (phase + ((ts - last) / 1000) * speed / period) % 1;
      last = ts;
      frame(phase);
      if (playing && visible) raf = requestAnimationFrame(tick);
    }
    function setPlaying(v) {
      playing = v; last = null;
      if (playBtn) { playBtn.textContent = v ? "❚❚ Pause" : "▶ Play"; playBtn.setAttribute("aria-label", v ? "Pause" : "Play"); }
      if (v && visible && !raf) raf = requestAnimationFrame(tick);
    }
    if (playBtn) playBtn.addEventListener("click", () => setPlaying(!playing));
    if (speedSel) speedSel.addEventListener("change", () => { speed = +speedSel.value; });
    if (ghostBtn) ghostBtn.addEventListener("click", () => {
      const on = !ghostBtn.classList.contains("on");
      ghostBtn.classList.toggle("on", on); ghostBtn.setAttribute("aria-pressed", String(on));
      ghost.g.style.display = on ? "" : "none";
    });
    if (scrub) {
      const seek = (e) => {
        const r = scrub.getBoundingClientRect();
        phase = Math.min(0.999, Math.max(0, (e.clientX - r.left) / r.width));
        frame(phase);
      };
      scrub.addEventListener("pointerdown", (e) => { setPlaying(false); scrub.setPointerCapture(e.pointerId); seek(e); });
      scrub.addEventListener("pointermove", (e) => { if (scrub.hasPointerCapture && scrub.hasPointerCapture(e.pointerId)) seek(e); });
      scrub.addEventListener("keydown", (e) => {
        if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
          setPlaying(false); phase = (phase + (e.key === "ArrowRight" ? 0.02 : 0.98)) % 1; frame(phase); e.preventDefault();
        } else if (e.key === " ") { setPlaying(!playing); e.preventDefault(); }
      });
    }
    // Pause off-screen to save battery.
    const io = new IntersectionObserver((ents) => {
      visible = ents[0].isIntersecting;
      if (visible && playing && !raf) { last = null; raf = requestAnimationFrame(tick); }
    });
    io.observe(container);
    setPlaying(playing);
    frame(phase);

    const api = {
      destroy() { io.disconnect(); if (raf) cancelAnimationFrame(raf); playing = false; container._rower = null; },
      play: () => setPlaying(true), pause: () => setPlaying(false),
    };
    container._rower = api;
    return api;
  }

  window.Rower = { mount, idealCycle };
})();
