/* Minimal, dependency-free SVG line charts with crosshair tooltips. */
(function () {
  const NS = "http://www.w3.org/2000/svg";
  const tip = () => document.getElementById("tooltip");

  function el(name, attrs, parent) {
    const e = document.createElementNS(NS, name);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  }

  function niceTicks(lo, hi, n) {
    const span = hi - lo || 1;
    const step0 = span / n;
    const mag = Math.pow(10, Math.floor(Math.log10(step0)));
    const err = step0 / mag;
    const step = (err >= 7.5 ? 10 : err >= 3.5 ? 5 : err >= 1.5 ? 2 : 1) * mag;
    const out = [];
    for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(+v.toFixed(10));
    return out;
  }

  const REDUCED = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  function lineChart(container, opts) {
    // Lines draw themselves in the first time the chart scrolls into view.
    const firstTime = !container._seen && !REDUCED;
    container._anim = firstTime;
    const draw = () => render(container, opts);
    draw();
    if (firstTime) {
      if (container._io) container._io.disconnect();
      container._io = new IntersectionObserver((ents) => {
        if (!ents[0].isIntersecting) return;
        container._seen = true;
        const s = container.querySelector("svg");
        if (s) { s.getBoundingClientRect(); s.classList.add("in"); }
        container._io.disconnect();
      }, { threshold: 0.35 });
      container._io.observe(container);
    }
    if (!container._ro) {
      container._ro = new ResizeObserver(() => draw());
      container._ro.observe(container);
    }
  }

  function render(container, o) {
    container.innerHTML = "";
    if (o.legend !== false) {
      const lg = document.createElement("div");
      lg.className = "chart-legend";
      (o.series || []).filter(s => s.name).forEach(s => {
        const sp = document.createElement("span");
        const i = document.createElement("i");
        i.style.borderTopColor = s.color;
        if (s.dash) i.className = "dash";
        sp.appendChild(i);
        sp.appendChild(document.createTextNode(s.name));
        lg.appendChild(sp);
      });
      (o.hbands || []).filter(b => b.legend).forEach(b => {
        const sp = document.createElement("span");
        const i = document.createElement("i");
        i.className = "box";
        i.style.background = b.color;
        sp.appendChild(i);
        sp.appendChild(document.createTextNode(b.legend));
        lg.appendChild(sp);
      });
      if (lg.childNodes.length) container.appendChild(lg);
    }
    const W = container.clientWidth || 600;
    const legendH = container.firstChild ? container.firstChild.offsetHeight + 6 : 0;
    const H = Math.max(120, (container.clientHeight || 280) - legendH);
    const m = { l: 48, r: 14, t: 8, b: o.xLabel ? 38 : 24 };
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": o.ariaLabel || "chart" }, container);
    const iw = W - m.l - m.r, ih = H - m.t - m.b;
    if (container._anim) { svg.classList.add("pre"); if (container._seen) svg.classList.add("in"); }

    const x = o.x;
    const xd = o.xDomain || [Math.min(...x), Math.max(...x)];
    let ys = [];
    (o.series || []).forEach(s => {
      ys = ys.concat(s.y.filter(v => v != null && isFinite(v)));
      if (s.band) ys = ys.concat(s.band.lo, s.band.hi);
    });
    (o.hbands || []).forEach(b => ys.push(b.y0, b.y1));
    let yd = o.yDomain || [Math.min(...ys), Math.max(...ys)];
    if (!o.yDomain) {
      const pad = (yd[1] - yd[0]) * 0.08 || 1;
      yd = [o.yZero ? Math.min(0, yd[0]) : yd[0] - pad, yd[1] + pad];
    }
    const sx = v => m.l + ((v - xd[0]) / (xd[1] - xd[0])) * iw;
    const sy = v => m.t + ih - ((v - yd[0]) / (yd[1] - yd[0])) * ih;

    // grid + axes
    const g = el("g", { class: "grid" }, svg);
    const yt = niceTicks(yd[0], yd[1], 5);
    yt.forEach(v => el("line", { x1: m.l, x2: W - m.r, y1: sy(v), y2: sy(v) }, g));
    const ax = el("g", { class: "axis" }, svg);
    yt.forEach(v => {
      const t = el("text", { x: m.l - 8, y: sy(v) + 4, "text-anchor": "end" }, ax);
      t.textContent = o.yFmt ? o.yFmt(v) : v;
    });
    const xt = o.xTicks || niceTicks(xd[0], xd[1], Math.max(3, Math.floor(iw / 90)));
    xt.forEach(v => {
      const t = el("text", { x: sx(v), y: H - m.b + 16, "text-anchor": "middle" }, ax);
      t.textContent = o.xFmt ? o.xFmt(v) : v;
    });
    el("line", { x1: m.l, x2: W - m.r, y1: m.t + ih, y2: m.t + ih }, ax);
    if (o.xLabel) {
      const t = el("text", { x: m.l + iw / 2, y: H - 4, "text-anchor": "middle" }, ax);
      t.textContent = o.xLabel;
    }
    if (o.yLabel) {
      const t = el("text", { x: -(m.t + ih / 2), y: 12, transform: "rotate(-90)", "text-anchor": "middle" }, ax);
      t.textContent = o.yLabel;
    }

    // vertical shaded regions (e.g. phases)
    (o.vbands || []).forEach(b => {
      el("rect", { x: sx(b.x0), y: m.t, width: Math.max(0, sx(b.x1) - sx(b.x0)), height: ih, fill: b.color, opacity: b.opacity || 0.12 }, svg);
    });
    // horizontal bands (ideal ranges)
    (o.hbands || []).forEach(b => {
      const x0 = b.x0 != null ? sx(b.x0) : m.l, x1 = b.x1 != null ? sx(b.x1) : W - m.r;
      el("rect", { x: x0, y: sy(b.y1), width: x1 - x0, height: Math.abs(sy(b.y0) - sy(b.y1)), fill: b.color, opacity: b.opacity || 0.14, rx: 3 }, svg);
      if (b.label) {
        const t = el("text", { x: x0 + 6, y: sy(b.y1) + 13, fill: "#5b6474", "font-size": 11 }, svg);
        t.textContent = b.label;
      }
    });
    // zero line
    if (yd[0] < 0 && yd[1] > 0) el("line", { x1: m.l, x2: W - m.r, y1: sy(0), y2: sy(0), stroke: "#c5ccd8" }, svg);

    // series
    (o.series || []).forEach(s => {
      if (s.band) {
        let d = "";
        x.forEach((xv, i) => { d += (i ? "L" : "M") + sx(xv) + "," + sy(s.band.hi[i]); });
        for (let i = x.length - 1; i >= 0; i--) d += "L" + sx(x[i]) + "," + sy(s.band.lo[i]);
        el("path", { d: d + "Z", fill: s.color, opacity: 0.14, class: "fade" }, svg);
      }
      let d = "", started = false;
      x.forEach((xv, i) => {
        const v = s.y[i];
        if (v == null || !isFinite(v)) { started = false; return; }
        d += (started ? "L" : "M") + sx(xv).toFixed(1) + "," + sy(v).toFixed(1);
        started = true;
      });
      if (s.area) {
        el("path", { d: d + `L${sx(x[x.length - 1])},${sy(Math.max(yd[0], 0))}L${sx(x[0])},${sy(Math.max(yd[0], 0))}Z`, fill: s.color, opacity: 0.1, class: "fade" }, svg);
      }
      const line = el("path", { d, fill: "none", stroke: s.color, "stroke-width": s.width || 2, "stroke-dasharray": s.dash ? "6 5" : "none", "stroke-linejoin": "round", "stroke-linecap": "round" }, svg);
      if (!s.dash && !s.segments && d) { line.style.setProperty("--len", Math.ceil(line.getTotalLength() + 2)); line.classList.add("draw"); }
      if (s.segments) {
        // colour segments of a single line (e.g. drive/recovery)
        s.segments.forEach(seg => {
          let dd = "";
          for (let i = seg.i0; i <= seg.i1 && i < x.length; i++) dd += (i === seg.i0 ? "M" : "L") + sx(x[i]) + "," + sy(s.y[i]);
          el("path", { d: dd, fill: "none", stroke: seg.color, "stroke-width": s.width || 2 }, svg);
        });
      }
    });
    // markers
    (o.markers || []).forEach(mk => {
      el("circle", { cx: sx(mk.x), cy: sy(mk.y), r: 5, fill: mk.color, stroke: "#fff", "stroke-width": 2, class: "fade pop" }, svg);
      if (mk.label) {
        const t = el("text", { x: sx(mk.x) + 8, y: sy(mk.y) - 8, fill: "#16202e", "font-size": 11, "font-weight": 600, class: "fade pop" }, svg);
        t.textContent = mk.label;
      }
    });

    // crosshair + tooltip
    if (o.tooltip === false) return;
    const ch = el("line", { class: "crosshair", y1: m.t, y2: m.t + ih, x1: -10, x2: -10, visibility: "hidden" }, svg);
    const dots = (o.series || []).map(s => el("circle", { r: 4, fill: s.color, stroke: "#fff", "stroke-width": 2, visibility: "hidden" }, svg));
    const hit = el("rect", { x: m.l, y: m.t, width: iw, height: ih, fill: "transparent", tabindex: 0 }, svg);
    const move = (clientX) => {
      const r = svg.getBoundingClientRect();
      const px = (clientX - r.left) * (W / r.width);
      const xv = xd[0] + ((px - m.l) / iw) * (xd[1] - xd[0]);
      let best = 0, bd = Infinity;
      x.forEach((v, i) => { const d = Math.abs(v - xv); if (d < bd) { bd = d; best = i; } });
      const X = sx(x[best]);
      ch.setAttribute("x1", X); ch.setAttribute("x2", X); ch.setAttribute("visibility", "visible");
      const t = tip();
      t.innerHTML = "";
      const title = document.createElement("div");
      title.className = "tt-title";
      title.textContent = (o.xTipFmt || o.xFmt || (v => v))(x[best]);
      t.appendChild(title);
      (o.series || []).forEach((s, k) => {
        const v = s.y[best];
        if (v == null || !isFinite(v)) { dots[k].setAttribute("visibility", "hidden"); return; }
        dots[k].setAttribute("cx", X); dots[k].setAttribute("cy", sy(v)); dots[k].setAttribute("visibility", "visible");
        if (!s.name) return;
        const row = document.createElement("div");
        row.className = "tt-row";
        const i = document.createElement("i"); i.style.borderTopColor = s.color; row.appendChild(i);
        const b = document.createElement("b"); b.textContent = (o.yTipFmt || o.yFmt || (z => z))(v); row.appendChild(b);
        const sp = document.createElement("span"); sp.textContent = s.name; row.appendChild(sp);
        t.appendChild(row);
      });
      t.hidden = false;
      const tr = t.getBoundingClientRect();
      let left = r.left + (X / W) * r.width + 14;
      if (left + tr.width > window.innerWidth - 8) left -= tr.width + 28;
      t.style.left = left + "px";
      t.style.top = (r.top + 10) + "px";
    };
    const leave = () => { ch.setAttribute("visibility", "hidden"); dots.forEach(d => d.setAttribute("visibility", "hidden")); tip().hidden = true; };
    hit.addEventListener("pointermove", e => move(e.clientX));
    hit.addEventListener("pointerleave", leave);
    hit.addEventListener("blur", leave);
  }

  window.Charts = { lineChart };
})();
