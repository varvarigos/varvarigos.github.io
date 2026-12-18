// Small canvas helpers shared by the time-series demos.
export const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

export function setup(canvas) {
    const dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
        canvas.width = Math.round(w * dpr);
        canvas.height = Math.round(h * dpr);
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    return { ctx, w, h };
}

function niceStep(span) {
    const raw = span / 4, p = Math.pow(10, Math.floor(Math.log10(raw))), f = raw / p;
    return (f < 1.5 ? 1 : f < 3.5 ? 2 : f < 7.5 ? 5 : 10) * p;
}

// Maps index -> x and value -> y inside the plot area.
export function frame(w, h, n, ymin, ymax, pad = { l: 44, r: 12, t: 14, b: 26 }) {
    const x0 = pad.l, x1 = w - pad.r, y0 = pad.t, y1 = h - pad.b;
    const dx = (x1 - x0) / Math.max(1, n - 1);
    return {
        x0, x1, y0, y1, n, ymin, ymax,
        x: (i) => x0 + i * dx,
        y: (v) => y1 - ((v - ymin) / (ymax - ymin)) * (y1 - y0),
        i: (px) => Math.round((px - x0) / dx),
        v: (py) => ymin + ((y1 - py) / (y1 - y0)) * (ymax - ymin),
    };
}

export function range(arrays, padFrac = 0.08) {
    let lo = Infinity, hi = -Infinity;
    for (const a of arrays) for (const v of a) if (v != null && isFinite(v)) { if (v < lo) lo = v; if (v > hi) hi = v; }
    if (!isFinite(lo)) { lo = 0; hi = 1; }
    if (hi - lo < 1e-9) { lo -= 1; hi += 1; }
    const p = (hi - lo) * padFrac;
    return [lo - p, hi + p];
}

export function grid(ctx, f, { xTicks = [] } = {}) {
    ctx.save();
    ctx.font = "11px Inter, sans-serif";
    ctx.fillStyle = css("--muted-2");
    ctx.strokeStyle = css("--line");
    ctx.lineWidth = 1;
    const step = niceStep(f.ymax - f.ymin);
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (let v = Math.ceil(f.ymin / step) * step; v <= f.ymax; v += step) {
        const y = Math.round(f.y(v)) + 0.5;
        ctx.beginPath(); ctx.moveTo(f.x0, y); ctx.lineTo(f.x1, y); ctx.stroke();
        ctx.fillText(+v.toFixed(6) + "", f.x0 - 8, y);
    }
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (const [i, label] of xTicks) ctx.fillText(label, f.x(i), f.y1 + 8);
    ctx.restore();
}

export function line(ctx, f, values, start, color, { width = 1.6, dash = null } = {}) {
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.lineJoin = "round";
    if (dash) ctx.setLineDash(dash);
    ctx.beginPath();
    let pen = false;
    values.forEach((v, k) => {
        if (v == null || !isFinite(v)) { pen = false; return; }
        const x = f.x(start + k), y = f.y(v);
        pen ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
        pen = true;
    });
    ctx.stroke();
    ctx.restore();
}

export function band(ctx, f, lo, hi, start, color, alpha) {
    ctx.save();
    ctx.fillStyle = color;
    ctx.globalAlpha = alpha;
    ctx.beginPath();
    lo.forEach((v, k) => (k ? ctx.lineTo(f.x(start + k), f.y(v)) : ctx.moveTo(f.x(start + k), f.y(v))));
    for (let k = hi.length - 1; k >= 0; k--) ctx.lineTo(f.x(start + k), f.y(hi[k]));
    ctx.closePath();
    ctx.fill();
    ctx.restore();
}

export function onTheme(fn) {
    new MutationObserver(fn).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
}

// Deterministic random numbers, so a seed always gives the same series.
export function rng(seed) {
    return () => {
        seed = (seed + 0x6d2b79f5) | 0;
        let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
        t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
}
export const gauss = (r) => Math.sqrt(-2 * Math.log(r() + 1e-12)) * Math.cos(2 * Math.PI * r());

// Synthetic network traffic: 48 half-hour steps a day, a daily rhythm with an evening peak,
// quieter weekends, slow growth and noise.
export function traffic(days, seed) {
    const r = rng(seed), P = 48, out = [];
    for (let t = 0; t < days * P; t++) {
        const h = (t % P) / P, day = Math.floor(t / P);
        const daily = 0.5 + 0.4 * Math.sin(2 * Math.PI * (h - 0.3)) + 0.25 * Math.exp(-((h - 0.83) ** 2) / 0.003);
        const weekend = day % 7 >= 5 ? 0.82 : 1;
        out.push(+(30 + 60 * daily * weekend + day * 0.5 + gauss(r) * 2.5).toFixed(2));
    }
    return out;
}
