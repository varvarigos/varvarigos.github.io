// Forecasting demo: pick a series (or draw one) and Chronos-Bolt Tiny predicts how it continues.
import { setupLoader } from "./loader.js";
import { loadTS, forecast, TS_CACHE } from "./ts-client.js";
import { AIRLINE } from "./ts-data.js";
import { css, setup, frame, range, grid, line, band, onTheme, traffic } from "./ts-chart.js";

const root = document.getElementById("forecast");
const ui = root.querySelector(".ts-ui");
const canvas = root.querySelector(".ts-canvas");
const hint = root.querySelector(".ts-hint");
const summary = root.querySelector(".ts-summary");
const chips = [...root.querySelectorAll("[data-series]")];
const clearBtn = root.querySelector("[data-clear]");

const TRAFFIC = traffic(7, 7);
const PRESETS = {
    airline: {
        data: AIRLINE, h: 36,
        ticks: Array.from({ length: 12 }, (_, k) => [k * 12, String(1949 + k)]).filter((_, k) => k % 2 === 0),
        held: "the last 3 years",
    },
    traffic: {
        data: TRAFFIC, h: 48,
        ticks: Array.from({ length: 7 }, (_, k) => [k * 48 + 24, "Day " + (k + 1)]),
        held: "the last day",
    },
};
const DRAW_N = 150, DRAW_H = 60;

let mode = "airline";
let result = null;        // { ctx, truth, q, start, n, ticks }
let drawn = new Array(DRAW_N).fill(null);
let running = false, again = false;

function colors() {
    const dark = document.documentElement.dataset.theme === "dark";
    return { tone: dark ? "#4fd1a5" : "#0f9d74", ink: css("--heading"), muted: css("--muted-2"), line: css("--line") };
}

async function run() {
    if (running) { again = true; return; }
    running = true;
    try {
        if (mode === "draw") {
            const filled = drawn.filter((v) => v != null).length;
            if (filled < 16) { result = { ctx: drawn.slice(), truth: null, q: null, start: DRAW_N, n: DRAW_N + DRAW_H, ticks: [] }; render(); return; }
            const [q] = await forecast([drawn.map((v) => (v == null ? NaN : v))], DRAW_H);
            result = { ctx: drawn.slice(), truth: null, q, start: DRAW_N, n: DRAW_N + DRAW_H, ticks: [] };
        } else {
            const p = PRESETS[mode];
            const cut = p.data.length - p.h;
            const [q] = await forecast([p.data.slice(0, cut)], p.h);
            result = { ctx: p.data.slice(0, cut), truth: p.data.slice(cut), q, start: cut, n: p.data.length, ticks: p.ticks };
        }
        render();
        describe();
    } catch (e) {
        if (!/Unloaded/.test(e.message)) summary.textContent = "Something went wrong: " + e.message;
    } finally {
        running = false;
        if (again) { again = false; run(); }
    }
}

function render() {
    if (ui.hidden || !result) return;
    const { ctx, w, h } = setup(canvas);
    const c = colors();
    const { q, truth, start, n } = result;
    let [lo, hi] = mode === "draw" ? [0, 100] : range([result.ctx, truth || [], q ? q[0] : [], q ? q[8] : []]);
    if (mode === "draw" && q) { lo = Math.min(lo, ...q[0]); hi = Math.max(hi, ...q[8]); }
    const f = frame(w, h, n, lo, hi);

    // forecast region
    ctx.save();
    ctx.fillStyle = c.tone;
    ctx.globalAlpha = 0.06;
    ctx.fillRect(f.x(start - 0.5), f.y0, f.x1 - f.x(start - 0.5), f.y1 - f.y0);
    ctx.restore();
    grid(ctx, f, { xTicks: result.ticks });
    ctx.save();
    ctx.font = "600 11px Inter, sans-serif";
    ctx.fillStyle = c.tone;
    const room = f.x1 - f.x(start) - 16;
    const label = ["forecast \u00b7 the model never saw this part", "unseen by the model", "forecast"]
        .find((t, k) => (mode !== "draw" || k === 2) && (ctx.measureText(t).width <= room || k === 2));
    ctx.fillText(label, f.x(start) + 8, f.y0 + 14);
    ctx.restore();

    if (q) {
        band(ctx, f, q[0], q[8], start, c.tone, 0.16);
        band(ctx, f, q[2], q[6], start, c.tone, 0.2);
    }
    // connect history to the forecast so the lines read as one
    const last = result.ctx[result.ctx.length - 1];
    if (truth) line(ctx, f, [last, ...truth], start - 1, c.muted, { width: 1.5, dash: [4, 4] });
    line(ctx, f, result.ctx, 0, c.ink, { width: 1.6 });
    if (q && last != null) line(ctx, f, [last, ...q[4]], start - 1, c.tone, { width: 2.2 });

    hint.hidden = !(mode === "draw" && result.ctx.every((v) => v == null));
}

function describe() {
    const { q, truth } = result;
    if (!q) { summary.textContent = "Draw at least a short stretch, and the forecast appears when you let go."; return; }
    if (!truth) {
        summary.innerHTML = "The line is the model's median forecast for the next " + DRAW_H +
            " steps; the shaded band is where it expects 80% of the values to fall. Draw something new to try again.";
        return;
    }
    const med = q[4];
    const mean = truth.reduce((s, v) => s + Math.abs(v), 0) / truth.length;
    const err = truth.reduce((s, v, k) => s + Math.abs(v - med[k]), 0) / truth.length / mean * 100;
    const inside = truth.filter((v, k) => v >= q[0][k] && v <= q[8][k]).length;
    summary.innerHTML = "The model saw everything except " + PRESETS[mode].held + ". Its median forecast is off by <b>" +
        err.toFixed(1) + "%</b> on average, and <b>" + inside + " of " + truth.length +
        "</b> actual values fall inside its 10&ndash;90% band. Dashed: what really happened.";
}

function select(m) {
    mode = m;
    chips.forEach((b) => b.classList.toggle("active", b.dataset.series === m));
    clearBtn.hidden = m !== "draw";
    canvas.classList.toggle("drawing", m === "draw");
    summary.textContent = "";
    if (m === "draw") { result = null; drawn = new Array(DRAW_N).fill(null); }
    run();
}
chips.forEach((b) => b.addEventListener("click", () => select(b.dataset.series)));
clearBtn.addEventListener("click", () => select("draw"));

// ---------- drawing ----------
let pen = null;
function point(e) {
    const r = canvas.getBoundingClientRect();
    const f = frame(r.width, r.height, DRAW_N + DRAW_H, 0, 100);
    const i = f.i(e.clientX - r.left), v = f.v(e.clientY - r.top);
    return { i: Math.max(0, Math.min(DRAW_N - 1, i)), v: Math.max(0, Math.min(100, v)), inside: i < DRAW_N };
}
canvas.addEventListener("pointerdown", (e) => {
    if (mode !== "draw") return;
    const p = point(e);
    if (!p.inside) return;
    canvas.setPointerCapture(e.pointerId);
    if (result && result.q) drawn = new Array(DRAW_N).fill(null);   // a new stroke starts a new series
    pen = p;
    drawn[p.i] = p.v;
    result = { ctx: drawn.slice(), truth: null, q: null, start: DRAW_N, n: DRAW_N + DRAW_H, ticks: [] };
    render();
});
canvas.addEventListener("pointermove", (e) => {
    if (!pen) return;
    const p = point(e);
    const a = pen.i, b = p.i;
    for (let i = Math.min(a, b); i <= Math.max(a, b); i++) {
        const t = a === b ? 1 : (i - a) / (b - a);
        drawn[i] = pen.v + (p.v - pen.v) * t;
    }
    pen = p;
    result.ctx = drawn.slice();
    render();
});
const finish = () => { if (pen) { pen = null; run(); } };
canvas.addEventListener("pointerup", finish);
canvas.addEventListener("pointercancel", finish);

new ResizeObserver(() => render()).observe(canvas);
onTheme(() => render());

setupLoader(root, {
    group: "ts",
    cacheNames: TS_CACHE,
    supported: () => (typeof WebAssembly === "object" ? true : "This demo needs WebAssembly, which your browser doesn't offer."),
    load: (report) => loadTS(report),
    done: () => { ui.hidden = false; select(mode); },
    teardown: () => { ui.hidden = true; },
});
