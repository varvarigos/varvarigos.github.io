// Anomaly game: a week of synthetic network traffic with one injected fault. The visitor guesses
// where it is; the model scores every point by how far it falls outside the 10-90% band that
// Chronos-Bolt forecasts from everything before it.
import { setupLoader } from "./loader.js";
import { loadTS, forecast, TS_CACHE } from "./ts-client.js";
import { css, setup, frame, range, grid, line, onTheme, traffic, rng, gauss } from "./ts-chart.js";

const root = document.getElementById("anomaly");
const ui = root.querySelector(".ts-ui");
const canvas = root.querySelector(".ts-canvas");
const prompt = root.querySelector(".an-prompt");
const summary = root.querySelector(".ts-summary");
const tally = root.querySelector(".an-tally");
const revealBtn = root.querySelector("[data-reveal]");
const nextBtn = root.querySelector("[data-next]");

const DAYS = 7, P = 48, L = DAYS * P;
const T0 = 2 * P, STEP = 4;          // score from day 3 on, forecasting 4 steps (2 hours) at a time
const TICKS = Array.from({ length: DAYS }, (_, k) => [k * P + P / 2, "Day " + (k + 1)]);

const FAULTS = [
    { name: "an outage", len: [8, 14], apply: (x, s, e, r) => { for (let i = s; i <= e; i++) x[i] = 2 + r() * 3; } },
    { name: "a traffic spike", len: [3, 6], apply: (x, s, e, r) => { const a = 40 + r() * 25; for (let i = s; i <= e; i++) x[i] += a; } },
    { name: "a level shift", len: [24, 40], apply: (x, s, e, r) => { const a = (r() < 0.5 ? -1 : 1) * (22 + r() * 8); for (let i = s; i <= e; i++) x[i] += a; } },
    { name: "a burst of noise", len: [14, 20], apply: (x, s, e, r) => { for (let i = s; i <= e; i++) x[i] += gauss(r) * 14; } },
];

let round = null;        // { x, fault, s, e, scores, pick, guess, revealed }
let wins = { you: 0, model: 0, rounds: 0 };
let seed = Math.floor(Math.random() * 1e9);

function colors() {
    const dark = document.documentElement.dataset.theme === "dark";
    return { tone: dark ? "#f0739b" : "#d6336c", heat: dark ? "#ff6b5a" : "#e03131", ink: css("--heading"), muted: css("--muted-2") };
}

function newTrace() {
    const r = rng(++seed);
    const x = traffic(DAYS, seed);
    const fault = FAULTS[Math.floor(r() * FAULTS.length)];
    const len = fault.len[0] + Math.floor(r() * (fault.len[1] - fault.len[0] + 1));
    const s = 150 + Math.floor(r() * (L - 45 - 150));
    const e = Math.min(L - 1, s + len - 1);
    fault.apply(x, s, e, r);
    round = { x, fault, s, e, scores: null, pick: null, guess: null, revealed: false };
    prompt.textContent = "Where is the fault? Click on the chart.";
    summary.textContent = "";
    revealBtn.hidden = false;
    render();
    round.scoring = score(round);
}

async function score(rd) {
    const series = [], starts = [];
    for (let t = T0; t < L; t += STEP) { series.push(rd.x.slice(0, t)); starts.push(t); }
    const out = await forecast(series, STEP);
    const z = new Array(L).fill(0);
    out.forEach((q, w) => {
        for (let k = 0; k < q[0].length && starts[w] + k < L; k++) {
            const j = starts[w] + k, lo = q[0][k], hi = q[8][k], width = Math.max(hi - lo, 1e-6);
            z[j] = Math.max(0, (rd.x[j] - hi) / width, (lo - rd.x[j]) / width);
        }
    });
    // the model's pick: the 6-step stretch with the highest total score
    let best = -1, pick = T0;
    for (let j = T0; j < L - 5; j++) {
        let sum = 0;
        for (let k = 0; k < 6; k++) sum += z[j + k];
        if (sum > best) { best = sum; pick = j; }
    }
    for (let k = 1, j = pick; k < 6; k++) if (z[j + k] > z[pick]) pick = j + k;   // its most unusual point
    rd.scores = z;
    rd.pick = pick;
}

const hit = (i) => i >= round.s - 6 && i <= round.e + 6;

async function reveal(guess) {
    if (!round || round.revealed) return;
    round.guess = guess;
    round.revealed = true;
    revealBtn.hidden = true;
    prompt.textContent = "Scoring…";
    try { await round.scoring; } catch (e) { return; }
    const youHit = guess != null && hit(guess), modelHit = hit(round.pick);
    if (guess != null) { wins.you += youHit; wins.model += modelHit; wins.rounds++; }
    prompt.textContent = guess == null ? "Here it is." : youHit && modelHit ? "You both found it." :
        youHit ? "You found it, the model didn't." : modelHit ? "The model found it, you didn't." : "Neither of you found it.";
    const day = (i) => "day " + (Math.floor(i / P) + 1) + ", " + String(Math.floor((i % P) / 2)).padStart(2, "0") + ":" + (i % 2 ? "30" : "00");
    summary.innerHTML = "The fault was <b>" + round.fault.name + "</b> on " + day(round.s) + ". " +
        "The model flagged " + day(round.pick) + (modelHit ? "." : ", which is not where the fault was.") +
        " Red shows how far each point fell outside the band the model forecast for it.";
    tally.textContent = wins.rounds ? "Score so far: you " + wins.you + ", model " + wins.model + " (out of " + wins.rounds + ")" : "";
    render();
}

function render() {
    if (ui.hidden || !round) return;
    const { ctx, w, h } = setup(canvas);
    const c = colors();
    const [lo, hi] = range([round.x]);
    const f = frame(w, h, L, lo, hi, { l: 44, r: 12, t: 14, b: 40 });
    grid(ctx, f, { xTicks: TICKS.map(([i, t]) => [i, t]) });

    if (round.revealed && round.scores) {
        // fault region
        ctx.save();
        ctx.fillStyle = c.tone;
        ctx.globalAlpha = 0.1;
        ctx.fillRect(f.x(round.s - 0.5), f.y0, f.x(round.e + 0.5) - f.x(round.s - 0.5), f.y1 - f.y0);
        ctx.globalAlpha = 1;
        ctx.font = "600 11px Inter, sans-serif";
        ctx.fillText(round.fault.name, Math.min(f.x(round.s), f.x1 - 90), f.y0 + 10);
        ctx.restore();
        // heat strip under the axis
        const dx = (f.x1 - f.x0) / (L - 1);
        ctx.save();
        ctx.fillStyle = c.heat;
        round.scores.forEach((z, j) => {
            if (j < T0 || z <= 0) return;
            ctx.globalAlpha = Math.min(1, z / 1.2);
            ctx.fillRect(f.x(j) - dx / 2, f.y1 + 26, dx + 0.5, 8);
        });
        ctx.restore();
    }
    line(ctx, f, round.x, 0, c.ink, { width: 1.3 });
    if (round.revealed && round.scores) {
        // points outside the band, coloured by how far
        ctx.save();
        round.scores.forEach((z, j) => {
            if (z < 0.15) return;
            ctx.fillStyle = c.heat;
            ctx.globalAlpha = Math.min(1, 0.35 + z / 1.5);
            ctx.beginPath(); ctx.arc(f.x(j), f.y(round.x[j]), 2.6, 0, 7); ctx.fill();
        });
        ctx.restore();
        marker(ctx, f, round.pick, c.heat, "model");
    }
    if (round.guess != null) marker(ctx, f, round.guess, c.ink, "you");
}

function marker(ctx, f, i, color, label) {
    const x = Math.round(f.x(i)) + 0.5;
    ctx.save();
    ctx.strokeStyle = color;
    ctx.fillStyle = color;
    ctx.setLineDash([3, 3]);
    ctx.beginPath(); ctx.moveTo(x, f.y0 + 36 + (label === "you" ? 14 : 0)); ctx.lineTo(x, f.y1); ctx.stroke();
    ctx.font = "600 11px Inter, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(label, x, f.y0 + 30 + (label === "you" ? 14 : 0));
    ctx.restore();
}

canvas.addEventListener("click", (e) => {
    if (!round || round.revealed) return;
    const r = canvas.getBoundingClientRect();
    const f = frame(r.width, r.height, L, 0, 1, { l: 44, r: 12, t: 14, b: 40 });
    const i = f.i(e.clientX - r.left);
    if (i < 0 || i >= L) return;
    reveal(i);
});
revealBtn.addEventListener("click", () => reveal(null));
nextBtn.addEventListener("click", newTrace);

new ResizeObserver(() => render()).observe(canvas);
onTheme(() => render());

setupLoader(root, {
    group: "ts",
    cacheNames: TS_CACHE,
    supported: () => (typeof WebAssembly === "object" ? true : "This demo needs WebAssembly, which your browser doesn't offer."),
    load: (report) => loadTS(report),
    done: () => { ui.hidden = false; newTrace(); },
    teardown: () => { ui.hidden = true; },
});
