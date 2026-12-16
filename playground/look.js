// "Where does CLIP look?": CLIPSeg turns a phrase into a heatmap over the photo.
import { setupLoader, registerDisposer } from "./loader.js";
import { LOOK_PHOTOS } from "./look-photos.js";

const root = document.getElementById("look");
const ui = root.querySelector(".look-ui");
const canvas = root.querySelector(".look-canvas");
const busy = root.querySelector(".look-busy");
const form = root.querySelector(".look-form");
const input = form.querySelector("input");
const suggest = root.querySelector(".look-suggest");
const scoreEl = root.querySelector(".look-score");
const thumbs = root.querySelector(".look-thumbs");
const SEND = 352; // CLIPSeg's input size

// ---------- worker ----------
let worker = null;
let ready = null;
let reqId = 0;
const pending = new Map();
const listeners = new Set();

function call(type, payload = {}, transfer = []) {
    if (!worker) return Promise.reject(new Error("CLIPSeg is not loaded"));
    return new Promise((resolve, reject) => {
        const id = ++reqId;
        pending.set(id, { resolve, reject });
        worker.postMessage({ id, type, ...payload }, transfer);
    });
}

function load(report) {
    listeners.add(report);
    if (!ready) {
        worker = new Worker(new URL("./seg-worker.js", import.meta.url), { type: "module" });
        worker.onmessage = ({ data }) => {
            if (data.type === "progress") {
                const mb = (x) => Math.round(x / 1e6);
                listeners.forEach((fn) => fn(data.loaded / data.total, `Downloading CLIPSeg: ${mb(data.loaded)} / ${mb(data.total)} MB`));
                return;
            }
            const p = pending.get(data.id);
            if (!p) return;
            pending.delete(data.id);
            if (data.type === "error") p.reject(new Error(data.message));
            else p.resolve(data.result);
        };
        ready = call("load");
        ready.catch(() => { ready = null; if (worker) worker.terminate(); worker = null; });
    }
    return ready.finally(() => listeners.delete(report));
}

registerDisposer("seg", async () => {
    if (worker) worker.terminate();
    worker = null;
    ready = null;
    pending.forEach((p) => p.reject(new Error("unloaded")));
    pending.clear();
});

// ---------- state ----------
let img = null;
let imgKey = null;
let heat = null;      // { heat: Float32Array, w, h } for the current photo + phrase
let phrase = "";
let running = false;  // a request is with the worker
let wanted = null;    // the latest request; older ones are simply dropped

const sigmoid = (x) => 1 / (1 + Math.exp(-x));

// Transparent -> red -> orange -> yellow.
function color(v) {
    const stops = [[0, [220, 38, 38]], [0.55, [249, 115, 22]], [1, [253, 224, 71]]];
    for (let i = 1; i < stops.length; i++) {
        if (v <= stops[i][0]) {
            const [a, ca] = stops[i - 1], [b, cb] = stops[i];
            const t = (v - a) / (b - a);
            return ca.map((c, k) => Math.round(c + t * (cb[k] - c)));
        }
    }
    return stops[stops.length - 1][1];
}

function draw() {
    if (!img) return;
    const dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth;
    const h = Math.round(w * img.naturalHeight / img.naturalWidth);
    canvas.style.height = h + "px";
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.drawImage(img, 0, 0, w, h);
    if (!heat) return;

    const probs = Float32Array.from(heat.heat, sigmoid);
    let peak = 0;
    for (let i = 0; i < probs.length; i++) if (probs[i] > peak) peak = probs[i];
    // Stretch to the peak, but keep weak matches faint.
    const gain = Math.min(1, peak / 0.25);
    const floor = 0.3 * peak;

    ctx.fillStyle = "rgba(10, 10, 14, 0.35)";
    ctx.fillRect(0, 0, w, h);

    const map = document.createElement("canvas");
    map.width = heat.w;
    map.height = heat.h;
    const mctx = map.getContext("2d");
    const data = mctx.createImageData(heat.w, heat.h);
    for (let i = 0; i < probs.length; i++) {
        const v = Math.max(0, Math.min(1, (probs[i] - floor) / (peak - floor || 1))) * gain;
        const [r, g, b] = color(v);
        data.data[i * 4] = r;
        data.data[i * 4 + 1] = g;
        data.data[i * 4 + 2] = b;
        data.data[i * 4 + 3] = Math.round(255 * Math.min(0.78, v * 1.1));
    }
    mctx.putImageData(data, 0, 0);
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = "high";
    ctx.filter = `blur(${Math.max(4, Math.round(w / 70))}px)`;
    ctx.drawImage(map, 0, 0, w, h);
    ctx.filter = "none";

    const pct = Math.round(peak * 100);
    const verdict = peak > 0.35 ? "Clear match: the model is confident about where it is."
        : peak > 0.15 ? "Partial match: it sees something related."
        : "Weak match: it probably isn't in the photo.";
    scoreEl.innerHTML = `<span class="look-phrase"></span>
        <span class="look-num">peak match <b>${pct}%</b></span>
        <span class="look-bar"><span style="width:${pct}%"></span></span>
        <span class="look-hint">${verdict}</span>`;
    scoreEl.querySelector(".look-phrase").textContent = "“" + phrase + "”";
}

// Send only the most recent request; anything requested meanwhile replaces it.
async function pump() {
    if (running || !wanted || !worker) return;
    const job = wanted;
    wanted = null;
    running = true;
    busy.hidden = false;
    try {
        const result = await call("seg", job.payload, job.transfer);
        if (job.key === imgKey && job.text === phrase) {
            heat = result;
            draw();
        }
    } catch (e) {
        if (worker) console.warn("CLIPSeg request failed:", e.message);
    }
    running = false;
    if (wanted) pump();
    else busy.hidden = true;
}

function request() {
    if (!img || !phrase) return;
    const c = document.createElement("canvas");
    c.width = c.height = SEND;
    const cx = c.getContext("2d", { willReadFrequently: true });
    cx.drawImage(img, 0, 0, SEND, SEND);
    const pixels = cx.getImageData(0, 0, SEND, SEND).data.buffer;
    wanted = {
        key: imgKey,
        text: phrase,
        payload: { key: imgKey, text: "a photo of " + phrase, pixels, width: SEND, height: SEND },
        transfer: [pixels],
    };
    pump();
}

function setPhrase(p) {
    phrase = p.trim();
    if (!phrase) return;
    input.value = phrase;
    suggest.querySelectorAll(".pg-chip").forEach((b) => b.classList.toggle("active", b.textContent === phrase));
    request();
}

let keyCounter = 0;
async function selectPhoto(src, phrases, el) {
    thumbs.querySelectorAll("button").forEach((b) => b.classList.toggle("active", b === el));
    const im = await new Promise((res, rej) => {
        const x = new Image();
        x.onload = () => res(x);
        x.onerror = rej;
        x.src = src;
    });
    img = im;
    imgKey = "img" + ++keyCounter;
    heat = null;
    scoreEl.replaceChildren();
    suggest.replaceChildren(...phrases.map((p) => {
        const b = document.createElement("button");
        b.type = "button";
        b.className = "pg-chip";
        b.textContent = p;
        b.addEventListener("click", () => setPhrase(p));
        return b;
    }));
    draw();
    if (phrases.length) setPhrase(phrases[0]);
    else if (phrase) setPhrase(phrase);
    else input.focus({ preventScroll: true });
}

LOOK_PHOTOS.forEach((p) => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "look-thumb";
    b.title = "Photo: " + p.author + " (Unsplash)";
    b.innerHTML = `<img src="${p.src}" alt="">`;
    b.addEventListener("click", () => selectPhoto(p.src, p.phrases, b));
    thumbs.appendChild(b);
});

form.addEventListener("submit", (e) => {
    e.preventDefault();
    setPhrase(input.value);
});

let typing = null;
input.addEventListener("input", () => {
    clearTimeout(typing);
    typing = setTimeout(() => { if (input.value.trim().length > 1) setPhrase(input.value); }, 450);
});

root.querySelector("[data-photo]").addEventListener("change", (e) => {
    const file = e.target.files[0];
    e.target.value = "";
    if (file) selectPhoto(URL.createObjectURL(file), [], null);
});

window.addEventListener("resize", draw);

setupLoader(root, {
    group: "seg",
    cacheNames: ["transformers-cache"],
    load: (report) => load(report),
    done: () => {
        ui.hidden = false;
        selectPhoto(LOOK_PHOTOS[0].src, LOOK_PHOTOS[0].phrases, thumbs.querySelector("button"));
    },
    teardown: () => {
        ui.hidden = true;
        busy.hidden = true;
        wanted = null;
        running = false;
        heat = null;
    },
});
