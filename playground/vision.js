// Zero-shot frame-by-frame video labelling with CLIP, running in a Web Worker.
import { setupLoader, registerDisposer } from "./loader.js";

const LOGIT_SCALE = 100;
const SIZE = 224;

// ---------- shared CLIP, running in a Web Worker ----------
let worker = null;
let ready = null;
let reqId = 0;
const pending = new Map();
const listeners = new Set();

function call(type, payload = {}, transfer = []) {
    if (!worker) return Promise.reject(new Error("CLIP is not loaded"));
    return new Promise((resolve, reject) => {
        const id = ++reqId;
        pending.set(id, { resolve, reject });
        worker.postMessage({ id, type, ...payload }, transfer);
    });
}

function onMessage({ data }) {
    const { id, type } = data;
    if (type === "progress") {
        const mb = (x) => Math.round(x / 1e6);
        listeners.forEach((fn) => fn(data.loaded / data.total, `Downloading CLIP: ${mb(data.loaded)} / ${mb(data.total)} MB`));
        return;
    }
    const p = pending.get(id);
    if (!p) return;
    pending.delete(id);
    if (type === "error") p.reject(new Error(data.message));
    else p.resolve(data.result);
}

function loadClip(report) {
    listeners.add(report);
    if (!ready) {
        worker = new Worker(new URL("./clip-worker.js", import.meta.url), { type: "module" });
        worker.onmessage = onMessage;
        worker.onerror = (e) => pending.forEach((p) => p.reject(new Error(e.message || "CLIP worker failed")));
        ready = call("load");
        ready.catch(() => { ready = null; if (worker) worker.terminate(); worker = null; });
    }
    return ready.finally(() => listeners.delete(report));
}

registerDisposer("clip", async () => {
    if (worker) worker.terminate();
    worker = null;
    ready = null;
    pending.forEach((p) => p.reject(new Error("CLIP was unloaded")));
    pending.clear();
});

const embedTexts = (texts) => call("text", { texts });

// Embed one or more 224x224 canvases (or ImageData) in a single batch.
async function embedPixels(list) {
    const buffers = list.map((x) => x.data.buffer);
    return call("images", { images: buffers, size: SIZE }, buffers);
}

const dot = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };

function softmax(xs) {
    const m = Math.max(...xs);
    const e = xs.map((x) => Math.exp(x - m));
    const s = e.reduce((a, b) => a + b, 0);
    return e.map((x) => x / s);
}

const PALETTE = ["#2a5bd7", "#d97706", "#7445b8", "#0f9d74", "#dc4c3e", "#0891b2", "#a16207", "#52525b"];

// =====================================================================
// 02 · Video
// =====================================================================
(() => {
    const root = document.getElementById("video");
    const ui = root.querySelector(".video-ui");
    const labelList = root.querySelector(".label-list");
    const labelForm = root.querySelector(".label-form");
    const video = root.querySelector("video");
    const empty = root.querySelector(".video-empty");
    const stopBtn = root.querySelector("[data-stop]");
    const bars = root.querySelector(".score-bars");
    const fpsEl = root.querySelector(".fps");
    const timeline = root.querySelector(".timeline");
    const WINDOW_MS = 30000;

    let labels = [];          // { text, color, emb }
    let colorIdx = 0;
    let running = false;
    let stream = null;
    let history = [];         // { t, text, color, p }
    let smooth = null;
    const frame = document.createElement("canvas");
    frame.width = frame.height = 224;
    const fctx = frame.getContext("2d", { willReadFrequently: true });

    async function setLabels(texts) {
        const embs = await embedTexts(texts.map((t) => "a photo of " + t));
        labels = texts.map((text, i) => {
            const old = labels.find((l) => l.text === text);
            return { text, color: old ? old.color : PALETTE[colorIdx++ % PALETTE.length], emb: embs[i] };
        });
        renderLabels();
        renderBars(labels.map(() => 0));
    }

    function renderLabels() {
        labelList.replaceChildren(...labels.map((l) => {
            const chip = document.createElement("span");
            chip.className = "label-chip";
            chip.style.setProperty("--c", l.color);
            chip.append(l.text);
            const x = document.createElement("button");
            x.type = "button";
            x.setAttribute("aria-label", "Remove " + l.text);
            x.textContent = "×";
            x.addEventListener("click", () => {
                if (labels.length <= 2) return;
                setLabels(labels.filter((o) => o !== l).map((o) => o.text));
            });
            chip.append(x);
            return chip;
        }));
    }

    function renderBars(probs) {
        const best = probs.indexOf(Math.max(...probs));
        bars.replaceChildren(...labels.map((l, i) => {
            const row = document.createElement("div");
            row.className = "score-row" + (i === best && probs[i] > 0 ? " best" : "");
            row.style.setProperty("--c", l.color);
            row.innerHTML = `<span class="score-label"></span><span class="score-track"><span class="score-fill" style="width:${(probs[i] * 100).toFixed(1)}%"></span></span><span class="score-val">${probs[i].toFixed(2)}</span>`;
            row.querySelector(".score-label").textContent = l.text;
            return row;
        }));
    }

    function drawTimeline() {
        const dpr = window.devicePixelRatio || 1;
        const w = timeline.clientWidth, h = timeline.clientHeight;
        if (timeline.width !== w * dpr) { timeline.width = w * dpr; timeline.height = h * dpr; }
        const ctx = timeline.getContext("2d");
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        ctx.clearRect(0, 0, w, h);
        ctx.fillStyle = getComputedStyle(document.documentElement).getPropertyValue("--track").trim() || "#f1f1f4";
        ctx.fillRect(0, 0, w, h);
        const now = performance.now();
        history = history.filter((e) => now - e.t < WINDOW_MS + 2000);
        const x = (t) => w - ((now - t) / WINDOW_MS) * w;
        for (let i = 0; i < history.length; i++) {
            const e = history[i];
            const x0 = Math.max(0, x(e.t));
            const x1 = i + 1 < history.length ? x(history[i + 1].t) : w;
            ctx.globalAlpha = 0.35 + 0.65 * e.p;
            ctx.fillStyle = e.color;
            ctx.fillRect(x0, 0, Math.max(1, x1 - x0), h);
        }
        ctx.globalAlpha = 1;
    }

    async function loop() {
        let last = performance.now();
        while (running) {
            if (video.readyState >= 2 && labels.length) {
                const vw = video.videoWidth, vh = video.videoHeight, s = Math.min(vw, vh);
                fctx.drawImage(video, (vw - s) / 2, (vh - s) / 2, s, s, 0, 0, 224, 224);
                let emb;
                try { [emb] = await embedPixels([fctx.getImageData(0, 0, SIZE, SIZE)]); } catch { break; }
                if (!running) break;
                const raw = softmax(labels.map((l) => LOGIT_SCALE * dot(emb, l.emb)));
                // Light temporal smoothing across frames.
                smooth = smooth && smooth.length === raw.length ? smooth.map((s, i) => 0.5 * s + 0.5 * raw[i]) : raw;
                const probs = smooth;
                renderBars(probs);
                const best = probs.indexOf(Math.max(...probs));
                history.push({ t: performance.now(), text: labels[best].text, color: labels[best].color, p: probs[best] });
                drawTimeline();
                const now = performance.now();
                fpsEl.textContent = `${(1000 / (now - last)).toFixed(1)} frames/s scored on your device`;
                last = now;
            }
            // At most ~4 frames per second, leaving the CPU free for everything else.
            await new Promise((r) => setTimeout(r, 250));
        }
    }

    function start() {
        empty.hidden = true;
        stopBtn.hidden = false;
        running = true;
        history = [];
        smooth = null;
        loop();
    }

    function stop() {
        running = false;
        video.pause();
        if (stream) { stream.getTracks().forEach((t) => t.stop()); stream = null; }
        if (video.src) { URL.revokeObjectURL(video.src); video.removeAttribute("src"); }
        video.srcObject = null;
        empty.hidden = false;
        stopBtn.hidden = true;
    }

    root.querySelector("[data-webcam]").addEventListener("click", async () => {
        try {
            stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 }, audio: false });
            video.srcObject = stream;
            await video.play();
            start();
        } catch (e) {
            fpsEl.textContent = "Couldn't open the webcam: " + e.message;
        }
    });

    root.querySelector("[data-file]").addEventListener("change", async (e) => {
        const file = e.target.files[0];
        if (!file) return;
        video.srcObject = null;
        video.src = URL.createObjectURL(file);
        video.loop = true;
        await video.play();
        start();
        e.target.value = "";
    });

    stopBtn.addEventListener("click", stop);

    labelForm.addEventListener("submit", (e) => {
        e.preventDefault();
        const inp = labelForm.querySelector("input");
        const t = inp.value.trim();
        inp.value = "";
        if (!t || labels.some((l) => l.text === t) || labels.length >= PALETTE.length) return;
        setLabels([...labels.map((l) => l.text), t]);
    });

    window.addEventListener("resize", drawTimeline);

    setupLoader(root, {
        group: "clip",
        cacheNames: ["transformers-cache"],
        load: async (report) => {
            await loadClip(report);
            report(1, "Encoding labels…");
            await setLabels(["a person waving", "a person holding a phone", "a person drinking from a cup", "a person giving a thumbs up", "a person sitting still"]);
        },
        done: () => { ui.hidden = false; drawTimeline(); },
        teardown: () => { stop(); ui.hidden = true; history = []; },
    });
})();
