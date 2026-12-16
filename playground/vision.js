// 02 · Zero-shot frame-by-frame video labelling, and
// 03 · a joint text-image embedding map. Both use one CLIP model, loaded once.
import { setupLoader, registerDisposer } from "./loader.js";
import { PHOTOS } from "./photos.js";

const TRANSFORMERS = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2";
const MODEL = "Xenova/clip-vit-base-patch32";
const LOGIT_SCALE = 100;

// ---------- shared CLIP ----------
let clipPromise = null;
const listeners = new Set();

function loadClip(report) {
    listeners.add(report);
    if (!clipPromise) {
        clipPromise = (async () => {
            const tf = await import(TRANSFORMERS);
            const files = new Map();
            const progress_callback = (p) => {
                if (p.status === "progress" && p.total) files.set(p.file, [p.loaded, p.total]);
                let loaded = 0, total = 0;
                files.forEach(([l, t]) => { loaded += l; total += t; });
                const mb = (x) => Math.round(x / 1e6);
                if (total) listeners.forEach((fn) => fn(loaded / total, `Downloading CLIP: ${mb(loaded)} / ${mb(total)} MB`));
            };
            const opts = { dtype: "q8", progress_callback };
            const [tokenizer, processor, textModel, visionModel] = await Promise.all([
                tf.AutoTokenizer.from_pretrained(MODEL),
                tf.AutoProcessor.from_pretrained(MODEL),
                tf.CLIPTextModelWithProjection.from_pretrained(MODEL, opts),
                tf.CLIPVisionModelWithProjection.from_pretrained(MODEL, opts),
            ]);
            return { tf, tokenizer, processor, textModel, visionModel };
        })();
        clipPromise.catch(() => { clipPromise = null; });
    }
    return clipPromise.finally(() => listeners.delete(report));
}

registerDisposer("clip", async () => {
    const p = clipPromise;
    clipPromise = null;
    if (!p) return;
    try {
        const m = await p;
        await Promise.all([m.textModel.dispose(), m.visionModel.dispose()]);
    } catch (e) {
        console.warn(e);
    }
});

function rows(tensor) {
    const [n, d] = tensor.dims;
    const out = [];
    for (let i = 0; i < n; i++) {
        const v = tensor.data.slice(i * d, (i + 1) * d);
        let norm = 0;
        for (let j = 0; j < d; j++) norm += v[j] * v[j];
        norm = Math.sqrt(norm);
        for (let j = 0; j < d; j++) v[j] /= norm;
        out.push(v);
    }
    return out;
}

async function embedTexts(texts) {
    if (!clipPromise) throw new Error("CLIP is not loaded");
    const { tokenizer, textModel } = await clipPromise;
    const inputs = tokenizer(texts, { padding: true, truncation: true });
    const { text_embeds } = await textModel(inputs);
    return rows(text_embeds);
}

async function embedImage(image) {
    if (!clipPromise) throw new Error("CLIP is not loaded");
    const { processor, visionModel } = await clipPromise;
    const inputs = await processor(image);
    const { image_embeds } = await visionModel(inputs);
    return rows(image_embeds)[0];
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
        ctx.fillStyle = "#f1f1f4";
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
                const img = clipModule.RawImage.fromCanvas(frame);
                let emb;
                try { emb = await embedImage(img); } catch { break; }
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

    let clipModule = null;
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
            clipModule = (await loadClip(report)).tf;
            report(1, "Encoding labels…");
            await setLabels(["a person waving", "a person holding a phone", "a person drinking from a cup", "a person giving a thumbs up", "a person sitting still"]);
        },
        done: () => { ui.hidden = false; drawTimeline(); },
        teardown: () => { stop(); ui.hidden = true; history = []; },
    });
})();

// =====================================================================
// 03 · Embedding map
// =====================================================================

// Small exact t-SNE, enough for a few dozen points.
function tsne(X, { perplexity = 8, iters = 700, seed = 7 } = {}) {
    const n = X.length;
    let s = seed;
    const rand = () => ((s = (s * 16807) % 2147483647) / 2147483647);
    const gauss = () => Math.sqrt(-2 * Math.log(rand() + 1e-12)) * Math.cos(2 * Math.PI * rand());

    const D = X.map((a) => X.map((b) => Math.max(0, 2 - 2 * dot(a, b))));
    const P = Array.from({ length: n }, () => new Float64Array(n));
    const H = Math.log(perplexity);
    for (let i = 0; i < n; i++) {
        let lo = 0, hi = Infinity, beta = 1;
        for (let it = 0; it < 60; it++) {
            let sum = 0, hsum = 0;
            for (let j = 0; j < n; j++) {
                if (j === i) { P[i][j] = 0; continue; }
                P[i][j] = Math.exp(-D[i][j] * beta);
                sum += P[i][j];
            }
            for (let j = 0; j < n; j++) { P[i][j] /= sum || 1; if (P[i][j] > 1e-12) hsum -= P[i][j] * Math.log(P[i][j]); }
            if (Math.abs(hsum - H) < 1e-5) break;
            if (hsum > H) { lo = beta; beta = hi === Infinity ? beta * 2 : (beta + hi) / 2; }
            else { hi = beta; beta = (beta + lo) / 2; }
        }
    }
    const Ps = Array.from({ length: n }, (_, i) => Float64Array.from({ length: n }, (_, j) => Math.max((P[i][j] + P[j][i]) / (2 * n), 1e-12)));

    const Y = Array.from({ length: n }, () => [gauss() * 1e-2, gauss() * 1e-2]);
    const U = Array.from({ length: n }, () => [0, 0]);
    const G = Array.from({ length: n }, () => [1, 1]);
    for (let it = 0; it < iters; it++) {
        const exag = it < 120 ? 4 : 1;
        const mom = it < 250 ? 0.5 : 0.8;
        const num = Array.from({ length: n }, () => new Float64Array(n));
        let qsum = 0;
        for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) {
            const dx = Y[i][0] - Y[j][0], dy = Y[i][1] - Y[j][1];
            const q = 1 / (1 + dx * dx + dy * dy);
            num[i][j] = num[j][i] = q;
            qsum += 2 * q;
        }
        for (let i = 0; i < n; i++) {
            let gx = 0, gy = 0;
            for (let j = 0; j < n; j++) {
                if (i === j) continue;
                const m = (exag * Ps[i][j] - num[i][j] / qsum) * num[i][j];
                gx += 4 * m * (Y[i][0] - Y[j][0]);
                gy += 4 * m * (Y[i][1] - Y[j][1]);
            }
            const g = [gx, gy];
            for (let d = 0; d < 2; d++) {
                G[i][d] = Math.sign(g[d]) !== Math.sign(U[i][d]) ? G[i][d] + 0.2 : Math.max(0.01, G[i][d] * 0.8);
                U[i][d] = mom * U[i][d] - 100 * G[i][d] * g[d];
            }
        }
        let mx = 0, my = 0;
        for (let i = 0; i < n; i++) { Y[i][0] += U[i][0]; Y[i][1] += U[i][1]; mx += Y[i][0]; my += Y[i][1]; }
        for (let i = 0; i < n; i++) { Y[i][0] -= mx / n; Y[i][1] -= my / n; }
    }
    // Normalise into [0.06, 0.94].
    const xs = Y.map((p) => p[0]), ys = Y.map((p) => p[1]);
    const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
    return Y.map(([x, y]) => [0.06 + 0.88 * (x - x0) / (x1 - x0 || 1), 0.06 + 0.88 * (y - y0) / (y1 - y0 || 1)]);
}

(() => {
    const root = document.getElementById("map");
    const ui = root.querySelector(".map-ui");
    const canvas = root.querySelector(".map-canvas");
    const results = root.querySelector(".map-results");
    const form = root.querySelector(".map-form");
    let points = [];   // { emb, pos, el, photo }
    let pin = null;

    function place(el, [x, y]) {
        el.style.left = x * 100 + "%";
        el.style.top = y * 100 + "%";
    }

    function addThumb(src, title, pos, extra) {
        const el = document.createElement("img");
        el.src = src;
        el.alt = "";
        el.title = title;
        el.className = "map-thumb" + (extra ? " " + extra : "");
        place(el, pos);
        canvas.appendChild(el);
        return el;
    }

    function showNeighbours(emb, label, isText) {
        const ranked = points
            .map((p) => ({ p, s: dot(emb, p.emb) }))
            .filter((r) => !r.p.user || !isText)
            .sort((a, b) => b.s - a.s);
        const top = ranked.slice(0, 5);
        points.forEach((p) => p.el.classList.remove("hit", "dim"));
        points.forEach((p) => p.el.classList.add("dim"));
        top.forEach((r, i) => { r.p.el.classList.remove("dim"); r.p.el.classList.add("hit"); r.p.el.style.setProperty("--rank", i); });

        // Pin the query next to its closest photos (weighted by similarity).
        const near = top.slice(0, 3);
        const w = near.map((r) => Math.exp(LOGIT_SCALE * (r.s - near[0].s) / 10));
        const ws = w.reduce((a, b) => a + b, 0);
        const pos = [0, 1].map((d) => near.reduce((acc, r, i) => acc + r.p.pos[d] * w[i], 0) / ws);
        if (!pin) {
            pin = document.createElement("div");
            pin.className = "map-pin";
            canvas.appendChild(pin);
        }
        pin.textContent = label;
        place(pin, pos);

        results.replaceChildren(...top.map((r) => {
            const li = document.createElement("li");
            const im = document.createElement("img");
            im.src = r.p.el.src;
            im.alt = "";
            const sc = document.createElement("span");
            sc.textContent = "cos " + r.s.toFixed(3);
            li.append(im, sc);
            li.addEventListener("mouseenter", () => r.p.el.classList.add("focus"));
            li.addEventListener("mouseleave", () => r.p.el.classList.remove("focus"));
            return li;
        }));
        return pos;
    }

    async function query(text) {
        const [emb] = await embedTexts(["a photo of " + text]);
        showNeighbours(emb, "“" + text + "”", true);
    }

    form.addEventListener("submit", (e) => {
        e.preventDefault();
        const t = form.querySelector("input").value.trim();
        if (t) query(t);
    });
    root.querySelectorAll(".map-suggest .pg-chip").forEach((b) => b.addEventListener("click", () => {
        form.querySelector("input").value = b.textContent;
        query(b.textContent);
    }));

    root.querySelector("[data-photo]").addEventListener("change", async (e) => {
        const file = e.target.files[0];
        e.target.value = "";
        if (!file) return;
        const { tf } = await clipPromise;
        const url = URL.createObjectURL(file);
        const emb = await embedImage(await tf.RawImage.fromURL(url));
        const pos = showNeighbours(emb, "your photo", false);
        const jitter = pos.map((v) => Math.min(0.96, Math.max(0.04, v + 0.035)));
        const el = addThumb(url, "Your photo (stays on your device)", jitter, "user");
        points.push({ emb, pos: jitter, el, user: true });
        if (pin) place(pin, [jitter[0], Math.max(0.03, jitter[1] - 0.07)]);
    });

    canvas.addEventListener("click", (e) => {
        if (e.target !== canvas) return;
        points.forEach((p) => p.el.classList.remove("hit", "dim"));
        if (pin) { pin.remove(); pin = null; }
        results.replaceChildren();
    });

    setupLoader(root, {
        group: "clip",
        cacheNames: ["transformers-cache"],
        load: async (report) => {
            const { tf } = await loadClip(report);
            const embs = [];
            for (let i = 0; i < PHOTOS.length; i++) {
                report(i / PHOTOS.length, `Embedding photos: ${i + 1} / ${PHOTOS.length}`);
                const img = await tf.RawImage.fromURL(new URL(PHOTOS[i].src, import.meta.url).href);
                embs.push(await embedImage(img));
            }
            report(1, "Laying out the map with t-SNE…");
            await new Promise((r) => setTimeout(r, 30));
            const pos = tsne(embs);
            points = PHOTOS.map((ph, i) => ({
                emb: embs[i], pos: pos[i], photo: ph,
                el: addThumb(new URL(ph.src, import.meta.url).href, "Photo: " + ph.author + " (Unsplash)", pos[i]),
            }));
        },
        done: () => { ui.hidden = false; },
        teardown: () => {
            ui.hidden = true;
            points.forEach((p) => p.el.remove());
            points = [];
            if (pin) { pin.remove(); pin = null; }
            results.replaceChildren();
        },
    });
})();
