// Two CLIP demos sharing one model: zero-shot frame-by-frame video labelling,
// and "Where does CLIP look?" (crop-based text-to-region heatmaps).
import { setupLoader, registerDisposer } from "./loader.js";
import { LOOK_PHOTOS } from "./look-photos.js";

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
// Where does CLIP look?
// =====================================================================
(() => {
    const root = document.getElementById("look");
    const ui = root.querySelector(".look-ui");
    const canvas = root.querySelector(".look-canvas");
    const busy = root.querySelector(".look-busy");
    const busyText = busy.querySelector("span");
    const form = root.querySelector(".look-form");
    const input = form.querySelector("input");
    const suggest = root.querySelector(".look-suggest");
    const scoreEl = root.querySelector(".look-score");
    const thumbs = root.querySelector(".look-thumbs");
    const CROP = document.createElement("canvas");
    CROP.width = CROP.height = 224;
    const cctx = CROP.getContext("2d", { willReadFrequently: true });

    let img = null;          // current HTMLImageElement
    let crops = [];          // { x, y, s, emb }
    let whole = null;        // embedding of the whole photo
    let textEmb = null;
    let phrase = "";
    let token = 0;           // cancels work for a previous photo
    let tf = null;

    function cropBoxes(W, H) {
        const boxes = [];
        for (const frac of [0.32, 0.55]) {
            const s = Math.round(frac * Math.min(W, H));
            const stride = s / 2;
            const nx = Math.ceil((W - s) / stride) + 1, ny = Math.ceil((H - s) / stride) + 1;
            for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
                boxes.push({
                    x: nx > 1 ? Math.round(i * (W - s) / (nx - 1)) : 0,
                    y: ny > 1 ? Math.round(j * (H - s) / (ny - 1)) : 0,
                    s,
                });
            }
        }
        // Score small crops first, centre outwards, so the picture fills in nicely.
        return boxes.sort((a, b) => a.s - b.s);
    }

    function draw() {
        if (!img) return;
        const dpr = window.devicePixelRatio || 1;
        const w = canvas.clientWidth, h = Math.round(w * img.naturalHeight / img.naturalWidth);
        canvas.style.height = h + "px";
        canvas.width = Math.round(w * dpr);
        canvas.height = Math.round(h * dpr);
        const ctx = canvas.getContext("2d");
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        ctx.drawImage(img, 0, 0, w, h);

        const scored = crops.filter((c) => c.emb);
        if (!textEmb || !scored.length) return;

        const W = img.naturalWidth, H = img.naturalHeight, k = w / W;
        const sims = scored.map((c) => dot(textEmb, c.emb));
        const lo = Math.min(...sims), hi = Math.max(...sims);
        const GX = 48, GY = Math.round(48 * H / W);
        // Each cell takes its best-matching covering crop (small crops count fully, large ones a bit less).
        const val = new Float32Array(GX * GY);
        const small = Math.min(...scored.map((c) => c.s));
        scored.forEach((c, n) => {
            const z = (hi > lo ? (sims[n] - lo) / (hi - lo) : 0) * (c.s === small ? 1 : 0.85);
            const x0 = Math.floor(c.x / W * GX), x1 = Math.ceil((c.x + c.s) / W * GX);
            const y0 = Math.floor(c.y / H * GY), y1 = Math.ceil((c.y + c.s) / H * GY);
            for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) {
                val[y * GX + x] = Math.max(val[y * GX + x], z);
            }
        });
        let mx = 0;
        for (let i = 0; i < val.length; i++) mx = Math.max(mx, val[i]);

        // Dim everything, then let the matching regions through.
        const mask = document.createElement("canvas");
        mask.width = GX;
        mask.height = GY;
        const mctx = mask.getContext("2d");
        const data = mctx.createImageData(GX, GY);
        for (let i = 0; i < val.length; i++) {
            const v = mx ? Math.pow(val[i] / mx, 3) : 0;
            data.data[i * 4] = 12;
            data.data[i * 4 + 1] = 14;
            data.data[i * 4 + 2] = 22;
            data.data[i * 4 + 3] = Math.round(255 * 0.86 * (1 - v));
        }
        mctx.putImageData(data, 0, 0);
        ctx.imageSmoothingEnabled = true;
        ctx.imageSmoothingQuality = "high";
        ctx.drawImage(mask, 0, 0, w, h);

        // Outline the single best crop.
        const best = scored[sims.indexOf(hi)];
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 2;
        ctx.setLineDash([6, 5]);
        ctx.beginPath();
        ctx.roundRect(best.x * k, best.y * k, best.s * k, best.s * k, 10);
        ctx.stroke();
        ctx.setLineDash([]);

        const full = whole ? dot(textEmb, whole) : null;
        scoreEl.innerHTML = `<span class="look-phrase"></span><span class="look-num">best region <b>${hi.toFixed(3)}</b></span>` +
            (full != null ? `<span class="look-num">whole photo <b>${full.toFixed(3)}</b></span>` : "") +
            `<span class="look-hint">${hi - (full ?? hi) > 0.02 ? "A crop matches better than the whole photo: CLIP found it locally." : "Similar scores everywhere: the phrase fits the scene as a whole, or isn't there."}</span>`;
        scoreEl.querySelector(".look-phrase").textContent = "\u201c" + phrase + "\u201d";
    }

    async function setPhrase(p) {
        phrase = p.trim();
        if (!phrase) return;
        input.value = phrase;
        suggest.querySelectorAll(".pg-chip").forEach((b) => b.classList.toggle("active", b.textContent === phrase));
        [textEmb] = await embedTexts(["a photo of " + phrase]);
        draw();
    }

    async function embedCanvas() {
        return embedImage(tf.RawImage.fromCanvas(CROP));
    }

    async function selectPhoto(src, phrases, el) {
        const my = ++token;
        thumbs.querySelectorAll("button").forEach((b) => b.classList.toggle("active", b === el));
        img = await new Promise((res, rej) => {
            const im = new Image();
            im.onload = () => res(im);
            im.onerror = rej;
            im.src = src;
        });
        if (my !== token) return;
        crops = cropBoxes(img.naturalWidth, img.naturalHeight);
        whole = null;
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
        if (phrases.length) await setPhrase(phrases[0]);
        else { textEmb = null; input.value = ""; input.focus({ preventScroll: true }); }

        busy.hidden = false;
        const W = img.naturalWidth, H = img.naturalHeight, side = Math.min(W, H);
        cctx.drawImage(img, (W - side) / 2, (H - side) / 2, side, side, 0, 0, 224, 224);
        try {
            whole = await embedCanvas();
            for (let n = 0; n < crops.length; n++) {
                if (my !== token) return;
                busyText.textContent = `Scoring crops ${n + 1} / ${crops.length}`;
                const c = crops[n];
                cctx.drawImage(img, c.x, c.y, c.s, c.s, 0, 0, 224, 224);
                c.emb = await embedCanvas();
                if (n % 3 === 2 || n === crops.length - 1) draw();
            }
        } catch {
            return; // model unloaded mid-way
        }
        if (my === token) busy.hidden = true;
    }

    LOOK_PHOTOS.forEach((p, i) => {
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

    root.querySelector("[data-photo]").addEventListener("change", (e) => {
        const file = e.target.files[0];
        e.target.value = "";
        if (file) selectPhoto(URL.createObjectURL(file), [], null);
    });

    window.addEventListener("resize", draw);

    setupLoader(root, {
        group: "clip",
        cacheNames: ["transformers-cache"],
        load: async (report) => {
            tf = (await loadClip(report)).tf;
        },
        done: () => {
            ui.hidden = false;
            const first = thumbs.querySelector("button");
            selectPhoto(LOOK_PHOTOS[0].src, LOOK_PHOTOS[0].phrases, first);
        },
        teardown: () => {
            token++;
            ui.hidden = true;
            busy.hidden = true;
            textEmb = null;
        },
    });
})();
