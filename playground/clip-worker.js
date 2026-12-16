// Runs CLIP off the main thread, so the page never freezes while it scores images.
import {
    AutoTokenizer, AutoProcessor, CLIPTextModelWithProjection, CLIPVisionModelWithProjection, RawImage,
} from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2";

const MODEL = "Xenova/clip-vit-base-patch32";
let m = null;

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

self.onmessage = async ({ data }) => {
    const { id, type } = data;
    try {
        if (type === "load") {
            const files = new Map();
            const progress_callback = (p) => {
                if (p.status !== "progress" || !p.total) return;
                files.set(p.file, [p.loaded, p.total]);
                let loaded = 0, total = 0;
                files.forEach(([l, t]) => { loaded += l; total += t; });
                self.postMessage({ id, type: "progress", loaded, total });
            };
            const opts = { dtype: "q8", progress_callback };
            const [tokenizer, processor, textModel, visionModel] = await Promise.all([
                AutoTokenizer.from_pretrained(MODEL),
                AutoProcessor.from_pretrained(MODEL),
                CLIPTextModelWithProjection.from_pretrained(MODEL, opts),
                CLIPVisionModelWithProjection.from_pretrained(MODEL, opts),
            ]);
            m = { tokenizer, processor, textModel, visionModel };
            self.postMessage({ id, type: "done" });
        } else if (type === "text") {
            const inputs = m.tokenizer(data.texts, { padding: true, truncation: true });
            const { text_embeds } = await m.textModel(inputs);
            self.postMessage({ id, type: "done", result: rows(text_embeds) });
        } else if (type === "images") {
            const images = data.images.map((buf) => new RawImage(new Uint8ClampedArray(buf), data.size, data.size, 4).rgb());
            const inputs = await m.processor(images);
            const { image_embeds } = await m.visionModel(inputs);
            self.postMessage({ id, type: "done", result: rows(image_embeds) });
        }
    } catch (e) {
        self.postMessage({ id, type: "error", message: e && e.message ? e.message : String(e) });
    }
};
