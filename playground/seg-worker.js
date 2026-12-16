// Runs CLIPSeg off the main thread: one forward pass turns (photo, phrase) into a 352x352 heatmap.
import {
    AutoTokenizer, AutoProcessor, CLIPSegForImageSegmentation, RawImage,
} from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2";

const MODEL = "Xenova/clipseg-rd64-refined";
let m = null;
let lastKey = null;
let lastPixels = null;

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
            const [tokenizer, processor, model] = await Promise.all([
                AutoTokenizer.from_pretrained(MODEL),
                AutoProcessor.from_pretrained(MODEL),
                CLIPSegForImageSegmentation.from_pretrained(MODEL, { dtype: "q8", progress_callback }),
            ]);
            m = { tokenizer, processor, model };
            self.postMessage({ id, type: "done" });
        } else if (type === "seg") {
            // Re-use the processed photo when only the phrase changes.
            if (data.key !== lastKey) {
                const image = new RawImage(new Uint8ClampedArray(data.pixels), data.width, data.height, 4).rgb();
                lastPixels = await m.processor(image);
                lastKey = data.key;
            }
            const text = m.tokenizer([data.text], { padding: true, truncation: true });
            const { logits } = await m.model({ ...text, ...lastPixels });
            const [h, w] = logits.dims.slice(-2);
            const heat = new Float32Array(logits.data.slice(0, h * w));
            self.postMessage({ id, type: "done", result: { heat, w, h } }, [heat.buffer]);
        }
    } catch (e) {
        self.postMessage({ id, type: "error", message: e && e.message ? e.message : String(e) });
    }
};
