// Chronos-Bolt Tiny (Amazon, Apache-2.0) as one ONNX graph, run with ONNX Runtime Web on the CPU.
// Input: the latest 512 values (left-padded with NaN). Output: 9 quantiles (0.1 ... 0.9) for 64 steps,
// in the series' own units. Browser export: huggingface.co/TSFM-ai/chronos-bolt-tiny-onnx-browser
import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.wasm.min.mjs";

ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
ort.env.wasm.numThreads = 1;

const MODEL_URL = "https://huggingface.co/TSFM-ai/chronos-bolt-tiny-onnx-browser/resolve/0feaee0c7c2919f78e63a843136d1f21aa984eff/model.onnx";
const CACHE = "chronos-bolt-tiny";
const CTX = 512, H = 64, Q = 9;
let session = null;

async function fetchModel(progress) {
    let cache = null;
    try { cache = await caches.open(CACHE); } catch (e) { /* no Cache API */ }
    if (cache) {
        const hit = await cache.match(MODEL_URL);
        if (hit) {
            const buf = await hit.arrayBuffer();
            if (buf.byteLength > 1e6) return buf;       // ignore an empty or cut-off copy
            await cache.delete(MODEL_URL);
        }
    }
    const res = await fetch(MODEL_URL);
    if (!res.ok) throw new Error("Download failed (" + res.status + ")");
    const total = +res.headers.get("content-length") || 35e6;
    const reader = res.body.getReader();
    const parts = [];
    let got = 0;
    for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        parts.push(value);
        got += value.length;
        progress(Math.min(0.97, got / total), "Downloading Chronos-Bolt Tiny… " + Math.round(got / 1e6) + " MB");
    }
    const blob = new Blob(parts);
    if (cache) { try { await cache.put(MODEL_URL, new Response(blob)); } catch (e) { /* quota */ } }
    return blob.arrayBuffer();
}

async function forecastOne(values) {
    const ctx = new Float32Array(CTX).fill(NaN);
    const v = values.slice(-CTX);
    for (let i = 0; i < v.length; i++) ctx[CTX - v.length + i] = v[i] == null ? NaN : v[i];
    const out = await session.run({ context: new ort.Tensor("float32", ctx, [1, CTX]) });
    return out.quantile_preds.data;   // [1, 9, 64] flattened
}

onmessage = async ({ data }) => {
    const { id, type } = data;
    try {
        if (type === "load") {
            const buf = await fetchModel((p, text) => postMessage({ id, progress: p, text }));
            postMessage({ id, progress: 0.98, text: "Starting the model…" });
            session = await ort.InferenceSession.create(buf, { executionProviders: ["wasm"] });
            postMessage({ id, result: true });
        } else if (type === "forecast") {
            // data.series: list of arrays; returns, per series, 9 quantile rows of length h
            const h = Math.min(H, data.h || H);
            const results = [];
            for (const s of data.series) {
                const q = await forecastOne(s);
                const rows = [];
                for (let k = 0; k < Q; k++) rows.push(Array.from(q.subarray(k * H, k * H + h)));
                results.push(rows);
            }
            postMessage({ id, result: results });
        }
    } catch (e) {
        postMessage({ id, error: String(e && e.message ? e.message : e) });
    }
};
