// Shared Chronos-Bolt worker for the forecasting and anomaly demos (loader group "ts").
import { registerDisposer } from "./loader.js";

export const TS_CACHE = ["chronos-bolt-tiny"];
let worker = null, ready = null, seq = 0;
const pending = new Map();

function call(type, payload, onProgress) {
    return new Promise((resolve, reject) => {
        const id = ++seq;
        pending.set(id, { resolve, reject, onProgress });
        worker.postMessage({ id, type, ...payload });
    });
}

export function loadTS(report) {
    if (ready) return ready;
    worker = new Worker(new URL("./ts-worker.js", import.meta.url), { type: "module" });
    worker.onmessage = ({ data }) => {
        const p = pending.get(data.id);
        if (!p) return;
        if ("progress" in data) { if (p.onProgress) p.onProgress(data.progress, data.text); return; }
        pending.delete(data.id);
        data.error ? p.reject(new Error(data.error)) : p.resolve(data.result);
    };
    worker.onerror = (e) => pending.forEach((p) => p.reject(new Error(e.message || "Worker error")));
    ready = call("load", {}, report).catch((e) => { dispose(); throw e; });
    return ready;
}

// series: array of arrays (NaN allowed). Returns per series: 9 quantile rows (0.1..0.9) of length h.
export function forecast(series, h) {
    if (!worker) return Promise.reject(new Error("Model not loaded"));
    return call("forecast", { series, h });
}

function dispose() {
    if (worker) worker.terminate();
    worker = null;
    ready = null;
    pending.forEach((p) => p.reject(new Error("Unloaded")));
    pending.clear();
}
registerDisposer("ts", async () => dispose());
