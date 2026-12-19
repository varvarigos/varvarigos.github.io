// 01 · An agent that answers questions about Andreas from his CV.
// Plan (LLM, JSON) -> search tool (BM25 over the CV) -> answer (LLM, streamed).
import { KB } from "./kb.js";
import { setupLoader, registerDisposer, deleteStores, track } from "./loader.js";

const MODEL = new URLSearchParams(location.search).get("agent_model") || "Qwen2.5-1.5B-Instruct-q4f16_1-MLC";
const WEBLLM = "https://esm.run/@mlc-ai/web-llm@0.2.89";

const root = document.getElementById("agent");
const chat = root.querySelector(".chat");
const logEl = root.querySelector(".chat-log");
const form = root.querySelector(".chat-form");
const input = form.querySelector("input");
let engine = null;
let worker = null;
let busy = false;
const history = [];

// ---------- search tool: BM25 over CV entries ----------
const STOP = new Set("a an and are as at be by did do does for from has have he him his how i in is it its of on or the to was were what when where which who why with about me tell".split(" "));
const SYN = { job: "experience", jobs: "experience", worked: "experience", work: "experience", internships: "internship",
    papers: "publication", paper: "publication", published: "publication", study: "education", studied: "education",
    school: "education", university: "education", degree: "education", speak: "languages", prize: "awards", won: "awards" };
const tokenize = (s) => s.toLowerCase().split(/[^a-z0-9+.-]+/)
    .map((w) => w.replace(/[.-]+$/, ""))
    .filter((w) => w && !STOP.has(w))
    .flatMap((w) => (SYN[w] ? [w, SYN[w]] : [w]))
    .map((w) => (w.length > 4 && w.endsWith("s") ? w.slice(0, -1) : w));

const docs = KB.map((d) => {
    const toks = [...tokenize(d.title), ...tokenize(d.tags), ...tokenize(d.tags), ...tokenize(d.text)];
    const tf = new Map();
    toks.forEach((t) => tf.set(t, (tf.get(t) || 0) + 1));
    return { d, tf, len: toks.length };
});
const avgLen = docs.reduce((s, x) => s + x.len, 0) / docs.length;
const df = new Map();
docs.forEach(({ tf }) => tf.forEach((_, t) => df.set(t, (df.get(t) || 0) + 1)));

function search(query, k = 3) {
    const q = [...new Set(tokenize(query))];
    return docs
        .map(({ d, tf, len }) => {
            let score = 0;
            for (const t of q) {
                const f = tf.get(t);
                if (!f) continue;
                const idf = Math.log(1 + (docs.length - df.get(t) + 0.5) / (df.get(t) + 0.5));
                score += idf * (f * 2.2) / (f + 1.2 * (0.25 + 0.75 * len / avgLen));
            }
            return { d, score };
        })
        .filter((r) => r.score > 0.5)
        .sort((a, b) => b.score - a.score)
        .slice(0, k);
}

// ---------- playful tools: answered without the language model ----------
const pick = (xs) => xs[Math.floor(Math.random() * xs.length)];
const TOOLS = {
    "fun-jokes": (d) => ({ call: "tell_joke()", text: "Here's one he would tell: \u201c" + pick(d.jokes) + "\u201d" }),
    "fun-hire": (d) => ({ call: "hiring_verdict()", text: d.opener + " " + pick(d.reasons) }),
};

// ---------- UI helpers ----------
function el(tag, cls, text) {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text != null) e.textContent = text;
    return e;
}

function addTraceStep(list, kind, label, detail) {
    const li = el("li", "step " + kind);
    li.append(el("span", "step-kind", label), el("span", "step-detail", detail));
    list.appendChild(li);
    return li;
}

// ---------- agent loop ----------
async function plan(question) {
    const schema = JSON.stringify({
        type: "object",
        properties: { searches: { type: "array", items: { type: "string" } } },
        required: ["searches"],
    });
    try {
        const res = await engine.chat.completions.create({
            messages: [
                { role: "system", content: "You plan searches over Andreas Varvarigos's CV. The CV has entries on: current position, research interests, education, work experience and internships, publications, projects, teaching, awards, skills, languages, contact, and personal entries on hobbies: music, sports and games, food. Reply with JSON: {\"searches\": [...]} holding 1 to 3 short keyword queries that would find the facts needed to answer." },
                { role: "user", content: question },
            ],
            temperature: 0,
            max_tokens: 80,
            response_format: { type: "json_object", schema },
        });
        const parsed = JSON.parse(res.choices[0].message.content);
        const qs = (parsed.searches || []).filter((s) => typeof s === "string" && s.trim()).slice(0, 3);
        if (qs.length) return qs;
    } catch (e) {
        console.warn("plan fell back to the raw question", e);
    }
    return [question];
}

async function ask(question) {
    if (busy || !engine) return;
    busy = true;
    form.querySelector("button").disabled = true;
    track("agent/question");

    logEl.appendChild(el("div", "msg user", question));
    const msg = el("div", "msg bot");
    const details = el("details", "trace");
    const summary = el("summary", null, "Thinking…");
    const steps = el("ol", "steps");
    details.append(summary, steps);
    const answer = el("p", "reply");
    msg.append(details, answer);
    logEl.appendChild(msg);
    msg.scrollIntoView({ block: "nearest", behavior: "smooth" });

    try {
        // Route to a playful tool when the question is clearly about one.
        const [best] = search(question, 1);
        if (best && TOOLS[best.d.id] && best.score > 2) {
            const { call, text } = TOOLS[best.d.id](best.d);
            addTraceStep(steps, "plan", "route", "playful question → use a tool instead of the model");
            addTraceStep(steps, "tool", call.replace("()", ""), "→ done");
            summary.textContent = "Trace · routed to " + call;
            await new Promise((r) => setTimeout(r, 350));
            answer.textContent = text;
            history.push({ q: question, a: text });
            return;
        }

        const queries = await plan(question);
        addTraceStep(steps, "plan", "plan", "search for " + queries.map((q) => `"${q}"`).join(", "));

        // The visitor's own wording ranks first, then the planner's searches.
        const found = new Map();
        search(question, 3).forEach((h) => found.set(h.d.id, h.d));
        for (const q of queries) {
            const hits = search(q);
            addTraceStep(steps, "tool", "search_cv", `("${q}") → ` + (hits.length ? hits.map((h) => h.d.title).join("; ") : "no matches"));
            hits.forEach((h) => found.set(h.d.id, h.d));
        }
        // The search decides what the model reads first; the rest of the CV follows, so nothing is missed.
        const top = [...found.values()].slice(0, 6);
        const rest = KB.filter((d) => !found.has(d.id));

        summary.textContent = `Trace · ${queries.length} search${queries.length > 1 ? "es" : ""}, ${top.length} top matches`;
        addTraceStep(steps, "answer", "answer", `reading ${top.length} top matches first, then the rest of the CV`);

        const messages = [
            { role: "system", content:
                "You answer visitors' questions on Andreas Varvarigos's personal website.\n" +
                "Rules:\n" +
                "1. Use ONLY the facts below, staying close to their wording. Do not explain how or why, and never " +
                "add methods, models, results, purposes or other details that are not written in the facts.\n" +
                "2. If the facts do not answer the question, reply: " +
                "\"I don't know that from his CV. You could ask him at andreas.varvarigos@yale.edu.\"\n" +
                "3. Call him Andreas. Answer in 1 to 3 short sentences.\n" +
                "4. For personal questions (hobbies, music, food), a light, playful tone is welcome.\n\n" +
                "Most relevant facts:\n" + top.map((f) => `- [${f.title}] ${f.text}`).join("\n") +
                "\n\nOther facts:\n" + rest.map((f) => `- [${f.title}] ${f.text}`).join("\n") },
            ...history.slice(-2).flatMap((h) => [{ role: "user", content: h.q }, { role: "assistant", content: h.a }]),
            { role: "user", content: question },
        ];
        const stream = await engine.chat.completions.create({ messages, temperature: 0, max_tokens: 160, stream: true });
        let text = "";
        for await (const chunk of stream) {
            text += chunk.choices[0]?.delta?.content || "";
            answer.textContent = text;
        }
        history.push({ q: question, a: text });
    } catch (e) {
        console.error(e);
        answer.textContent = engine ? "Something went wrong running the model: " + e.message
            : "Stopped: the model was unloaded to free memory. Load it again to keep chatting.";
    } finally {
        busy = false;
        form.querySelector("button").disabled = false;
        msg.scrollIntoView({ block: "nearest", behavior: "smooth" });
    }
}

form.addEventListener("submit", (e) => {
    e.preventDefault();
    const q = input.value.trim();
    if (!q) return;
    input.value = "";
    ask(q);
});
root.querySelectorAll(".chat-suggest .pg-chip").forEach((b) => b.addEventListener("click", () => ask(b.textContent)));

const CACHE_NAMES = ["webllm/config", "webllm/model", "webllm/wasm"];
const clearModelCache = () => deleteStores(CACHE_NAMES);

// Links from other pages (e.g. the CV tab) can carry a question: ?ask=...
let pendingAsk = (new URLSearchParams(location.search).get("ask") || "").trim().slice(0, 200);

registerDisposer("llm", async () => {
    const e = engine, w = worker;
    engine = null;
    worker = null;
    try { if (e) await e.unload(); } catch (err) { console.warn(err); }
    if (w) w.terminate();
});

setupLoader(root, {
    group: "llm",
    cacheNames: CACHE_NAMES,
    supported: () => ("gpu" in navigator ? true :
        "This demo needs WebGPU, which your browser doesn't offer. Try a recent Chrome or Edge on a desktop."),
    load: async (report) => {
        report(0, "Loading WebLLM…");
        const webllm = await import(WEBLLM);
        const start = async (appConfig) => {
            worker = new Worker(new URL("./llm-worker.js", import.meta.url), { type: "module" });
            try {
                engine = await webllm.CreateWebWorkerMLCEngine(worker, MODEL, {
                    appConfig,
                    initProgressCallback: (p) => report(p.progress, p.text.replace(/\[.*?\]\s*/, "")),
                });
            } catch (e) {
                worker.terminate();
                worker = null;
                throw e;
            }
        };
        // A download cut short (or a full disk) can leave an empty or partial file in the
        // browser cache, which WebLLM then rejects ("exceeds shard size 0"). Clear the
        // broken copy and download again; if the Cache API keeps failing, use IndexedDB.
        const broken = (e) => /shard size|tensor-?cache|cache|quota|NetworkError|Failed to fetch/i.test(String(e && (e.message || e)));
        try {
            await start(undefined);
        } catch (e) {
            if (!broken(e)) throw e;
            console.warn("Agent load failed, clearing the cached model and retrying:", e);
            await clearModelCache();
            report(0, "The saved copy was incomplete. Downloading it again…");
            try {
                await start(undefined);
            } catch (e2) {
                if (!broken(e2)) throw e2;
                console.warn("Retrying with IndexedDB storage:", e2);
                await clearModelCache();
                report(0, "Trying a different browser storage…");
                await start({ ...webllm.prebuiltAppConfig, useIndexedDBCache: true });
            }
        }
    },
    done: () => {
        chat.hidden = false;
        input.focus({ preventScroll: true });
        if (pendingAsk) {
            const q = pendingAsk;
            pendingAsk = "";
            ask(q);
        }
    },
    teardown: () => {
        chat.hidden = true;
    },
});

if (pendingAsk) {
    const status = root.querySelector(".pg-status");
    if (status) status.textContent = "Load the agent and it will answer \u201c" + pendingAsk + "\u201d. " + status.textContent;
}
