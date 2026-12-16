// "Load model" button + progress bar for each demo, plus memory management:
// only one model family is kept in memory at a time, and every model is
// unloaded when the tab is hidden or closed.
const demos = [];
const disposers = {};

const AWAY = "Unloaded to free memory while you were away. The model is cached, so loading it again is quick.";
const SWAPPED = "Unloaded while another demo runs, to keep your computer responsive. Loading it again is quick.";

export function registerDisposer(group, dispose) {
    disposers[group] = dispose;
}

async function unloadGroup(group, message) {
    const members = demos.filter((d) => d.group === group);
    if (members.some((d) => d.state === "loading")) return; // finish loading first
    const ready = members.filter((d) => d.state === "ready");
    if (!ready.length) return;
    ready.forEach((d) => d.reset(message));
    if (disposers[group]) await disposers[group]();
}

function unloadAll(message) {
    return Promise.all([...new Set(demos.map((d) => d.group))].map((g) => unloadGroup(g, message)));
}

document.addEventListener("visibilitychange", () => {
    if (document.hidden) unloadAll(AWAY);
});
window.addEventListener("pagehide", () => unloadAll(AWAY));

export function setupLoader(root, { group, supported, load, done, teardown }) {
    const box = root.querySelector("[data-loader]");
    const btn = box.querySelector("[data-load]");
    const prog = box.querySelector(".pg-progress");
    const bar = prog.firstElementChild;
    const status = box.querySelector(".pg-status");
    const label = btn.textContent;
    const hint = status.textContent;

    const ok = supported ? supported() : true;
    if (ok !== true) {
        btn.disabled = true;
        status.textContent = ok;
        return;
    }

    const demo = {
        group,
        state: "idle",
        reset(message) {
            if (teardown) teardown();
            demo.state = "idle";
            box.hidden = false;
            prog.hidden = true;
            btn.hidden = false;
            btn.textContent = label;
            status.textContent = message || hint;
        },
    };
    demos.push(demo);

    const report = (frac, text) => {
        prog.hidden = false;
        bar.style.width = Math.round(Math.max(0, Math.min(1, frac || 0)) * 100) + "%";
        if (text) status.textContent = text;
    };

    btn.addEventListener("click", async () => {
        btn.hidden = true;
        report(0, "Starting…");
        // Free the other model family before loading this one.
        const others = [...new Set(demos.map((d) => d.group))].filter((g) => g !== group);
        await Promise.all(others.map((g) => unloadGroup(g, SWAPPED)));
        demo.state = "loading";
        try {
            await load(report);
            demo.state = "ready";
            box.hidden = true;
            done();
            if (document.hidden) unloadGroup(group, AWAY);
        } catch (e) {
            console.error(e);
            demo.state = "idle";
            prog.hidden = true;
            btn.hidden = false;
            btn.textContent = "Try again";
            status.textContent = "Couldn't load the model: " + (e && e.message ? e.message : e);
        }
    });
}
