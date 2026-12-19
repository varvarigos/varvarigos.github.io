// "Load model" button + progress bar for each demo, plus memory management:
// only one model family is kept in memory at a time, and when the tab is hidden
// or closed every model is unloaded and its downloaded files are deleted.
const demos = [];
const disposers = {};

const AWAY = "Unloaded, and its downloaded files deleted, when you left the tab. Loading again downloads it fresh.";
const MANUAL = "Model unloaded. Its download is kept until you leave the tab, so loading it again is quick.";
const SWAPPED = "Unloaded while another demo runs, to keep your computer responsive.";

// Counts a Playground event in GoatCounter (no personal data; ignored if the script is blocked).
export function track(name) {
    try {
        if (window.goatcounter && window.goatcounter.count) window.goatcounter.count({ path: "playground-" + name, title: name, event: true });
    } catch (e) { /* analytics never breaks a demo */ }
}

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

// Model downloads live in the Cache API, or in IndexedDB databases of the same name.
export async function deleteStores(names) {
    try { if ("caches" in window) await Promise.all(names.map((n) => caches.delete(n))); } catch (e) { console.warn(e); }
    try {
        if (window.indexedDB) await Promise.all(names.map((n) => new Promise((r) => {
            const q = indexedDB.deleteDatabase(n);
            q.onsuccess = q.onerror = q.onblocked = () => r();
        })));
    } catch (e) { console.warn(e); }
}

async function leave() {
    await unloadAll(AWAY);
    // Delete downloads of every model that is not mid-download.
    const groups = [...new Set(demos.map((d) => d.group))]
        .filter((g) => !demos.some((d) => d.group === g && d.state === "loading"));
    const names = [...new Set(demos.filter((d) => groups.includes(d.group)).flatMap((d) => d.cacheNames))];
    await deleteStores(names);
    demos.forEach((d) => d.refreshCache());
}

document.addEventListener("visibilitychange", () => {
    if (document.hidden) leave();
});
window.addEventListener("pagehide", leave);

export function setupLoader(root, { group, supported, load, done, teardown, cacheNames = [] }) {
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

    // "Unload model" button, shown next to the model badge while the model is loaded.
    const unloadBtn = document.createElement("button");
    unloadBtn.type = "button";
    unloadBtn.className = "pg-btn small ghost unload-btn";
    unloadBtn.textContent = "Unload model";
    unloadBtn.hidden = true;
    root.querySelector(".pg-model").appendChild(unloadBtn);
    unloadBtn.addEventListener("click", () => unloadGroup(group, MANUAL));

    // "Delete downloaded files": clears this model's browser cache, shown while unloaded and cached.
    const delBtn = document.createElement("button");
    delBtn.type = "button";
    delBtn.className = "pg-link delete-btn";
    delBtn.textContent = "Delete downloaded files";
    delBtn.hidden = true;
    box.appendChild(delBtn);
    const refreshCache = async () => {
        if (!("caches" in window) || !cacheNames.length) return;
        const has = await Promise.all(cacheNames.map((n) => caches.has(n)));
        delBtn.hidden = !has.some(Boolean) || demo.state !== "idle";
    };
    delBtn.addEventListener("click", async () => {
        await deleteStores(cacheNames);
        demos.filter((d) => d.group === group).forEach((d) => d.refreshCache());
        status.textContent = "Downloaded files deleted. Loading again will download the model from scratch.";
    });

    const demo = {
        group,
        cacheNames,
        refreshCache,
        state: "idle",
        reset(message) {
            unloadBtn.hidden = true;
            if (teardown) teardown();
            demo.state = "idle";
            box.hidden = false;
            prog.hidden = true;
            btn.hidden = false;
            btn.textContent = label;
            status.textContent = message || hint;
            refreshCache();
        },
    };
    demos.push(demo);
    refreshCache();

    const report = (frac, text) => {
        prog.hidden = false;
        bar.style.width = Math.round(Math.max(0, Math.min(1, frac || 0)) * 100) + "%";
        if (text) status.textContent = text;
    };

    btn.addEventListener("click", async () => {
        btn.hidden = true;
        delBtn.hidden = true;
        report(0, "Starting…");
        // Free the other model family before loading this one.
        const others = [...new Set(demos.map((d) => d.group))].filter((g) => g !== group);
        await Promise.all(others.map((g) => unloadGroup(g, SWAPPED)));
        demo.state = "loading";
        const name = root.id || group;
        track(name + "/load");
        try {
            await load(report);
            track(name + "/ready");
            demo.state = "ready";
            box.hidden = true;
            unloadBtn.hidden = false;
            done();
            if (document.hidden) leave();
        } catch (e) {
            console.error(e);
            track(name + "/error");
            demo.state = "idle";
            prog.hidden = true;
            btn.hidden = false;
            btn.textContent = "Try again";
            refreshCache();
            status.textContent = "Couldn't load the model: " + (e && e.message ? e.message : e);
        }
    });
}
