// Shared "Load model" button + progress bar for each demo card.
export function setupLoader(root, { supported, load, done }) {
    const box = root.querySelector("[data-loader]");
    const btn = box.querySelector("[data-load]");
    const prog = box.querySelector(".pg-progress");
    const bar = prog.firstElementChild;
    const status = box.querySelector(".pg-status");

    const ok = supported ? supported() : true;
    if (ok !== true) {
        btn.disabled = true;
        status.textContent = ok;
        return;
    }

    const report = (frac, text) => {
        prog.hidden = false;
        bar.style.width = Math.round(Math.max(0, Math.min(1, frac || 0)) * 100) + "%";
        if (text) status.textContent = text;
    };

    btn.addEventListener("click", async () => {
        btn.hidden = true;
        report(0, "Starting…");
        try {
            await load(report);
            box.hidden = true;
            done();
        } catch (e) {
            console.error(e);
            prog.hidden = true;
            btn.hidden = false;
            btn.textContent = "Try again";
            status.textContent = "Couldn't load the model: " + (e && e.message ? e.message : e);
        }
    });
}
